"""Time-indexed media resources shared by C1 and C3, initialized per worker."""

from __future__ import annotations
from dataclasses import asdict
import io
import os
from pathlib import Path
import tempfile
import numpy as np

from ..diagnostics.dataset import read_video_index, EPISODES_PREFIX
from ..diagnostics.video import decode_frames, require_av
from ..storage.artifacts import GeneratedCache, ObjectCache, digest, file_lock

FEATURE_VERSION = 1


def frame_features(rgb, previous, width, crop):
    from PIL import Image

    image = Image.fromarray(rgb)
    if crop:
        x0, y0, x1, y1 = crop
        if not (0 <= x0 < x1 <= image.width and 0 <= y0 < y1 <= image.height):
            raise ValueError("crop outside decoded frame")
        image = image.crop(tuple(crop))
    height = max(1, round(image.height * min(width, image.width) / image.width))
    gray = np.asarray(
        image.convert("L").resize((min(width, image.width), height)), dtype=np.float32
    )
    delta = (
        float(np.mean(np.abs(gray - previous)))
        if previous is not None and gray.shape == previous.shape
        else np.inf
    )
    return gray, float(gray.mean()), float(np.quantile(gray, 0.99)), delta


def match_pts(pts, times, tolerance):
    """Nearest timestamp; -1 denotes missing evidence, never a later substitute."""
    if not len(pts):
        return np.full(len(times), -1, dtype=int)
    right = np.clip(np.searchsorted(pts, times), 0, len(pts) - 1)
    left = np.maximum(0, right - 1)
    nearest = np.where(
        np.abs(pts[left] - times) <= np.abs(pts[right] - times), left, right
    )
    return np.where(np.abs(pts[nearest] - times) <= tolerance, nearest, -1)


class MediaSource:
    def __init__(self, storage, meta, root_uri, video_snapshot=None):
        self.storage, self.meta, self.root_uri = storage, meta, root_uri
        self._indices = {}
        self._tasks = None
        self.video_snapshot = video_snapshot

    def object_info(self, ref):
        if self.video_snapshot is None:
            return self.storage.stat(ref.relpath)
        if ref.relpath not in self.video_snapshot:
            from ..storage.base import DatasetChangedError

            raise DatasetChangedError("video missing from initial snapshot")
        return self.video_snapshot[ref.relpath]

    def ref(self, episode, video_key):
        if video_key not in self._indices:
            self._indices[video_key] = read_video_index(
                self.storage, self.meta.info, video_key
            )
        ref = self._indices[video_key].get(episode.index)
        if ref is None:
            raise ValueError(
                f"missing video index for episode {episode.index}: {video_key}"
            )
        return ref

    def times(self, episode, video_key):
        ref = self.ref(episode, video_key)
        times = (
            episode.row_times
            if episode.row_times is not None
            else (np.arange(episode.length) + episode.frame_offset) / episode.fps
        )
        times = np.asarray(times, dtype=float) + ref.from_timestamp
        if not np.isfinite(times).all() or np.any(np.diff(times) < 0):
            raise ValueError("invalid video query times")
        if (
            ref.to_timestamp is not None
            and len(times)
            and times[-1] > ref.to_timestamp + 1 / episode.fps
        ):
            raise ValueError("episode timestamps exceed video bounds")
        return ref, times

    def instruction(self, episode):
        if episode.task_indices is not None:
            ids = np.unique(episode.task_indices)
            if len(ids) != 1:
                return (
                    None  # mixed/subtask instructions require separate evaluation units
                )
            return self.meta.tasks.get(int(ids[0]))
        if self._tasks is None:
            self._tasks = {}
            for obj in self.storage.list_objects(EPISODES_PREFIX, suffix=".parquet"):
                table = self.storage.read_parquet(
                    obj.relpath, columns=["episode_index"], optional_columns=["tasks"]
                ).to_pydict()
                for i, index in enumerate(table["episode_index"]):
                    tasks = table.get("tasks", [None] * len(table["episode_index"]))[i]
                    if (
                        isinstance(tasks, list)
                        and len(tasks) == 1
                        and isinstance(tasks[0], str)
                    ):
                        self._tasks[index] = tasks[0]
        return self._tasks.get(episode.index)

    def frame_urls(self, episode, video_key, indices, cfg):
        from ..utils.vlm import image_data_url
        from PIL import Image

        ref, times = self.times(episode, video_key)
        cache = ObjectCache(Path(cfg["cache_dir"]) / "objects", cfg["cache_max_bytes"])
        result = []
        with cache.local_file(self.storage, ref.relpath, self.object_info(ref)) as path:
            for i, rgb in decode_frames(path, times[indices], 0.5 / episode.fps):
                if rgb is None:
                    continue
                image = Image.fromarray(rgb)
                image.thumbnail((cfg["image_size"], cfg["image_size"]))
                data = io.BytesIO()
                image.save(data, format="JPEG", quality=85)
                result.append((int(indices[i]), image_data_url(data.getvalue())))
        return result

    def rgb_frames(self, episode, video_key, indices, cfg):
        """Full-resolution PTS-matched frames; missing matches remain explicit."""
        ref, times = self.times(episode, video_key)
        cache = ObjectCache(Path(cfg["cache_dir"]) / "objects", cfg["cache_max_bytes"])
        with cache.local_file(self.storage, ref.relpath, self.object_info(ref)) as path:
            for i, rgb in decode_frames(
                path, times[indices], cfg["time_tolerance_frames"] / episode.fps
            ):
                yield int(indices[i]), rgb

    def quality_features(self, episode, video_key, cfg):
        ref, times = self.times(episode, video_key)
        info = self.object_info(ref)
        av = require_av()
        key = digest(
            {
                "root": self.root_uri,
                "object": asdict(info),
                "version": FEATURE_VERSION,
                "decoder": av.__version__,
                "width": cfg["analysis_width"],
                "crop": cfg["crop"],
            }
        )
        directory = Path(cfg["cache_dir"]) / "features"
        directory.mkdir(parents=True, exist_ok=True)
        cache = ObjectCache(Path(cfg["cache_dir"]) / "objects", cfg["cache_max_bytes"])
        derived = GeneratedCache(
            directory, cfg.get("feature_cache_max_bytes", 1024**3), ".npz"
        )

        def build(target):
            pts, mean, high, delta = [], [], [], []
            previous = None
            decode_error = ""
            with cache.local_file(self.storage, ref.relpath, info) as path:
                try:
                    with av.open(str(path)) as container:
                        stream = container.streams.video[0]
                        for frame in container.decode(stream):
                            if frame.pts is None or frame.time_base is None:
                                raise ValueError("decoded frame has no timestamp")
                            t = float(frame.pts * frame.time_base)
                            if not np.isfinite(t) or (pts and t < pts[-1]):
                                raise ValueError("nonmonotonic decoded timestamps")
                            previous, m, h, d = frame_features(
                                frame.to_ndarray(format="rgb24"),
                                previous,
                                cfg["analysis_width"],
                                cfg["crop"],
                            )
                            pts.append(t)
                            mean.append(m)
                            high.append(h)
                            delta.append(d)
                except av.error.FFmpegError as error:
                    decode_error = type(error).__name__
                with target.open("wb") as out:
                    np.savez(
                        out,
                        pts=pts,
                        mean=mean,
                        high=high,
                        delta=delta,
                        decode_error=decode_error,
                    )

        with derived.get(key, build) as target:
            with np.load(target, allow_pickle=False) as data:
                features = {
                    name: data[name].copy() for name in ("pts", "mean", "high", "delta")
                }
                features["decode_error"] = str(data["decode_error"])
        features["match"] = match_pts(
            features["pts"], times, cfg["time_tolerance_frames"] / episode.fps
        )
        return features
