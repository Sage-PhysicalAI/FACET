"""Decode episode frames by PTS and encode the annotated result."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np


def require_av():
    """Import PyAV, or explain how to install it.

    PyAV is the only decoder that works here: OpenCV opens an AV1 file, reports
    the right frame count, then fails every read without raising.
    """
    try:
        import av
    except ImportError as err:  # pragma: no cover - exercised by the message
        raise RuntimeError(
            "the FK diagnostic video needs PyAV; "
            "install it with pip install '.[diagnostics]'"
        ) from err
    return av


def decode_frames(
    path: str | Path, query_times: Sequence[float], tolerance: float
) -> Iterator[tuple[int, np.ndarray | None]]:
    """Yield (query index, RGB frame or None) for each query time, in order.

    Seeks once and then decodes forward: seeking per frame is about six times
    slower on the long-GOP AV1 streams these datasets use. Frames are matched on
    decoded PTS rather than by deriving an integer frame number, which would
    assume a constant rate and a one-row-per-frame alignment.

    Precondition: query_times must be finite and monotonically non-decreasing.
    The cursor below only ever moves forward, so a NaN or out-of-order target
    is unreachable -- it stalls the cursor (NaN) or gets silently skipped
    (out-of-order) instead of raising. This is validated eagerly, at the top
    of the function body, immediately below. Because decode_frames is a
    generator, that body does not run until the first item is pulled from it
    (the first `next()` call, e.g. the first iteration of a `for` loop), not
    when decode_frames(...) is called; every in-tree caller consumes it with
    a `for` loop right away, so the invalid input surfaces on the first
    iteration rather than being deferred indefinitely.
    """
    av = require_av()
    targets = [float(value) for value in query_times]
    previous = None
    for index, value in enumerate(targets):
        if not math.isfinite(value):
            raise ValueError(f"query_times[{index}] must be finite, got {value!r}")
        if previous is not None and value < previous:
            raise ValueError(
                f"query_times must be non-decreasing, got {value!r} at index "
                f"{index} after {previous!r}"
            )
        previous = value
    if not targets:
        return
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        if stream.time_base is None:
            raise ValueError(f"{path}: video stream has no time_base")
        container.seek(
            int(targets[0] / float(stream.time_base)),
            stream=stream,
            backward=True,
            any_frame=False,
        )
        cursor = 0
        for frame in container.decode(stream):
            if cursor >= len(targets):
                return
            if frame.pts is None:
                raise ValueError(f"{path}: decoded a frame without pts")
            frame_time = float(frame.pts * stream.time_base)
            while cursor < len(targets) and frame_time - targets[cursor] > tolerance:
                # Every frame from here on is later still, so this target has no
                # match; report the gap instead of pairing it with a later frame.
                yield cursor, None
                cursor += 1
            if cursor >= len(targets):
                return
            if abs(frame_time - targets[cursor]) <= tolerance:
                yield cursor, frame.to_ndarray(format="rgb24")
                cursor += 1
        while cursor < len(targets):
            yield cursor, None
            cursor += 1


class FrameWriter:
    """Encode RGB frames to an H.264 mp4.

    The output is a diagnostic artefact, not a pipeline result: video encoding
    is not byte-reproducible and nothing downstream compares it.
    """

    def __init__(
        self, path: str | Path, width: int, height: int, fps: float, crf: int
    ) -> None:
        av = require_av()
        self._source_size = (int(width), int(height))
        # libx264 with yuv420p needs even dimensions; pad rather than rescale so
        # the intrinsics still describe the pixels inside.
        self._width = int(width) + (int(width) % 2)
        self._height = int(height) + (int(height) % 2)
        self._container = av.open(str(path), mode="w")
        self._stream = self._container.add_stream("libx264", rate=int(round(fps)))
        self._stream.width = self._width
        self._stream.height = self._height
        self._stream.pix_fmt = "yuv420p"
        self._stream.options = {"crf": str(int(crf))}
        self._av = av

    @property
    def padded(self) -> bool:
        return (self._width, self._height) != self._source_size

    def write(self, rgb: np.ndarray) -> None:
        array = np.asarray(rgb, dtype=np.uint8)
        if array.shape[:2] != (self._source_size[1], self._source_size[0]):
            raise ValueError(
                f"frame is {array.shape[1]}x{array.shape[0]}, "
                f"writer expects {self._source_size[0]}x{self._source_size[1]}"
            )
        if self.padded:
            padded = np.zeros((self._height, self._width, 3), dtype=np.uint8)
            padded[: array.shape[0], : array.shape[1]] = array
            array = padded
        frame = self._av.VideoFrame.from_ndarray(
            np.ascontiguousarray(array), format="rgb24"
        )
        for packet in self._stream.encode(frame):
            self._container.mux(packet)

    def close(self) -> None:
        for packet in self._stream.encode():
            self._container.mux(packet)
        self._container.close()

    def __enter__(self) -> "FrameWriter":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()
