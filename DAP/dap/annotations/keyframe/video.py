"""Bounded-memory access to episode frames for coarse and refinement passes."""

from __future__ import annotations

from pathlib import Path
from collections import OrderedDict
from fractions import Fraction
from types import TracebackType
from typing import TYPE_CHECKING, Any, Iterator, Protocol

import cv2
from dap.media.input import open_capture, video_uri
import numpy as np


if TYPE_CHECKING:
    from av.container import InputContainer
    from av.video.frame import VideoFrame
    from av.video.stream import VideoStream


class FrameSource(Protocol):
    """Expose episode-relative BGR frames without retaining a decoded video."""

    def __len__(self) -> int:
        """Return the number of physical frames in this episode."""
        ...

    def __getitem__(self, index: int) -> np.ndarray:
        """Decode one requested frame into caller-owned CPU memory."""
        ...


class EpisodeVideo:
    """Decode requested frames without retaining an episode in memory.

    Chronological requests advance the decoder with ``grab``; backward requests
    seek once. The caller owns the returned images, so peak image memory is
    bounded by the current model request rather than the episode duration.
    """

    def __init__(
        self,
        path: Path,
        length: int,
        start_frame: int,
        image_max_width: int | None = None,
    ) -> None:
        self.path = path
        self.length = length
        self.start_frame = start_frame
        self.image_max_width = image_max_width
        self.capture: Any = None
        self.position = 0

    def __enter__(self) -> EpisodeVideo:
        """Open the decoder and position it at the episode start."""
        self.capture = open_capture(str(self.path))
        if not self.capture.isOpened():
            self.capture.release()
            self.capture = None
            raise RuntimeError(f"cannot open {self.path}")
        if self.start_frame and not self.capture.set(
            cv2.CAP_PROP_POS_FRAMES, self.start_frame
        ):
            self.__exit__(None, None, None)
            raise RuntimeError(f"cannot seek to episode start in {self.path}")
        self.position = self.start_frame
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Release the decoder even when inference fails."""
        if self.capture is not None:
            self.capture.release()
            self.capture = None

    def __len__(self) -> int:
        """Return the number of frames belonging to this episode."""
        return self.length

    def __getitem__(self, index: int) -> Any:
        """Read one episode-relative frame and resize it before returning."""
        if not 0 <= index < self.length:
            raise IndexError(f"episode frame {index} outside [0, {self.length})")
        if self.capture is None:
            raise RuntimeError("EpisodeVideo must be used as a context manager")
        target = self.start_frame + index
        if target < self.position:
            if not self.capture.set(cv2.CAP_PROP_POS_FRAMES, target):
                raise RuntimeError(f"cannot seek to frame {target} in {self.path}")
            self.position = target
        while self.position < target:
            if not self.capture.grab():
                raise RuntimeError(
                    f"video ended before episode frame {index}: {self.path}"
                )
            self.position += 1
        ok, frame = self.capture.read()
        if not ok:
            raise RuntimeError(f"video ended at episode frame {index}: {self.path}")
        self.position = target + 1
        if self.image_max_width and frame.shape[1] > self.image_max_width:
            height = max(
                1, round(frame.shape[0] * self.image_max_width / frame.shape[1])
            )
            frame = cv2.resize(frame, (self.image_max_width, height))
        return frame


class PyavEpisodeVideo(EpisodeVideo):
    """Read CFR frames through PyAV with keyframe seeks and a bounded image cache.

    PTS determine physical frame ordinals; episode offsets remain unchanged.
    Only requested BGR frames are cached, up to 32 MiB per camera. PyAV is loaded
    only by this reader, leaving other dataset decoders unchanged.
    """

    _cache_limit_bytes = 32 * 1024 * 1024

    def __init__(
        self, path: Path, length: int, start_frame: int,
        image_max_width: int | None = None,
    ) -> None:
        """Prepare a reader without loading a decoder or allocating image buffers."""
        super().__init__(path, length, start_frame, image_max_width)
        self.container: InputContainer | None = None
        self.stream: VideoStream | None = None
        self.decoder: Iterator[VideoFrame] | None = None
        self.cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self.cache_bytes = 0

    def __enter__(self) -> PyavEpisodeVideo:
        """Open the software decoder and validate its physical CFR clock."""
        import av

        container = av.open(video_uri(self.path))
        try:
            if not container.streams.video:
                raise ValueError(f'Video has no video stream: {self.path}')
            stream = container.streams.video[0]
            if (not stream.average_rate or stream.average_rate <= 0 or
                    not stream.time_base or stream.time_base <= 0 or
                    stream.width <= 0 or stream.height <= 0):
                raise ValueError(f'Video has no valid dimensions or CFR clock: {self.path}')
            stream.codec_context.thread_count = 1
        except BaseException:
            container.close()
            raise
        self.container, self.stream = container, stream
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Release the decoder and all cached frames even when inference fails."""
        if self.container is not None:
            self.container.close()
        self.container = None
        self.stream = None
        self.decoder = None
        self.cache.clear()
        self.cache_bytes = 0

    def _read_frame(self, target: int) -> np.ndarray:
        """Seek to an earlier keyframe when needed, then decode the exact ordinal."""
        assert self.container is not None and self.stream is not None
        stream = self.stream
        rate, time_base = stream.average_rate, stream.time_base
        assert rate is not None and time_base is not None
        origin = stream.start_time or 0
        if (self.decoder is None or target < self.position or
                target - self.position > rate * 2):
            timestamp = origin + int(Fraction(target, 1) / rate / time_base)
            self.container.seek(timestamp, stream=stream, backward=True, any_frame=False)
            self.decoder = self.container.decode(stream)
        for frame in self.decoder:
            if frame.pts is None:
                raise ValueError(f'Video frame has no PTS: {self.path}')
            ordinal = (frame.pts - origin) * time_base * rate
            actual = round(ordinal)
            if abs(ordinal - actual) > Fraction(1, 1000):
                raise ValueError(f'Video PTS is not on the CFR frame grid: {self.path}')
            self.position = actual + 1
            if actual < target:
                continue
            if actual > target:
                raise RuntimeError(f'Video missing physical frame {target}: {self.path}')
            return frame.to_ndarray(format='bgr24')
        raise RuntimeError(
            f'Video ended at episode frame {target - self.start_frame}: {self.path}'
        )

    def __getitem__(self, index: int) -> np.ndarray:
        """Return an independent BGR image for an exact episode-relative frame."""
        if not 0 <= index < self.length:
            raise IndexError(f'episode frame {index} outside [0, {self.length})')
        if self.container is None:
            raise RuntimeError('PyavEpisodeVideo must be used as a context manager')
        if index in self.cache:
            self.cache.move_to_end(index)
            return self.cache[index].copy()
        frame = self._read_frame(self.start_frame + index)
        if self.image_max_width and frame.shape[1] > self.image_max_width:
            height = max(1, round(frame.shape[0] * self.image_max_width / frame.shape[1]))
            frame = cv2.resize(frame, (self.image_max_width, height))
        while self.cache and self.cache_bytes + frame.nbytes > self._cache_limit_bytes:
            _, evicted = self.cache.popitem(last=False)
            self.cache_bytes -= evicted.nbytes
        if frame.nbytes <= self._cache_limit_bytes:
            self.cache[index] = frame
            self.cache_bytes += frame.nbytes
        return frame.copy()
