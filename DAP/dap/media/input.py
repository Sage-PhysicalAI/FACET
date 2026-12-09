"""Episode-bounded input access retaining original physical video coordinates."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


def descriptor_path(path: Path) -> Path:
    """Locate task-private input metadata without changing source sidecar names."""
    return path.with_name(path.name + ".dap-input.json")


def video_input(path: str | Path) -> dict[str, Any] | None:
    """Read a prepared source descriptor, or retain ordinary local-file behavior."""
    descriptor = descriptor_path(Path(path))
    if not descriptor.exists():
        return None
    value = json.loads(descriptor.read_text())
    if value.get("version") != 1:
        raise ValueError(f"Unsupported episode video input: {descriptor}")
    return value


def video_uri(path: str | Path) -> str:
    """Resolve the original local source or bounded task-local range endpoint."""
    source = video_input(path)
    if source is not None and source["uri"].startswith("http://127.0.0.1:"):
        # Native FFmpeg reads lowercase no_proxy, unlike some Python clients.
        # Local task transport must never be forwarded to a deployment proxy.
        bypass = os.environ.get("no_proxy", os.environ.get("NO_PROXY", ""))
        if "127.0.0.1" not in bypass.split(","):
            os.environ["no_proxy"] = bypass + ",127.0.0.1,localhost"
    return source["uri"] if source is not None else str(path)


def open_capture(path: str | Path) -> Any:
    """Open source frames with the existing OpenCV decoder and episode bounds."""
    import cv2

    source = video_input(path)
    capture = cv2.VideoCapture(video_uri(path))
    return EpisodeCapture(capture, source["spans"]) if source is not None else capture


class EpisodeCapture:
    """Restrict an OpenCV capture to planned source spans without renumbering.

    Existing pipeline adapters retain their source-coordinate requests and output
    provenance. Model inputs remain episode-local; keyframe pre-roll is internal
    to the native decoder and is never returned by this adapter.
    """

    def __init__(self, capture: Any, spans: list[list[int]]) -> None:
        """Seek to the first allowed frame before any caller can read images."""
        import cv2

        self.capture = capture
        self.spans = spans
        self.position = spans[0][0]
        if capture.isOpened() and self.position:
            if (not capture.set(cv2.CAP_PROP_POS_FRAMES, self.position)
                    or round(capture.get(cv2.CAP_PROP_POS_FRAMES)) != self.position):
                capture.release()
                raise ValueError("Cannot seek to the planned episode video start")

    def isOpened(self) -> bool:
        """Report the native decoder's open state."""
        return bool(self.capture.isOpened())

    def release(self) -> None:
        """Release the native source reader."""
        self.capture.release()

    def get(self, prop: int) -> float:
        """Keep original video metadata and physical frame positions."""
        return float(self.capture.get(prop))

    def set(self, prop: int, value: float) -> bool:
        """Allow frame/time seeks only within this task's planned episode."""
        import cv2

        if prop == cv2.CAP_PROP_POS_MSEC:
            value = round(value * self.get(cv2.CAP_PROP_FPS) / 1000)
            prop = cv2.CAP_PROP_POS_FRAMES
        elif prop == cv2.CAP_PROP_POS_AVI_RATIO:
            value = round(value * self.get(cv2.CAP_PROP_FRAME_COUNT))
            prop = cv2.CAP_PROP_POS_FRAMES
        if prop == cv2.CAP_PROP_POS_FRAMES:
            position = round(value)
            if not any(start <= position < stop for start, stop in self.spans):
                raise ValueError(f"Video seek outside planned episode: frame={position}")
            if not self.capture.set(prop, position):
                return False
            if round(self.capture.get(prop)) != position:
                raise ValueError(f"Episode video seek mismatch: frame={position}")
            self.position = position
            return True
        return bool(self.capture.set(prop, value))

    def read(self) -> tuple[bool, Any]:
        """Return only images belonging to one of the planned source spans."""
        if not any(start <= self.position < stop for start, stop in self.spans):
            return False, None
        success, image = self.capture.read()
        if success:
            self.position += 1
        return bool(success), image

    def grab(self) -> bool:
        """Advance within the episode without materializing a returned image."""
        if not any(start <= self.position < stop for start, stop in self.spans):
            return False
        success = self.capture.grab()
        if success:
            self.position += 1
        return bool(success)
