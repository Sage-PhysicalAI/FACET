"""Draw FK diagnostic annotations onto decoded video frames."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

# X red, Y green, Z blue -- the usual convention, and pure channels keep the
# tests able to name an exact pixel value.
AXIS_COLORS = ((255, 0, 0), (0, 255, 0), (0, 0, 255))
SKELETON_COLOR = (230, 230, 230)
HUD_COLOR = (255, 255, 0)
LOGGED_WIDTH = 3
FK_WIDTH = 2
DASH_ON = 2
DASH_OFF = 2


@dataclass(frozen=True)
class ArmDrawing:
    """What to draw for one arm on one frame, all poses in the world frame."""

    name: str
    logged_pose: np.ndarray | None
    fk_pose: np.ndarray | None
    chain_points: np.ndarray | None


def _require_pil():
    try:
        from PIL import Image, ImageDraw
    except ImportError as err:  # pragma: no cover - exercised by the message
        raise RuntimeError(
            "the FK diagnostic video needs Pillow; "
            "install it with pip install '.[diagnostics]'"
        ) from err
    return Image, ImageDraw


def _dash_segments(
    start: tuple[float, float], end: tuple[float, float]
) -> list[tuple[float, float, float, float]]:
    """Split a segment into dashes so FK axes read apart from logged ones."""
    x0, y0 = start
    x1, y1 = end
    length = float(np.hypot(x1 - x0, y1 - y0))
    if length <= 0.0:
        return []
    period = DASH_ON + DASH_OFF
    out: list[tuple[float, float, float, float]] = []
    position = 0.0
    while position < length:
        stop = min(position + DASH_ON, length)
        out.append(
            (
                x0 + (x1 - x0) * position / length,
                y0 + (y1 - y0) * position / length,
                x0 + (x1 - x0) * stop / length,
                y0 + (y1 - y0) * stop / length,
            )
        )
        position += period
    return out


def _draw_triad(draw, camera, pose, axis_length: float, dashed: bool) -> None:
    origin = pose[:3, 3]
    tips = [origin + pose[:3, axis] * axis_length for axis in range(3)]
    uv, visible = camera.project(np.stack([origin, *tips]))
    if not bool(visible[0]):
        return
    width = FK_WIDTH if dashed else LOGGED_WIDTH
    for axis in range(3):
        if not bool(visible[axis + 1]):
            continue
        start = (float(uv[0][0]), float(uv[0][1]))
        end = (float(uv[axis + 1][0]), float(uv[axis + 1][1]))
        color = AXIS_COLORS[axis]
        if dashed:
            for piece in _dash_segments(start, end):
                draw.line(piece, fill=color, width=width)
        else:
            draw.line([start, end], fill=color, width=width)


def _draw_chain(draw, camera, points: np.ndarray) -> None:
    uv, visible = camera.project(points)
    for index in range(len(points) - 1):
        if not (bool(visible[index]) and bool(visible[index + 1])):
            continue
        draw.line(
            [
                (float(uv[index][0]), float(uv[index][1])),
                (float(uv[index + 1][0]), float(uv[index + 1][1])),
            ],
            fill=SKELETON_COLOR,
            width=1,
        )
    for index in range(len(points)):
        if not bool(visible[index]):
            continue
        x, y = float(uv[index][0]), float(uv[index][1])
        draw.ellipse([x - 2, y - 2, x + 2, y + 2], fill=SKELETON_COLOR)


def draw_frame(
    frame_rgb: np.ndarray,
    camera: Any,
    arms: Sequence[ArmDrawing],
    hud_lines: Sequence[str],
    axis_length: float = 0.05,
) -> np.ndarray:
    """Return a new RGB frame with the FK annotations drawn on top."""
    Image, ImageDraw = _require_pil()
    image = Image.fromarray(np.ascontiguousarray(frame_rgb, dtype=np.uint8), "RGB")
    draw = ImageDraw.Draw(image)
    for arm in arms:
        if arm.chain_points is not None and len(arm.chain_points) >= 1:
            _draw_chain(draw, camera, np.asarray(arm.chain_points, dtype=np.float64))
        if arm.logged_pose is not None:
            _draw_triad(draw, camera, arm.logged_pose, axis_length, dashed=False)
        if arm.fk_pose is not None:
            _draw_triad(draw, camera, arm.fk_pose, axis_length, dashed=True)
    for index, line in enumerate(hud_lines):
        draw.text((4, 4 + index * 11), line, fill=HUD_COLOR)
    return np.asarray(image, dtype=np.uint8)
