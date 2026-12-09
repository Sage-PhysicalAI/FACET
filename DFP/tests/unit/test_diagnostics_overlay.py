from __future__ import annotations

import numpy as np
import pytest

from dfp.diagnostics.camera import CameraModel
from dfp.diagnostics.overlay import ArmDrawing, draw_frame

pytest.importorskip("PIL")


def straight_camera() -> CameraModel:
    """A camera at the origin looking along world -Z, so world x/y map to u/v."""
    return CameraModel(
        video_key="cam",
        width=200,
        height=200,
        fx=100.0,
        fy=100.0,
        cx=100.0,
        cy=100.0,
        world_pos=np.zeros(3),
        world_rot=np.eye(3),
        arm_bases={},
    )


def pose_at(x: float, y: float, z: float) -> np.ndarray:
    matrix = np.eye(4)
    matrix[:3, 3] = [x, y, z]
    return matrix


def test_axis_tips_carry_their_own_colour():
    camera = straight_camera()
    blank = np.zeros((200, 200, 3), dtype=np.uint8)
    arm = ArmDrawing("right", pose_at(0.0, 0.0, -2.0), None, None)

    out = draw_frame(blank, camera, [arm], [], axis_length=0.5)

    # The pose sits on the optical axis 2 m out, so its origin lands at the
    # principal point and each axis runs 25 px from there.
    assert out[100, 125].tolist() == [255, 0, 0]  # +x, red
    assert out[75, 100].tolist() == [0, 255, 0]  # +y, green (image rows flip)
    assert out[100, 100].tolist() != [0, 0, 0]


def test_invisible_pose_draws_nothing():
    camera = straight_camera()
    blank = np.zeros((200, 200, 3), dtype=np.uint8)
    # Behind the camera: world +z is away from the view direction.
    arm = ArmDrawing("right", pose_at(0.0, 0.0, 2.0), None, None)

    out = draw_frame(blank, camera, [arm], [], axis_length=0.5)

    assert int(out.sum()) == 0


def test_dashed_fk_axis_leaves_gaps_along_its_row():
    camera = straight_camera()
    blank = np.zeros((200, 200, 3), dtype=np.uint8)
    pose = pose_at(0.0, 0.0, -2.0)

    dashed = draw_frame(
        blank, camera, [ArmDrawing("a", None, pose, None)], [], axis_length=0.5
    )

    # The +x axis runs along row 100 from u=100 (origin) to u=125 (tip); with
    # DASH_ON = DASH_OFF = 2 the dashed line must leave visible unlit gaps in
    # that span. A solid line -- even one drawn thinner, as FK_WIDTH already
    # is -- would light every column here, so this gates on the dash pattern
    # itself rather than on the width difference between LOGGED_WIDTH and
    # FK_WIDTH.
    lit = dashed[100, 100:126].sum(axis=1) > 0
    assert int(lit.sum()) > 0
    assert int((~lit).sum()) > 0


def test_single_point_chain_still_draws_its_joint_dot():
    """A chain with one point (the FK target is the model root) must not vanish.

    draw_frame previously only called _draw_chain when len(chain_points) > 1,
    even though _draw_chain itself handles a single point correctly (an empty
    line loop, one joint dot) -- so the skeleton silently disappeared for a
    single-element chain instead of drawing its one dot.
    """
    camera = straight_camera()
    blank = np.zeros((200, 200, 3), dtype=np.uint8)
    chain = np.array([[0.0, 0.0, -2.0]])
    arm = ArmDrawing("right", None, None, chain)

    out = draw_frame(blank, camera, [arm], [], axis_length=0.5)

    # The single point projects to the principal point (100, 100); a dot must
    # be drawn there.
    assert out[100, 100].tolist() != [0, 0, 0]


def test_chain_points_draw_a_connected_skeleton():
    camera = straight_camera()
    blank = np.zeros((200, 200, 3), dtype=np.uint8)
    chain = np.array([[-0.5, 0.0, -2.0], [0.0, 0.0, -2.0], [0.5, 0.0, -2.0]])
    arm = ArmDrawing("right", None, None, chain)

    out = draw_frame(blank, camera, [arm], [], axis_length=0.5)

    # The polyline spans u = 75..125 along row 100; joint dots widen the ends,
    # so require full coverage rather than an exact pixel count.
    assert int((out[100, 75:126].sum(axis=1) > 0).sum()) == 51
    assert int((out[100, :].sum(axis=1) > 0).sum()) >= 51


def test_hud_lines_write_pixels_in_the_top_left():
    camera = straight_camera()
    blank = np.zeros((200, 200, 3), dtype=np.uint8)

    out = draw_frame(blank, camera, [], ["frame 3/900", "right trans=0.004"])

    assert int(out[:40, :].sum()) > 0


def test_input_frame_is_not_mutated():
    camera = straight_camera()
    blank = np.zeros((200, 200, 3), dtype=np.uint8)
    arm = ArmDrawing("right", pose_at(0.0, 0.0, -2.0), None, None)

    draw_frame(blank, camera, [arm], [], axis_length=0.5)

    assert int(blank.sum()) == 0
