from pathlib import Path
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from dfp.media.robot_projection import RobotProjector, rasterize
from dfp.utils.urdf_fk import URDFModel, transform
from dfp.diagnostics.camera import quat_to_matrix

REPO = Path(__file__).resolve().parents[2]


def camera():
    # OpenGL rotation that gives an identity OpenCV camera (+Z forward).
    return SimpleNamespace(
        width=100,
        height=100,
        fx=100.0,
        fy=100.0,
        cx=50.0,
        cy=50.0,
        world_rot=np.diag([1.0, -1.0, -1.0]),
        world_pos=np.zeros(3),
    )


@pytest.fixture
def robot(tmp_path):
    pytest.importorskip("trimesh")
    (tmp_path / "mesh.obj").write_text(
        "v -0.1 -0.1 1\nv 0.1 -0.1 1\nv 0.1 0.1 1\nv -0.1 0.1 1\nf 1 2 3\nf 1 3 4\n"
    )
    path = tmp_path / "robot.urdf"
    path.write_text(
        """<robot name="test"><link name="base"/>
    <link name="tip"><visual><geometry><mesh filename="mesh.obj"/></geometry></visual></link>
    <joint name="slide" type="prismatic"><parent link="base"/><child link="tip"/><axis xyz="1 0 0"/></joint></robot>"""
    )
    return path


def test_triangle_projection_moves_with_joint_and_base(robot):
    p = RobotProjector(robot, "base", ["slide"])
    mask = p.render({"slide": 0.0}, np.eye(4), camera())
    assert mask.dtype == bool
    assert mask.sum() == 21 * 21
    moved = p.render({"slide": 0.2}, np.eye(4), camera())
    assert np.nonzero(moved)[1].mean() - np.nonzero(mask)[1].mean() == 20
    base = np.eye(4)
    base[0, 3] = 0.2
    assert np.array_equal(moved, p.render({"slide": 0.0}, base, camera()))


def test_missing_mesh_or_mapping_fails_instead_of_partial_mask(robot):
    with pytest.raises(ValueError, match="every movable joint"):
        RobotProjector(robot, "base", [])
    robot.with_name("mesh.obj").unlink()
    with pytest.raises((ValueError, FileNotFoundError)):
        RobotProjector(robot, "base", ["slide"])


def test_package_mesh_and_mimic_rejection(robot):
    robot.write_text(
        robot.read_text().replace(
            'filename="mesh.obj"', 'filename="package://test/mesh.obj"'
        )
    )
    with pytest.raises(ValueError, match="package_dirs"):
        RobotProjector(robot, "base", ["slide"])
    p = RobotProjector(robot, "base", ["slide"], {"test": str(robot.parent)})
    assert p.render({"slide": 0.0}, np.eye(4), camera()).any()
    robot.write_text(
        robot.read_text().replace("</joint>", '<mimic joint="slide"/></joint>')
    )
    with pytest.raises(ValueError, match="mimic"):
        RobotProjector(robot, "base", ["slide"], {"test": str(robot.parent)})


def test_gripper_region_covers_full_motion_independent_of_opening(robot):
    robot.write_text(
        robot.read_text().replace(
            "</joint>", '<limit lower="-0.15" upper="0.15"/></joint>'
        )
    )
    p = RobotProjector(robot, "base", ["slide"])
    region = p.gripper_region({"slide": -0.15}, np.eye(4), camera(), ["slide"], 0)
    other = p.gripper_region({"slide": 0.15}, np.eye(4), camera(), ["slide"], 0)
    np.testing.assert_array_equal(region, other)
    for opening in np.linspace(-0.15, 0.15, 7):
        mask = p.render({"slide": opening}, np.eye(4), camera())
        assert not (mask & ~region).any()
    assert 0 < region.sum() < region.size


def test_gripper_region_rejects_unbounded_or_wrong_joint(robot):
    p = RobotProjector(robot, "base", ["slide"])
    with pytest.raises(ValueError, match="bounded prismatic"):
        p.validate_gripper_joints(["slide"])
    with pytest.raises(ValueError):
        p.validate_gripper_joints(["typo"])


def test_near_plane_and_offscreen_vertices_do_not_drop_visible_triangles():
    from PIL import Image

    c = camera()
    # A large triangle enclosing the image, all vertices outside the viewport.
    mask = Image.new("L", (100, 100))
    rasterize(
        np.array([[-10.0, -10.0, 1.0], [10.0, -10.0, 1.0], [0.0, 10.0, 1.0]]),
        [[0, 1, 2]],
        c,
        mask,
    )
    assert np.asarray(mask).all()
    mask = Image.new("L", (100, 100))
    rasterize(
        np.array([[-0.1, -0.1, 1.0], [0.1, -0.1, 1.0], [0.0, 0.1, -1.0]]),
        [[0, 1, 2]],
        c,
        mask,
    )
    assert np.asarray(mask).any()
    mask = Image.new("L", (100, 100))
    rasterize(
        np.array([[-0.1, -0.1, -1.0], [0.1, -0.1, -1.0], [0.0, 0.1, -1.0]]),
        [[0, 1, 2]],
        c,
        mask,
    )
    assert not np.asarray(mask).any()


def test_batched_projection_matches_scalar_clipping_and_drawing():
    from PIL import Image, ImageDraw

    c = camera()
    rng = np.random.default_rng(42)
    vertices = rng.uniform(-0.4, 0.4, (900, 3))
    # Include fully visible, fully hidden, and near-plane crossing triangles.
    vertices[:300, 2] = rng.uniform(0.1, 2, 300)
    vertices[300:600, 2] = rng.uniform(-2, -0.1, 300)
    faces = np.arange(len(vertices)).reshape(-1, 3)
    expected = Image.new("L", (c.width, c.height))
    draw = ImageDraw.Draw(expected)
    near = 1e-6
    for triangle in vertices[faces]:
        polygon = []
        for a, b in zip(triangle, np.roll(triangle, -1, axis=0)):
            if a[2] >= near:
                polygon.append(a)
            if (a[2] >= near) != (b[2] >= near):
                polygon.append(a + (b - a) * ((near - a[2]) / (b[2] - a[2])))
        if len(polygon) >= 3:
            p = np.asarray(polygon)
            uv = p[:, :2] / p[:, 2, None]
            uv = uv * [c.fx, c.fy] + [c.cx, c.cy]
            draw.polygon([tuple(v) for v in uv], fill=1)
        # Check each triangle too: an all-covered union could hide differences.
        single_expected = Image.new("L", (c.width, c.height))
        if len(polygon) >= 3:
            ImageDraw.Draw(single_expected).polygon([tuple(v) for v in uv], fill=1)
        single_actual = Image.new("L", (c.width, c.height))
        rasterize(triangle, [[0, 1, 2]], c, single_actual)
        np.testing.assert_array_equal(
            np.asarray(single_actual), np.asarray(single_expected)
        )
    actual = Image.new("L", (c.width, c.height))
    rasterize(vertices, faces, c, actual)
    np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))


def test_abc_visual_urdf_matches_existing_mjcf_kinematics():
    """Independent FK oracle from the already-vendored ABC MJCF, no downloads."""
    urdf = URDFModel(REPO / "assets/robots/yam/yam_visual.urdf")
    root = ET.parse(REPO / "assets/robots/yam/yam_fk.xml").getroot()
    from dfp.utils.urdf_fk import rotvec_matrix

    for values in ([0.0] * 6, [0.4, 0.8, 1.2, -0.6, 0.2, -0.3]):
        q = dict(zip([f"joint{i}" for i in range(1, 7)], values))

        def visit(body, parent):
            quat = np.fromstring(body.get("quat", "1 0 0 0"), sep=" ")
            quat /= np.linalg.norm(quat)
            pose = parent @ transform(
                quat_to_matrix(quat), np.fromstring(body.get("pos", "0 0 0"), sep=" ")
            )
            joint = body.find("joint")
            if joint is not None:
                pose = pose @ transform(
                    rotvec_matrix(np.array([0.0, 0.0, q[joint.attrib["name"]]])),
                    np.zeros(3),
                )
            np.testing.assert_allclose(
                urdf.pose(body.attrib["name"], q), pose, atol=1e-12
            )
            for child in body.findall("body"):
                visit(child, pose)

        visit(root.find("worldbody/body"), np.eye(4))
    assert {"left_finger", "right_finger"} <= set(urdf.joints)
    # Opposite signs in the local +Z axes open the two physical fingers.
    closed = urdf.pose("link_left_finger", dict(q, left_finger=-0.00205))
    opened = urdf.pose("link_left_finger", dict(q, left_finger=0.04745))
    assert np.linalg.norm(opened[:3, 3] - closed[:3, 3]) == pytest.approx(0.0495)
