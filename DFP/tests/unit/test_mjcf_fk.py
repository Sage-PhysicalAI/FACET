from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

# mujoco is an optional dependency; only MJCF models need it.
pytest.importorskip("mujoco")

from dfp.utils.mjcf_fk import MJCFModel  # noqa: E402

SCALAR_MJCF = """<mujoco model="scalar">
  <worldbody>
    <body name="base">
      <body name="hinge_body" pos="1 0 0">
        <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
        <joint name="hinge" type="hinge" axis="0 0 1"/>
        <body name="slide_body" pos="1 0 0">
          <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
          <joint name="slide" type="slide" axis="1 0 0"/>
          <site name="tool" pos="0.25 0 0"/>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>
"""


def write_mjcf(path: Path, text: str = SCALAR_MJCF) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def test_hinge_slide_body_and_site_fk(tmp_path):
    model = MJCFModel(write_mjcf(tmp_path / "robot.xml"))
    data = model.create_context()
    model.validate_joint_names(["hinge", "slide"])
    model.validate_target("slide_body", "body")
    model.validate_target("tool", "site")
    model.forward(data, {"hinge": np.pi / 2, "slide": 0.5})

    body = model.target_pose(data, "slide_body", "body")
    site = model.target_pose(data, "tool", "site")
    assert np.allclose(body[:3, 3], [1.0, 1.5, 0.0], atol=1e-12)
    assert np.allclose(site[:3, 3], [1.0, 1.75, 0.0], atol=1e-12)
    assert np.allclose(
        site[:3, :3],
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
        atol=1e-12,
    )


def test_forward_resets_unmapped_qpos_to_qpos0(tmp_path):
    model = MJCFModel(write_mjcf(tmp_path / "robot.xml"))
    data = model.create_context()
    data.qpos[:] = [2.0, 9.0]
    model.forward(data, {"hinge": 0.0})
    assert np.allclose(data.qpos, model.model.qpos0)


def test_scalar_joint_uses_qpos_address_not_joint_id(tmp_path):
    text = """<mujoco><worldbody>
      <body name="floating">
        <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
        <freejoint name="free_joint"/>
        <body name="slider">
          <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
          <joint name="mapped" type="slide" axis="1 0 0"/>
          <site name="tool"/>
        </body>
      </body>
    </worldbody></mujoco>"""
    model = MJCFModel(write_mjcf(tmp_path / "address.xml", text))
    data = model.create_context()
    model.validate_joint_names(["mapped"])
    model.forward(data, {"mapped": 0.4})
    assert model.model.jnt_qposadr[1] == 7
    assert data.qpos[7] == pytest.approx(0.4)
    assert np.allclose(data.qpos[:7], model.model.qpos0[:7])


def test_auto_target_requires_unique_body_or_site(tmp_path):
    text = SCALAR_MJCF.replace(
        '<site name="tool" pos="0.25 0 0"/>',
        '<body name="same"/><site name="same" pos="0.25 0 0"/>',
    )
    model = MJCFModel(write_mjcf(tmp_path / "robot.xml", text))
    with pytest.raises(ValueError, match="ambiguous.*same"):
        model.validate_target("same", "auto")
    model.validate_target("same", "body")
    model.validate_target("same", "site")
    with pytest.raises(ValueError, match="target type cannot be link"):
        model.validate_target("same", "link")
    with pytest.raises(ValueError, match="no body or site.*missing"):
        model.validate_target("missing", "auto")


def test_rejects_ball_free_and_unknown_joint_mappings(tmp_path):
    text = """<mujoco><worldbody>
      <body name="free"><inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
        <freejoint name="free_joint"/>
        <body name="ball"><inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
          <joint name="ball_joint" type="ball"/>
        </body>
      </body>
    </worldbody></mujoco>"""
    model = MJCFModel(write_mjcf(tmp_path / "robot.xml", text))
    with pytest.raises(ValueError, match="scalar hinge/slide.*ball_joint"):
        model.validate_joint_names(["ball_joint"])
    with pytest.raises(ValueError, match="scalar hinge/slide.*free_joint"):
        model.validate_joint_names(["free_joint"])
    with pytest.raises(ValueError, match="no joint.*missing"):
        model.validate_joint_names(["missing"])


def test_defaults_childclass_euler_and_include_are_compiled_by_mujoco(tmp_path):
    (tmp_path / "arm.xml").write_text(
        """<mujocoinclude>
          <body name="tip" childclass="arm" euler="0 0 90">
            <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <joint name="included_joint"/>
            <site name="included_site"/>
          </body>
        </mujocoinclude>""",
        encoding="utf-8",
    )
    main = write_mjcf(
        tmp_path / "main.xml",
        """<mujoco>
          <compiler angle="degree"/>
          <default><default class="arm">
            <joint type="hinge" axis="0 0 1"/>
          </default></default>
          <worldbody><include file="arm.xml"/></worldbody>
        </mujoco>""",
    )
    model = MJCFModel(main)
    data = model.create_context()
    model.validate_joint_names(["included_joint"])
    model.forward(data, {"included_joint": 0.0})
    pose = model.target_pose(data, "included_site", "site")
    assert np.isfinite(pose).all()
    assert np.allclose(
        pose[:3, :3],
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
        atol=1e-12,
    )


def test_compile_error_retains_model_path_and_mujoco_text(tmp_path):
    path = write_mjcf(
        tmp_path / "bad.xml", "<mujoco><worldbody><bad/></worldbody></mujoco>"
    )
    with pytest.raises(ValueError) as caught:
        MJCFModel(path)
    assert str(path) in str(caught.value)
    assert "MuJoCo" in str(caught.value)


CHAIN_MJCF = """<mujoco model="chain">
  <worldbody>
    <body name="arm" pos="1 2 3" euler="0 0 90">
      <body name="tool_body">
        <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
        <joint name="joint1" type="slide" axis="1 0 0"/>
        <site name="grasp_site" pos="0 0 0.1"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""


def test_mjcf_chain_targets_to_site_appends_the_site(tmp_path):
    path = tmp_path / "chain.xml"
    path.write_text(CHAIN_MJCF)
    model = MJCFModel(path)

    assert model.chain_targets("grasp_site", "site") == (
        ("arm", "body"),
        ("tool_body", "body"),
        ("grasp_site", "site"),
    )


def test_mjcf_chain_targets_to_body_ends_at_that_body(tmp_path):
    path = tmp_path / "chain.xml"
    path.write_text(CHAIN_MJCF)
    model = MJCFModel(path)

    # The world body carries no robot frame, so it stays out of the chain.
    assert model.chain_targets("tool_body", "body") == (
        ("arm", "body"),
        ("tool_body", "body"),
    )
