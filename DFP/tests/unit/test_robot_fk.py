from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from dfp.utils.robot_fk import load_robot_model, resolve_model_source


def write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_detects_format_from_root_not_extension(tmp_path):
    urdf = write(tmp_path / "robot.xml", '<robot name="r"><link name="x"/></robot>')
    mjcf = write(tmp_path / "robot.urdf", '<mujoco model="r"><worldbody/></mujoco>')

    assert resolve_model_source(urdf).model_format == "urdf"
    assert resolve_model_source(mjcf).model_format == "mjcf"
    with pytest.raises(ValueError, match="requested urdf.*root.*mujoco"):
        resolve_model_source(mjcf, requested_format="urdf")


def test_urdf_digest_is_the_file_sha256(tmp_path):
    path = write(tmp_path / "robot.urdf", '<robot name="r"><link name="x"/></robot>')
    resolved = resolve_model_source(path)
    assert resolved.sha256 == hashlib.sha256(path.read_bytes()).hexdigest()
    assert resolved.dependencies == (path.resolve(),)


def test_mjcf_digest_tracks_recursive_includes_but_not_meshes(tmp_path):
    main = write(
        tmp_path / "main.xml",
        '<mujoco><include file="parts/arm.xml"/><asset>'
        '<mesh name="visual" file="visual.stl"/></asset></mujoco>',
    )
    child = write(
        tmp_path / "parts" / "arm.xml",
        '<mujocoinclude><include file="parts/tip.xml"/></mujocoinclude>',
    )
    tip = write(tmp_path / "parts" / "tip.xml", "<mujocoinclude/>")
    mesh = write(tmp_path / "visual.stl", "mesh-v1")

    before = resolve_model_source(main)
    tip.write_text("<mujocoinclude><worldbody/></mujocoinclude>", encoding="utf-8")
    after_include = resolve_model_source(main)
    mesh.write_text("mesh-v2", encoding="utf-8")
    after_mesh = resolve_model_source(main)

    assert before.sha256 != after_include.sha256
    assert after_include.sha256 == after_mesh.sha256
    assert set(after_mesh.dependencies) == {
        main.resolve(),
        child.resolve(),
        tip.resolve(),
    }


def test_nested_mjcf_includes_resolve_against_the_main_file_like_mujoco(tmp_path):
    # MuJoCo resolves every include, nested ones too, against the main file's
    # directory. Hashing the including file's neighbour instead would digest
    # XML the compiler never reads.
    main = write(
        tmp_path / "main.xml",
        '<mujoco><include file="parts/arm.xml"/></mujoco>',
    )
    write(
        tmp_path / "parts" / "arm.xml",
        '<mujocoinclude><include file="hand.xml"/></mujocoinclude>',
    )
    main_relative = write(tmp_path / "hand.xml", "<mujocoinclude/>")
    # A same-directory decoy that the including-file convention would pick up.
    write(
        tmp_path / "parts" / "hand.xml", "<mujocoinclude><worldbody/></mujocoinclude>"
    )

    resolved = resolve_model_source(main)

    assert main_relative.resolve() in resolved.dependencies
    assert (tmp_path / "parts" / "hand.xml").resolve() not in resolved.dependencies

    before = resolved.sha256
    main_relative.write_text("<mujocoinclude><worldbody/></mujocoinclude>", "utf-8")
    assert resolve_model_source(main).sha256 != before


def test_source_errors_are_actionable(tmp_path):
    unknown = write(tmp_path / "unknown.xml", "<scene/>")
    with pytest.raises(ValueError, match="unsupported XML root 'scene'"):
        resolve_model_source(unknown)

    main = write(
        tmp_path / "main.xml",
        '<mujoco><include file="missing.xml"/></mujoco>',
    )
    with pytest.raises(FileNotFoundError, match="missing.xml"):
        resolve_model_source(main)

    a = write(tmp_path / "a.xml", '<mujoco><include file="b.xml"/></mujoco>')
    write(tmp_path / "b.xml", '<mujocoinclude><include file="a.xml"/></mujocoinclude>')
    with pytest.raises(ValueError, match="include cycle"):
        resolve_model_source(a)

    duplicate = write(
        tmp_path / "duplicate.xml",
        '<mujoco><include file="part.xml"/><include file="part.xml"/></mujoco>',
    )
    write(tmp_path / "part.xml", "<mujocoinclude/>")
    with pytest.raises(ValueError, match="duplicate MJCF include path"):
        resolve_model_source(duplicate)


def test_mjcf_duplicate_include_detection_normalizes_parent_aliases(tmp_path):
    (tmp_path / "sub").mkdir()
    main = write(
        tmp_path / "main.xml",
        '<mujoco><include file="part.xml"/>'
        '<include file="sub/../part.xml"/></mujoco>',
    )
    write(tmp_path / "part.xml", "<mujocoinclude/>")

    with pytest.raises(ValueError, match="duplicate MJCF include path 'part.xml'"):
        resolve_model_source(main)


def test_supplied_digest_must_match(tmp_path):
    path = write(tmp_path / "robot.urdf", '<robot name="r"><link name="x"/></robot>')
    with pytest.raises(ValueError, match="sha256 mismatch.*expected 0{64}"):
        resolve_model_source(path, expected_sha256="0" * 64)


CHAIN_URDF = """<robot name="chain">
  <link name="world"/>
  <link name="l1"/>
  <link name="l2"/>
  <link name="ee"/>
  <joint name="joint_a" type="prismatic">
    <parent link="world"/>
    <child link="l1"/>
    <origin xyz="0 0 0" rpy="0 0 0"/>
    <axis xyz="1 0 0"/>
  </joint>
  <joint name="joint_b" type="prismatic">
    <parent link="l1"/>
    <child link="l2"/>
    <origin xyz="0 0 0" rpy="0 0 0"/>
    <axis xyz="0 1 0"/>
  </joint>
  <joint name="joint_c" type="prismatic">
    <parent link="l2"/>
    <child link="ee"/>
    <origin xyz="0 0 0" rpy="0 0 0"/>
    <axis xyz="0 0 1"/>
  </joint>
</robot>
"""


def test_urdf_chain_targets_runs_root_first(tmp_path):
    path = tmp_path / "chain.urdf"
    path.write_text(CHAIN_URDF)
    model = load_robot_model(path, "urdf")

    assert model.chain_targets("ee", "link") == (
        ("world", "link"),
        ("l1", "link"),
        ("l2", "link"),
        ("ee", "link"),
    )


def test_urdf_chain_targets_rejects_unknown_link(tmp_path):
    path = tmp_path / "chain.urdf"
    path.write_text(CHAIN_URDF)
    model = load_robot_model(path, "urdf")

    with pytest.raises(ValueError, match="no link 'nope'"):
        model.chain_targets("nope", "link")
