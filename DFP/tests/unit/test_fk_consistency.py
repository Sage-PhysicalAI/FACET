from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from omegaconf import MISSING

from dfp.cli import main
from dfp.config import resolve_config
from dfp.filters.base import StageStatus
from dfp.filters.fk_consistency import (
    FKConsistencyFilter,
    _validate_config,
    _validate_runtime,
    arm_chain_poses,
    arm_frame_poses,
    sample_indices,
)
from dfp.lerobot.signals import OrientationGroupSpec, SignalSpec, derive_layout
from dfp.utils.robot_fk import resolve_model_source
from dfp.utils.urdf_fk import URDFModel
from tests.support.confighelper import write_configs
from tests.support.v3fixture import build_v3_dataset, simple_episode

# mujoco is an optional dependency; the URDF backend never needs it.
requires_mujoco = pytest.mark.skipif(
    importlib.util.find_spec("mujoco") is None, reason="mujoco not installed"
)

URDF = """<robot name="test">
  <link name="world"/>
  <link name="arm"/>
  <link name="ee"/>
  <joint name="joint_a" type="revolute">
    <parent link="world"/>
    <child link="arm"/>
    <origin xyz="1 0 0" rpy="0 0 0"/>
    <axis xyz="0 0 1"/>
  </joint>
  <joint name="joint_b" type="prismatic">
    <parent link="arm"/>
    <child link="ee"/>
    <origin xyz="0 0 0" rpy="0 0 0"/>
    <axis xyz="1 0 0"/>
  </joint>
</robot>
"""


# Three orthogonal prismatic joints, so the EE position is exactly the joint
# vector. That makes any mix-up in joint ordering visible as a moved EE.
URDF_ORTHOGONAL = """<robot name="orthogonal">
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


MJCF_SLIDE = """<mujoco model="filter">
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


def write_urdf(path: Path) -> Path:
    path.write_text(URDF)
    return path


def fk_config(urdf: Path, *, trans_threshold=0.05, rot_threshold=15.0):
    return {
        "type": "FKConsistencyFilter",
        "not_applicable_policy": "filter",
        "model_path": str(urdf),
        "model_format": "urdf",
        "model_sha256": hashlib.sha256(urdf.read_bytes()).hexdigest(),
        "frame_stride": 1,
        "max_samples": None,
        "min_valid_samples": 1,
        "trans_threshold": trans_threshold,
        "rot_deg_threshold": rot_threshold,
        "filter_on_invalid_samples": True,
        "threshold_statistic": "median",
        "arms": [
            {
                "name": "right",
                "joint_signal": "joint",
                "ee_signal": "ee",
                "joint_dims": [0, 1],
                "model_joint_names": ["joint_a", "joint_b"],
                "joint_order": None,
                "joint_signs": None,
                "ee_link": "ee",
                "ee_target_type": "link",
                "base_link": None,
                "base_target_type": "link",
                "logged_frame": "world",
                "position_dims": [0, 1, 2],
                "rotation_dims": [3, 4, 5],
                "tcp_offset_fk": None,
                "ee_rotation_offset": None,
                "trans_threshold": None,
                "rot_deg_threshold": None,
            }
        ],
    }


def mjcf_filter_config(path: Path) -> dict:
    arm = {
        "joint_dims": [0],
        "model_joint_names": ["joint1"],
        "joint_order": None,
        "joint_signs": None,
        "ee_link": "grasp_site",
        "ee_target_type": "site",
        "base_link": "arm",
        "base_target_type": "body",
        "logged_frame": "base",
        "position_dims": [0, 1, 2],
        "rotation_dims": [3, 4, 5],
        "tcp_offset_fk": None,
        "ee_rotation_offset": None,
        "trans_threshold": None,
        "rot_deg_threshold": None,
    }
    return {
        "type": "FKConsistencyFilter",
        "not_applicable_policy": "filter",
        "model_path": str(path),
        "model_format": "mjcf",
        "model_sha256": resolve_model_source(path).sha256,
        "frame_stride": 1,
        "max_samples": None,
        "min_valid_samples": 2,
        "trans_threshold": 0.02,
        "rot_deg_threshold": 5.0,
        "filter_on_invalid_samples": True,
        "threshold_statistic": "median",
        "arms": [
            dict(
                arm,
                name="left",
                joint_signal="left_joint",
                ee_signal="left_ee",
            ),
            dict(
                arm,
                name="right",
                joint_signal="right_joint",
                ee_signal="right_ee",
            ),
        ],
    }


def mjcf_episode(left=(0.1, 0.2), right=(0.6, 0.7)):
    left_joint = np.asarray(left, dtype=np.float64)[:, None]
    right_joint = np.asarray(right, dtype=np.float64)[:, None]
    zeros = np.zeros((2, 3), dtype=np.float64)
    left_ee = np.hstack([left_joint, np.zeros((2, 1)), np.full((2, 1), 0.1), zeros])
    right_ee = np.hstack([right_joint, np.zeros((2, 1)), np.full((2, 1), 0.1), zeros])
    return SimpleNamespace(
        index=4,
        length=2,
        signals={
            "left_joint": left_joint,
            "right_joint": right_joint,
            "left_ee": left_ee,
            "right_ee": right_ee,
        },
        valid_dims={
            "left_joint": np.ones(1, dtype=bool),
            "right_joint": np.ones(1, dtype=bool),
            "left_ee": np.ones(6, dtype=bool),
            "right_ee": np.ones(6, dtype=bool),
        },
    )


def episode(
    logged_positions: np.ndarray,
    joint_values=(np.pi / 2.0, 0.5),
    rotvec=(0.0, 0.0, np.pi / 2.0),
):
    length = len(logged_positions)
    joints = np.tile(joint_values, (length, 1))
    rotations = np.tile(rotvec, (length, 1))
    return SimpleNamespace(
        index=3,
        length=length,
        signals={"joint": joints, "ee": np.hstack([logged_positions, rotations])},
        valid_dims={
            "joint": np.ones(len(joint_values), dtype=bool),
            "ee": np.ones(6, dtype=bool),
        },
    )


def test_urdf_fk_revolute_and_prismatic_chain(tmp_path):
    model = URDFModel(write_urdf(tmp_path / "robot.urdf"))
    pose = model.pose("ee", {"joint_a": np.pi / 2.0, "joint_b": 0.5})
    assert np.allclose(pose[:3, 3], [1.0, 0.5, 0.0], atol=1e-12)
    assert np.allclose(
        pose[:3, :3],
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
        atol=1e-12,
    )


def test_fk_filter_passes_matching_pose_and_filters_mismatch(tmp_path):
    urdf = write_urdf(tmp_path / "robot.urdf")
    expected = np.tile([1.0, 0.5, 0.0], (5, 1))
    matching = FKConsistencyFilter("fk_consistency", fk_config(urdf))
    passed = matching.evaluate(episode(expected))
    assert passed.status is StageStatus.PASS
    assert passed.metrics["arms"]["right"]["trans_l2_median"] < 1e-12

    shifted = expected + [0.1, 0.0, 0.0]
    filtered = matching.evaluate(episode(shifted))
    assert filtered.status is StageStatus.FILTER
    assert filtered.metrics["filter_reasons"] == ["right:trans_median>0.05"]


@requires_mujoco
def test_mjcf_filter_uses_independent_contexts_for_same_joint_names(tmp_path):
    path = tmp_path / "yam.xml"
    path.write_text(MJCF_SLIDE, encoding="utf-8")
    filt = FKConsistencyFilter("fk_consistency", mjcf_filter_config(path))

    assert filt.contexts["left"] is not filt.contexts["right"]
    assert filt.contexts["left"].model is filt.model.model
    assert filt.contexts["right"].model is filt.model.model
    result = filt.evaluate(mjcf_episode())

    assert result.status is StageStatus.PASS
    assert result.metrics["model_format"] == "mjcf"
    assert result.metrics["arms"]["left"]["valid_samples"] == 2
    assert result.metrics["arms"]["right"]["valid_samples"] == 2


@requires_mujoco
def test_invalid_left_arm_does_not_suppress_right_metrics(tmp_path):
    path = tmp_path / "yam.xml"
    path.write_text(MJCF_SLIDE, encoding="utf-8")
    sample = mjcf_episode()
    sample.signals["left_joint"][0, 0] = np.nan

    result = FKConsistencyFilter("fk_consistency", mjcf_filter_config(path)).evaluate(
        sample
    )

    assert result.status is StageStatus.FILTER
    assert "left:invalid_samples" in result.metrics["filter_reasons"]
    assert result.metrics["arms"]["right"]["status"] == "pass"
    assert result.metrics["arms"]["right"]["valid_samples"] == 2


@requires_mujoco
@pytest.mark.parametrize(
    ("model_text", "configure", "diagnostics"),
    [
        (
            "<mujoco><worldbody><bad/></worldbody></mujoco>",
            lambda config: None,
            ("MuJoCo failed to compile MJCF", "unrecognized element"),
        ),
        (
            MJCF_SLIDE,
            lambda config: config["arms"][0].__setitem__(
                "model_joint_names", ["missing_joint"]
            ),
            ("MJCF has no joint 'missing_joint'",),
        ),
        (
            MJCF_SLIDE,
            lambda config: config["arms"][0].__setitem__("ee_link", "missing_site"),
            ("MJCF has no site 'missing_site'",),
        ),
    ],
)
def test_mjcf_startup_errors_include_stage_context_and_preserve_cause(
    tmp_path, model_text, configure, diagnostics
):
    path = tmp_path / "robot.xml"
    path.write_text(model_text, encoding="utf-8")
    config = mjcf_filter_config(path)
    configure(config)

    with pytest.raises(ValueError) as caught:
        FKConsistencyFilter("fk_gate", config)

    assert str(caught.value).startswith("fk_gate:")
    assert str(path) in str(caught.value)
    assert all(diagnostic in str(caught.value) for diagnostic in diagnostics)
    assert isinstance(caught.value.__cause__, ValueError)


@requires_mujoco
def test_mjcf_filter_applies_translation_and_rotation_thresholds(tmp_path):
    path = tmp_path / "yam.xml"
    path.write_text(MJCF_SLIDE, encoding="utf-8")
    sample = mjcf_episode()
    sample.signals["right_ee"][:, 0] += 0.03

    result = FKConsistencyFilter("fk_consistency", mjcf_filter_config(path)).evaluate(
        sample
    )

    assert result.status is StageStatus.FILTER
    assert result.metrics["filter_reasons"] == ["right:trans_median>0.02"]

    rotated = mjcf_episode()
    rotated.signals["right_ee"][:, 5] = np.deg2rad(6.0)
    result = FKConsistencyFilter("fk_consistency", mjcf_filter_config(path)).evaluate(
        rotated
    )

    assert result.status is StageStatus.FILTER
    assert result.metrics["filter_reasons"] == ["right:rot_median>5.0"]


def test_fk_sampling_covers_the_whole_episode():
    assert sample_indices(10, 1, 3).tolist() == [0, 4, 9]
    assert sample_indices(10, 2, None).tolist() == [0, 2, 4, 6, 8]
    # A single sample represents the episode instead of pinning to its head.
    assert sample_indices(100, 1, 1).tolist() == [49]
    assert sample_indices(1, 1, 1).tolist() == [0]
    # Interior points round to the nearest frame rather than truncating early.
    assert sample_indices(11, 1, 4).tolist() == [0, 3, 7, 10]


def test_joint_order_indexes_source_dims_not_target_positions(tmp_path):
    urdf = tmp_path / "orthogonal.urdf"
    urdf.write_text(URDF_ORTHOGONAL)
    config = fk_config(urdf)
    arm = config["arms"][0]
    arm["joint_dims"] = [0, 1, 2]
    arm["model_joint_names"] = ["joint_a", "joint_b", "joint_c"]
    # model_joint_names[i] describes joint_dims[joint_order[i]], so joint_a takes
    # dim 1, joint_b takes dim 2 and joint_c takes dim 0. Reading joint_order the
    # other way round -- as target positions -- would yield [0.3, 0.1, 0.2].
    arm["joint_order"] = [1, 2, 0]
    expected = np.tile([0.2, 0.3, 0.1], (4, 1))

    result = FKConsistencyFilter("fk_consistency", config).evaluate(
        episode(expected, joint_values=(0.1, 0.2, 0.3), rotvec=(0.0, 0.0, 0.0))
    )

    assert result.status is StageStatus.PASS
    assert result.metrics["arms"]["right"]["trans_l2_median"] < 1e-12


def test_joint_signs_scale_reordered_positions_not_raw_dims(tmp_path):
    urdf = write_urdf(tmp_path / "robot.urdf")
    config = fk_config(urdf)
    config["arms"][0]["joint_order"] = [1, 0]
    # After reordering, position 0 holds the revolute joint. Negating position 0
    # must cancel the sign flip on that joint; applying the signs before the
    # reorder would instead negate the prismatic value and move the EE.
    config["arms"][0]["joint_signs"] = [-1.0, 1.0]
    expected = np.tile([1.0, 0.5, 0.0], (5, 1))

    result = FKConsistencyFilter("fk_consistency", config).evaluate(
        episode(expected, joint_values=(0.5, -np.pi / 2.0))
    )

    assert result.status is StageStatus.PASS
    assert result.metrics["arms"]["right"]["trans_l2_median"] < 1e-12


def declare_ee_pose_signal(config_root: Path) -> None:
    """Give the FK stage an EE signal whose rotation dims are a rotvec group.

    rotation_dims must name an orientation group's canonical output, so a bare
    passthrough signal is not a legal EE source.
    """
    dataset_yaml = config_root / "datasets" / "ds.yaml"
    text = dataset_yaml.read_text(encoding="utf-8")
    if "ee_pose:" in text:
        return
    dataset_yaml.write_text(
        text.replace(
            "  action: {source_key: action}\n",
            "  action: {source_key: action}\n"
            "  ee_pose:\n"
            "    source_key: observation.state\n"
            "    orientation:\n"
            "      - dims: [3, 4, 5]\n"
            "        representation: rotvec\n"
            "        unit: rad\n"
            "        output_name: ee\n",
        ),
        encoding="utf-8",
    )


def write_fk_yaml(
    path: Path, urdf_name: str, *, model_block: str | None = None, arm_extra: str = ""
) -> Path:
    declare_ee_pose_signal(path.parent.parent)
    model = f"model_path: {urdf_name}" if model_block is None else model_block
    path.write_text(f"""type: FKConsistencyFilter
not_applicable_policy: filter
{model}
frame_stride: 1
max_samples: 4
min_valid_samples: 1
trans_threshold: 1000000.0
rot_deg_threshold: 180.0
filter_on_invalid_samples: false
arms:
  - name: right
    joint_signal: state
    ee_signal: ee_pose
    joint_dims: [0]
    model_joint_names: [joint_a]
    joint_order: null
    joint_signs: null
    ee_link: ee
    base_link: null
    logged_frame: world
    position_dims: [0, 1, 2]
    rotation_dims: [3, 4, 5]
    tcp_offset_fk: null
    trans_threshold: null
    rot_deg_threshold: null
{arm_extra or "    ee_rotation_offset: null"}
""")
    return path


FK_PIPELINE = """pipeline:
  - group: default
    stages:
      sudden_change: {type: SuddenChangeFilter, config: ../filters/sudden_change.yaml}
      motionless: {type: MotionlessTrimFilter, config: ../filters/motionless.yaml}
      trend_alignment: {type: TrendAlignmentFilter, config: ../filters/trend_alignment.yaml}
  - group: fk
    stages:
      fk_consistency: {type: FKConsistencyFilter, config: ../filters/fk.yaml}
"""


def point_dataset_at(run_yaml: Path, ds_root: Path) -> None:
    dataset_yaml = run_yaml.parent.parent / "datasets" / "ds.yaml"
    dataset_yaml.write_text(
        dataset_yaml.read_text().replace("/nonexistent/synth_ds", str(ds_root))
    )


def test_pipeline_group_declares_fk_last_and_publishes_metrics(tmp_path):
    ds_root = tmp_path / "dataset"
    ds_root.mkdir()
    build_v3_dataset(ds_root, [simple_episode(0, T=60)])

    baseline_yaml = Path(write_configs(tmp_path / "baseline"))
    run_yaml = Path(write_configs(tmp_path / "cfg", pipeline_yaml=FK_PIPELINE))
    point_dataset_at(baseline_yaml, ds_root)
    point_dataset_at(run_yaml, ds_root)
    output_root = tmp_path / "out"
    run_yaml.write_text(run_yaml.read_text().replace("/tmp/out", str(output_root)))

    # A relative model_path resolves against the filter YAML's own directory,
    # not the run YAML's and not the process working directory.
    filters_dir = run_yaml.parent.parent / "filters"
    urdf = write_urdf(filters_dir / "robot.urdf")
    write_fk_yaml(filters_dir / "fk.yaml", urdf.name)

    with_fk = resolve_config(str(run_yaml))
    without_fk = resolve_config(str(baseline_yaml))
    assert [group.name for group in with_fk.groups][-1] == "fk"
    assert [stage.name for stage in with_fk.iter_stages()][-1] == "fk_consistency"
    assert with_fk.resolved_snapshot != without_fk.resolved_snapshot
    assert (
        next(
            stage for stage in with_fk.iter_stages() if stage.name == "fk_consistency"
        ).config["model_sha256"]
        == hashlib.sha256(urdf.read_bytes()).hexdigest()
    )

    assert main(["run", "--config", str(run_yaml), "--output", str(output_root)]) == 0
    episodes_path = output_root / "synth_ds" / "episodes.jsonl"
    row = json.loads(episodes_path.read_text(encoding="utf-8").splitlines()[0])
    fk_stage = row["stages"]["fk_consistency"]
    assert fk_stage["status"] == "pass"
    assert fk_stage["slices"][0]["metrics"]["model_sha256"]
    assert row["groups"][-1]["group"] == "fk"


def test_replacing_the_urdf_in_place_changes_the_resolved_config(tmp_path):
    run_yaml = Path(write_configs(tmp_path / "cfg", pipeline_yaml=FK_PIPELINE))
    filters_dir = run_yaml.parent.parent / "filters"
    urdf = write_urdf(filters_dir / "robot.urdf")
    write_fk_yaml(filters_dir / "fk.yaml", urdf.name)

    before = resolve_config(str(run_yaml)).resolved_snapshot
    urdf.write_text(URDF.replace('xyz="1 0 0"', 'xyz="2 0 0"'))
    after = resolve_config(str(run_yaml)).resolved_snapshot

    assert before != after


def test_urdf_common_contract_rejects_non_link_target(tmp_path):
    model = URDFModel(write_urdf(tmp_path / "robot.urdf"))
    with pytest.raises(ValueError, match="URDF target type must be auto\\|link"):
        model.validate_target("ee", "body")


URDF_BIMANUAL = """<robot name="bimanual">
  <link name="torso"/>
  <link name="left_hand"/>
  <link name="right_hand"/>
  <joint name="left_joint" type="revolute">
    <parent link="torso"/>
    <child link="left_hand"/>
    <origin xyz="0 1 0" rpy="0 0 0"/>
    <axis xyz="0 0 1"/>
  </joint>
  <joint name="right_joint" type="revolute">
    <parent link="torso"/>
    <child link="right_hand"/>
    <origin xyz="0 -1 0" rpy="0 0 0"/>
    <axis xyz="0 0 1"/>
  </joint>
</robot>
"""


MJCF_BIMANUAL = """<mujoco model="bimanual">
  <worldbody>
    <body name="torso">
      <body name="left_hand" pos="0 1 0">
        <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
        <joint name="left_joint" type="slide" axis="1 0 0"/>
        <site name="left_site"/>
      </body>
      <body name="right_hand" pos="0 -1 0">
        <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
        <joint name="right_joint" type="slide" axis="1 0 0"/>
        <site name="right_site"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""


def validate(config: dict) -> None:
    _validate_config("fk", config, {"joint": object(), "ee": object()})


def layouts_with_rotvec_group(with_group: bool = True) -> dict:
    groups = [OrientationGroupSpec(dims=[3, 4, 5], representation="rpy")]
    ee_spec = SignalSpec(source_key="ee", orientation=groups if with_group else [])
    return {
        "joint": derive_layout(SignalSpec(source_key="joint"), ["j0.x", "j1.x"]),
        "ee": derive_layout(ee_spec, [f"pose{i}" for i in range(6)]),
    }


def test_config_validation_rejects_omitted_mandatory_arm_fields(tmp_path):
    config = fk_config(write_urdf(tmp_path / "robot.urdf"))
    # strict_merge resolves an omitted mandatory field to the '???' sentinel.
    config["arms"][0]["ee_link"] = MISSING

    with pytest.raises(ValueError, match=r"arms\[0\]: ee_link is required"):
        validate(config)


def test_config_validation_rejects_unreachable_sample_budgets(tmp_path):
    config = fk_config(write_urdf(tmp_path / "robot.urdf"))
    config["max_samples"] = 4
    config["min_valid_samples"] = 8

    with pytest.raises(ValueError, match="max_samples must be >= min_valid_samples"):
        validate(config)


def test_config_validation_rejects_offsets_that_are_not_rotations(tmp_path):
    config = fk_config(write_urdf(tmp_path / "robot.urdf"))
    config["arms"][0]["ee_rotation_offset"] = [[0.0] * 3] * 3

    with pytest.raises(ValueError, match="proper rotation matrix"):
        validate(config)

    # A reflection has orthonormal columns but determinant -1.
    config["arms"][0]["ee_rotation_offset"] = [[-1, 0, 0], [0, 1, 0], [0, 0, 1]]
    with pytest.raises(ValueError, match="proper rotation matrix"):
        validate(config)

    # Integer entries are legal for a genuine rotation.
    config["arms"][0]["ee_rotation_offset"] = [[0, 1, 0], [-1, 0, 0], [0, 0, 1]]
    validate(config)


def test_integer_rotation_offset_survives_config_resolution(tmp_path):
    run_yaml = Path(write_configs(tmp_path / "cfg", pipeline_yaml=FK_PIPELINE))
    filters_dir = run_yaml.parent.parent / "filters"
    urdf = write_urdf(filters_dir / "robot.urdf")
    write_fk_yaml(
        filters_dir / "fk.yaml",
        urdf.name,
        arm_extra="    ee_rotation_offset: [[0, 1, 0], [-1, 0, 0], [0, 0, 1]]",
    )

    stage = next(
        item
        for item in resolve_config(str(run_yaml)).iter_stages()
        if item.name == "fk_consistency"
    )

    assert stage.config["arms"][0]["ee_rotation_offset"] == [
        [0, 1, 0],
        [-1, 0, 0],
        [0, 0, 1],
    ]


def test_runtime_validation_requires_rotation_dims_to_be_a_rotvec_group(tmp_path):
    config = fk_config(write_urdf(tmp_path / "robot.urdf"))

    _validate_runtime("fk", config, layouts_with_rotvec_group())

    with pytest.raises(ValueError, match="canonical rotvec output"):
        _validate_runtime("fk", config, layouts_with_rotvec_group(with_group=False))


def test_joints_off_the_chain_to_the_target_are_rejected(tmp_path):
    urdf = tmp_path / "bimanual.urdf"
    urdf.write_text(URDF_BIMANUAL)
    config = fk_config(urdf)
    config["model_sha256"] = hashlib.sha256(urdf.read_bytes()).hexdigest()
    arm = config["arms"][0]
    arm["joint_dims"] = [0]
    arm["model_joint_names"] = ["left_joint"]
    # A one-word slip when duplicating the left arm block into the right one.
    arm["ee_link"] = "right_hand"

    with pytest.raises(ValueError, match="not on the chain to 'right_hand'"):
        FKConsistencyFilter("fk_consistency", config)


@requires_mujoco
def test_mjcf_joints_that_cannot_move_the_target_are_rejected(tmp_path):
    path = tmp_path / "bimanual.xml"
    path.write_text(MJCF_BIMANUAL, encoding="utf-8")
    config = mjcf_filter_config(path)
    for arm in config["arms"]:
        arm["model_joint_names"] = ["left_joint"]
        arm["ee_link"] = "right_site"
        arm["base_link"] = "torso"

    with pytest.raises(ValueError, match="do not move 'right_site'"):
        FKConsistencyFilter("fk_consistency", config)


def test_an_arm_without_evidence_does_not_filter_the_episode(tmp_path):
    config = fk_config(write_urdf(tmp_path / "robot.urdf"))
    config["filter_on_invalid_samples"] = False
    config["arms"] = [
        dict(config["arms"][0], name="left"),
        dict(config["arms"][0], name="right", joint_signal="joint2", ee_signal="ee2"),
    ]
    sample = episode(np.tile([1.0, 0.5, 0.0], (5, 1)))
    sample.signals["joint2"] = sample.signals["joint"].copy()
    # The right EE was never instrumented.
    sample.signals["ee2"] = np.full_like(sample.signals["ee"], np.nan)
    sample.valid_dims["joint2"] = sample.valid_dims["joint"].copy()
    sample.valid_dims["ee2"] = np.ones(6, dtype=bool)

    result = FKConsistencyFilter("fk_consistency", config).evaluate(sample)

    # Missing evidence on one arm is not-applicable, not a filter reason, so
    # not_applicable_policy stays in charge of the episode.
    assert result.status is StageStatus.PASS
    assert result.metrics["filter_reasons"] == []
    assert result.metrics["arms"]["left"]["status"] == "pass"
    right = result.metrics["arms"]["right"]
    assert right["status"] == "not_applicable"
    assert right["na_reasons"] == ["insufficient_valid_samples"]


def test_an_arm_without_evidence_does_not_filter_the_episode_by_default(tmp_path):
    # Same setup as test_an_arm_without_evidence_does_not_filter_the_episode,
    # but leaves filter_on_invalid_samples at its schema default (True): an
    # uninstrumented arm's zero valid samples must not surface as
    # invalid_samples, or it would filter the episode despite the other arm
    # matching FK perfectly.
    config = fk_config(write_urdf(tmp_path / "robot.urdf"))
    config["arms"] = [
        dict(config["arms"][0], name="left"),
        dict(config["arms"][0], name="right", joint_signal="joint2", ee_signal="ee2"),
    ]
    sample = episode(np.tile([1.0, 0.5, 0.0], (5, 1)))
    sample.signals["joint2"] = sample.signals["joint"].copy()
    # The right EE was never instrumented.
    sample.signals["ee2"] = np.full_like(sample.signals["ee"], np.nan)
    sample.valid_dims["joint2"] = sample.valid_dims["joint"].copy()
    sample.valid_dims["ee2"] = np.ones(6, dtype=bool)

    result = FKConsistencyFilter("fk_consistency", config).evaluate(sample)

    assert result.status is StageStatus.PASS
    assert result.metrics["filter_reasons"] == []
    right = result.metrics["arms"]["right"]
    assert right["status"] == "not_applicable"
    assert right["na_reasons"] == ["insufficient_valid_samples"]


def test_a_pinned_digest_resolves_the_config_without_the_asset(tmp_path):
    run_yaml = Path(write_configs(tmp_path / "cfg", pipeline_yaml=FK_PIPELINE))
    filters_dir = run_yaml.parent.parent / "filters"
    urdf = write_urdf(filters_dir / "robot.urdf")
    digest = hashlib.sha256(urdf.read_bytes()).hexdigest()
    write_fk_yaml(
        filters_dir / "fk.yaml",
        urdf.name,
        model_block=(
            f"model_path: {urdf.name}\nmodel_format: urdf\nmodel_sha256: {digest}"
        ),
    )

    before = resolve_config(str(run_yaml)).resolved_snapshot
    # Aggregation re-resolves a finished run on a host without the asset.
    urdf.unlink()
    after = resolve_config(str(run_yaml))

    assert after.resolved_snapshot == before
    assert after is not None


def test_an_unpinned_missing_model_reports_how_to_resolve_it(tmp_path):
    run_yaml = Path(write_configs(tmp_path / "cfg", pipeline_yaml=FK_PIPELINE))
    filters_dir = run_yaml.parent.parent / "filters"
    urdf = write_urdf(filters_dir / "robot.urdf")
    write_fk_yaml(filters_dir / "fk.yaml", urdf.name)
    urdf.unlink()

    with pytest.raises(FileNotFoundError, match="pin model_format and model_sha256"):
        resolve_config(str(run_yaml))


def test_a_config_without_model_path_is_rejected(tmp_path):
    run_yaml = Path(write_configs(tmp_path / "cfg", pipeline_yaml=FK_PIPELINE))
    filters_dir = run_yaml.parent.parent / "filters"
    write_urdf(filters_dir / "robot.urdf")
    write_fk_yaml(
        filters_dir / "fk.yaml", "robot.urdf", model_block="model_format: urdf"
    )

    with pytest.raises(ValueError, match="requires model_path"):
        resolve_config(str(run_yaml))


def test_resolved_urdf_config_exposes_canonical_model_metrics(tmp_path):
    run_yaml = Path(write_configs(tmp_path / "cfg", pipeline_yaml=FK_PIPELINE))
    filters_dir = run_yaml.parent.parent / "filters"
    urdf = write_urdf(filters_dir / "robot.urdf")
    write_fk_yaml(filters_dir / "fk.yaml", urdf.name)
    stage = next(
        item
        for item in resolve_config(str(run_yaml)).iter_stages()
        if item.name == "fk_consistency"
    )
    assert stage.config["model_format"] == "urdf"
    assert stage.config["model_path"] == str(urdf.resolve())
    assert stage.config["model_sha256"] == hashlib.sha256(urdf.read_bytes()).hexdigest()


def test_threshold_statistic_defaults_to_median_when_omitted(tmp_path):
    # Every pre-existing FK config omits threshold_statistic and relies on the
    # schema default to keep comparing against the error median; a silent
    # default flip would silently tighten every non-ABC FK config.
    run_yaml = Path(write_configs(tmp_path / "cfg", pipeline_yaml=FK_PIPELINE))
    filters_dir = run_yaml.parent.parent / "filters"
    urdf = write_urdf(filters_dir / "robot.urdf")
    write_fk_yaml(filters_dir / "fk.yaml", urdf.name)
    stage = next(
        item
        for item in resolve_config(str(run_yaml)).iter_stages()
        if item.name == "fk_consistency"
    )
    assert stage.config["threshold_statistic"] == "median"


def one_frame_off_episode(offset=0.1, bad_frame=2):
    """Five frames matching FK exactly except one, so median stays clean."""
    expected = np.tile([1.0, 0.5, 0.0], (5, 1))
    expected[bad_frame] = expected[bad_frame] + [offset, 0.0, 0.0]
    return episode(expected)


def test_threshold_statistic_median_and_max_disagree_on_one_bad_frame(tmp_path):
    urdf = write_urdf(tmp_path / "robot.urdf")
    sample = one_frame_off_episode()

    median_config = fk_config(urdf)
    median_result = FKConsistencyFilter("fk", median_config).evaluate(sample)

    # Four of five sampled frames match exactly, so the median hides the outlier.
    assert median_result.status is StageStatus.PASS
    assert median_result.metrics["arms"]["right"]["trans_l2_median"] < 1e-12
    assert median_result.metrics["arms"]["right"]["trans_l2_max"] > 0.05

    max_config = fk_config(urdf)
    max_config["threshold_statistic"] = "max"
    max_result = FKConsistencyFilter("fk", max_config).evaluate(one_frame_off_episode())

    assert max_result.status is StageStatus.FILTER
    assert max_result.metrics["filter_reasons"] == ["right:trans_max>0.05"]
    assert max_result.metrics["threshold_statistic"] == "max"


def test_max_statistic_catches_a_single_rotation_outlier(tmp_path):
    urdf = write_urdf(tmp_path / "robot.urdf")
    sample = episode(np.tile([1.0, 0.5, 0.0], (5, 1)))
    # joint_a = pi/2 puts FK at exactly rotvec (0, 0, pi/2); skew one frame.
    sample.signals["ee"][2, 5] = np.pi / 2.0 + np.deg2rad(20.0)

    config = fk_config(urdf)
    config["threshold_statistic"] = "max"
    result = FKConsistencyFilter("fk", config).evaluate(sample)

    assert result.status is StageStatus.FILTER
    assert result.metrics["filter_reasons"] == ["right:rot_max>15.0"]


def test_per_arm_threshold_overrides_apply_under_max_statistic(tmp_path):
    urdf = write_urdf(tmp_path / "robot.urdf")
    config = fk_config(urdf)
    config["threshold_statistic"] = "max"
    # The filter-level 0.05 m / 15 deg would filter both spikes, so if either
    # override were ignored the episode would come back FILTER.
    config["arms"][0]["trans_threshold"] = 0.2
    config["arms"][0]["rot_deg_threshold"] = 30.0
    sample = one_frame_off_episode()
    sample.signals["ee"][2, 5] = np.pi / 2.0 + np.deg2rad(20.0)

    result = FKConsistencyFilter("fk", config).evaluate(sample)

    assert result.status is StageStatus.PASS
    arm = result.metrics["arms"]["right"]
    assert arm["trans_threshold"] == 0.2
    assert arm["rot_deg_threshold"] == 30.0
    assert arm["trans_l2_max"] > 0.05
    assert arm["rot_deg_max"] > 15.0


def test_unknown_threshold_statistic_is_rejected(tmp_path):
    config = fk_config(write_urdf(tmp_path / "robot.urdf"))
    config["threshold_statistic"] = "mean"

    with pytest.raises(ValueError, match="threshold_statistic must be median\\|max"):
        validate(config)


def test_missing_evidence_is_not_applicable_under_both_statistics(tmp_path):
    urdf = write_urdf(tmp_path / "robot.urdf")
    for statistic in ("median", "max"):
        config = fk_config(urdf)
        config["threshold_statistic"] = statistic
        sample = episode(np.tile([1.0, 0.5, 0.0], (5, 1)))
        sample.valid_dims["ee"][3] = False

        result = FKConsistencyFilter("fk", config).evaluate(sample)

        assert result.status is StageStatus.NOT_APPLICABLE
        assert result.metrics["na_reason"] == "insufficient_valid_samples"


def test_arm_frame_poses_match_the_filter_loop(tmp_path):
    # URDF_ORTHOGONAL rather than write_urdf's revolute+prismatic fixture: its
    # two mapped joints are pure +x/+y slides, so FK reproduces the row without
    # trigonometry making the expected pose illegible.
    urdf = tmp_path / "robot.urdf"
    urdf.write_text(URDF_ORTHOGONAL)
    config = fk_config(urdf)
    filt = FKConsistencyFilter("fk", config)
    arm = filt.config["arms"][0]
    joint_row = np.array([0.3, -0.2])
    ee_row = np.array([0.3, -0.2, 0.0, 0.0, 0.0, 0.0])

    fk_pose, logged_pose = arm_frame_poses(
        filt.model, filt.contexts["right"], arm, joint_row, ee_row
    )

    # joint_a slides along +x and joint_b along +y, so FK reproduces the row.
    assert fk_pose[:3, 3] == pytest.approx([0.3, -0.2, 0.0])
    assert logged_pose[:3, 3] == pytest.approx([0.3, -0.2, 0.0])
    assert fk_pose[:3, :3] == pytest.approx(np.eye(3))


def test_arm_chain_poses_cover_every_chain_frame(tmp_path):
    urdf = tmp_path / "robot.urdf"
    urdf.write_text(URDF_ORTHOGONAL)
    config = fk_config(urdf)
    filt = FKConsistencyFilter("fk", config)
    arm = filt.config["arms"][0]
    joint_row = np.array([0.3, -0.2])
    ee_row = np.array([0.3, -0.2, 0.0, 0.0, 0.0, 0.0])
    arm_frame_poses(filt.model, filt.contexts["right"], arm, joint_row, ee_row)

    poses = arm_chain_poses(filt.model, filt.contexts["right"], arm)

    # world, l1, l2, ee -- the root stays at the origin, l1 carries only the
    # +x slide, l2 carries both, and ee matches l2 exactly since joint_c
    # (l2 -> ee) is not driven. Checking every frame catches a swap or
    # duplication of an interior link that len() and the endpoints would miss.
    assert len(poses) == 4
    assert poses[0][:3, 3] == pytest.approx([0.0, 0.0, 0.0])
    assert poses[1][:3, 3] == pytest.approx([0.3, 0.0, 0.0])
    assert poses[2][:3, 3] == pytest.approx([0.3, -0.2, 0.0])
    assert poses[-1][:3, 3] == pytest.approx([0.3, -0.2, 0.0])


@requires_mujoco
def test_arm_chain_poses_are_relative_to_the_base_link(tmp_path):
    path = tmp_path / "yam.xml"
    path.write_text(MJCF_SLIDE, encoding="utf-8")
    filt = FKConsistencyFilter("fk_consistency", mjcf_filter_config(path))
    arm = filt.config["arms"][0]
    joint_row = np.array([0.4])
    ee_row = np.array([0.4, 0.0, 0.1, 0.0, 0.0, 0.0])
    arm_frame_poses(filt.model, filt.contexts[arm["name"]], arm, joint_row, ee_row)

    poses = arm_chain_poses(filt.model, filt.contexts[arm["name"]], arm)

    # logged_frame: base means every chain pose is relative to the "arm" body,
    # not world. The "arm" body sits at world pos (1, 2, 3), so a world-frame
    # leak in the base-branch matrix multiply would show up here as the chain
    # root landing at (1, 2, 3) instead of at the origin.
    assert len(poses) == 3
    assert poses[0][:3, 3] == pytest.approx([0.0, 0.0, 0.0])
    assert poses[-1][:3, 3] == pytest.approx([0.4, 0.0, 0.1])


def test_sample_indices_is_public():
    assert sample_indices(10, 1, 3).tolist() == [0, 4, 9]
