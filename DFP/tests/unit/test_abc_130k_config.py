import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from dfp.config import resolve_config
from dfp.filters.base import StageStatus
from dfp.filters.fk_consistency import FKConsistencyFilter
from dfp.lerobot.signals import derive_layout
from dfp.runner.pipeline import RuntimeGroup, evaluate_episode

REPO = Path(__file__).parent.parent.parent
CONFIG = REPO / "configs" / "runs" / "abc_130k_v3_full.yaml"

# Resolving the config only parses XML; evaluating the YAM model needs MuJoCo,
# which is an optional dependency.
requires_mujoco = pytest.mark.skipif(
    importlib.util.find_spec("mujoco") is None, reason="mujoco not installed"
)


def test_full_config_uses_all_named_numeric_signals():
    cfg = resolve_config(str(CONFIG))
    signals = cfg.dataset["signals"]
    assert len(signals) == 16
    assert all(
        spec.source_key not in {"observation.state", "action"}
        for spec in signals.values()
    )
    assert signals["state_left_joint_effort"].roles == ["other"] * 6
    assert signals["state_right_joint_effort"].roles == ["other"] * 6


def test_ee_layout_converts_rpy_to_rotvec():
    cfg = resolve_config(str(CONFIG))
    spec = cfg.dataset["signals"]["state_left_ee_pose"]
    layout = derive_layout(spec, [f"col{i}" for i in range(6)])
    assert layout.final_roles == [
        "ee_pos",
        "ee_pos",
        "ee_pos",
        "ee_rot",
        "ee_rot",
        "ee_rot",
    ]
    assert layout.groups[0]["representation"] == "rpy"
    assert layout.groups[0]["unit"] == "rad"


def test_full_filter_inputs_and_comparisons():
    cfg = resolve_config(str(CONFIG))
    stages = {stage.name: stage for stage in cfg.iter_stages()}

    effort_signals = {
        "state_left_joint_effort",
        "state_right_joint_effort",
    }
    sudden_inputs = set(stages["sudden_change"].config["inputs"])
    assert len(sudden_inputs) == 14
    assert sudden_inputs.isdisjoint(effort_signals)

    motionless_inputs = stages["motionless"].config["inputs"]
    assert len(motionless_inputs["score"]) == 4
    assert effort_signals <= set(motionless_inputs["diagnostic"])

    comparisons = stages["trend_alignment"].config["comparisons"]
    assert [item["name"] for item in comparisons] == [
        "left_joint_abs",
        "right_joint_abs",
        "left_gripper_abs",
        "right_gripper_abs",
        "left_ee_abs",
        "right_ee_abs",
    ]
    # Single-arm tasks leave one arm static; a fully static mandatory arm must
    # keep the episode instead of resolving through not_applicable_policy.
    by_name = {item["name"]: item for item in comparisons}
    for name in ("left_joint_abs", "right_joint_abs", "left_ee_abs", "right_ee_abs"):
        assert by_name[name]["not_applicable_policy"] == "filter"
        assert by_name[name]["low_motion_policy"] == "keep"


def test_full_config_enables_approved_yam_fk_last():
    cfg = resolve_config(str(CONFIG))
    assert [group.name for group in cfg.groups] == ["trim", "quality", "fk"]
    stage = {item.name: item for item in cfg.iter_stages()}["fk_consistency"]
    fk = stage.config
    assert fk["not_applicable_policy"] == "filter"
    assert fk["model_format"] == "mjcf"
    assert fk["model_path"] == str(
        (REPO / "assets" / "robots" / "yam" / "yam_fk.xml").resolve()
    )
    assert fk["frame_stride"] == 3
    assert fk["max_samples"] == 64
    assert fk["min_valid_samples"] == 1
    # Every sampled frame must stay within threshold, not just the median one.
    assert fk["threshold_statistic"] == "max"
    assert fk["trans_threshold"] == 0.02
    assert fk["rot_deg_threshold"] == 5.0
    # One valid sample counts as evidence, so a single unusable frame must not
    # discard an episode whose remaining sampled frames all agree with FK.
    assert fk["filter_on_invalid_samples"] is False
    # Pinned so aggregate can re-resolve this run without the asset present.
    assert fk["model_sha256"] == (
        "8b351185be95b11193a4d65682faf99795d62c09350e3424aa82ba9c5251e245"
    )
    assert [arm["name"] for arm in fk["arms"]] == ["left", "right"]
    for arm in fk["arms"]:
        assert arm["joint_dims"] == [0, 1, 2, 3, 4, 5]
        assert arm["model_joint_names"] == [
            "joint1",
            "joint2",
            "joint3",
            "joint4",
            "joint5",
            "joint6",
        ]
        assert arm["joint_order"] is None
        assert arm["joint_signs"] is None
        assert arm["ee_link"] == "grasp_site"
        assert arm["ee_target_type"] == "site"
        assert arm["base_link"] == "arm"
        assert arm["base_target_type"] == "body"
        assert arm["logged_frame"] == "base"
        assert arm["position_dims"] == [0, 1, 2]
        assert arm["rotation_dims"] == [3, 4, 5]
        assert arm["tcp_offset_fk"] is None
        assert arm["ee_rotation_offset"] is None
        assert arm["trans_threshold"] is None
        assert arm["rot_deg_threshold"] is None
    assert fk["arms"][0]["joint_signal"] == "state_left_joint_position"
    assert fk["arms"][0]["ee_signal"] == "state_left_ee_pose"
    assert fk["arms"][1]["joint_signal"] == "state_right_joint_position"
    assert fk["arms"][1]["ee_signal"] == "state_right_ee_pose"


def yam_episode(length=24):
    joints = np.zeros((length, 6), dtype=np.float64)
    ee = np.tile(
        [0.245, 0.0, 0.164, 0.0, np.pi / 2.0, 0.0],
        (length, 1),
    )
    return SimpleNamespace(
        index=8,
        length=length,
        signals={
            "state_left_joint_position": joints.copy(),
            "state_right_joint_position": joints.copy(),
            "state_left_ee_pose": ee.copy(),
            "state_right_ee_pose": ee.copy(),
        },
        valid_dims={
            "state_left_joint_position": np.ones(6, dtype=bool),
            "state_right_joint_position": np.ones(6, dtype=bool),
            "state_left_ee_pose": np.ones(6, dtype=bool),
            "state_right_ee_pose": np.ones(6, dtype=bool),
        },
        preprocess_metrics={"signals": {}},
    )


def abc_fk_filter():
    cfg = resolve_config(str(CONFIG))
    stage = {item.name: item for item in cfg.iter_stages()}["fk_consistency"]
    return FKConsistencyFilter("fk_consistency", stage.config)


@requires_mujoco
def test_abc_yam_fk_keeps_match_and_filters_pose_errors():
    filt = abc_fk_filter()
    assert filt.evaluate(yam_episode()).status is StageStatus.PASS

    translated = yam_episode()
    translated.signals["state_left_ee_pose"][:, 0] += 0.03
    result = filt.evaluate(translated)
    assert result.status is StageStatus.FILTER
    assert result.metrics["filter_reasons"] == ["left:trans_max>0.02"]

    rotated = yam_episode()
    rotated.signals["state_right_ee_pose"][:, 4] += np.deg2rad(6.0)
    result = filt.evaluate(rotated)
    assert result.status is StageStatus.FILTER
    assert result.metrics["filter_reasons"] == ["right:rot_max>5.0"]


@requires_mujoco
def test_abc_yam_fk_skips_unusable_frames_and_keeps_remaining_evidence():
    filt = abc_fk_filter()
    invalid = yam_episode()
    invalid.signals["state_left_joint_position"][0, 0] = np.nan

    result = filt.evaluate(invalid)

    # The unusable frame is skipped, not fatal: every other sampled frame still
    # matches FK, so the episode survives with the loss recorded per arm.
    assert result.status is StageStatus.PASS
    assert result.metrics["filter_reasons"] == []
    left = result.metrics["arms"]["left"]
    assert left["status"] == "pass"
    assert left["invalid_samples"] == 1
    assert left["valid_samples"] == left["sampled_frames"] - 1
    assert result.metrics["arms"]["right"]["status"] == "pass"


@requires_mujoco
def test_abc_yam_fk_accepts_single_sample_evidence():
    filt = abc_fk_filter()
    single_sample = filt.evaluate(yam_episode(length=1))
    assert single_sample.status is StageStatus.PASS
    for arm in single_sample.metrics["arms"].values():
        assert arm["sampled_frames"] == 1
        assert arm["valid_samples"] == 1
        assert arm["invalid_samples"] == 0
        assert arm["status"] == "pass"
        assert arm["reasons"] == []
    assert single_sample.metrics["filter_reasons"] == []


@requires_mujoco
def test_abc_yam_fk_one_uninstrumented_arm_does_not_filter_the_episode():
    filt = abc_fk_filter()
    episode = yam_episode()
    # The right EE was never instrumented; the left arm matches FK exactly.
    episode.signals["state_right_ee_pose"][:] = np.nan

    result = filt.evaluate(episode)

    assert result.status is StageStatus.PASS
    assert result.metrics["filter_reasons"] == []
    assert result.metrics["arms"]["left"]["status"] == "pass"
    right = result.metrics["arms"]["right"]
    assert right["status"] == "not_applicable"
    assert right["na_reasons"] == ["insufficient_valid_samples"]


@requires_mujoco
def test_abc_yam_fk_filters_one_frame_with_no_valid_evidence():
    filt = abc_fk_filter()
    invalid = yam_episode(length=1)
    for signal in invalid.signals.values():
        signal[:] = np.nan

    raw = filt.evaluate(invalid)

    assert raw.status is StageStatus.NOT_APPLICABLE
    for arm in raw.metrics["arms"].values():
        assert arm["sampled_frames"] == 1
        assert arm["valid_samples"] == 0
        assert arm["invalid_samples"] == 1
        assert arm["status"] == "not_applicable"
        assert arm["na_reasons"] == ["insufficient_valid_samples"]
    # Missing evidence is not a filter reason: the stage stays not-applicable so
    # not_applicable_policy, not this list, decides the episode's fate.
    assert raw.metrics["filter_reasons"] == []

    outcome = evaluate_episode(
        invalid,
        [RuntimeGroup("fk", {"fk_consistency": filt})],
        {},
        {},
        min_slice_frames=1,
    )

    assert outcome.status == "filtered"
    stage = outcome.stages["fk_consistency"]
    assert stage["status"] == "filter"
    assert stage["slices"][0]["status"] == "not_applicable"
    assert stage["slices"][0]["effective_status"] == "filter"


@requires_mujoco
def test_abc_yam_fk_pipeline_keeps_single_sample_evidence():
    filt = abc_fk_filter()
    outcome = evaluate_episode(
        yam_episode(length=1),
        [RuntimeGroup("fk", {"fk_consistency": filt})],
        {},
        {},
        min_slice_frames=1,
    )

    assert outcome.status == "kept"
    stage = outcome.stages["fk_consistency"]
    assert stage["status"] == "pass"
    assert stage["slices"][0]["status"] == "pass"
    assert stage["slices"][0]["effective_status"] == "pass"
    for arm in stage["slices"][0]["metrics"]["arms"].values():
        assert arm["sampled_frames"] == 1
        assert arm["valid_samples"] == 1
        assert arm["invalid_samples"] == 0


@requires_mujoco
def test_abc_yam_fk_max_statistic_catches_a_single_bad_frame():
    filt = abc_fk_filter()
    spiked = yam_episode()
    # One sampled frame off by 3cm; frame_stride is 3, so index 0 is sampled.
    spiked.signals["state_left_ee_pose"][0, 0] += 0.03

    result = filt.evaluate(spiked)

    assert result.status is StageStatus.FILTER
    assert result.metrics["filter_reasons"] == ["left:trans_max>0.02"]
    left = result.metrics["arms"]["left"]
    # The median stays clean; only the max criterion sees the spike.
    assert left["trans_l2_median"] < 1e-9
    assert left["trans_l2_max"] > 0.02
