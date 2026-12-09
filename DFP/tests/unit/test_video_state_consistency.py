from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from dfp.filters.base import StageStatus, validate_stage_result, resolve_not_applicable
from dfp.filters.video_state_consistency import (
    VideoStateSchema,
    VideoStateConsistencyFilter,
    overlap_metrics,
    comparison_metrics,
    _validate,
    _runtime,
)
from dfp.config import resolve_config

REPO = Path(__file__).resolve().parents[2]


def fixture_filter(monkeypatch, masks=None, missing=(), cameras=1, **updates):
    cfg = asdict(VideoStateSchema())
    cfg.update(
        frame_stride=1,
        max_samples=4,
        min_rendered_area=1,
        report_only=False,
        check_gripper=True,
        check_small_deviations=True,
    )
    cfg.update(updates)
    cfg["arms"] = [
        {
            "name": name,
            "joints": [
                {
                    "signal": "state",
                    "dims": [0],
                    "names": ["joint"],
                    "scales": [2.0],
                    "offsets": [1.0],
                }
            ],
        }
        for name in ("left", "right")
    ]
    f = VideoStateConsistencyFilter("c2", cfg)
    mask = np.zeros((4, 4), bool)
    mask[:, :2] = True

    class Projector:
        def __init__(self, part):
            self.part = part

        def render(self, positions, base, camera):
            assert positions == {"joint": 1.0}
            return self.part

    f._projectors = {"left": Projector(mask), "right": Projector(~mask)}

    def size(w, h):
        assert (w, h) == (4, 4)

    f._cameras = [
        SimpleNamespace(
            video_key=f"cam{i}",
            arm_bases={"left": None, "right": None},
            require_frame_size=size,
        )
        for i in range(cameras)
    ]
    masks = masks if masks is not None else [np.ones((4, 4), bool)] * (4 * cameras)
    iterator = iter(masks)
    f._segmenter = SimpleNamespace(segment=lambda rgb: next(iterator))
    f.media = SimpleNamespace(
        rgb_frames=lambda ep, key, indices, cfg: (
            (int(i), None if i in missing else np.zeros((4, 4, 3), np.uint8))
            for i in indices
        )
    )
    ep = SimpleNamespace(
        index=3,
        length=4,
        fps=30.0,
        frame_offset=7,
        signals={"state": np.zeros((4, 1))},
        finite_mask={"state": np.ones((4, 1), bool)},
        valid_dims={"state": np.ones(1, bool)},
    )
    return f, ep


def test_overlap_matches_reference_and_empty_segmentation():
    a, b = np.zeros((8, 8), bool), np.zeros((8, 8), bool)
    a[1:5, 1:5] = True
    b[3:7, 3:7] = True
    metrics = overlap_metrics(a, b, 1)
    assert metrics["iou"] == pytest.approx(4 / 28)
    assert metrics["rendered_recall"] == 0.25
    assert metrics["sam_precision"] == 0.25
    assert overlap_metrics(a, np.zeros_like(a), 1)["valid_for_aggregation"]
    assert not overlap_metrics(np.zeros_like(a), b, 1)["valid_for_aggregation"]
    with pytest.raises(ValueError, match="shapes"):
        overlap_metrics(a, b[:2], 1)


def test_coarse_comparison_tolerates_small_shift_but_rejects_large_shift():
    rendered = np.zeros((40, 60), dtype=bool)
    rendered[10:30, 10:25] = True
    ignored = np.zeros_like(rendered)
    small = np.roll(rendered, 2, axis=1)
    large = np.roll(rendered, 25, axis=1)
    exact = comparison_metrics(rendered, small, 1, ignored, 0)
    tolerant = comparison_metrics(rendered, small, 1, ignored, 2)
    assert exact["tolerant_iou"] == exact["iou"] < 1
    assert tolerant["tolerant_iou"] == 1
    assert tolerant["iou"] == exact["iou"]  # raw overlap stays auditable
    reverse = comparison_metrics(small, rendered, 1, ignored, 2)
    assert reverse["tolerant_iou"] == tolerant["tolerant_iou"]
    assert comparison_metrics(rendered, large, 1, ignored, 2)["tolerant_iou"] == 0
    assert comparison_metrics(rendered, ignored, 1, ignored, 2)["tolerant_iou"] == 0


def test_gripper_exclusion_is_applied_to_both_masks():
    rendered = np.zeros((20, 30), dtype=bool)
    rendered[5:15, 5:15] = True
    observed = rendered.copy()
    rendered[5:15, 15:20] = True
    observed[5:15, 20:25] = True
    ignored = np.zeros_like(rendered)
    ignored[:, 15:] = True
    result = comparison_metrics(rendered, observed, 1, ignored, 0)
    assert result["raw_iou"] < 1
    assert result["iou"] == result["tolerant_iou"] == 1
    all_ignored = comparison_metrics(rendered, observed, 1, np.ones_like(ignored), 2)
    assert not all_ignored["valid_for_aggregation"]


def test_default_fine_checks_are_off():
    cfg = VideoStateSchema()
    assert cfg.check_gripper is False
    assert cfg.check_small_deviations is False
    assert cfg.small_deviation_tolerance_px == 2


def test_ignored_gripper_nonfinite_state_does_not_invalidate_arm(monkeypatch):
    f, ep = fixture_filter(monkeypatch, check_gripper=False)
    for arm in f.config["arms"]:
        arm["gripper_joints"] = ["finger"]
        arm["joints"].append(
            dict(signal="grip", dims=[0], names=["finger"], scales=[], offsets=[])
        )
    # No gripper signal is consulted when it is excluded.
    assert f._positions(ep, 0)["left"] == {"joint": 1.0, "finger": 0.0}
    ep.signals["grip"] = np.full((4, 1), np.nan)
    ep.valid_dims["grip"] = np.ones(1, bool)
    ep.finite_mask["grip"] = np.zeros((4, 1), bool)
    f.config["check_gripper"] = True
    assert f._positions(ep, 0) is None


def test_small_deviation_switch_changes_decision_not_raw_iou(monkeypatch):
    def run(strict):
        observed = np.zeros((4, 4), bool)
        observed[:, 1:3] = True
        f, ep = fixture_filter(
            monkeypatch,
            masks=[observed] * 4,
            check_small_deviations=strict,
            iou_threshold=0.8,
            median_iou_pass=0.8,
        )
        return f.evaluate(ep)

    strict, coarse = run(True), run(False)
    assert strict.status is StageStatus.FILTER
    assert coarse.status is StageStatus.PASS
    s = strict.metrics["videos"]["cam0"]["samples"][0]
    c = coarse.metrics["videos"]["cam0"]["samples"][0]
    assert s["iou"] == c["iou"] == 0.5
    assert c["tolerant_iou"] == 1


def test_bimanual_union_passes_and_results_are_valid(monkeypatch):
    f, ep = fixture_filter(monkeypatch)
    r = f.evaluate(ep)
    assert r.status is StageStatus.PASS
    assert r.metrics["videos"]["cam0"]["median_iou"] == 1.0
    assert r.events == []
    validate_stage_result(r, f.unit, ep.length, episode_index=3, stage_name="c2")


@pytest.mark.parametrize(
    "report_only,expected", [(False, StageStatus.FILTER), (True, StageStatus.PASS)]
)
def test_low_overlap_and_report_only(monkeypatch, report_only, expected):
    f, ep = fixture_filter(
        monkeypatch, masks=[np.eye(4, dtype=bool)] * 4, report_only=report_only
    )
    r = f.evaluate(ep)
    assert r.status is expected
    assert r.metrics["would_filter"] is True
    assert [
        e["frame_index"]
        for e in r.events
        if e["event_type"] == "low_video_state_overlap"
    ] == [0, 1, 2, 3]
    assert all(e["video_key"] == "cam0" for e in r.events)
    validate_stage_result(r, f.unit, ep.length, episode_index=3, stage_name="c2")


@pytest.mark.parametrize("kind", ["missing", "nonfinite", "invalid_dim", "small_area"])
def test_insufficient_evidence_is_not_false_pass(monkeypatch, kind):
    f, ep = fixture_filter(
        monkeypatch,
        missing=(0, 1) if kind == "missing" else (),
        min_rendered_area=17 if kind == "small_area" else 1,
    )
    if kind == "nonfinite":
        ep.signals["state"][:2] = np.nan
    if kind == "invalid_dim":
        ep.valid_dims["state"][:] = False
    r = f.evaluate(ep)
    assert r.status is StageStatus.NOT_APPLICABLE
    assert r.metrics["na_reason"] == "insufficient_video_state_evidence"
    assert resolve_not_applicable(r, "filter").status is StageStatus.FILTER
    assert resolve_not_applicable(r, "keep").status is StageStatus.PASS


def test_all_views_must_pass(monkeypatch):
    masks = [np.ones((4, 4), bool)] * 4 + [np.eye(4, dtype=bool)] * 4
    f, ep = fixture_filter(monkeypatch, cameras=2, masks=masks)
    r = f.evaluate(ep)
    assert r.status is StageStatus.FILTER
    assert r.metrics["videos"]["cam0"]["passed"]
    assert not r.metrics["videos"]["cam1"]["passed"]


def test_exact_threshold_boundaries_pass(monkeypatch):
    mask = np.zeros((4, 4), bool)
    mask[:2] = True
    f, ep = fixture_filter(
        monkeypatch,
        masks=[mask] * 4,
        iou_threshold=0.5,
        median_iou_pass=0.5,
        bad_ratio_pass=0.0,
    )
    assert f.evaluate(ep).status is StageStatus.PASS


def test_dropped_media_index_is_failure(monkeypatch):
    f, ep = fixture_filter(monkeypatch)
    f.media.rgb_frames = lambda *args: []
    with pytest.raises(ValueError, match="every sampled index"):
        f.evaluate(ep)


def test_backend_errors_propagate_to_pipeline_failure(monkeypatch):
    f, ep = fixture_filter(monkeypatch)

    def fail(rgb):
        raise RuntimeError("checkpoint error")

    f._segmenter.segment = fail
    with pytest.raises(RuntimeError, match="checkpoint error"):
        f.evaluate(ep)


def test_abc_config_and_runtime_dimensions():
    cfg = resolve_config(str(REPO / "configs/runs/abc_130k_video_state.yaml"))
    stage = next(cfg.iter_stages())
    assert stage.type == "VideoStateConsistencyFilter"
    assert stage.config["arms"][1]["joints"][1]["scales"] == [0.0495, -0.0495]
    assert cfg.dataset["signals"]["state_right_joint_position"].include_dims == [
        7,
        8,
        9,
        10,
        11,
        12,
    ]
    layouts = {
        name: SimpleNamespace(final_names=["x"] * (1 if "gripper" in name else 6))
        for name in cfg.dataset["signals"]
    }
    _runtime("c2", stage.config, layouts)
    layouts["state_right_joint_position"].final_names = []
    with pytest.raises(ValueError, match="out of range"):
        _runtime("c2", stage.config, layouts)


@pytest.mark.parametrize(
    "key,value",
    [
        ("frame_stride", 0),
        ("max_samples", 0),
        ("iou_threshold", float("nan")),
        ("min_valid_ratio", 1.1),
        ("dilation", -1),
        ("time_tolerance_frames", 1.0),
    ],
)
def test_invalid_configuration_rejected(key, value):
    cfg = asdict(VideoStateSchema())
    cfg[key] = value
    with pytest.raises(ValueError, match=key):
        _validate("c2", cfg, {})


@pytest.mark.parametrize("maximum", [1, 2])
@pytest.mark.parametrize("bad", [False, True])
def test_sparse_samples_never_expand_to_unsampled_frames(monkeypatch, maximum, bad):
    mask = np.eye(4, dtype=bool) if bad else np.ones((4, 4), bool)
    f, ep = fixture_filter(
        monkeypatch, masks=[mask] * maximum, max_samples=maximum, report_only=True
    )
    r = f.evaluate(ep)
    assert len(r.events) == (maximum if bad else 0)
    assert all(e["length"] == 1 for e in r.events)
    assert all(e["sample_status"] == ("anomaly" if bad else "passed") for e in r.events)
    assert all(e["event_type"] != "video_state_inconsistent" for e in r.events)
    assert r.metrics["assessment_scope"] == "sampled_frames"
    assert r.metrics["would_filter"] is bad
    assert r.status is StageStatus.PASS
    assert [e["frame_index"] for e in r.events] == (
        ([1] if maximum == 1 else [0, 3]) if bad else []
    )
    assert len(r.metrics["videos"]["cam0"]["samples"]) == maximum
    validate_stage_result(r, f.unit, ep.length, episode_index=3, stage_name="c2")


def test_missing_sample_is_a_point_not_an_episode_range(monkeypatch):
    f, ep = fixture_filter(monkeypatch, max_samples=2, missing=(0, 3))
    r = f.evaluate(ep)
    assert r.status is StageStatus.NOT_APPLICABLE
    assert len(r.events) == 2
    assert all(
        e["length"] == 1 and e["sample_status"] == "unavailable" for e in r.events
    )


def test_default_sparse_sampling_budget():
    assert VideoStateSchema().max_samples == 2
    cfg = resolve_config(str(REPO / "configs/runs/abc_130k_video_state.yaml"))
    stage = next(cfg.iter_stages())
    assert stage.config["max_samples"] == 2
    assert stage.config["min_valid_samples"] <= 2


def test_episode_arm_bases_change_without_mutating_camera(monkeypatch, tmp_path):
    import hashlib
    import json
    from dfp.diagnostics.camera import CameraModel

    f, ep = fixture_filter(monkeypatch, cameras=1)
    original = CameraModel(
        "cam0",
        4,
        4,
        2.0,
        2.0,
        2.0,
        2.0,
        np.zeros(3),
        np.eye(3),
        {"left": np.eye(4), "right": np.eye(4)},
    )
    f._cameras = [original]
    poses = {
        arm: {"pos": [0.0, 0.0, 0.75], "quat": [1.0, 0.0, 0.0, 0.0]}
        for arm in ["left", "right"]
    }
    second = {arm: dict(value, pos=[0.0, 0.0, 0.76]) for arm, value in poses.items()}
    artifact = {"poses": {"a": poses, "b": second}, "episodes": {"3": "a", "4": "b"}}
    path = tmp_path / "bases.json"
    raw = json.dumps(artifact).encode()
    path.write_bytes(raw)
    f.config.update(
        arm_bases_uri=str(path), arm_bases_sha256=hashlib.sha256(raw).hexdigest()
    )
    heights = []

    class Projector:
        def render(self, positions, base, camera):
            heights.append(float(base[2, 3]))
            return np.ones((4, 4), dtype=bool)

    f._projectors = {"left": Projector(), "right": Projector()}
    f._segmenter = SimpleNamespace(segment=lambda rgb: np.ones((4, 4), bool))
    assert f.evaluate(ep).status is StageStatus.PASS
    ep.index = 4
    assert f.evaluate(ep).status is StageStatus.PASS
    assert heights[:8] == [0.75] * 8
    assert heights[8:] == [0.76] * 8
    assert original.arm_bases["left"][2, 3] == 0
    ep.index = 5
    with pytest.raises(KeyError):
        f.evaluate(ep)


def test_episode_arm_bases_checksum_is_enforced(monkeypatch, tmp_path):
    f, ep = fixture_filter(monkeypatch)
    path = tmp_path / "bases.json"
    path.write_text("{}")
    f.config.update(arm_bases_uri=str(path), arm_bases_sha256="a" * 64)
    with pytest.raises(ValueError, match="SHA-256"):
        f.evaluate(ep)


@pytest.mark.parametrize("report_only", [False, True])
def test_empty_sam_passes_by_policy_without_fabricating_overlap(
    monkeypatch, report_only
):
    f, ep = fixture_filter(
        monkeypatch,
        masks=[np.zeros((4, 4), bool)] * 4,
        report_only=report_only,
        min_valid_samples=4,
    )
    result = f.evaluate(ep)
    assert result.status is StageStatus.PASS
    assert result.metrics["would_filter"] is False
    v = result.metrics["videos"]["cam0"]
    assert v["policy_passed_frames"] == v["evaluated_frames"] == 4
    assert v["valid_frames"] == 0
    assert v["median_iou"] is None and v["bad_frame_ratio"] is None
    assert all(r["iou"] == 0 and r["passed_by_policy"] for r in v["samples"])
    assert result.events == []
    assert all(
        r["sample_status"] == "passed" and r["reason"] == "sam_empty_mask_passed"
        for r in v["samples"]
    )
    validate_stage_result(result, f.unit, ep.length, episode_index=3, stage_name="c2")


def test_empty_sam_does_not_dilute_measured_mismatch(monkeypatch):
    f, ep = fixture_filter(
        monkeypatch,
        masks=[np.zeros((4, 4), bool)] * 3 + [np.eye(4, dtype=bool)],
        bad_ratio_pass=0.5,
        min_valid_samples=4,
    )
    result = f.evaluate(ep)
    assert result.status is StageStatus.FILTER
    v = result.metrics["videos"]["cam0"]
    assert v["policy_passed_frames"] == 3
    assert v["bad_frame_ratio"] == 1.0
    assert v["median_iou"] == 0.25
    assert len(result.events) == 1
    assert result.events[0]["frame_index"] == 3
    assert result.events[0]["event_type"] == "low_video_state_overlap"


def test_empty_sam_does_not_override_missing_video(monkeypatch):
    f, ep = fixture_filter(
        monkeypatch, masks=[np.zeros((4, 4), bool)] * 2, missing=(0, 1)
    )
    assert f.evaluate(ep).status is StageStatus.NOT_APPLICABLE


def test_empty_sam_view_cannot_override_bad_view(monkeypatch):
    f, ep = fixture_filter(
        monkeypatch,
        cameras=2,
        masks=[np.zeros((4, 4), bool)] * 4 + [np.eye(4, dtype=bool)] * 4,
    )
    result = f.evaluate(ep)
    assert result.status is StageStatus.FILTER
    assert result.metrics["videos"]["cam0"]["passed"]
    assert not result.metrics["videos"]["cam1"]["passed"]


def test_nonempty_sam_inside_ignored_region_is_not_no_detection(monkeypatch):
    f, ep = fixture_filter(
        monkeypatch, check_gripper=False, masks=[np.eye(4, dtype=bool)] * 4
    )
    ignored = np.eye(4, dtype=bool)
    for arm in f.config["arms"]:
        arm["gripper_joints"] = ["finger"]
        projector = f._projectors[arm["name"]]
        projector.gripper_region = lambda *args: ignored
    result = f.evaluate(ep)
    assert result.status is StageStatus.FILTER
    assert result.metrics["videos"]["cam0"]["policy_passed_frames"] == 0
