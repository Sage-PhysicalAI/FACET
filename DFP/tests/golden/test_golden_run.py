import json
import math
from pathlib import Path

from tests.support.golden import run_full_pipeline

EXPECTED = Path(__file__).parent / "expected"
MULTI_EXPECTED = EXPECTED / "multi_group"


def assert_golden_equal(actual, expected, path=""):
    """Keep decisions exact; allow only floating-point metric roundoff across BLAS."""
    if isinstance(expected, dict):
        assert isinstance(actual, dict) and actual.keys() == expected.keys(), path
        for key in expected:
            assert_golden_equal(actual[key], expected[key], f"{path}.{key}")
    elif isinstance(expected, list):
        assert isinstance(actual, list) and len(actual) == len(expected), path
        for i, (value, baseline) in enumerate(zip(actual, expected)):
            assert_golden_equal(value, baseline, f"{path}[{i}]")
    elif isinstance(expected, float) and ".metrics." in path:
        assert isinstance(actual, (float, int)) and math.isclose(
            actual, expected, rel_tol=1e-12, abs_tol=1e-12
        ), (path, actual, expected)
    else:
        assert actual == expected, (path, actual, expected)


def test_golden_episodes_and_events(tmp_path, request):
    # Golden files change only through the explicit update flag.
    agg_dir = run_full_pipeline(tmp_path)
    update = request.config.getoption("--update-golden")
    EXPECTED.mkdir(exist_ok=True)
    for name in ("episodes.jsonl", "events.jsonl"):
        actual = (agg_dir / name).read_bytes()
        expected_file = EXPECTED / name
        if update:
            expected_file.write_bytes(actual)
            continue
        assert (
            expected_file.exists()
        ), f"golden {name} missing; run `pytest --update-golden`, inspect diff, commit"
        assert_golden_equal(
            [json.loads(line) for line in actual.splitlines()],
            [json.loads(line) for line in expected_file.read_bytes().splitlines()],
        )


def test_golden_summary_excluding_timing(tmp_path, request):
    agg_dir = run_full_pipeline(tmp_path)
    summary = json.loads((agg_dir / "summary.json").read_text())
    summary.pop("elapsed_seconds", None)
    expected_file = EXPECTED / "summary.json"
    if request.config.getoption("--update-golden"):
        expected_file.write_text(json.dumps(summary, sort_keys=True, indent=4))
        return
    assert expected_file.exists(), "run `pytest --update-golden` first"
    assert summary == json.loads(expected_file.read_text())


def test_properties_on_golden_output(tmp_path):
    agg_dir = run_full_pipeline(tmp_path)
    rows = [
        json.loads(l) for l in (agg_dir / "episodes.jsonl").read_text().splitlines()
    ]
    for row in rows:
        segs = row["keep_segments"]
        # Segments are ordered and non-overlapping.
        assert segs == sorted(segs) and all(s < e for s, e in segs)
        for (s1, e1), (s2, e2) in zip(segs, segs[1:]):
            assert e1 <= s2
        if row["status"] in ("filtered", "failed"):
            assert segs == []
        assert "valid_start_ranges" not in row
        assert "valid_start_window" not in row


def test_single_group_normalizer_remaps_nonfinite_fields():
    from tests.support.golden import normalize_single_group_v3_episode

    row = {
        "groups": [{"group": "default"}],
        "stages": {
            "quality": {
                "status": "pass",
                "slices": [
                    {
                        "metrics": {
                            "score": None,
                            "preprocessing": {"debug": None},
                        }
                    }
                ],
            }
        },
        "nonfinite_fields": [
            "stages.quality.slices[0].metrics.score",
            "stages.quality.slices[0].metrics.preprocessing.debug",
            "preprocess.reader_score",
        ],
    }
    normalized = normalize_single_group_v3_episode(row)
    assert normalized["nonfinite_fields"] == [
        "preprocess.reader_score",
        "stages.quality.metrics.score",
    ]

    row["nonfinite_fields"] = ["stages.quality.slices[0].metrics.preprocessing.debug"]
    assert "nonfinite_fields" not in normalize_single_group_v3_episode(row)


def test_single_group_v3_matches_frozen_v2_behavior(tmp_path):
    from tests.support.golden import (
        normalize_single_group_v3_episode,
        read_jsonl,
        run_full_pipeline,
    )

    root = Path(__file__).parent
    # The frozen rows carry the decisions Motionless made before it removed
    # static spans by default; this gate is about the row format, so the
    # head/tail scope is pinned here.
    aggregate = run_full_pipeline(
        tmp_path, dotlist=["pipeline.motionless.scope=head_tail"]
    )
    actual_episodes = read_jsonl(aggregate / "episodes.jsonl")
    actual_events = read_jsonl(aggregate / "events.jsonl")
    baseline_episodes = read_jsonl(root / "baseline_v2" / "episodes.jsonl")
    baseline_events = read_jsonl(root / "baseline_v2" / "events.jsonl")
    for row in baseline_episodes:
        row.pop("valid_start_ranges", None)
        row.pop("valid_start_window", None)

    assert len(baseline_episodes) == 9
    assert all(row["status"] != "failed" for row in baseline_episodes), (
        "the frozen v2 compatibility gate does not normalize failed rows; "
        "extend its explicit failure contract before changing this fixture"
    )
    normalized = [normalize_single_group_v3_episode(row) for row in actual_episodes]
    assert_golden_equal(normalized, baseline_episodes)
    # v7 adds review events for aggregate checks and four evidence fields.
    # Compare the historical detector events on their original columns.
    legacy_types = {row["event_type"] for row in baseline_events}
    legacy_columns = set().union(*(row.keys() for row in baseline_events))
    legacy_events = [
        {key: value for key, value in row.items() if key in legacy_columns}
        for row in actual_events
        if row["event_type"] in legacy_types
    ]
    assert legacy_events == baseline_events

    episode_eight = next(row for row in baseline_episodes if row["episode_index"] == 8)
    sudden = episode_eight["stages"]["sudden_change"]["metrics"]
    assert sudden["signals"]["state"]["flagged_frames"] >= 6
    assert sudden["signals"]["action"]["flagged_frames"] >= 7


def test_multi_group_golden(tmp_path, request):
    aggregate = run_full_pipeline(tmp_path, group_mode="multi")
    update = request.config.getoption("--update-golden")
    MULTI_EXPECTED.mkdir(parents=True, exist_ok=True)
    for name in ("episodes.jsonl", "events.jsonl"):
        actual = (aggregate / name).read_bytes()
        expected = MULTI_EXPECTED / name
        if update:
            expected.write_bytes(actual)
        else:
            assert expected.exists()
            assert actual == expected.read_bytes()
    summary = json.loads((aggregate / "summary.json").read_text())
    summary.pop("elapsed_seconds", None)
    expected_summary = MULTI_EXPECTED / "summary.json"
    if update:
        expected_summary.write_text(json.dumps(summary, sort_keys=True, indent=4))
    else:
        assert expected_summary.exists()
        assert summary == json.loads(expected_summary.read_text())


def test_multi_group_rows_are_monotone_and_complete(tmp_path):
    from tests.support.golden import read_jsonl, run_full_pipeline

    aggregate = run_full_pipeline(tmp_path, group_mode="multi")
    rows = read_jsonl(aggregate / "episodes.jsonl")
    saw_downstream_partial_slice = False
    for row in rows:
        assert [item["group"] for item in row["groups"]] == ["trim", "quality"]
        completed = [
            item["segments_after"]
            for item in row["groups"]
            if item["status"] == "completed"
        ]
        for before, after in zip(completed, completed[1:]):
            for start, end in after:
                assert any(
                    outer_start <= start and end <= outer_end
                    for outer_start, outer_end in before
                )
        quality = row["stages"]["sudden_change"]
        for slice_row in quality.get("slices", []):
            if slice_row["segment"] != [0, row["source"]["frame_count"]]:
                saw_downstream_partial_slice = True
    assert saw_downstream_partial_slice


def test_review_event_snapshots_and_legacy_detector_positions(tmp_path):
    """Check event evidence independently of pre-existing episode metric snapshots."""
    from tests.support.golden import read_jsonl

    baseline = read_jsonl(Path(__file__).parent / "baseline_v2/events.jsonl")
    columns = set().union(*(row.keys() for row in baseline))
    kinds = {row["event_type"] for row in baseline}
    for mode, expected in [("single", EXPECTED), ("multi", MULTI_EXPECTED)]:
        aggregate = run_full_pipeline(tmp_path / mode, group_mode=mode)
        assert (aggregate / "events.jsonl").read_bytes() == (
            expected / "events.jsonl"
        ).read_bytes()
        legacy = [
            {key: value for key, value in row.items() if key in columns}
            for row in read_jsonl(aggregate / "events.jsonl")
            if row["event_type"] in kinds
        ]
        assert legacy == baseline
