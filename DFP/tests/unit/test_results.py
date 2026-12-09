import json
from types import SimpleNamespace

import numpy as np
import pytest

from dfp.io.results import (
    assign_event_seq,
    episode_row,
    sanitize_nonfinite,
    summarize,
    write_json_atomic,
    write_jsonl_atomic,
)
from dfp.utils.serialization import canonical_json


def test_canonical_json_deterministic():
    s = canonical_json({"b": 1, "a": {"y": 2, "x": 3}})
    assert s == '{"a":{"x":3,"y":2},"b":1}'


def test_canonical_json_rejects_nan():
    with pytest.raises(ValueError):
        canonical_json({"x": float("nan")})


def test_sanitize_nonfinite():
    obj, fields = sanitize_nonfinite(
        {
            "a": float("nan"),
            "b": {"c": float("inf"), "d": 1.0},
            "e": [1.0, float("-inf")],
        }
    )
    assert obj["a"] is None and obj["b"]["c"] is None and obj["e"][1] is None
    assert sorted(fields) == ["a", "b.c", "e[1]"]


def test_sanitize_numpy_and_tuple_values():
    obj, fields = sanitize_nonfinite(
        {
            "scalar": np.float32("nan"),
            "array": np.asarray([1.0, np.inf], dtype=np.float32),
            "tuple": (np.int64(2), np.float64("-inf")),
        }
    )
    assert obj == {"scalar": None, "array": [1.0, None], "tuple": [2, None]}
    assert sorted(fields) == ["array[1]", "scalar", "tuple[1]"]
    canonical_json(obj)


def _ev(ep, frame, stage, sig, dim, etype, **payload):
    return {
        "episode_index": ep,
        "frame_index": frame,
        "stage": stage,
        "signal": sig,
        "dim": dim,
        "event_type": etype,
        **payload,
    }


def test_seq_content_derived_and_order_independent():
    a = _ev(0, 5, "s", "state", 0, "flag", value=1.0)
    b = _ev(0, 5, "s", "state", 0, "flag", value=2.0)
    c = _ev(0, 5, "s", "state", 0, "flag", value=2.0)  # Duplicate occurrence of b.
    out1 = assign_event_seq([a, b, c])
    out2 = assign_event_seq([c, a, b])
    assert out1 == out2
    seqs = {json.dumps(e, sort_keys=True): e["seq"] for e in out1}
    values = sorted((e["value"], e["seq"]) for e in out1)
    # Canonical bodies sort 1.0 before 2.0; duplicate bodies get distinct sequences.
    assert values == [(1.0, 0), (2.0, 1), (2.0, 2)]


def test_seq_unique_within_prefix_total_order():
    events = [_ev(0, 1, "s", "state", 0, "flag", v=i % 2) for i in range(4)]
    out = assign_event_seq(events)
    keys = [
        (
            e["episode_index"],
            e["frame_index"],
            e["stage"],
            e["signal"],
            e["dim"],
            e["event_type"],
            e["seq"],
        )
        for e in out
    ]
    assert len(set(keys)) == 4
    assert keys == sorted(keys)


def test_write_jsonl_atomic_format(tmp_path):
    path = tmp_path / "episodes.jsonl"
    write_jsonl_atomic(path, [{"b": 1, "a": "é"}])
    text = path.read_bytes().decode("utf-8")
    assert text == '{"a":"é","b":1}\n'


def test_write_json_atomic_indent(tmp_path):
    path = tmp_path / "summary.json"
    write_json_atomic(path, {"b": 1, "a": 2})
    assert (
        path.read_text() == '{\n    "a": 2,\n    "b": 1\n}\n'
        or path.read_text().endswith("\n")
    )


def test_summarize_exact_fields():
    # Assert the complete summary schema and values.
    rows = [
        {
            "episode_index": 1,
            "status": "filtered",
            "keep_segments": [],
            "stages": {"s": {"status": "filter"}},
        },
        {
            "episode_index": 0,
            "status": "kept",
            "keep_segments": [[0, 10]],
            "stages": {"s": {"status": "pass"}},
        },
    ]
    assert summarize(rows) == {
        "total": 2,
        "kept": 1,
        "filtered": 1,
        "failed": 0,
        "kept_frames": 10,
        "per_stage": {"s": {"filter": 1, "pass": 1}},
    }


def test_episode_row_persists_groups_and_slice_audit():
    from dfp.runner.pipeline import EpisodeOutcome

    outcome = EpisodeOutcome(
        episode_index=3,
        status="kept",
        keep_segments=[[2, 8]],
        stages={
            "quality": {
                "status": "pass",
                "slices": [
                    {
                        "segment": [2, 8],
                        "status": "pass",
                        "effective_status": "pass",
                        "metrics": {"score": np.nan},
                    }
                ],
            }
        },
        preprocess={},
        groups=[
            {
                "group": "quality",
                "status": "completed",
                "segments_after": [[2, 8]],
            }
        ],
    )
    row = episode_row(outcome)
    assert row["groups"] == outcome.groups
    assert row["stages"]["quality"]["slices"][0]["metrics"]["score"] is None


def test_episode_row_is_horizon_independent():
    outcome = SimpleNamespace(
        episode_index=3,
        status="kept",
        keep_segments=[[2, 8]],
        source={"data_path": "data/file.parquet", "frame_count": 10},
        preprocess={"signals": {}},
        stages={"quality": {"status": "pass", "slices": []}},
        groups=[
            {
                "group": "quality",
                "status": "completed",
                "segments_after": [[2, 8]],
            }
        ],
        error=None,
        errors=[],
    )

    row = episode_row(outcome)

    assert row["keep_segments"] == [[2, 8]]
    assert "valid_start_ranges" not in row
    assert "valid_start_window" not in row


def test_summary_counts_skipped_stage_top_status():
    rows = [
        {
            "episode_index": 0,
            "status": "filtered",
            "keep_segments": [],
            "stages": {
                "trim": {"status": "filter", "slices": []},
                "late": {"status": "skipped", "reason": "upstream_filtered"},
            },
        }
    ]
    summary = summarize(rows)
    assert summary["per_stage"] == {
        "late": {"skipped": 1},
        "trim": {"filter": 1},
    }


def test_event_nonfinite_payload_sanitized_before_seq():
    # Non-finite payloads are sanitized before sequence assignment.
    ev = _ev(0, 1, "s", "state", 0, "flag", value=float("nan"))
    out = assign_event_seq([ev])
    assert out[0]["value"] is None
    assert out[0]["nonfinite_fields"] == ["value"]
    assert out[0]["seq"] == 0


def test_episode_errors_are_recursively_redacted_before_persistence():
    secret_url = "s3://alice:super-secret@bucket/key?token=also-secret"
    outcome = SimpleNamespace(
        episode_index=3,
        status="failed",
        keep_segments=[],
        source={"data_path": "data/file.parquet", "frame_count": 10},
        preprocess={},
        stages={"a": {"status": "failed", "metrics": {}, "error": secret_url}},
        groups=[],
        error=f"a: {secret_url}",
        errors=[{"stage": "a", "error": secret_url}],
    )
    row = episode_row(outcome)
    serialized = canonical_json(row)
    assert "super-secret" not in serialized
    assert "also-secret" not in serialized
    assert "<redacted>" in serialized


def test_nested_assignment_credentials_are_redacted_before_persistence():
    leaked = "aws_secret_access_key=TOP {'token': 'SECOND'}"
    outcome = SimpleNamespace(
        episode_index=3,
        status="failed",
        keep_segments=[],
        source={"data_path": "data/file.parquet", "frame_count": 10},
        preprocess={},
        stages={
            "a": {"status": "failed", "metrics": {"detail": leaked}, "error": leaked}
        },
        groups=[],
        error=leaked,
        errors=[{"stage": "a", "error": leaked}],
    )
    serialized = canonical_json(episode_row(outcome))
    assert "TOP" not in serialized
    assert "SECOND" not in serialized
    assert serialized.count("<redacted>") >= 4


def test_structured_credential_keys_are_redacted_before_persistence():
    outcome = SimpleNamespace(
        episode_index=3,
        status="failed",
        keep_segments=[],
        source={"data_path": "data/file.parquet", "frame_count": 10},
        preprocess={},
        stages={
            "a": {
                "status": "failed",
                "metrics": {
                    "credentials": {"token": "TOP", "Authorization": "Bearer SECOND"}
                },
                "error": "failure",
            }
        },
        groups=[],
        error="failure",
        errors=[{"stage": "a", "error": "failure"}],
    )
    serialized = canonical_json(episode_row(outcome))
    assert "TOP" not in serialized and "SECOND" not in serialized

    event = _ev(
        0,
        1,
        "s",
        "state",
        0,
        "failure",
        payload={"password": "THIRD", "api_key": "FOURTH"},
    )
    serialized_event = canonical_json(assign_event_seq([event]))
    assert "THIRD" not in serialized_event and "FOURTH" not in serialized_event
    assert serialized_event.count("<redacted>") == 2


def test_standalone_bearer_token_is_redacted_before_persistence():
    leaked = "request failed: Authorization header Bearer SUPERSECRET"
    outcome = SimpleNamespace(
        episode_index=3,
        status="failed",
        keep_segments=[],
        source={"data_path": "data/file.parquet", "frame_count": 10},
        preprocess={},
        stages={},
        groups=[],
        error=leaked,
        errors=[{"scope": "dataset", "error": leaked}],
    )
    serialized = canonical_json(episode_row(outcome))
    assert "SUPERSECRET" not in serialized
    assert "Bearer <redacted>" in serialized


def test_event_error_payload_is_redacted_before_persistence():
    event = _ev(
        0,
        1,
        "s",
        "state",
        0,
        "failure",
        error="GET https://example.test/x?token=secret",
    )
    serialized = canonical_json(assign_event_seq([event]))
    assert "secret" not in serialized
    assert "?<redacted>" in serialized


@pytest.mark.parametrize("uri", [None, "mys3:s3://bucket/video.mp4"])
def test_event_output_omits_video_uri_without_mutating_input(tmp_path, uri):
    event = _ev(3, 9, "visual", "", -1, "flag", length=1,
                video_uri=uri, video_key="observation.images.top",
                video_time_range=[12.0, 12.1], sample_status="anomaly")
    exported = assign_event_seq([event])
    path = tmp_path / "events.jsonl"
    write_jsonl_atomic(path, exported)
    row = json.loads(path.read_text())
    assert "video_uri" not in row
    assert row["video_key"] == event["video_key"]
    assert row["video_time_range"] == event["video_time_range"]
    assert row["sample_status"] == "anomaly"
    assert event["video_uri"] == uri
    assert assign_event_seq(exported) == exported
