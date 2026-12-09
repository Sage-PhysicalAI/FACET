import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from dfp.runner import layout


def test_validate_input_output_disjoint_rejects_an_output_inside_the_dataset(tmp_path):
    with pytest.raises(ValueError, match="disjoint"):
        layout.validate_input_output_disjoint(
            str(tmp_path / "ds"), tmp_path / "ds" / "results"
        )


def test_validate_input_output_disjoint_rejects_a_dataset_inside_the_output(tmp_path):
    with pytest.raises(ValueError, match="disjoint"):
        layout.validate_input_output_disjoint(
            str(tmp_path / "results" / "ds"), tmp_path / "results"
        )


def test_validate_input_output_disjoint_allows_sibling_paths(tmp_path):
    layout.validate_input_output_disjoint(str(tmp_path / "ds"), tmp_path / "results")


def test_validate_input_output_disjoint_ignores_a_remote_root(tmp_path):
    # A remote dataset can never overlap a local output path, and Path() would
    # mangle the URI into a relative directory name if it tried.
    layout.validate_input_output_disjoint("s3://bucket/ds", tmp_path / "results")


def test_config_diff_labels_an_unreadable_side_instead_of_a_blank_field(tmp_path):
    # None flattens to one entry under the empty path, which used to render as
    # "  :" -- a field name that identifies nothing.
    text = layout.config_diff(
        None, {"groups": []}, label_a="existing", label_b="this run"
    )
    assert not text.startswith("  :")
    assert "<missing or unreadable>" in text
    assert "existing" in text and "this run" in text


def test_shard_dir_is_zero_padded():
    got = layout.shard_dir(Path("/work"), "ds", 7)
    assert got == Path("/work/ds/shards/shard_0007")


def test_counts_match_when_episodes_and_frames_equal():
    a = {"episodes": 9, "frames": 640, "meta_files": 4}
    b = {"episodes": 9, "frames": 640, "meta_files": 4}
    assert layout.counts_match(a, b)


def test_counts_match_rejects_differing_frames():
    a = {"episodes": 9, "frames": 640, "meta_files": 4}
    b = {"episodes": 9, "frames": 700, "meta_files": 4}
    assert not layout.counts_match(a, b)


def test_counts_match_ignores_differing_meta_files():
    # Deliberate exclusion: an unrelated file landing in meta/ must not force
    # a rerun, so meta_files is recorded but not compared.
    a = {"episodes": 9, "frames": 640, "meta_files": 4}
    b = {"episodes": 9, "frames": 640, "meta_files": 99}
    assert layout.counts_match(a, b)


def test_counts_match_rejects_none_on_either_side():
    counts = {"episodes": 9, "frames": 640, "meta_files": 4}
    assert not layout.counts_match(None, counts)
    assert not layout.counts_match(counts, None)
    assert not layout.counts_match(None, None)


def test_config_matches_ignores_key_order():
    a = {"b": 1, "a": {"y": 2, "x": 3}}
    b = {"a": {"x": 3, "y": 2}, "b": 1}
    assert layout.config_matches(a, b)


def test_config_matches_rejects_list_reorder():
    # List order is meaningful; project_identity used to normalize it and no
    # longer exists, so a reordered list is reported as a difference.
    assert not layout.config_matches({"c": [1, 2]}, {"c": [2, 1]})


def test_config_diff_names_first_differing_field():
    a = {"pipeline": {"quality": {"multiplier": 1.25}}}
    b = {"pipeline": {"quality": {"multiplier": 1.0}}}
    text = layout.config_diff(a, b, label_a="shard_0000", label_b="shard_0007")
    assert "pipeline.quality.multiplier" in text
    assert "shard_0000: 1.25" in text
    assert "shard_0007: 1.0" in text


def test_config_diff_reports_missing_field():
    text = layout.config_diff({"a": 1}, {}, label_a="x", label_b="y")
    assert "a" in text and "<missing>" in text


def test_read_json_dict_returns_none_when_absent(tmp_path):
    assert layout.read_json_dict(tmp_path, layout.MANIFEST_NAME) is None


def test_read_json_dict_returns_none_when_corrupt(tmp_path):
    (tmp_path / layout.MANIFEST_NAME).write_text("{not json")
    assert layout.read_json_dict(tmp_path, layout.MANIFEST_NAME) is None


def test_read_json_dict_parses_valid_marker(tmp_path):
    (tmp_path / layout.MANIFEST_NAME).write_text(json.dumps({"schema_version": 7}))
    assert layout.read_json_dict(tmp_path, layout.MANIFEST_NAME) == {
        "schema_version": 7
    }


def test_build_manifest_shape():
    manifest = layout.build_manifest(
        dataset_name="ds",
        root_uri="/data/ds",
        counts={"episodes": 9, "frames": 640, "meta_files": 4},
        config={"min_slice_frames": 1},
        num_shards=4,
        completed_shards=4,
        complete=True,
        created_at="2026-08-11T14:30:52Z",
    )
    assert manifest["schema_version"] == 9
    assert manifest["dataset"]["episodes"] == 9
    assert manifest["partition"] == {
        "num_shards": 4,
        "completed_shards": 4,
        "complete": True,
    }
    assert manifest["created_at"] == "2026-08-11T14:30:52Z"


def test_build_manifest_marks_incomplete():
    manifest = layout.build_manifest(
        dataset_name="ds",
        root_uri="/data/ds",
        counts={"episodes": 9, "frames": 640, "meta_files": 4},
        config={},
        num_shards=4,
        completed_shards=3,
        complete=False,
        created_at="2026-08-11T14:30:52Z",
    )
    assert manifest["partition"]["complete"] is False


def test_read_json_dict_returns_none_when_payload_is_not_dict(tmp_path):
    (tmp_path / layout.MANIFEST_NAME).write_text(json.dumps([1, 2, 3]))
    assert layout.read_json_dict(tmp_path, layout.MANIFEST_NAME) is None


def test_dataset_counts_with_stub_meta():
    meta = SimpleNamespace(
        episodes=[
            SimpleNamespace(length=100),
            SimpleNamespace(length=200),
            SimpleNamespace(length=150),
        ],
        snapshot={
            "meta/info.json": b"...",
            "meta/config.yaml": b"...",
            "episodes/00000/obs.hdf5": b"...",
            "data.jsonl": b"...",
        },
    )
    counts = layout.dataset_counts(meta)
    assert counts == {
        "episodes": 3,
        "frames": 450,
        "meta_files": 2,
    }
