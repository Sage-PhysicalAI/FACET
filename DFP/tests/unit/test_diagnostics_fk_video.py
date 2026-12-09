from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pytest

from dfp.diagnostics.camera import CameraModel
from dfp.diagnostics.dataset import EpisodeVideoRef
from dfp.diagnostics.fk_video import (
    _CachingParquetStorage,
    _dataset_root_uri,
    _fetch_video,
    _lookup,
    _override_model_path,
    _render_episode,
    _RenderContext,
    _result_config,
    _stage_config_from_snapshot,
    _validate_output_dir,
    explicit_selection,
    hud_lines,
)
from dfp.io.results import OUTPUT_SCHEMA_VERSION
from dfp.diagnostics.select import Selection
from dfp.lerobot.meta import EpisodeRow
from dfp.storage.local import LocalStorage


def test_run_fk_diagnostic_reads_result_dir(tmp_path, monkeypatch):
    from dfp.diagnostics import fk_video

    result_dir = tmp_path / "out" / "ds"
    result_dir.mkdir(parents=True)
    (result_dir / "episodes.jsonl").write_text("")
    (result_dir / "manifest.json").write_text(
        json.dumps({"schema_version": OUTPUT_SCHEMA_VERSION, "config": {"groups": []}})
    )
    with pytest.raises(ValueError, match="fk_consistency"):
        fk_video.run_fk_diagnostic(
            result_dir,
            camera_path=str(tmp_path / "cam.yaml"),
            output_dir=tmp_path / "videos",
        )


def test_validate_output_dir_rejects_the_result_directory_itself(tmp_path):
    result = tmp_path / "out" / "ds"
    with pytest.raises(ValueError, match="must not write inside"):
        _validate_output_dir(result, result)


def test_validate_output_dir_rejects_a_directory_nested_in_the_result(tmp_path):
    result = tmp_path / "out" / "ds"
    with pytest.raises(ValueError, match="must not write inside"):
        _validate_output_dir(result, result / "fk-videos")


def test_validate_output_dir_allows_a_sibling_directory(tmp_path):
    result = tmp_path / "out" / "ds"
    assert _validate_output_dir(result, tmp_path / "videos") == tmp_path / "videos"


def _write_manifest(directory: Path, manifest: dict) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return directory


def test_result_config_rejects_a_directory_without_a_manifest(tmp_path):
    with pytest.raises(ValueError, match="not a complete dfp result directory"):
        _result_config(tmp_path)


def test_result_config_rejects_a_diagnostic_output_manifest(tmp_path):
    # diagnose-fk's own manifest: a JSON object with no "config" key and a
    # schema_version from an unrelated namespace.
    manifest = {"schema_version": 1, "result_dir": "out/ds", "episodes": []}
    with pytest.raises(ValueError, match="schema_version"):
        _result_config(_write_manifest(tmp_path, manifest))


def test_result_config_names_the_file_when_the_snapshot_is_gone(tmp_path):
    with pytest.raises(ValueError, match="no resolved config snapshot"):
        _result_config(
            _write_manifest(tmp_path, {"schema_version": OUTPUT_SCHEMA_VERSION})
        )


def test_result_config_returns_the_snapshot(tmp_path):
    config = {"groups": [], "dataset": {}}
    manifest = {"schema_version": OUTPUT_SCHEMA_VERSION, "config": config}
    assert _result_config(_write_manifest(tmp_path, manifest)) == config


def test_dataset_root_uri_prefers_the_override():
    assert _dataset_root_uri("/produced/elsewhere/ds", "/local/ds") == "/local/ds"


def test_dataset_root_uri_rejects_a_redacted_recorded_value():
    # resolver.py puts the snapshot through redact_tree, so a root URI with a
    # query string is stored unusable; --root-uri is the only way back.
    with pytest.raises(ValueError, match="--root-uri"):
        _dataset_root_uri("/data/dataset?<redacted>", None)


def test_dataset_root_uri_returns_a_plain_recorded_value():
    assert _dataset_root_uri("/data/ds", None) == "/data/ds"


URDF_STUB = '<robot name="stub"><link name="base"/></robot>'


def _pinned_stage_config(path):
    import hashlib

    return {
        "type": "FKConsistencyFilter",
        "model_path": "/produced/elsewhere/robot.urdf",
        "model_format": "urdf",
        "model_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def test_override_model_path_accepts_the_same_model_at_another_path(tmp_path):
    produced = tmp_path / "produced" / "robot.urdf"
    produced.parent.mkdir()
    produced.write_text(URDF_STUB)
    local = tmp_path / "checkout" / "robot.urdf"
    local.parent.mkdir()
    local.write_text(URDF_STUB)

    out = _override_model_path(_pinned_stage_config(produced), str(local))

    assert out["model_path"] == str(local.resolve())
    assert out["model_sha256"] == _pinned_stage_config(produced)["model_sha256"]


def test_override_model_path_rejects_a_file_that_is_not_the_pinned_model(tmp_path):
    """A local checkout at a different revision must not silently drive the video."""
    produced = tmp_path / "robot.urdf"
    produced.write_text(URDF_STUB)
    other = tmp_path / "other.urdf"
    other.write_text('<robot name="stub"><link name="elbow"/></robot>')

    with pytest.raises(ValueError, match="sha256 mismatch"):
        _override_model_path(_pinned_stage_config(produced), str(other))


def test_override_model_path_requires_a_pinned_digest(tmp_path):
    local = tmp_path / "robot.urdf"
    local.write_text(URDF_STUB)
    stage_config = {**_pinned_stage_config(local), "model_sha256": None}

    with pytest.raises(ValueError, match="no model_sha256"):
        _override_model_path(stage_config, str(local))


def test_run_fk_diagnostic_names_the_signal_a_root_uri_override_lacks(tmp_path):
    """--root-uri can point anywhere; a wrong dataset must not be a bare KeyError."""
    from dfp.diagnostics import fk_video
    from tests.unit.test_diagnostics_camera import write_camera
    from tests.support.v3fixture import build_v3_dataset, simple_episode

    ds_root = tmp_path / "other_ds"
    build_v3_dataset(ds_root, [simple_episode(0, T=4)])
    result_dir = tmp_path / "out" / "ds"
    result_dir.mkdir(parents=True)
    (result_dir / "episodes.jsonl").write_text("")
    (result_dir / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": OUTPUT_SCHEMA_VERSION,
                "config": {
                    "groups": [
                        {
                            "stages": {
                                "fk_consistency": {
                                    "type": "FKConsistencyFilter",
                                    "arms": [{"name": "left"}, {"name": "right"}],
                                }
                            }
                        }
                    ],
                    "dataset": {
                        "root_uri": "/produced/elsewhere/ds",
                        "duplicate_episode_policy": "error",
                        "signals": {
                            "joint": {
                                "source_key": "observation.joint_command",
                                "orientation": [],
                            }
                        },
                    },
                },
            }
        )
    )

    with pytest.raises(ValueError, match="observation.joint_command"):
        fk_video.run_fk_diagnostic(
            result_dir,
            camera_path=str(write_camera(tmp_path)),
            output_dir=tmp_path / "videos",
            root_uri=str(ds_root),
        )


def test_stage_config_from_snapshot_rejects_a_non_fk_stage():
    # --stage naming a real stage of the wrong filter type must name the
    # actual type instead of failing opaquely deep inside FK-specific field
    # lookups (e.g. KeyError('arms') for a stage with no "arms" field).
    config = {
        "groups": [
            {
                "group": "trim",
                "stages": {"motionless": {"type": "MotionlessTrimFilter"}},
            }
        ]
    }
    with pytest.raises(ValueError, match="motionless.*MotionlessTrimFilter"):
        _stage_config_from_snapshot(config, "motionless")


def test_stage_config_from_snapshot_returns_fk_stage_config():
    config = {
        "groups": [
            {
                "group": "quality",
                "stages": {"fk_consistency": {"type": "FKConsistencyFilter", "x": 1}},
            }
        ]
    }
    assert _stage_config_from_snapshot(config, "fk_consistency") == {
        "type": "FKConsistencyFilter",
        "x": 1,
    }


def test_hud_lines_mark_sampled_and_trimmed_frames():
    lines = hud_lines(
        frame_index=120,
        total=900,
        kept=False,
        sampled=True,
        arm_text=["right trans=0.0041 rot=0.21"],
        verdict="filter",
        reasons=["right:trans_max>0.02"],
    )

    joined = "\n".join(lines)
    assert "frame 120/900" in joined
    assert "trimmed" in joined
    assert "sampled" in joined
    assert "right:trans_max>0.02" in joined


def test_explicit_selection_rejects_missing_episode_indices():
    rows = [{"episode_index": 0}, {"episode_index": 1}]

    with pytest.raises(ValueError, match=r"\[2, 999\]"):
        explicit_selection(rows, "agg1", [1, 2, 999])


def test_explicit_selection_returns_only_the_requested_rows():
    rows = [{"episode_index": 0}, {"episode_index": 1}, {"episode_index": 2}]

    selected = explicit_selection(rows, "agg1", [2, 0])

    assert {s.episode_index for s in selected} == {0, 2}
    assert all(s.bucket == "explicit" and s.score is None for s in selected)


def test_lookup_returns_the_value_when_present():
    assert _lookup({7: "row"}, 7, "episodes.jsonl") == "row"


def test_lookup_raises_a_labelled_value_error_naming_the_source():
    """A cross-source drift must not surface as a bare KeyError(37).

    rows_by_index, meta_rows and video_index are each built from a different
    file (episodes.jsonl, meta.episodes, meta/episodes/*.parquet); a plain
    dict subscript on any of them turns drift between those files into an
    unlabelled KeyError, which the CLI's error handler renders as just
    "error: 37" -- no file, no context.
    """
    with pytest.raises(ValueError) as exc_info:
        _lookup({1: "row"}, 37, "meta.episodes")

    message = str(exc_info.value)
    assert "37" in message
    assert "meta.episodes" in message


def test_fetch_video_downloads_a_relpath_at_most_once(tmp_path):
    calls: list[str] = []

    class RemoteStorage:
        # No root_path attribute -- mirrors S3Storage, forcing the download
        # branch every time the relpath is not already cached.
        def get_bytes(self, relpath):
            calls.append(relpath)
            return b"fake video bytes"

    temp_files: list = []
    cache: dict = {}
    try:
        first = _fetch_video(RemoteStorage(), "videos/a.mp4", temp_files, cache)
        second = _fetch_video(RemoteStorage(), "videos/a.mp4", temp_files, cache)

        assert first == second
        assert calls == ["videos/a.mp4"]
        assert len(temp_files) == 1
    finally:
        for path in temp_files:
            path.unlink(missing_ok=True)


def test_caching_parquet_storage_fetches_bytes_at_most_once(tmp_path):
    """read_file_episodes and read_row_times share one relpath; the second
    read must not trigger a second GetObject-equivalent fetch."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pa.table({"frame_index": [0, 1, 2], "timestamp": [0.0, 0.1, 0.2]})
    buf = io.BytesIO()
    pq.write_table(table, buf)
    payload = buf.getvalue()
    calls: list[str] = []

    class FakeStorage:
        def get_bytes(self, relpath, *, expect=None):
            calls.append(relpath)
            return payload

    storage = _CachingParquetStorage(FakeStorage())

    first = storage.read_parquet("data/a.parquet", columns=["frame_index"])
    second = storage.read_parquet(
        "data/a.parquet", columns=["frame_index"], optional_columns=["timestamp"]
    )

    assert calls == ["data/a.parquet"]
    assert first.column_names == ["frame_index"]
    assert second.column_names == ["frame_index", "timestamp"]


def test_caching_parquet_storage_delegates_unknown_attributes():
    class FakeStorage:
        def list_objects(self, prefix):
            return [prefix]

    storage = _CachingParquetStorage(FakeStorage())

    assert storage.list_objects("meta/") == ["meta/"]


# ---------------------------------------------------------------------------
# _render_episode: the three-coordinate-system wiring exercised with fakes for
# the model, camera and dataset reads, so no PyAV decode, mujoco model or real
# dataset is required.
# ---------------------------------------------------------------------------

_ARM = {
    "name": "right",
    "joint_signal": "joint",
    "ee_signal": "ee",
    "joint_dims": [0, 1],
    "model_joint_names": ["j0", "j1"],
    "joint_order": None,
    "joint_signs": None,
    "ee_link": "right_ee",
    "ee_target_type": "site",
    "base_link": None,
    "base_target_type": "auto",
    "logged_frame": "world",
    "position_dims": [0, 1, 2],
    "rotation_dims": [3, 4, 5],
    "tcp_offset_fk": None,
    "ee_rotation_offset": None,
}
_STAGE_CONFIG = {"arms": [_ARM], "frame_stride": 3, "max_samples": None}
_FPS = 10.0
_LENGTH = 10


class _FakeModel:
    """FK backend stub: identity pose everywhere, so trans == logged position."""

    def forward(self, context, joints):
        pass

    def target_pose(self, context, name, kind):
        return np.eye(4)

    def chain_targets(self, name, kind):
        return [(name, kind)]


class _FakeEpisode:
    def __init__(self, signals, valid_dims):
        self.signals = signals
        self.valid_dims = valid_dims


def _fake_episode():
    # ee position x == frame index, rotation zero (identity): with the FK
    # backend also returning identity, trans == frame index exactly, so the
    # HUD arm_text line pins down which frame_index was actually indexed into
    # episode.signals -- global-vs-local confusion would show up immediately.
    ee = np.zeros((_LENGTH, 6))
    ee[:, 0] = np.arange(_LENGTH)
    joint = np.zeros((_LENGTH, 2))
    return _FakeEpisode(
        signals={"joint": joint, "ee": ee},
        valid_dims={
            "joint": np.array([True, True]),
            "ee": np.array([True] * 6),
        },
    )


def _camera():
    return CameraModel(
        video_key="observation.images.top",
        width=8,
        height=8,
        fx=1.0,
        fy=1.0,
        cx=4.0,
        cy=4.0,
        world_pos=np.zeros(3),
        world_rot=np.eye(3),
        arm_bases={"right": np.eye(4)},
    )


def _row(keep_segments, slices, status="filter"):
    return {
        "episode_index": 0,
        "keep_segments": keep_segments,
        "stages": {"fk_consistency": {"status": status, "slices": slices}},
    }


def _render(tmp_path, monkeypatch, *, to_timestamp=None):
    """Wire up _render_episode with fakes and return (entry, captured)."""
    meta_row = EpisodeRow(
        episode_index=0,
        chunk_index=0,
        file_index=0,
        dataset_from_index=0,
        dataset_to_index=_LENGTH,
        length=_LENGTH,
    )
    video_relpath = "videos/chunk-000/file-000.mp4"
    dataset_root = tmp_path / "dataset"
    (dataset_root / "videos" / "chunk-000").mkdir(parents=True)
    (dataset_root / video_relpath).write_bytes(b"")
    storage = LocalStorage(str(dataset_root))

    video_ref = EpisodeVideoRef(
        episode_index=0,
        relpath=video_relpath,
        from_timestamp=100.0,
        to_timestamp=to_timestamp,
    )
    episode = _fake_episode()
    row_times = np.arange(_LENGTH) / _FPS

    def fake_read_file_episodes(storage_arg, meta_arg, specs, layouts, rows):
        assert rows == [meta_row]
        return {meta_row.episode_index: episode}

    def fake_read_row_times(storage_arg, data_path_template, meta_row_arg, fps):
        assert meta_row_arg is meta_row
        assert fps == _FPS
        return row_times, "timestamp_column"

    captured: dict = {"hud": [], "query_times": None}

    def fake_decode_frames(path, query_times, tolerance):
        captured["query_times"] = list(query_times)
        for index in range(len(query_times)):
            yield index, np.zeros((8, 8, 3), dtype=np.uint8)

    def fake_draw_frame(frame_rgb, camera_arg, arms, hud_lines_arg, axis_length=0.05):
        captured["hud"].append(hud_lines_arg)
        return frame_rgb

    monkeypatch.setattr(
        "dfp.lerobot.reader.read_file_episodes", fake_read_file_episodes
    )
    monkeypatch.setattr("dfp.diagnostics.fk_video.read_row_times", fake_read_row_times)
    monkeypatch.setattr("dfp.diagnostics.fk_video.decode_frames", fake_decode_frames)
    monkeypatch.setattr("dfp.diagnostics.fk_video.draw_frame", fake_draw_frame)

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    row = _row(
        keep_segments=[[0, 4], [7, 10]],
        slices=[
            {
                "segment": [0, 5],
                "status": "filter",
                "metrics": {"filter_reasons": ["right:trans_max>0.02"]},
            },
            {"segment": [5, 10], "status": "pass", "metrics": {"filter_reasons": []}},
        ],
    )

    entry = _render_episode(
        _RenderContext(
            storage=storage,
            meta=type("Meta", (), {"data_path_template": "unused", "fps": _FPS})(),
            specs={},
            layouts={},
            stage="fk_consistency",
            stage_config=_STAGE_CONFIG,
            camera=_camera(),
            model=_FakeModel(),
            contexts={"right": object()},
            out_dir=out_dir,
            axis_length=0.05,
            crf=20,
        ),
        row=row,
        meta_row=meta_row,
        video_ref=video_ref,
        selection=Selection(0, "worst", 0.07),
    )
    return entry, captured, row_times, video_ref


def test_render_episode_query_times_are_from_timestamp_plus_row_times(
    tmp_path, monkeypatch
):
    entry, captured, row_times, video_ref = _render(tmp_path, monkeypatch)

    expected = [video_ref.from_timestamp + t for t in row_times]
    assert captured["query_times"] == pytest.approx(expected)


def test_render_episode_indexes_episode_signals_by_the_episode_local_frame(
    tmp_path, monkeypatch
):
    entry, captured, _, _ = _render(tmp_path, monkeypatch)

    # trans == frame index exactly (see _fake_episode's comment): the arm_text
    # line at HUD position i must therefore read "trans=i.0000", proving the
    # frame_index used to slice episode.signals was the episode-local i, not
    # a dataset-global row offset.
    for index in range(_LENGTH):
        arm_line = captured["hud"][index][1]
        assert arm_line == f"right trans={index:.4f} rot=0.00"


def test_render_episode_hud_flags_follow_keep_segments_and_sampling(
    tmp_path, monkeypatch
):
    entry, captured, _, _ = _render(tmp_path, monkeypatch)

    # keep_segments = [[0,4],[7,10]] -> kept {0,1,2,3,7,8,9}, trimmed {4,5,6}.
    # frame_stride=3 over two slices ([0,5) and the late-starting [5,10)) ->
    # sampled {0,3} + {5,8} (slice-local [0,3] offset by each slice's start).
    expected_flags = {
        0: "kept sampled",
        1: "kept",
        2: "kept",
        3: "kept sampled",
        4: "trimmed",
        5: "trimmed sampled",
        6: "trimmed",
        7: "kept",
        8: "kept sampled",
        9: "kept",
    }
    for index, flags in expected_flags.items():
        first_line = captured["hud"][index][0]
        assert first_line == f"frame {index}/{_LENGTH}  {flags}"


def test_render_episode_reports_verdict_and_manifest_fields(tmp_path, monkeypatch):
    entry, captured, _, video_ref = _render(tmp_path, monkeypatch)

    assert entry["episode_index"] == 0
    assert entry["verdict"] == "filter"
    assert entry["frames"] == _LENGTH
    assert entry["unmatched_frames"] == 0
    assert entry["row_time_source"] == "timestamp_column"
    assert entry["output"] == "episode_000000.mp4"


def test_render_episode_rejects_a_query_beyond_to_timestamp(tmp_path, monkeypatch):
    # from_timestamp=100.0 plus row_times up to 0.9s puts the last query near
    # 100.9s, far past a to_timestamp of 50.0 -- this is the near-free guard
    # on the row timebase (double-applied/missing from_timestamp, or a
    # timestamp column that is file- rather than episode-relative).
    with pytest.raises(ValueError, match=r"episode 0.*to_timestamp"):
        _render(tmp_path, monkeypatch, to_timestamp=50.0)
