from tests.support.vlm_config import configure_vlm
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from dfp.config.source import strict_merge
from dfp.diagnostics.video import FrameWriter
from dfp.filters.base import StageStatus, validate_stage_result
from dfp.filters.video_quality import (
    VideoQualityFilter,
    VideoQualitySchema,
    _validate as validate_video,
)
from dfp.filters.instruction_consistency import (
    InstructionConsistencyFilter,
    InstructionSchema,
    _resolve,
    _validate as validate_instruction,
    parse_verdict,
)
from dfp.lerobot.reader import read_file_episodes, make_slice
from dfp.lerobot.meta import load_meta, flatten_feature_names
from dfp.lerobot.signals import SignalSpec, derive_layout
from dfp.media.source import MediaSource, match_pts
from dfp.storage import open_storage
from dfp.utils.vlm import VLMResponse, VLMError
from tests.support.v3fixture import build_v3_dataset


@pytest.fixture
def video_dataset(tmp_path):
    root = tmp_path / "dataset"
    x = np.zeros((40, 2))
    build_v3_dataset(
        root,
        [{"index": 0, "state": x, "action": x}, {"index": 1, "state": x, "action": x}],
        fps=10,
        state_dim=2,
    )
    info = json.loads((root / "meta/info.json").read_text())
    info["chunks_size"] = 1000
    (root / "meta/info.json").write_text(json.dumps(info))
    ep_path = root / "meta/episodes/chunk-000/file-000.parquet"
    table = pq.read_table(ep_path).to_pydict()
    for name, values in {
        "chunk_index": [0, 0],
        "file_index": [0, 0],
        "from_timestamp": [0.0, 4.0],
        "to_timestamp": [4.0, 8.0],
    }.items():
        table["videos/observation.images.top/" + name] = values
    pq.write_table(pa.table(table), ep_path)
    data_path = root / "data/chunk-000/file-000.parquet"
    table = pq.read_table(data_path).to_pydict()
    table["timestamp"] = list(np.arange(40) / 10) * 2
    table["task_index"] = [0] * 80
    pq.write_table(pa.table(table), data_path)
    video = root / "videos/observation.images.top/chunk-000/file-000.mp4"
    video.parent.mkdir(parents=True)
    with FrameWriter(video, 32, 32, 10, 18) as writer:
        for i in range(80):
            value = 0 if 15 <= i < 25 else (200 if i < 40 else 100)
            writer.write(np.full((32, 32, 3), value, np.uint8))
    storage = open_storage(str(root))
    meta = load_meta(storage)
    specs = {"state": SignalSpec("observation.state")}
    layouts = {
        "state": derive_layout(
            specs["state"], flatten_feature_names(meta.features["observation.state"])
        )
    }
    episodes = read_file_episodes(
        storage, meta, specs, layouts, meta.episodes, with_context=True
    )
    return MediaSource(storage, meta, str(root)), episodes, specs, layouts


def test_real_video_black_and_cached_shared_file(video_dataset, tmp_path, monkeypatch):
    media, episodes, specs, layouts = video_dataset
    cfg = strict_merge(
        VideoQualitySchema,
        {
            "video_keys": ["observation.images.top"],
            "cache_dir": str(tmp_path / "cache"),
            "static_scope": "off",
            "report_only": False,
        },
    )
    validate_video("video", cfg, specs)
    filt = VideoQualityFilter("video", cfg)
    filt.media = media
    result = filt.evaluate(episodes[0])
    assert result.keep_segments == [[0, 15], [25, 40]]
    validate_stage_result(result, "frame", 40, episode_index=0, stage_name="video")
    # Same physical file: second episode reuses cached metrics, no decoding.
    import av

    monkeypatch.setattr(
        av, "open", lambda *a, **k: pytest.fail("cache should avoid decode")
    )
    assert filt.evaluate(episodes[1]).keep_segments == [[0, 40]]
    sliced = make_slice(episodes[0], 10, 30, specs, layouts)
    assert sliced.frame_offset == 10
    assert filt.evaluate(sliced).keep_segments == [[0, 5], [15, 20]]
    np.testing.assert_allclose(sliced.row_times, np.arange(10, 30) / 10)


def test_c2_rgb_frames_use_episode_and_slice_timestamps(video_dataset, tmp_path):
    media, episodes, specs, layouts = video_dataset
    cfg = {
        "cache_dir": str(tmp_path / "cache"),
        "cache_max_bytes": 10000000,
        "time_tolerance_frames": 0.5,
    }
    first = make_slice(episodes[0], 15, 25, specs, layouts)
    second = make_slice(episodes[1], 15, 25, specs, layouts)
    indices = np.array([0, 5, 9])
    black = list(media.rgb_frames(first, "observation.images.top", indices, cfg))
    gray = list(media.rgb_frames(second, "observation.images.top", indices, cfg))
    assert [i for i, _ in black] == indices.tolist()
    assert all(frame.shape == (32, 32, 3) and frame.mean() < 5 for _, frame in black)
    assert all(90 < frame.mean() < 110 for _, frame in gray)


def test_c2_pipeline_real_video_and_urdf_with_stub_segmenter(
    video_dataset, tmp_path, monkeypatch
):
    pytest.importorskip("trimesh")
    from dataclasses import asdict
    from dfp.filters import video_state_consistency as c2
    from dfp.runner.pipeline import RuntimeGroup, evaluate_episode

    media, episodes, specs, layouts = video_dataset
    mesh = tmp_path / "robot.obj"
    mesh.write_text("v -1 -1 1\nv 1 -1 1\nv 1 1 1\nv -1 1 1\nf 1 2 3\nf 1 3 4\n")
    model = tmp_path / "robot.urdf"
    model.write_text("""<robot name="test"><link name="base"/><link name="tip">
    <visual><geometry><mesh filename="robot.obj"/></geometry></visual></link>
    <joint name="slide" type="prismatic"><parent link="base"/><child link="tip"/>
    <axis xyz="1 0 0"/></joint></robot>""")
    camera = tmp_path / "camera.yaml"
    camera.write_text(
        json.dumps(
            dict(
                video_key="observation.images.top",
                width=32,
                height=32,
                fx=16.0,
                fy=16.0,
                cx=16.0,
                cy=16.0,
                world_pos=[0.0, 0.0, 0.0],
                world_quat=[0.0, 1.0, 0.0, 0.0],
                arm_bases={"arm": dict(pos=[0.0, 0.0, 0.0], quat=[1.0, 0.0, 0.0, 0.0])},
            )
        )
    )
    cfg = asdict(c2.VideoStateSchema())
    cfg.update(
        camera_paths=[str(camera)],
        cache_dir=str(tmp_path / "cache"),
        report_only=False,
        arms=[
            dict(
                name="arm",
                urdf_path=str(model),
                root_link="base",
                package_dirs={},
                joints=[
                    dict(
                        signal="state", dims=[0], names=["slide"], scales=[], offsets=[]
                    )
                ],
            )
        ],
    )

    def segment(rgb):
        assert 90 < rgb.mean() < 110  # second episode in the shared MP4
        return np.ones(rgb.shape[:2], bool)

    monkeypatch.setattr(
        c2, "SAM3Segmenter", lambda cfg: SimpleNamespace(segment=segment)
    )
    filt = c2.VideoStateConsistencyFilter("c2", cfg)
    filt.media = media
    groups = [RuntimeGroup("quality", {"c2": filt})]
    outcome = evaluate_episode(episodes[1], groups, specs, layouts, 1)
    assert outcome.status == "kept"

    def fail(rgb):
        raise RuntimeError("SAM3 inference failure")

    filt._segmenter.segment = fail
    outcome = evaluate_episode(episodes[1], groups, specs, layouts, 1)
    assert outcome.status == "failed"
    assert "SAM3 inference failure" in outcome.error


def test_static_candidates_and_report_only(video_dataset, tmp_path):
    media, episodes, specs, _ = video_dataset
    cfg = strict_merge(
        VideoQualitySchema,
        {
            "video_keys": ["observation.images.top"],
            "cache_dir": str(tmp_path / "cache"),
            "static_seconds": 2.0,
            "motion_signals": ["state"],
        },
    )
    filt = VideoQualityFilter("video", cfg)
    filt.media = media
    result = filt.evaluate(episodes[1])
    assert result.keep_segments == [[0, 40]]
    assert result.metrics["flagged_frames"] == 40
    cfg["report_only"] = False
    assert filt.evaluate(episodes[1]).status is StageStatus.FILTER


def test_missing_frames_and_proprioceptive_motion(tmp_path):
    from tests.unit.test_sudden_change import _episode

    ep = _episode(np.arange(20)[:, None].astype(float))
    cfg = strict_merge(
        VideoQualitySchema,
        {
            "video_keys": ["cam"],
            "cache_dir": str(tmp_path),
            "static_seconds": 0.1,
            "static_scope": "all",
            "report_only": False,
            "motion_signals": ["state"],
        },
    )
    data = {
        "match": np.r_[-1, np.arange(19)],
        "mean": np.ones(19) * 100,
        "high": np.ones(19) * 100,
        "delta": np.zeros(19),
        "decode_error": "InvalidDataError",
    }
    filt = VideoQualityFilter("video", cfg)
    filt.media = SimpleNamespace(quality_features=lambda *a: data)
    result = filt.evaluate(ep)
    assert result.keep_segments == [
        [1, 20]
    ]  # Moving joint protects static-looking images.


def test_match_pts_nearest_and_missing():
    np.testing.assert_array_equal(
        match_pts(np.array([0.0, 0.1, 0.3]), np.array([0.0, 0.12, 0.2, 0.4]), 0.03),
        [0, 1, -1, -1],
    )


def instruction_filter(tmp_path, monkeypatch, media):
    configure_vlm(tmp_path, monkeypatch)
    cfg = strict_merge(
        InstructionSchema,
        {
            "video_keys": ["observation.images.top"],
            "cache_dir": str(tmp_path / "cache"),
            "models": ["model-a"],
            "report_only": False,
            "min_request_interval": 0.0,
        },
    )
    cfg = _resolve(cfg, tmp_path / "c1.yaml")
    filt = InstructionConsistencyFilter("c1", cfg)
    filt.media = media
    return filt


def test_two_judges_cache_and_disagreement(video_dataset, tmp_path, monkeypatch):
    media, episodes, _, _ = video_dataset
    filt = instruction_filter(tmp_path, monkeypatch, media)
    filt.config["models"] = ["model-a", "model-b"]
    validate_instruction("c1", filt.config, {})
    calls = []

    def judge(self, prompt, *, model, image_urls):
        calls.append(model)
        assert "pick and place" in prompt and len(image_urls) == 1
        verdict = "aligned" if model == "model-a" else "misaligned"
        return VLMResponse(
            model,
            json.dumps({"verdict": verdict, "reason": "visible evidence"}),
            "stop",
            "id",
        )

    monkeypatch.setattr("dfp.utils.vlm.VLMClient.chat", judge)
    result = filt.evaluate(episodes[1])
    assert result.status is StageStatus.NOT_APPLICABLE
    assert result.metrics["verdict"] == "uncertain"
    assert len(calls) == 2
    assert filt.evaluate(episodes[1]).metrics == result.metrics
    assert len(calls) == 2


def test_api_failure_is_failed_not_misaligned(video_dataset, tmp_path, monkeypatch):
    media, episodes, _, _ = video_dataset
    filt = instruction_filter(tmp_path, monkeypatch, media)

    def fail(*a, **k):
        raise VLMError("VLM HTTP error 429")

    monkeypatch.setattr("dfp.utils.vlm.VLMClient.chat", fail)
    assert filt.evaluate(episodes[0]).status is StageStatus.FAILED
    assert not list((tmp_path / "cache/vlm").glob("*.json"))


@pytest.mark.parametrize(
    "text", ["{}", "[]", "null", "```json\n{}\n```", '{"verdict":"yes","reason":"x"}']
)
def test_strict_vlm_output(text):
    with pytest.raises(VLMError):
        parse_verdict(text)


def test_c3_serial_pool_pipeline_parity(video_dataset, tmp_path):
    import yaml
    from dfp.config import load_run_config
    from dfp.runner.pipeline import run_shard

    media, _, _, _ = video_dataset

    def write(name, obj):
        (tmp_path / name).write_text(yaml.safe_dump(obj))

    write(
        "dataset.yaml",
        {
            "name": "video_test",
            "root_uri": media.root_uri,
            "signals": {"state": {"source_key": "observation.state"}},
        },
    )
    write(
        "filter.yaml",
        {
            "type": "VideoQualityFilter",
            "video_keys": ["observation.images.top"],
            "static_scope": "off",
            "report_only": False,
            "cache_dir": str(tmp_path / "shared-cache"),
        },
    )
    write(
        "run.yaml",
        {
            "dataset": "dataset.yaml",
            "output_root": str(tmp_path / "unused"),
            "partition": {"num_shards": 1},
            "executor": {"kind": "serial", "workers": 1},
            "pipeline": [
                {
                    "group": "video",
                    "stages": {
                        "video": {"type": "VideoQualityFilter", "config": "filter.yaml"}
                    },
                }
            ],
        },
    )
    path = str(tmp_path / "run.yaml")
    serial = run_shard(load_run_config(path), output_root=tmp_path / "serial")
    pool = run_shard(
        load_run_config(path, executor_kind="pool", workers=2),
        output_root=tmp_path / "pool",
    )
    for name in ("episodes.jsonl", "events.jsonl", "summary.json"):
        assert (serial / name).read_bytes() == (pool / name).read_bytes()
    rows = [
        json.loads(line)
        for line in (serial / "episodes.jsonl").read_text().splitlines()
    ]
    assert rows[0]["keep_segments"] == [[0, 15], [25, 40]]
    assert rows[1]["keep_segments"] == [[0, 40]]


@pytest.mark.parametrize(
    "models",
    [
        ["model-a"],
        ["model-a", "model-b"],
    ],
)
def test_unanimous_mismatch_filters_and_missing_instruction_na(
    video_dataset, tmp_path, monkeypatch, models
):
    media, episodes, _, _ = video_dataset
    filt = instruction_filter(tmp_path, monkeypatch, media)
    filt.config["models"] = models
    monkeypatch.setattr(
        "dfp.utils.vlm.VLMClient.chat",
        lambda self, prompt, *, model, image_urls: VLMResponse(
            model, '{"verdict":"misaligned","reason":"different object"}', "stop", None
        ),
    )
    assert filt.evaluate(episodes[0]).status is StageStatus.FILTER
    filt.config["report_only"] = True
    assert filt.evaluate(episodes[0]).status is StageStatus.PASS
    no_task = replace(episodes[0], task_indices=np.array([999] * 40))
    assert filt.evaluate(no_task).status is StageStatus.NOT_APPLICABLE


def test_static_detection_checks_intervening_video_frames(tmp_path):
    from tests.unit.test_sudden_change import _episode

    ep = _episode(np.zeros((20, 1)))
    cfg = strict_merge(
        VideoQualitySchema,
        {
            "video_keys": ["cam"],
            "static_scope": "all",
            "static_seconds": 0.1,
            "report_only": False,
            "cache_dir": str(tmp_path),
        },
    )
    delta = np.zeros(40)
    delta[1::2] = 10  # Motion occurs only between matched state frames.
    data = {
        "match": np.arange(0, 40, 2),
        "mean": np.full(40, 100),
        "high": np.full(40, 100),
        "delta": delta,
        "decode_error": "",
    }
    filt = VideoQualityFilter("video", cfg)
    filt.media = SimpleNamespace(quality_features=lambda *a: data)
    assert filt.evaluate(ep).metrics["flagged_frames"] == 0


def test_static_detection_protects_gripper_transition(tmp_path):
    from tests.unit.test_sudden_change import _episode

    values = np.zeros((60, 1))
    values[30:] = 1
    ep = _episode(values, roles=["gripper"])
    cfg = strict_merge(
        VideoQualitySchema,
        {
            "video_keys": ["cam"],
            "static_scope": "all",
            "static_seconds": 0.1,
            "report_only": False,
            "cache_dir": str(tmp_path),
            "motion_signals": ["state"],
            "gripper_protection_seconds": 0.2,
        },
    )
    data = {
        "match": np.arange(60),
        "mean": np.full(60, 100),
        "high": np.full(60, 100),
        "delta": np.zeros(60),
        "decode_error": "",
    }
    filt = VideoQualityFilter("video", cfg)
    filt.media = SimpleNamespace(quality_features=lambda *a: data)
    assert filt.evaluate(ep).keep_segments == [[24, 37]]


def test_c1_default_single_model_episode_first_frame(
    video_dataset, tmp_path, monkeypatch
):
    import base64
    import io
    from PIL import Image

    media, episodes, _, _ = video_dataset
    filt = instruction_filter(tmp_path, monkeypatch, media)
    validate_instruction("c1", filt.config, {})
    calls = []

    def judge(self, prompt, *, model, image_urls):
        calls.append(model)
        assert len(image_urls) == 1
        rgb = np.asarray(
            Image.open(io.BytesIO(base64.b64decode(image_urls[0].split(",", 1)[1])))
        )
        # Episode 1 starts at 4s (gray=100), not MP4 start (gray=200).
        assert abs(float(rgb.mean()) - 100) < 5
        assert "INITIAL scene" in prompt and "pick and place" in prompt
        return VLMResponse(
            model, '{"verdict":"aligned","reason":"no obvious conflict"}', "stop", None
        )

    monkeypatch.setattr("dfp.utils.vlm.VLMClient.chat", judge)
    result = filt.evaluate(episodes[1])
    assert result.status is StageStatus.PASS
    assert result.metrics["evidence"] == [
        {"video_key": "observation.images.top", "frame": 0, "time": 0.0}
    ]
    assert calls == ["model-a"]
    assert filt.evaluate(episodes[1]).metrics == result.metrics
    assert len(calls) == 1


@pytest.mark.parametrize(
    "models", [[], ["model-a", "model-a"], [""], ["has space"]]
)
def test_invalid_models(models):
    cfg = strict_merge(InstructionSchema, {"video_keys": ["cam"], "models": models})
    with pytest.raises(ValueError, match="models"):
        validate_instruction("c1", cfg, {})


def test_any_model_name_is_accepted():
    cfg = strict_merge(
        InstructionSchema, {"video_keys": ["cam"], "models": ["my-vlm"]}
    )
    validate_instruction("c1", cfg, {})


@pytest.mark.parametrize("task", [None, "", "  "])
def test_c1_missing_instruction_avoids_media_and_api(
    video_dataset, tmp_path, monkeypatch, task
):
    _, episodes, _, _ = video_dataset
    media = SimpleNamespace(
        instruction=lambda ep: task,
        frame_urls=lambda *a: pytest.fail("no annotation must not decode video"),
    )
    filt = instruction_filter(tmp_path, monkeypatch, media)
    monkeypatch.setattr(
        "dfp.utils.vlm.VLMClient.chat", lambda *a, **k: pytest.fail("no API call")
    )
    assert filt.evaluate(episodes[0]).status is StageStatus.NOT_APPLICABLE


def test_c1_missing_first_frame_and_trimmed_slice_skip(
    video_dataset, tmp_path, monkeypatch
):
    _, episodes, specs, layouts = video_dataset
    queries = []

    def frames(ep, key, indices, cfg):
        queries.append(indices.tolist())
        return []

    filt = instruction_filter(
        tmp_path,
        monkeypatch,
        SimpleNamespace(
            instruction=lambda ep: "pick and place",
            frame_urls=frames,
        ),
    )
    monkeypatch.setattr(
        "dfp.utils.vlm.VLMClient.chat", lambda *a, **k: pytest.fail("no API call")
    )
    assert (
        filt.evaluate(episodes[0]).metrics["na_reason"] == "insufficient_video_evidence"
    )
    assert queries == [[0]]
    sliced = make_slice(episodes[0], 10, 30, specs, layouts)
    assert (
        filt.evaluate(sliced).metrics["na_reason"] == "episode_first_frame_unavailable"
    )
    assert queries == [[0]]


@pytest.mark.parametrize("format", ["parquet", "jsonl"])
def test_task_metadata_ignores_null_and_blank_text(tmp_path, format):
    from dfp.lerobot.meta import _load_tasks

    (tmp_path / "meta").mkdir()
    rows = [
        {"task_index": i, "task": task}
        for i, task in enumerate([None, " ", " pick up cup "])
    ]
    path = tmp_path / "meta" / f"tasks.{format}"
    if format == "parquet":
        pq.write_table(pa.Table.from_pylist(rows), path)
    else:
        path.write_text("\n".join(json.dumps(row) for row in rows))
    storage = open_storage(str(tmp_path))
    snapshot = {obj.relpath: obj for obj in storage.list_objects("meta/")}
    assert _load_tasks(storage, snapshot) == {2: "pick up cup"}
