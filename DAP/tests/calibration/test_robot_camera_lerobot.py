"""Episode calibration geometry and shared incremental assembly contracts."""
import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from dap.outputs.metadata import hf_feature
from dap.annotations.robot_camera_calibration.dataset import ALIGNMENT, read_episode
from dap.registry import DEFAULT_STATE_COLUMNS
from dap.annotations.robot_camera_calibration.schema import annotation_features, episode_values
from dap.annotations.robot_camera_calibration.render import POINT_TYPE
from dap.outputs.parquet import merge_parts, verify_table

@pytest.fixture
def source_dataset(tmp_path: Path) -> Path:
    """Use nonzero global indices and independently numbered data/video shards."""
    dataset = tmp_path / "source/task/schema=mono"
    meta = dataset / "meta"
    (meta / "episodes/chunk-000").mkdir(parents=True)
    (meta / "provenance/chunk-000").mkdir(parents=True)
    (dataset / "data/chunk-002").mkdir(parents=True)
    camera = "videos/observation.images.top_camera"
    rows = []
    for episode, file_index in ((7, 12), (8, 13)):
        video = dataset / camera / f"chunk-003/file-{file_index:03d}.mp4"
        video.parent.mkdir(parents=True, exist_ok=True)
        video.touch()
        rows.append(
            {
                "episode_index": episode,
                "length": 2,
                "data/chunk_index": 2,
                "data/file_index": 5,
                camera + "/chunk_index": 3,
                camera + "/file_index": file_index,
                camera + "/from_timestamp": 1.0,
                camera + "/to_timestamp": 1.0 + 2 / 30,
            }
        )
    pq.write_table(
        pa.Table.from_pylist(rows), meta / "episodes/chunk-000/file-000.parquet"
    )
    pq.write_table(
        pa.table({"task_index": [1], "task": ["test"]}), meta / "tasks.parquet"
    )
    pq.write_table(
        pa.table(
            {
                "episode_index": [7, 8],
                "raw_episode_uuid": ["uuid-7", "uuid-8"],
                "raw_remote_path": ["remote:7.mcap", "remote:8.mcap"],
            }
        ),
        meta / "provenance/chunk-000/file-000.parquet",
    )
    table = pa.table(
        {
            "timestamp": pa.array([0, 1 / 30, 0, 1 / 30], type=pa.float64()),
            "frame_index": [0, 1, 0, 1],
            "episode_index": [7, 7, 8, 8],
            "index": [100, 101, 102, 103],
            "task_index": [1, 1, 1, 1],
            "states.left_joint.position": [[0.0] * 6] * 4,
            "states.right_joint.position": [[0.0] * 6] * 4,
            "states.left_gripper.position": [0.5] * 4,
            "states.right_gripper.position": [0.5] * 4,
        }
    )
    pq.write_table(table, dataset / "data/chunk-002/file-005.parquet")
    features = {
        name: {
            "dtype": "float64" if name == "timestamp" else "int64",
            "shape": [1],
            "names": None,
        }
        for name in ALIGNMENT
    }
    (meta / "info.json").write_text(
        json.dumps(
            {
                "codebase_version": "v3.0",
                "fps": 30,
                "total_frames": 4,
                "total_episodes": 2,
                "total_tasks": 1,
                "robot_type": "yam",
                "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
                "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
                "features": features,
            }
        )
    )
    return dataset

def make_run(tmp_path: Path, dataset: Path, episode: int) -> Path:
    """Create a completed episode with a nonidentity metric camera-to-world pose."""
    run = tmp_path / f"run-{episode}"
    run.mkdir()
    source = pq.ParquetFile(dataset / "data/chunk-002/file-005.parquet").read(
        columns=ALIGNMENT
    )
    alignment = source.slice(0 if episode == 7 else 2, 2)
    record = dict(
        uv_px=[10.0, 20.0], camera_xyz_m=[0.1, 0.2, 1.0], in_front=True, in_frame=True
    )
    points = alignment.append_column(
        "left_gripper", pa.array([record] * 2, type=POINT_TYPE)
    )
    behind = dict(
        uv_px=[None, None],
        camera_xyz_m=[0.0, 0.0, -1.0],
        in_front=False,
        in_frame=False,
    )
    points = points.append_column(
        "right_gripper", pa.array([behind] * 2, type=POINT_TYPE)
    )
    pq.write_table(points, run / "points.parquet")
    pose = np.eye(4)
    pose[:3, 3] = [0.3, 0.4, 1.7]
    result = dict(
        world_T_camera=pose.tolist(),
        camera_T_world=np.linalg.inv(pose).tolist(),
        episode_uuid=f"uuid-{episode}",
        quality={"passed": True},
    )
    (run / "final_extrinsics.json").write_text(json.dumps(result))
    (run / "quality.json").write_text(json.dumps({"passed": True}))
    (run / "status.json").write_text(json.dumps({"status": "complete"}))
    (run / "episode.json").write_text(
        json.dumps(
            {
                "dataset": str(dataset),
                "episode_index": episode,
                "episode_uuid": f"uuid-{episode}",
                "length": 2,
                "camera_stream": "videos/observation.images.top_camera",
                "video": "source.mp4",
                "video_start_frame": 30,
                "width": 100,
                "height": 80,
            }
        )
    )
    return run

def test_read_episode_uses_independent_shards_and_video_offset(
    source_dataset: Path,
) -> None:
    """Read actual state rows while mocking only the video decoder boundary."""
    with patch("dap.annotations.robot_camera_calibration.dataset.cv2.VideoCapture") as video:
        video.return_value.isOpened.return_value = True
        video.return_value.get.side_effect = [100, 80, 30, 60]
        info, alignment, states = read_episode(
            source_dataset, 8, camera="observation.images.top_camera", state_columns=DEFAULT_STATE_COLUMNS, episode_uuid="uuid-8")
    assert info["source_data"].endswith("data/chunk-002/file-005.parquet")
    assert info["video"].endswith("chunk-003/file-013.mp4")
    assert info["video_start_frame"] == 30
    assert alignment["index"].to_pylist() == [102, 103]
    assert states["left_joint"].shape == (2, 6)

def test_invalid_point_depth_rejected(tmp_path: Path, source_dataset: Path) -> None:
    """Invalid geometry cannot be disguised as a valid in-frame EE point."""
    run = make_run(tmp_path, source_dataset, 7)
    points = pq.ParquetFile(run / "points.parquet").read()
    records: list[dict[str, Any]] = points["right_gripper"].to_pylist()
    records[0]["in_frame"] = True
    points = points.set_column(
        points.column_names.index("right_gripper"),
        "right_gripper",
        pa.array(records, type=POINT_TYPE),
    )
    with pytest.raises(ValueError, match="behind-camera"):
        episode_values(points, json.loads((run / "final_extrinsics.json").read_text()), pose_source="fitted", endpoints=("left_gripper", "right_gripper"))


def episode_parts(run: Path) -> dict[str, pa.Table]:
    """Apply the production schema transforms to realistic episode diagnostics."""
    points = pq.ParquetFile(run / 'points.parquet').read()
    values = episode_values(points, json.loads((run / 'final_extrinsics.json').read_text()), pose_source="fitted", endpoints=("left_gripper", "right_gripper"))
    return {kind: points.select(ALIGNMENT).append_column(f'observation.{kind}.top_camera', value)
            for kind, value in values.items()}


@pytest.mark.parametrize('kind', ['camera_pose', 'ee_trace'])
def test_episode_parts_merge_without_replacing_other_rows(tmp_path: Path, source_dataset: Path, kind: str) -> None:
    """Separate episodes preserve alignment, missing values and already accepted data."""
    source = pq.ParquetFile(source_dataset / 'data/chunk-002/file-005.parquet').read(columns=ALIGNMENT)
    first = episode_parts(make_run(tmp_path, source_dataset, 7))[kind]
    second = episode_parts(make_run(tmp_path, source_dataset, 8))[kind]
    feature = f'observation.{kind}.top_camera'
    partial = merge_parts(source, None, [first], dense=True)
    if kind == 'camera_pose':
        assert np.isnan(partial[feature][2].as_py()).all()
        assert np.asarray(partial[feature][0].as_py()).reshape(4, 4)[:3, 3] == pytest.approx([.3, .4, 1.7])
    else:
        assert partial[feature][2].as_py() is None
        pair = partial[feature][0].as_py()
        assert [item['side'] for item in pair] == ['left_ee', 'right_ee']
        assert pair[1]['centroid'] == [None, None]
        assert pair[0]['world_xyz_m'] == pytest.approx([.4, .6, 2.7])
    merged = merge_parts(source, partial, [second, first], dense=True)
    assert merged.select(ALIGNMENT).equals(source)
    assert merged[feature].slice(0, 2).equals(first[feature])
    assert merged[feature].null_count == 0
    path = tmp_path / f'{kind}.parquet'
    pq.write_table(merged, path)
    verify_table(path, merged)
    datasets = pytest.importorskip('datasets')
    loaded = datasets.Dataset.from_parquet(str(path), cache_dir=str(tmp_path / 'hf-cache'))
    assert len(loaded[0][feature]) == (16 if kind == 'camera_pose' else 2)


@pytest.mark.parametrize('problem', ['pose', 'alignment', 'conflict'])
def test_invalid_or_conflicting_episode_result_rejected(tmp_path: Path, source_dataset: Path, problem: str) -> None:
    """Reject inconsistent geometry, changed source indices and destructive updates."""
    run = make_run(tmp_path, source_dataset, 7)
    source = pq.ParquetFile(source_dataset / 'data/chunk-002/file-005.parquet').read(columns=ALIGNMENT)
    if problem == 'pose':
        pose = json.loads((run / 'final_extrinsics.json').read_text())
        pose['world_T_camera'][0][0] = 2
        with pytest.raises(ValueError, match='pose'):
            episode_values(pq.ParquetFile(run / 'points.parquet').read(), pose, pose_source="fitted", endpoints=("left_gripper", "right_gripper"))
    else:
        part = episode_parts(run)['camera_pose']
        original = merge_parts(source, None, [part], dense=True)
        if problem == 'alignment':
            part = part.set_column(0, 'timestamp', pa.array([8., 9.]))
        else:
            feature = part.column_names[-1]
            part = part.set_column(5, feature, pa.array([[0.] * 16] * 2, type=part[feature].type))
        with pytest.raises(ValueError):
            merge_parts(source, original, [part], dense=True)


def test_feature_semantics_and_float64_metadata() -> None:
    """FK points and camera-to-world poses keep their actual coordinate semantics."""
    features = annotation_features()
    assert not features['camera_pose']['info']['episode_origin_normalized']
    assert 'NOT a mask centroid' in features['ee_trace']['info']['centroid']
    assert 'mask_rle' not in features['ee_trace']['names']
    assert hf_feature(pa.float64())['dtype'] == 'float64'
