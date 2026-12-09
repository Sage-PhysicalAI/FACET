"""Scene-derived intrinsics, path templates and converted-episode reading."""

from __future__ import annotations

import json
from pathlib import Path
import struct
from unittest.mock import patch

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from dap.annotations.robot_camera_calibration.adapters import resolve_path
from dap.annotations.robot_camera_calibration.dataset import read_episode
from dap.registry import DEFAULT_STATE_COLUMNS

CAMERA = "observation.images.top"
SOURCE_ID = "episode_019fac6b-82e8-7d6b-97c4-000000000003"


def read(dataset: Path, episode: int = 3, **options: object) -> tuple[dict, pa.Table, dict]:
    """Read an episode with the camera and state columns declared by the node."""
    return read_episode(dataset, episode, **{"camera": CAMERA, "state_columns": DEFAULT_STATE_COLUMNS,
                                             "episode_uuid": SOURCE_ID, **options})


@pytest.fixture
def sim_dataset(tmp_path: Path) -> Path:
    """Create two converted episodes whose scene is selected by source identity."""
    info = {'codebase_version': 'v3.0', 'robot_type': 'YAM', 'fps': 30,
            'data_path': 'data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet',
            'video_path': 'videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4'}
    (tmp_path / 'meta/episodes/chunk-000').mkdir(parents=True)
    (tmp_path / 'meta/info.json').write_text(json.dumps(info))
    rows = []
    for episode in (2, 3):
        start = (episode - 2) * 8
        rows.append({'episode_index': episode, 'length': 8,
                     'episode_id': f'episode_019fac6b-82e8-7d6b-97c4-{episode:012d}',
                     'task_name': 'ball_tray_balancing', 'data/chunk_index': 0, 'data/file_index': 0,
                     f'videos/{CAMERA}/chunk_index': 0, f'videos/{CAMERA}/file_index': 0,
                     f'videos/{CAMERA}/from_timestamp': start / 30, f'videos/{CAMERA}/to_timestamp': (start + 8) / 30})
    pq.write_table(pa.Table.from_pylist(rows), tmp_path / 'meta/episodes/chunk-000/file-000.parquet')
    columns = {'timestamp': [index / 30 for index in list(range(8)) * 2],
               'frame_index': list(range(8)) * 2, 'episode_index': [2] * 8 + [3] * 8,
               'index': list(range(16)), 'task_index': [0] * 16}
    for side in ('left', 'right'):
        columns[f'states.{side}_joint.position'] = [[index / 100] * 6 for index in range(16)]
        columns[f'states.{side}_gripper.position'] = [[0.5]] * 16
    (tmp_path / 'data/chunk-000').mkdir(parents=True)
    pq.write_table(pa.table(columns), tmp_path / 'data/chunk-000/file-000.parquet')
    video = tmp_path / f'videos/{CAMERA}/chunk-000/file-000.mp4'
    video.parent.mkdir(parents=True)
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'mp4v'), 30, (64, 48))
    assert writer.isOpened()
    for index in range(16):
        writer.write(np.full((48, 64, 3), index * 10, dtype=np.uint8))
    writer.release()
    return tmp_path


def test_reads_converted_episode_with_declared_columns(sim_dataset: Path) -> None:
    """Keep selected converted rows, physical video offsets and the declared identity."""
    info, alignment, states = read(sim_dataset)
    assert alignment['index'].to_pylist() == list(range(8, 16))
    assert alignment['frame_index'].to_pylist() == list(range(8))
    assert alignment['episode_index'].to_pylist() == [3] * 8
    assert info['video_start_frame'] == 8
    assert info['camera_stream'] == CAMERA
    assert info['episode_uuid'] == SOURCE_ID
    assert states['left_joint'][0, 0] == 0.08
    assert states['right_gripper'].shape == (8,)
    capture = cv2.VideoCapture(info['video'])
    capture.set(cv2.CAP_PROP_POS_FRAMES, info['video_start_frame'])
    is_ok, image = capture.read()
    capture.release()
    assert is_ok and 70 < image.mean() < 90


def test_state_roles_follow_the_declared_columns(sim_dataset: Path) -> None:
    """A conversion's own column names are configuration, not code."""
    _, _, states = read(sim_dataset, state_columns={**DEFAULT_STATE_COLUMNS, 'left_joint': 'states.right_joint.position'})
    np.testing.assert_array_equal(states['left_joint'], states['right_joint'])
    with pytest.raises(ValueError, match='shape'):
        read(sim_dataset, state_columns={**DEFAULT_STATE_COLUMNS, 'left_joint': 'states.left_gripper.position'})


def test_path_templates_bind_path_safe_source_fields() -> None:
    """Choose assets by source identity and refuse unknown or unsafe fields."""
    row = {'task_name': 'ball_tray_balancing', 'episode_id': 'episode_019fac6b-82e8-7d6b-97c4-14d5c79e4f16'}
    template = '/assets/{task_name}/{episode_id}/scene_assembled.xml'
    assert resolve_path(template, row) == Path('/assets/ball_tray_balancing') / row['episode_id'] / 'scene_assembled.xml'
    assert resolve_path('/assets/shared.xml', {}) == Path('/assets/shared.xml')
    with pytest.raises(ValueError, match='no field'):
        resolve_path(template, {'task_name': 'x'})
    with pytest.raises(ValueError, match='path-safe'):
        resolve_path(template, {**row, 'task_name': '../other'})


def test_scene_camera_intrinsics_follow_vertical_fov(tmp_path: Path) -> None:
    """Use vertical FOV and decoded dimensions; other camera types are rejected."""
    import mujoco

    from dap.annotations.robot_camera_calibration.scene_intrinsics import fovy_intrinsics

    scene = tmp_path / 'scene.xml'
    scene.write_text('<mujoco><worldbody><camera name="top" fovy="60"/>'
                     '<camera name="table" sensorsize="0.1 0.1" resolution="100 100"/></worldbody></mujoco>')
    model = mujoco.MjModel.from_xml_path(str(scene))
    intrinsic = fovy_intrinsics(model, 'top', 224, 168)
    focal = 84 / np.tan(np.deg2rad(30))
    assert np.allclose(np.array(intrinsic['K']).reshape(3, 3), [[focal, 0, 112], [0, focal, 84], [0, 0, 1]])
    assert intrinsic['D'] == [0.] * 5
    with pytest.raises(ValueError, match='perspective'):
        fovy_intrinsics(model, 'table', 224, 168)


def test_scene_camera_intrinsics_need_no_calibration_export() -> None:
    """Scene-derived intrinsics validate without a calibration export and need a scene template."""
    import yaml

    from dap.registry import definition

    node = yaml.safe_load(Path('configs/nodes/robot_camera_calibration.yaml').read_text())
    params = {**node['params'], 'intrinsics': 'scene_camera', 'scene': '/assets/{episode_id}.xml', 'calibration_json': ''}
    definition('robot_camera_calibration').validate(params)
    with pytest.raises(ValueError, match='scene template'):
        definition('robot_camera_calibration').validate({**params, 'scene': '/assets/shared.xml'})


def test_prepare_replays_only_selected_converted_frames(sim_dataset: Path, tmp_path: Path) -> None:
    """Exercise real decoding, YAM mesh loading, FK and diagnostics without model inference."""
    from dap.annotations.robot_camera_calibration.inference import prepare
    from tests.calibration.helpers import calibration_settings

    mesh = tmp_path / 'arm.stl'
    vertices = np.array([[0., 0., 0.], [.1, 0., 0.], [0., .1, 0.], [0., 0., .1]])
    faces = [(0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)]
    payload = b'calibration synthetic tetrahedron'.ljust(80, b' ') + struct.pack('<I', len(faces))
    for face in faces:
        triangle = vertices[list(face)]
        normal = np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])
        payload += struct.pack('<12fH', *normal, *triangle.reshape(-1), 0)
    mesh.write_bytes(payload)
    arms = []
    for side in ('left', 'right'):
        parts = [f'<body name="{side}_arm">']
        for joint in range(1, 7):
            parts.append(f'<body name="{side}_link_{joint}" pos="0 0 .02">'
                         f'<joint name="{side}_joint{joint}" type="hinge" axis="0 0 1"/>'
                         '<geom type="sphere" size=".01" mass=".01"/>')
        parts.append('<geom type="mesh" mesh="arm" group="2"/>')
        for finger in ('left', 'right'):
            parts.append(f'<body><joint name="{side}_{finger}_finger" type="slide"/>'
                         '<geom type="sphere" size=".01" mass=".01"/></body>')
        parts.append(f'<site name="{side}_grasp_site" pos=".01 .02 .03"/>' + '</body>' * 7)
        arms.append(''.join(parts))
    scene = tmp_path / 'synthetic_scene.xml'
    scene.write_text('<mujoco><compiler angle="radian"/>'
                     '<asset><mesh name="arm" file="arm.stl"/></asset><worldbody>'
                     '<body name="gate_collision"><camera name="top" pos="0 0 1" fovy="60"/></body>'
                     + ''.join(arms) + '</worldbody></mujoco>')
    output = tmp_path / 'prepared'
    output.mkdir()
    args = calibration_settings(output, sim_dataset, 3)
    args.intrinsics, args.calibration_json = 'scene_camera', None
    args.scene, args.mesh_dir, args.samples = scene, tmp_path, 6
    with patch('dap.annotations.robot_camera_calibration.inference.load_calibration',
               side_effect=AssertionError('Scene intrinsics must not request a calibration export')):
        info, alignment, states, model, intrinsic, geometry = prepare(args)
    assert alignment['index'].to_pylist() == list(range(8, 16))
    assert info['video_start_frame'] == 8
    assert info['calibration_topic'] == CAMERA
    assert geometry.shape[0] == 6 and model.faces.shape[0] > 0
    assert np.isfinite(geometry).all() and np.isfinite(model.endpoints()).all()
    assert states['left_joint'][0, 0] == 0.08
    assert intrinsic[0, 2] == 32 and intrinsic[1, 2] == 24
    calibration = json.loads((output / 'camera_calibration.json').read_text())
    assert calibration['method'] == 'mujoco_perspective_fovy'
    for path in (output / 'images').glob('*.jpg'):
        assert cv2.imread(str(path)).mean() > 70
