"""Shared naming, conservative visibility and bounded per-camera input samples."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest

from dap.annotations.instance_segmentation import inventory, multiview
from dap.contracts import ArtifactWriter

CAMERAS = ['observation.images.left', 'observation.images.right']


def entry(name: str, left: str = 'visible', right: str = 'uncertain') -> dict[str, Any]:
    """Build an explicit visibility record for both synthetic cameras."""
    return {'name': name, 'visibility': dict(zip(CAMERAS, (left, right)))}


def test_joint_inventory_filters_merges_and_limits() -> None:
    """Unify names, retain uncertain evidence and cap categories across all views."""
    objects = [entry('robot arm'), entry('ball', right='absent'), entry('balls'),
               entry('panel'), entry('ring'), entry('block'), entry('cylinder')]
    result = multiview.parse_inventory(json.dumps({'objects': objects}), CAMERAS, 4)
    assert [item['name'] for item in result['objects']] == ['ball', 'panel', 'ring', 'block']
    assert result['objects'][0]['visibility'][CAMERAS[1]] == 'uncertain'
    assert result['schema'] == multiview.SCHEMA
    assert multiview.parse_inventory('{"objects":[]}', CAMERAS, 4)['objects'] == []


@pytest.mark.parametrize('objects', [[{'name': 'ball'}], [entry('')],
    [{'name': 'ball', 'visibility': {CAMERAS[0]: 'visible'}}], [entry('ball', right='maybe')]])
def test_invalid_visibility_fails(objects: list[dict[str, Any]]) -> None:
    """Never guess absent cameras from malformed model output."""
    with pytest.raises(ValueError):
        multiview.parse_inventory(json.dumps({'objects': objects}), CAMERAS, 4)


@pytest.mark.parametrize('numeric_length', [21, 24])
def test_joint_sampling_is_bounded_labelled_and_single_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, numeric_length: int,
) -> None:
    """Decode actual frame streams and supply nine samples per camera to one VLM."""
    work = {'episodes': [{'episode_index': 7, 'length': numeric_length,
                         'videos': {c: [{'path': 'video.mp4', 'start': 0, 'stop': 21}] for c in CAMERAS}}],
            'cameras': CAMERAS, 'local_source': str(tmp_path), 'info': {'fps': 30}}
    monkeypatch.setattr(multiview, 'frames', lambda root, spans: iter([np.zeros((12, 16, 3), np.uint8)] * 21))
    seen = []

    def request(payload: dict[str, Any]) -> None:
        """Validate the real image manifest, then substitute only model output."""
        args = payload['argv']
        paths, names, cameras = multiview.read_views(Path(args[args.index('--views_json') + 1]))
        assert len(paths) == 18 and all(path.exists() for path in paths)
        assert cameras == CAMERAS and names[0].startswith('Camera: observation.images.left; episode_frame=0; ')
        seen.extend(names)
        output = Path(args[args.index('--out_json') + 1])
        output.write_text(json.dumps({'objects': [entry('ball')]}))
        output.with_suffix('.responses.json').write_text('{}')
        assert Path(args[args.index('--prompt_file') + 1]).read_text() == 'Only visible objects.'

    client = Mock()
    client.request.side_effect = request
    params = {'VLM_NUM_FRAMES': 9, 'VLM_MAX_OBJECTS': 4, 'inventory_prompt': 'Only visible objects.',
              'VLM_IMAGE_MAX_SIDE': 1024, 'VLM_MAX_NEW_TOKENS': 256, 'jpeg_quality': 95}
    factory = Mock(return_value=client)
    multiview.annotate_inventory(work, ArtifactWriter(tmp_path / 'out'), params, factory)
    factory.assert_called_once_with('vlm')
    client.request.assert_called_once()
    result = json.loads((tmp_path / 'out/joint_inventory.json').read_text())
    assert result['samples'][CAMERAS[0]][-1] == {'frame_index': 20, 'time_sec': 20 / 30}
    assert result['objects'][0]['name'] == 'ball'


def test_joint_invalid_json_retries_without_visibility_salvage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Incomplete visibility must fail after the bounded retry, never become success."""
    import PIL.Image

    frame = tmp_path / 'frame.jpg'
    PIL.Image.new('RGB', (16, 12)).save(frame)
    manifest = tmp_path / 'views.json'
    manifest.write_text(json.dumps({camera: [{'path': str(frame), 'frame_index': 0, 'time_sec': 0}]
                                    for camera in CAMERAS}))
    generate = Mock(return_value='{"objects":[{"name":"ball"')
    monkeypatch.setattr(inventory, 'generate_vlm_text', generate)
    with pytest.raises(ValueError, match='visibility cannot be salvaged'):
        inventory.main(['--views_json', str(manifest), '--out_json', str(tmp_path / 'out.json')],
                       model_factory=lambda path: (object(), object()))
    assert generate.call_count == 2
    assert 'ONE shared' in generate.call_args.args[4]
    assert not (tmp_path / 'out.json').exists()


def test_joint_prompt_supplies_exact_camera_key_template(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prevent image label prefixes from being mistaken for visibility keys."""
    from PIL import Image

    frame = tmp_path / 'frame.jpg'
    Image.new('RGB', (16, 12)).save(frame)
    manifest = tmp_path / 'views.json'
    manifest.write_text(json.dumps({camera: [{'path': str(frame), 'frame_index': 0, 'time_sec': 0}]
                                    for camera in CAMERAS}))
    output = tmp_path / 'out.json'
    generate = Mock(return_value=json.dumps({'objects': [entry('ball')]}))
    monkeypatch.setattr(inventory, 'generate_vlm_text', generate)
    inventory.main(['--views_json', str(manifest), '--out_json', str(output), '--max_objects', '4'],
                   model_factory=lambda path: (object(), object()))
    template = {'objects': [{'name': 'category', 'visibility': {camera: 'uncertain' for camera in CAMERAS}}]}
    assert json.dumps(template) in generate.call_args.args[4]
    assert generate.call_args.args[3][0].startswith('Camera: observation.images.left;')
    assert json.loads(output.read_text())['objects'][0]['name'] == 'ball'
    assert generate.call_count == 1
    with pytest.raises(ValueError, match='every camera'):
        multiview.parse_inventory(json.dumps({'objects': [{
            'name': 'ball', 'visibility': {f'camera={camera}': 'visible' for camera in CAMERAS},
        }]}), CAMERAS, 4)
