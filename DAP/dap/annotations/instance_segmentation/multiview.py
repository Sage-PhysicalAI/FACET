"""Joint category naming and camera visibility for an episode inventory."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

from dap.contracts import ArtifactWriter
from dap.media.video import frames

SCHEMA = 'anno_multiview_inventory'
VISIBILITY = ('absent', 'uncertain', 'visible')

JOINT_INSTRUCTION = """
The input images show synchronized views of ONE episode. Camera and episode time
are identified in each image label. Analyze all views together and use ONE shared
name per object category, even when its appearance differs across cameras.
For every category, report visibility for EVERY supplied camera:
- visible: the object is visibly supported in at least one sampled frame there;
- uncertain: it may be partly visible or occluded; allow segmentation to try;
- absent: it is confidently not visible in that camera's sampled images.
Do not infer that an object is visible in one camera just because another sees it.
Use uncertain rather than absent when evidence is insufficient. These are
category-level visibility states across sampled frames, not instance matching.
Override the previous output format: return ONLY JSON of the form
{"objects":[{"name":"category","visibility":{"CAMERA":"visible"}}]}.
Use the exact supplied camera keys in every visibility mapping. An empty objects
list is valid. Do not return per-camera synonyms or cross-camera track IDs.
"""


def parse_inventory(text: str, cameras: list[str], max_objects: int) -> dict[str, Any]:
    """Validate explicit per-view evidence, then filter and cap shared categories."""
    from dap.annotations.instance_segmentation.inventory import normalize_object, parse_inventory_text

    payload = json.loads(text)
    if not isinstance(payload, dict) or not isinstance(payload.get('objects'), list):
        raise ValueError('Joint inventory must contain an objects list')
    objects = []
    positions: dict[str, int] = {}
    for entry in payload['objects']:
        if not isinstance(entry, dict) or not isinstance(entry.get('name'), str) or not entry['name'].strip():
            raise ValueError('Joint objects require a nonempty name')
        visibility = entry.get('visibility')
        if (not isinstance(visibility, dict) or set(visibility) != set(cameras)
                or any(value not in VISIBILITY for value in visibility.values())):
            raise ValueError('Joint visibility must specify visible/uncertain/absent for every camera')
        names = parse_inventory_text(json.dumps({'objects': [entry['name']]}))['objects']
        if not names:
            continue
        name = names[0]
        key = normalize_object(name)
        if key in positions:
            previous = objects[positions[key]]['visibility']
            for camera in cameras:
                previous[camera] = max(previous[camera], visibility[camera], key=VISIBILITY.index)
        else:
            positions[key] = len(objects)
            objects.append({'name': name, 'visibility': dict(visibility)})
    # Reuse the public boundary's integer/range validation even for an empty list.
    parse_inventory_text('{"objects":[]}', max_objects=max_objects)
    return {'schema': SCHEMA, 'cameras': cameras, 'objects': objects[:max_objects]}


def read_views(path: Path) -> tuple[list[Path], list[str], list[str]]:
    """Read camera-labelled sampled images without conflating equal frame names."""
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict) or not payload:
        raise ValueError('Joint views manifest must be a nonempty camera mapping')
    paths = []
    names = []
    for camera, samples in payload.items():
        if not isinstance(camera, str) or not camera or not isinstance(samples, list) or not samples:
            raise ValueError('Each joint camera must provide sampled frames')
        for sample in samples:
            if not isinstance(sample, dict) or not isinstance(sample.get('path'), str):
                raise ValueError('Joint frame must specify a path')
            paths.append(Path(sample['path']))
            names.append(f"Camera: {camera}; episode_frame={sample['frame_index']}; time_sec={sample['time_sec']:.6f}")
    return paths, names, list(payload)


def annotate_inventory(work: dict[str, Any], output: ArtifactWriter, params: dict[str, Any],
                       client_factory: Callable[[str], Any]) -> list[dict[str, Any]]:
    """Decode sparse samples of each selected view and call the VLM exactly once."""
    import cv2

    episode = work['episodes'][0]
    samples = {}
    for camera_index, camera in enumerate(work['cameras']):
        length = sum(span['stop'] - span['start'] for span in episode['videos'][camera])
        count = min(params['VLM_NUM_FRAMES'], length)
        if count <= 0:
            raise ValueError('Joint inventory requires positive sample and video lengths')
        indices = {int(index * (length - 1) / (count - 1)) for index in range(count)} if count > 1 else {0}
        selected = []
        decoded = 0
        for index, frame in enumerate(frames(Path(work['local_source']), episode['videos'][camera])):
            decoded += 1
            if index in indices:
                path = output.path(f'samples/{camera_index:04d}/{index:06d}.jpg')
                if not cv2.imwrite(str(path), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR),
                                   [cv2.IMWRITE_JPEG_QUALITY, params['jpeg_quality']]):
                    raise RuntimeError(f'Could not encode joint sample camera={camera} frame={index}')
                selected.append({'path': str(path), 'frame_index': index, 'time_sec': index / float(work['info']['fps'])})
        if decoded != length:
            raise ValueError(f'Joint inventory frame count differs for {camera}')
        samples[camera] = selected
    manifest = output.path('views.json')
    manifest.write_text(json.dumps(samples))
    inventory = output.path('joint_inventory.json')
    import os

    from dap.annotations.instance_segmentation.inventory import prompt_arguments

    arguments = ['--views_json', str(manifest), '--out_json', str(inventory),
        '--model_path', os.environ.get('VLM_MODEL_PATH', str(Path(__file__).resolve().parents[3] / 'ckpt/Qwen3-VL-8B-Instruct')),
        '--image_max_side', str(params['VLM_IMAGE_MAX_SIDE']),
        '--max_new_tokens', str(params['VLM_MAX_NEW_TOKENS']),
        '--max_objects', str(params['VLM_MAX_OBJECTS'])]
    arguments += prompt_arguments(params.get('inventory_prompt'), output.path('inventory_prompt.txt'))
    client_factory('vlm').request({'argv': arguments})
    payload = parse_inventory(inventory.read_text(), work['cameras'], params['VLM_MAX_OBJECTS'])
    payload.update(episode_index=episode['episode_index'], fps=work['info']['fps'],
                   samples={camera: [{key: value for key, value in sample.items() if key != 'path'}
                                     for sample in items] for camera, items in samples.items()},
                   diagnostics=json.loads(inventory.with_suffix('.responses.json').read_text()))
    inventory.write_text(json.dumps(payload))
    return [{'path': 'joint_inventory.json', 'logical_path': 'internal/joint_inventory.json',
             'quality_status': 'passed', 'metadata': {'kind': 'joint_inventory'}}]
