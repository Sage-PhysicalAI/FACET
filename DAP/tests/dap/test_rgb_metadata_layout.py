"""Channel-first video metadata is adapted once at the dataset boundary."""

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from dap.execution.plan import build_plan
from dap.lerobot.reader import read_dataset
from dap.storage.objects import ObjectStore


@pytest.mark.parametrize('channel_name', ['channels', 'channel'])
def test_channel_first_metadata_preserves_source_and_plans_hwc(
    lerobot_root: Path, run_config: dict[str, Any], channel_name: str,
) -> None:
    """HiFi-style CHW shapes become HWC internally without editing source info."""
    path = lerobot_root / 'meta/info.json'
    info = json.loads(path.read_text())
    cameras = [name for name, feature in info['features'].items() if feature.get('dtype') == 'video']
    expected = {}
    for camera in cameras:
        height, width, channels = info['features'][camera]['shape']
        expected[camera] = [height, width, channels]
        info['features'][camera]['shape'] = [channels, height, width]
        info['features'][camera]['names'] = [channel_name, 'height', 'width']
    path.write_text(json.dumps(info))
    original = copy.deepcopy(info)
    layout = read_dataset(ObjectStore(str(lerobot_root)), info)
    assert info == original
    assert json.loads(path.read_text()) == original
    for camera in cameras:
        assert layout['info']['features'][camera]['shape'] == expected[camera]
        assert layout['info']['features'][camera]['names'] == ['height', 'width', channel_name]
    plan = build_plan(run_config)
    for task in plan['tasks']:
        assert task['info']['features'][task['camera']]['shape'] == expected[task['camera']]


def test_channel_first_shape_requires_explicit_axis_names(lerobot_root: Path) -> None:
    """Do not guess a channel-first layout from an otherwise invalid shape."""
    info = json.loads((lerobot_root / 'meta/info.json').read_text())
    camera = next(name for name, feature in info['features'].items() if feature.get('dtype') == 'video')
    info['features'][camera].update(shape=[3, 480, 640], names=None)
    with pytest.raises(ValueError, match='Invalid RGB shape'):
        read_dataset(ObjectStore(str(lerobot_root)), info)
