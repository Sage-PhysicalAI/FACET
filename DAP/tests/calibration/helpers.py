"""Explicit calibration node settings for CPU geometry tests."""
from dataclasses import fields
from pathlib import Path

from dap.annotations.robot_camera_calibration.inference import CalibrationSettings
from dap.registry import definition


def calibration_settings(output: Path, dataset: Path = Path('/example'), episode: int = 0) -> CalibrationSettings:
    """Construct production parameters without a retired command-line parser."""
    node = definition('robot_camera_calibration')
    params = {**node.defaults, **{key: Path('/fixture') for key in node.required if key != 'model_revision'}}
    params = {field.name: params[field.name] for field in fields(CalibrationSettings)
              if field.name not in {"output", "dataset", "episode"} and field.name in params}
    for name in ("scene", "mesh_dir", "calibration_json"):
        params[name] = Path("/fixture")
    params.update(camera="observation.images.top", episode_uuid="fixture-uuid")
    return CalibrationSettings(output=output, dataset=dataset, episode=episode, **params)
