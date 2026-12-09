"""Camera planning of keyframe tasks."""


def select_cameras(params: dict, cameras: list[str], dataset_key: str) -> list[str]:
    """Return the primary view each task annotates; every configured view must be selected."""
    primary = params["primary_camera"]
    if primary not in cameras:
        raise ValueError(
            f"keyframe.primary_camera {primary!r} is unavailable or excluded "
            f"by camera selection in {dataset_key}")
    missing = set(params['camera_keys'] or [primary]) - set(cameras)
    if missing:
        raise ValueError(f'keyframe.camera_keys unavailable or excluded: {sorted(missing)}')
    return [primary]
