"""Independent calibration process environments within a scheduler GPU slot."""

from dap.runtime.environment import model_environment


def calibration_environment(python: str, working_dir: str) -> dict[str, str]:
    """Match the original single-process launcher while preserving GPU masks.

    Cluster launchers can export empty or multi-node rank values. Each SAM
    child is independent, so those ranks must not leak into model imports.
    """
    return model_environment(python, working_dir, {
        "RANK": "0", "LOCAL_RANK": "0", "WORLD_SIZE": "1", "LOCAL_WORLD_SIZE": "1",
    })
