"""Compatibility aliases required by the vendored 4M VQ implementation."""

from __future__ import annotations

import sys


def apply() -> None:
    """Install compatibility aliases for the supported diffusers version.

    Raises:
        ModuleNotFoundError: If diffusers is not installed.
        RuntimeError: If the installed diffusers version is incompatible.
    """
    try:
        import diffusers
        import diffusers.utils as diffusers_utils
    except ModuleNotFoundError as error:
        if error.name == "diffusers":
            raise ModuleNotFoundError(
                "DINOv2 VQ requires diffusers==0.31.0"
            ) from error
        raise

    try:
        if not hasattr(diffusers_utils, "randn_tensor"):
            from diffusers.utils.torch_utils import randn_tensor

            diffusers_utils.randn_tensor = randn_tensor

        import diffusers.models.unets.unet_2d_blocks as unet_2d_blocks
    except (ImportError, ModuleNotFoundError) as error:
        raise RuntimeError(
            "The installed diffusers version is incompatible with the "
            f"4M VQ implementation: {diffusers.__version__}"
        ) from error

    sys.modules.setdefault(
        "diffusers.models.unet_2d_blocks",
        unet_2d_blocks,
    )


apply()
