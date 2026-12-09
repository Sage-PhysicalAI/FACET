from __future__ import annotations

from collections.abc import Mapping
import re

import numpy as np
import torch
from fourm.vq.vqvae import VQVAE
from numpy.typing import NDArray

from dap.annotations.visual_features.model_utils import resolve_inference_device

_COMMIT_HASH_PATTERN = re.compile(r"[0-9a-f]{40}")


class FourmPatchVqEncoder:
    """Encode spatial feature maps with a pinned 4M VQ-VAE."""

    def __init__(
        self,
        *,
        patch_model_id: str,
        patch_revision: str,
        feature_dim: int,
        expected_config: Mapping[str, object],
        device: str = "cuda",
    ) -> None:
        """Validate the model reference and feature layout, then load the encoder."""

        _validate_vq_reference(patch_model_id, patch_revision)
        if feature_dim < 1:
            raise ValueError("feature_dim must be positive")

        self._patch_model_id = patch_model_id
        self._patch_revision = patch_revision
        self._feature_dim = feature_dim
        self._expected_config = dict(expected_config)
        self._device = resolve_inference_device(device)
        self._patch = self._load(
            patch_model_id,
            patch_revision,
            expected=self._expected_config,
        )

    @property
    def patch_model_id(self) -> str:
        """Return the patch tokenizer model ID."""

        return self._patch_model_id

    @property
    def patch_revision(self) -> str:
        """Return the pinned patch tokenizer revision."""

        return self._patch_revision

    @property
    def patch_codebook_size(self) -> int:
        """Return the patch tokenizer codebook size."""

        return int(self._expected_config["codebook_size"])

    @torch.inference_mode()
    def tokenize(
        self,
        patch_features: torch.Tensor,
    ) -> NDArray[np.uint16]:
        """Tokenize one ``[batch, height, width, channels]`` feature map."""

        self._validate_input(patch_features)
        batch_size, grid_height, grid_width, _ = patch_features.shape
        patch_tokens = self._patch.tokenize(
            self._model_input(
                patch_features.permute(0, 3, 1, 2).contiguous(),
            )
        )
        expected_shape = (batch_size, grid_height, grid_width)
        if tuple(patch_tokens.shape) != expected_shape:
            raise RuntimeError(
                "unexpected patch token shape: "
                f"{tuple(patch_tokens.shape)}"
            )
        return _to_uint16(
            patch_tokens,
            codebook_size=self.patch_codebook_size,
        )

    def _load(
        self,
        model_id: str,
        revision: str,
        *,
        expected: Mapping[str, object],
    ) -> VQVAE:
        """Load the expected tokenizer configuration and retain its encoding modules."""

        model = VQVAE.from_pretrained(model_id, revision=revision)
        actual = {name: getattr(model, name) for name in expected}
        actual["n_channels"] = int(actual["n_channels"])
        actual["codebook_size"] = int(actual["codebook_size"])
        if actual != dict(expected):
            raise ValueError(
                "incompatible VQ-VAE config: "
                f"expected {dict(expected)}, got {actual}"
            )

        model.eval()
        model.requires_grad_(False)
        del model.decoder
        del model.post_quant_proj
        model.to(self._device)
        return model

    def _validate_input(self, patch_features: torch.Tensor) -> None:
        """Require a nonempty floating-point batch of channel-last patch features."""

        if not isinstance(patch_features, torch.Tensor):
            raise TypeError("patch_features must be a torch tensor")
        if (
            patch_features.ndim != 4
            or patch_features.shape[3] != self._feature_dim
        ):
            raise ValueError(
                "patch_features must have shape "
                f"[B, H, W, {self._feature_dim}]"
            )
        if patch_features.shape[0] < 1:
            raise ValueError("feature batch must not be empty")
        if min(patch_features.shape[1:3]) < 1:
            raise ValueError("patch grid dimensions must be positive")
        if not torch.is_floating_point(patch_features):
            raise ValueError("patch_features must be floating point")

    def _model_input(self, value: torch.Tensor) -> torch.Tensor:
        """Transfer features to the tokenizer device and parameter dtype."""

        dtype = next(self._patch.parameters()).dtype
        return value.to(
            device=self._device,
            dtype=dtype,
            non_blocking=True,
        )


def _to_uint16(
    tokens: torch.Tensor,
    *,
    codebook_size: int,
) -> NDArray[np.uint16]:
    """Validate token indices before converting them to uint16."""

    if tokens.dtype != torch.long:
        raise RuntimeError("VQ-VAE tokens must use torch.long")
    if tokens.numel() == 0:
        raise RuntimeError("VQ-VAE returned no tokens")
    minimum = int(tokens.min().item())
    maximum = int(tokens.max().item())
    if minimum < 0 or maximum >= codebook_size:
        raise RuntimeError(
            f"token range [{minimum}, {maximum}] exceeds codebook"
        )
    return np.ascontiguousarray(
        tokens.detach().cpu().numpy(),
        dtype=np.uint16,
    )


def _validate_vq_reference(model_id: object, revision: object) -> None:
    """Validate a pinned VQ tokenizer reference."""

    if not isinstance(model_id, str):
        raise TypeError("VQ model_id must be a string")
    if not model_id.strip():
        raise ValueError("VQ model_id must not be empty")
    if not isinstance(revision, str):
        raise TypeError("VQ revision must be a string")
    if _COMMIT_HASH_PATTERN.fullmatch(revision) is None:
        raise ValueError(
            "VQ revision must be a 40-character lowercase hexadecimal "
            "commit hash"
        )
