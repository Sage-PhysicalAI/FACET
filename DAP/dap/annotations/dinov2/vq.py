from __future__ import annotations

from dap.annotations.visual_features import diffusers_compat as _diffusers_compat  # noqa: F401
from dap.annotations.visual_features.vq import FourmPatchVqEncoder


PATCH_CODEBOOK_SIZE = 8_192
DINOV2_DIM = 768
_PATCH_CONFIG = {
    "image_size": 448,
    "n_channels": DINOV2_DIM,
    "enc_type": "vit_b_enc",
    "patch_size": 16,
    "patch_proj": False,
    "post_mlp": True,
    "quant_type": "lucid",
    "codebook_size": PATCH_CODEBOOK_SIZE,
    "num_codebooks": 1,
    "latent_dim": 32,
    "norm_codes": True,
    "norm_latents": False,
    "sync_codebook": False,
    "undo_std": False,
}


class Dinov2PatchVqEncoder(FourmPatchVqEncoder):
    """Encode DINOv2-B/14 patch features as 4M VQ token IDs."""

    def __init__(
        self,
        *,
        patch_model_id: str,
        patch_revision: str,
        device: str = "cuda",
    ) -> None:
        """Load the pinned 4M tokenizer with the required DINOv2 feature layout."""

        super().__init__(
            patch_model_id=patch_model_id,
            patch_revision=patch_revision,
            feature_dim=DINOV2_DIM,
            expected_config=_PATCH_CONFIG,
            device=device,
        )
