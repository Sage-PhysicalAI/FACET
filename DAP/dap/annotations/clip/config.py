from __future__ import annotations



DEFAULT_CLIP_MODEL_ID = "openai/clip-vit-base-patch16"
DEFAULT_CLIP_MODEL_REVISION = (
    "57e6b9622bd450f20321a1e587a7778158ea0610"
)
DEFAULT_CLIP_INPUT_SIZE = 448
CLIP_INPUT_SIZE_MIN = 224
CLIP_INPUT_SIZE_MAX = 448
CLIP_INPUT_SIZE_STEP = 16
DEFAULT_CLIP_PATCH_VQ_MODEL_ID = (
    "EPFL-VILAB/4M_tokenizers_CLIP-B16_8k_224-448"
)
DEFAULT_CLIP_PATCH_VQ_REVISION = (
    "7442e8313de29bae6a24ca674ea573793e2c96e6"
)



def validate_clip_input_size(value: object) -> None:
    """Validate a resolution supported by the 4M CLIP tokenizer."""

    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError("clip_input_size must be an integer")
    if not CLIP_INPUT_SIZE_MIN <= value <= CLIP_INPUT_SIZE_MAX:
        raise ValueError(
            "clip_input_size must be between "
            f"{CLIP_INPUT_SIZE_MIN} and {CLIP_INPUT_SIZE_MAX}"
        )
    if value % CLIP_INPUT_SIZE_STEP:
        raise ValueError(
            f"clip_input_size must be divisible by {CLIP_INPUT_SIZE_STEP}"
        )
