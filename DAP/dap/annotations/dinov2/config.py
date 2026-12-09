from __future__ import annotations



DEFAULT_DINOV2_MODEL_ID = "facebook/dinov2-base"
DEFAULT_DINOV2_INPUT_SIZE = 448
DINOV2_INPUT_SIZE_MIN = 224
DINOV2_INPUT_SIZE_MAX = 448
DINOV2_INPUT_SIZE_STEP = 14
DEFAULT_DINOV2_PATCH_VQ_MODEL_ID = (
    "EPFL-VILAB/4M_tokenizers_DINOv2-B14_8k_224-448"
)
DEFAULT_DINOV2_PATCH_VQ_REVISION = (
    "2fc50e9432c5cfec14c1a008dc98b2d90dcd19b2"
)



def validate_dinov2_input_size(value: object) -> None:
    """Validate a resolution supported by the 4M 224--448 tokenizer."""

    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError("dinov2_input_size must be an integer")
    if not DINOV2_INPUT_SIZE_MIN <= value <= DINOV2_INPUT_SIZE_MAX:
        raise ValueError(
            "dinov2_input_size must be between "
            f"{DINOV2_INPUT_SIZE_MIN} and {DINOV2_INPUT_SIZE_MAX}"
        )
    if value % DINOV2_INPUT_SIZE_STEP:
        raise ValueError(
            f"dinov2_input_size must be divisible by {DINOV2_INPUT_SIZE_STEP}"
        )
