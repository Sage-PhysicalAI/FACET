from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import torch
from transformers import CLIPVisionModelWithProjection

from dap.annotations.visual_features.model_utils import (
    RgbImage,
    resolve_inference_device,
    spatial_pair,
    tensor_to_fp16_numpy,
)
from dap.annotations.visual_features.preprocessing import (
    Dinov2ResizePlan,
    PreparedFeatureBatch,
    dinov2_patch_padding_mask,
    prepare_resize_batch,
)

from dap.annotations.clip.config import (
    DEFAULT_CLIP_INPUT_SIZE,
    DEFAULT_CLIP_MODEL_ID,
    DEFAULT_CLIP_MODEL_REVISION,
    validate_clip_input_size,
)
from dap.annotations.visual_features.constants import RESIZE_POLICY
from dap.annotations.visual_features.records import FrameFeatures

if TYPE_CHECKING:
    from dap.annotations.clip.vq import ClipPatchVqEncoder

_CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
_CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


class ClipFeatureExtractor:
    """Extract raw projected CLIP CLS features and uint16 patch VQ tokens."""

    def __init__(
        self,
        *,
        model_id: str = DEFAULT_CLIP_MODEL_ID,
        model_revision: str = DEFAULT_CLIP_MODEL_REVISION,
        input_size: int = DEFAULT_CLIP_INPUT_SIZE,
        patch_vq_model_id: str,
        patch_vq_revision: str,
        device: str = "cuda",
    ) -> None:
        """Load the CLIP backbone and patch tokenizer for the requested device."""

        if model_id != DEFAULT_CLIP_MODEL_ID:
            raise ValueError("CLIP VQ requires the pinned OpenAI ViT-B/16 model")
        if model_revision != DEFAULT_CLIP_MODEL_REVISION:
            raise ValueError("CLIP backbone revision differs from the pinned weights")
        validate_clip_input_size(input_size)

        self._model_id = model_id
        self._model_revision = model_revision
        self._device = resolve_inference_device(device)
        load_dtype = torch.float16 if self._device.type == "cuda" else torch.float32
        self._model = CLIPVisionModelWithProjection.from_pretrained(
            model_id,
            revision=model_revision,
            dtype=load_dtype,
            use_safetensors=True,
            attn_implementation="sdpa",
        )
        self._model.to(self._device)
        self._model.eval()
        self._model.requires_grad_(False)

        patch_height, patch_width = spatial_pair(self._model.config.patch_size)
        if patch_height != patch_width:
            raise ValueError("CLIP preprocessing requires square model patches")
        if patch_height != 16:
            raise ValueError("CLIP VQ requires ViT-B/16 patch geometry")
        if input_size % patch_height:
            raise ValueError("CLIP input size must be divisible by patch size")
        if int(self._model.config.projection_dim) != 512:
            raise ValueError("CLIP VQ requires 512-dimensional projected tokens")

        self._input_size = input_size
        self._patch_size = patch_height

        from dap.annotations.clip.vq import ClipPatchVqEncoder

        self._patch_vq: ClipPatchVqEncoder = ClipPatchVqEncoder(
            patch_model_id=patch_vq_model_id,
            patch_revision=patch_vq_revision,
            device=device,
        )

    @property
    def model_id(self) -> str:
        """Return the OpenAI CLIP backbone name."""

        return self._model_id

    @property
    def model_revision(self) -> str:
        """Return the pinned Hugging Face checkpoint commit."""

        return self._model_revision

    @torch.inference_mode()
    def prepare(self, rgb_images: Sequence[RgbImage]) -> PreparedFeatureBatch:
        """Letterbox-resize and normalize one batch on CPU."""

        pixel_values, resize_plans, _ = prepare_clip_inputs(
            rgb_images,
            input_size=self._input_size,
            patch_size=self._patch_size,
        )
        if self._device.type == "cuda":
            pixel_values = pixel_values.pin_memory()
        return PreparedFeatureBatch(pixel_values, resize_plans)

    @torch.inference_mode()
    def extract_prepared(
        self,
        prepared: PreparedFeatureBatch,
    ) -> tuple[FrameFeatures, ...]:
        """Run the CLIP visual backbone and 4M patch tokenizer."""

        if not isinstance(prepared, PreparedFeatureBatch):
            raise TypeError("prepared must be a PreparedFeatureBatch")
        pixel_values = prepared.pixel_values
        batch_size = int(pixel_values.shape[0])
        grid_height = self._input_size // self._patch_size
        grid_width = self._input_size // self._patch_size
        patch_count = grid_height * grid_width
        model_dtype = next(self._model.parameters()).dtype
        pixel_values = pixel_values.to(
            device=self._device,
            dtype=model_dtype,
            non_blocking=True,
        )
        tokens = project_clip_tokens(self._model, pixel_values)
        expected_shape = (batch_size, patch_count + 1, 512)
        if tuple(tokens.shape) != expected_shape:
            raise RuntimeError(f"unexpected CLIP token shape: {tuple(tokens.shape)}")

        global_array = tensor_to_fp16_numpy(tokens[:, 0, :])
        patch_features = tokens[:, 1:, :].reshape(
            batch_size,
            grid_height,
            grid_width,
            512,
        )
        patch_mask_token_id = self._patch_vq.patch_codebook_size
        patch_tokens = self._patch_vq.tokenize(patch_features).copy()
        padding_masks = tuple(
            dinov2_patch_padding_mask(plan) for plan in prepared.resize_plans
        )
        padding_codes = tuple(
            values[mask].copy()
            for values, mask in zip(patch_tokens, padding_masks, strict=True)
        )
        for values, mask in zip(patch_tokens, padding_masks, strict=True):
            values[mask] = patch_mask_token_id

        return tuple(
            FrameFeatures(
                model_id=self._model_id,
                model_revision=self._model_revision,
                input_height=self._input_size,
                input_width=self._input_size,
                resize_policy=RESIZE_POLICY,
                resized_height=plan.resized_height,
                resized_width=plan.resized_width,
                padding_top=plan.padding_top,
                padding_bottom=plan.padding_bottom,
                padding_left=plan.padding_left,
                padding_right=plan.padding_right,
                global_feature=global_array[index],
                patch_vq_model_id=self._patch_vq.patch_model_id,
                patch_vq_revision=self._patch_vq.patch_revision,
                patch_codebook_size=self._patch_vq.patch_codebook_size,
                patch_tokens=patch_tokens[index],
                padding_codes=padding_codes[index],
            )
            for index, plan in enumerate(prepared.resize_plans)
        )

def prepare_clip_inputs(
    rgb_images: Sequence[RgbImage],
    *,
    input_size: int,
    patch_size: int,
) -> tuple[torch.Tensor, tuple[Dinov2ResizePlan, ...], tuple[RgbImage, ...]]:
    """Build normalized CLIP tensors and retain the letterboxed RGB images."""

    images, resize_plans = prepare_resize_batch(
        rgb_images,
        target_size=input_size,
        patch_size=patch_size,
    )
    pixel_values = (
        torch.from_numpy(np.stack(images))
        .permute(0, 3, 1, 2)
        .contiguous()
        .to(dtype=torch.float32)
        .div_(255.0)
    )
    mean = pixel_values.new_tensor(_CLIP_MEAN).view(1, 3, 1, 1)
    std = pixel_values.new_tensor(_CLIP_STD).view(1, 3, 1, 1)
    pixel_values.sub_(mean).div_(std)
    return pixel_values, resize_plans, images


def project_clip_tokens(
    model: CLIPVisionModelWithProjection,
    pixel_values: torch.Tensor,
) -> torch.Tensor:
    """Return projected CLS and patch tokens in the 512-dimensional CLIP space."""

    outputs = model.vision_model(
        pixel_values=pixel_values,
        interpolate_pos_encoding=True,
    )
    hidden_states = outputs.last_hidden_state
    if not isinstance(hidden_states, torch.Tensor):
        raise RuntimeError("CLIP visual encoder did not return hidden states")
    return model.visual_projection(
        model.vision_model.post_layernorm(hidden_states)
    )
