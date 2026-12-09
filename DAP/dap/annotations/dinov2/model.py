from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch
from transformers import AutoImageProcessor, Dinov2Model
from transformers.image_processing_utils import BaseImageProcessor

from dap.annotations.dinov2.config import (
    DEFAULT_DINOV2_INPUT_SIZE,
    validate_dinov2_input_size,
)
from dap.annotations.visual_features.constants import RESIZE_POLICY
from dap.annotations.visual_features.records import FrameFeatures
from dap.annotations.visual_features.model_utils import (
    RgbImage,
    resolve_inference_device,
    resolve_model_revision,
    spatial_pair,
    tensor_to_fp16_numpy,
)
from dap.annotations.visual_features.preprocessing import (
    PreparedFeatureBatch,
    dinov2_patch_padding_mask,
    prepare_resize_batch,
)

if TYPE_CHECKING:
    from dap.annotations.dinov2.vq import Dinov2PatchVqEncoder


class Dinov2FeatureExtractor:
    """Extract fp16 DINOv2 CLS features and uint16 patch VQ tokens."""

    def __init__(
        self,
        *,
        model_id: str,
        input_size: int = DEFAULT_DINOV2_INPUT_SIZE,
        patch_vq_model_id: str,
        patch_vq_revision: str,
        revision: str | None = None,
        device: str = "cuda",
    ) -> None:
        """Load the DINOv2 backbone and patch tokenizer for the requested device."""

        if not model_id.strip():
            raise ValueError("model_id must not be empty")
        validate_dinov2_input_size(input_size)

        self._model_id = model_id
        self._device = resolve_inference_device(device)

        load_dtype = torch.float16 if self._device.type == "cuda" else torch.float32
        load_revision = revision if revision is not None else "main"

        self._model = Dinov2Model.from_pretrained(
            model_id,
            revision=load_revision,
            dtype=load_dtype,
            use_safetensors=True,
            attn_implementation="sdpa",
        )
        self._model.to(self._device)
        self._model.eval()
        self._model.requires_grad_(False)

        patch_height, patch_width = spatial_pair(self._model.config.patch_size)

        if patch_height != patch_width:
            raise ValueError("DINOv2 preprocessing requires square model patches")
        if input_size % patch_height:
            raise ValueError("DINOv2 input size must be divisible by patch size")

        self._input_size = input_size
        self._patch_size = patch_height

        self._model_revision = resolve_model_revision(
            self._model.config,
            revision,
        )

        self._processor = AutoImageProcessor.from_pretrained(
            model_id,
            revision=self._model_revision,
            use_fast=False,
        )
        _configure_processor(self._processor)

        from dap.annotations.dinov2.vq import Dinov2PatchVqEncoder

        self._patch_vq: Dinov2PatchVqEncoder = Dinov2PatchVqEncoder(
            patch_model_id=patch_vq_model_id,
            patch_revision=patch_vq_revision,
            device=device,
        )

    @property
    def model_id(self) -> str:
        """Return the DINOv2 backbone model ID."""

        return self._model_id

    @property
    def model_revision(self) -> str:
        """Return the resolved DINOv2 backbone revision."""

        return self._model_revision

    @torch.inference_mode()
    def prepare(
        self,
        rgb_images: Sequence[RgbImage],
    ) -> PreparedFeatureBatch:
        """Resize and normalize one batch without accessing CUDA models."""

        prepared_images, resize_plans = prepare_resize_batch(
            rgb_images,
            target_size=self._input_size,
            patch_size=self._patch_size,
        )

        inputs = self._processor(
            images=list(prepared_images),
            return_tensors="pt",
        )
        pixel_values = inputs["pixel_values"]

        if not isinstance(pixel_values, torch.Tensor):
            raise RuntimeError("DINOv2 processor did not return a torch tensor")
        if pixel_values.ndim != 4:
            raise RuntimeError("DINOv2 pixel_values must have four dimensions")

        batch_size = int(pixel_values.shape[0])
        input_height = int(pixel_values.shape[2])
        input_width = int(pixel_values.shape[3])

        if (input_height, input_width) != (
            self._input_size,
            self._input_size,
        ):
            raise RuntimeError(
                "DINOv2 processor changed the prepared spatial dimensions"
            )

        if batch_size != len(rgb_images):
            raise RuntimeError("DINOv2 processor changed the batch size")

        if self._device.type == "cuda":
            pixel_values = pixel_values.pin_memory()

        return PreparedFeatureBatch(pixel_values, resize_plans)

    @torch.inference_mode()
    def extract_prepared(
        self,
        prepared: PreparedFeatureBatch,
    ) -> tuple[FrameFeatures, ...]:
        """Run DINOv2 and patch VQ for one CPU-preprocessed batch."""

        if not isinstance(prepared, PreparedFeatureBatch):
            raise TypeError("prepared must be a PreparedFeatureBatch")

        pixel_values = prepared.pixel_values
        resize_plans = prepared.resize_plans
        batch_size = int(pixel_values.shape[0])
        input_height = int(pixel_values.shape[2])
        input_width = int(pixel_values.shape[3])

        patch_height = self._patch_size
        patch_width = self._patch_size

        if input_height % patch_height != 0:
            raise RuntimeError("model input height is not patch-aligned")
        if input_width % patch_width != 0:
            raise RuntimeError("model input width is not patch-aligned")

        grid_height = input_height // patch_height
        grid_width = input_width // patch_width
        patch_count = grid_height * grid_width

        model_dtype = next(self._model.parameters()).dtype
        pixel_values = pixel_values.to(
            device=self._device,
            dtype=model_dtype,
            non_blocking=True,
        )
        outputs = self._model(pixel_values=pixel_values)

        sequence_output = outputs.last_hidden_state
        global_features = outputs.pooler_output

        if not isinstance(sequence_output, torch.Tensor):
            raise RuntimeError("DINOv2 did not return its hidden states")
        if not isinstance(global_features, torch.Tensor):
            raise RuntimeError("DINOv2 did not return a pooled CLS token")

        hidden_size = int(self._model.config.hidden_size)
        expected_token_shape = (
            batch_size,
            patch_count + 1,
            hidden_size,
        )

        if tuple(sequence_output.shape) != expected_token_shape:
            raise RuntimeError(
                "unexpected DINOv2 token shape: "
                f"{tuple(sequence_output.shape)}"
            )
        if tuple(global_features.shape) != (
            batch_size,
            hidden_size,
        ):
            raise RuntimeError(
                "unexpected DINOv2 global feature shape: "
                f"{tuple(global_features.shape)}"
            )

        patch_features = sequence_output[:, 1:, :].reshape(
            batch_size,
            grid_height,
            grid_width,
            hidden_size,
        )

        global_array = tensor_to_fp16_numpy(global_features)

        patch_mask_token_id = self._patch_vq.patch_codebook_size
        patch_tokens = self._patch_vq.tokenize(patch_features).copy()
        padding_masks = tuple(
            dinov2_patch_padding_mask(plan)
            for plan in resize_plans
        )
        padding_codes = tuple(
            tokens[mask].copy()
            for tokens, mask in zip(
                patch_tokens,
                padding_masks,
                strict=True,
            )
        )

        for tokens, mask in zip(
            patch_tokens,
            padding_masks,
            strict=True,
        ):
            tokens[mask] = patch_mask_token_id

        return tuple(
            FrameFeatures(
                model_id=self._model_id,
                model_revision=self._model_revision,
                input_height=input_height,
                input_width=input_width,
                resize_policy=RESIZE_POLICY,
                resized_height=resize_plans[index].resized_height,
                resized_width=resize_plans[index].resized_width,
                padding_top=resize_plans[index].padding_top,
                padding_bottom=resize_plans[index].padding_bottom,
                padding_left=resize_plans[index].padding_left,
                padding_right=resize_plans[index].padding_right,
                global_feature=global_array[index],
                patch_vq_model_id=self._patch_vq.patch_model_id,
                patch_vq_revision=self._patch_vq.patch_revision,
                patch_codebook_size=self._patch_vq.patch_codebook_size,
                patch_tokens=patch_tokens[index],
                padding_codes=padding_codes[index],
            )
            for index in range(batch_size)
        )

def _configure_processor(
    processor: BaseImageProcessor,
) -> None:
    """Disable processor geometry while retaining rescale and normalization."""

    processor.do_resize = False
    processor.do_center_crop = False
