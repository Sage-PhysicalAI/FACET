"""Inference-only, explicitly rounded elementwise CUDA fusions for edge.

Reductions and matrix products stay in PyTorch. Rounded libdevice intrinsics keep
the original FP32 operation order, including separate multiply/add rounding.
CPU, autograd and non-FP32 calls retain their ordinary PyTorch implementation.
"""

from __future__ import annotations

from typing import Any

import torch


def large_decoder_upscale(upscaling: torch.nn.Sequential, value: torch.Tensor) -> torch.Tensor:
    """Avoid the observed >=2^31-element decoder deconvolution failure.

    SAM's last stride-two deconvolution is evaluated in independent 256-row
    chunks. This inference-only path uses the same weights and keeps prompt
    order; the caller leaves ordinary-size and autograd calls unchanged.
    """
    for layer in upscaling[:3]:
        value = layer(value)
    deconvolution = upscaling[3]
    output = value.new_empty((value.shape[0], deconvolution.out_channels,
                              value.shape[2] * 2, value.shape[3] * 2))
    for start in range(0, value.shape[0], 256):
        stop = min(start + 256, value.shape[0])
        output[start:stop].copy_(deconvolution(value[start:stop]))
    return upscaling[4](output)


def can_fuse(value: torch.Tensor) -> bool:
    """Use CUDA fusion only for FP32 inference, never silently for training."""
    return value.is_cuda and value.dtype == torch.float32 and not torch.is_grad_enabled()


def _is_channel_last_sequence(value: torch.Tensor) -> bool:
    """Recognize dense BxCxS views of channel-last convolution outputs."""
    return value.stride() == (value.shape[1] * value.shape[2], 1, value.shape[1])


def relative_position_sum(
    attention: torch.Tensor,
    relative_h: torch.Tensor,
    relative_w: torch.Tensor,
) -> torch.Tensor:
    """Compute `(attention + relative_h) + relative_w` without a large temporary."""
    batch, query_h, query_w, key_h = relative_h.shape
    key_w = relative_w.shape[-1]
    if not can_fuse(attention) or not attention.is_contiguous():
        return (attention.view(batch, query_h, query_w, key_h, key_w)
                + relative_h[..., None] + relative_w[..., None, :]).view_as(attention)
    from dap.annotations.edge._triton_kernels import relative_position_kernel

    output = torch.empty_like(attention)
    count = attention.numel()
    relative_position_kernel[((count + 511) // 512,)](
        attention, relative_h, relative_w, output, count,
        query_h, query_w, key_h, key_w,
        *relative_h.stride(), *relative_w.stride(), LARGE=count > 2**31 - 1, BLOCK=512,
    )
    return output


def normalization_affine(
    value: torch.Tensor,
    center: torch.Tensor,
    scale: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    *,
    divide: bool,
    subtract: bool = False,
) -> torch.Tensor:
    """Fuse ordered channel-first normalization arithmetic, not its reductions.

    `value` is dense BxCxS (channel-first or channel-last storage);
    center/scale are contiguous Bx1xS. In the
    multiply form `value` is already centered unless `subtract=True`.
    """
    is_channel_last = _is_channel_last_sequence(value)
    if not can_fuse(value) or not (value.is_contiguous() or is_channel_last):
        centered = value - center if divide or subtract else value
        normalized = centered / scale if divide else centered * scale
        return normalized * weight[None, :, None] + bias[None, :, None]
    from dap.annotations.edge._triton_kernels import normalization_affine_kernel

    output = torch.empty_like(value)
    count = value.numel()
    normalization_affine_kernel[((count + 511) // 512,)](
        value, center, scale, weight, bias, output, count,
        value.shape[1], value.shape[2], DIVIDE=divide, SUBTRACT=subtract,
        LARGE=count > 2**31 - 1, BLOCK=512, CHANNEL_LAST=is_channel_last,
    )
    return output


def centered_square(value: torch.Tensor, center: torch.Tensor) -> torch.Tensor:
    """Fuse subtraction/squaring while leaving the variance reduction unchanged."""
    is_channel_last = _is_channel_last_sequence(value)
    if not can_fuse(value) or not (value.is_contiguous() or is_channel_last):
        return (value - center).pow(2)
    from dap.annotations.edge._triton_kernels import centered_square_kernel

    output = torch.empty_like(value)
    count = value.numel()
    centered_square_kernel[((count + 511) // 512,)](
        value, center, output, count, value.shape[1], value.shape[2],
        LARGE=count > 2**31 - 1, BLOCK=512, CHANNEL_LAST=is_channel_last,
    )
    return output


def configure_operators(backend: Any) -> None:
    """Enable the instance-local inference fusions without replacing global functions."""
    # Reducing GEMM rows is bit-exact in the validated TF32 path. Strict FP32
    # selects different cuBLAS algorithms and can change low probability bits.
    shared_projections = bool(backend.tf32)
    backend.operator_config = {
        "large_decoder_upscale_guard": True,
        "native_channel_last_normalization": True,
        "sam_normalization_fusion": True,
        "relative_position_fusion": True,
        "normalization_epilogue_fusion": True,
        "centered_square_fusion": True,
        "shared_initial_image_projections": shared_projections,
        "release_consumed_features": True,
    }
    backend.release_cached_features = True
    for block in backend.bundle.sam.image_encoder.blocks:
        block.attn.edge_fuse_relative_position = True
    backend.bundle.sam.mask_decoder.edge_reuse_image_projections = shared_projections
    # SAM is held by the plain mask-generator object, not registered as a
    # child of SAUGE. Both independent module trees must be configured.
    for root in (backend.bundle.sam, backend.bundle.model):
        for module in root.modules():
            if module.__class__.__name__ in {"WithBias_LayerNorm", "LayerNorm2d"}:
                module.edge_fuse_normalization = True
                module.edge_fuse_square = True
    for module in backend.head.modules():
        if module.__class__.__name__ == "SAUGEChannelLayerNorm":
            module.edge_fuse_normalization = True
            module.edge_fuse_square = True
