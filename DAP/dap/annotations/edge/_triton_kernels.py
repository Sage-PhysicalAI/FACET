"""Lazy CUDA kernels; rounded libdevice intrinsics prevent reassociation/FMA."""

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def relative_position_kernel(
    Attention: tl.tensor, RelativeH: tl.tensor, RelativeW: tl.tensor, Output: tl.tensor, count: int,
    QH: tl.constexpr, QW: tl.constexpr, KH: tl.constexpr, KW: tl.constexpr,
    HS0: tl.constexpr, HS1: tl.constexpr, HS2: tl.constexpr, HS3: tl.constexpr,
    WS0: tl.constexpr, WS1: tl.constexpr, WS2: tl.constexpr, WS3: tl.constexpr,
    LARGE: tl.constexpr, BLOCK: tl.constexpr,
) -> None:
    """Stream each attention element once, with two ordered rounded additions."""
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if LARGE:
        index = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    valid = index < count
    kw = index % KW
    kh = index // KW % KH
    qw = index // (KW * KH) % QW
    qh = index // (KW * KH * QW) % QH
    batch = index // (KW * KH * QW * QH)
    attention = tl.load(Attention + index, valid, 0)
    relative_h = tl.load(RelativeH + batch * HS0 + qh * HS1 + qw * HS2 + kh * HS3, valid, 0)
    relative_w = tl.load(RelativeW + batch * WS0 + qh * WS1 + qw * WS2 + kw * WS3, valid, 0)
    result = tl.math.add_rn(tl.math.add_rn(attention, relative_h), relative_w)
    tl.store(Output + index, result, valid)


@triton.jit
def normalization_affine_kernel(
    Value: tl.tensor, Center: tl.tensor, Scale: tl.tensor, Weight: tl.tensor,
    Bias: tl.tensor, Output: tl.tensor, count: int,
    CHANNELS: tl.constexpr, SPATIAL: tl.constexpr,
    DIVIDE: tl.constexpr, SUBTRACT: tl.constexpr, LARGE: tl.constexpr, BLOCK: tl.constexpr,
    CHANNEL_LAST: tl.constexpr = False,
) -> None:
    """Fuse the channel affine epilogue with explicit FP32 rounding per step."""
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if LARGE:
        index = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    valid = index < count
    if CHANNEL_LAST:
        channel = index % CHANNELS
        pixel = index // CHANNELS
    else:
        channel = index // SPATIAL % CHANNELS
        pixel = index // (SPATIAL * CHANNELS) * SPATIAL + index % SPATIAL
    value = tl.load(Value + index, valid, 0)
    scale = tl.load(Scale + pixel, valid, 1)
    weight = tl.load(Weight + channel, valid, 1)
    bias = tl.load(Bias + channel, valid, 0)
    if DIVIDE or SUBTRACT:
        center = tl.load(Center + pixel, valid, 0)
        value = tl.math.sub_rn(value, center)
    if DIVIDE:
        normalized = tl.math.div_rn(value, scale)
    else:
        normalized = tl.math.mul_rn(value, scale)
    result = tl.math.add_rn(tl.math.mul_rn(normalized, weight), bias)
    tl.store(Output + index, result, valid)


@triton.jit
def centered_square_kernel(
    Value: tl.tensor, Center: tl.tensor, Output: tl.tensor, count: int,
    CHANNELS: tl.constexpr, SPATIAL: tl.constexpr,
    LARGE: tl.constexpr, BLOCK: tl.constexpr,
    CHANNEL_LAST: tl.constexpr = False,
) -> None:
    """Compute variance inputs with the original subtraction and square rounding."""
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if LARGE:
        index = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    valid = index < count
    if CHANNEL_LAST:
        pixel = index // CHANNELS
    else:
        pixel = index // (SPATIAL * CHANNELS) * SPATIAL + index % SPATIAL
    value = tl.load(Value + index, valid, 0)
    center = tl.load(Center + pixel, valid, 0)
    centered = tl.math.sub_rn(value, center)
    tl.store(Output + index, tl.math.mul_rn(centered, centered), valid)
