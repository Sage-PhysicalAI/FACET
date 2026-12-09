#!/usr/bin/env python3
"""Dependency-free COCO compressed RLE helpers.

COCO flattens masks in column-major order and stores alternating background /
foreground run lengths.  The compressed byte representation implemented here
matches ``pycocotools.mask.encode``.
"""
from __future__ import annotations

from collections.abc import Iterable

import numpy as np


def uncompressed_counts(mask: np.ndarray) -> list[int]:
    binary = np.asarray(mask > 0, dtype=np.uint8)
    flat = binary.reshape(-1, order="F")
    changes = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    boundaries = np.concatenate(([0], changes, [len(flat)]))
    counts = np.diff(boundaries).astype(np.int64).tolist()
    if flat.size and flat[0]:
        counts.insert(0, 0)
    return counts


def compress_counts(counts: Iterable[int]) -> bytes:
    values = [int(value) for value in counts]
    if any(value < 0 for value in values):
        raise ValueError("RLE run lengths must be non-negative")
    encoded = bytearray()
    for index, value in enumerate(values):
        delta = value - values[index - 2] if index > 2 else value
        more = True
        while more:
            char = delta & 0x1F
            delta >>= 5
            more = delta != (-1 if char & 0x10 else 0)
            if more:
                char |= 0x20
            encoded.append(char + 48)
    return bytes(encoded)


def decompress_counts(payload: bytes | str) -> list[int]:
    data = payload.encode("ascii") if isinstance(payload, str) else bytes(payload)
    counts: list[int] = []
    position = 0
    while position < len(data):
        value = 0
        shift = 0
        more = True
        char = 0
        while more:
            if position >= len(data):
                raise ValueError("truncated COCO compressed RLE")
            char = data[position] - 48
            if char < 0 or char > 0x3F:
                raise ValueError("invalid COCO compressed RLE byte")
            value |= (char & 0x1F) << (5 * shift)
            more = bool(char & 0x20)
            position += 1
            shift += 1
        if char & 0x10:
            value |= -1 << (5 * shift)
        if len(counts) > 2:
            value += counts[-2]
        if value < 0:
            raise ValueError("decoded a negative COCO RLE run length")
        counts.append(value)
    return counts


def encode_mask(mask: np.ndarray) -> bytes:
    return compress_counts(uncompressed_counts(mask))


def decode_mask(payload: bytes | str, height: int, width: int) -> np.ndarray:
    counts = decompress_counts(payload)
    total = int(height) * int(width)
    if sum(counts) != total:
        raise ValueError(f"RLE covers {sum(counts)} pixels, expected {total}")
    flat = np.empty(total, dtype=np.uint8)
    position = 0
    for run_index, count in enumerate(counts):
        flat[position : position + count] = run_index & 1
        position += count
    return flat.reshape((int(height), int(width)), order="F")
