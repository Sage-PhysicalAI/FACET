#!/usr/bin/env python3
"""Depth Anything 3 loading and numerical transforms for the depth node."""

from __future__ import annotations

import os
from loguru import logger
import sys
from pathlib import Path

# DA3 imports Matplotlib indirectly; workers need a writable cache directory.
os.environ.setdefault("MPLCONFIGDIR", "/tmp/anno_depth_matplotlib")
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
os.environ.setdefault("DA3_LOG_LEVEL", "WARN")

import cv2
import numpy as np
import torch

from dap.annotations.depth.inference import remove_empty_library_search_paths

remove_empty_library_search_paths()

RESOURCE_ROOT = (
    Path(os.environ.get("ANNO_RESOURCE_ROOT", str(Path(__file__).resolve().parents[3])))
    .expanduser()
    .resolve()
)
DA3_REPO = (
    Path(
        os.environ.get("DA3_REPO", str(RESOURCE_ROOT / "third_party/Depth-Anything-3"))
    )
    .expanduser()
    .resolve()
)
if str(DA3_REPO / "src") not in sys.path:
    sys.path.insert(0, str(DA3_REPO / "src"))
from depth_anything_3.api import DepthAnything3  # noqa: E402

MODEL_DIR = (
    Path(os.environ.get("DA3_MODEL_DIR", str(RESOURCE_ROOT / "ckpt/da3")))
    .expanduser()
    .resolve()
)
PROCESS_RES = 504
PROCESS_RES_METHOD = "upper_bound_resize"
MODEL_PATCH_SIZE = 14
REF_VIEW_STRATEGY = "middle"
ALIGN_SCALE_MIN = 0.9
ALIGN_SCALE_MAX = 1.1
MIN_FREE_GPU_BYTES = 40 * 1024**3
VIDEO_CODEC = "libx265"
VIDEO_CODEC_NAME = "hevc"
VIDEO_PIX_FMT = "gray12le"
VIDEO_GOP = 2
DEPTH_QUANT_BITS = 12
DEPTH_QMAX = (1 << DEPTH_QUANT_BITS) - 1
DEPTH_MIN_METERS = 0.01
DEPTH_MAX_METERS = 10.0
DEPTH_SHIFT_METERS = 3.5
DEPTH_USE_LOG = True
ENCODER_THREADS = 4
X265_PARAMS = f"lossless=1:pools={ENCODER_THREADS}:frame-threads=2"


def depth_output_size(source_width: int, source_height: int) -> tuple[int, int]:
    """Return DA3's native inference grid, before restoring source resolution."""

    if PROCESS_RES_METHOD != "upper_bound_resize":
        raise RuntimeError(
            "depth_output_size only supports upper_bound_resize, got: "
            f"{PROCESS_RES_METHOD}"
        )

    scale = PROCESS_RES / float(max(source_width, source_height))
    resized_width = max(1, int(round(source_width * scale)))
    resized_height = max(1, int(round(source_height * scale)))

    # 与 DA3 InputProcessor._make_divisible_by_resize 保持一致；平局时向上取整。
    def nearest_patch_multiple(value: int) -> int:
        lower = (value // MODEL_PATCH_SIZE) * MODEL_PATCH_SIZE
        upper = lower + MODEL_PATCH_SIZE
        return upper if abs(upper - value) <= abs(value - lower) else lower

    return (
        max(1, nearest_patch_multiple(resized_width)),
        max(1, nearest_patch_multiple(resized_height)),
    )


def quantize_metric_depth(depth_meters: np.ndarray) -> np.ndarray:
    """按 LeRobot 默认参数把米制深度量化成 ``gray12le`` 的 uint12 码。"""

    depth = np.asarray(depth_meters, dtype=np.float32)
    # DA3 Nested 输出已经是米。先处理非有限值并裁剪，避免 log 收到非法输入。
    depth = np.nan_to_num(
        depth,
        nan=DEPTH_MIN_METERS,
        posinf=DEPTH_MAX_METERS,
        neginf=DEPTH_MIN_METERS,
    )
    depth = np.clip(depth, DEPTH_MIN_METERS, DEPTH_MAX_METERS)
    if DEPTH_USE_LOG:
        log_min = np.log(DEPTH_MIN_METERS + DEPTH_SHIFT_METERS)
        log_max = np.log(DEPTH_MAX_METERS + DEPTH_SHIFT_METERS)
        normalized = (np.log(depth + DEPTH_SHIFT_METERS) - log_min) / (
            log_max - log_min
        )
    else:
        normalized = (depth - DEPTH_MIN_METERS) / (DEPTH_MAX_METERS - DEPTH_MIN_METERS)
    return np.rint(normalized * DEPTH_QMAX).clip(0, DEPTH_QMAX).astype(np.uint16)


def estimate_overlap_scale(
    reference_depths: np.ndarray,
    candidate_depths: np.ndarray,
) -> float:
    """用相同 RGB 重叠帧估计 candidate 对 reference 的稳健乘法尺度。"""

    if reference_depths.shape != candidate_depths.shape:
        raise ValueError(
            "overlap depth shapes differ: "
            f"{reference_depths.shape} != {candidate_depths.shape}"
        )
    valid = (
        np.isfinite(reference_depths)
        & np.isfinite(candidate_depths)
        & (reference_depths > 0)
        & (candidate_depths > 0)
    )
    if not np.any(valid):
        return 1.0

    # log(reference/candidate) 的中位数等价于稳健的乘法尺度；相比均值，
    # 不容易被透明物体、遮挡边缘和局部预测失败拖偏。
    log_scale = np.median(
        np.log(reference_depths[valid]) - np.log(candidate_depths[valid])
    )
    scale = float(np.exp(log_scale))
    return float(np.clip(scale, ALIGN_SCALE_MIN, ALIGN_SCALE_MAX))


def blend_overlap_depths(
    previous_depths: np.ndarray,
    current_depths: np.ndarray,
) -> np.ndarray:
    """从旧窗口平滑过渡到新窗口，返回 float32 重叠帧。"""

    if previous_depths.shape != current_depths.shape:
        raise ValueError(
            "overlap depth shapes differ: "
            f"{previous_depths.shape} != {current_depths.shape}"
        )
    count = previous_depths.shape[0]
    weights = (np.arange(1, count + 1, dtype=np.float32) / (count + 1))[:, None, None]
    return (previous_depths * (1.0 - weights) + current_depths * weights).astype(
        np.float32, copy=False
    )


def initialize_gpu_worker(gpu_id: int, work_description: str) -> DepthAnything3:
    """绑定 GPU 并只加载一次模型，供该 worker 的全部视频复用。"""

    # 避免 8 个进程各自再启动大量 OpenCV/PyTorch CPU 线程。
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.cuda.set_device(gpu_id)

    # 主动检查空闲显存；不把 CUDA OOM 当作正常的动态 batch 调节机制。
    free_bytes, total_bytes = torch.cuda.mem_get_info(gpu_id)
    logger.info(
        f"[GPU {gpu_id}] free={free_bytes / 1024**3:.1f}GiB/"
        f"{total_bytes / 1024**3:.1f}GiB, work={work_description}" ,
    )
    if free_bytes < MIN_FREE_GPU_BYTES:
        raise RuntimeError(
            f"GPU {gpu_id} has only {free_bytes / 1024**3:.1f}GiB free; "
            f"at least {MIN_FREE_GPU_BYTES / 1024**3:.0f}GiB is required"
        )

    device = torch.device(f"cuda:{gpu_id}")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    logger.info(f"[GPU {gpu_id}] loading model from {MODEL_DIR}")
    model = DepthAnything3.from_pretrained(str(MODEL_DIR)).to(device=device).eval()
    return model
