"""SAUGE + MatchED edge backend.

SAUGE is kept as an external, pinned checkout because its repository carries
the modified SAM implementation it needs. MatchED is represented by its
small refinement head and matching-supervision training adapter in this
repository. ``SaugeMatchedBackend`` is the sole production backend.
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Sequence

import numpy as np


def _torch_load(path: Path, torch: Any) -> Any:
    """Load a trusted local checkpoint across torch 2.1/2.6 defaults."""

    try:
        return torch.load(str(path), map_location="cpu", weights_only=False)
    except TypeError:  # torch versions before the weights_only argument
        return torch.load(str(path), map_location="cpu")


def _state_dict(payload: Any, keys: tuple[str, ...] = ("state_dict", "model_state_dict")) -> dict:
    if isinstance(payload, dict):
        for key in keys:
            candidate = payload.get(key)
            if isinstance(candidate, dict):
                return candidate
        if all(isinstance(k, str) for k in payload) and any(
            hasattr(v, "shape") for v in payload.values()
        ):
            return payload
    raise ValueError("checkpoint does not contain a tensor state_dict")


def _strip_module_prefix(state: dict) -> dict:
    return {
        (key[7:] if key.startswith("module.") else key): value
        for key, value in state.items()
        if hasattr(value, "shape")
    }


def _under(path: str | None, root: Path) -> bool:
    if not path:
        return False
    try:
        Path(path).resolve().relative_to(root)
        return True
    except ValueError:
        return False


def _clear_conflicting_sauge_modules(root: Path) -> None:
    """Ensure a previously imported pip SAM package cannot shadow SAUGE's fork."""

    for package in ("segment_anything", "model"):
        loaded = sys.modules.get(package)
        if loaded is None or _under(getattr(loaded, "__file__", None), root):
            continue
        for name in list(sys.modules):
            if name == package or name.startswith(package + "."):
                sys.modules.pop(name, None)


def _import_sauge(root: Path):
    root = root.resolve()
    model_file = root / "model" / "sauge_vitb.py"
    sam_file = root / "segment_anything" / "__init__.py"
    if not model_file.is_file() or not sam_file.is_file():
        raise FileNotFoundError(
            f"SAUGE checkout is incomplete: expected {model_file} and {sam_file}. "
            "Run the edge environment setup or configure sauge_root for a pinned checkout."
        )

    _clear_conflicting_sauge_modules(root)
    root_text = str(root)
    if root_text not in sys.path:
        sys.path.insert(0, root_text)
    importlib.invalidate_caches()

    sam_module = importlib.import_module("segment_anything")
    model_module = importlib.import_module("model.sauge_vitb")
    if not _under(getattr(sam_module, "__file__", None), root) or not _under(
        getattr(model_module, "__file__", None), root
    ):
        raise RuntimeError(
            "SAUGE import resolved to a different checkout; remove the conflicting "
            "segment_anything/model modules from the process and retry"
        )
    return sam_module, model_module


@dataclass
class SaugeBaseBundle:
    model: Any
    sam: Any
    mask_generator: Any
    root: Path
    checkpoint: Path
    sam_checkpoint: Path
    device: str
    points_per_side: int
    points_per_batch: int


@dataclass
class PreparedEdgeBatch:
    """A batch whose H2D transfer has been launched on the copy stream."""

    images: Any
    original_size: tuple[int, int]
    slot_index: int | None = None
    ready_event: Any | None = None


@dataclass
class PendingEdgeBatch:
    """Own pinned output storage until the asynchronous D2H transfer finishes."""

    host_output: Any
    ready_event: Any
    compute_start: Any
    compute_end: Any

    def result(self) -> np.ndarray:
        """Wait only when the CPU actually needs this batch's edge pixels."""
        self.ready_event.synchronize()
        return self.host_output.numpy()

    @property
    def prediction_seconds(self) -> float:
        """Return the completed compute-stream span, excluding D2H transfer."""
        return self.compute_start.elapsed_time(self.compute_end) / 1000.0


def load_sauge_base(
    *,
    sauge_root: str | Path,
    sam_checkpoint: str | Path,
    sauge_checkpoint: str | Path,
    device: str = "cuda",
    sam_type: str = "vit_b",
    points_per_side: int = 8,
    points_per_batch: int = 64,
) -> SaugeBaseBundle:
    """Load the official SAUGE ViT-B model and its modified SAM fork."""

    import torch

    if not device.startswith("cuda") or not torch.cuda.is_available():
        raise RuntimeError("SAUGE + MatchED requires a CUDA GPU")
    if sam_type != "vit_b":
        raise ValueError("the final edge pipeline is fixed to the SAUGE ViT-B checkpoint")
    if points_per_side <= 0 or points_per_batch <= 0:
        raise ValueError("points_per_side and points_per_batch must be positive")

    root = Path(sauge_root).expanduser().resolve()
    sam_ckpt = Path(sam_checkpoint).expanduser().resolve()
    sauge_ckpt = Path(sauge_checkpoint).expanduser().resolve()
    for label, path in (
        ("SAUGE source", root),
        ("SAM checkpoint", sam_ckpt),
        ("SAUGE checkpoint", sauge_ckpt),
    ):
        if not path.is_file() and label != "SAUGE source":
            raise FileNotFoundError(
                f"{label} not found: {path}. See dap/annotations/edge/README.md"
            )
        if label == "SAUGE source" and not path.is_dir():
            raise FileNotFoundError(
                f"{label} not found: {path}. See dap/annotations/edge/README.md"
            )

    sam_module, model_module = _import_sauge(root)
    registry = getattr(sam_module, "sam_model_registry", {})
    if sam_type not in registry:
        raise RuntimeError(f"SAUGE SAM registry has no {sam_type!r} constructor")

    sam = registry[sam_type](checkpoint=str(sam_ckpt))
    for parameter in sam.parameters():
        parameter.requires_grad_(False)
    sam = sam.to(device).eval()

    generator_cls = getattr(sam_module, "SamAutomaticMaskGeneratorForTest", None)
    if generator_cls is None:
        raise RuntimeError("the pinned SAUGE checkout lacks SamAutomaticMaskGeneratorForTest")
    mask_generator = generator_cls(
        sam,
        points_per_side=points_per_side,
        points_per_batch=points_per_batch,
        crop_n_layers=0,
    )

    args = SimpleNamespace(cuda=True, device=device)
    model = model_module.SAUGE(args, sam_generator=mask_generator, mode="eval").to(device)
    payload = _torch_load(sauge_ckpt, torch)
    state = _strip_module_prefix(_state_dict(payload))
    missing, unexpected = model.load_state_dict(state, strict=False)
    # The official SAUGE inference checkpoint intentionally omits the
    # ``thinner`` module that its training-time model constructor creates.
    # Eval-mode SAUGE never calls that module; all other missing keys indicate
    # a source/checkpoint mismatch and must fail loudly.
    ignorable_missing = {key for key in missing if key.startswith("thinner.")}
    real_missing = [key for key in missing if key not in ignorable_missing]
    if real_missing or unexpected:
        raise RuntimeError(
            "SAUGE checkpoint is incompatible with the pinned source: "
            f"missing={real_missing[:8]} unexpected={list(unexpected)[:8]}"
        )
    model.eval()
    return SaugeBaseBundle(
        model=model,
        sam=sam,
        mask_generator=mask_generator,
        root=root,
        checkpoint=sauge_ckpt,
        sam_checkpoint=sam_ckpt,
        device=device,
        points_per_side=points_per_side,
        points_per_batch=points_per_batch,
    )


def _match_ed_norm(channels: int):
    """Return SAUGE's channel-wise LayerNorm for the MatchED head.

    The MatchED supplement specifies that the refinement head uses the same
    normalization family as its base detector. SAUGE uses the WithBias
    channel-wise LayerNorm (normalization is over channels independently at
    each pixel), so using ``BatchNorm2d`` here would silently change the
    SAUGE+MatchED architecture and make single-frame inference dependent on
    batch statistics.
    """

    import torch
    import torch.nn as nn

    class ChannelLayerNorm(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.ones(channels))
            self.bias = nn.Parameter(torch.zeros(channels))

        def forward(self, x):
            mean = x.mean(dim=1, keepdim=True)
            if getattr(self, "edge_fuse_normalization", False):
                from dap.annotations.edge.operator_kernels import centered_square, normalization_affine
                if getattr(self, "edge_fuse_square", False):
                    variance = centered_square(x.flatten(2), mean.flatten(2)).mean(dim=1, keepdim=True)
                    scale = torch.rsqrt(variance + 1.0e-5)
                    return normalization_affine(
                        x.flatten(2), mean.flatten(2), scale,
                        self.weight, self.bias, divide=False, subtract=True,
                    ).reshape_as(x)
                centered = x - mean
                variance = centered.pow(2).mean(dim=1, keepdim=True)
                scale = torch.rsqrt(variance + 1.0e-5)
                return normalization_affine(
                    centered.flatten(2), mean.flatten(2), scale.flatten(2),
                    self.weight, self.bias, divide=False,
                ).reshape_as(x)
            variance = (x - mean).pow(2).mean(dim=1, keepdim=True)
            scale = torch.rsqrt(variance + 1.0e-5)
            return (
                (x - mean) * scale * self.weight[None, :, None, None]
                + self.bias[None, :, None, None]
            )

    ChannelLayerNorm.__name__ = "SAUGEChannelLayerNorm"
    return ChannelLayerNorm


def make_matched_head():
    """Create the six-convolution MatchED refinement head.

    The topology follows the released MatchED ``SmallUNet`` head
    (1→16→16→32→32→16→1); its normalization is the LayerNorm variant
    specified for SAUGE in the MatchED supplement.
    """

    import torch
    import torch.nn as nn

    class _Head(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            def block(in_channels: int, out_channels: int) -> nn.Sequential:
                Norm = _match_ed_norm(out_channels)
                return nn.Sequential(
                    nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
                    Norm(),
                    nn.ReLU(inplace=True),
                )

            self.enc1 = nn.Sequential(
                block(1, 16),
                block(16, 16),
            )
            self.enc2 = nn.Sequential(
                block(16, 32),
                block(32, 32),
            )
            self.dec1 = nn.Sequential(
                block(32, 16),
                nn.Conv2d(16, 1, kernel_size=3, padding=1),
            )

        def logits(self, x):
            return self.dec1(self.enc2(self.enc1(x)))

        def forward(self, x):
            return torch.sigmoid(self.logits(x))

    # Keep the class local only to avoid importing torch in edge-only tools;
    # expose a stable name for repr/checkpoint metadata.
    _Head.__name__ = "MatchEDHead"
    return _Head()


def _extract_head_state(payload: Any, expected: set[str], torch: Any) -> dict:
    candidates: list[dict] = []
    if isinstance(payload, dict):
        for key in (
            "head_state_dict",
            "matched_state_dict",
            "match_ed_state_dict",
            "thinner_state_dict",
            "state_dict",
        ):
            value = payload.get(key)
            if isinstance(value, dict):
                candidates.append(value)
        if not candidates:
            candidates.append(payload)
    for candidate in candidates:
        cleaned = {}
        for key, value in candidate.items():
            if not isinstance(key, str) or not torch.is_tensor(value):
                continue
            key = key[7:] if key.startswith("module.") else key
            for prefix in (
                "matched_head.",
                "match_ed.",
                "matched.",
                "thinner.",
                "head.",
            ):
                if key.startswith(prefix):
                    key = key[len(prefix) :]
                    break
            if key in expected:
                cleaned[key] = value
        if cleaned:
            return cleaned
    raise ValueError(
        "MatchED checkpoint has no compatible head tensors. Expected keys such as "
        "enc1.0.0.weight and dec1.1.weight; train a SAUGE+MatchED adapter with "
        "scripts/train_sauge_matched.py"
    )


def load_matched_head(head: Any, checkpoint: str | Path) -> dict:
    """Load a repository-format MatchED head checkpoint and return metadata."""

    import torch

    path = Path(checkpoint).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(
            f"SAUGE+MatchED checkpoint not found: {path}. "
            "Run scripts/train_sauge_matched.py first."
        )
    payload = _torch_load(path, torch)
    expected = set(head.state_dict().keys())
    state = _extract_head_state(payload, expected, torch)
    missing, unexpected = head.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            f"incomplete MatchED head checkpoint: missing={list(missing)} unexpected={list(unexpected)}"
        )
    return payload if isinstance(payload, dict) else {"checkpoint": str(path)}


def frames_to_rgb_uint8(frames_bgr: Sequence[np.ndarray]) -> np.ndarray:
    """Make one contiguous RGB uint8 batch from same-sized BGR frames."""

    if not frames_bgr:
        raise ValueError("frames_to_rgb_uint8 requires at least one frame")
    first_shape = frames_bgr[0].shape
    if len(first_shape) != 3 or first_shape[2] != 3 or any(
        frame.shape != first_shape for frame in frames_bgr
    ):
        raise ValueError("frames_to_rgb_uint8 requires same-sized color frames")
    if any(frame.dtype != np.uint8 for frame in frames_bgr):
        raise TypeError("frames_to_rgb_uint8 requires uint8 video frames")
    rgb = np.empty((len(frames_bgr), *first_shape), dtype=np.uint8)
    # Fill the final RGB buffer directly. This avoids constructing a full BGR
    # stack and then allocating a second full array for channel reversal.
    for index, frame in enumerate(frames_bgr):
        rgb[index, :, :, 0] = frame[:, :, 2]
        rgb[index, :, :, 1] = frame[:, :, 1]
        rgb[index, :, :, 2] = frame[:, :, 0]
    return rgb


def sauge_score_tensor(
    base: Any,
    image_tensor: Any,
    *,
    blur_kernel: int = 5,
    original_size: tuple[int, int] | None = None,
) -> Any:
    """Run prepared or training input with the caller-validated blur kernel."""

    import torch.nn.functional as F

    if original_size is not None:
        _outputs, raw, _mask_edge, _mask_count = base(
            image_tensor, prepared_sam=True, original_size=original_size,
            return_auxiliary=False,
        )
    else:
        _outputs, raw, _mask_edge, _mask_count = base(image_tensor, return_auxiliary=False)
    if raw.ndim != 4 or raw.shape[1] != 1:
        raise RuntimeError(f"unexpected SAUGE output shape: {tuple(raw.shape)}")
    if blur_kernel > 1:
        padding = blur_kernel // 2
        raw = F.avg_pool2d(raw, blur_kernel, stride=1, padding=padding, count_include_pad=False)
    return raw.clamp(0.0, 1.0)


class SaugeMatchedBackend:
    """Production SAUGE base + MatchED head inference."""

    name = "sauge_matched"

    def __init__(
        self,
        *,
        sauge_root: str | Path,
        sam_ckpt: str | Path,
        sauge_ckpt: str | Path,
        matched_ckpt: str | Path,
        device: str = "cuda",
        sam_type: str = "vit_b",
        threshold: float = 0.4,
        blur_kernel: int = 5,
        points_per_side: int = 8,
        points_per_batch: int = 64,
        tf32: bool = False,
    ) -> None:
        """Load the fixed model and configure its input/output CUDA streams."""
        import torch

        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be in [0, 1]")
        if blur_kernel < 1 or blur_kernel % 2 == 0:
            raise ValueError("blur_kernel must be a positive odd integer")
        if device.startswith("cuda") and importlib.util.find_spec("triton") is None:
            raise RuntimeError("Fused edge inference requires Triton; install the edge environment")
        self.torch = torch
        self.device = device
        self.threshold = threshold
        self.blur_kernel = blur_kernel
        self.tf32 = tf32
        if self.device.startswith("cuda"):
            self.torch.backends.cuda.matmul.allow_tf32 = self.tf32
            self.torch.backends.cudnn.allow_tf32 = self.tf32
            self.torch.set_float32_matmul_precision("high" if self.tf32 else "highest")
        self.bundle = load_sauge_base(
            sauge_root=sauge_root,
            sam_checkpoint=sam_ckpt,
            sauge_checkpoint=sauge_ckpt,
            device=self.device,
            sam_type=sam_type,
            points_per_side=points_per_side,
            points_per_batch=points_per_batch,
        )
        self.head = make_matched_head().to(self.device).eval()
        self.matched_ckpt = Path(matched_ckpt).expanduser().resolve()
        load_matched_head(self.head, self.matched_ckpt)
        from dap.annotations.edge.operator_kernels import configure_operators
        configure_operators(self)
        self._copy_stream = None
        self._output_stream = None
        self._transfer_slots: list[dict[str, Any]] = []
        self._next_transfer_slot = 0
        if self.device.startswith("cuda"):
            self._copy_stream = self.torch.cuda.Stream(device=self.device)
            self._output_stream = self.torch.cuda.Stream(device=self.device)

    def prepare_batch(self, frames_bgr: Sequence[np.ndarray]) -> PreparedEdgeBatch:
        """Prepare SAM's real input and launch a single asynchronous H2D copy.

        The exact PIL transform is retained, but may run on the preparation
        thread while the previous batch computes. Two transfer slots are reused
        after their compute-complete events. Every batch, including a one-frame
        tail, uses the same RGB uint8 / PIL-resize input contract.
        """

        rgb_uint8, original_size = self.prepare_cpu_batch(frames_bgr)
        return self.transfer_batch(rgb_uint8, original_size)

    def prepare_cpu_batch(self, frames_bgr: Sequence[np.ndarray]) -> tuple[np.ndarray, tuple[int, int]]:
        """Apply the original RGB/PIL transform without claiming shared GPU slots."""
        rgb_uint8 = frames_to_rgb_uint8(frames_bgr)
        original_size = rgb_uint8.shape[1:3]
        transform = self.bundle.mask_generator.predictor.transform
        return np.stack([transform.apply_image(image) for image in rgb_uint8]), original_size

    def transfer_batch(self, rgb_uint8: np.ndarray, original_size: tuple[int, int]) -> PreparedEdgeBatch:
        """Reserve H2D slots while holding the shared device entry."""
        if self._copy_stream is None:
            return PreparedEdgeBatch(
                images=self.torch.from_numpy(rgb_uint8).permute(0, 3, 1, 2).contiguous().to(self.device),
                original_size=original_size,
            )

        slot_index = self._next_transfer_slot % 2
        self._next_transfer_slot += 1
        shape = (len(rgb_uint8), 3, rgb_uint8.shape[1], rgb_uint8.shape[2])
        slot = self._transfer_slots[slot_index] if slot_index < len(self._transfer_slots) else None
        if slot is not None and slot["done"] is not None:
            slot["done"].synchronize()
        if slot is None or slot["shape"] != shape:
            while len(self._transfer_slots) <= slot_index:
                self._transfer_slots.append({})
            # Allocate on the stream that first writes the buffer. Allocating
            # on the compute stream and immediately copying on another stream
            # can reuse storage whose preceding compute has not finished yet,
            # especially when a lookahead batch changes the slot's shape.
            with self.torch.cuda.stream(self._copy_stream):
                device_images = self.torch.empty(shape, dtype=self.torch.uint8, device=self.device)
            slot = {
                "shape": shape,
                "host": self.torch.empty(shape, dtype=self.torch.uint8, pin_memory=True),
                "device": device_images,
                "ready": self.torch.cuda.Event(),
                "done": None,
            }
            self._transfer_slots[slot_index] = slot
        host_rgb = self.torch.from_numpy(rgb_uint8).permute(0, 3, 1, 2)
        slot["host"].copy_(host_rgb)
        with self.torch.cuda.stream(self._copy_stream):
            slot["device"].copy_(slot["host"], non_blocking=True)
            slot["ready"].record(self._copy_stream)
        return PreparedEdgeBatch(
            images=slot["device"],
            slot_index=slot_index,
            ready_event=slot["ready"],
            original_size=original_size,
        )

    def enqueue_prepared(self, prepared: PreparedEdgeBatch) -> PendingEdgeBatch:
        """Enqueue model computation and D2H without blocking the next batch."""

        compute_stream = self.torch.cuda.current_stream(device=self.device)
        if prepared.ready_event is not None:
            compute_stream.wait_event(prepared.ready_event)
            prepared.images.record_stream(compute_stream)
        compute_start = self.torch.cuda.Event(enable_timing=True)
        compute_end = self.torch.cuda.Event(enable_timing=True)
        compute_start.record(compute_stream)
        with self.torch.inference_mode():
            score = sauge_score_tensor(
                self.bundle.model,
                prepared.images,
                blur_kernel=self.blur_kernel,
                original_size=prepared.original_size,
            )
            probability = self.head(score)[:, 0]
            result = (probability >= self.threshold).to(self.torch.uint8).mul_(255)
        self._release_inference_features()
        compute_end.record(compute_stream)
        if prepared.slot_index is not None:
            self._transfer_slots[prepared.slot_index]["done"] = compute_end
        host_output = self.torch.empty(result.shape, dtype=self.torch.uint8, pin_memory=True)
        ready_event = self.torch.cuda.Event()
        with self.torch.cuda.stream(self._output_stream):
            self._output_stream.wait_event(compute_end)
            host_output.copy_(result, non_blocking=True)
            result.record_stream(self._output_stream)
            ready_event.record(self._output_stream)
        return PendingEdgeBatch(
            host_output, ready_event, compute_start, compute_end,
        )

    def synchronize(self) -> None:
        """Drain in-flight work before releasing an iterator after an error."""
        self.torch.cuda.synchronize(self.device)

    def _release_inference_features(self) -> None:
        """Release consumed SAUGE side outputs before queuing the next video batch.

        These tensors are needed only inside SAUGE.forward. CUDA's same-stream
        allocator ordering protects already-enqueued readers; no synchronization
        or empty_cache call is added to the production hot path.
        """
        if not getattr(self, "release_cached_features", False):
            return
        self.bundle.sam.image_encoder.blocks_outputs = []
        self.bundle.sam.mask_decoder.mask_decoder_output_embedding = None
