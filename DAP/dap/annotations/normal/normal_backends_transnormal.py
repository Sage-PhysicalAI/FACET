"""TransNormal-2 adapter for the independent normal pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from functools import wraps
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from dap.annotations.normal.normal_ops import Intrinsics

if TYPE_CHECKING:
    from torch import Tensor

# TransNormal-2 uses (+X left, +Y up, +Z toward the viewer), while the
# production pipeline uses OpenCV camera axes (+X right, +Y down, +Z into the
# scene). Apply this basis conversion before camera-facing normalization.
TRANSNORMAL2_AXIS_SIGN = np.asarray((-1.0, -1.0, -1.0), dtype=np.float32)


@dataclass
class NormalPrediction:
    """One native-size float32 normal map in the project camera convention."""

    normal: np.ndarray


class TransNormal2NormalsBackend:
    """Batch-capable TransNormal-2 surface-normal predictor."""

    name = "transnormal2"
    produces_depth = False

    def __init__(
        self,
        *,
        processing_res: int | None = None,
        dtype: str = "bf16",
        device: str = "cuda",
        seed: int = 0,
        base_model: str | Path,
        weights_dir: str | Path,
        is_uint8_h2d: bool = False,
        is_pinned_output: bool = False,
    ) -> None:
        """Validate the model configuration and load local weights on CUDA.

        Args:
            processing_res: None or 0 keeps native size; otherwise sets the
                model's internal processing resolution, at least 16 pixels.
            dtype: bf16 or fp32 model precision.
            device: CUDA device in this process's visibility namespace.
            seed: Seed retained in prediction provenance.
            base_model: Local FLUX.2 base checkpoint directory.
            weights_dir: Local TransNormal-2 task checkpoint directory.
            is_uint8_h2d: Transfer uint8 RGB before float normalization on GPU.
            is_pinned_output: Synchronize pinned-memory output copies before use.

        Raises:
            ValueError: Resolution or precision is unsupported.
            RuntimeError: CUDA is unavailable or a non-CUDA device is requested.
            FileNotFoundError: A required checkpoint/source directory is missing.
        """
        import torch

        if not str(device).startswith("cuda") or not torch.cuda.is_available():
            raise RuntimeError("TransNormal-2 requires a CUDA GPU")
        if processing_res not in (None, 0) and int(processing_res) < 16:
            raise ValueError("processing_res must be 0, None, or at least 16")
        if dtype not in {"bf16", "fp32"}:
            raise ValueError("TransNormal-2 dtype must be bf16 or fp32")

        self.torch = torch
        # These flags affect only eligible float32 kernels; the model itself
        # remains in BF16 by default. They are safe on the target A100 and
        # avoid repeatedly paying setup cost for the same CUDA path.
        torch.set_float32_matmul_precision("high")
        if hasattr(torch.backends, "cuda"):
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        self.device = str(device)
        self.processing_res = (
            None if processing_res in (None, 0) else int(processing_res)
        )
        self.dtype_name = dtype
        self.dtype = torch.bfloat16 if dtype == "bf16" else torch.float32
        self.seed = int(seed)
        self.is_uint8_h2d = is_uint8_h2d
        self.is_pinned_output = is_pinned_output
        self._ray_cache: dict[tuple[int, int, float, float, float, float], Tensor] = {}
        self.base_model = Path(base_model).expanduser().resolve()
        self.weights_dir = Path(weights_dir).expanduser().resolve()
        if not self.base_model.is_dir():
            raise FileNotFoundError(
                f"TransNormal-2 base model not found: {self.base_model}"
            )
        if not self.weights_dir.is_dir():
            raise FileNotFoundError(
                f"TransNormal-2 weights not found: {self.weights_dir}"
            )
        self._load()

    def _load(self) -> None:
        """Load the pinned TransNormal-2 task weights and local base model."""
        from dap.annotations.normal.third_party.transnormal2 import TransNormal2Pipeline

        self.pipe = TransNormal2Pipeline.from_pretrained_transnormal2(
            base_model=str(self.base_model),
            weights_dir=str(self.weights_dir),
            torch_dtype=self.dtype,
            device=self.device,
        )
        self.pipe.set_progress_bar_config(disable=True)
        self._cache_empty_prompt_encoding()

    def _cache_empty_prompt_encoding(self) -> None:
        """Cache prompt-free text conditioning across image batches.

        TransNormal-2 is prompt-free, but the upstream pipeline encodes the
        empty prompt on every call. The returned tensors are only read and
        expanded by the pipeline, so reusing them is numerically equivalent
        while removing a repeated text-encoder pass per batch.
        """
        original = self.pipe.encode_prompt
        cache: dict[str, object] = {}

        @wraps(original)
        def cached_encode_prompt(*args: Any, **kwargs: Any) -> Any:
            """Reuse empty-prompt tensors; pass other prompts to the official API."""
            prompt = kwargs.get("prompt", args[0] if args else "")
            if prompt not in ("", None):
                return original(*args, **kwargs)
            # Once the text encoder is released, this backend has exactly one
            # valid prompt/device pair; avoid cuda vs cuda:0 spelling issues.
            if cache and getattr(self.pipe, "text_encoder", None) is None:
                return next(iter(cache.values()))
            device = kwargs.get("device", self.device)
            key = str(device)
            if key not in cache:
                result = original(*args, **kwargs)
                if isinstance(result, tuple):
                    cache[key] = tuple(
                        (
                            value.detach()
                            if isinstance(value, self.torch.Tensor)
                            else value
                        )
                        for value in result
                    )
                else:
                    cache[key] = (
                        result.detach()
                        if isinstance(result, self.torch.Tensor)
                        else result
                    )
            return cache[key]

        self.pipe.encode_prompt = cached_encode_prompt
        self._empty_prompt_cache = cache
        # The released model is prompt-free. Populate the cache once, then
        # release the 8B text encoder from GPU memory; subsequent pipeline
        # calls expand the cached batch-1 tensors and never call the encoder.
        cached_encode_prompt(prompt="", device=self.device)
        text_encoder = getattr(self.pipe, "text_encoder", None)
        if isinstance(text_encoder, self.torch.nn.Module):
            self.pipe.text_encoder = None
            del text_encoder
            self.torch.cuda.empty_cache()

    def _camera_rays_batch(
        self, intrinsics: list[Intrinsics], height: int, width: int
    ) -> Tensor:
        """Build normalized OpenCV camera rays on CUDA for one frame batch."""
        torch = self.torch
        rays = []
        row = torch.arange(height, device=self.device, dtype=torch.float32).view(
            height, 1
        )
        column = torch.arange(width, device=self.device, dtype=torch.float32).view(
            1, width
        )
        for intr in intrinsics:
            cache_key = (height, width, intr.fx, intr.fy, intr.cx, intr.cy)
            ray = self._ray_cache.get(cache_key)
            if ray is None:
                x = (column - intr.cx) / max(intr.fx, 1e-8)
                y = (row - intr.cy) / max(intr.fy, 1e-8)
                ray = torch.stack(
                    (
                        x.expand(height, width),
                        y.expand(height, width),
                        torch.ones((height, width), device=self.device),
                    ),
                    dim=0,
                )
                ray = ray / torch.linalg.vector_norm(
                    ray, dim=0, keepdim=True
                ).clamp_min(1e-8)
                if len(self._ray_cache) >= 32:
                    self._ray_cache.pop(next(iter(self._ray_cache)))
                self._ray_cache[cache_key] = ray
            rays.append(ray)
        return torch.stack(rays, dim=0)

    def _postprocess_tensor(
        self, encoded: object, intrinsics: list[Intrinsics]
    ) -> Tensor:
        """Convert encoded normals to project-convention NHWC CUDA tensors."""
        torch = self.torch
        if (
            not isinstance(encoded, torch.Tensor)
            or encoded.ndim != 4
            or encoded.shape[1] != 3
        ):
            shape = getattr(encoded, "shape", None)
            raise RuntimeError(f"unexpected TransNormal-2 output shape: {shape}")
        if encoded.shape[0] != len(intrinsics):
            raise RuntimeError(
                f"TransNormal-2 returned {encoded.shape[0]} maps for {len(intrinsics)} frames"
            )
        # ``tensor_to_output(..., output_type="np")`` in the previous path
        # clamps the encoded map to [0, 1] before the CPU conversion. Keep
        # that ordering so the GPU fast path has the same numerical contract.
        normal = 2.0 * encoded.float().clamp(0.0, 1.0) - 1.0
        axis_sign = torch.as_tensor(
            TRANSNORMAL2_AXIS_SIGN, device=normal.device, dtype=normal.dtype
        ).view(1, 3, 1, 1)
        normal = normal * axis_sign
        normal = normal / torch.linalg.vector_norm(
            normal, dim=1, keepdim=True
        ).clamp_min(1e-8)
        rays = self._camera_rays_batch(intrinsics, normal.shape[2], normal.shape[3])
        facing_dot = (normal * rays).sum(dim=1, keepdim=True)
        normal = normal * torch.where(facing_dot > 0.0, -1.0, 1.0)
        normal = normal / torch.linalg.vector_norm(
            normal, dim=1, keepdim=True
        ).clamp_min(1e-8)
        return normal.permute(0, 2, 3, 1).detach()

    def _copy_normals_to_cpu(self, normal: Tensor) -> np.ndarray:
        """Return owned float32 arrays; never reuse buffers retained by callers.

        Pinned copies explicitly finish before NumPy can read the destination.
        Keeping the output strides preserves the existing visualization layout.
        """
        if self.is_pinned_output:
            host = self.torch.empty_strided(
                normal.shape,
                normal.stride(),
                dtype=normal.dtype,
                device="cpu",
                pin_memory=True,
            )
            host.copy_(normal, non_blocking=True)
            self.torch.cuda.current_stream(self.device).synchronize()
        else:
            host = normal.cpu()
        return host.numpy().astype(np.float32, copy=False)

    def predict_prepared_tensor(
        self, image: Tensor, intrinsics: list[Intrinsics]
    ) -> Tensor:
        """Predict pre-normalized NCHW RGB input without forcing a CPU copy.

        Input has the identical [-1, 1] float32 values used by predict_batch.
        The caller owns asynchronous transfer synchronization and buffer lifetime.
        Output is NHWC float32 in the same camera convention as predict_batch.
        """
        with self.torch.inference_mode():
            encoded = self.pipe(
                image,
                domain_is_transparent=False,
                process_res=self.processing_res,
                output_type="pt",
                apply_grm=True,
            )
            return self._postprocess_tensor(encoded, intrinsics)

    def predict(self, frame_bgr: np.ndarray, intr: Intrinsics) -> NormalPrediction:
        """Predict one BGR frame through the same batch path as production."""
        return self.predict_batch([frame_bgr], [intr])[0]

    def predict_batch(
        self, frames_bgr: list[np.ndarray], intrinsics: list[Intrinsics]
    ) -> list[NormalPrediction]:
        """Predict a same-resolution frame batch with TransNormal-2."""
        if len(frames_bgr) != len(intrinsics):
            raise ValueError("frames_bgr and intrinsics must have the same length")
        if not frames_bgr:
            return []
        return self.predict_prepared_batch(self.prepare_batch(frames_bgr), intrinsics)

    def prepare_batch(self, frames_bgr: list[np.ndarray]) -> Tensor:
        """Prepare owned CPU RGB input before acquiring the shared model."""
        first_shape = frames_bgr[0].shape[:2]
        if any(frame.shape[:2] != first_shape for frame in frames_bgr):
            raise ValueError(
                "all frames in a batch must have identical height and width"
            )

        rgb_uint8 = np.stack(
            [np.ascontiguousarray(frame[:, :, ::-1]) for frame in frames_bgr], axis=0
        )
        return self.torch.from_numpy(rgb_uint8).permute(0, 3, 1, 2)

    def predict_prepared_batch(self, image: Tensor, intrinsics: list[Intrinsics]) -> list[NormalPrediction]:
        """Run device operations and return completed, owned CPU predictions."""
        if self.is_uint8_h2d:
            if image.dtype != self.torch.uint8:
                raise ValueError("uint8 transfer requires decoded uint8 video frames")
            image = image.to(device=self.device).to(dtype=self.torch.float32)
        else:
            image = image.to(device=self.device, dtype=self.torch.float32)
        image = image.div_(127.5).sub_(1.0)
        encoded_array = self._copy_normals_to_cpu(
            self.predict_prepared_tensor(image, intrinsics)
        )

        predictions: list[NormalPrediction] = []
        for encoded_normal in encoded_array:
            predictions.append(NormalPrediction(normal=encoded_normal))
        return predictions
