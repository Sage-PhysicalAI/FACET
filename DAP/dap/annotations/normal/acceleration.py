"""Opt-in attention and strict compilation for TransNormal-2 inference."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
import os
from pathlib import Path
import tempfile
from types import MethodType
from typing import Any, Callable, Iterator


@contextmanager
def local_compilation_cache() -> Iterator[Path]:
    """Own worker-local native caches for one resident model's lifetime.

    Native launchers are loaded from these files, so their lifetime must cover
    inference. Do not inherit a shared dataset/output filesystem for them.
    DAP_NORMAL_CACHE_ROOT selects a worker-local POSIX directory, default /tmp.
    Model weights and annotation destinations are unaffected. Enter before
    importing Torch and restore the process environment after model cleanup.

    Yields:
        The private directory containing this resident's native caches.

    Raises:
        ValueError: The configured local root is empty or relative.
    """
    root = os.environ.get("DAP_NORMAL_CACHE_ROOT", "/tmp")
    if not root or not Path(root).is_absolute():
        raise ValueError("DAP_NORMAL_CACHE_ROOT must be an absolute worker-local path")
    Path(root).mkdir(parents=True, exist_ok=True)
    directories = {
        "TORCHINDUCTOR_CACHE_DIR": "inductor",
        "TRITON_CACHE_DIR": "triton",
        "CUDA_CACHE_PATH": "cuda",
        "TORCH_EXTENSIONS_DIR": "extensions",
        "TMPDIR": "temporary",
    }
    previous = {key: os.environ.get(key) for key in directories}
    previous_tempdir = tempfile.tempdir
    with tempfile.TemporaryDirectory(prefix="dap-normal-", dir=root) as directory:
        path = Path(directory)
        try:
            for key, name in directories.items():
                target = path / name
                target.mkdir()
                os.environ[key] = str(target)
            # tempfile caches its decision; changing TMPDIR alone is insufficient.
            tempfile.tempdir = os.environ["TMPDIR"]
            yield path
        finally:
            tempfile.tempdir = previous_tempdir
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value


def compilation_modules(pipe: Any) -> list[tuple[str, Any]]:
    """Compile all five production components without changing model boundaries."""
    return [
        ("transformer", pipe.transformer),
        ("vae.encoder", pipe.vae.encoder),
        ("vae.decoder", pipe.vae.decoder),
        ("local_continuity_module", pipe.local_continuity_module),
        ("grm", pipe.grm),
    ]


@contextmanager
def compiled_forwards(
    modules: list[tuple[str, Any]],
    compiler: Callable[..., Any],
    options: dict[str, Any],
) -> Iterator[None]:
    """Install static full graphs and restore all forwards, including on failure."""
    options = {"dynamic_scale_rblock": False, **options}
    originals: list[tuple[Any, Callable[..., Any]]] = []
    try:
        for _, module in modules:
            original = module.forward
            originals.append((module, original))
            module.forward = compiler(
                original, fullgraph=True, dynamic=False, options=dict(options)
            )
        yield
    finally:
        for module, original in reversed(originals):
            module.forward = original


def flash_attention_dispatch() -> Callable[..., Any]:
    """Build the traceable FlashAttention-2 adapter for unmasked nonparallel FLUX attention."""
    from flash_attn import flash_attn_func

    def dispatch(
        query: Any,
        key: Any,
        value: Any,
        *,
        attn_mask: Any = None,
        backend: Any = None,
        parallel_config: Any = None,
    ) -> Any:
        """Call the NHD kernel for this unmasked FLUX model."""
        if attn_mask is not None or backend is not None or parallel_config is not None:
            raise ValueError("only unmasked nonparallel attention is supported")
        return flash_attn_func(query, key, value, dropout_p=0.0, causal=False)

    return dispatch


@contextmanager
def traceable_attention_routing(transformer: Any, is_enabled: bool) -> Iterator[None]:
    """Avoid repeated inspect.signature calls for this fixed, keyword-free model.

    All tensor operations remain in the official processors. Unknown kwargs
    fail explicitly instead of being silently dropped by the experimental path.
    """

    def joint_forward(
        module: Any,
        hidden_states: Any,
        encoder_hidden_states: Any = None,
        attention_mask: Any = None,
        image_rotary_emb: Any = None,
        **kwargs: Any,
    ) -> Any:
        """Call the official joint processor with its unchanged positional inputs."""
        if kwargs:
            raise ValueError("traceable routing requires empty joint_attention_kwargs")
        return module.processor(
            module,
            hidden_states,
            encoder_hidden_states,
            attention_mask,
            image_rotary_emb,
        )

    def parallel_forward(
        module: Any,
        hidden_states: Any,
        attention_mask: Any = None,
        image_rotary_emb: Any = None,
        **kwargs: Any,
    ) -> Any:
        """Call the official parallel processor with its unchanged inputs."""
        if kwargs:
            raise ValueError("traceable routing requires empty joint_attention_kwargs")
        return module.processor(module, hidden_states, attention_mask, image_rotary_emb)

    replacements = {
        "Flux2Attention": joint_forward,
        "Flux2ParallelSelfAttention": parallel_forward,
    }
    originals: list[tuple[Any, Callable[..., Any]]] = []
    try:
        if is_enabled:
            for module in transformer.modules():
                replacement = replacements.get(module.__class__.__name__)
                if replacement is not None:
                    originals.append((module, module.forward))
                    module.forward = MethodType(replacement, module)
        yield
    finally:
        for module, original in reversed(originals):
            module.forward = original


@contextmanager
def constant_version_checks(is_enabled: bool) -> Iterator[None]:
    """Evaluate immutable environment-version checks outside the tensor graph.

    Diffusers' upsampler queries installed torch versions with literal arguments.
    Parsing those strings is not model computation and is constant per process.
    The original predicate still determines every result; no branch is forced.
    """
    if not is_enabled:
        yield
        return
    import torch
    from diffusers.models import upsampling

    original = upsampling.is_torch_version

    @torch._dynamo.assume_constant_result
    def version_check(operation: str, version: str) -> bool:
        """Let Dynamo evaluate the unchanged pure predicate for literal inputs."""
        return original(operation, version)

    upsampling.is_torch_version = version_check
    try:
        yield
    finally:
        upsampling.is_torch_version = original


def fuse_transformer_lora(transformer: Any) -> None:
    """Merge adapters into this in-memory model, never into checkpoint files.

    BF16 fusion changes rounding and must be numerically validated before use.
    Reload the checkpoint to recover the original model; unmerge is not exact.
    """
    transformer.fuse_lora(safe_fusing=True)
    transformer.unload_lora()
    if any("lora_" in name for name, _ in transformer.named_parameters()):
        raise RuntimeError("LoRA parameters remain after fuse/unload")


@contextmanager
def vae_flex_attention(is_enabled: bool) -> Iterator[None]:
    """Use dense FlexAttention for the VAE's 512-wide head with fixed 32x32 tiles.

    FlashAttention-2's common head-size path does not cover this VAE. This uses
    PyTorch's official dense attention with unchanged Q/K/V, scale and dtype,
    not head splitting or a sparse/quantized approximation. Only unmasked,
    noncausal, dropout-free 512-wide attention is rerouted.
    "Exact dense" describes the attention formula, not bitwise equivalence:
    different kernels/reduction order can change floating-point predictions.
    """
    if not is_enabled:
        yield
        return
    import torch.nn.functional as functional
    from torch.nn.attention.flex_attention import flex_attention

    original = functional.scaled_dot_product_attention

    def attention(
        query: Any,
        key: Any,
        value: Any,
        attn_mask: Any = None,
        dropout_p: float = 0.0,
        is_causal: bool = False,
        *,
        scale: float | None = None,
        enable_gqa: bool = False,
    ) -> Any:
        """Preserve SDPA calls and its required public keyword name enable_gqa."""
        if (
            query.shape[-1] == 512
            and attn_mask is None
            and dropout_p == 0.0
            and not is_causal
            and not enable_gqa
        ):
            return flex_attention(
                query,
                key,
                value,
                scale=scale,
                kernel_options={
                    "BLOCK_M": 32,
                    "BLOCK_N": 32,
                },
            )
        return original(
            query,
            key,
            value,
            attn_mask=attn_mask,
            dropout_p=dropout_p,
            is_causal=is_causal,
            scale=scale,
            enable_gqa=enable_gqa,
        )

    functional.scaled_dot_product_attention = attention
    try:
        yield
    finally:
        functional.scaled_dot_product_attention = original


@contextmanager
def accelerated_inference(pipe: Any) -> Iterator[None]:
    """Enable the measured optimizations for one single-threaded inference worker.

    Attention is dispatched to FlashAttention-2 and the compiled forwards are
    autotuned without CUDA graphs. Own the model for this context's lifetime;
    dispatch and forward overrides are restored on exit, including errors.
    Compilation is lazy; callers must warm each batch/resolution shape
    separately from steady-state timing.

    Args:
        pipe: Loaded TransNormal-2 pipeline.
    """
    import torch
    from diffusers.models.transformers import transformer_flux2

    original = transformer_flux2.dispatch_attention_fn
    transformer_flux2.dispatch_attention_fn = flash_attention_dispatch()
    try:
        with ExitStack() as stack:
            stack.enter_context(constant_version_checks(True))
            stack.enter_context(traceable_attention_routing(pipe.transformer, True))
            stack.enter_context(
                torch.backends.cuda.sdp_kernel(
                    enable_flash=False,
                    enable_math=False,
                    enable_mem_efficient=True,
                )
            )
            stack.enter_context(torch._dynamo.config.patch(cache_size_limit=128))
            stack.enter_context(
                compiled_forwards(
                    compilation_modules(pipe),
                    torch.compile,
                    {"triton.cudagraphs": False, "max_autotune": True},
                )
            )
            yield
    finally:
        transformer_flux2.dispatch_attention_fn = original
