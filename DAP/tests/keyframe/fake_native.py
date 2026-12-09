"""CPU-only resident probe for keyframe GPU environment and cleanup tests."""
from __future__ import annotations

import os
from typing import Any

from dap.contracts import ArtifactWriter


class DeviceProbe:
    """Exercise the real subprocess lifecycle without importing a CUDA backend."""

    def setup(self, params: dict[str, Any]) -> None:
        """Apply exactly the GPU restriction used by the production stage."""
        from dap.annotations.keyframe.flora_pipeline import bind_parent_lifetime, restrict_stage_devices

        bind_parent_lifetime()
        restrict_stage_devices(params['_flora_gpu_indices'])

    def annotate(self, work: dict[str, Any], output: ArtifactWriter) -> dict[str, str]:
        """Report only non-secret process visibility and lease ownership."""
        import ctypes

        death_signal = ctypes.c_int()
        ctypes.CDLL(None).prctl(2, ctypes.byref(death_signal), 0, 0, 0)
        return {'parent_signal': str(death_signal.value), 'devices': os.environ['CUDA_VISIBLE_DEVICES'],
                'lease_directory': os.environ.get('DAP_GPU_LEASE_DIRECTORY', '')}

    def close(self) -> None:
        """Allow graceful protocol shutdown."""
