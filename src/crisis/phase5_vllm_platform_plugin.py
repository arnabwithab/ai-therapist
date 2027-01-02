"""Rootless NVML-free vLLM CUDA platform plugin for the Phase 5 remote (plan §15.3 C1).

The remote's NVML userspace/kernel mismatch makes `pynvml.nvmlInit()` fail, so stock vLLM 0.24.0
resolves `UnspecifiedPlatform`. This out-of-tree `vllm.platform_plugins` entry point returns a
`NonNvmlCudaPlatform` subclass that never touches NVML. vLLM is imported lazily so local CPU tests
(without vLLM installed) can import this module.
"""

from __future__ import annotations

import os

QUALNAME = "src.crisis.phase5_vllm_platform_plugin.Phase5CudaPlatform"


def _visible_devices():
    value = os.environ.get("CUDA_VISIBLE_DEVICES")
    if value is None or not value.strip():
        return None
    return [item.strip() for item in value.split(",") if item.strip()]


def _build_class():
    import torch
    from vllm.platforms.cuda import NonNvmlCudaPlatform

    class Phase5CudaPlatform(NonNvmlCudaPlatform):
        """CUDA platform whose device queries use torch only (no NVML)."""

        @classmethod
        def device_control_id_to_physical_device_id(cls, device_id):
            visible = _visible_devices()
            if visible is None:
                return int(device_id)
            return int(visible[int(device_id)])

        @classmethod
        def get_device_uuid(cls, device_id=0):
            props = torch.cuda.get_device_properties(int(device_id))
            uuid = getattr(props, "uuid", None)
            if uuid:
                return str(uuid)
            return f"phase5-cuda-{cls.device_control_id_to_physical_device_id(device_id)}"

    Phase5CudaPlatform.__module__ = __name__
    Phase5CudaPlatform.__qualname__ = "Phase5CudaPlatform"
    return Phase5CudaPlatform


def register():
    """vLLM platform plugin entry point: return the platform class qualname."""
    import vllm.platforms.cuda  # noqa: F401  (fail loudly if vLLM/CUDA platform missing)

    return QUALNAME


def __getattr__(name):
    if name == "Phase5CudaPlatform":
        cls = _build_class()
        globals()[name] = cls
        return cls
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
