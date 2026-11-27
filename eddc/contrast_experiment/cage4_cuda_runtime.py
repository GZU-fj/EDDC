"""Runtime CUDA compatibility helpers for offline CAGE4 XAI scripts.

The Cybermonics actor creates a few temporary tensors with bare
``torch.ones``/``torch.zeros`` calls. Those tensors default to CPU and make
offline CUDA-only forward passes fail. This module patches only the in-memory
actor instance used by the contrast experiments; it does not modify CAGE4
source files or checkpoints.
"""
from __future__ import annotations

from typing import Any, Iterable, Optional


PATCH_MARKER = "_eddc_cuda_safe_forward_enabled"
ORIGINAL_FORWARD = "_eddc_original_forward"


def enable_cuda_safe_actor_forward(actor: Any, torch_module: Any) -> Any:
    """Wrap an actor so bare torch factories default to the input CUDA device."""

    if getattr(actor, PATCH_MARKER, False):
        return actor
    if not hasattr(torch_module, "set_default_device") or not hasattr(
        torch_module, "get_default_device"
    ):
        return actor

    original_forward = actor.forward

    def cuda_safe_forward(*args: Any, **kwargs: Any) -> Any:
        device = _first_tensor_device(args, kwargs, torch_module)
        if device is None or str(device).split(":", 1)[0] != "cuda":
            return original_forward(*args, **kwargs)

        previous_device = torch_module.get_default_device()
        torch_module.set_default_device(device)
        try:
            return original_forward(*args, **kwargs)
        finally:
            torch_module.set_default_device(previous_device)

    setattr(actor, ORIGINAL_FORWARD, original_forward)
    setattr(actor, "forward", cuda_safe_forward)
    setattr(actor, PATCH_MARKER, True)
    return actor


def _first_tensor_device(args: Iterable[Any], kwargs: dict, torch_module: Any) -> Optional[Any]:
    for value in args:
        device = _tensor_device(value, torch_module)
        if device is not None:
            return device
    for value in kwargs.values():
        device = _tensor_device(value, torch_module)
        if device is not None:
            return device
    return None


def _tensor_device(value: Any, torch_module: Any) -> Optional[Any]:
    if torch_module.is_tensor(value):
        return value.device
    if isinstance(value, dict):
        for item in value.values():
            device = _tensor_device(item, torch_module)
            if device is not None:
                return device
    if isinstance(value, (list, tuple)):
        for item in value:
            device = _tensor_device(item, torch_module)
            if device is not None:
                return device
    return None
