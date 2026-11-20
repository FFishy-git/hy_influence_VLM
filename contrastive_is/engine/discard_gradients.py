"""Discard unused synchronized parameter gradients during fixed-checkpoint scoring."""
from __future__ import annotations

from contextlib import contextmanager
from typing import Any

import torch
import torch.nn as nn


def discard_reduced_gradients(model: nn.Module) -> list[Any]:
    """Release accumulated ``param.grad`` tensors immediately after backward hooks."""

    def _discard(parameter: torch.Tensor) -> None:
        parameter.grad = None

    return [
        p.register_post_accumulate_grad_hook(_discard)
        for p in model.parameters()
        if p.requires_grad
    ]


@contextmanager
def scoped_discard_reduced_gradients(model: nn.Module, *, retain: bool = False):
    """Context manager discarding reduced parameter gradients unless ``retain=True``."""
    handles = [] if retain else discard_reduced_gradients(model)
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()
