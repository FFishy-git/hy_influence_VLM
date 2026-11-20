"""Shared helpers and contract implemented by every Ghost parameter sampler."""
from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor

TENSORCORE_WGRAD_ALIGNMENT = 8


def flatten_rows(value: Tensor) -> Tensor:
    """Collapse leading dimensions while keeping the feature dimension last."""
    return value.reshape(-1, value.shape[-1])


def validate_boundaries(boundaries: Sequence[int], n_rows: int) -> None:
    """Assert that ``boundaries`` monotonically tiles ``[0, n_rows)``."""
    if len(boundaries) < 2:
        raise ValueError(f"need at least one segment, got boundaries={list(boundaries)}")
    if boundaries[0] != 0:
        raise ValueError(f"boundaries must start at 0, got {boundaries[0]}")
    if boundaries[-1] != n_rows:
        raise ValueError(
            f"boundaries must end at n_rows={n_rows}, got {boundaries[-1]}"
        )
    for left, right in zip(boundaries, boundaries[1:]):
        if left > right:
            raise ValueError(
                f"boundaries must be non-decreasing, got {list(boundaries)}"
            )


def segment_sum(per_row: Tensor, boundaries: Sequence[int]) -> Tensor:
    """Sum a 1-D per-row quantity into per-sample float64 totals."""
    out = torch.empty(
        len(boundaries) - 1, dtype=torch.float64, device=per_row.device
    )
    for i, (start, end) in enumerate(zip(boundaries, boundaries[1:])):
        out[i] = per_row[start:end].sum(dtype=torch.float64)
    return out


def segment_reduce_features(
    contribution: Tensor, boundaries: Sequence[int]
) -> Tensor:
    """Sum a per-row feature vector into one feature vector per sample."""
    rows = flatten_rows(contribution)
    validate_boundaries(boundaries, rows.shape[0])
    out = torch.empty(
        (len(boundaries) - 1, rows.shape[-1]), dtype=rows.dtype, device=rows.device
    )
    for i, (start, end) in enumerate(zip(boundaries, boundaries[1:])):
        out[i] = rows[start:end].sum(dim=0)
    return out


def compute_dtype(*tensors: Tensor) -> torch.dtype:
    """Promote bf16/fp16 operands to at least fp32 without downcasting fp64."""
    dt = torch.float32
    for tensor in tensors:
        if tensor.dtype in (torch.float64, torch.complex128):
            dt = torch.float64
    return dt


def prepare_ab(
    activation: Tensor,
    backprop: Tensor,
    boundaries: Sequence[int],
    scale: float,
) -> tuple[Tensor, Tensor]:
    """Flatten, promote dtype, validate boundaries, and apply loss-recovery scale."""
    dt = compute_dtype(activation, backprop)
    a = flatten_rows(activation).to(dt)
    b = flatten_rows(backprop).to(dt)
    if a.shape[0] != b.shape[0]:
        raise ValueError(f"activation/backprop row mismatch: {a.shape} vs {b.shape}")
    validate_boundaries(boundaries, a.shape[0])
    if scale != 1.0:
        b = b * float(scale)
    return a, b


def can_use_tensorcore_wgrad(
    activation: Tensor, backprop: Tensor, scale: float
) -> bool:
    """Return True when BF16 CUDA TensorCore matmul with FP32 output is exact."""
    return (
        activation.is_cuda
        and backprop.is_cuda
        and scale == 1.0
        and activation.dtype == backprop.dtype == torch.bfloat16
    )


def align_weight_gradient_operands(
    backprop: Tensor, activation: Tensor
) -> tuple[Tensor, Tensor]:
    """Zero-pad contraction axis to a multiple of 8 for BF16 CUDA TensorCore GEMM."""
    if can_use_tensorcore_wgrad(activation, backprop, 1.0):
        extra = (-activation.shape[-2]) % TENSORCORE_WGRAD_ALIGNMENT
        if extra:
            activation = torch.nn.functional.pad(activation, (0, 0, 0, extra))
            backprop = torch.nn.functional.pad(backprop, (0, 0, 0, extra))
    return backprop, activation


def weight_gradient(
    backprop: Tensor, activation: Tensor, *, pad_rows: bool = False
) -> Tensor:
    """Compute matrix or batched weight gradient ``B^T @ A`` with FP32 accumulation."""
    if pad_rows:
        if activation.ndim != 2 or backprop.ndim != 2:
            raise ValueError("Aligned linear weight gradients require matrix operands")
        extra = (-activation.shape[0]) % 16
        if extra:
            activation = torch.nn.functional.pad(activation, (0, 0, 0, extra))
            backprop = torch.nn.functional.pad(backprop, (0, 0, 0, extra))
    backprop, activation = align_weight_gradient_operands(backprop, activation)
    multiply = torch.mm if activation.ndim == 2 else torch.bmm
    if can_use_tensorcore_wgrad(activation, backprop, 1.0):
        return multiply(backprop.transpose(-1, -2), activation, out_dtype=torch.float32)
    return multiply(backprop.transpose(-1, -2), activation)
