"""Optional Triton CUDA kernels for in-register FP64 paired dot/norm reductions."""
from __future__ import annotations

import torch
from torch import Tensor
import triton
import triton.language as tl

SCALED_FP32_PARTIALS = False


@triton.jit
def _partial(
    G,
    Q,
    D,
    N,
    ELEMENTS: tl.constexpr,
    CHUNKS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    group, chunk = tl.program_id(0) // CHUNKS, tl.program_id(0) % CHUNKS
    offsets = chunk * BLOCK + tl.arange(0, BLOCK)
    g = tl.load(G + group * ELEMENTS + offsets, offsets < ELEMENTS, 0).to(tl.float64)
    q = tl.load(Q + group * ELEMENTS + offsets, offsets < ELEMENTS, 0).to(tl.float64)
    tl.store(D + group * CHUNKS + chunk, tl.sum(g * q, axis=0))
    tl.store(N + group * CHUNKS + chunk, tl.sum(g * g, axis=0))


@triton.jit
def _finish(
    D,
    N,
    OD,
    ON,
    CHUNKS: tl.constexpr,
    OUT_CHUNKS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    group = tl.program_id(0) // OUT_CHUNKS
    chunk = tl.program_id(0) % OUT_CHUNKS
    offsets = chunk * BLOCK + tl.arange(0, BLOCK)
    d = tl.load(D + group * CHUNKS + offsets, offsets < CHUNKS, 0)
    n = tl.load(N + group * CHUNKS + offsets, offsets < CHUNKS, 0)
    tl.store(OD + group * OUT_CHUNKS + chunk, tl.sum(d, axis=0))
    tl.store(ON + group * OUT_CHUNKS + chunk, tl.sum(n, axis=0))


@triton.jit
def _scaled_partial(
    G,
    S,
    Q,
    EXPERTS,
    D,
    N,
    ELEMENTS: tl.constexpr,
    EXPERT_ELEMENTS: tl.constexpr,
    ROW_OFFSET: tl.constexpr,
    CHUNKS: tl.constexpr,
    ROUND_BF16: tl.constexpr,
    BLOCK: tl.constexpr,
    FP32_PARTIALS: tl.constexpr = False,
):
    group, chunk = tl.program_id(0) // CHUNKS, tl.program_id(0) % CHUNKS
    offsets = chunk * BLOCK + tl.arange(0, BLOCK)
    expert = tl.load(EXPERTS + group).to(tl.int64)
    weight_offsets = expert * EXPERT_ELEMENTS + ROW_OFFSET + offsets
    raw = tl.load(G + group * ELEMENTS + offsets, offsets < ELEMENTS, 0)
    if ROUND_BF16:
        raw = raw.to(tl.bfloat16).to(tl.float32)
    scale = tl.load(S + weight_offsets, offsets < ELEMENTS, 0)
    accumulation_dtype = tl.float32 if FP32_PARTIALS else tl.float64
    g = (raw * scale).to(accumulation_dtype)
    q = tl.load(Q + weight_offsets, offsets < ELEMENTS, 0).to(accumulation_dtype)
    tl.store(D + group * CHUNKS + chunk, tl.sum(g * q, axis=0))
    tl.store(N + group * CHUNKS + chunk, tl.sum(g * g, axis=0))


def _merge(
    dot_parts: Tensor, norm_parts: Tensor, groups: int, chunks: int
) -> tuple[Tensor, Tensor]:
    while chunks > 1:
        merge_block = min(4096, triton.next_power_of_2(chunks))
        out_chunks = triton.cdiv(chunks, merge_block)
        dot = torch.empty(
            (groups, out_chunks), dtype=torch.float64, device=dot_parts.device
        )
        norm = torch.empty_like(dot)
        _finish[(groups * out_chunks,)](
            dot_parts,
            norm_parts,
            dot,
            norm,
            chunks,
            out_chunks,
            merge_block,
            enable_fp_fusion=False,
        )
        dot_parts, norm_parts, chunks = dot, norm, out_chunks
    return dot_parts.reshape(groups), norm_parts.reshape(groups)


def launch_scaled(
    gradient: Tensor,
    scales: Tensor,
    reference: Tensor,
    experts: Tensor,
    row_offset: int,
    gradient_dtype: torch.dtype | None,
) -> tuple[Tensor, Tensor]:
    groups = experts.numel()
    elements = gradient.numel() // groups
    block = 4096
    chunks = triton.cdiv(elements, block)
    dot = torch.empty((groups, chunks), dtype=torch.float64, device=gradient.device)
    norm = torch.empty_like(dot)
    _scaled_partial[(groups * chunks,)](
        gradient,
        scales,
        reference,
        experts,
        dot,
        norm,
        elements,
        scales.shape[1] * scales.shape[2],
        row_offset * scales.shape[2],
        chunks,
        gradient_dtype == torch.bfloat16,
        block,
        SCALED_FP32_PARTIALS,
        enable_fp_fusion=False,
    )
    return _merge(dot, norm, groups, chunks)


def launch(gradient: Tensor, reference: Tensor, groups: int) -> tuple[Tensor, Tensor]:
    elements = gradient.numel() // groups
    block = 4096
    chunks = triton.cdiv(elements, block)
    dot_parts = torch.empty(
        (groups, chunks), dtype=torch.float64, device=gradient.device
    )
    norm_parts = torch.empty_like(dot_parts)
    _partial[(groups * chunks,)](
        gradient,
        reference,
        dot_parts,
        norm_parts,
        elements,
        chunks,
        block,
        enable_fp_fusion=False,
    )
    return _merge(dot_parts, norm_parts, groups, chunks)
