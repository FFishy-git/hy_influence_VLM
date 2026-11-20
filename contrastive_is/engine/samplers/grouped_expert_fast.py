"""Throughput-optimized bimodal MoE grouped-expert sampler.

Combines bucketed padded ``bmm`` Gram reductions for small ``(expert, sample)``
groups with tiled weight-gradient materialization for skewed popular experts,
plus padding-waste guards and pure-FSDP shard streaming.
"""
from __future__ import annotations

import torch
from torch import Tensor

from contrastive_is.engine.samplers.base import (
    align_weight_gradient_operands,
    can_use_tensorcore_wgrad,
    compute_dtype,
    flatten_rows,
    weight_gradient,
)
from contrastive_is.engine.samplers.reductions import paired_stats

GRAM_MAX_ROWS = 1024
GRAM_ELEMENT_BUDGET = 64 << 20
PRECOND_ELEMENT_BUDGET = 16 << 20
PRECOND_FUSED_ELEMENT_BUDGET = 64 << 20
PRECOND_ACTIVATION_ELEMENT_BUDGET = 32 << 20
PRECOND_MAX_PAD_FACTOR = 1.5


def _prepare(
    activation: Tensor,
    backprop: Tensor,
    row_sample_ids: Tensor,
    tokens_per_expert: Tensor,
    scale: float,
    *,
    promote: bool = True,
) -> tuple[Tensor, Tensor, Tensor, int]:
    dtype = compute_dtype(activation, backprop)
    a = flatten_rows(activation)
    b = flatten_rows(backprop)
    if promote:
        a, b = a.to(dtype), b.to(dtype)
    if a.shape[0] != b.shape[0]:
        raise ValueError(f"activation/backprop row mismatch: {a.shape} vs {b.shape}")

    ids = row_sample_ids.reshape(-1).long().to(a.device)
    if ids.numel() != a.shape[0]:
        raise ValueError(
            f"row_sample_ids has {ids.numel()} entries vs {a.shape[0]} rows"
        )
    counts = tokens_per_expert.reshape(-1).long()
    total = int(counts.sum().item())
    if total != a.shape[0]:
        raise ValueError(
            f"tokens_per_expert sums to {total} vs {a.shape[0]} rows"
        )
    if promote and scale != 1.0:
        b = b * float(scale)
    return a, b, ids, counts.numel()


def _group_key(
    ids: Tensor, counts: Tensor, num_samples: int, device: torch.device
) -> Tensor:
    experts = torch.arange(counts.numel(), device=device)
    expert_of_row = torch.repeat_interleave(experts, counts.to(device))
    return expert_of_row * num_samples + ids


def _segment_matmul(rows: Tensor, weights: Tensor, offsets: Tensor) -> Tensor:
    if rows.dtype in (torch.bfloat16, torch.float16) and rows.shape[0] > 0:
        try:
            return torch._grouped_mm(rows, weights, offs=offsets)
        except (RuntimeError, TypeError):
            pass
    out = torch.empty(
        (rows.shape[0], weights.shape[-1]), dtype=rows.dtype, device=rows.device
    )
    start = 0
    for index, end in enumerate(offsets.tolist()):
        if end > start:
            out[start:end] = rows[start:end] @ weights[index]
        start = end
    return out


@torch.no_grad()
def grouped_expert_dot_fast(
    activation: Tensor,
    backprop: Tensor,
    ref_weight: Tensor,
    *,
    row_sample_ids: Tensor,
    tokens_per_expert: Tensor,
    num_samples: int,
    scale: float = 1.0,
) -> Tensor:
    """Compute per-sample ``<G_i, R>`` via one segmented matmul + scatter-add."""
    a, b, ids, n_experts = _prepare(
        activation, backprop, row_sample_ids, tokens_per_expert, scale
    )
    out = torch.zeros(num_samples, dtype=torch.float64, device=a.device)
    if a.shape[0] == 0:
        return out
    d_out, d_in = b.shape[-1], a.shape[-1]
    counts = tokens_per_expert.reshape(-1).long()

    weight = ref_weight.to(device=a.device, dtype=a.dtype)
    if weight.dim() == 2:
        weight = weight.view(n_experts, d_out, d_in)
    if weight.shape != (n_experts, d_out, d_in):
        raise ValueError(
            f"ref_weight must be ({n_experts}, {d_out}, {d_in}), got {tuple(weight.shape)}"
        )

    offsets = torch.cumsum(counts.to(a.device), 0).to(torch.int32)
    projected = _segment_matmul(b, weight, offsets)
    token_dot = (projected * a).sum(dim=-1, dtype=torch.float64)
    out.index_add_(0, ids, token_dot)
    return out


def _bucket_groups(sizes: Tensor, limit: int) -> list[tuple[list[int], int]]:
    order = torch.argsort(sizes)
    buckets: list[tuple[list[int], int]] = []
    current: list[int] = []
    current_max = 0
    for position in order.tolist():
        size = int(sizes[position])
        candidate_max = max(current_max, size)
        if current and (len(current) + 1) * candidate_max * candidate_max > limit:
            buckets.append((current, current_max))
            current, current_max = [position], size
        else:
            current.append(position)
            current_max = candidate_max
    if current:
        buckets.append((current, current_max))
    return buckets


def _gram_bucket(
    a_sorted: Tensor,
    b_sorted: Tensor,
    starts: Tensor,
    sizes: Tensor,
    width: int,
) -> Tensor:
    device = a_sorted.device
    span = torch.arange(width, device=device)
    index = starts[:, None] + span[None, :]
    valid = span[None, :] < sizes[:, None]
    index = torch.where(valid, index, torch.zeros_like(index))

    a_pad = a_sorted[index] * valid[..., None]
    b_pad = b_sorted[index] * valid[..., None]
    gram = (a_pad @ a_pad.transpose(1, 2)) * (b_pad @ b_pad.transpose(1, 2))
    return gram.sum(dim=(1, 2), dtype=torch.float64)


@torch.no_grad()
def grouped_expert_norm2_fast(
    activation: Tensor,
    backprop: Tensor,
    *,
    row_sample_ids: Tensor,
    tokens_per_expert: Tensor,
    num_samples: int,
    scale: float = 1.0,
    gram_max_rows: int = GRAM_MAX_ROWS,
) -> Tensor:
    """Compute per-sample ``||G_i||^2`` with bimodal Gram/materialize selection."""
    a, b, ids, _ = _prepare(
        activation, backprop, row_sample_ids, tokens_per_expert, scale
    )
    out = torch.zeros(num_samples, dtype=torch.float64, device=a.device)
    if a.shape[0] == 0:
        return out
    counts = tokens_per_expert.reshape(-1).long()
    key = _group_key(ids, counts, num_samples, a.device)

    order = torch.argsort(key)
    sorted_key = key[order]
    a_sorted, b_sorted = a[order], b[order]
    unique_key, group_sizes = torch.unique_consecutive(sorted_key, return_counts=True)
    starts = torch.cumsum(group_sizes, 0) - group_sizes
    sample_of_group = unique_key % num_samples

    small = group_sizes <= gram_max_rows
    if bool(small.any()):
        positions = torch.nonzero(small, as_tuple=True)[0]
        sizes = group_sizes[positions]
        for bucket, width in _bucket_groups(sizes.cpu(), GRAM_ELEMENT_BUDGET):
            selected = positions[torch.tensor(bucket, device=positions.device)]
            value = _gram_bucket(
                a_sorted, b_sorted, starts[selected], group_sizes[selected], width
            )
            out.index_add_(0, sample_of_group[selected], value)

    for position in torch.nonzero(~small, as_tuple=True)[0].tolist():
        start = int(starts[position])
        stop = start + int(group_sizes[position])
        gradient = b_sorted[start:stop].transpose(0, 1) @ a_sorted[start:stop]
        out[int(sample_of_group[position])] += gradient.square().sum(
            dtype=torch.float64
        )
    return out


def _precond_batches(
    sizes: Tensor,
    row_tile: int,
    d_in: int,
    d_out: int = 0,
    *,
    element_budget: int | None = None,
) -> list[tuple[list[int], int]]:
    per_group = max(1, row_tile) * d_in
    budget = PRECOND_ELEMENT_BUDGET if element_budget is None else element_budget
    limit = max(1, budget // max(per_group, 1))
    order = torch.argsort(sizes)
    batches: list[tuple[list[int], int]] = []
    current: list[int] = []
    current_max = 0
    current_real = 0
    for position in order.tolist():
        size = int(sizes[position])
        candidate_max = max(current_max, size)
        padded = (len(current) + 1) * candidate_max
        real = current_real + size
        too_many = len(current) + 1 > limit
        too_large = padded * (d_in + d_out) > PRECOND_ACTIVATION_ELEMENT_BUDGET
        too_padded = real > 0 and padded > PRECOND_MAX_PAD_FACTOR * real
        if current and (too_many or too_padded or too_large):
            batches.append((current, current_max))
            current, current_max, current_real = [position], size, size
        else:
            current.append(position)
            current_max = candidate_max
            current_real = real
    if current:
        batches.append((current, current_max))
    return batches


def _precond_batch_stats(
    a_sorted: Tensor,
    b_sorted: Tensor,
    starts: Tensor,
    sizes: Tensor,
    experts: Tensor,
    scales: Tensor,
    reference: Tensor | None,
    *,
    width: int,
    row_tile: int,
    d_out: int,
    fused_reductions: bool = False,
    gradient_dtype: torch.dtype | None = None,
    order: Tensor | None = None,
    operand_dtype: torch.dtype | None = None,
    backprop_scale: float = 1.0,
) -> tuple[Tensor | None, Tensor]:
    device = a_sorted.device
    span = torch.arange(width, device=device)
    index = starts[:, None] + span[None, :]
    valid = span[None, :] < sizes[:, None]
    index = torch.where(valid, index, torch.zeros_like(index))
    if order is not None:
        index = order[index]

    a_pad = a_sorted[index].to(operand_dtype or a_sorted.dtype) * valid[..., None]
    b_pad = b_sorted[index].to(operand_dtype or b_sorted.dtype)
    if backprop_scale != 1.0:
        b_pad = b_pad * float(backprop_scale)
    b_pad = b_pad * valid[..., None]
    b_pad, a_pad = align_weight_gradient_operands(b_pad, a_pad)

    total = torch.zeros(sizes.numel(), dtype=torch.float64, device=device)
    dot = torch.zeros_like(total) if reference is not None else None
    for row in range(0, d_out, row_tile):
        end = min(row + row_tile, d_out)
        gradient = weight_gradient(b_pad[:, :, row:end], a_pad)
        if (
            fused_reductions
            and reference is not None
            and gradient.is_cuda
            and gradient.dtype == scales.dtype == reference.dtype == torch.float32
            and gradient_dtype in (None, torch.float32, torch.bfloat16)
            and gradient.is_contiguous()
            and scales.is_contiguous()
            and reference.is_contiguous()
        ):
            from contrastive_is.engine.samplers.reductions_triton import launch_scaled

            d, n = launch_scaled(
                gradient, scales, reference, experts, row, gradient_dtype
            )
            total += n
            assert dot is not None
            dot += d
            continue
        if gradient_dtype is not None:
            gradient = gradient.to(gradient_dtype).to(scales.dtype)
        gradient = gradient * scales[experts, row:end]
        if reference is None:
            total += gradient.square().sum(dim=(1, 2), dtype=torch.float64)
        else:
            d, n = paired_stats(
                gradient,
                reference[experts, row:end],
                groups=sizes.numel(),
                fused=fused_reductions,
            )
            total += n
            assert dot is not None
            dot += d
    return dot, total


@torch.no_grad()
def grouped_expert_preconditioned_norm2_fast(
    activation: Tensor,
    backprop: Tensor,
    *,
    weight_scale: Tensor,
    row_sample_ids: Tensor,
    tokens_per_expert: Tensor,
    num_samples: int,
    scale: float = 1.0,
    row_tile: int = 1024,
) -> Tensor:
    """Compute standalone per-sample ``||P(G_i)||^2`` for grouped experts."""
    return grouped_expert_preconditioned_stats_fast(
        activation,
        backprop,
        weight_scale=weight_scale,
        row_sample_ids=row_sample_ids,
        tokens_per_expert=tokens_per_expert,
        num_samples=num_samples,
        scale=scale,
        row_tile=row_tile,
    )[1]


@torch.no_grad()
def grouped_expert_preconditioned_stats_fast(
    activation: Tensor,
    backprop: Tensor,
    *,
    weight_scale: Tensor,
    ref_weight: Tensor | None = None,
    row_sample_ids: Tensor,
    tokens_per_expert: Tensor,
    num_samples: int,
    scale: float = 1.0,
    row_tile: int = 1024,
    gradient_dtype: torch.dtype | None = None,
    tensorcore: bool = False,
    fused_reductions: bool = False,
) -> tuple[Tensor | None, Tensor]:
    """Share tiled per-group weight gradients between AdamW dot and squared norm."""
    if row_tile < 1:
        raise ValueError("row_tile must be positive")
    a, b, ids, n_experts = _prepare(
        activation,
        backprop,
        row_sample_ids,
        tokens_per_expert,
        scale,
        promote=False,
    )
    out = torch.zeros(num_samples, dtype=torch.float64, device=a.device)
    dot = torch.zeros_like(out) if ref_weight is not None else None
    if a.shape[0] == 0:
        return dot, out

    dtype = compute_dtype(activation, backprop)
    operand_dtype = (
        activation.dtype
        if tensorcore and can_use_tensorcore_wgrad(activation, backprop, scale)
        else dtype
    )
    counts = tokens_per_expert.reshape(-1).long()
    d_out, d_in = b.shape[-1], a.shape[-1]

    scales = weight_scale.to(dtype).to(a.device)
    if scales.dim() == 2:
        scales = scales.view(n_experts, d_out, d_in)
    if scales.shape != (n_experts, d_out, d_in):
        raise ValueError("weight_scale shape differs from grouped weight")

    reference = None
    if ref_weight is not None:
        reference = ref_weight.to(dtype=dtype, device=a.device)
        if reference.dim() == 2:
            reference = reference.view(n_experts, d_out, d_in)
        if reference.shape != scales.shape:
            raise ValueError("reference shape differs from grouped weight")

    key = _group_key(ids, counts, num_samples, a.device)
    order = torch.argsort(key)
    sorted_key = key[order]
    unique_key, group_sizes = torch.unique_consecutive(sorted_key, return_counts=True)
    starts = torch.cumsum(group_sizes, 0) - group_sizes
    expert_of_group = unique_key // num_samples
    sample_of_group = unique_key % num_samples

    sizes_cpu = group_sizes.cpu()
    fused_tiles = (
        fused_reductions
        and reference is not None
        and a.is_cuda
        and scales.dtype == reference.dtype == torch.float32
        and gradient_dtype in (None, torch.float32, torch.bfloat16)
        and scales.is_contiguous()
        and reference.is_contiguous()
    )
    budget = PRECOND_FUSED_ELEMENT_BUDGET if fused_tiles else PRECOND_ELEMENT_BUDGET
    for batch, width in _precond_batches(
        sizes_cpu, row_tile, d_in, d_out, element_budget=budget
    ):
        selected = torch.as_tensor(batch, device=a.device)
        dot_value, value = _precond_batch_stats(
            a,
            b,
            starts[selected],
            group_sizes[selected],
            expert_of_group[selected],
            scales,
            reference,
            width=width,
            row_tile=row_tile,
            d_out=d_out,
            fused_reductions=fused_reductions,
            gradient_dtype=gradient_dtype,
            order=order,
            operand_dtype=operand_dtype,
            backprop_scale=scale,
        )
        out.index_add_(0, sample_of_group[selected], value)
        if dot is not None and dot_value is not None:
            dot.index_add_(0, sample_of_group[selected], dot_value)
    return dot, out


@torch.no_grad()
def sharded_single_sample_stats(
    activation: Tensor,
    backprop: Tensor,
    reference: object,
    scales: object,
    counts: Tensor,
    row_ids: Tensor,
    *,
    fused_reductions: bool = False,
    gradient_dtype: torch.dtype | None = None,
) -> tuple[Tensor, Tensor]:
    """Stream one expert's ``q``/``scale`` slice across a pure-FSDP ``Shard(0)`` mesh."""
    import torch.distributed as dist
    from torch.distributed.tensor import DTensor, Shard

    from contrastive_is.engine.reference_storage import CPUReferenceShard

    if (
        not isinstance(reference, (DTensor, CPUReferenceShard))
        or reference.ndim != 2
        or reference.device_mesh.ndim != 1
        or reference.placements != (Shard(0),)
        or not isinstance(scales, DTensor)
        or scales.placements != reference.placements
        or scales.device_mesh != reference.device_mesh
    ):
        raise ValueError("expert streaming requires pure FSDP Shard(0) reference/scale")

    a, b = flatten_rows(activation), flatten_rows(backprop)
    sizes = counts.tolist()
    d_out, d_in = b.shape[-1], a.shape[-1]
    if (
        tuple(reference.shape) != (len(sizes) * d_out, d_in)
        or scales.shape != reference.shape
        or sum(sizes) != a.shape[0]
        or a.shape[0] != b.shape[0]
    ):
        raise ValueError("streamed expert layout differs from factors")

    ranks = dist.get_process_group_ranks(reference.device_mesh.get_group())
    shard_rows = (reference.shape[0] + len(ranks) - 1) // len(ranks)
    local_q, local_s = reference.to_local(), scales.to_local()
    q = torch.empty((d_out, d_in), device=a.device, dtype=reference.dtype)
    s = torch.empty_like(q)
    result = torch.zeros(2, device=a.device, dtype=torch.float64)
    offset = 0
    dtype = compute_dtype(activation, backprop)
    for expert, size in enumerate(sizes):
        first, last = expert * d_out, (expert + 1) * d_out
        cursor = first
        while cursor < last:
            owner = cursor // shard_rows
            end = min(last, (owner + 1) * shard_rows)
            q_slice = q[cursor - first : end - first]
            s_slice = s[cursor - first : end - first]
            if dist.get_rank() == ranks[owner]:
                q_slice.copy_(local_q[cursor - owner * shard_rows : end - owner * shard_rows])
                s_slice.copy_(local_s[cursor - owner * shard_rows : end - owner * shard_rows])
            dist.broadcast(q_slice, src=ranks[owner], group=reference.device_mesh.get_group())
            dist.broadcast(s_slice, src=ranks[owner], group=reference.device_mesh.get_group())
            cursor = end
        if size:
            ai, bi = a[offset : offset + size].to(dtype), b[offset : offset + size].to(dtype)
            valid = row_ids[offset : offset + size] >= 0
            if not bool(valid.all()):
                ai = ai.masked_fill(~valid[:, None], 0)
                bi = bi.masked_fill(~valid[:, None], 0)
            gradient = weight_gradient(bi, ai)
            if gradient_dtype is not None:
                gradient = gradient.to(gradient_dtype).to(dtype)
            gradient.mul_(s)
            dot, norm = paired_stats(gradient, q, fused=fused_reductions)
            result[0].add_(dot[0])
            result[1].add_(norm[0])
            del ai, bi, gradient
        offset += size
    return result[:1], result[1:]
