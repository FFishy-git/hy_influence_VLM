"""Standalone PyTorch reference modules and MoE routing adapters for Ghost scoring.

Provides pure-PyTorch implementations of specialized transformer building blocks
supported by :class:`~contrastive_is.engine.collector.InfluenceCollector`:

- :func:`eager_token_permute` & :class:`MoEDispatcher`: expert-grouped token
  permutation with optional alignment padding.
- :class:`GroupedLinear`: stacked expert weight ``(E * out, in)`` projection.
- :class:`ChunkWiseLinear`: memory-bounded chunked LM head with Ghost chunk observer.
- :class:`RMSNorm` & :class:`MoeRMSNormGated`: standard and SiLU-gated RMSNorm.
- :class:`GatedDeltaNetBlock`: linear-attention recurrent block with ``A_log`` /
  ``dt_bias`` small parameters and functional depthwise ``Conv1d``.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


def eager_token_permute(
    hidden_states: Tensor,
    topk_ids: Tensor,
    num_experts: int,
    *,
    per_expert_pad_multiple_of: int = 1,
) -> tuple[Tensor, Tensor, Tensor]:
    """Permute ``(T, D)`` tokens into expert-contiguous order.

    Args:
        hidden_states: Input activations of shape ``(num_tokens, hidden_dim)``.
        topk_ids: Selected expert indices of shape ``(num_tokens, topk)``.
        num_experts: Total number of routed experts ``E``.
        per_expert_pad_multiple_of: Pad each non-empty expert segment to a
            multiple of this row count, marking padded entries in ``row_ids_map``
            with ``-1``.

    Returns:
        ``(permuted_hidden, row_ids_map, tokens_per_expert)`` where
        ``row_ids_map`` indexes the expanded ``num_tokens * topk`` space
        (``token_idx = row_ids_map[r] // topk``) and ``-1`` denotes padding.
    """
    if hidden_states.ndim != 2 or topk_ids.ndim != 2:
        raise ValueError("hidden_states and topk_ids must be 2-D tensors")
    if hidden_states.shape[0] != topk_ids.shape[0]:
        raise ValueError("hidden_states and topk_ids must have the same token count")
    if per_expert_pad_multiple_of < 1:
        raise ValueError("per_expert_pad_multiple_of must be >= 1")

    topk = topk_ids.shape[1]
    flat_experts = topk_ids.reshape(-1)
    hidden_parts: list[Tensor] = []
    row_id_parts: list[Tensor] = []
    counts: list[int] = []

    for expert in range(num_experts):
        pos = torch.nonzero(flat_experts == expert, as_tuple=True)[0]
        count = int(pos.numel())
        if count == 0:
            counts.append(0)
            continue
        tokens = pos // topk
        h_e = hidden_states[tokens]
        pad = (-count) % per_expert_pad_multiple_of
        if pad > 0:
            h_e = F.pad(h_e, (0, 0, 0, pad))
            pos = F.pad(pos, (0, pad), value=-1)
            count += pad
        hidden_parts.append(h_e)
        row_id_parts.append(pos)
        counts.append(count)

    if hidden_parts:
        permuted = torch.cat(hidden_parts, dim=0)
        row_ids_map = torch.cat(row_id_parts, dim=0)
    else:
        permuted = hidden_states.new_empty((0, hidden_states.shape[1]))
        row_ids_map = topk_ids.new_empty((0,), dtype=torch.long)
    tokens_per_expert = torch.tensor(counts, dtype=torch.long, device=hidden_states.device)
    return permuted, row_ids_map, tokens_per_expert


class MoEDispatcher:
    """Dispatcher emitting expert-sorted activations, ``row_ids_map``, and counts."""

    def __init__(self, num_experts: int, *, pad_multiple_of: int = 1) -> None:
        self.num_experts = num_experts
        self.pad_multiple_of = pad_multiple_of

    def dispatch_postprocess(self, *, pre_dispatched: dict[str, Tensor]) -> dict[str, Tensor]:
        hidden = pre_dispatched["hidden_states"]
        topk_ids = pre_dispatched["topk_ids"]
        permuted, row_ids_map, counts = eager_token_permute(
            hidden,
            topk_ids,
            self.num_experts,
            per_expert_pad_multiple_of=self.pad_multiple_of,
        )
        return {
            "hidden_states": permuted,
            "row_ids_map": row_ids_map,
            "tokens_per_expert": counts,
        }


class GroupedLinear(nn.Module):
    """Fused expert linear layer storing stacked weights ``(E * out_features, in_features)``."""

    def __init__(
        self,
        num_experts: int,
        in_features: int,
        out_features: int,
        *,
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(
            torch.empty(
                (num_experts * out_features, in_features),
                dtype=dtype,
                device=device,
            )
        )
        nn.init.kaiming_uniform_(self.weight, a=5**0.5)

    def forward(self, x: Tensor, tokens_per_expert: Tensor) -> Tensor:
        counts = tokens_per_expert.reshape(-1).tolist()
        if sum(counts) != x.shape[0]:
            raise ValueError(
                f"tokens_per_expert sums to {sum(counts)} != {x.shape[0]} input rows"
            )
        weights = self.weight.view(self.num_experts, self.out_features, self.in_features)
        if x.shape[0] == 0:
            return x.new_empty((0, self.out_features))
        parts = []
        offset = 0
        for e, n in enumerate(counts):
            if n > 0:
                parts.append(F.linear(x[offset : offset + n], weights[e]))
                offset += n
        return torch.cat(parts, dim=0)


class ChunkWiseLinear(nn.Module):
    """Chunked LM head projection that avoids materializing full-sequence logits at once.

    Exposes ``_ghost_chunk_observer`` for :class:`InfluenceCollector` to observe
    each ``(owner, hs_chunk, grad_logits, chunk_start, chunk_end)`` chunk during
    backward without retaining ``(T, vocab_size)`` tensors across chunks.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        chunk_size: int = 512,
        bias: bool = False,
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        if chunk_size < 1:
            raise ValueError("chunk_size must be positive")
        self.in_features = in_features
        self.out_features = out_features
        self.chunk_size = chunk_size
        self.weight = nn.Parameter(
            torch.empty((out_features, in_features), dtype=dtype, device=device)
        )
        self.bias = (
            nn.Parameter(torch.zeros(out_features, dtype=dtype, device=device))
            if bias
            else None
        )
        nn.init.normal_(self.weight, mean=0.0, std=0.02)
        self._ghost_chunk_observer: Callable[..., None] | None = None
        self._ghost_sample_boundaries: list[int] | None = None

    def _chunk_ranges(self, total_rows: int) -> list[tuple[int, int]]:
        boundaries = self._ghost_sample_boundaries
        if not boundaries:
            return [
                (s, min(s + self.chunk_size, total_rows))
                for s in range(0, total_rows, self.chunk_size)
            ]
        # Respect sample boundaries when chunking so cross-chunk norm terms never split a sample.
        ranges: list[tuple[int, int]] = []
        cur_start = 0
        for b in boundaries[1:]:
            if b - cur_start > self.chunk_size and cur_start < b:
                if cur_start < ranges[-1][1] if ranges else False:
                    pass
            if b - cur_start >= self.chunk_size:
                ranges.append((cur_start, b))
                cur_start = b
        if cur_start < total_rows:
            ranges.append((cur_start, total_rows))
        return ranges or [(0, total_rows)]

    def forward(self, hidden_states: Tensor) -> Tensor:
        lead_shape = hidden_states.shape[:-1]
        flat = hidden_states.reshape(-1, hidden_states.shape[-1])
        observer = self._ghost_chunk_observer
        pieces: list[Tensor] = []
        for start, end in self._chunk_ranges(flat.shape[0]):
            hs_chunk = flat[start:end]
            logits_chunk = F.linear(hs_chunk, self.weight, self.bias)
            if observer is not None and torch.is_grad_enabled() and logits_chunk.requires_grad:
                captured = hs_chunk.detach()

                def _hook(
                    grad: Tensor,
                    *,
                    _hs: Tensor = captured,
                    _s: int = start,
                    _e: int = end,
                    _obs: Callable[..., Any] = observer,
                ) -> None:
                    _obs(self, _hs, grad.detach(), _s, _e)

                logits_chunk.register_hook(_hook)
            pieces.append(logits_chunk)
        out = torch.cat(pieces, dim=0)
        return out.reshape(*lead_shape, self.out_features)


class RMSNorm(nn.Module):
    """Standard Root Mean Square Layer Normalization."""

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
        *,
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.variance_epsilon = eps
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=dtype, device=device))

    def forward(self, x: Tensor) -> Tensor:
        orig_dtype = x.dtype
        xf = x.float() if orig_dtype in (torch.float16, torch.bfloat16) else x
        normed = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + self.variance_epsilon)
        return (normed * self.weight).to(orig_dtype)


class MoeRMSNormGated(nn.Module):
    """SiLU-gated RMSNorm ``weight * norm(x) * silu(gate)`` used in GatedDeltaNet layers."""

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
        *,
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.variance_epsilon = eps
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=dtype, device=device))

    def forward(self, x: Tensor, gate: Tensor) -> Tensor:
        orig_dtype = x.dtype
        compute_dt = (
            torch.float32
            if orig_dtype in (torch.float16, torch.bfloat16)
            else orig_dtype
        )
        xf = x.to(compute_dt)
        gf = gate.to(compute_dt)
        normed = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + self.variance_epsilon)
        return (self.weight.to(compute_dt) * normed * F.silu(gf)).to(orig_dtype)


class GatedDeltaNet(nn.Module):
    """Reference GatedDeltaNet module with direct ``A_log`` / ``dt_bias`` parameters."""

    def __init__(
        self,
        hidden_size: int,
        kernel_size: int = 3,
        *,
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.register_parameter(
            "A_log", nn.Parameter(torch.randn(hidden_size, dtype=dtype, device=device) * 0.1)
        )
        self.dt_bias = nn.Parameter(torch.zeros(hidden_size, dtype=dtype, device=device))
        self.conv1d = nn.Conv1d(
            hidden_size,
            hidden_size,
            kernel_size,
            padding=kernel_size // 2,
            groups=hidden_size,
            dtype=dtype,
            device=device,
        )

    def forward(self, x: Tensor) -> Tensor:
        flat = x.reshape(-1, x.shape[-1])
        # Functional conv1d mirrors production GatedDeltaNet kernels where conv1d.forward is bypassed.
        conv_out = F.conv1d(
            flat.T.unsqueeze(0),
            self.conv1d.weight,
            self.conv1d.bias,
            padding=self.conv1d.padding,
            groups=self.conv1d.groups,
        )[0].T
        decay = -self.A_log.exp() * F.softplus(conv_out + self.dt_bias)
        return (conv_out * decay.sigmoid()).reshape_as(x)
