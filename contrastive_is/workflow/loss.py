"""Shifted causal language-modeling loss with exact packed-document isolation."""
from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor


def causal_lm_sample_losses(
    logits: Tensor,
    labels: Tensor,
    boundaries: Sequence[int],
    *,
    sample_reduction: str = "mean",
) -> list[Tensor]:
    """Compute per-sample shifted cross-entropy losses over ``boundaries``.

    For each sample ``i`` occupying token slice ``[start, end)``, predicts
    ``labels[start + 1 : end]`` from ``logits[start : end - 1]`` (ignoring ``-100``).
    Slices supervised rows before float32 upcasting so long multimodal prompts do
    not materialize multi-gigabyte float32 logit buffers on ``-100`` tokens.
    """
    if sample_reduction not in ("mean", "sum"):
        raise ValueError(
            f"sample_reduction must be 'mean' or 'sum', got {sample_reduction!r}"
        )
    flat_logits = logits.reshape(-1, logits.shape[-1])
    flat_labels = labels.reshape(-1)
    if (
        flat_logits.shape[0] != boundaries[-1]
        or flat_labels.shape[0] != boundaries[-1]
    ):
        raise ValueError(
            f"logits/labels row count {flat_logits.shape[0]} != boundaries[-1]={boundaries[-1]}"
        )

    losses: list[Tensor] = []
    for start, end in zip(boundaries, boundaries[1:]):
        if end - start < 2:
            raise ValueError(
                f"sample span [{start}, {end}) must have at least 2 tokens"
            )
        raw_seg = flat_logits[start : end - 1]
        seg_labels = flat_labels[start + 1 : end]
        sup_mask = seg_labels != -100
        if not bool(sup_mask.any()):
            losses.append(raw_seg[:1].sum() * 0.0)
            continue
        sup_logits = raw_seg[sup_mask]
        if logits.dtype != torch.float64:
            sup_logits = sup_logits.float()
        loss_i = F.cross_entropy(
            sup_logits,
            seg_labels[sup_mask],
            reduction=sample_reduction,
        )
        losses.append(loss_i)
    return losses


def extract_logits(model_output: object) -> Tensor:
    """Extract ``logits`` tensor from a HuggingFace ``ModelOutput``, tuple, or tensor."""
    if isinstance(model_output, Tensor):
        return model_output
    logits = getattr(model_output, "logits", None)
    if isinstance(logits, Tensor):
        return logits
    if (
        isinstance(model_output, (tuple, list))
        and len(model_output) > 0
        and isinstance(model_output[0], Tensor)
    ):
        return model_output[0]
    raise TypeError(
        f"could not extract logits Tensor from {type(model_output).__name__}"
    )
