"""Bounded, rank-consistent caching of immutable small DTensor reference shards."""
from __future__ import annotations

from typing import Any

from torch import Tensor
from torch.distributed.tensor import DTensor


class SmallReferenceCache:
    """Cache all-gathered small DTensors deterministically across all ranks."""

    def __init__(
        self,
        references: dict[str, Any],
        *,
        max_elements: int = 1 << 20,
        budget_bytes: int = 512 << 20,
    ) -> None:
        self.eligible: set[int] = set()
        self.reserved_bytes = 0
        self.values: dict[int, Tensor] = {}
        self.hits = 0
        self.misses = 0

        candidates = [
            (tensor.numel(), name, tensor)
            for name, tensor in references.items()
            if isinstance(tensor, DTensor) and tensor.numel() <= max_elements
        ]
        for _, _, tensor in sorted(candidates, key=lambda row: (row[0], row[1])):
            size = tensor.numel() * tensor.element_size()
            if (
                self.reserved_bytes + size <= budget_bytes
                and id(tensor) not in self.eligible
            ):
                self.eligible.add(id(tensor))
                self.reserved_bytes += size

        for _, tensor in sorted(references.items()):
            if id(tensor) in self.eligible and id(tensor) not in self.values:
                self.values[id(tensor)] = tensor.full_tensor()
                self.misses += 1

    def full(self, tensor: Any) -> Tensor:
        if not isinstance(tensor, DTensor):
            return tensor
        identity = id(tensor)
        if identity not in self.eligible:
            return tensor.full_tensor()
        self.hits += 1
        return self.values[identity]

    def receipt(self) -> dict[str, int]:
        return {
            "eligible_tensors": len(self.eligible),
            "reserved_bytes": self.reserved_bytes,
            "cached_tensors": len(self.values),
            "hits": self.hits,
            "misses": self.misses,
        }
