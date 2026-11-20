"""CPU and zero-copy mmap residency wrappers for reference tensors."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from torch import Tensor
from torch.distributed.tensor import DTensor, Shard


class CPUReferenceShard:
    """Keep a verified pure-FSDP ``Shard(0)`` tensor on CPU and materialize on demand."""

    def __init__(self, value: DTensor) -> None:
        if (
            not isinstance(value, DTensor)
            or value.device_mesh.ndim != 1
            or value.placements != (Shard(0),)
        ):
            raise ValueError("CPU q residency requires a pure FSDP Shard(0) tensor")
        self.device_mesh = value.device_mesh
        self.placements = value.placements
        self.shape = value.shape
        self.ndim = value.ndim
        self.dtype = value.dtype
        self.replication = 1
        self._stride = value.stride()
        self._local = value.to_local().detach().cpu()

    @property
    def device(self) -> torch.device:
        return self._local.device

    def to_local(self) -> Tensor:
        return self._local

    def full_tensor(self) -> Tensor:
        dev = (
            torch.device("cuda", torch.cuda.current_device())
            if self.device_mesh.device_type == "cuda"
            else torch.device(self.device_mesh.device_type)
        )
        local = self._local.to(dev)
        return DTensor.from_local(
            local,
            self.device_mesh,
            self.placements,
            shape=self.shape,
            stride=self._stride,
            run_check=False,
        ).full_tensor()


class CPUPlainReferenceTensor:
    """Keep a replicated plain reference tensor on CPU and stream per-layer to device."""

    def __init__(
        self, value: Tensor, *, target_device: torch.device | None = None
    ) -> None:
        self._target_device = target_device or value.device
        self._local = value.detach().cpu()
        self.shape = self._local.shape
        self.ndim = self._local.ndim
        self.dtype = self._local.dtype
        self.replication = dist.get_world_size() if dist.is_initialized() else 1

    @property
    def device(self) -> torch.device:
        return self._local.device

    def to_local(self) -> Tensor:
        return self._local

    def full_tensor(self) -> Tensor:
        if self._target_device.type == "cuda":
            return self._local.to(self._target_device)
        return self._local


def offload_q(
    q: dict[str, Any], *, target_device: torch.device | None = None
) -> dict[str, Any]:
    """Move all reference tensors in ``q`` onto CPU for per-layer streaming."""
    for name in list(q):
        if name == "_meta":
            continue
        val = q[name]
        if isinstance(val, DTensor):
            q[name] = CPUReferenceShard(val)
        elif isinstance(val, Tensor):
            q[name] = CPUPlainReferenceTensor(
                val, target_device=target_device or val.device
            )
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return q


def consolidate_fsdp_q_to_mmap(
    q: dict[str, Any],
    mmap_path: str | Path,
    *,
    target_device: torch.device,
) -> dict[str, Any]:
    """Consolidate FSDP ``DTensor`` reference shards into a zero-copy ``safetensors`` mmap.

    All ranks gather each parameter in deterministic sorted order once at startup;
    rank 0 writes a single ``safetensors`` file, and all ranks re-open it via OS
    page-cache ``mmap``. Subsequent ``full_tensor()`` lookups inside data-dependent
    MoE experts are purely rank-local and never invoke NCCL collectives.
    """
    from safetensors import safe_open
    from safetensors.torch import save_file

    rank = dist.get_rank() if dist.is_initialized() else 0
    path = Path(mmap_path)
    if rank == 0:
        path.parent.mkdir(parents=True, exist_ok=True)

    names = sorted(k for k in q if k != "_meta")
    rank0_dict: dict[str, Tensor] = {}
    for name in names:
        val = q[name]
        full_cpu = (
            val.full_tensor().detach().cpu().contiguous()
            if hasattr(val, "full_tensor")
            else val.detach().cpu().contiguous()
        )
        if rank == 0:
            rank0_dict[name] = full_cpu
        else:
            del full_cpu
        q[name] = None

    if rank == 0:
        save_file(rank0_dict, str(path))
        rank0_dict.clear()
    if dist.is_initialized():
        dist.barrier()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    handle = safe_open(str(path), framework="pt", device="cpu")
    out: dict[str, Any] = {}
    if "_meta" in q:
        out["_meta"] = q["_meta"]
    for name in names:
        mmap_tensor = handle.get_tensor(name)
        out[name] = CPUPlainReferenceTensor(
            mmap_tensor, target_device=target_device
        )
    out["_mmap_handle"] = handle
    return out
