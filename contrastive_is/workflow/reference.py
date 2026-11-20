"""Build paired contrastive reference gradients ``q_plus``, ``q_minus``, and ``q_diff``."""
from __future__ import annotations

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
import gc
import hashlib
import json
import logging
from pathlib import Path
import time
from typing import Any

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
import torch.nn as nn
from torch import Tensor
from torch.distributed.tensor import DTensor

from contrastive_is.data.jsonl import (
    PairedReferenceRecord,
    load_paired_reference_jsonl,
)
from contrastive_is.data.processor import (
    PackedBatch,
    SampleProcessor,
    collate_packed_samples,
)
from contrastive_is.data.single_pass import assert_single_pass, check_single_pass
from contrastive_is.engine.qload import SCHEMA_VERSION, replication_factor
from contrastive_is.models.loader import (
    local_tensor,
    model_fingerprint,
    strip_checkpoint_wrappers,
)
from contrastive_is.models.profile import DEFAULT_PROFILE, ModelProfile
from contrastive_is.workflow.loss import causal_lm_sample_losses, extract_logits

logger = logging.getLogger(__name__)


def _configure_fsdp_divide_factor(model: nn.Module, world_size: int) -> bool:
    from torch.distributed.fsdp import FSDPModule

    found = False
    for m in model.modules():
        if isinstance(m, FSDPModule):
            m.set_gradient_divide_factor(float(world_size))
            found = True
    return found


def _save_arm_local(
    local_grads: dict[str, Tensor],
    params: dict[str, nn.Parameter],
    arm_dir: Path,
    meta: dict[str, Any],
    *,
    has_fsdp: bool,
    device: torch.device,
) -> None:
    rank = dist.get_rank() if dist.is_initialized() else 0

    if rank == 0 or has_fsdp:
        arm_dir.mkdir(parents=True, exist_ok=True)
    if dist.is_initialized():
        dist.barrier()

    tower_norms: dict[str, float] = {}
    state: dict[str, Any] = {}

    for name, p in params.items():
        loc = local_grads[name]
        if not torch.isfinite(loc).all():
            raise ValueError(f"nonfinite reference gradient in {meta['arm']}: {name}")
        if has_fsdp and hasattr(p, "device_mesh"):
            grad_obj: Any = DTensor.from_local(
                loc.to(device),
                p.device_mesh,
                p.placements,
                shape=p.shape,
                stride=p.stride(),
                run_check=False,
            )
            mult = replication_factor(grad_obj)
        else:
            grad_obj = loc
            mult = dist.get_world_size() if dist.is_initialized() else 1
        tower = name.split(".")[0]
        sq = float(loc.detach().double().square().sum().item()) / mult
        tower_norms[tower] = tower_norms.get(tower, 0.0) + sq
        state[name] = grad_obj

    if dist.is_initialized():
        dev = (
            torch.device("cuda", torch.cuda.current_device())
            if dist.get_backend() == "nccl"
            else torch.device("cpu")
        )
        for tower in list(tower_norms):
            buf = torch.tensor(tower_norms[tower], dtype=torch.float64, device=dev)
            dist.all_reduce(buf)
            tower_norms[tower] = float(buf.item())

    if has_fsdp:
        writer = dcp.FileSystemWriter(str(arm_dir), single_file_per_rank=True)
        dcp.save(state, storage_writer=writer, no_dist=not dist.is_initialized())
    elif rank == 0:
        writer = dcp.FileSystemWriter(str(arm_dir), single_file_per_rank=True)
        dcp.save(state, storage_writer=writer, no_dist=True)

    state.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    full_meta = dict(meta, squared_norm_by_tower=tower_norms)
    if rank == 0:
        (arm_dir / "meta.json").write_text(
            json.dumps(full_meta, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    if dist.is_initialized():
        dist.barrier()


def _iter_arm_batches(
    records: list[PairedReferenceRecord],
    *,
    arm: str,
    processor: SampleProcessor,
    rank: int,
    world_size: int,
    num_workers: int,
):
    rounds = (len(records) + world_size - 1) // world_size

    def _prepare_one(
        round_id: int,
    ) -> tuple[int, bool, PairedReferenceRecord, PackedBatch]:
        idx = round_id * world_size + rank
        active = idx < len(records)
        rec = records[idx if active else (rank % len(records))]
        payload = rec.positive if arm == "plus" else rec.negative
        tok = processor(rec.sample_id, payload, modality=rec.modality)
        batch = collate_packed_samples([tok], build_4d_mask=False)
        return round_id, active, rec, batch

    if num_workers <= 0 or rounds <= 2:
        for r in range(rounds):
            yield _prepare_one(r)
        return

    window = max(2, num_workers * 2)
    with ThreadPoolExecutor(max_workers=num_workers) as pool:
        pending: deque[
            Future[tuple[int, bool, PairedReferenceRecord, PackedBatch]]
        ] = deque()
        next_submit = 0
        while next_submit < min(rounds, window):
            pending.append(pool.submit(_prepare_one, next_submit))
            next_submit += 1
        while pending:
            item = pending.popleft().result()
            if next_submit < rounds:
                pending.append(pool.submit(_prepare_one, next_submit))
                next_submit += 1
            yield item


def _accumulate_arm(
    model: nn.Module,
    params: dict[str, nn.Parameter],
    records: list[PairedReferenceRecord],
    *,
    arm: str,
    processor: SampleProcessor,
    sample_reduction: str,
    device: torch.device,
    rank: int,
    world_size: int,
    has_fsdp: bool,
    num_workers: int,
    log_every: int,
) -> tuple[dict[str, Tensor], list[str]]:
    model.zero_grad(set_to_none=True)
    # Always accumulate float32 reference sums in CPU memory when running on CUDA so
    # plus/minus arms never occupy GPU HBM across large 7B-30B+ checkpoints.
    cpu_accum = device.type == "cuda"
    post_hook_stream = (not has_fsdp) and cpu_accum
    accum: dict[str, Tensor] = {
        name: (
            torch.zeros(
                tuple(local_tensor(p).shape), dtype=torch.float32, device="cpu"
            )
            if cpu_accum
            else torch.zeros_like(local_tensor(p), dtype=torch.float32)
        )
        for name, p in params.items()
    }

    rounds = (len(records) + world_size - 1) // world_size
    consumed_local: list[str] = []
    t_start = time.perf_counter()
    active_flag = [True]
    post_hooks: list[Any] = []

    if post_hook_stream:
        for name, p in params.items():

            def _make_hook(pname: str):
                def _on_post_grad(param: Tensor) -> None:
                    if param.grad is not None:
                        if active_flag[0]:
                            accum[pname].add_(
                                param.grad.detach().to(
                                    device="cpu", dtype=torch.float32
                                )
                            )
                        param.grad = None

                return _on_post_grad

            post_hooks.append(
                p.register_post_accumulate_grad_hook(_make_hook(name))
            )

    try:
        for round_id, active, rec, cpu_batch in _iter_arm_batches(
            records,
            arm=arm,
            processor=processor,
            rank=rank,
            world_size=world_size,
            num_workers=num_workers,
        ):
            active_flag[0] = active
            batch = cpu_batch.to(device)
            model.zero_grad(set_to_none=True)
            logits = extract_logits(
                model(**batch.model_kwargs(use_4d_causal_mask=False))
            )
            loss = causal_lm_sample_losses(
                logits,
                batch.labels,
                batch.boundaries,
                sample_reduction=sample_reduction,
            )[0]
            del logits
            if not active:
                loss = loss * 0.0
            else:
                consumed_local.append(rec.sample_id)

            loss.backward()
            if active and not torch.isfinite(loss):
                raise ValueError(
                    f"nonfinite reference loss on {rec.sample_id} ({arm})"
                )

            if not post_hook_stream:
                for name, p in params.items():
                    if p.grad is not None:
                        g_loc = local_tensor(p.grad).detach()
                        if cpu_accum:
                            accum[name].add_(
                                g_loc.to(device="cpu", dtype=torch.float32)
                            )
                        else:
                            accum[name].add_(g_loc.float())
                        p.grad = None

            step_num = round_id + 1
            if (
                rank == 0
                and log_every > 0
                and (step_num % log_every == 0 or step_num == rounds)
            ):
                elapsed = max(time.perf_counter() - t_start, 1e-6)
                done = min(step_num * world_size, len(records))
                rate = done / elapsed
                eta = max(0.0, (len(records) - done) / max(rate, 1e-6))
                logger.info(
                    "[reference:%s] round %d/%d (%d/%d pairs) | %.2f pairs/s | ETA %.1fs",
                    arm,
                    step_num,
                    rounds,
                    done,
                    len(records),
                    rate,
                    eta,
                )
    finally:
        for h in post_hooks:
            h.remove()
        model.zero_grad(set_to_none=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if dist.is_initialized():
        gathered_ids: list[list[str]] = [[] for _ in range(world_size)]
        dist.all_gather_object(gathered_ids, consumed_local)
        consumed_all = [sid for sub in gathered_ids for sid in sub]
    else:
        consumed_all = consumed_local

    n_samples = len(records)
    if has_fsdp:
        scale = float(world_size) / float(n_samples)
    else:
        if dist.is_initialized() and world_size > 1:
            use_cuda_reduce = dist.get_backend() == "nccl"
            for t in accum.values():
                if use_cuda_reduce and t.device.type == "cpu":
                    buf = t.to(device)
                    dist.all_reduce(buf, op=dist.ReduceOp.SUM)
                    t.copy_(buf.cpu())
                    del buf
                else:
                    dist.all_reduce(t, op=dist.ReduceOp.SUM)
        scale = 1.0 / float(n_samples)

    for t in accum.values():
        t.mul_(scale)
    return accum, consumed_all


def build_contrastive_reference(
    model: nn.Module,
    pairs: str | Path | list[str | Path] | list[PairedReferenceRecord],
    out_dir: str | Path,
    *,
    processor: SampleProcessor | None = None,
    checkpoint_id: str = "checkpoint",
    processor_mode: str = "default",
    profile: ModelProfile = DEFAULT_PROFILE,
    sample_reduction: str = "mean",
    reference_stratum: str | None = None,
    max_pairs: int | None = None,
    num_workers: int = 4,
    log_every: int = 100,
) -> dict[str, Any]:
    """Compute ``q_plus``, ``q_minus``, and ``q_diff = q_plus - q_minus`` and save via DCP."""
    if (
        isinstance(pairs, list)
        and pairs
        and isinstance(pairs[0], PairedReferenceRecord)
    ):
        records: list[PairedReferenceRecord] = (
            list(pairs[:max_pairs]) if max_pairs is not None else list(pairs)  # type: ignore[arg-type]
        )
    else:
        records = load_paired_reference_jsonl(pairs, max_records=max_pairs)  # type: ignore[arg-type]

    proc = processor or SampleProcessor(None)
    q_root = Path(out_dir)
    rank = dist.get_rank() if dist.is_initialized() else 0
    world_size = dist.get_world_size() if dist.is_initialized() else 1

    if q_root.exists() and any(q_root.iterdir()):
        raise FileExistsError(f"reference output directory already non-empty: {q_root}")

    first_param = next(model.parameters())
    first_local = local_tensor(first_param)
    device = (
        torch.device("cuda", torch.cuda.current_device())
        if first_local.is_cuda
        else first_local.device
    )
    param_dtype = str(first_param.dtype).replace("torch.", "")
    has_fsdp = _configure_fsdp_divide_factor(model, world_size)

    params = {
        strip_checkpoint_wrappers(n): p
        for n, p in model.named_parameters()
        if p.requires_grad and profile.in_scoring_scope(strip_checkpoint_wrappers(n))
    }
    if not params:
        raise ValueError("no trainable in-scope parameters found on model")

    eff_workers = num_workers if len(records) >= 16 else 0
    theta_before = model_fingerprint(model)
    expected_ids = [r.sample_id for r in records]
    ids_sha = hashlib.sha256(
        json.dumps(expected_ids, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    manifest_sha = hashlib.sha256(
        json.dumps([r.row_sha256 for r in records], separators=(",", ":")).encode(
            "utf-8"
        )
    ).hexdigest()

    scale_recorded = (
        float(world_size) / len(records) if has_fsdp else 1.0 / len(records)
    )
    common_meta: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "scale": scale_recorded,
        "checkpoint_id": str(checkpoint_id),
        "param_dtype": param_dtype,
        "processor_mode": processor_mode,
        "theta_pinned": True,
        "theta_sha256": theta_before,
        "n_samples": len(records),
        "n_unique_ids": len(expected_ids),
        "sample_ids_sha256": ids_sha,
        "reference_manifest_sha256": manifest_sha,
        "world_size": world_size,
        "scope": profile.name,
        "objective": f"causal_lm_{sample_reduction}",
        "preconditioned": False,
        "reference_stratum": reference_stratum,
        "acceptance": "complete",
    }

    plus_local, plus_ids = _accumulate_arm(
        model,
        params,
        records,
        arm="plus",
        processor=proc,
        sample_reduction=sample_reduction,
        device=device,
        rank=rank,
        world_size=world_size,
        has_fsdp=has_fsdp,
        num_workers=eff_workers,
        log_every=log_every,
    )
    pass_plus = check_single_pass(plus_ids, expected_ids=expected_ids)
    assert_single_pass(pass_plus)
    theta_mid = model_fingerprint(model)
    if theta_mid != theta_before:
        raise RuntimeError(
            "model persistent state changed during positive reference pass"
        )
    _save_arm_local(
        plus_local,
        params,
        q_root / "q_plus",
        dict(common_meta, arm="plus"),
        has_fsdp=has_fsdp,
        device=device,
    )

    minus_local, minus_ids = _accumulate_arm(
        model,
        params,
        records,
        arm="minus",
        processor=proc,
        sample_reduction=sample_reduction,
        device=device,
        rank=rank,
        world_size=world_size,
        has_fsdp=has_fsdp,
        num_workers=eff_workers,
        log_every=log_every,
    )
    pass_minus = check_single_pass(minus_ids, expected_ids=expected_ids)
    assert_single_pass(pass_minus)
    theta_after = model_fingerprint(model)
    if theta_after != theta_before:
        raise RuntimeError(
            "model persistent state changed during negative reference pass"
        )
    _save_arm_local(
        minus_local,
        params,
        q_root / "q_minus",
        dict(common_meta, arm="minus"),
        has_fsdp=has_fsdp,
        device=device,
    )

    diff_local: dict[str, Tensor] = {
        name: plus_local[name] - minus_local[name] for name in params
    }
    plus_local.clear()
    minus_local.clear()
    gc.collect()

    _save_arm_local(
        diff_local,
        params,
        q_root / "q_diff",
        dict(common_meta, arm="diff"),
        has_fsdp=has_fsdp,
        device=device,
    )
    diff_local.clear()
    gc.collect()

    diff_meta = json.loads(
        (q_root / "q_diff" / "meta.json").read_text(encoding="utf-8")
    )
    if sum(diff_meta["squared_norm_by_tower"].values()) <= 0.0:
        raise ValueError("contrastive reference q_diff is identically zero")

    return {
        "q_dir": str(q_root),
        "n_samples": len(records),
        "checkpoint_id": str(checkpoint_id),
        "theta_sha256": theta_before,
        "q_diff_norm_sq_by_tower": diff_meta["squared_norm_by_tower"],
    }
