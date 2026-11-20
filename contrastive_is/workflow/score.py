"""Candidate influence scoring with Ghost collector, oracle gate, and single-pass audit."""
from __future__ import annotations

from collections import deque
from collections.abc import Iterator, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import time
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
from torch import Tensor

from contrastive_is.data.jsonl import CandidateRecord, load_candidate_jsonl
from contrastive_is.data.processor import (
    PackedBatch,
    SampleProcessor,
    collate_packed_samples,
    pack_samples,
)
from contrastive_is.data.single_pass import assert_single_pass, check_single_pass
from contrastive_is.engine.collector import InfluenceCollector
from contrastive_is.engine.dcp import load_adamw_scales
from contrastive_is.engine.discard_gradients import scoped_discard_reduced_gradients
from contrastive_is.engine.qload import load_q
from contrastive_is.engine.reference_storage import (
    CPUPlainReferenceTensor,
    consolidate_fsdp_q_to_mmap,
    offload_q,
)
from contrastive_is.models.loader import (
    local_tensor,
    model_fingerprint,
    strip_checkpoint_wrappers,
)
from contrastive_is.models.profile import DEFAULT_PROFILE, ModelProfile
from contrastive_is.oracle.definition import max_relative_error
from contrastive_is.workflow.loss import causal_lm_sample_losses, extract_logits

logger = logging.getLogger(__name__)


def _score_errors(
    got_dot: Tensor,
    got_gamma_sq: Tensor,
    got_cosine: Tensor,
    exp_dot: Tensor,
    exp_gamma_sq: Tensor,
    *,
    q_norm: float,
    low_precision: bool,
) -> dict[str, float]:
    denom = exp_gamma_sq.sqrt() * q_norm
    exp_cos = torch.where(denom > 0.0, exp_dot / denom, torch.zeros_like(exp_dot))
    rel_norm = max_relative_error(got_gamma_sq.cpu(), exp_gamma_sq)
    if low_precision:
        dot_denom = torch.maximum(exp_dot.abs(), denom).clamp_min(
            torch.finfo(torch.float64).tiny
        )
        err_dot = float(((got_dot.cpu().double() - exp_dot).abs() / dot_denom).max())
        err_cos = float((got_cosine.cpu().double() - exp_cos).abs().max())
    else:
        err_dot = max_relative_error(got_dot.cpu(), exp_dot)
        err_cos = max_relative_error(got_cosine.cpu(), exp_cos)
    return {"dot": err_dot, "gamma_sq": rel_norm, "cosine": err_cos}


def _oracle_verify_pack(
    model: nn.Module,
    params: dict[str, nn.Parameter],
    batch: PackedBatch,
    loaded_q: Mapping[str, Any],
    precond_tensors: Mapping[str, Any] | None,
    *,
    q_norm: float,
    got_dot: Tensor,
    got_gamma_sq: Tensor,
    got_cosine: Tensor,
    sample_reduction: str,
    rtol: float,
) -> dict[str, float]:
    """Verify Ghost statistics on ``batch`` against independent per-sample autograd."""
    n_samples = batch.num_samples
    exp_dot = torch.zeros(n_samples, dtype=torch.float64)
    exp_gamma_sq = torch.zeros(n_samples, dtype=torch.float64)

    for sample_idx in range(n_samples):
        dot_acc = [0.0]
        norm_acc = [0.0]
        handles: list[Any] = []
        for pname, param in params.items():
            if pname not in loaded_q:
                continue

            def _make_hook(name: str):
                def _on_grad(p: Tensor) -> None:
                    if p.grad is None:
                        return
                    g = p.grad.detach().to(torch.float64)
                    q_ref = local_tensor(loaded_q[name]).to(
                        device=g.device, dtype=torch.float64
                    )
                    if precond_tensors is not None and name in precond_tensors:
                        sc = local_tensor(precond_tensors[name]).to(
                            device=g.device, dtype=torch.float64
                        )
                        g = g * sc
                    dot_acc[0] += float((g * q_ref).sum().item())
                    norm_acc[0] += float(g.square().sum().item())
                    p.grad = None

                return _on_grad

            handles.append(
                param.register_post_accumulate_grad_hook(_make_hook(pname))
            )

        try:
            model.zero_grad(set_to_none=True)
            start, end = batch.boundaries[sample_idx], batch.boundaries[sample_idx + 1]
            sub_ids = batch.input_ids[:, start:end]
            sub_labels = batch.labels[:, start:end]
            kwargs: dict[str, Any] = {"input_ids": sub_ids}
            if n_samples == 1:
                kwargs.update(batch.extra_inputs)
            logits = extract_logits(model(**kwargs))
            loss = causal_lm_sample_losses(
                logits,
                sub_labels,
                [0, end - start],
                sample_reduction=sample_reduction,
            )[0]
            del logits
            loss.backward()
        finally:
            for h in handles:
                h.remove()
            model.zero_grad(set_to_none=True)

        exp_dot[sample_idx] = dot_acc[0]
        exp_gamma_sq[sample_idx] = norm_acc[0]

    first_dtype = next(iter(params.values())).dtype
    errors = _score_errors(
        got_dot,
        got_gamma_sq,
        got_cosine,
        exp_dot,
        exp_gamma_sq,
        q_norm=q_norm,
        low_precision=first_dtype in (torch.bfloat16, torch.float16),
    )
    if max(errors.values()) > rtol:
        raise RuntimeError(
            f"Ghost collector failed oracle gate on {batch.sample_ids} "
            f"(rtol={rtol}): {errors}"
        )
    return errors


def _fsdp_lockstep_oracle_check(
    model: nn.Module,
    params: dict[str, nn.Parameter],
    collector: InfluenceCollector,
    loaded_q: Mapping[str, Any],
    resolved_precond: Mapping[str, Any] | None,
    pack: PackedBatch,
    *,
    device: torch.device,
    sample_reduction: str,
    rtol: float,
) -> dict[str, float]:
    """Run one identical single-sample batch across all FSDP2 ranks and compare Ghost vs reduced p.grad."""
    model.zero_grad(set_to_none=True)
    with collector.collect(
        sample_id=",".join(pack.sample_ids), boundaries=pack.boundaries
    ) as stats:
        logits = extract_logits(model(**pack.model_kwargs(use_4d_causal_mask=True)))
        sample_losses = causal_lm_sample_losses(
            logits,
            pack.labels,
            pack.boundaries,
            sample_reduction=sample_reduction,
        )
        del logits
        total_loss = torch.stack(sample_losses).sum()
        del sample_losses
        total_loss.backward()

    got_dot = stats.dot_tensor()
    got_gam = stats.gamma_sq_tensor()
    got_cos = stats.cosine_tensor(collector.q_norm)

    # Because every rank ran the identical sample with divide_factor=world_size,
    # each rank's p.grad DTensor shard holds exact 1.0 * true_grad_shard!
    from torch.distributed.tensor import distribute_tensor

    local_dot = 0.0
    local_gam = 0.0
    for pname, p in params.items():
        if p.grad is None or pname not in loaded_q:
            continue
        g_loc = local_tensor(p.grad).detach().to(torch.float64)
        q_full = local_tensor(loaded_q[pname]).to(
            device=g_loc.device, dtype=torch.float64
        )
        if hasattr(p.grad, "device_mesh") and hasattr(p.grad, "placements"):
            q_loc = distribute_tensor(
                q_full, p.grad.device_mesh, p.grad.placements
            ).to_local()
        else:
            q_loc = q_full
        if resolved_precond is not None and pname in resolved_precond:
            sc_loc = local_tensor(resolved_precond[pname]).to(
                device=g_loc.device, dtype=torch.float64
            )
            g_loc = g_loc * sc_loc
        local_dot += float((g_loc * q_loc).sum().item())
        local_gam += float(g_loc.square().sum().item())
        p.grad = None

    buf = torch.tensor([local_dot, local_gam], dtype=torch.float64, device=device)
    if dist.is_initialized():
        dist.all_reduce(buf, op=dist.ReduceOp.SUM)
    exp_dot = buf[0:1].cpu()
    exp_gam = buf[1:2].cpu()

    first_dtype = next(iter(params.values())).dtype
    errors = _score_errors(
        got_dot,
        got_gam,
        got_cos,
        exp_dot,
        exp_gam,
        q_norm=collector.q_norm,
        low_precision=first_dtype in (torch.bfloat16, torch.float16),
    )
    model.zero_grad(set_to_none=True)
    if max(errors.values()) > rtol:
        raise RuntimeError(
            f"FSDP2 lockstep oracle failed on {pack.sample_ids} (rtol={rtol}): {errors}"
        )
    return errors


def _iter_single_sample_rounds(
    records: list[CandidateRecord],
    *,
    processor: SampleProcessor,
    rank: int,
    world_size: int,
    num_workers: int,
) -> tuple[int, Iterator[tuple[int, bool, PackedBatch]]]:
    """Stream rank-assigned single-sample batches with bounded CPU prefetch."""
    total_rounds = (len(records) + world_size - 1) // world_size

    def _build(round_id: int) -> tuple[int, bool, PackedBatch]:
        idx = round_id * world_size + rank
        active = idx < len(records)
        rec = records[idx if active else (rank % len(records))]
        tok = processor(rec.sample_id, rec.payload, modality=rec.modality)
        return round_id, active, collate_packed_samples([tok], build_4d_mask=False)

    def _gen() -> Iterator[tuple[int, bool, PackedBatch]]:
        if num_workers <= 0 or total_rounds <= 2:
            for r in range(total_rounds):
                yield _build(r)
            return

        window = max(2, num_workers * 2)
        with ThreadPoolExecutor(max_workers=num_workers) as pool:
            pending: deque[Future[tuple[int, bool, PackedBatch]]] = deque()
            nxt = 0
            while nxt < min(total_rounds, window):
                pending.append(pool.submit(_build, nxt))
                nxt += 1
            while pending:
                item = pending.popleft().result()
                if nxt < total_rounds:
                    pending.append(pool.submit(_build, nxt))
                    nxt += 1
                yield item

    return total_rounds, _gen()


def score_candidates(
    model: nn.Module,
    candidates: str | Path | list[CandidateRecord],
    *,
    q: str | Path | dict[str, Any],
    precond: Mapping[str, Any] | None = None,
    dcp_checkpoint_for_scales: str | Path | None = None,
    out_dir: str | Path | None = None,
    processor: SampleProcessor | None = None,
    checkpoint_id: str = "checkpoint",
    processor_mode: str = "default",
    profile: ModelProfile = DEFAULT_PROFILE,
    sample_reduction: str = "mean",
    max_pack_tokens: int | None = None,
    max_candidates: int | None = None,
    num_workers: int = 4,
    log_every: int = 100,
    combined_stats: bool = True,
    fused_reductions: bool = False,
    cpu_q: bool = False,
    oracle_check_packs: int = 1,
    oracle_rtol: float = 1e-4,
) -> dict[str, Any]:
    """Score candidate records against ``q_diff`` and return audited cosine rankings."""
    from torch.distributed.fsdp import FSDPModule

    if isinstance(candidates, list):
        records = (
            list(candidates[:max_candidates])
            if max_candidates is not None
            else list(candidates)
        )
    else:
        records = load_candidate_jsonl(candidates, max_records=max_candidates)

    proc = processor or SampleProcessor(None)
    rank = dist.get_rank() if dist.is_initialized() else 0
    world_size = dist.get_world_size() if dist.is_initialized() else 1

    out_root = Path(out_dir) if out_dir is not None else None
    if out_root is not None:
        if rank == 0:
            out_root.mkdir(parents=True, exist_ok=True)
        if dist.is_initialized():
            dist.barrier()

    fsdp_modules = [m for m in model.modules() if isinstance(m, FSDPModule)]
    has_fsdp = len(fsdp_modules) > 0
    for m in fsdp_modules:
        m.set_gradient_divide_factor(float(world_size))

    first_param = next(model.parameters())
    first_local = local_tensor(first_param)
    device = (
        torch.device("cuda", torch.cuda.current_device())
        if first_local.is_cuda
        else first_local.device
    )
    param_dtype = str(first_param.dtype).replace("torch.", "")

    params = {
        strip_checkpoint_wrappers(n): p
        for n, p in model.named_parameters()
        if p.requires_grad and profile.in_scoring_scope(strip_checkpoint_wrappers(n))
    }
    if not params:
        raise ValueError("no trainable in-scope parameters found on model")

    total_trainable_elems = sum(p.numel() for p in params.values())
    use_cpu_q = cpu_q or (
        (not has_fsdp) and device.type == "cuda" and total_trainable_elems >= 500_000_000
    )

    temp_mmap_path: Path | None = None
    theta_before = model_fingerprint(model)
    if isinstance(q, (str, Path)):
        q_root = Path(q)
        ver_file = q_root / "verification.json"
        if ver_file.is_file():
            ver = json.loads(ver_file.read_text(encoding="utf-8"))
            if ver.get("status") != "passed":
                raise ValueError(f"q verification did not pass: {ver_file}")
        loaded_q = load_q(
            q_root,
            arm="diff",
            params=params,
            model_profile_name=profile.name,
            checkpoint_id=str(checkpoint_id),
            theta_sha256=theta_before,
            processor_mode=processor_mode,
            param_dtype=param_dtype,
            cpu_plain=use_cpu_q,
        )
        if has_fsdp and device.type == "cuda":
            shm_base = Path("/dev/shm") if Path("/dev/shm").is_dir() else (out_root or q_root)
            mmap_name = ""
            if rank == 0:
                mmap_name = str(shm_base / f"contrastive_is_q_{os.getpid()}.safetensors")
            if dist.is_initialized():
                obj_list = [mmap_name]
                dist.broadcast_object_list(obj_list, src=0)
                mmap_name = obj_list[0]
            temp_mmap_path = Path(mmap_name)
            loaded_q = consolidate_fsdp_q_to_mmap(
                loaded_q, temp_mmap_path, target_device=device
            )
        elif use_cpu_q:
            offload_q(loaded_q, target_device=device)
    else:
        loaded_q = dict(q)
        if use_cpu_q:
            offload_q(loaded_q, target_device=device)

    resolved_precond: dict[str, Any] | None
    if precond is not None:
        resolved_precond = {
            strip_checkpoint_wrappers(k): v for k, v in precond.items()
        }
    elif dcp_checkpoint_for_scales is not None:
        resolved_precond, _ = load_adamw_scales(params, dcp_checkpoint_for_scales)
    else:
        resolved_precond = None

    use_streaming_single = max_pack_tokens is None or max_pack_tokens <= 0
    if use_streaming_single:
        eff_workers = num_workers if len(records) >= 16 else 0
        total_rounds, round_iter = _iter_single_sample_rounds(
            records,
            processor=proc,
            rank=rank,
            world_size=world_size,
            num_workers=eff_workers,
        )
        single_sample_only = True
    else:
        tokenized = [
            proc(r.sample_id, r.payload, modality=r.modality) for r in records
        ]
        packs = pack_samples(tokenized, max_pack_tokens=max_pack_tokens)
        single_sample_only = all(p.num_samples == 1 for p in packs)
        total_rounds = (len(packs) + world_size - 1) // world_size

        def _packed_gen() -> Iterator[tuple[int, bool, PackedBatch]]:
            for r_id in range(total_rounds):
                p_idx = r_id * world_size + rank
                act = p_idx < len(packs)
                yield r_id, act, packs[p_idx if act else (rank % len(packs))]

        round_iter = _packed_gen()

    uses_mmap_plain = any(
        isinstance(v, CPUPlainReferenceTensor)
        for k, v in loaded_q.items()
        if k not in ("_meta", "_mmap_handle")
    )
    use_native_single = has_fsdp and single_sample_only and not uses_mmap_plain

    collector = InfluenceCollector(
        model,
        q=loaded_q,
        precond=resolved_precond,
        loss_denom_n=float(world_size if has_fsdp else 1.0),
        profile=profile,
        single_sample_native=use_native_single,
        match_native_gradient_dtype=use_native_single,
        combined_stats=combined_stats,
        fused_reductions=fused_reductions,
    ).install()

    record_by_id = {r.sample_id: r for r in records}
    local_rows: list[dict[str, Any]] = []
    oracle_errors: list[dict[str, float]] = []
    mask_dt = (
        first_param.dtype if first_param.is_floating_point() else torch.float32
    )

    try:
        # Lockstep FSDP2 oracle check on identical sample(s) before disabling grad sync
        if has_fsdp and uses_mmap_plain and oracle_check_packs > 0:
            n_check = min(oracle_check_packs, len(records))
            for chk_idx in range(n_check):
                rec_chk = records[chk_idx]
                tok_chk = proc(
                    rec_chk.sample_id, rec_chk.payload, modality=rec_chk.modality
                )
                pack_chk = collate_packed_samples(
                    [tok_chk], build_4d_mask=False
                ).to(device, mask_dtype=mask_dt)
                errs = _fsdp_lockstep_oracle_check(
                    model,
                    params,
                    collector,
                    loaded_q,
                    resolved_precond,
                    pack_chk,
                    device=device,
                    sample_reduction=sample_reduction,
                    rtol=oracle_rtol,
                )
                if rank == 0:
                    oracle_errors.append(errs)

        # Skip unneeded cross-rank FSDP2 gradient reduce-scatter during per-rank scoring!
        if has_fsdp and not use_native_single:
            for m in fsdp_modules:
                m.set_requires_gradient_sync(False)

        t_start = time.perf_counter()
        for round_id, active, cpu_pack in round_iter:
            pack = cpu_pack.to(device, mask_dtype=mask_dt)

            run_native_oracle = use_native_single and round_id < oracle_check_packs
            collector.native_oracle = run_native_oracle

            model.zero_grad(set_to_none=True)
            with scoped_discard_reduced_gradients(model, retain=False):
                with collector.collect(
                    sample_id=",".join(pack.sample_ids),
                    boundaries=pack.boundaries,
                ) as stats:
                    if (
                        collector._small_param_modules
                        and not collector._single_sample_native
                    ):

                        def _small_loss(
                            i: int, _pack: PackedBatch = pack
                        ) -> Tensor:
                            s, e = _pack.boundaries[i], _pack.boundaries[i + 1]
                            sub_ids = _pack.input_ids[:, s:e]
                            sub_lbl = _pack.labels[:, s:e]
                            kw: dict[str, Any] = {"input_ids": sub_ids}
                            if _pack.num_samples == 1:
                                kw.update(_pack.extra_inputs)
                            lg = extract_logits(model(**kw))
                            return causal_lm_sample_losses(
                                lg,
                                sub_lbl,
                                [0, e - s],
                                sample_reduction=sample_reduction,
                            )[0]

                        collector.accumulate_small_params(
                            sample_losses=_small_loss, num_samples=pack.num_samples
                        )

                    logits = extract_logits(
                        model(**pack.model_kwargs(use_4d_causal_mask=True))
                    )
                    sample_losses = causal_lm_sample_losses(
                        logits,
                        pack.labels,
                        pack.boundaries,
                        sample_reduction=sample_reduction,
                    )
                    del logits
                    total_loss = torch.stack(sample_losses).sum()
                    del sample_losses
                    total_loss.backward()
                    if active and not torch.isfinite(total_loss):
                        raise ValueError(
                            f"nonfinite candidate loss on {pack.sample_ids}"
                        )

            dots = stats.dot_tensor()
            gammas = stats.gamma_sq_tensor()
            cosines = stats.cosine_tensor(collector.q_norm)

            if active and round_id < oracle_check_packs:
                if (
                    has_fsdp
                    and run_native_oracle
                    and collector.oracle_stats is not None
                ):
                    o_dot = collector.oracle_stats.dot_tensor()
                    o_gam = collector.oracle_stats.gamma_sq_tensor()
                    o_cos = collector.oracle_stats.cosine_tensor(collector.q_norm)
                    errs = {
                        "dot": max_relative_error(dots, o_dot),
                        "gamma_sq": max_relative_error(gammas, o_gam),
                        "cosine": max_relative_error(cosines, o_cos),
                    }
                    if max(errs.values()) > oracle_rtol:
                        raise RuntimeError(
                            f"FSDP same-backward oracle failed on {pack.sample_ids}: {errs}"
                        )
                    oracle_errors.append(errs)
                elif not has_fsdp:
                    collector.uninstall()
                    try:
                        errs = _oracle_verify_pack(
                            model,
                            params,
                            pack,
                            loaded_q,
                            resolved_precond,
                            q_norm=collector.q_norm,
                            got_dot=dots,
                            got_gamma_sq=gammas,
                            got_cosine=cosines,
                            sample_reduction=sample_reduction,
                            rtol=oracle_rtol,
                        )
                    finally:
                        collector.install()
                    oracle_errors.append(errs)

            if active:
                for i, sid in enumerate(pack.sample_ids):
                    dot_val = float(dots[i].item())
                    gamma_val = float(gammas[i].item())
                    cos_val = float(cosines[i].item())
                    if not all(
                        math.isfinite(x) for x in (dot_val, gamma_val, cos_val)
                    ):
                        raise ValueError(f"nonfinite score emitted for {sid}")
                    if gamma_val < 0.0 or abs(cos_val) > 1.0 + 1e-4:
                        raise ValueError(
                            f"invalid norm or cosine emitted for {sid}: "
                            f"gamma_sq={gamma_val}, cosine={cos_val}"
                        )
                    rec = record_by_id[sid]
                    tok_len = pack.boundaries[i + 1] - pack.boundaries[i]
                    row_out: dict[str, Any] = {
                        "sample_id": sid,
                        "modality": rec.modality,
                        "input_tokens": tok_len,
                        "accepted": True,
                        "ghost": {
                            "dot": dot_val,
                            "gamma_sq": gamma_val,
                            "q_norm": collector.q_norm,
                            "cosine": cos_val,
                        },
                        "provenance": {
                            "checkpoint_id": str(checkpoint_id),
                            "row_sha256": rec.row_sha256,
                            "profile": profile.name,
                        },
                    }
                    if rec.task_type is not None:
                        row_out["task_type"] = rec.task_type
                    local_rows.append(row_out)

            step_num = round_id + 1
            if (
                rank == 0
                and log_every > 0
                and (step_num % log_every == 0 or step_num == total_rounds)
            ):
                elapsed = max(time.perf_counter() - t_start, 1e-6)
                done_approx = min(step_num * world_size, len(records))
                rate = done_approx / elapsed
                eta = max(0.0, (len(records) - done_approx) / max(rate, 1e-6))
                logger.info(
                    "[score] round %d/%d (~%d/%d candidates) | %.2f samples/s | ETA %.1fs",
                    step_num,
                    total_rounds,
                    done_approx,
                    len(records),
                    rate,
                    eta,
                )
    finally:
        for m in fsdp_modules:
            m.set_requires_gradient_sync(True)
        collector.uninstall()
        model.zero_grad(set_to_none=True)
        loaded_q.pop("_mmap_handle", None)
        if dist.is_initialized():
            dist.barrier()
        if temp_mmap_path is not None and rank == 0 and temp_mmap_path.is_file():
            temp_mmap_path.unlink(missing_ok=True)

    theta_after = model_fingerprint(model)
    if theta_after != theta_before:
        raise RuntimeError(
            "model persistent state changed during candidate scoring"
        )

    if out_root is not None:
        rank_file = out_root / f"scores.rank{rank}.jsonl"
        rank_file.write_text(
            "".join(json.dumps(r) + "\n" for r in local_rows), encoding="utf-8"
        )

    if dist.is_initialized():
        gathered_rows: list[list[dict[str, Any]]] = [[] for _ in range(world_size)]
        dist.all_gather_object(gathered_rows, local_rows)
        all_rows = [r for sub in gathered_rows for r in sub]

        gathered_errs: list[list[dict[str, float]]] = [
            [] for _ in range(world_size)
        ]
        dist.all_gather_object(gathered_errs, oracle_errors)
        all_oracle_errs = [e for sub in gathered_errs for e in sub]
    else:
        all_rows = local_rows
        all_oracle_errs = oracle_errors

    pass_rep = check_single_pass(
        [r["sample_id"] for r in all_rows],
        expected_ids=[r.sample_id for r in records],
    )
    assert_single_pass(pass_rep)

    q_norm = collector.q_norm
    for row in all_rows:
        g = row["ghost"]
        denom = math.sqrt(g["gamma_sq"]) * q_norm
        expected_cos = g["dot"] / denom if denom > 0.0 else 0.0
        if not math.isclose(
            expected_cos, g["cosine"], rel_tol=1e-12, abs_tol=1e-15
        ):
            raise ValueError(
                f"serialized cosine mismatch on {row['sample_id']}: "
                f"{g['cosine']} vs {expected_cos}"
            )

    ranked = sorted(all_rows, key=lambda r: (-r["ghost"]["cosine"], r["sample_id"]))
    max_err = (
        {
            k: max(e[k] for e in all_oracle_errs)
            for k in ("dot", "gamma_sq", "cosine")
        }
        if all_oracle_errs
        else {}
    )

    audit_report: dict[str, Any] = {
        "status": "passed",
        "unique_candidates": len(ranked),
        "world_size": world_size,
        "model_unchanged": True,
        "theta_sha256": theta_after,
        "q_norm": q_norm,
        "oracle_checked_packs": len(all_oracle_errs),
        "oracle_max_rel_error": max_err,
        "ranking_statistic": "cosine",
        "preconditioning": "adamw" if resolved_precond is not None else "identity",
        "candidate_modalities": sorted({r["modality"] for r in ranked}),
    }

    if out_root is not None and rank == 0:
        ranked_path = out_root / "ranked_scores.jsonl"
        ranked_bytes = (
            "".join(json.dumps(r) + "\n" for r in ranked)
        ).encode("utf-8")
        ranked_path.write_bytes(ranked_bytes)
        audit_report["ranking_sha256"] = hashlib.sha256(ranked_bytes).hexdigest()
        audit_report["ranked_scores_path"] = str(ranked_path)
        (out_root / "singlepass_audit.json").write_text(
            json.dumps(audit_report, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    if dist.is_initialized():
        dist.barrier()

    return {
        "status": "passed",
        "q_norm": q_norm,
        "oracle_max_rel_error": max_err,
        "ranked_scores": ranked,
        "audit": audit_report,
    }
