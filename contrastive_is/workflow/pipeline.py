"""End-to-end single-checkpoint contrastive influence scoring & correlation pipeline."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any
import tomllib

from contrastive_is.models.profile import get_profile

_DTYPE_NAMES = ("float32", "bfloat16", "float16", "float64")


def run_pipeline(
    config: str | Path | dict[str, Any], *, dry_run: bool = False
) -> dict[str, Any]:
    """Execute the single-checkpoint contrastive influence pipeline from a TOML config.

    Stages:
    1. Load model architecture/weights (HF ``from_pretrained`` and optional DCP restore).
    2. Load AdamW second-moment preconditioner ``1 / (sqrt(v_hat) + eps)`` if DCP provided.
    3. Build contrastive reference ``q_diff = q_plus - q_minus`` from paired JSONL.
    4. Verify ``q_diff`` bitwise subtraction and finiteness on rank 0.
    5. Score candidates with Ghost collector + oracle gate and emit ``ranked_scores.jsonl``.
    6. Optionally join ``ranked_scores.jsonl`` against quality labels and emit
       Spearman/Pearson correlation statistics and ``CORRELATION_REPORT.md``.
    """
    if isinstance(config, (str, Path)):
        cfg_path = Path(config).resolve()
        raw = tomllib.loads(cfg_path.read_text(encoding="utf-8"))
        base_dir = cfg_path.parent
    else:
        raw = dict(config)
        base_dir = Path.cwd()

    def _resolve(p: str | Path) -> Path:
        path = Path(p)
        return path if path.is_absolute() else (base_dir / path).resolve()

    def _resolve_model(p: str | Path) -> str | Path:
        path = Path(p)
        local = _resolve(path)
        if isinstance(p, Path) or path.is_absolute() or str(p).startswith(".") or local.exists():
            return local
        return str(p)

    ckpt_cfg = raw["checkpoint"]
    ref_cfg = raw["reference"]
    cand_cfg = raw["candidates"]
    out_cfg = raw["output"]
    exec_cfg = raw.get("execution", {})
    proc_cfg = raw.get("processor", {})
    corr_cfg = raw.get("correlation", {})

    model_path = _resolve_model(ckpt_cfg["model_path"])
    dcp_path = _resolve(ckpt_cfg["dcp_path"]) if ckpt_cfg.get("dcp_path") else None
    tokenizer_path = (
        _resolve_model(ckpt_cfg["tokenizer_path"])
        if ckpt_cfg.get("tokenizer_path")
        else model_path
    )
    pair_paths = [_resolve(p) for p in ref_cfg["pairs"]]
    candidate_path = _resolve(cand_cfg["source"])
    labels_path = (
        _resolve(corr_cfg["labels"]) if corr_cfg.get("labels") else None
    )
    out_dir = _resolve(out_cfg["directory"])

    profile_name = ckpt_cfg.get("profile", "default")
    profile = get_profile(profile_name)
    dtype_name = ckpt_cfg.get("dtype", "float32")
    if dtype_name not in _DTYPE_NAMES:
        raise ValueError(f"unsupported checkpoint.dtype: {dtype_name!r}")
    multimodal = bool(ckpt_cfg.get("multimodal", False))
    use_adamw = bool(ckpt_cfg.get("use_adamw_preconditioner", True))
    if use_adamw and dcp_path is None:
        raise ValueError(
            "AdamW scoring requires checkpoint.dcp_path; explicitly set "
            "checkpoint.use_adamw_preconditioner = false for identity preconditioning"
        )

    plan = {
        "status": "planned",
        "model_path": str(model_path),
        "dcp_path": str(dcp_path) if dcp_path else None,
        "tokenizer_path": str(tokenizer_path),
        "profile": profile.name,
        "dtype": dtype_name,
        "multimodal": multimodal,
        "preconditioning": "adamw" if use_adamw else "identity",
        "reference_pairs": [str(p) for p in pair_paths],
        "max_reference_pairs": ref_cfg.get("max_pairs"),
        "candidates": str(candidate_path),
        "max_candidates": cand_cfg.get("max_candidates"),
        "correlation_labels": str(labels_path) if labels_path else None,
        "output_directory": str(out_dir),
    }
    if dry_run:
        return plan

    import torch
    import torch.distributed as dist

    from contrastive_is.data.processor import SampleProcessor
    from contrastive_is.engine.dcp import load_adamw_scales, strict_restore
    from contrastive_is.models.loader import apply_fsdp2, load_hf_model
    from contrastive_is.workflow.correlation import evaluate_correlation
    from contrastive_is.workflow.reference import build_contrastive_reference
    from contrastive_is.workflow.score import score_candidates
    from contrastive_is.workflow.verify_reference import verify_reference_dir

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    use_fsdp = bool(exec_cfg.get("fsdp2", world_size > 1))
    if world_size > 1 and not dist.is_initialized():
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        if torch.cuda.is_available():
            torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
        dist.init_process_group(backend=backend)
    rank = dist.get_rank() if dist.is_initialized() else 0

    nonempty_output = out_dir.exists() and any(out_dir.iterdir())
    if dist.is_initialized():
        status = [nonempty_output if rank == 0 else None]
        dist.broadcast_object_list(status, src=0)
        nonempty_output = status[0]
    if nonempty_output:
        raise FileExistsError(
            f"pipeline output directory must be new/empty: {out_dir}"
        )
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "resolved_plan.json").write_text(
            json.dumps(plan, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    if dist.is_initialized():
        dist.barrier()

    device = (
        torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
        if torch.cuda.is_available()
        else torch.device("cpu")
    )
    use_fsdp_shard = use_fsdp and dist.is_initialized()
    model = load_hf_model(
        model_path,
        torch_dtype=getattr(torch, dtype_name),
        attn_implementation=exec_cfg.get("attn_implementation", "eager"),
        multimodal=multimodal,
        untie_embeddings=True,
        profile=profile,
        device=None if use_fsdp_shard else device,
    )
    if use_fsdp_shard:
        apply_fsdp2(model)

    if dcp_path is not None:
        strict_restore(model, dcp_path)

    processor = SampleProcessor.from_pretrained(
        tokenizer_path,
        multimodal=multimodal,
        max_seq_len=int(proc_cfg.get("max_seq_len", 32768)),
        max_pixels=(
            int(proc_cfg["max_pixels"])
            if proc_cfg.get("max_pixels") is not None
            else None
        ),
        max_total_pixels=(
            int(proc_cfg["max_total_pixels"])
            if proc_cfg.get("max_total_pixels") is not None
            else 2097152
        ),
        max_video_frames=int(proc_cfg.get("max_video_frames", 16)),
        video_fps=float(proc_cfg.get("video_fps", 2.0)),
    )

    num_workers = int(exec_cfg.get("num_workers", 4))
    log_every = int(exec_cfg.get("log_every", 100))
    checkpoint_id = str(dcp_path or model_path)
    q_dir = out_dir / "reference" / "q"
    ref_summary = build_contrastive_reference(
        model,
        pair_paths,  # type: ignore[arg-type]
        q_dir,
        processor=processor,
        checkpoint_id=checkpoint_id,
        profile=profile,
        sample_reduction=exec_cfg.get("sample_reduction", "mean"),
        reference_stratum=ref_cfg.get("stratum"),
        max_pairs=ref_cfg.get("max_pairs"),
        num_workers=num_workers,
        log_every=log_every,
    )

    if rank == 0:
        verify_reference_dir(
            q_dir,
            workers=int(exec_cfg.get("verify_workers", 4)),
            mode=exec_cfg.get("verify_mode", "full"),
        )
    if dist.is_initialized():
        dist.barrier()

    params = {
        n: p
        for n, p in model.named_parameters()
        if p.requires_grad and profile.in_scoring_scope(n)
    }
    scales = None
    if use_adamw:
        scales, _ = load_adamw_scales(params, dcp_path)

    score_dir = out_dir / "score"
    score_result = score_candidates(
        model,
        candidate_path,
        q=q_dir,
        precond=scales,
        out_dir=score_dir,
        processor=processor,
        checkpoint_id=checkpoint_id,
        profile=profile,
        sample_reduction=exec_cfg.get("sample_reduction", "mean"),
        max_pack_tokens=exec_cfg.get("max_pack_tokens"),
        max_candidates=cand_cfg.get("max_candidates"),
        num_workers=num_workers,
        log_every=log_every,
        combined_stats=bool(exec_cfg.get("combined_stats", True)),
        fused_reductions=bool(exec_cfg.get("fused_reductions", False)),
        oracle_check_packs=int(exec_cfg.get("oracle_check_packs", 1)),
        oracle_rtol=float(exec_cfg.get("oracle_rtol", 1e-4)),
    )

    correlation_summary = None
    if labels_path is not None and rank == 0:
        correlation_summary = evaluate_correlation(
            score_dir / "ranked_scores.jsonl",
            labels_path,
            out_dir=out_dir / "correlation",
            bootstrap_draws=int(corr_cfg.get("bootstrap_draws", 1000)),
            bootstrap_seed=int(corr_cfg.get("bootstrap_seed", 271828)),
            strict_population=bool(
                corr_cfg.get(
                    "strict_population", cand_cfg.get("max_candidates") is None
                )
            ),
        )
    if dist.is_initialized():
        dist.barrier()

    completion: dict[str, Any] = {
        "status": "passed",
        "reference": ref_summary,
        "audit": score_result["audit"],
        "ranked_scores_path": str(score_dir / "ranked_scores.jsonl"),
    }
    if correlation_summary is not None:
        completion["correlation"] = {
            "joined_candidates": correlation_summary["joined_candidates"],
            "summary_path": correlation_summary["summary_path"],
            "report_path": correlation_summary["report_path"],
        }
    if rank == 0:
        (out_dir / "completion.json").write_text(
            json.dumps(completion, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    return completion
