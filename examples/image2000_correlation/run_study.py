#!/usr/bin/env python3
"""Multimodal contrastive influence and quality-correlation study runner.

Uses:
1. Positive/negative image pairs in ``reference_pairs.jsonl``
   to derive ``q_diff = q_plus - q_minus`` at a fixed VLM / MoE-VLM checkpoint.
2. Image candidates in ``candidates.jsonl`` scored via the Ghost collector with an autograd
   oracle verification gate.
3. Quality labels (``quality_labels.jsonl``) to compute Spearman
   and Pearson correlations across ``qa`` and ``caption`` tasks.

Supports single-GPU execution and multi-GPU ``torchrun`` with replicated
per-rank candidate scoring or PyTorch FSDP2 sharding.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path

import torch
import torch.distributed as dist

from contrastive_is.data.processor import SampleProcessor
from contrastive_is.engine.dcp import load_adamw_scales, strict_restore
from contrastive_is.models.loader import apply_fsdp2, load_hf_model
from contrastive_is.models.profile import ModelProfile, get_profile
from contrastive_is.workflow.correlation import (
    evaluate_correlation,
    render_correlation_markdown,
)
from contrastive_is.workflow.reference import build_contrastive_reference
from contrastive_is.workflow.score import score_candidates
from contrastive_is.workflow.verify_reference import verify_reference_dir

_DTYPE_MAP = {
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float64": torch.float64,
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[2]
    default_dataset = repo_root / "datasets" / "synthetic_correlation"

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Local HuggingFace VLM/MoE-VLM directory or Hub ID (e.g. Qwen/Qwen2.5-VL-7B-Instruct)",
    )
    parser.add_argument(
        "--dcp",
        type=Path,
        default=None,
        help="Torch DCP checkpoint directory for matching weights + AdamW optimizer state",
    )
    parser.add_argument(
        "--unpreconditioned", action="store_true",
        help="Explicitly use identity preconditioning without AdamW moments",
    )
    parser.add_argument(
        "--tokenizer",
        type=str,
        default=None,
        help="Optional processor path (defaults to --model)",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=default_dataset,
        help="Prepared dataset bundle containing reference_pairs.jsonl, candidates.jsonl, quality_labels.jsonl",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="New output directory for reference/q, score/, and correlation/",
    )
    parser.add_argument(
        "--reuse-q-dir",
        type=Path,
        default=None,
        help="Optional path to an already-built & verified q directory to skip reference building",
    )
    parser.add_argument(
        "--profile",
        type=str,
        default="default",
        help="Scoring profile ('default' or 'moe_vlm_frozen_vision')",
    )
    parser.add_argument(
        "--dtype",
        choices=("bfloat16", "float32", "float16", "float64"),
        default="bfloat16",
    )
    parser.add_argument(
        "--attn-implementation",
        default="sdpa",
        choices=("eager", "sdpa", "flash_attention_2"),
    )
    parser.add_argument(
        "--fsdp2",
        action="store_true",
        help="Shard model parameters and q across ranks with PyTorch FSDP2 (recommended for 30B+ MoE)",
    )
    parser.add_argument(
        "--max-pairs",
        type=int,
        default=None,
        help="Optional cap on reference pairs (default: all pairs)",
    )
    parser.add_argument(
        "--max-candidates",
        type=int,
        default=None,
        help="Optional cap on candidate records (default: all candidates)",
    )
    parser.add_argument(
        "--max-pixels",
        type=int,
        default=1048576,
        help="Per-image pixel cap before VLM patching (default: 1024x1024 = 1,048,576)",
    )
    parser.add_argument(
        "--max-total-pixels",
        type=int,
        default=2097152,
        help="Total pixel budget across all images in one sample (default: 2,097,152)",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=4,
        help="CPU background prefetch threads per rank for image decoding",
    )
    parser.add_argument(
        "--oracle-check-packs",
        type=int,
        default=1,
        help="Number of initial candidate rounds per rank verified against independent autograd",
    )
    parser.add_argument("--oracle-rtol", type=float, default=1e-2)
    parser.add_argument("--log-every", type=int, default=50)
    args = parser.parse_args(argv)
    if args.dcp is None and not args.unpreconditioned:
        parser.error("AdamW scoring requires --dcp; use --unpreconditioned for the identity variant")
    return args


def _initialize_runtime(dtype_name: str) -> tuple[int, int, torch.device, torch.dtype]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size > 1 and not dist.is_initialized():
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            dist.init_process_group(backend="nccl")
        else:
            dist.init_process_group(backend="gloo")
    rank = dist.get_rank() if dist.is_initialized() else 0

    logging.basicConfig(
        level=logging.INFO if rank == 0 else logging.WARNING,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    logging.getLogger("transformers").setLevel(logging.ERROR)
    logging.getLogger("root").setLevel(
        logging.INFO if rank == 0 else logging.WARNING
    )

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    device = (
        torch.device("cuda", local_rank)
        if torch.cuda.is_available()
        else torch.device("cpu")
    )
    dtype = _DTYPE_MAP[dtype_name]
    if device.type == "cpu" and dtype == torch.bfloat16:
        dtype = torch.float32
    return rank, world_size, device, dtype


def _prepare_paths(args: argparse.Namespace, rank: int) -> tuple[Path, Path, Path, Path]:
    dataset_dir = args.dataset_dir.resolve()
    pairs_file = dataset_dir / "reference_pairs.jsonl"
    candidates_file = dataset_dir / "candidates.jsonl"
    labels_file = dataset_dir / "quality_labels.jsonl"
    for req in (pairs_file, candidates_file, labels_file):
        if not req.is_file():
            raise FileNotFoundError(
                f"Dataset file missing: {req}. Run prepare_dataset.py first."
            )

    out_dir = args.out_dir.resolve()
    nonempty_output = out_dir.exists() and any(out_dir.iterdir())
    if dist.is_initialized():
        status = [nonempty_output if rank == 0 else None]
        dist.broadcast_object_list(status, src=0)
        nonempty_output = status[0]
    if nonempty_output:
        raise FileExistsError(f"study output directory must be new/empty: {out_dir}")
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
    if dist.is_initialized():
        dist.barrier()
    return pairs_file, candidates_file, labels_file, out_dir


def _load_study_model(
    args: argparse.Namespace, device: torch.device, dtype: torch.dtype, profile: ModelProfile
) -> torch.nn.Module:
    use_fsdp_shard = args.fsdp2 and dist.is_initialized()
    model = load_hf_model(
        args.model,
        torch_dtype=dtype,
        attn_implementation=args.attn_implementation,
        multimodal=True,
        untie_embeddings=True,
        profile=profile,
        device=None if use_fsdp_shard else device,
    )
    if use_fsdp_shard:
        apply_fsdp2(model)
    if args.dcp is not None:
        strict_restore(model, args.dcp.resolve())
    return model


def _prepare_reference(
    args: argparse.Namespace, model: torch.nn.Module, processor: SampleProcessor,
    profile: ModelProfile, checkpoint_id: str, pairs_file: Path, out_dir: Path, rank: int,
) -> tuple[Path, dict]:
    if args.reuse_q_dir is not None:
        q_dir = args.reuse_q_dir.resolve()
        ref_summary = {"q_dir": str(q_dir), "reused": True}
    else:
        q_dir = out_dir / "reference" / "q"
        ref_summary = build_contrastive_reference(
            model,
            pairs_file,
            q_dir,
            processor=processor,
            checkpoint_id=checkpoint_id,
            profile=profile,
            reference_stratum="image",
            max_pairs=args.max_pairs,
            num_workers=args.num_workers,
            log_every=args.log_every,
        )
        if rank == 0:
            verify_reference_dir(q_dir, workers=4, mode="full")
        if dist.is_initialized():
            dist.barrier()
    return q_dir, ref_summary


def _load_preconditioner(
    args: argparse.Namespace, model: torch.nn.Module, profile: ModelProfile
) -> dict | None:
    params = {
        n: p
        for n, p in model.named_parameters()
        if p.requires_grad and profile.in_scoring_scope(n)
    }
    scales = None
    if args.dcp is not None and not args.unpreconditioned:
        scales, _ = load_adamw_scales(params, args.dcp.resolve())
    return scales


def _write_completion(
    out_dir: Path, labels_file: Path, ref_summary: dict, score_res: dict,
    *, strict_population: bool,
) -> None:
    corr_dir = out_dir / "correlation"
    corr_summary = evaluate_correlation(
        out_dir / "score" / "ranked_scores.jsonl",
        labels_file,
        out_dir=corr_dir,
        strict_population=strict_population,
    )
    report_md = render_correlation_markdown(corr_summary)
    print("\n" + report_md)
    (out_dir / "study_completion.json").write_text(
        json.dumps(
            {
                "status": "passed",
                "reference": ref_summary,
                "score_audit": score_res["audit"],
                "correlation_summary_path": corr_summary["summary_path"],
                "correlation_report_path": corr_summary["report_path"],
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )


def main() -> int:
    args = parse_args()
    rank, world_size, device, dtype = _initialize_runtime(args.dtype)
    pairs_file, candidates_file, labels_file, out_dir = _prepare_paths(args, rank)
    profile = get_profile(args.profile)
    if rank == 0:
        logging.info(
            "Loading VLM checkpoint %s (dtype=%s, profile=%s, world_size=%d, fsdp2=%s)",
            args.model,
            dtype,
            profile.name,
            world_size,
            args.fsdp2,
        )
    model = _load_study_model(args, device, dtype, profile)
    processor = SampleProcessor.from_pretrained(
        args.tokenizer or args.model,
        multimodal=True,
        max_pixels=args.max_pixels,
        max_total_pixels=args.max_total_pixels,
    )
    checkpoint_id = str(args.dcp.resolve() if args.dcp is not None else args.model)
    q_dir, ref_summary = _prepare_reference(
        args, model, processor, profile, checkpoint_id, pairs_file, out_dir, rank,
    )
    scales = _load_preconditioner(args, model, profile)

    score_dir = out_dir / "score"
    score_res = score_candidates(
        model,
        candidates_file,
        q=q_dir,
        precond=scales,
        out_dir=score_dir,
        processor=processor,
        checkpoint_id=checkpoint_id,
        profile=profile,
        max_candidates=args.max_candidates,
        num_workers=args.num_workers,
        log_every=args.log_every,
        oracle_check_packs=args.oracle_check_packs,
        oracle_rtol=args.oracle_rtol,
    )

    if rank == 0:
        _write_completion(
            out_dir, labels_file, ref_summary, score_res,
            strict_population=(args.max_candidates is None),
        )

    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
