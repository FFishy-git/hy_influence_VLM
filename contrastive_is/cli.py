"""Lazy CLI catalog for standalone contrastive influence scoring.

Command discovery uses the Python standard library only and never initializes
PyTorch or CUDA until an execution subcommand runs.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="contrastive-is",
        description=(
            "Single-checkpoint contrastive influence scoring: derive q_diff = q_plus - q_minus, "
            "rank candidates by AdamW-preconditioned gradient cosine similarity, and evaluate "
            "rank correlations against quality labels."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_pipe = sub.add_parser(
        "pipeline",
        help="Run end-to-end reference building, verification, scoring, and optional correlation from TOML",
    )
    p_pipe.add_argument("--config", type=Path, required=True, help="Path to pipeline TOML")
    p_pipe.add_argument(
        "--dry-run",
        action="store_true",
        help="Resolve and print configuration plan without loading PyTorch or GPUs",
    )

    p_ver = sub.add_parser(
        "verify-reference",
        help="Verify saved q_plus, q_minus, and bitwise-exact q_diff DCP shards",
    )
    p_ver.add_argument("--q-dir", type=Path, required=True, help="Saved q directory")
    p_ver.add_argument("--workers", type=int, default=4)
    p_ver.add_argument("--mode", choices=("full", "metadata"), default="full")

    p_corr = sub.add_parser(
        "correlate",
        help="Join ranked_scores.jsonl with quality_labels.jsonl and compute Spearman/Pearson correlations",
    )
    p_corr.add_argument("--scores", type=Path, required=True, help="ranked_scores.jsonl path")
    p_corr.add_argument("--labels", type=Path, required=True, help="quality_labels.jsonl path")
    p_corr.add_argument("--out", type=Path, required=True, help="Output directory for correlation report")
    p_corr.add_argument("--bootstrap-draws", type=int, default=1000)
    p_corr.add_argument("--strict-population", action="store_true")

    p_ref = sub.add_parser(
        "build-reference",
        help="Accumulate paired contrastive reference gradients from a HuggingFace/DCP checkpoint",
    )
    p_ref.add_argument("--model", required=True, help="HF model directory or Hub ID")
    p_ref.add_argument("--dcp", type=Path, help="Optional DCP checkpoint directory")
    p_ref.add_argument("--tokenizer", help="Tokenizer/processor directory or Hub ID")
    p_ref.add_argument("--pairs", type=Path, nargs="+", required=True, help="Paired JSONL path(s)")
    p_ref.add_argument("--out", type=Path, required=True, help="Output q directory")
    p_ref.add_argument("--profile", default="default")
    p_ref.add_argument("--dtype", choices=("float32", "bfloat16", "float16", "float64"), default="float32")
    p_ref.add_argument("--multimodal", action="store_true")
    p_ref.add_argument("--max-pairs", type=int, default=None)
    p_ref.add_argument("--max-pixels", type=int, default=None)
    p_ref.add_argument("--max-total-pixels", type=int, default=2097152)
    p_ref.add_argument("--num-workers", type=int, default=4)

    p_score = sub.add_parser(
        "score",
        help="Score candidate JSONL against a saved reference q directory",
    )
    p_score.add_argument("--model", required=True, help="HF model directory or Hub ID")
    p_score.add_argument("--dcp", type=Path, help="Optional DCP checkpoint for model + AdamW v")
    p_score.add_argument("--tokenizer", help="Tokenizer/processor directory or Hub ID")
    p_score.add_argument(
        "--unpreconditioned", action="store_true",
        help="Explicitly use identity preconditioning instead of AdamW optimizer state",
    )
    p_score.add_argument("--q-dir", type=Path, required=True, help="Verified q directory")
    p_score.add_argument("--candidates", type=Path, required=True, help="Candidate JSONL path")
    p_score.add_argument("--out", type=Path, required=True, help="Output score directory")
    p_score.add_argument("--profile", default="default")
    p_score.add_argument("--dtype", choices=("float32", "bfloat16", "float16", "float64"), default="float32")
    p_score.add_argument("--multimodal", action="store_true")
    p_score.add_argument("--max-pack-tokens", type=int, default=None)
    p_score.add_argument("--max-candidates", type=int, default=None)
    p_score.add_argument("--max-pixels", type=int, default=None)
    p_score.add_argument("--max-total-pixels", type=int, default=2097152)
    p_score.add_argument("--num-workers", type=int, default=4)
    p_score.add_argument("--oracle-check-packs", type=int, default=1)
    p_score.add_argument("--oracle-rtol", type=float, default=1e-4)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "score" and args.dcp is None and not args.unpreconditioned:
        parser.error("score requires --dcp or an explicit --unpreconditioned")

    if args.command == "pipeline":
        from contrastive_is.workflow.pipeline import run_pipeline

        res = run_pipeline(args.config, dry_run=args.dry_run)
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "verify-reference":
        from contrastive_is.workflow.verify_reference import verify_reference_dir

        res = verify_reference_dir(args.q_dir, workers=args.workers, mode=args.mode)
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "correlate":
        from contrastive_is.workflow.correlation import evaluate_correlation

        res = evaluate_correlation(
            args.scores,
            args.labels,
            out_dir=args.out,
            bootstrap_draws=args.bootstrap_draws,
            strict_population=args.strict_population,
        )
        print(json.dumps(res, indent=2))
        return 0

    import torch

    from contrastive_is.data.processor import SampleProcessor
    from contrastive_is.engine.dcp import load_adamw_scales, strict_restore
    from contrastive_is.models.loader import load_hf_model
    from contrastive_is.models.profile import get_profile

    dtype_map = {
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float64": torch.float64,
    }
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    profile = get_profile(args.profile)
    model = load_hf_model(
        args.model,
        torch_dtype=dtype_map[args.dtype],
        multimodal=args.multimodal,
        untie_embeddings=True,
        profile=profile,
        device=device,
    )
    if args.dcp is not None:
        strict_restore(model, args.dcp)

    tok_path = args.tokenizer or args.model
    processor = SampleProcessor.from_pretrained(
        tok_path,
        multimodal=args.multimodal,
        max_pixels=args.max_pixels,
        max_total_pixels=args.max_total_pixels,
    )
    checkpoint_id = str(args.dcp.resolve()) if args.dcp else args.model

    if args.command == "build-reference":
        from contrastive_is.workflow.reference import build_contrastive_reference

        res = build_contrastive_reference(
            model,
            args.pairs,
            args.out,
            processor=processor,
            checkpoint_id=checkpoint_id,
            profile=profile,
            max_pairs=args.max_pairs,
            num_workers=args.num_workers,
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "score":
        from contrastive_is.workflow.score import score_candidates

        params = {
            n: p
            for n, p in model.named_parameters()
            if p.requires_grad and profile.in_scoring_scope(n)
        }
        scales = None
        if args.dcp is not None and not args.unpreconditioned:
            scales, _ = load_adamw_scales(params, args.dcp)
        res = score_candidates(
            model,
            args.candidates,
            q=args.q_dir,
            precond=scales,
            out_dir=args.out,
            processor=processor,
            checkpoint_id=checkpoint_id,
            profile=profile,
            max_pack_tokens=args.max_pack_tokens,
            max_candidates=args.max_candidates,
            num_workers=args.num_workers,
            oracle_check_packs=args.oracle_check_packs,
            oracle_rtol=args.oracle_rtol,
        )
        print(json.dumps(res["audit"], indent=2))
        return 0

    return 1
