#!/usr/bin/env python3
"""Self-contained end-to-end example on a HuggingFace Qwen3-MoE checkpoint.

Demonstrates the complete single-checkpoint contrastive influence workflow
with zero external network access or proprietary dependencies:
1. Instantiates a small ``Qwen3MoeForCausalLM`` and trains several ``AdamW`` steps
   so every parameter has realistic optimizer second moments ``v = exp_avg_sq``.
2. Saves both ``hf_model/`` (architecture + tokenizer) and ``ckpt_dcp/`` (DCP model
   weights + AdamW ``exp_avg_sq`` and ``step``).
3. Writes paired contrastive reference JSONL and candidate JSONL.
4. Runs ``run_pipeline`` to compute ``q_diff = q_plus - q_minus``, verify exact DCP
   subtraction, validate the packed Ghost collector against per-sample autograd,
   and emit ``ranked_scores.jsonl``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
import torch
import torch.nn.functional as F
from transformers import PreTrainedTokenizerFast, Qwen3MoeConfig, Qwen3MoeForCausalLM

from contrastive_is.engine.dcp import save_dcp_checkpoint
from contrastive_is.models.loader import untie_shared_parameters
from contrastive_is.workflow.pipeline import run_pipeline


def _build_local_tokenizer(save_dir: Path) -> PreTrainedTokenizerFast:
    vocab_words = [
        "<pad>",
        "<bos>",
        "<eos>",
        "<unk>",
        "User:",
        "Assistant:",
        "What",
        "is",
        "capital",
        "of",
        "France",
        "Paris",
        "London",
        "2",
        "+",
        "4",
        "5",
        "water",
        "boiling",
        "point",
        "100C",
        "0C",
        "earth",
        "orbit",
        "sun",
        "moon",
    ]
    vocab = {w: idx for idx, w in enumerate(vocab_words)}
    tok_obj = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok_obj.pre_tokenizer = Whitespace()
    fast_tok = PreTrainedTokenizerFast(
        tokenizer_object=tok_obj,
        unk_token="<unk>",
        pad_token="<pad>",
        bos_token="<bos>",
        eos_token="<eos>",
    )
    fast_tok.save_pretrained(str(save_dir))
    return fast_tok


def run_demo(work_dir: Path) -> dict:
    torch.manual_seed(42)
    hf_dir = work_dir / "hf_model"
    dcp_dir = work_dir / "ckpt_dcp"
    data_dir = work_dir / "data"
    out_dir = work_dir / "pipeline_out"
    hf_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = _build_local_tokenizer(hf_dir)
    config = Qwen3MoeConfig(
        vocab_size=len(tokenizer),
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_experts=4,
        num_experts_per_tok=2,
        tie_word_embeddings=False,
    )
    model = Qwen3MoeForCausalLM(config)
    untie_shared_parameters(model)

    # Run a few AdamW steps so exp_avg_sq is populated across routed experts and dense layers.
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.95), eps=1e-8)
    for step in range(4):
        ids = torch.randint(4, len(tokenizer), (2, 12))
        logits = model(input_ids=ids).logits
        loss = F.cross_entropy(
            logits[:, :-1].reshape(-1, logits.shape[-1]),
            ids[:, 1:].reshape(-1),
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    model.save_pretrained(str(hf_dir))
    save_dcp_checkpoint(dcp_dir, model, optimizer)

    # Write paired contrastive reference JSONL (accurate vs. inaccurate answers).
    pairs = [
        {
            "sample_id": "ref_geography",
            "positive": {
                "messages": [
                    {"role": "user", "content": "What is capital of France"},
                    {"role": "assistant", "content": "Paris"},
                ]
            },
            "negative": {
                "messages": [
                    {"role": "user", "content": "What is capital of France"},
                    {"role": "assistant", "content": "London"},
                ]
            },
        },
        {
            "sample_id": "ref_math",
            "positive": {
                "messages": [
                    {"role": "user", "content": "What is 2 + 2"},
                    {"role": "assistant", "content": "4"},
                ]
            },
            "negative": {
                "messages": [
                    {"role": "user", "content": "What is 2 + 2"},
                    {"role": "assistant", "content": "5"},
                ]
            },
        },
    ]
    pairs_path = data_dir / "reference_pairs.jsonl"
    pairs_path.write_text(
        "".join(json.dumps(p) + "\n" for p in pairs), encoding="utf-8"
    )

    candidates = [
        {
            "sample_id": "cand_helpful_paris",
            "messages": [
                {"role": "user", "content": "What is capital of France"},
                {"role": "assistant", "content": "Paris"},
            ],
        },
        {
            "sample_id": "cand_wrong_london",
            "messages": [
                {"role": "user", "content": "What is capital of France"},
                {"role": "assistant", "content": "London"},
            ],
        },
        {
            "sample_id": "cand_helpful_math",
            "messages": [
                {"role": "user", "content": "What is 2 + 2"},
                {"role": "assistant", "content": "4"},
            ],
        },
        {
            "sample_id": "cand_science",
            "messages": [
                {"role": "user", "content": "water boiling point"},
                {"role": "assistant", "content": "100C"},
            ],
        },
    ]
    cand_path = data_dir / "candidates.jsonl"
    cand_path.write_text(
        "".join(json.dumps(c) + "\n" for c in candidates), encoding="utf-8"
    )

    pipeline_cfg = {
        "checkpoint": {
            "model_path": str(hf_dir),
            "dcp_path": str(dcp_dir),
            "tokenizer_path": str(hf_dir),
            "profile": "default",
            "dtype": "float32",
            "use_adamw_preconditioner": True,
        },
        "reference": {"pairs": [str(pairs_path)]},
        "candidates": {"source": str(cand_path)},
        "output": {"directory": str(out_dir)},
        "execution": {
            "max_pack_tokens": 64,
            "oracle_check_packs": 2,
            "oracle_rtol": 1e-4,
        },
    }
    result = run_pipeline(pipeline_cfg)
    ranked_lines = (out_dir / "score" / "ranked_scores.jsonl").read_text(encoding="utf-8").splitlines()
    ranked = [json.loads(line) for line in ranked_lines]

    print("=== Contrastive Influence Ranking (q_diff = q_plus - q_minus) ===")
    for rank_idx, row in enumerate(ranked, start=1):
        g = row["ghost"]
        print(
            f"  #{rank_idx}  {row['sample_id']:22s}  "
            f"cosine={g['cosine']:+.6f}  dot={g['dot']:+.4e}  ||P(g)||={g['gamma_sq']**0.5:.4e}"
        )
    print("Oracle max relative error:", result["audit"]["oracle_max_rel_error"])
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=None,
        help="Directory to write demo artifacts (uses a temporary directory if omitted)",
    )
    args = parser.parse_args()
    if args.work_dir is not None:
        args.work_dir.mkdir(parents=True, exist_ok=True)
        run_demo(args.work_dir)
    else:
        with tempfile.TemporaryDirectory(prefix="contrastive_is_demo_") as tmp:
            run_demo(Path(tmp))


if __name__ == "__main__":
    main()
