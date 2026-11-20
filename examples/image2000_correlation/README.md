# Multimodal Correlation Study

The runner builds reference gradients, scores image candidates, and joins scores
to quality labels. No third-party images or text are distributed.

## Synthetic Smoke Test

```bash
python examples/image2000_correlation/generate_synthetic.py
python examples/image2000_correlation/run_study.py \
  --model /path/to/hf_vlm \
  --dcp /path/to/matching_dcp_checkpoint \
  --profile moe_vlm_frozen_vision --dtype bfloat16 \
  --dataset-dir datasets/synthetic_correlation \
  --out-dir runs/synthetic_correlation
```

The generator creates 8 original geometric images, 8 contrastive pairs, and
16 candidates with deterministic correctness labels. It does not create a
5-judge panel or a real-world benchmark. Use it to check the pipeline, not to
claim predictive quality on real training data.

The DCP checkpoint must contain matching weights, AdamW second moments, steps,
and parameter-group semantics for the trainable scoring scope. To test a base
HuggingFace model without optimizer state, replace `--dcp ...` with
`--unpreconditioned`. That computes the identity-preconditioned variant,
explicitly recorded in the score audit.

## Multi-GPU Execution

```bash
torchrun --standalone --nproc-per-node=8 \
  examples/image2000_correlation/run_study.py \
  --model /path/to/hf_moe_vlm \
  --dcp /path/to/matching_dcp_checkpoint \
  --fsdp2 --profile moe_vlm_frozen_vision --dtype bfloat16 \
  --dataset-dir /path/to/authorized_dataset \
  --out-dir runs/authorized_study
```

Omit `--fsdp2` for replicated models that fit on each GPU. Loading, reference
building, and score consolidation still communicate; per-rank replicated
candidate scoring does not synchronize gradients. Use a new output directory.
Hub IDs are accepted by `--model` and TOML model/processor fields.

## External Data

Keep source identifiers, versions, licenses, attribution, and approval records.
The exporter needs paired references, separate QA/caption candidates, labels,
and a media directory containing `AGENT_INPUT.jsonl`. It rewrites paths and
judge identifiers, not legal rights or arbitrary sensitive text.

```bash
python examples/image2000_correlation/prepare_dataset.py \
  --source-pairs /path/to/pairs.jsonl \
  --source-qa /path/to/qa.jsonl \
  --source-caption /path/to/caption.jsonl \
  --source-labels /path/to/labels.jsonl \
  --source-media-dir /path/to/decoded_images \
  --source-provenance /path/to/provenance.json \
  --num-pairs 200 --num-qa 100 --num-caption 100 --seed 42 \
  --max-image-pixels 196608 --jpeg-quality 75 \
  --out-dir /path/to/private_export
```

`provenance.json` must contain a nonempty `sources` list and `redistribution`
(`approved`, `not_approved`, or `unknown`). Each source needs `id`, `version`,
`license`, and `attribution`. These claims need review before redistribution.
Exports require new/empty directories to avoid reusing stale compressed media.

## Correlation Reports

```bash
contrastive-is correlate \
  --scores runs/synthetic_correlation/score/ranked_scores.jsonl \
  --labels datasets/synthetic_correlation/quality_labels.jsonl \
  --out runs/synthetic_correlation/correlation_recomputed \
  --strict-population
```

Reports include Spearman/Pearson correlations, bootstrap confidence intervals
for cosine correlations, quintile lift, and decile summaries.
