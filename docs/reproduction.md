# Experiments and reproduction

[Back to the README](../README.md) · [Implementation and API](implementation.md)

This guide describes what can be run from this checkout and how the scoring workflow relates to the experiments in *Contrastive Influence Score for Improving Midtraining on Multimodal Understanding*.

## Installation options

Run commands from the repository root in a Python 3.11 or 3.13 environment. These are the versions covered by CI. Dependency ranges are defined in [pyproject.toml](../pyproject.toml).

| Use case | Installation |
|---|---|
| HuggingFace models, examples, and tests | `python -m pip install -e ".[hf,test]"` |
| Video decoding | `python -m pip install -e ".[hf,video]"` |
| Optional Triton reductions on a supported CUDA environment | `python -m pip install -e ".[hf,triton]"` |
| Development and packaging | `python -m pip install -e ".[dev]"` |

The supported dependency families are PyTorch 2.10.x, Transformers 4.57.x (at least 4.57.1), and NumPy 1.26–2.x. Large-model examples require hardware sized for the model, its reference gradients, and optimizer statistics. The tiny MoE demo runs on CPU and does not download model weights.

## Checkpoint requirements

AdamW-preconditioned scoring uses the following inputs:

| Input | Role |
|---|---|
| HuggingFace model directory or compatible Hub ID | Model architecture, configuration, tokenizer/processor, and any required base weights |
| Matching DCP checkpoint | Exact model weights, AdamW `exp_avg_sq`, parameter steps, and optimizer-group semantics |
| Reference pairs | A correct and corrupted response with identical media and prompt for each pair |
| Candidates | Samples to score, each with a unique `sample_id` |
| Optional quality labels | External correctness or quality ratings joined by `sample_id` |

The candidate preconditioner is fixed throughout scoring. The reference gradient remains unpreconditioned. The checkpoint loader checks optimizer-state coverage for the selected trainable parameter scope.

Use `profile = "default"` for the general scoring scope. The `moe_vlm_frozen_vision` profile freezes vision/audio encoders and the audio adaptor while retaining the vision adaptor and language model. See [model profiles](../contrastive_is/models/profile.py) when adapting a new architecture. Sampler coverage is checked before scoring; model compatibility depends on the installed Transformers version and available samplers.

To try a model without optimizer state, explicitly set this in the TOML file and omit `dcp_path`:

```toml
[checkpoint]
# Keep your model_path, profile, dtype, and other settings here.
use_adamw_preconditioner = false
```

The `score` command and image study runner expose the same choice as `--unpreconditioned`. This identity-preconditioned variant is recorded in the score audit and differs from the paper's AdamW-aware score.

## Synthetic image workflow

Generate a small dataset of geometric images:

```bash
python examples/image2000_correlation/generate_synthetic.py
```

The default output contains 8 images, 8 reference pairs, and 16 candidates with deterministic correctness labels. It checks data loading, scoring, and correlation reporting. It is a pipeline smoke test, not a reproduction of the paper's judge-labelled study.

Edit `model_path` and `dcp_path` in [the image configuration](../configs/image2000_correlation.example.toml). The template enables FSDP2. For a compatible model that needs to be sharded over eight GPUs:

```bash
python -m contrastive_is pipeline \
  --config configs/image2000_correlation.example.toml --dry-run

torchrun --standalone --nproc-per-node=8 -m contrastive_is pipeline \
  --config configs/image2000_correlation.example.toml
```

For a model that fits on one GPU, set `execution.fsdp2 = false` and run the same pipeline command with `python` instead of `torchrun`. Choose `checkpoint.profile` to match the intended trainable scope.

The template writes to `runs/synthetic_correlation_run`. Its optional correlation stage joins the scores with the generated labels. Recompute that analysis with:

```bash
python -m contrastive_is correlate \
  --scores runs/synthetic_correlation_run/score/ranked_scores.jsonl \
  --labels datasets/synthetic_correlation/quality_labels.jsonl \
  --out runs/synthetic_correlation_run/correlation_recomputed \
  --strict-population
```

Use new output directories for fresh runs. The dataset generator requires a new or empty directory. See [the image study example](../examples/image2000_correlation/README.md) for the alternate runner and external-data preparation.

## Reading the outputs

| Artifact, relative to the pipeline output directory | Contents |
|---|---|
| `q/` | Positive, negative, and difference reference gradients with provenance |
| `score/ranked_scores.jsonl` | Candidate records sorted by descending `ghost.cosine`, with `sample_id` as the score tie-breaker |
| `score/singlepass_audit.json` | Candidate counts, model-state fingerprint, preconditioning mode, and autograd-comparison errors |
| `completion.json` | Pipeline status and output locations |
| `correlation/correlation_summary.json` | Optional correlation statistics and confidence intervals |
| `correlation/CORRELATION_REPORT.md` | Optional readable report |

Each score row carries the candidate ID, cosine, inner product (`ghost.dot`), squared preconditioned-gradient norm (`ghost.gamma_sq`), token counts, and provenance. The output is a scoring table; it does not apply the paper's bucketed filter.

Verify the saved reference independently:

```bash
python -m contrastive_is verify-reference \
  --q-dir runs/synthetic_correlation_run/q
```

## Bucketed selection protocol

The paper's downstream selection step is not implemented in this release. To use the scoring output with your own selection pipeline, the manuscript specifies:

1. Assign each candidate to a task-category bucket using its source and task. Preserve this mapping and join it to scores by `sample_id`.
2. Audit the relation between influence scores and external correctness labels inside each bucket. In the paper, eight image buckets are ranked; the empty-prompt web-text bucket is left unranked.
3. Within a ranked bucket, sort whole samples by descending influence score. Break ties with a fixed random priority. This paper selection tie-breaker differs from the scorer's deterministic ID ordering.
4. Compute each bucket's quota as a fraction of its **model-input tokens**. Keep the ranked prefix whose cumulative token count is closest to the quota. Whole-sample rounding can place it slightly above or below the target.
5. Subsample unranked buckets and the rest of the training mixture at random to the same fraction.

The main MM-35B-A3B experiment uses a token fraction of 0.25 and applies influence filtering only to the image data. A single global top-quarter ranking or a quota based on sample count changes this protocol.

The image scoring reference contains 4,324 paired examples. The video scoring analysis uses 5,706 pairs: the image pairs plus 723 video-only and 659 audio-video pairs. These pairs and the paper's source-to-bucket mappings are not included in this repository.

## Paper results and experimental scope

The README reports results from the supplied November 2026 manuscript. Figure 1 is exported from its existing teaser figure. The public synthetic examples do not generate these measurements.

| Claim | Manuscript location | Interpretation |
|---|---|---|
| About 1.7× as many unfiltered updates to match filtered performance | Figure 1a; §4.2 | A fitted learning-curve estimate at the filtered 60-update score, averaged over 8 categories spanning 20 image benchmarks |
| Negative-to-positive correctness correlations in all six domains | Figure 1b; §3.2 | Direct-reference versus contrastive-reference scoring on judge-labelled image/video samples |
| Correlation rises from +0.07 to +0.15 with bucketing | §3.3 | Comparison on 1,581 labelled image samples; the bucketed statistic pools within-bucket percentile ranks |
| About 4%/9% lower image perplexity for half/quarter retention | §5 | MM-8B image-category perplexity averaged over 12 shared update counts from 10 to 120 |

The 1.7× result concerns optimizer updates to a target benchmark score. It does not include offline scoring cost in an end-to-end wall-clock comparison. The experiments score multiple modalities, while the midtraining filter is applied to image data.

The paper reports one training run per arm. In the dense-model study, the quarter-retention arm also excludes an object/point-marker sample pool, evaluation packing differs between arms, and fine-grained perception accounts for much of the aggregate image-perplexity gain. These results should be interpreted with those experimental differences in mind.

The manuscript also connects the contrastive reference to two-answer GRPO. Under its assumptions—binary rewards, per-answer length normalization, evaluation at the sampling policy, and no KL term—the GRPO ascent gradient is a negative scalar multiple of `q_diff`. The package computes offline influence scores; it does not run GRPO training.

Full reproduction of the paper additionally requires the MM-35B-A3B/MM-8B checkpoints and optimizer states, reference and candidate data, judge labels, bucket mappings, and midtraining/evaluation infrastructure. Those assets are outside this release. The [tiny MoE demo](../examples/end_to_end_hf_moe.py) provides a fully local example of the scoring computation.

## Validation

```bash
python -m pytest
python scripts/check_release.py
```

The tests cover scoring against per-sample autograd, checkpoint restoration, reference construction, data handling, and end-to-end execution. CUDA, Triton, and distributed checks depend on the available hardware and runtime. [CI configuration](../.github/workflows/ci.yml).

The separate `--require-license` release check requires a `LICENSE` file and `project.license` metadata. Those fields are currently absent.
