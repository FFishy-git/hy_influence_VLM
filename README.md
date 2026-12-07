# Contrastive Influence Score for Improving Midtraining on Multimodal Understanding

Code accompanying the paper, providing a standalone PyTorch implementation of **contrastive influence scoring** for dense and mixture-of-experts (MoE) transformers, including vision-language models.

**Paper status:** Preparing for submission. Public paper link and citation metadata are pending.

[Overview](#overview) · [Results](#results-from-the-paper) · [Quick start](#quick-start) · [Experiments](docs/reproduction.md) · [API and implementation](docs/implementation.md)

## Overview

Selecting useful training samples can make multimodal midtraining more efficient. However, a sample's gradient can align with high-quality reference data because it shares the same media, prompt, or answer format. Our method contrasts correct and corrupted answers to isolate a more useful reference direction, then selects data within task categories to preserve the training mixture.

![Paper Figure 1: filtered midtraining reaches image-benchmark performance in fewer updates, and contrastive reference gradients turn quality correlations positive across six multimodal domains.](docs/assets/teaser.png)

*Left: image-benchmark performance during midtraining. Right: correlation between influence scores and judged correctness. Results are from the manuscript; see the experimental scope below.*

The paper combines two ideas:

1. **Contrastive influence scoring.** Pair each correct reference answer with a corrupted answer that keeps the same media, prompt, and output format. Subtract their mean gradients to reduce the shared bias, then score each candidate by its gradient alignment with this contrastive reference.
2. **Bucketed filtering.** Rank candidates within task-category buckets and retain the same fraction of each bucket's model-input tokens. This preserves category proportions up to whole-sample rounding. The paper audits score–quality agreement and randomly subsamples buckets that are left unranked.

Given a fixed checkpoint, the reference and score are

$$
\begin{aligned}
q_\Delta &= \frac{1}{M}\sum_{j=1}^{M}
\left[\nabla_\theta \mathcal{L}(x_j,y_j^+) - \nabla_\theta \mathcal{L}(x_j,y_j^-)\right], \\
\mathrm{IS}(i) &= \frac{\langle P\nabla_\theta\mathcal{L}(z_i),q_\Delta\rangle}
{\|P\nabla_\theta\mathcal{L}(z_i)\|_2\,\|q_\Delta\|_2}.
\end{aligned}
$$

Here $P$ is the fixed AdamW preconditioner from the same checkpoint. Higher scores indicate stronger alignment with reducing the correct-minus-corrupted reference loss. The implementation calls $q_\Delta$ `q_diff`. See [the implementation guide](docs/implementation.md#mathematical-definition) for optimizer scaling and efficient gradient statistics.

## Results from the paper

| Experiment | Reported result |
|---|---|
| MM-35B-A3B midtraining, 20 image benchmarks across 8 categories | The fitted unfiltered curve needs **about 1.7× as many updates** to match the filtered run at 60 updates. |
| Quality ranking across 6 image/video domains | Correctness correlations change from **−0.27 to −0.03** with the direct reference to **+0.06 to +0.24** with the contrastive reference. |
| Bucketed ranking, 1,581 labelled image samples | Correctness correlation rises from **+0.07** image-wide to **+0.15** using within-bucket percentile ranks. |
| MM-8B dense-model ablation | Keeping the top half or quarter yields **about 4% or 9% lower image benchmark perplexity**, respectively, averaged over shared update counts. |

The 1.7× figure is a learning-curve estimate of **update efficiency**; it does not measure scoring throughput or total wall-clock savings. Midtraining experiments apply influence filtering to image data. Each training arm is a single run, and the dense-model comparison also differs in data exclusions and evaluation packing. [Experimental details and limitations](docs/reproduction.md#paper-results-and-experimental-scope).

## What is included

| Component | Available in this repository |
|---|---|
| Contrastive reference construction and AdamW-aware candidate scoring | Yes, with checkpoint and parameter-coverage checks |
| Efficient gradient statistics | Dense and MoE samplers, sequence packing, and FSDP2 execution |
| Correctness checks | Reference-subtraction verification and comparison with per-sample autograd |
| Quality analysis | Spearman/Pearson correlations, bootstrap intervals, and score-bin summaries |
| Runnable examples | A self-contained tiny MoE demo and a synthetic image workflow |
| Paper checkpoints, optimizer states, training data, reference pairs, and judge labels | Not included |
| Paper bucketed selection, midtraining, and benchmark-evaluation pipeline | Not included; the selection protocol is documented in the [experiment guide](docs/reproduction.md#bucketed-selection-protocol) |

The public examples exercise the scoring workflow. Reproducing the paper's benchmark tables additionally requires its experimental assets and training/evaluation setup.

## Quick start

Use **Python 3.11 or 3.13**, the versions in the repository's CI matrix. The package requires Python 3.11+, PyTorch 2.10.x, and Transformers 4.57.x for HuggingFace models.

```bash
git clone https://github.com/FFishy-git/hy_influence_VLM.git
cd hy_influence_VLM
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[hf,test]"
```

### Run the self-contained MoE demo

```bash
CUDA_VISIBLE_DEVICES="" python examples/end_to_end_hf_moe.py \
  --work-dir runs/moe_demo
```

After dependencies are installed, this CPU demo needs no network access or downloaded checkpoint. It creates a tiny Qwen3 MoE model, takes a few AdamW steps, saves the model and optimizer state, builds a contrastive reference, and ranks four synthetic text candidates. It verifies the reference subtraction and compares scores against per-sample autograd.

Inspect the resulting files:

```text
runs/moe_demo/pipeline_out/
├── q/                         # Positive, negative, and contrastive reference artifacts
├── score/
│   ├── ranked_scores.jsonl     # Descending score order; score is ghost.cosine
│   └── singlepass_audit.json   # Coverage, model-state, and numerical checks
└── completion.json            # Pipeline summary
```

Use a new work directory for a fresh run. For optional video decoding or Triton kernels, see [installation options](docs/reproduction.md#installation-options).

### Score your own data

Prepare a model directory, a matching PyTorch Distributed Checkpoint (DCP) with AdamW optimizer state, paired references, and candidate JSONL. Edit the paths in [the pipeline configuration](configs/pipeline.example.toml), then run:

```bash
python -m contrastive_is pipeline \
  --config configs/pipeline.example.toml --dry-run

python -m contrastive_is pipeline \
  --config configs/pipeline.example.toml
```

The dry run prints resolved paths without loading a model. Data and output paths are relative to the TOML file. Model fields also accept HuggingFace Hub IDs.

For image data, start with [the synthetic image workflow](docs/reproduction.md#synthetic-image-workflow) and [its configuration](configs/image2000_correlation.example.toml). It supports multiple GPUs through FSDP2 and requires a compatible model checkpoint. See [input formats](docs/implementation.md#input-jsonl-formats) for text, image, and video records.

**AdamW state matters:** the paper's score uses optimizer state from the scoring checkpoint. A base model without that state can run with explicit identity preconditioning, but computes a different score. [Checkpoint requirements](docs/reproduction.md#checkpoint-requirements).

## Documentation

| Resource | Contents |
|---|---|
| [Experiment guide](docs/reproduction.md) | Checkpoint requirements, image workflow, outputs, and the paper's selection protocol |
| [Implementation and API](docs/implementation.md) | Equations, gradient statistics, Python API, JSONL formats, module map, and references |
| [Image study example](examples/image2000_correlation/README.md) | Dataset preparation and multi-GPU study runner |
| [Configuration templates](configs/) | Text and multimodal pipeline settings |
| [Tests](tests/) | Autograd comparisons, end-to-end tests, and distributed/CUDA checks |

Run the tests after installing the test dependencies:

```bash
python -m pytest
python scripts/check_release.py
```

## Citation

The manuscript is being prepared for submission. A public paper link and BibTeX entry will be added when citation metadata is available.

## Acknowledgments

The implementation builds on PyTorch and HuggingFace Transformers. The scoring formulation is related to LESS and TracIn; efficient gradient statistics build on ghost clipping and ghost dot-product identities. See [references and distinctions](docs/implementation.md#references).

## License

A code license has not yet been specified. Paper checkpoints and third-party datasets are not distributed with this repository.
