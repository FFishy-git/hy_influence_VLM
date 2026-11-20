# Contrastive Influence Scoring (`contrastive-is`)

Standalone single-checkpoint contrastive influence scoring for **Dense**, **Mixture-of-Experts (MoE)**, and **Multimodal VLM / MoE-VLM (Text / Image / Video)** Transformers in PyTorch.

**Publication is pending copyright-owner approval and a code license.**
See [PUBLICATION.md](PUBLICATION.md) for the release gate and artifact migration.
Third-party datasets are not included.

Given **one training checkpoint** $(\theta, v)$—containing model parameters $\theta$ and AdamW second-moment estimates $v$—and a **paired contrastive reference set** $\{(x_j, y_j^+, y_j^-)\}_{j=1}^M$, this package derives per-candidate influence rankings without materializing full parameter-shaped gradients per sample.

---

## Mathematical Definition

1. **Contrastive Reference Direction ($q_{\text{diff}}$)**:
   $$q_+ = \frac{1}{M} \sum_{j=1}^M \nabla_\theta \mathcal{L}(x_j, y_j^+; \theta), \qquad q_- = \frac{1}{M} \sum_{j=1}^M \nabla_\theta \mathcal{L}(x_j, y_j^-; \theta), \qquad q_{\text{diff}} = q_+ - q_-$$

2. **AdamW Preconditioned Candidate Gradient ($\Gamma_i$)**:
   With bias-corrected second moment $\hat{v} = v / (1 - \beta_2^t)$ and numerical stabilizer $\epsilon$:
   $$\Gamma_i = P(g_i) = \frac{\nabla_\theta \mathcal{L}(z_i; \theta)}{\sqrt{\hat{v}} + \epsilon}$$

3. **Contrastive Influence Score (Cosine Similarity)**:
   $$\text{Influence}(z_i) = \frac{\langle \Gamma_i, q_{\text{diff}} \rangle}{\|\Gamma_i\|_2 \, \|q_{\text{diff}}\|_2}$$

### Why Ghost Scoring?

**Ghost gradient statistics** compute per-sample gradient inner products and norms
from activations and backward derivatives without storing full-model gradients
for every sample. This engine combines ghost identities with bounded gradient
materialization; it is not a pure ghost-clipping implementation.

For a linear layer, $A_i$ contains sample $i$'s input activations, $D_i$ contains
its output loss derivatives, and its weight gradient is $G_i = D_i^\top A_i$.
$R_W$ is the fixed reference matrix, with candidate AdamW coordinate scales
folded into it when computing a preconditioned inner product.

- **Ghost inner products**: $\langle D_i^\top A_i, R_W \rangle = \sum_{t \in i} \langle D_t R_W, A_t \rangle$ avoids constructing $G_i$. Related gradient-factorization techniques appear in GREATS [2] and the ghost dot-product method of Wang et al. [3].
- **Ghost norms**: $\|D_i^\top A_i\|_F^2 = \sum_{t,u \in i} \langle A_t,A_u\rangle\langle D_t,D_u\rangle$ computes unpreconditioned squared norms using token Gram matrices (pairwise token inner products), tiled to bound memory. This is the sequential-layer identity used by ghost clipping [1].
- **Hybrid preconditioned statistics and MoE kernels**: General elementwise AdamW scaling does not preserve the simple Gram identity. Output-row gradient tiles compute the preconditioned dot product and norm together. Unpreconditioned MoE norms switch between bucketed Gram reductions for small expert/sample groups and per-layer gradient materialization for large groups. These are implementation choices, not claims that every statistic is gradient-free.
- **Set-level coverage & autograd oracle gate**: Every trainable in-scope parameter must be claimed by a verified sampler (`assert_coverage`), and initial batches are checked against an independent per-sample `torch.autograd.grad` oracle (`contrastive_is.oracle`).

### Related Work

The scoring objective is **optimizer-aware gradient alignment**, related to
TracIn's gradient-based attribution [4] and LESS's Adam-aware, cosine-normalized
data selection [5]. Here the reference is the preferred-minus-rejected mean
gradient at one checkpoint. The package does not implement TracIn's
training-path sum, LESS's projected gradient datastore, or In-Run Data Shapley's
value calculation [3].

Classical influence functions [6] provide background on training-data
attribution, but this score does not use an inverse Hessian (the inverse matrix
of second loss derivatives). Ghost statistics also do not imply differential
privacy; this package performs neither private gradient clipping nor noise
addition.

---

## Measured Throughput

Image-domain influence scoring achieved **465.1 tokens per second per GPU
(TPS/GPU) on 16 NVIDIA H20 GPUs** using a **Qwen3.5-35B-A3B-based multimodal
checkpoint**.

| Model | Scoring Domain | Hardware | Measured TPS/GPU |
|---|---|---|---:|
| Qwen3.5-35B-A3B-based multimodal checkpoint | Image-text | 16 NVIDIA H20 GPUs | **465.1** |
| Qwen3.5-35B-A3B-based multimodal checkpoint | Video-text (with and without audio) | 16 NVIDIA H20 GPUs | **717.9-751.2** |

TPS/GPU counts actual completed model-input positions once across each group of
four cooperating GPUs, divided by measured elapsed time and the 16-GPU allocation.

---

## Installation

```bash
pip install -e ".[hf,test]"
# Optional video decoding and Triton CUDA FP64 block reductions:
pip install -e ".[hf,video,triton]"
```

---

## Quick Start

### 1. Multimodal Smoke Test Or Authorized Study

See [the study example](examples/image2000_correlation/README.md). The local
generator produces original geometric images with deterministic labels, not a
5-judge real-data benchmark. Use authorized external data for research.
AdamW scoring requires matching optimizer state; without it, explicitly pass
`--unpreconditioned` to compute and label the identity-preconditioned variant.

```bash
python examples/image2000_correlation/generate_synthetic.py
# Use FSDP2 when the checkpoint needs sharding across GPUs:
torchrun --standalone --nproc-per-node=8 examples/image2000_correlation/run_study.py \
  --model /path/to/hf_moe_vlm \
  --dcp /path/to/matching_dcp_checkpoint \
  --fsdp2 \
  --profile moe_vlm_frozen_vision \
  --dtype bfloat16 \
  --dataset-dir datasets/synthetic_correlation \
  --out-dir runs/synthetic_correlation
```

Or edit checkpoint paths in the declarative TOML configuration:

```bash
torchrun --standalone --nproc-per-node=8 -m contrastive_is pipeline \
  --config configs/image2000_correlation.example.toml
```

### 2. Synthetic HuggingFace MoE Demo (Zero Network)

```bash
python3 examples/end_to_end_hf_moe.py
```

This builds a local `Qwen3MoeForCausalLM` checkpoint with populated `AdamW` second moments in PyTorch Distributed Checkpoint (DCP) format, computes `q_diff = q_plus - q_minus`, verifies bitwise-exact DCP subtraction, validates packed Ghost scoring against per-sample autograd, and writes `ranked_scores.jsonl`.

The toy training model is CPU-resident; the pipeline uses CUDA when available.
Set `CUDA_VISIBLE_DEVICES=""` for a CPU-only run.

### 3. Command-Line Interface

Command discovery uses the Python standard library only and does not initialize CUDA:

```bash
contrastive-is --help
contrastive-is pipeline --config configs/pipeline.example.toml --dry-run
contrastive-is verify-reference --q-dir ./runs/demo/q
contrastive-is correlate \
  --scores ./runs/synthetic_correlation/score/ranked_scores.jsonl \
  --labels ./datasets/synthetic_correlation/quality_labels.jsonl \
  --out ./runs/synthetic_correlation/correlation_recomputed \
  --strict-population
```

Pipeline planning and help use the standard library without importing PyTorch
or NumPy. Config data/output paths are relative to the TOML directory;
model/processor fields also accept Hub IDs. Prefix nonexistent relative local
model paths with `./` or `../` to distinguish them from Hub IDs.

### 4. Python API (Arbitrary PyTorch `nn.Module` or HuggingFace Model)

```python
from contrastive_is import InfluenceCollector
from contrastive_is.oracle.definition import preconditioner_from_v

# Given any PyTorch nn.Module, reference dict `q`, and AdamW second moments `v`:
precond = preconditioner_from_v(v, eps=1e-8, beta2=0.95, step=1000)

collector = InfluenceCollector(
    model,
    q=q,
    precond=precond,
    loss_denom_n=1.0,
    combined_stats=True,
).install()

try:
    # Pack boundaries tile [0, total_tokens), e.g. 2 samples of lengths 12 and 19:
    boundaries = [0, 12, 31]
    with collector.collect(sample_id="pack-0", boundaries=boundaries) as stats:
        loss.backward()
    cosines = stats.cosine_with_q_norm(collector.q_norm)
finally:
    collector.uninstall()
```

---

## Input JSONL Formats

Media paths in `"image"` and `"video"` parts may be absolute or relative to the `.jsonl` file's parent directory.

### Paired Contrastive Reference JSONL (`reference_pairs.jsonl`)

```json
{"sample_id": "pair-001", "positive": {"messages": [{"role": "user", "content": [{"type": "image", "image": "images/reference/img1.jpg"}, {"type": "text", "text": "What is shown?"}]}, {"role": "assistant", "content": "A red bicycle."}]}, "negative": {"messages": [{"role": "user", "content": [{"type": "image", "image": "images/reference/img1.jpg"}, {"type": "text", "text": "What is shown?"}]}, {"role": "assistant", "content": "A blue car."}]}}
```

### Candidate JSONL (`candidates.jsonl`)

```json
{"sample_id": "cand-001", "task_type": "qa", "messages": [{"role": "user", "content": [{"type": "image", "image": "images/candidates/c1.jpg"}, {"type": "text", "text": "Count the apples."}]}, {"role": "assistant", "content": "There are three apples."}]}
{"sample_id": "cand-002", "task_type": "caption", "messages": [{"role": "user", "content": [{"type": "image", "image": "images/candidates/c2.jpg"}]}, {"role": "assistant", "content": "Three red apples on a wooden table."}]}
```

---

## Repository Layout

| Module | Responsibility |
|---|---|
| `contrastive_is/engine/collector.py` | Hook-based `InfluenceCollector` (dense, `GroupedLinear`, HF `SparseMoeBlock`, 3-D `Experts`, Vision `Conv3d`/`pos_embed`, AC recompute) |
| `contrastive_is/engine/coverage.py` | Set-level module classification and `assert_coverage` gate |
| `contrastive_is/engine/samplers/` | Ghost inner-product & preconditioned norm kernels (`linear`, `grouped_expert_fast`, `embedding`, `norm`, `conv`, `small_param`, `reductions_triton`) |
| `contrastive_is/engine/dcp.py` | PyTorch DCP strict model restoration and bias-corrected AdamW `1/(sqrt(v_hat)+eps)` loading |
| `contrastive_is/engine/qload.py` | Reference loading, full-model fingerprint/scope checks, and resharding norm verification |
| `contrastive_is/oracle/definition.py` | Independent per-sample `torch.autograd.grad` reference implementation |
| `contrastive_is/models/` | `ModelProfile` (`default`, `moe_vlm_frozen_vision`), standalone MoE/norm modules, and HF CausalLM/VLM/Omni/FSDP2 loaders |
| `contrastive_is/data/` | Text/image/video JSONL validation, relative media resolution, pixel budgeting, and block-causal sequence packing |
| `contrastive_is/workflow/` | `build_contrastive_reference`, `verify_reference_dir`, `score_candidates`, `evaluate_correlation`, and `run_pipeline` |
| `examples/image2000_correlation/` | Synthetic media generator, private-source exporter, and multi-GPU study runner |
| `examples/end_to_end_hf_moe.py` | Runnable zero-network HuggingFace MoE + DCP end-to-end demonstration |
| `tests/` | CPU oracle tests, two-rank CPU smoke test, and opt-in CUDA/Triton/FSDP checks |

---

## Running Tests

```bash
pytest
```

The supported stack is Python 3.11+, PyTorch 2.10.x, and Transformers 4.57.x
(at least 4.57.1). NumPy and safetensors are direct runtime dependencies;
the test extra also installs SciPy. Dependency ranges intentionally follow
these tested API families. Run editable installation from a source checkout.

See [PUBLICATION.md](PUBLICATION.md) for GPU checks, source-archive verification,
licensing requirements, and reference schema migration.

---

## References

1. Xuechen Li, Florian Tramer, Percy Liang, and Tatsunori Hashimoto.
   [Large Language Models Can Be Strong Differentially Private Learners](https://openreview.net/forum?id=bVuP3ltATMz).
   ICLR 2022. Ghost clipping and sequential-layer gradient norms.
2. Jiachen T. Wang, Tong Wu, Dawn Song, Prateek Mittal, and Ruoxi Jia.
   [GREATS: Online Selection of High-Quality Data for LLM Training in Every Iteration](https://openreview.net/forum?id=232VcN8tSx).
   NeurIPS 2024. Efficient gradient inner products for online data selection.
3. Jiachen T. Wang, Prateek Mittal, Dawn Song, and Ruoxi Jia.
   [Data Shapley in One Training Run](https://openreview.net/forum?id=HD6bWcj87Y).
   ICLR 2025. Ghost dot-products; see Section 4.2 and Appendix D.1.
4. Garima Pruthi, Frederick Liu, Satyen Kale, and Mukund Sundararajan.
   [Estimating Training Data Influence by Tracing Gradient Descent](https://proceedings.neurips.cc/paper/2020/hash/e6385d39ec9394f2f3a354d9d2b88eec-Abstract.html).
   NeurIPS 2020. TracIn gradient-based training-data attribution.
5. Mengzhou Xia, Sadhika Malladi, Suchin Gururangan, Sanjeev Arora, and Danqi Chen.
   [LESS: Selecting Influential Data for Targeted Instruction Tuning](https://proceedings.mlr.press/v235/xia24c.html).
   ICML 2024. Optimizer-aware gradient similarity for data selection.
6. Pang Wei Koh and Percy Liang.
   [Understanding Black-box Predictions via Influence Functions](https://proceedings.mlr.press/v70/koh17a.html).
   ICML 2017. Classical influence-function background.
