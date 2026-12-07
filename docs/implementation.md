# Implementation and API

[Back to the README](../README.md) · [Experiment guide](reproduction.md)

Technical details for the standalone `contrastive-is` scoring package.
The paper writes the contrastive reference as `q_delta`; the code uses `q_diff`.
Both denote the same difference, `q_plus - q_minus`.

## Mathematical Definition

1. **Contrastive Reference Direction ($q_{\text{diff}}$)**:
   $$q_+ = \frac{1}{M} \sum_{j=1}^M \nabla_\theta \mathcal{L}(x_j, y_j^+; \theta), \qquad q_- = \frac{1}{M} \sum_{j=1}^M \nabla_\theta \mathcal{L}(x_j, y_j^-; \theta), \qquad q_{\text{diff}} = q_+ - q_-$$

2. **AdamW Preconditioned Candidate Gradient ($\Gamma_i$)**:
   With bias-corrected second moment $\hat{v} = v / (1 - \beta_2^t)$ and numerical stabilizer $\epsilon$:
   $$\Gamma_i = P(g_i) = \frac{\nabla_\theta \mathcal{L}(z_i; \theta)}{\sqrt{\hat{v}} + \epsilon}$$

3. **Contrastive Influence Score (Cosine Similarity)**:
   $$\text{Influence}(z_i) = \frac{\langle \Gamma_i, q_{\text{diff}} \rangle}{\|\Gamma_i\|_2 \, \|q_{\text{diff}}\|_2}$$

## Efficient gradient statistics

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

## Related work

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


## Python API

The following sketch assumes a supported `model`, matching reference and
optimizer-state dictionaries `q` and `v`, packed model inputs, and a `loss_fn`
that sums the per-sample losses. Both the forward and backward passes must run
inside `collector.collect` so the hooks can capture activations. Packed
transformer inputs must isolate samples with an appropriate attention mask.
The pipeline handles this preparation; use the low-level API when integrating
your own model or loss.

```python
from contrastive_is import InfluenceCollector
from contrastive_is.oracle.definition import preconditioner_from_v

# Example for one optimizer group; use the checkpoint's actual hyperparameters.
precond = preconditioner_from_v(v, eps=1e-8, beta2=0.95, step=1000)

model.eval()
model.zero_grad(set_to_none=True)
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
        outputs = model(**packed_inputs)
        loss = loss_fn(outputs)
        loss.backward()
    cosines = stats.cosine_with_q_norm(collector.q_norm)
finally:
    collector.uninstall()
```

## Reported scoring throughput

The earlier repository README reported the following measurements for a
Qwen3.5-35B-A3B-based multimodal checkpoint:

| Scoring domain | Hardware | Reported tokens/s/GPU |
|---|---|---:|
| Image-text | 16 NVIDIA H20 GPUs | 465.1 |
| Video-text, with and without audio | 16 NVIDIA H20 GPUs | 717.9–751.2 |

The metric counts completed model-input positions once across each group of
four cooperating GPUs, divided by elapsed time and the 16-GPU allocation.
These are scoring-throughput measurements, separate from the paper's estimated
1.7× improvement in training-update efficiency. The benchmark logs and full
run configurations for these measurements are not included in this checkout.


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
