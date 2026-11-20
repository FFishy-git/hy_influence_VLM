"""Ghost influence collector: accumulate per-sample ``<P(g_i), q>`` and ``||P(g_i)||^2``
from forward/backward hooks without materializing full model gradients per sample.

Supports:
- Dense layers (``nn.Linear``, ``nn.Embedding``, ``LayerNorm``, ``RMSNorm``,
  ``MoeRMSNormGated``, ``Conv1d/2d/3d``, ``ChunkWiseLinear``)
- Fused MoE layers (``GroupedLinear`` + ``MoEDispatcher.dispatch_postprocess``)
- Standard HuggingFace ``SparseMoeBlock`` layers (``Qwen2Moe``, ``Qwen3Moe``,
  ``Mixtral`` per-expert ``ModuleList`` with ``gate`` top-k routing)
- Nonlinear small parameters (``GatedDeltaNet``, ``MoEGate``) via per-sample
  autograd or single-sample native parameter hooks
- Activation checkpointing (both reentrant and non-reentrant recomputation)
- Optional same-backward native ``param.grad`` oracle verification
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.distributed.tensor import DTensor

from contrastive_is.engine.coverage import (
    Kind,
    assert_coverage,
    build_coverage,
    classify_module,
)
from contrastive_is.engine.qload import replication_factor
from contrastive_is.engine.reference_cache import SmallReferenceCache
from contrastive_is.engine.reference_storage import CPUReferenceShard
from contrastive_is.engine.samplers.conv import conv_dot, conv_norm2
from contrastive_is.engine.samplers.embedding import (
    embedding_dot,
    embedding_norm2,
    embedding_preconditioned_norm2,
)
from contrastive_is.engine.samplers.grouped_expert_fast import (
    grouped_expert_dot_fast,
    grouped_expert_norm2_fast,
    grouped_expert_preconditioned_norm2_fast,
    grouped_expert_preconditioned_stats_fast,
    sharded_single_sample_stats,
)
from contrastive_is.engine.samplers.linear import (
    linear_dot,
    linear_norm2,
    linear_preconditioned_norm2,
    linear_preconditioned_stats,
)
from contrastive_is.engine.samplers.norm import (
    gated_rmsnorm_stats,
    layernorm_stats,
    rmsnorm_stats,
)
from contrastive_is.engine.samplers.reductions import (
    native_parameter_stats,
    paired_stats,
)
from contrastive_is.engine.samplers.small_param import (
    per_sample_param_grads,
    small_param_dot,
    small_param_norm2,
)
from contrastive_is.models.loader import strip_checkpoint_wrappers
from contrastive_is.models.profile import DEFAULT_PROFILE, ModelProfile

canonical_name = strip_checkpoint_wrappers


@dataclass
class SampleStats:
    """Accumulated influence statistics ``dot`` and ``gamma_sq`` for one pack."""

    sample_id: str = ""
    num_samples: int = 1
    dot: list[float] = field(default_factory=list)
    gamma_sq: list[float] = field(default_factory=list)
    n_modules: int = 0
    seen_parameters: set[str] = field(default_factory=set)
    defer_cuda: bool = False
    _partials: dict[Any, Any] = field(default_factory=dict, repr=False)
    record_components: bool = False
    components: dict[str, list[list[float]]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.dot:
            self.dot = [0.0] * self.num_samples
        if not self.gamma_sq:
            self.gamma_sq = [0.0] * self.num_samples

    def _add(
        self, target: list[float], values: Tensor | float, offset: int = 0
    ) -> None:
        if (
            self.defer_cuda
            and isinstance(values, Tensor)
            and values.is_cuda
            and (target is self.dot or target is self.gamma_sq)
        ):
            flat = values.detach().reshape(-1)
            if offset + flat.numel() > len(target):
                raise RuntimeError("sample count mismatch in deferred accumulator")
            stream = torch.cuda.current_stream(values.device)
            which = "dot" if target is self.dot else "gamma_sq"
            key = (which, values.device.index, stream.cuda_stream)
            if key not in self._partials:
                self._partials[key] = (
                    stream,
                    torch.zeros(
                        self.num_samples, dtype=torch.float64, device=values.device
                    ),
                )
            self._partials[key][1][offset : offset + flat.numel()].add_(flat)
            return

        flat_list = (
            values.detach().reshape(-1).tolist()
            if isinstance(values, Tensor)
            else [float(values)]
        )
        if offset + len(flat_list) > len(target):
            raise RuntimeError(
                f"sample count mismatch: adding {len(flat_list)} values at offset "
                f"{offset} into vector of length {len(target)}"
            )
        for k, v in enumerate(flat_list):
            target[offset + k] += v

    def flush(self) -> None:
        """Synchronize deferred per-stream CUDA accumulators onto CPU."""
        for (which, _, _), (producer, partial) in self._partials.items():
            consumer = torch.cuda.current_stream(partial.device)
            consumer.wait_stream(producer)
            partial.record_stream(consumer)
            target = getattr(self, which)
            for index, value in enumerate(partial.tolist()):
                target[index] += value
        self._partials.clear()

    def add_dot(self, values: Tensor | float, offset: int = 0) -> None:
        self._add(self.dot, values, offset)

    def add_gamma_sq(self, values: Tensor | float, offset: int = 0) -> None:
        self._add(self.gamma_sq, values, offset)

    def record_component(
        self,
        name: str,
        dot: Tensor | float,
        norm: Tensor | float,
        offset: int = 0,
    ) -> None:
        if not self.record_components:
            return
        key = (
            name.rsplit(".", 1)[0]
            if name.endswith((".weight", ".bias"))
            else ("" if name in ("weight", "bias") else name)
        )
        values = self.components.setdefault(
            key, [[0.0] * self.num_samples, [0.0] * self.num_samples]
        )
        self._add(values[0], dot, offset)
        self._add(values[1], norm, offset)

    def cosine_with_q_norm(self, q_norm: float) -> list[float]:
        self.flush()
        out: list[float] = []
        for d, g in zip(self.dot, self.gamma_sq):
            denom = (g**0.5) * q_norm
            out.append(0.0 if denom <= 0.0 else d / denom)
        return out

    def dot_tensor(self) -> Tensor:
        self.flush()
        return torch.tensor(self.dot, dtype=torch.float64)

    def gamma_sq_tensor(self) -> Tensor:
        self.flush()
        return torch.tensor(self.gamma_sq, dtype=torch.float64)

    def cosine_tensor(self, q_norm: float) -> Tensor:
        return torch.tensor(self.cosine_with_q_norm(q_norm), dtype=torch.float64)


class InfluenceCollector:
    """Hook-based Ghost collector for single-sample and packed-sequence scoring."""

    def __init__(
        self,
        model: nn.Module,
        *,
        q: dict[str, Any],
        precond: dict[str, Any] | None,
        loss_denom_n: float | None = None,
        profile: ModelProfile = DEFAULT_PROFILE,
        single_sample_native: bool = False,
        match_native_gradient_dtype: bool = False,
        combined_stats: bool = False,
        tensorcore_wgrad: bool = False,
        defer_stats: bool = False,
        fused_reductions: bool = False,
        wgrad_pad16: bool = False,
        cache_small_references: bool = False,
    ) -> None:
        if loss_denom_n is None:
            raise ValueError(
                "loss_denom_n must be passed explicitly to record the loss denominator"
            )
        if loss_denom_n <= 0:
            raise ValueError(f"loss_denom_n must be positive, got {loss_denom_n!r}")

        self._model = model
        self._profile = profile
        self._loss_denom_n = float(loss_denom_n)
        self._single_sample_native = single_sample_native
        self._match_native_gradient_dtype = match_native_gradient_dtype
        self._combined_stats = combined_stats
        self._tensorcore_wgrad = tensorcore_wgrad
        self._defer_stats = defer_stats
        self._fused_reductions = fused_reductions
        self._wgrad_pad16 = wgrad_pad16

        self._q = {
            canonical_name(k): v
            for k, v in q.items()
            if k not in ("_meta", "_mmap_handle")
        }
        self._precond = (
            {canonical_name(k): v for k, v in precond.items()}
            if precond is not None
            else None
        )
        self.reference_cache: SmallReferenceCache | None = None
        if cache_small_references:
            references = {f"{name}/q": t for name, t in self._q.items()}
            references.update(
                {f"{name}/scale": t for name, t in (self._precond or {}).items()}
            )
            self.reference_cache = SmallReferenceCache(references)

        self.native_oracle = False
        self.oracle_stats: SampleStats | None = None
        self.eps_scale_threshold: float | None = None
        self.oracle_eps_stats: SampleStats | None = None

        self._handles: list[Any] = []
        self._active: SampleStats | None = None
        self._boundaries: list[int] = []
        self._recompute_stacks: dict[int, list[Any]] = defaultdict(list)
        self._gated_gates: dict[int, Tensor] = {}
        self._routing: dict[int, tuple[Tensor, Tensor, int | None]] = {}
        self._wrapped_dispatchers: list[tuple[Any, str, Any]] = []
        self._hf_expert_owner: dict[int, tuple[int, int]] = {}
        self._hf_expert_tokens: dict[tuple[int, int], Tensor] = {}
        self._lm_head_module: nn.Module | None = None
        self._small_param_modules: dict[str, nn.Module] = {}
        self._gradient_dtypes: dict[str, torch.dtype] = {}
        self._native_handles: dict[int, Any] = {}
        self._native_targets: dict[str, None] = {}

        self._coverage = build_coverage(
            model,
            in_scope=profile.in_scoring_scope,
            allow_shared_parameters=single_sample_native,
        )
        assert_coverage(self._coverage)

        q_norm_sq = sum(
            float(
                (t.to_local() if hasattr(t, "to_local") else t)
                .detach()
                .double()
                .square()
                .sum()
            )
            / replication_factor(t)
            for t in self._q.values()
        )
        if torch.distributed.is_initialized():
            first_param = next(model.parameters(), None)
            dev = (
                torch.device("cuda", torch.cuda.current_device())
                if torch.distributed.get_backend() == "nccl"
                else (first_param.device if first_param is not None else torch.device("cpu"))
            )
            buf = torch.tensor(q_norm_sq, dtype=torch.float64, device=dev)
            torch.distributed.all_reduce(buf)
            q_norm_sq = float(buf)
        self.q_norm: float = q_norm_sq**0.5

    def _record_consumers(self, *tensors: Any) -> None:
        if self._defer_stats:
            for tensor in tensors:
                if isinstance(tensor, DTensor):
                    tensor = tensor.to_local()
                if isinstance(tensor, Tensor) and tensor.is_cuda:
                    tensor.record_stream(torch.cuda.current_stream(tensor.device))

    def install(self) -> InfluenceCollector:
        """Register forward/backward hooks on ``model``."""
        if self._handles:
            raise RuntimeError("already installed; call uninstall() first")
        self._install_hooks()
        return self

    def uninstall(self) -> None:
        """Remove all hooks and restore wrapped dispatcher methods."""
        for h in self._handles:
            h.remove()
        self._handles.clear()
        if self._lm_head_module is not None:
            for attr in ("_ghost_chunk_observer", "_ghost_sample_boundaries"):
                if hasattr(self._lm_head_module, attr):
                    setattr(self._lm_head_module, attr, None)
        for module, attr, original in self._wrapped_dispatchers:
            setattr(module, attr, original)
        self._wrapped_dispatchers.clear()
        self._routing.clear()
        self._hf_expert_owner.clear()
        self._hf_expert_tokens.clear()
        self._lm_head_module = None
        self._small_param_modules.clear()
        self._recompute_stacks.clear()
        self._gated_gates.clear()
        self._gradient_dtypes.clear()
        self._native_targets.clear()
        self._active = None

    @contextmanager
    def collect(self, *, sample_id: str, boundaries: list[int]):
        """Context manager accumulating ``SampleStats`` over one ``loss.backward()``."""
        if self._active is not None:
            raise RuntimeError("nested collect() calls are not supported")
        num_samples = len(boundaries) - 1
        if self._single_sample_native and num_samples != 1:
            raise ValueError("native fallback requires exactly one logical sample")
        stats = SampleStats(
            sample_id=sample_id,
            num_samples=num_samples,
            record_components=self.native_oracle,
            defer_cuda=self._defer_stats,
        )
        self._routing.clear()
        self._hf_expert_tokens.clear()
        self._gradient_dtypes.clear()
        self._active = stats
        self.oracle_stats = (
            SampleStats(
                sample_id=sample_id, num_samples=num_samples, record_components=True
            )
            if self.native_oracle
            else None
        )
        self.oracle_eps_stats = (
            SampleStats(sample_id=sample_id, num_samples=num_samples)
            if self.native_oracle and self.eps_scale_threshold is not None
            else None
        )
        self._boundaries = boundaries
        if self._lm_head_module is not None:
            self._lm_head_module._ghost_sample_boundaries = boundaries  # type: ignore[attr-defined]
        failed = False
        try:
            yield stats
            stats.flush()
        except BaseException:
            failed = True
            raise
        finally:
            stale = {mid: s for mid, s in self._recompute_stacks.items() if s}
            self._active = None
            self._boundaries = []
            self._routing.clear()
            self._hf_expert_tokens.clear()
            for handle in self._native_handles.values():
                handle.remove()
            self._native_handles.clear()
            self._recompute_stacks.clear()
            if stale and not failed:
                raise RuntimeError(
                    f"stale AC recompute stacks after sample {sample_id!r}: "
                    f"{len(stale)} module(s) fired pre_hook without backward_hook"
                )

    def accumulate_small_params(
        self,
        *,
        sample_losses: Callable[[int], Tensor],
        num_samples: int,
    ) -> None:
        """Accumulate statistics for ``SMALL_PARAM`` modules via per-sample autograd."""
        if self._active is None:
            raise RuntimeError(
                "accumulate_small_params() must be called inside collect()"
            )
        if not self._small_param_modules:
            return

        stats = self._active
        for mod_name, module in self._small_param_modules.items():
            small_params = [
                p for p in module.parameters(recurse=False) if p.requires_grad
            ]
            if not small_params:
                continue
            grads = per_sample_param_grads(small_params, sample_losses, num_samples)
            refs: list[Tensor] = []
            scales: list[Tensor | None] = []
            canon_mod = canonical_name(mod_name)
            for p in small_params:
                rel = next(
                    n
                    for n, cand in module.named_parameters(recurse=False)
                    if cand is p
                )
                pname = f"{canon_mod}.{rel}" if canon_mod else rel
                q_t = self._q.get(pname)
                if q_t is None:
                    continue
                full_q = self._full(q_t)
                assert full_q is not None
                refs.append(full_q)
                if self._precond is not None:
                    v = self._precond.get(pname)
                    scales.append(self._full(v) if v is not None else None)
                else:
                    scales.append(None)

            if not refs:
                continue

            dot_t = small_param_dot(grads, refs)
            has_scale = any(s is not None for s in scales)
            norm_t = small_param_norm2(
                grads,
                scales=scales if has_scale else None,
            )
            stats.add_dot(dot_t)
            stats.add_gamma_sq(norm_t)
            stats.n_modules += 1

    def _install_sparse_moe_blocks(self) -> None:
        """Detect standard HuggingFace SparseMoeBlock modules and record top-k token routing."""
        for _, block in self._model.named_modules():
            experts = getattr(block, "experts", None)
            gate = getattr(block, "gate", None)
            top_k = getattr(
                block, "top_k", getattr(block, "num_experts_per_tok", None)
            )
            if (
                not isinstance(experts, nn.ModuleList)
                or not isinstance(gate, nn.Module)
                or top_k is None
            ):
                continue
            block_id = id(block)
            num_experts = len(experts)

            def _on_gate(
                _gate_mod: nn.Module,
                _inputs: Any,
                output: Any,
                *,
                _bid: int = block_id,
                _topk: int = int(top_k),
                _n_exp: int = num_experts,
            ) -> None:
                if self._active is None or not isinstance(output, Tensor):
                    return
                logits = output.detach().reshape(-1, output.shape[-1])
                routing_weights = F.softmax(logits, dim=-1, dtype=torch.float32)
                _, selected = torch.topk(routing_weights, _topk, dim=-1)
                expert_mask = F.one_hot(selected, num_classes=_n_exp).permute(2, 1, 0)
                for e_idx in range(_n_exp):
                    _, top_x = torch.where(expert_mask[e_idx])
                    self._hf_expert_tokens[(_bid, e_idx)] = top_x

            self._handles.append(gate.register_forward_hook(_on_gate))
            for e_idx, expert_mod in enumerate(experts):
                for sub in expert_mod.modules():
                    if isinstance(sub, nn.Linear):
                        self._hf_expert_owner[id(sub)] = (block_id, e_idx)

    def _install_hooks(self) -> None:
        self._install_dispatchers()
        self._install_sparse_moe_blocks()

        for mod_name, module in self._model.named_modules():
            direct_params = [
                (n, p)
                for n, p in module.named_parameters(recurse=False)
                if p is not None and p.requires_grad
            ]
            if not direct_params:
                continue

            kind = classify_module(module, mod_name)
            if kind is None:
                continue

            if self._single_sample_native and kind not in (
                Kind.LINEAR,
                Kind.GROUPED_EXPERT,
            ):
                for pname, _ in direct_params:
                    name = canonical_name(f"{mod_name}.{pname}" if mod_name else pname)
                    if name in self._q:
                        self._native_targets[name] = None
                continue

            if kind == Kind.LM_HEAD:
                self._install_lm_head(mod_name, module)
                continue

            if kind == Kind.GROUPED_EXPERT:
                self._install_grouped_expert(mod_name, module)
                continue

            if kind == Kind.FUSED_EXPERTS_3D:
                self._install_fused_experts_3d(mod_name, module)
                continue

            if kind == Kind.SMALL_PARAM:
                self._small_param_modules[mod_name] = module
                continue

            if kind == Kind.GATED_RMSNORM:

                def _gate_pre(
                    _this_mod: nn.Module, inputs: Any, *, _mid: int = id(module)
                ) -> None:
                    if self._active is not None and len(inputs) >= 2:
                        self._gated_gates[_mid] = inputs[1].detach()

                self._handles.append(module.register_forward_pre_hook(_gate_pre))

            hf_owner = self._hf_expert_owner.get(id(module))
            checkpointed = "_checkpoint_wrapped_module" in mod_name

            if checkpointed:

                def _recompute_pre(
                    _this_mod: nn.Module,
                    inputs: Any,
                    *,
                    _mid: int = id(module),
                    _hf: tuple[int, int] | None = hf_owner,
                ) -> None:
                    if (
                        self._active is not None
                        and inputs
                        and torch._C._current_graph_task_id() >= 0
                    ):
                        top_x = (
                            self._hf_expert_tokens.get(_hf) if _hf is not None else None
                        )
                        self._recompute_stacks[_mid].append(
                            (
                                inputs[0].detach(),
                                top_x.clone() if top_x is not None else None,
                            )
                        )

                self._handles.append(module.register_forward_pre_hook(_recompute_pre))

                def _backward(
                    this_mod: nn.Module,
                    _grad_in: Any,
                    grad_out: Any,
                    *,
                    _name: str = mod_name,
                    _kind: Kind = kind,
                    _mid: int = id(module),
                ) -> None:
                    if self._active is None:
                        return
                    stack = self._recompute_stacks.get(_mid)
                    if not stack:
                        raise RuntimeError(f"missing AC recompute activation for {_name}")
                    if not grad_out or not isinstance(grad_out[0], Tensor):
                        raise RuntimeError(f"missing output gradient for {_name}")
                    act, top_x = stack.pop()
                    if top_x is not None and len(self._boundaries) > 2:
                        self._dispatch_hf_expert_linear(
                            _name, this_mod, act, grad_out[0].detach(), top_x
                        )
                    else:
                        self._dispatch(
                            _name, this_mod, _kind, act, grad_out[0].detach()
                        )

                self._handles.append(module.register_full_backward_hook(_backward))
            else:

                def _forward(
                    this_mod: nn.Module,
                    inputs: Any,
                    output: Any,
                    *,
                    _name: str = mod_name,
                    _kind: Kind = kind,
                    _hf: tuple[int, int] | None = hf_owner,
                ) -> None:
                    if self._active is None or not inputs:
                        return
                    if not isinstance(output, Tensor):
                        return
                    if not output.requires_grad:
                        output.requires_grad_(True)
                    captured = inputs[0].detach()
                    top_x = self._hf_expert_tokens.get(_hf) if _hf is not None else None
                    if top_x is not None:
                        top_x = top_x.clone()

                    def _out_grad(grad: Tensor) -> None:
                        if top_x is not None and len(self._boundaries) > 2:
                            self._dispatch_hf_expert_linear(
                                _name, this_mod, captured, grad.detach(), top_x
                            )
                        else:
                            self._dispatch(
                                _name, this_mod, _kind, captured, grad.detach()
                            )

                    output.register_hook(_out_grad)

                self._handles.append(module.register_forward_hook(_forward))

        if self._single_sample_native or self.native_oracle:
            self._install_native_parameter_hooks()

    def _install_native_parameter_hooks(self) -> None:
        for mod_name, module in self._model.named_modules():

            def capture_native(
                this_mod: nn.Module, _inputs: Any, *, prefix: str = mod_name
            ) -> None:
                if self._active is None:
                    return
                for relative, param in this_mod.named_parameters():
                    name = canonical_name(
                        f"{prefix}.{relative}" if prefix else relative
                    )
                    if name in self._q and not isinstance(param, DTensor):
                        self._gradient_dtypes[name] = param.dtype
                    if (
                        name not in self._native_targets
                        and not (self.native_oracle and name in self._q)
                    ) or isinstance(param, DTensor):
                        continue
                    if not param.requires_grad or id(param) in self._native_handles:
                        continue

                    def on_grad(gradient: Tensor, *, pname: str = name) -> None:
                        if self._active is None:
                            return
                        target = (
                            self.oracle_stats if self.native_oracle else self._active
                        )
                        assert target is not None
                        if pname in target.seen_parameters:
                            raise RuntimeError(f"repeated native gradient for {pname}")
                        if self._match_native_gradient_dtype:
                            g = gradient.detach()
                            q_ref = self._q[pname]
                            scale = self._precond[pname] if self._precond else None
                            self._record_consumers(gradient, q_ref, scale)
                            dot, norm2 = native_parameter_stats(
                                g,
                                q_ref,
                                scale,
                                fused=self._fused_reductions and not self.native_oracle,
                            )
                        else:
                            g = gradient.detach().to(
                                torch.float64
                                if gradient.dtype == torch.float64
                                else torch.float32
                            )
                            q_ref = self._full(self._q[pname])
                            assert q_ref is not None
                            scale = (
                                self._full(self._precond[pname])
                                if self._precond and pname in self._precond
                                else None
                            )
                            self._record_consumers(gradient, q_ref, scale)
                            if scale is not None:
                                g = g * scale.to(device=g.device, dtype=g.dtype)
                            if self._fused_reductions:
                                d, n = paired_stats(g, q_ref, fused=True)
                                dot, norm2 = d[0], n[0]
                            else:
                                dot = (
                                    g.double()
                                    * q_ref.to(device=g.device, dtype=torch.float64)
                                ).sum()
                                norm2 = g.double().square().sum()

                        if self.native_oracle and self.oracle_stats is not None:
                            self.oracle_stats.add_dot(dot)
                            self.oracle_stats.add_gamma_sq(norm2)
                            self.oracle_stats.seen_parameters.add(pname)
                            self.oracle_stats.record_component(pname, dot, norm2)
                            if (
                                self.oracle_eps_stats is not None
                                and scale is not None
                                and self.eps_scale_threshold is not None
                            ):
                                q_full = self._full(self._q[pname])
                                s_full = self._full(scale)
                                assert q_full is not None and s_full is not None
                                s_dev = s_full.to(device=g.device)
                                q_dev = q_full.to(device=g.device)
                                mask = s_dev >= self.eps_scale_threshold
                                scaled = (
                                    g.to(
                                        torch.float64
                                        if g.dtype == torch.float64
                                        else torch.float32
                                    )
                                    * s_dev
                                    if self._match_native_gradient_dtype
                                    else g
                                )
                                self.oracle_eps_stats.add_dot(
                                    (scaled.double() * q_dev.double() * mask).sum()
                                )
                                self.oracle_eps_stats.add_gamma_sq(
                                    (scaled.double().square() * mask).sum()
                                )
                        if pname in self._native_targets:
                            if (
                                self._match_native_gradient_dtype
                                and self.native_oracle
                                and self._fused_reductions
                            ):
                                dot, norm2 = native_parameter_stats(
                                    g, self._q[pname], scale, fused=True
                                )
                            self._active.add_dot(dot)
                            self._active.add_gamma_sq(norm2)
                            self._active.seen_parameters.add(pname)
                            self._active.record_component(pname, dot, norm2)
                            self._active.n_modules += 1

                    self._native_handles[id(param)] = param.register_hook(on_grad)

            self._handles.append(module.register_forward_pre_hook(capture_native))

    def _install_lm_head(self, mod_name: str, module: nn.Module) -> None:
        if not hasattr(module, "_ghost_chunk_observer"):
            raise RuntimeError(
                f"Module {mod_name} is ChunkWiseLinear but lacks _ghost_chunk_observer"
            )
        if self._lm_head_module is not None:
            raise RuntimeError("multiple ChunkWiseLinear LM-head modules are not supported")
        self._lm_head_module = module
        setattr(module, "_ghost_chunk_observer", self._handle_lm_head_chunk)
        setattr(module, "_ghost_sample_boundaries", None)

    def _install_dispatchers(self) -> None:
        seen: set[int] = set()
        for _, owner in self._model.named_modules():
            module = getattr(owner, "dispatcher", owner)
            if id(module) in seen:
                continue
            seen.add(id(module))
            if not callable(getattr(module, "dispatch_postprocess", None)):
                continue
            original = module.dispatch_postprocess
            mid = id(module)

            def _wrapped(*a: Any, _orig: Any = original, _mid: int = mid, **kw: Any) -> Any:
                out = _orig(*a, **kw)
                if self._active is not None and isinstance(out, dict):
                    rid = out.get("row_ids_map")
                    tpe = out.get("tokens_per_expert")
                    topk = None
                    pre = kw.get("pre_dispatched")
                    if pre is None and a:
                        pre = a[0] if isinstance(a[0], dict) else None
                    if isinstance(pre, dict):
                        ids = pre.get("topk_ids")
                        if ids is not None and hasattr(ids, "shape"):
                            topk = int(ids.shape[-1])
                    if rid is not None and tpe is not None:
                        self._routing[_mid] = (rid.detach().clone(), tpe, topk)
                return out

            module.dispatch_postprocess = _wrapped
            self._wrapped_dispatchers.append((module, "dispatch_postprocess", original))

    def _install_grouped_expert(self, mod_name: str, module: nn.Module) -> None:
        checkpointed = "_checkpoint_wrapped_module" in mod_name

        def _capture(this_mod: nn.Module, inputs: Any, output: Any, *, _name: str = mod_name) -> None:
            if self._active is None or len(inputs) < 2:
                return
            if not isinstance(output, Tensor):
                return
            if not output.requires_grad:
                output.requires_grad_(True)
            act = inputs[0].detach()
            tpe = inputs[1]
            row_ids = self._row_sample_ids(
                act.shape[0], len(self._boundaries) - 1, self._boundaries, tpe
            )
            tpe_copy = tpe.detach().clone()

            def _out_grad(grad: Tensor) -> None:
                self._dispatch_grouped_expert(
                    _name, this_mod, act, grad.detach(), tpe_copy, row_ids
                )

            output.register_hook(_out_grad)

        if checkpointed:

            def _recompute_pre(
                _this_mod: nn.Module, inputs: Any, *, _mid: int = id(module)
            ) -> None:
                if (
                    self._active is not None
                    and inputs
                    and torch._C._current_graph_task_id() >= 0
                ):
                    tpe = inputs[1] if len(inputs) > 1 else None
                    assert tpe is not None
                    row_ids = self._row_sample_ids(
                        inputs[0].shape[0],
                        len(self._boundaries) - 1,
                        self._boundaries,
                        tpe,
                    )
                    self._recompute_stacks[_mid].append(
                        (inputs[0].detach(), tpe.detach().clone(), row_ids)
                    )

            self._handles.append(module.register_forward_pre_hook(_recompute_pre))

            def _backward(
                this_mod: nn.Module,
                _grad_in: Any,
                grad_out: Any,
                *,
                _name: str = mod_name,
                _mid: int = id(module),
            ) -> None:
                if self._active is None:
                    return
                stack = self._recompute_stacks.get(_mid)
                if not stack:
                    raise RuntimeError(f"missing AC recompute activation for {_name}")
                if not grad_out or not isinstance(grad_out[0], Tensor):
                    raise RuntimeError(f"missing output gradient for {_name}")
                act, tpe, row_ids = stack.pop()
                self._dispatch_grouped_expert(
                    _name, this_mod, act, grad_out[0].detach(), tpe, row_ids
                )

            self._handles.append(module.register_full_backward_hook(_backward))
        else:
            self._handles.append(module.register_forward_hook(_capture))

    def _install_fused_experts_3d(self, mod_name: str, module: nn.Module) -> None:
        """Install Ghost hooks on 3-D fused expert modules (e.g. ``Qwen3VLMoeTextExperts``)."""
        checkpointed = "_checkpoint_wrapped_module" in mod_name

        if checkpointed:

            def _recompute_pre(
                _this_mod: nn.Module, inputs: Any, *, _mid: int = id(module)
            ) -> None:
                if (
                    self._active is not None
                    and len(inputs) >= 3
                    and torch._C._current_graph_task_id() >= 0
                ):
                    self._recompute_stacks[_mid].append(
                        (
                            inputs[0].detach(),
                            inputs[1].detach(),
                            inputs[2].detach(),
                        )
                    )

            self._handles.append(module.register_forward_pre_hook(_recompute_pre))

            def _backward(
                this_mod: nn.Module,
                _grad_in: Any,
                grad_out: Any,
                *,
                _name: str = mod_name,
                _mid: int = id(module),
            ) -> None:
                if self._active is None:
                    return
                stack = self._recompute_stacks.get(_mid)
                if not stack:
                    raise RuntimeError(f"missing AC recompute activation for {_name}")
                if not grad_out or not isinstance(grad_out[0], Tensor):
                    raise RuntimeError(f"missing output gradient for {_name}")
                hs, rw, ri = stack.pop()
                self._dispatch_fused_experts_3d(
                    _name, this_mod, hs, rw, ri, grad_out[0].detach()
                )

            self._handles.append(module.register_full_backward_hook(_backward))
        else:

            def _capture_3d(
                this_mod: nn.Module,
                inputs: Any,
                output: Any,
                *,
                _name: str = mod_name,
            ) -> None:
                if self._active is None or len(inputs) < 3:
                    return
                if not isinstance(output, Tensor):
                    return
                if not output.requires_grad:
                    output.requires_grad_(True)
                hs = inputs[0].detach()
                rw = inputs[1].detach()
                ri = inputs[2].detach()

                def _out_grad(grad: Tensor) -> None:
                    self._dispatch_fused_experts_3d(
                        _name, this_mod, hs, rw, ri, grad.detach()
                    )

                output.register_hook(_out_grad)

            self._handles.append(module.register_forward_hook(_capture_3d))

    @staticmethod
    def _elementwise_act_and_deriv(act_fn: Any, x: Tensor) -> tuple[Tensor, Tensor]:
        cls_name = type(act_fn).__name__.lower()
        fn_name = getattr(act_fn, "__name__", "").lower()
        tag = f"{cls_name}:{fn_name}"
        if "silu" in tag or "swish" in tag:
            sig = torch.sigmoid(x)
            return x * sig, sig * (1.0 + x * (1.0 - sig))
        if "quickgelu" in tag:
            sig = torch.sigmoid(1.702 * x)
            return x * sig, sig * (1.0 + 1.702 * x * (1.0 - sig))
        if "gelu" in tag:
            inv_sqrt2 = 0.7071067811865475
            inv_sqrt2pi = 0.3989422804014327
            cdf = 0.5 * (1.0 + torch.erf(x * inv_sqrt2))
            pdf = inv_sqrt2pi * torch.exp(-0.5 * x.square())
            return x * cdf, cdf + x * pdf
        if "relu" in tag:
            return F.relu(x), (x > 0).to(x.dtype)
        raise NotImplementedError(
            f"Unsupported expert activation for 3D fused experts: {act_fn!r}"
        )

    @torch.no_grad()
    def _dispatch_fused_experts_3d(
        self,
        name: str,
        module: nn.Module,
        hidden_states: Tensor,
        routing_weights: Tensor,
        router_indices: Tensor,
        backprop: Tensor,
    ) -> None:
        """Accumulate exact per-sample stats for 3-D ``gate_up_proj`` and ``down_proj``."""
        if self._active is None:
            return
        stats = self._active
        canon = canonical_name(name)
        gu_name = f"{canon}.gate_up_proj" if canon else "gate_up_proj"
        dn_name = f"{canon}.down_proj" if canon else "down_proj"
        q_gu = self._full(self._q.get(gu_name))
        q_dn = self._full(self._q.get(dn_name))
        if q_gu is None and q_dn is None:
            return

        v_gu = self._full(self._precond.get(gu_name)) if self._precond else None
        v_dn = self._full(self._precond.get(dn_name)) if self._precond else None

        x = hidden_states.reshape(-1, hidden_states.shape[-1])
        dy = backprop.reshape(-1, backprop.shape[-1])
        bounds = self._boundaries
        num_samples = len(bounds) - 1
        sample_bounds = [0, x.shape[0]] if num_samples == 1 else bounds
        edges = torch.tensor(sample_bounds[1:], device=x.device)

        gu_param = self._full(module.gate_up_proj)
        dn_param = self._full(module.down_proj)
        assert gu_param is not None and dn_param is not None
        num_experts = int(gu_param.shape[0])
        dt = torch.float64 if x.dtype == torch.float64 else torch.float32

        r_idx = router_indices.reshape(x.shape[0], -1).long()
        r_w = routing_weights.reshape(x.shape[0], num_experts)
        expert_mask = F.one_hot(r_idx, num_classes=num_experts).permute(2, 1, 0)

        counts: list[int] = []
        row_sids: list[Tensor] = []
        x_parts: list[Tensor] = []
        ggu_parts: list[Tensor] = []
        h_parts: list[Tensor] = []
        dy_parts: list[Tensor] = []

        for e_idx in range(num_experts):
            _, tok_idx = torch.where(expert_mask[e_idx])
            m_e = int(tok_idx.numel())
            counts.append(m_e)
            if m_e == 0:
                continue
            row_sids.append(torch.bucketize(tok_idx.long(), edges, right=True))
            x_e = x[tok_idx].to(dt)
            w_e = r_w[tok_idx, e_idx].unsqueeze(-1).to(dt)
            dy_e = dy[tok_idx].to(dt) * w_e
            gu_w = gu_param[e_idx].detach().to(dt)
            dn_w = dn_param[e_idx].detach().to(dt)

            gate_up_e = x_e @ gu_w
            gate_e, up_e = gate_up_e.chunk(2, dim=-1)
            act_e, d_act_e = self._elementwise_act_and_deriv(module.act_fn, gate_e)
            h_e = up_e * act_e
            grad_h_e = dy_e @ dn_w.transpose(0, 1)
            grad_gu_e = torch.cat(
                [grad_h_e * up_e * d_act_e, grad_h_e * act_e], dim=-1
            )
            x_parts.append(x_e)
            ggu_parts.append(grad_gu_e)
            h_parts.append(h_e)
            dy_parts.append(dy_e)

        tpe = torch.tensor(counts, dtype=torch.long, device=x.device)
        if row_sids:
            rsid = torch.cat(row_sids, dim=0)
            x_cat = torch.cat(x_parts, dim=0)
            ggu_cat = torch.cat(ggu_parts, dim=0)
            h_cat = torch.cat(h_parts, dim=0)
            dy_cat = torch.cat(dy_parts, dim=0)
        else:
            rsid = torch.zeros(0, dtype=torch.long, device=x.device)
            x_cat = torch.zeros((0, gu_param.shape[1]), dtype=dt, device=x.device)
            ggu_cat = torch.zeros((0, gu_param.shape[2]), dtype=dt, device=x.device)
            h_cat = torch.zeros((0, dn_param.shape[1]), dtype=dt, device=x.device)
            dy_cat = torch.zeros((0, dn_param.shape[2]), dtype=dt, device=x.device)

        def _accum_one(
            pname: str,
            act_t: Tensor,
            bp_t: Tensor,
            q_3d: Tensor | None,
            v_3d: Tensor | None,
        ) -> None:
            if q_3d is None:
                return
            # 3-D expert parameter is (E, in_dim, out_dim); transpose to (E, out_dim, in_dim)
            # to match grouped_expert_*_fast's Linear convention.
            q_tr = q_3d.transpose(1, 2).contiguous()
            v_tr = v_3d.transpose(1, 2).contiguous() if v_3d is not None else None
            q_eff = (
                q_tr * v_tr
                if v_tr is not None and v_tr.shape == q_tr.shape
                else q_tr
            )
            dot_t = grouped_expert_dot_fast(
                act_t,
                bp_t,
                q_eff,
                row_sample_ids=rsid,
                tokens_per_expert=tpe,
                num_samples=num_samples,
            )
            if v_tr is not None:
                norm_t = grouped_expert_preconditioned_norm2_fast(
                    act_t,
                    bp_t,
                    weight_scale=v_tr,
                    row_sample_ids=rsid,
                    tokens_per_expert=tpe,
                    num_samples=num_samples,
                )
            else:
                norm_t = grouped_expert_norm2_fast(
                    act_t,
                    bp_t,
                    row_sample_ids=rsid,
                    tokens_per_expert=tpe,
                    num_samples=num_samples,
                )
            stats.add_dot(dot_t)
            stats.add_gamma_sq(norm_t)
            stats.record_component(pname, dot_t, norm_t)
            stats.seen_parameters.add(pname)
            stats.n_modules += 1

        _accum_one(gu_name, x_cat, ggu_cat, q_gu, v_gu)
        _accum_one(dn_name, h_cat, dy_cat, q_dn, v_dn)

    def _gradient_dtype(self, name: str) -> torch.dtype | None:
        if not self._single_sample_native:
            return None
        if name not in self._gradient_dtypes:
            raise RuntimeError(f"missing unsharded gradient dtype for {name}")
        return self._gradient_dtypes[name]

    def _dispatch_hf_expert_linear(
        self,
        name: str,
        module: nn.Module,
        activation: Tensor,
        backprop: Tensor,
        top_x: Tensor,
    ) -> None:
        """Dispatch a per-expert ``nn.Linear`` in a packed HF SparseMoeBlock."""
        if self._active is None:
            return
        stats = self._active
        bounds = self._boundaries
        num_samples = len(bounds) - 1
        rows = activation.numel() // activation.shape[-1]
        if top_x.numel() != rows:
            raise RuntimeError(
                f"HF MoE expert row mismatch for {name}: {top_x.numel()} vs {rows}"
            )
        if rows > 0 and bool(((top_x < 0) | (top_x >= bounds[-1])).any()):
            raise RuntimeError(f"HF MoE expert token index outside pack boundaries: {name}")

        canon = canonical_name(name)
        w_name = f"{canon}.weight" if canon else "weight"
        b_name = f"{canon}.bias" if canon else "bias"
        q_w = self._q.get(w_name)
        if q_w is None:
            return
        q_w_f = self._full(q_w)
        assert q_w_f is not None
        v_w = self._precond.get(w_name) if self._precond else None
        v_w_f = self._full(v_w) if v_w is not None else None

        edges = torch.tensor(bounds[1:], device=top_x.device)
        row_sample_ids = torch.bucketize(top_x.long(), edges, right=True)
        counts = torch.tensor([rows], dtype=torch.long, device=activation.device)

        if self._combined_stats and v_w_f is not None:
            dot_t, norm_t = grouped_expert_preconditioned_stats_fast(
                activation,
                backprop,
                ref_weight=q_w_f,
                weight_scale=v_w_f,
                row_sample_ids=row_sample_ids,
                tokens_per_expert=counts,
                num_samples=num_samples,
                tensorcore=self._tensorcore_wgrad,
                gradient_dtype=self._gradient_dtype(w_name),
                fused_reductions=self._fused_reductions,
            )
            assert dot_t is not None
        else:
            q_eff = (
                q_w_f * v_w_f
                if v_w_f is not None and v_w_f.shape == q_w_f.shape
                else q_w_f
            )
            dot_t = grouped_expert_dot_fast(
                activation,
                backprop,
                q_eff,
                row_sample_ids=row_sample_ids,
                tokens_per_expert=counts,
                num_samples=num_samples,
            )
            if v_w_f is not None:
                norm_t = grouped_expert_preconditioned_norm2_fast(
                    activation,
                    backprop,
                    weight_scale=v_w_f,
                    row_sample_ids=row_sample_ids,
                    tokens_per_expert=counts,
                    num_samples=num_samples,
                )
            else:
                norm_t = grouped_expert_norm2_fast(
                    activation,
                    backprop,
                    row_sample_ids=row_sample_ids,
                    tokens_per_expert=counts,
                    num_samples=num_samples,
                )

        bias = getattr(module, "bias", None)
        has_bias = bias is not None and getattr(bias, "requires_grad", False)
        q_b_f = self._full(self._q.get(b_name)) if has_bias else None
        if has_bias and q_b_f is not None and rows > 0:
            v_b = self._precond.get(b_name) if self._precond else None
            v_b_f = self._full(v_b) if v_b is not None else None
            b_rows = backprop.reshape(rows, -1).to(torch.float64)
            per_sample_b = torch.zeros(
                (num_samples, b_rows.shape[-1]),
                dtype=torch.float64,
                device=b_rows.device,
            )
            per_sample_b.index_add_(0, row_sample_ids.to(b_rows.device), b_rows)
            if v_b_f is not None:
                scaled_b = per_sample_b * v_b_f.to(
                    device=b_rows.device, dtype=torch.float64
                )
            else:
                scaled_b = per_sample_b
            dot_t = dot_t + (
                scaled_b * q_b_f.to(device=b_rows.device, dtype=torch.float64)
            ).sum(dim=-1)
            norm_t = norm_t + scaled_b.square().sum(dim=-1)
            stats.seen_parameters.add(b_name)

        stats.add_dot(dot_t)
        stats.add_gamma_sq(norm_t)
        stats.record_component(w_name, dot_t, norm_t)
        stats.seen_parameters.add(w_name)
        stats.n_modules += 1

    def _dispatch_grouped_expert(
        self,
        name: str,
        module: nn.Module,
        activation: Tensor,
        backprop: Tensor,
        tokens_per_expert: Tensor,
        row_sample_ids: Tensor,
    ) -> None:
        if self._active is None:
            return
        stats = self._active
        bounds = self._boundaries

        name = canonical_name(name)
        w_name = f"{name}.weight" if name else "weight"
        q_w = self._q.get(w_name)
        if q_w is None:
            return
        if (
            self._match_native_gradient_dtype
            and self._single_sample_native
            and self._combined_stats
            and self._precond
            and hasattr(q_w, "device_mesh")
            and q_w.ndim == 2
            and q_w.device_mesh.ndim == 1
        ):
            dot, norm = sharded_single_sample_stats(
                activation,
                backprop,
                q_w,
                self._precond[w_name],
                tokens_per_expert,
                row_sample_ids,
                fused_reductions=self._fused_reductions,
                gradient_dtype=(
                    self._gradient_dtypes[w_name]
                    if self._match_native_gradient_dtype
                    else None
                ),
            )
            stats.add_dot(dot)
            stats.add_gamma_sq(norm)
            stats.record_component(w_name, dot, norm)
            stats.seen_parameters.add(w_name)
            stats.n_modules += 1
            return

        q_w_f = self._full(q_w)
        assert q_w_f is not None
        v_w = self._precond.get(w_name) if self._precond else None
        v_w_f = self._full(v_w) if v_w is not None else None

        self._record_consumers(
            activation, backprop, tokens_per_expert, row_sample_ids, q_w_f, v_w_f
        )

        q_eff = q_w_f
        if (
            not self._combined_stats
            and v_w_f is not None
            and v_w_f.shape == q_w_f.shape
        ):
            q_eff = q_w_f * v_w_f

        num_samples = len(bounds) - 1
        valid = row_sample_ids >= 0
        activation = activation.masked_fill(~valid[:, None], 0)
        backprop = backprop.masked_fill(~valid[:, None], 0)
        row_sample_ids = row_sample_ids.clamp_min(0)

        if self._combined_stats and v_w_f is not None:
            dot_t, norm_t = grouped_expert_preconditioned_stats_fast(
                activation,
                backprop,
                ref_weight=q_w_f,
                weight_scale=v_w_f,
                row_sample_ids=row_sample_ids,
                tokens_per_expert=tokens_per_expert,
                num_samples=num_samples,
                tensorcore=self._tensorcore_wgrad,
                gradient_dtype=self._gradient_dtype(w_name),
                fused_reductions=self._fused_reductions,
            )
            assert dot_t is not None
        else:
            dot_t = grouped_expert_dot_fast(
                activation,
                backprop,
                q_eff,
                row_sample_ids=row_sample_ids,
                tokens_per_expert=tokens_per_expert,
                num_samples=num_samples,
            )
            if v_w_f is not None:
                norm_t = grouped_expert_preconditioned_norm2_fast(
                    activation,
                    backprop,
                    weight_scale=v_w_f,
                    row_sample_ids=row_sample_ids,
                    tokens_per_expert=tokens_per_expert,
                    num_samples=num_samples,
                )
            else:
                norm_t = grouped_expert_norm2_fast(
                    activation,
                    backprop,
                    row_sample_ids=row_sample_ids,
                    tokens_per_expert=tokens_per_expert,
                    num_samples=num_samples,
                )

        stats.add_dot(dot_t)
        stats.add_gamma_sq(norm_t)
        stats.record_component(w_name, dot_t, norm_t)
        stats.seen_parameters.add(w_name)
        stats.n_modules += 1

    def _row_sample_ids(
        self,
        n_rows: int,
        num_samples: int,
        bounds: list[int],
        tokens_per_expert: Tensor,
    ) -> Tensor:
        matches = [
            (rid, topk)
            for rid, tpe, topk in self._routing.values()
            if tpe is tokens_per_expert
        ]
        if len(matches) != 1:
            raise RuntimeError(
                "missing or ambiguous dispatcher routing for grouped expert"
            )
        rid, topk = matches[0]
        if rid.dim() != 1:
            raise RuntimeError(
                f"row_id_map has shape {tuple(rid.shape)}; expected 1-D layout"
            )
        if topk is None or topk < 1:
            raise RuntimeError("dispatcher routing is missing topK")
        if rid.numel() != n_rows:
            raise RuntimeError(
                "dispatcher routing row count does not match grouped expert"
            )
        if bool(((rid < -1) | (rid >= bounds[-1] * topk)).any()):
            raise RuntimeError(
                "dispatcher routing index is outside pack boundaries"
            )
        if int(tokens_per_expert.sum()) != n_rows:
            raise RuntimeError(
                "dispatcher expert counts do not match grouped expert rows"
            )
        token = rid.long() // topk
        edges = torch.tensor(bounds[1:], device=rid.device)
        result = torch.bucketize(token, edges, right=True)
        return result.masked_fill(rid < 0, -1)

    def _dispatch(
        self,
        name: str,
        module: nn.Module,
        kind: Kind,
        activation: Tensor,
        backprop: Tensor,
        sample_offset: int = 0,
    ) -> None:
        if self._active is None:
            return
        stats = self._active
        bounds = self._boundaries

        bias = getattr(module, "bias", None)
        has_bias = bias is not None and getattr(bias, "requires_grad", False)

        name = canonical_name(name)
        w_name = f"{name}.weight" if name else "weight"
        b_name = f"{name}.bias" if name else "bias"

        q_w = self._q.get(w_name)
        if q_w is None:
            return

        q_w_f = self._full(q_w)
        assert q_w_f is not None
        q_b_f = self._full(self._q.get(b_name))
        v_w = self._precond.get(w_name) if self._precond else None
        v_w_f = self._full(v_w) if v_w is not None else None
        v_b = self._precond.get(b_name) if (self._precond and has_bias) else None
        v_b_f = self._full(v_b) if v_b is not None else None

        self._record_consumers(activation, backprop, q_w_f, q_b_f, v_w_f, v_b_f)

        q_eff = q_w_f
        if (
            v_w_f is not None
            and v_w_f.shape == q_w_f.shape
            and not (self._combined_stats and kind in (Kind.LINEAR, Kind.LM_HEAD))
        ):
            q_eff = q_w_f * v_w_f
        q_b_eff = q_b_f
        if q_b_f is not None and v_b_f is not None and v_b_f.shape == q_b_f.shape:
            q_b_eff = q_b_f * v_b_f

        if self._single_sample_native or len(bounds) == 2:
            if kind == Kind.CONV:
                rows = activation.shape[0]
            elif kind == Kind.EMBEDDING:
                rows = activation.numel()
            else:
                rows = activation.numel() // activation.shape[-1]
            bounds = [0, rows]
        elif kind not in (Kind.CONV, Kind.EMBEDDING) and bounds[-1] > 0:
            rows = activation.numel() // activation.shape[-1]
            if (
                rows != bounds[-1]
                and activation.ndim >= 3
                and rows % bounds[-1] == 0
                and int(torch.tensor(activation.shape[:-2]).prod().item()) == bounds[-1]
            ):
                # Multi-head per-token norms (e.g. QK-Norm on (B, T, H, head_dim)):
                # each token owns H contiguous rows in the flattened (-1, head_dim) view.
                factor = rows // bounds[-1]
                bounds = [b * factor for b in bounds]

        if kind in (Kind.LINEAR, Kind.LM_HEAD):
            if self._combined_stats and v_w_f is not None:
                dot_t, norm_t = linear_preconditioned_stats(
                    activation,
                    backprop,
                    q_w_f,
                    bounds,
                    weight_scale=v_w_f,
                    ref_bias=q_b_f if has_bias else None,
                    bias_scale=v_b_f,
                    gradient_dtype=self._gradient_dtype(w_name),
                    bias_gradient_dtype=(
                        self._gradient_dtype(b_name) if has_bias else None
                    ),
                    tensorcore=self._tensorcore_wgrad,
                    fused_reductions=self._fused_reductions,
                    pad_wgrad_rows=(
                        self._wgrad_pad16
                        and tuple(q_w_f.shape) in ((32, 2048), (2048, 512))
                    ),
                )
            else:
                dot_t = linear_dot(
                    activation, backprop, q_eff, bounds, ref_bias=q_b_eff
                )
                if v_w_f is not None:
                    norm_t = linear_preconditioned_norm2(
                        activation,
                        backprop,
                        bounds,
                        weight_scale=v_w_f,
                        bias_scale=v_b_f,
                    )
                else:
                    norm_t = linear_norm2(
                        activation, backprop, bounds, has_bias=has_bias
                    )

        elif kind == Kind.EMBEDDING:
            padding_idx = getattr(module, "padding_idx", None)
            dot_t = embedding_dot(
                activation, backprop, q_eff, bounds, padding_idx=padding_idx
            )
            if v_w_f is not None:
                norm_t = embedding_preconditioned_norm2(
                    activation,
                    backprop,
                    bounds,
                    weight_scale=v_w_f,
                    padding_idx=padding_idx,
                )
            else:
                norm_t = embedding_norm2(
                    activation, backprop, bounds, padding_idx=padding_idx
                )

        elif kind == Kind.LAYERNORM:
            eps = getattr(module, "eps", 1e-5)
            normalized_shape = tuple(module.normalized_shape)
            dot_t, norm_opt = layernorm_stats(
                activation,
                backprop,
                q_eff,
                bounds,
                normalized_shape=normalized_shape,
                eps=eps,
                ref_bias=q_b_eff,
                compute_norm=True,
                weight_scale=v_w_f if v_w_f is not None else 1.0,
                bias_scale=v_b_f if v_b_f is not None else None,
            )
            assert norm_opt is not None
            norm_t = norm_opt

        elif kind == Kind.RMSNORM:
            eps = getattr(
                module, "variance_epsilon", getattr(module, "eps", 1e-6)
            )
            dot_t, norm_opt = rmsnorm_stats(
                activation,
                backprop,
                q_eff,
                bounds,
                eps=eps,
                compute_norm=True,
                weight_scale=v_w_f if v_w_f is not None else 1.0,
            )
            assert norm_opt is not None
            norm_t = norm_opt

        elif kind == Kind.GATED_RMSNORM:
            gate = self._gated_gates.get(id(module))
            if gate is None:
                return
            eps = getattr(
                module, "variance_epsilon", getattr(module, "eps", 1e-6)
            )
            dot_t, norm_opt = gated_rmsnorm_stats(
                activation,
                backprop,
                gate,
                q_eff,
                bounds,
                eps=eps,
                compute_norm=True,
                weight_scale=v_w_f if v_w_f is not None else 1.0,
            )
            assert norm_opt is not None
            norm_t = norm_opt

        elif kind == Kind.CONV:
            sample_sizes = [
                bounds[i + 1] - bounds[i] for i in range(len(bounds) - 1)
            ]
            dot_t = conv_dot(
                activation,
                backprop,
                q_eff,
                sample_sizes,
                ref_bias=q_b_eff,
                stride=module.stride,
                padding=module.padding,
                dilation=module.dilation,
                groups=module.groups,
            )
            norm_t = conv_norm2(
                activation,
                backprop,
                tuple(q_w_f.shape),
                sample_sizes,
                weight_scale=v_w_f,
                bias_scale=v_b_f,
                has_bias=has_bias,
                stride=module.stride,
                padding=module.padding,
                dilation=module.dilation,
                groups=module.groups,
            )
        else:
            return

        stats.add_dot(dot_t, sample_offset)
        stats.add_gamma_sq(norm_t, sample_offset)
        stats.record_component(w_name, dot_t, norm_t, sample_offset)
        stats.seen_parameters.add(w_name)
        if q_b_f is not None:
            stats.seen_parameters.add(b_name)
        stats.n_modules += 1

    def _handle_lm_head_chunk(
        self,
        owner: Any,
        hs_chunk: Tensor,
        grad_logits: Tensor,
        chunk_start: int,
        chunk_end: int,
    ) -> None:
        if self._active is None:
            return
        bounds = self._boundaries
        if chunk_start not in bounds or chunk_end not in bounds:
            raise RuntimeError(
                "LM-head chunks split a sample; use single_sample_native=True "
                "or align chunk boundaries to sample boundaries"
            )
        n_rows_chunk = chunk_end - chunk_start
        local = [0]
        first_sample = 0
        for s, b in enumerate(bounds[1:]):
            if b <= chunk_start:
                first_sample = s + 1
            elif chunk_start < b < chunk_end:
                local.append(b - chunk_start)
        local.append(n_rows_chunk)
        if len(local) < 2:
            local = [0, n_rows_chunk]

        lm_name = next(
            (n for n, m in self._model.named_modules() if m is owner),
            "lm_head",
        )
        saved = self._boundaries
        self._boundaries = local
        try:
            self._dispatch(
                lm_name, owner, Kind.LINEAR, hs_chunk, grad_logits, first_sample
            )
        finally:
            self._boundaries = saved

    def _full(self, t: Any) -> Tensor | None:
        if t is None:
            return None
        if self.reference_cache is not None and isinstance(t, DTensor):
            return self.reference_cache.full(t)
        if hasattr(t, "full_tensor"):
            return t.full_tensor()
        return t
