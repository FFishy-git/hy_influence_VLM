"""Load a saved reference gradient ``q`` and verify compatibility and resharding."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.tensor import DTensor, Replicate

_REQUIRED_ARM_META = (
    "schema",
    "arm",
    "scale",
    "checkpoint_id",
    "param_dtype",
    "processor_mode",
    "theta_pinned",
    "theta_sha256",
    "n_samples",
    "world_size",
    "scope",
    "preconditioned",
    "squared_norm_by_tower",
)

SCHEMA_VERSION = "contrastive_is.reference_gradient/v2"
_NORM_RTOL = 1e-5


class QCompatibilityError(RuntimeError):
    """Raised when saved ``q`` metadata or tensor shapes disagree with the scorer."""


def read_q_meta(q_dir: str | Path, arm: str = "diff") -> dict[str, Any]:
    """Read ``q_<arm>/meta.json`` without loading tensor payloads."""
    return json.loads((Path(q_dir) / f"q_{arm}" / "meta.json").read_text())


def replication_factor(tensor: Any) -> int:
    """Return multiplicity of a local reference shard across the global process group."""
    if isinstance(tensor, DTensor):
        factor = 1
        if (
            dist.is_initialized()
            and tensor.device_mesh.size() != dist.get_world_size()
        ):
            raise ValueError("reference mesh must describe every rank")
        for dim, placement in enumerate(tensor.placements):
            if isinstance(placement, Replicate):
                factor *= tensor.device_mesh.size(dim)
        return factor
    from contrastive_is.engine.reference_storage import (
        CPUPlainReferenceTensor,
        CPUReferenceShard,
    )

    if isinstance(tensor, (CPUReferenceShard, CPUPlainReferenceTensor)):
        return int(tensor.replication)
    if dist.is_initialized():
        return dist.get_world_size()
    return 1


def _read_and_check_meta(
    meta_path: Path,
    *,
    arm: str,
    checkpoint_id: str,
    theta_sha256: str,
    model_profile_name: str,
    processor_mode: str,
    param_dtype: str,
    expected_stratum: str | None = None,
) -> dict[str, Any]:
    if not meta_path.exists():
        raise QCompatibilityError(f"{meta_path} does not exist")
    meta = json.loads(meta_path.read_text())

    missing = [k for k in _REQUIRED_ARM_META if k not in meta]
    if missing:
        raise QCompatibilityError(
            f"meta.json at {meta_path} is missing required field(s): {', '.join(missing)}"
        )
    if meta.get("schema") != SCHEMA_VERSION:
        raise QCompatibilityError(
            f"Unknown schema {meta.get('schema')!r}; expected {SCHEMA_VERSION!r}"
        )
    if meta["arm"] != arm:
        raise QCompatibilityError(
            f"Requested arm {arm!r} but sidecar says arm={meta['arm']!r}"
        )
    if str(meta["checkpoint_id"]) != str(checkpoint_id):
        raise QCompatibilityError(
            f"q was built at checkpoint_id={meta['checkpoint_id']!r} vs {checkpoint_id!r}"
        )
    if not meta["theta_pinned"]:
        raise QCompatibilityError("meta says theta_pinned=False")
    if not theta_sha256 or meta["theta_sha256"] != theta_sha256:
        raise QCompatibilityError("q model fingerprint (theta_sha256) differs from scoring model")
    if meta["scope"] != model_profile_name:
        raise QCompatibilityError(
            f"scoring scope mismatch: {meta['scope']!r} vs {model_profile_name!r}"
        )
    if meta["processor_mode"] != processor_mode:
        raise QCompatibilityError(
            f"processor mode mismatch: {meta['processor_mode']!r} vs {processor_mode!r}"
        )
    if str(meta["param_dtype"]) != str(param_dtype):
        raise QCompatibilityError(
            f"param dtype mismatch: {meta['param_dtype']!r} vs {param_dtype!r}"
        )
    if (
        expected_stratum is not None
        and meta.get("reference_stratum") != expected_stratum
    ):
        raise QCompatibilityError(
            f"expected stratum {expected_stratum!r} vs {meta.get('reference_stratum')!r}"
        )
    if meta["preconditioned"]:
        raise QCompatibilityError(
            "q has preconditioned=True; scorer applies preconditioning on candidate side"
        )
    return meta


def _dcp_load(
    arm_dir: Path,
    params: dict[str, Any],
    *,
    reference_mesh: Any = None,
    cpu_plain: bool = False,
) -> dict[str, Any]:
    if not arm_dir.is_dir() or not any(arm_dir.iterdir()):
        raise QCompatibilityError(f"q DCP directory is empty or missing: {arm_dir}")

    metadata = dcp.FileSystemReader(str(arm_dir)).read_metadata().state_dict_metadata
    if set(metadata) != set(params):
        raise QCompatibilityError("q parameter coverage differs from scoring scope")
    for name, param in params.items():
        if tuple(metadata[name].size) != tuple(param.shape):
            raise QCompatibilityError(f"q shape mismatch for {name}")
        if metadata[name].properties.dtype != torch.float32:
            raise QCompatibilityError(f"q must be stored as float32: {name}")

    if reference_mesh is None:
        target = {
            name: (
                torch.zeros(tuple(param.shape), dtype=torch.float32, device="cpu")
                if cpu_plain and not isinstance(param, DTensor)
                else torch.zeros_like(param, dtype=torch.float32)
            )
            for name, param in params.items()
        }
    else:
        from torch.distributed.tensor import Shard, zeros

        target = {
            name: zeros(
                tuple(param.shape),
                dtype=torch.float32,
                device_mesh=reference_mesh,
                placements=[Replicate()] * (reference_mesh.ndim - 1)
                + [Shard(0) if param.ndim else Replicate()],
            )
            for name, param in params.items()
        }

    reader = dcp.FileSystemReader(str(arm_dir))
    use_no_dist = (not dist.is_initialized()) or not any(
        isinstance(v, DTensor) for v in target.values()
    )
    dcp.load(target, storage_reader=reader, no_dist=use_no_dist)
    return target


def _verify_tower_norms(
    q: dict[str, Any],
    expected_norms: dict[str, float],
    report: dict[str, Any],
) -> None:
    actual: dict[str, float] = {}
    for name, tensor in q.items():
        if name == "_meta":
            continue
        tower = name.split(".")[0]
        local = tensor.to_local() if hasattr(tensor, "to_local") else tensor
        sq = float(local.detach().double().square().sum()) / replication_factor(tensor)
        actual[tower] = actual.get(tower, 0.0) + sq

    if dist.is_initialized():
        ws = dist.get_world_size()
        dev = (
            torch.device("cuda", torch.cuda.current_device())
            if dist.get_backend() == "nccl"
            else torch.device("cpu")
        )
        for tower in list(actual):
            t = torch.tensor(actual[tower], dtype=torch.float64, device=dev)
            dist.all_reduce(t)
            actual[tower] = float(t)
    else:
        ws = 1

    if set(actual) - set(expected_norms):
        raise QCompatibilityError(
            "q contains parameter towers absent from reference norm metadata"
        )
    if not all(math.isfinite(val) and val >= 0 for val in actual.values()):
        raise QCompatibilityError("q has nonfinite or negative tower norms")
    if not sum(actual.values()) > 0:
        raise QCompatibilityError("global q is zero")

    failures: list[str] = []
    norm_report: dict[str, dict[str, Any]] = {}
    for tower in sorted(set(actual) | set(expected_norms)):
        got = actual.get(tower, 0.0)
        want = expected_norms.get(tower)
        if want is None:
            norm_report[tower] = {"actual_norm_sq": got, "expected": None}
            continue
        rel = abs(got - want) / max(abs(want), 1e-30)
        norm_report[tower] = {
            "actual_norm_sq": got,
            "expected_norm_sq": want,
            "rel_diff": rel,
            "ok": rel <= _NORM_RTOL,
        }
        if rel > _NORM_RTOL:
            failures.append(
                f"  {tower}: got {got:.6g}, expected {want:.6g}, rel_diff {rel:.2e}"
            )

    report["tower_norm_check"] = norm_report
    report["tower_norm_check_ws"] = ws
    if failures:
        raise QCompatibilityError(
            f"Tower norm mismatch after resharding (tol {_NORM_RTOL:.0e}):\n"
            + "\n".join(failures)
        )


def load_q(
    q_dir: str | Path,
    *,
    arm: str = "diff",
    params: dict[str, Any],
    model_profile_name: str = "default",
    checkpoint_id: str,
    theta_sha256: str,
    processor_mode: str = "default",
    param_dtype: str = "float32",
    verify_norm: bool = True,
    reference_mesh: Any = None,
    expected_stratum: str | None = None,
    cpu_plain: bool = False,
) -> dict[str, Any]:
    """Load ``q_<arm>`` from ``q_dir`` and verify provenance and per-tower norms."""
    q_root = Path(q_dir)
    arm_dir = q_root / f"q_{arm}"
    meta = _read_and_check_meta(
        arm_dir / "meta.json",
        arm=arm,
        checkpoint_id=checkpoint_id,
        theta_sha256=theta_sha256,
        model_profile_name=model_profile_name,
        processor_mode=processor_mode,
        param_dtype=param_dtype,
        expected_stratum=expected_stratum,
    )

    report: dict[str, Any] = {
        "q_dir": str(q_root),
        "arm": arm,
        "model_profile": model_profile_name,
        "producer_world_size": meta["world_size"],
        "scorer_world_size": dist.get_world_size() if dist.is_initialized() else 1,
        "producer_n_samples": meta["n_samples"],
        "producer_scale": meta["scale"],
        "q_scale_applied_by_loader": 1.0,
        "checkpoint_id": meta["checkpoint_id"],
        "theta_sha256": meta["theta_sha256"],
        "processor_mode": meta["processor_mode"],
        "param_dtype": meta["param_dtype"],
        "preconditioned_in_producer": meta["preconditioned"],
        "scope_note": meta["scope"],
        "reference_stratum": meta.get("reference_stratum"),
    }

    q = _dcp_load(
        arm_dir, params, reference_mesh=reference_mesh, cpu_plain=cpu_plain
    )
    if verify_norm:
        _verify_tower_norms(q, meta["squared_norm_by_tower"], report)
    q["_meta"] = report
    return q
