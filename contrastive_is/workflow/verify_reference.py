"""Verify saved ``q_plus``, ``q_minus``, and ``q_diff`` DCP shards and subtraction."""
from __future__ import annotations

import concurrent.futures
import hashlib
import io
import json
from pathlib import Path
from typing import Any

import torch
from torch.distributed.checkpoint import FileSystemReader
from contrastive_is.engine.qload import SCHEMA_VERSION


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _verify_chunk_group(task: tuple[Path, list[tuple[str, list[Any]]]]) -> dict[str, Any]:
    root, entries = task
    handles: dict[Path, Any] = {}
    counts = 0
    norms: dict[str, float] = {}
    try:
        for name, locations in entries:
            values = []
            for arm, info in zip(("q_plus", "q_minus", "q_diff"), locations, strict=True):
                path = root / arm / info.relative_path
                if path not in handles:
                    handles[path] = path.open("rb")
                f = handles[path]
                f.seek(info.offset)
                blob = f.read(info.length)
                if len(blob) != info.length:
                    raise ValueError(f"incomplete DCP chunk: {path}:{info.offset}")
                tensor = torch.load(
                    io.BytesIO(blob), map_location="cpu", weights_only=True
                )
                if tensor.dtype != torch.float32 or not torch.isfinite(tensor).all():
                    raise ValueError(f"nonfinite or non-float32 chunk: {arm}/{name}")
                values.append(tensor)
            plus, minus, diff = values
            expected = plus - minus
            if not torch.equal(diff, expected):
                err = float((diff - expected).abs().max().item())
                raise ValueError(
                    f"saved q_diff != q_plus - q_minus for {name} (max abs error={err})"
                )
            counts += diff.numel()
            tower = name.split(".")[0]
            for arm, val in zip(("plus", "minus", "diff"), values, strict=True):
                key = f"{arm}/{tower}"
                norms[key] = norms.get(key, 0.0) + float(
                    val.double().square().sum().item()
                )
    finally:
        for f in handles.values():
            f.close()
    return {"elements": counts, "norm2": norms}


def verify_reference_dir(
    root: str | Path, *, workers: int = 4, mode: str = "full"
) -> dict[str, Any]:
    """Verify structural metadata and bitwise-exact ``q_diff = q_plus - q_minus``."""
    if not 1 <= workers <= 64:
        raise ValueError("workers must be between 1 and 64")
    if mode not in ("full", "metadata"):
        raise ValueError("mode must be 'full' or 'metadata'")

    q_root = Path(root)
    arms = ("q_plus", "q_minus", "q_diff")
    metas = [
        json.loads((q_root / arm / "meta.json").read_text(encoding="utf-8"))
        for arm in arms
    ]
    for field in (
        "checkpoint_id",
        "param_dtype",
        "processor_mode",
        "reference_manifest_sha256",
        "sample_ids_sha256",
        "n_samples",
        "world_size",
        "scope",
        "objective",
        "theta_sha256",
    ):
        if not all(m[field] == metas[0][field] for m in metas):
            raise ValueError(f"q provenance mismatch across arms: {field}")
    for arm, m in zip(arms, metas, strict=True):
        if m.get("schema") != SCHEMA_VERSION:
            raise ValueError("reference schema changed; rebuild references with this version")
        if m["n_unique_ids"] != m["n_samples"] or not m["theta_pinned"]:
            raise ValueError(f"invalid sample/theta acceptance in {arm}")

    checkpoints = [FileSystemReader(str(q_root / arm)).read_metadata() for arm in arms]
    storage_identity = {
        str(p.relative_to(q_root)): {
            "size": p.stat().st_size,
            "mtime_ns": p.stat().st_mtime_ns,
        }
        for arm in arms
        for p in sorted((q_root / arm).glob("*.distcp"))
    }
    names = set(checkpoints[0].state_dict_metadata)
    if any(set(m.state_dict_metadata) != names for m in checkpoints):
        raise ValueError("q parameter sets differ across arms")

    expected_elements = 0
    for name in names:
        props = [
            (
                tuple(m.state_dict_metadata[name].size),
                m.state_dict_metadata[name].properties.dtype,
            )
            for m in checkpoints
        ]
        if any(p != props[0] for p in props):
            raise ValueError(f"q shape/dtype differs across arms: {name}")
        if props[0][1] != torch.float32:
            raise ValueError(f"q dtype is not float32: {name}")
        expected_elements += int(torch.tensor(props[0][0]).prod().item())

    maps = [
        {(key.fqn, tuple(key.offset)): info for key, info in m.storage_data.items()}
        for m in checkpoints
    ]
    if any(set(m) != set(maps[0]) for m in maps):
        raise ValueError("q DCP chunk layouts differ across arms")

    common = {
        "parameter_tensors": len(names),
        "coordinates": expected_elements,
        "arm_metadata_sha256": {a: _sha256_file(q_root / a / "meta.json") for a in arms},
        "dcp_metadata_sha256": {a: _sha256_file(q_root / a / ".metadata") for a in arms},
        "storage_identity": storage_identity,
        "n_samples": metas[0]["n_samples"],
        "reference_stratum": metas[0].get("reference_stratum"),
    }

    if mode == "metadata":
        report = dict(
            common,
            status="passed",
            verification_mode="metadata",
            saved_difference_bitwise_exact=False,
            all_coordinates_finite=False,
        )
    else:
        groups: dict[str, list[tuple[str, list[Any]]]] = {}
        for key, info in maps[0].items():
            groups.setdefault(info.relative_path, []).append(
                (key[0], [m[key] for m in maps])
            )
        totals: dict[str, float] = {}
        elements = 0
        with concurrent.futures.ThreadPoolExecutor(workers) as pool:
            for res in pool.map(
                _verify_chunk_group, [(q_root, g) for g in groups.values()]
            ):
                elements += res["elements"]
                for k, v in res["norm2"].items():
                    totals[k] = totals.get(k, 0.0) + v
        if elements != expected_elements:
            raise ValueError(f"chunk coverage {elements} != {expected_elements}")
        if not sum(v for k, v in totals.items() if k.startswith("diff/")) > 0:
            raise ValueError("global q_diff is zero")
        report = dict(
            common,
            status="passed",
            verification_mode="full",
            saved_difference_bitwise_exact=True,
            all_coordinates_finite=True,
            squared_norm_by_arm_and_tower=totals,
        )

    out_path = q_root / "verification.json"
    out_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report
