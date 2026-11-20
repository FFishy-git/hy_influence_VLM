"""Standalone Spearman / Pearson rank-correlation study against independent quality labels.

Evaluates candidate influence statistics (``cosine``, ``dot``, ``log_grad_norm``)
against multi-judge quality axes (``target_correctness``, ``target_completeness``,
``task_validity``, and ``weighted_80_20 = 0.8 * correctness + 0.2 * completeness``)
stratified by ``task_type`` (e.g. ``qa`` vs ``caption``) as well as pooled.
"""
from __future__ import annotations

from collections.abc import Sequence
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

PRIMARY_AXES = (
    "target_correctness",
    "target_completeness",
    "task_validity",
    "weighted_80_20",
    "mean_corr_comp",
)

AXIS_TITLES = {
    "target_correctness": "Target correctness",
    "target_completeness": "Target completeness",
    "task_validity": "Task validity",
    "weighted_80_20": "Weighted (0.8 corr + 0.2 comp)",
    "mean_corr_comp": "Mean (0.5 corr + 0.5 comp)",
}

PREDICTORS = ("cosine", "dot", "log_grad_norm")


def rankdata_average(values: np.ndarray) -> np.ndarray:
    """Assign 1-based average ranks to ties (matching ``scipy.stats.rankdata(..., method='average')``)."""
    arr = np.asarray(values, dtype=np.float64)
    n = arr.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.float64)
    order = np.argsort(arr, kind="mergesort")
    sorted_vals = arr[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def pearson_corr(x: np.ndarray, y: np.ndarray) -> float | None:
    """Compute Pearson linear correlation ``r``, or ``None`` if degenerate."""
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    if x_arr.size < 3 or np.ptp(x_arr) <= 0.0 or np.ptp(y_arr) <= 0.0:
        return None
    xm = x_arr - x_arr.mean()
    ym = y_arr - y_arr.mean()
    denom = math.sqrt(float(np.dot(xm, xm) * np.dot(ym, ym)))
    if denom <= 0.0:
        return None
    return float(np.clip(np.dot(xm, ym) / denom, -1.0, 1.0))


def spearman_corr(x: np.ndarray, y: np.ndarray) -> float | None:
    """Compute Spearman rank correlation ``rho`` with average-tie ranks."""
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    if x_arr.size < 3 or np.ptp(x_arr) <= 0.0 or np.ptp(y_arr) <= 0.0:
        return None
    return pearson_corr(rankdata_average(x_arr), rankdata_average(y_arr))


def bootstrap_spearman_ci(
    x: np.ndarray,
    y: np.ndarray,
    *,
    draws: int = 1000,
    seed: int = 271828,
) -> list[float] | None:
    """Compute 95% percentile bootstrap confidence interval for Spearman ``rho``."""
    n = x.shape[0]
    if draws <= 0 or n < 5 or spearman_corr(x, y) is None:
        return None
    rng = np.random.default_rng(seed)
    samples: list[float] = []
    for _ in range(draws):
        idx = rng.integers(0, n, size=n)
        val = spearman_corr(x[idx], y[idx])
        if val is not None and math.isfinite(val):
            samples.append(val)
    if len(samples) < max(10, draws // 4):
        return None
    lo, hi = np.quantile(np.asarray(samples, dtype=np.float64), [0.025, 0.975])
    return [float(lo), float(hi)]


def _extract_label_axes(label_row: dict[str, Any]) -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    for axis in ("target_correctness", "target_completeness", "task_validity"):
        val = label_row.get(axis)
        if isinstance(val, (int, float)) and math.isfinite(val):
            out[axis] = float(val)
            continue
        # Fallback: aggregate raw multi-judge receipts if supplied directly.
        receipts = label_row.get("labels")
        if isinstance(receipts, dict) and receipts:
            expected = int(label_row.get("expected_judges", len(receipts)))
            vals = [
                float(rec["label"][axis])
                for rec in receipts.values()
                if isinstance(rec, dict)
                and rec.get("status") in ("valid", "ok")
                and isinstance((rec.get("label") or {}).get(axis), (int, float))
                and rec["label"][axis] in (0, 0.5, 1)
            ]
            out[axis] = float(np.mean(vals)) if len(vals) == expected and vals else None
        else:
            out[axis] = None

    corr = out["target_correctness"]
    comp = out["target_completeness"]
    if corr is not None and comp is not None:
        out["weighted_80_20"] = 0.8 * corr + 0.2 * comp
        out["mean_corr_comp"] = 0.5 * corr + 0.5 * comp
    else:
        out["weighted_80_20"] = None
        out["mean_corr_comp"] = None
    return out


def _decile_table(
    scores: np.ndarray,
    joined_rows: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    n = scores.shape[0]
    if n == 0:
        return []
    pct = (rankdata_average(scores) - 0.5) / float(n)
    bins = np.minimum((pct * 10.0).astype(int), 9)
    deciles: list[dict[str, Any]] = []
    for d in range(10):
        sel = np.flatnonzero(bins == d)
        entry: dict[str, Any] = {
            "decile_low_to_high": d + 1,
            "population": int(sel.size),
        }
        for axis in PRIMARY_AXES:
            vals = [
                joined_rows[i]["axes"][axis]
                for i in sel
                if joined_rows[i]["axes"][axis] is not None
            ]
            entry[axis] = {
                "n": len(vals),
                "mean": float(np.mean(vals)) if vals else None,
            }
        deciles.append(entry)
    return deciles


def _analyze_stratum(
    rows: Sequence[dict[str, Any]],
    *,
    bootstrap_draws: int,
    seed: int,
) -> dict[str, Any]:
    n_pop = len(rows)
    predictors_np = {
        "cosine": np.asarray([r["cosine"] for r in rows], dtype=np.float64),
        "dot": np.asarray([r["dot"] for r in rows], dtype=np.float64),
        "log_grad_norm": np.asarray(
            [r["log_grad_norm"] for r in rows], dtype=np.float64
        ),
    }

    by_predictor: dict[str, dict[str, Any]] = {}
    for pred_name, pred_vec in predictors_np.items():
        axis_stats: dict[str, Any] = {}
        pct = (rankdata_average(pred_vec) - 0.5) / float(max(n_pop, 1))
        lower_fifth = pct < 0.2
        upper_fifth = pct >= 0.8
        for axis in PRIMARY_AXES:
            mask = np.asarray(
                [r["axes"][axis] is not None for r in rows], dtype=bool
            ) & np.isfinite(pred_vec)
            y = np.asarray(
                [rows[i]["axes"][axis] for i in np.flatnonzero(mask)],
                dtype=np.float64,
            )
            x = pred_vec[mask]
            rho = spearman_corr(x, y)
            pear = pearson_corr(x, y)
            ci = (
                bootstrap_spearman_ci(
                    x, y, draws=bootstrap_draws, seed=seed
                )
                if pred_name == "cosine"
                else None
            )
            low_vals = [
                rows[i]["axes"][axis]
                for i in np.flatnonzero(mask & lower_fifth)
            ]
            high_vals = [
                rows[i]["axes"][axis]
                for i in np.flatnonzero(mask & upper_fifth)
            ]
            lift = (
                float(np.mean(high_vals) - np.mean(low_vals))
                if low_vals and high_vals
                else None
            )
            axis_stats[axis] = {
                "n": int(mask.sum()),
                "spearman": rho,
                "pearson": pear,
                "spearman_ci95": ci,
                "upper_fifth_mean": float(np.mean(high_vals)) if high_vals else None,
                "lower_fifth_mean": float(np.mean(low_vals)) if low_vals else None,
                "upper_minus_lower_fifth": lift,
            }
        by_predictor[pred_name] = axis_stats

    return {
        "population": n_pop,
        "predictors": by_predictor,
        "cosine_deciles": _decile_table(predictors_np["cosine"], rows),
    }


def _format_num(val: float | None) -> str:
    return "n/a" if val is None else f"{val:+.4f}"


def _format_ci(ci: list[float] | None) -> str:
    return "n/a" if ci is None else f"[{ci[0]:+.4f}, {ci[1]:+.4f}]"


def render_correlation_markdown(summary: dict[str, Any]) -> str:
    """Render a standalone GitHub-Markdown report from ``evaluate_correlation`` output."""
    lines = [
        "# Contrastive Influence Correlation Study Report",
        "",
        f"- **Scored & joined candidates**: `{summary['joined_candidates']}`",
        f"- **Bootstrap draws**: `{summary['bootstrap_draws']}` (seed `{summary['bootstrap_seed']}`)",
        "",
        "## Primary Cosine Influence Correlations",
        "",
        "| Stratum | Population | Quality Axis | Labeled N | Spearman rho | "
        "95% Bootstrap CI | Pearson r | Top 20% - Bottom 20% |",
        "| --- | ---: | --- | ---: | ---: | --- | ---: | ---: |",
    ]
    for stratum, sdata in summary["strata"].items():
        cos_metrics = sdata["predictors"]["cosine"]
        for axis in PRIMARY_AXES:
            m = cos_metrics[axis]
            lines.append(
                f"| `{stratum}` | {sdata['population']} | {AXIS_TITLES[axis]} | {m['n']} | "
                f"{_format_num(m['spearman'])} | {_format_ci(m['spearman_ci95'])} | "
                f"{_format_num(m['pearson'])} | {_format_num(m['upper_minus_lower_fifth'])} |"
            )

    lines.extend(
        [
            "",
            "## Predictor Comparison (`cosine` vs `dot` vs `log_grad_norm`)",
            "",
            "| Stratum | Predictor | Correctness rho | Completeness rho | Weighted (80/20) rho |",
            "| --- | --- | ---: | ---: | ---: |",
        ]
    )
    for stratum, sdata in summary["strata"].items():
        for pred in PREDICTORS:
            pm = sdata["predictors"][pred]
            lines.append(
                f"| `{stratum}` | `{pred}` | "
                f"{_format_num(pm['target_correctness']['spearman'])} | "
                f"{_format_num(pm['target_completeness']['spearman'])} | "
                f"{_format_num(pm['weighted_80_20']['spearman'])} |"
            )

    for stratum, sdata in summary["strata"].items():
        if not sdata["cosine_deciles"]:
            continue
        lines.extend(
            [
                "",
                f"## Quality by Influence Cosine Decile (`{stratum}`)",
                "",
                "| Decile (1=lowest, 10=highest) | Count | Correctness Mean | Completeness Mean | Validity Mean |",
                "| ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for d in sdata["cosine_deciles"]:
            c_mean = d["target_correctness"]["mean"]
            p_mean = d["target_completeness"]["mean"]
            v_mean = d["task_validity"]["mean"]
            lines.append(
                f"| {d['decile_low_to_high']} | {d['population']} | "
                f"{'n/a' if c_mean is None else f'{c_mean:.4f}'} | "
                f"{'n/a' if p_mean is None else f'{p_mean:.4f}'} | "
                f"{'n/a' if v_mean is None else f'{v_mean:.4f}'} |"
            )

    lines.append("")
    return "\n".join(lines)


def _read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    src = Path(path)
    if not src.is_file():
        raise FileNotFoundError(f"JSONL file not found: {src}")
    return [
        json.loads(line)
        for line in src.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def evaluate_correlation(
    scores: str | Path | Sequence[dict[str, Any]],
    labels: str | Path | Sequence[dict[str, Any]],
    *,
    out_dir: str | Path | None = None,
    bootstrap_draws: int = 1000,
    bootstrap_seed: int = 271828,
    strict_population: bool = False,
) -> dict[str, Any]:
    """Join ``ranked_scores.jsonl`` with ``quality_labels.jsonl`` and compute correlations."""
    score_rows = _read_jsonl(scores) if isinstance(scores, (str, Path)) else list(scores)
    label_rows = _read_jsonl(labels) if isinstance(labels, (str, Path)) else list(labels)

    scores_by_id = {r["sample_id"]: r for r in score_rows}
    labels_by_id = {r["sample_id"]: r for r in label_rows}
    if len(scores_by_id) != len(score_rows):
        raise ValueError("duplicate sample_id in scores")
    if len(labels_by_id) != len(label_rows):
        raise ValueError("duplicate sample_id in labels")

    if strict_population and set(scores_by_id) != set(labels_by_id):
        missing_lbl = len(set(scores_by_id) - set(labels_by_id))
        missing_scr = len(set(labels_by_id) - set(scores_by_id))
        raise ValueError(
            f"score/label ID mismatch under strict_population=True "
            f"(scores_without_labels={missing_lbl}, labels_without_scores={missing_scr})"
        )

    shared_ids = sorted(set(scores_by_id) & set(labels_by_id))
    if not shared_ids:
        raise ValueError("zero overlapping sample_id records between scores and labels")

    joined: list[dict[str, Any]] = []
    tiny = np.finfo(np.float64).tiny
    for sid in shared_ids:
        s_row = scores_by_id[sid]
        l_row = labels_by_id[sid]
        ghost = s_row["ghost"]
        gamma_sq = float(ghost["gamma_sq"])
        task = l_row.get("task_type") or s_row.get("task_type") or "unspecified"
        joined.append(
            {
                "sample_id": sid,
                "task_type": str(task),
                "modality": str(s_row.get("modality", l_row.get("modality", "unknown"))),
                "cosine": float(ghost["cosine"]),
                "dot": float(ghost["dot"]),
                "gamma_sq": gamma_sq,
                "log_grad_norm": 0.5 * math.log(max(gamma_sq, float(tiny))),
                "axes": _extract_label_axes(l_row),
            }
        )

    task_types = sorted({r["task_type"] for r in joined})
    strata: dict[str, Any] = {}
    for task in task_types:
        if task == "unspecified" and len(task_types) == 1:
            continue
        sub = [r for r in joined if r["task_type"] == task]
        strata[task] = _analyze_stratum(
            sub, bootstrap_draws=bootstrap_draws, seed=bootstrap_seed
        )
    strata["all"] = _analyze_stratum(
        joined, bootstrap_draws=bootstrap_draws, seed=bootstrap_seed
    )

    summary: dict[str, Any] = {
        "status": "passed",
        "scored_candidates": len(score_rows),
        "label_records": len(label_rows),
        "joined_candidates": len(joined),
        "task_types": task_types,
        "bootstrap_draws": bootstrap_draws,
        "bootstrap_seed": bootstrap_seed,
        "strata": strata,
    }

    if out_dir is not None:
        out_root = Path(out_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        summary_path = out_root / "correlation_summary.json"
        report_path = out_root / "CORRELATION_REPORT.md"
        summary_path.write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        report_path.write_text(
            render_correlation_markdown(summary), encoding="utf-8"
        )
        summary["summary_path"] = str(summary_path)
        summary["report_path"] = str(report_path)

    return summary
