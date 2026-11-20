"""Single-pass consumption verification for reference sets and candidate runs."""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field


@dataclass
class PassReport:
    """Evidence that a dataset of sample IDs was consumed exactly once."""

    n_total: int = 0
    n_unique: int = 0
    duplicates: dict[str, int] = field(default_factory=dict)
    missing: list[str] = field(default_factory=list)
    expected_total: int | None = None

    @property
    def single_pass(self) -> bool:
        return (
            self.n_total == self.n_unique
            and not self.duplicates
            and not self.missing
            and (self.expected_total is None or self.n_total == self.expected_total)
        )

    def summary(self) -> str:
        lines = [
            f"  samples consumed : {self.n_total}",
            f"  unique ids       : {self.n_unique}",
            f"  duplicates       : {len(self.duplicates)}",
            f"  missing          : {len(self.missing)}",
        ]
        if self.expected_total is not None:
            lines.append(f"  expected total   : {self.expected_total}")
        lines.append(f"  SINGLE PASS      : {self.single_pass}")
        return "\n".join(lines)


def check_single_pass(
    consumed_ids: Iterable[str],
    *,
    expected_ids: Sequence[str] | None = None,
    expected_total: int | None = None,
) -> PassReport:
    """Build a :class:`PassReport` comparing consumed IDs against expected IDs."""
    ids = list(consumed_ids)
    counts = Counter(ids)
    report = PassReport(
        n_total=len(ids),
        n_unique=len(counts),
        duplicates={k: c for k, c in counts.items() if c > 1},
        expected_total=expected_total,
    )
    if expected_ids is not None:
        seen = set(counts)
        report.missing = [i for i in expected_ids if i not in seen]
        if report.expected_total is None:
            report.expected_total = len(expected_ids)
    return report


def assert_single_pass(report: PassReport) -> None:
    """Raise ``RuntimeError`` if any sample was duplicated, skipped, or miscounted."""
    if report.single_pass:
        return
    problems: list[str] = []
    if report.duplicates:
        worst = sorted(report.duplicates.items(), key=lambda kv: -kv[1])[:5]
        problems.append(
            f"{len(report.duplicates)} sample(s) consumed multiple times (worst: {worst})"
        )
    if report.missing:
        problems.append(
            f"{len(report.missing)} expected sample(s) missing (e.g. {report.missing[:5]})"
        )
    if report.expected_total is not None and report.n_total != report.expected_total:
        problems.append(
            f"consumed {report.n_total} samples, expected {report.expected_total}"
        )
    raise RuntimeError("dataset was not consumed in a single pass: " + "; ".join(problems))
