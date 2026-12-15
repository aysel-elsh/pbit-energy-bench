"""Summarise repeated benchmark runs: mean and 95% confidence interval.

Energy readings on a Pi vary run to run (thermal throttling, background
daemons, USB supply noise), so one run per size is not enough to say which
model wins. ``bench.run(..., repeats=R)`` writes R rows per (model, n), and
``summarize`` collapses them into a mean with a Student-t confidence interval.
No SciPy needed.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Mapping

__all__ = ["t_critical_95", "mean_ci", "summarize", "SUMMARY_METRICS"]

# Two-sided 95% Student-t critical values, df = 1 .. 30.
_T95 = [
    12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
    2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
    2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042,
]

SUMMARY_METRICS = ("net_energy_per_inference_j", "time_per_inference_s", "bit_accuracy", "avg_w")


def t_critical_95(df: int) -> float:
    """Two-sided 95% t critical value for ``df`` degrees of freedom."""
    if df < 1:
        raise ValueError("need at least 2 samples (df >= 1)")
    if df <= len(_T95):
        return _T95[df - 1]
    # Cornish-Fisher expansion around z = 1.96; error < 0.001 for df > 30.
    z = 1.959964
    return z + (z**3 + z) / (4 * df) + (5 * z**5 + 16 * z**3 + 3 * z) / (96 * df**2)


def mean_ci(values: Iterable[float]) -> tuple[float, float, int]:
    """Return (mean, 95% CI half-width, n). Half-width is NaN for n < 2."""
    xs = [float(v) for v in values]
    n = len(xs)
    if n == 0:
        raise ValueError("no values")
    mean = sum(xs) / n
    if n < 2:
        return mean, math.nan, n
    var = sum((x - mean) ** 2 for x in xs) / (n - 1)
    return mean, t_critical_95(n - 1) * math.sqrt(var / n), n


def summarize(rows: Iterable[Mapping[str, object]],
              metrics: Iterable[str] = SUMMARY_METRICS) -> list[dict[str, object]]:
    """Group benchmark rows by (model, n) and give mean and CI per metric.

    Each output row has ``model``, ``n``, ``runs`` and, for every metric,
    ``<metric>_mean`` and ``<metric>_ci95`` (the half-width, so the interval
    is mean +- ci95). Rows keep the order in which each (model, n) first
    appeared.
    """
    metrics = tuple(metrics)
    groups: dict[tuple[str, int], list[Mapping[str, object]]] = defaultdict(list)
    for row in rows:
        groups[(str(row["model"]), int(row["n"]))].append(row)

    out = []
    for (model, n), grp in groups.items():
        rec: dict[str, object] = {"model": model, "n": n, "runs": len(grp)}
        for m in metrics:
            mean, half, _ = mean_ci(float(r[m]) for r in grp)
            rec[f"{m}_mean"] = mean
            rec[f"{m}_ci95"] = half
        out.append(rec)
    return out
