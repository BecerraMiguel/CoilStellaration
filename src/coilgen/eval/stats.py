"""Aggregates, boundary-bootstrap confidence intervals and model comparisons (NumPy only).

Rows of one boundary are correlated (several requirement sets on the same plasma), so every
interval and p-value resamples **boundaries** with all their rows, not rows.

With weights (``dev-300``), means are weighted averages and quantiles invert the weighted empirical
distribution; without them the point estimates are exactly the benchmark's.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from coilgen.analysis.scoring import STRICT_TOL, summarize
from coilgen.data.loading import SHORT_METRIC_NAMES
from coilgen.data.tracks import STRATA

N_BOOT = 2000
MEANS = ("mean", "feasibility_rate_0p9", "strict_feasibility")
QUANTILES = {"median": 0.5, "p10": 0.1}


def aggregate(
    score: np.ndarray, strict: np.ndarray, weights: np.ndarray | None = None
) -> dict[str, float]:
    """Mean, median, p10, share with S >= 0.9 and strict feasibility."""
    if weights is None or np.ptp(weights) == 0:
        return summarize(score, strict)
    out = {
        k: float(np.average(x, weights=weights))
        for k, x in zip(MEANS, _mean_terms(score, strict), strict=True)
    }
    for k, q in QUANTILES.items():
        out[k] = float(np.quantile(score, q, weights=weights, method="inverted_cdf"))
    return out


def _mean_terms(score, strict) -> np.ndarray:
    score = np.asarray(score, float)
    return np.stack([score, score >= 0.9, np.asarray(strict, float)])


def boundary_draws(n_boundaries: int, n_boot: int = N_BOOT, seed: int = 0) -> np.ndarray:
    """How often each boundary appears in each bootstrap sample, ``[n_boot, n_boundaries]``."""
    rng = np.random.default_rng(seed)
    p = np.full(n_boundaries, 1 / n_boundaries)
    return rng.multinomial(n_boundaries, p, size=n_boot).astype(float)


def _boot_means(draws: np.ndarray, code: np.ndarray, w: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Weighted mean of each row of ``x [M, n]`` in each sample, ``[n_boot, M]``."""
    nb = draws.shape[1]
    num = np.stack([np.bincount(code, w * row, nb) for row in x], 1)
    return (draws @ num) / (draws @ np.bincount(code, w, nb))[:, None]


def _boot_quantiles(draws, code, w, score, qs, batch: int = 200) -> np.ndarray:
    """Weighted inverted-CDF quantiles of ``score`` in each sample, ``[n_boot, len(qs)]``."""
    order = np.argsort(score)
    x, code, w = score[order], code[order], w[order]
    out = []
    for s in range(0, len(draws), batch):
        cum = np.cumsum(draws[s : s + batch][:, code] * w, axis=1)
        level = np.asarray(qs)[:, None] * cum[:, -1] * (1 - 1e-12)
        out.append(np.stack([x[(cum < lv[:, None]).sum(1)] for lv in level], 1))
    return np.concatenate(out)


def _interval(samples: np.ndarray, level: float = 0.95) -> list[float]:
    tail = (1 - level) / 2
    return [float(v) for v in np.quantile(samples, [tail, 1 - tail])]


def bootstrap_ci(
    score: np.ndarray,
    strict: np.ndarray,
    boundary_id: np.ndarray,
    weights: np.ndarray | None = None,
    n_boot: int = N_BOOT,
    seed: int = 0,
) -> dict[str, list[float]]:
    """95 % percentile intervals of every :func:`aggregate`, resampling boundaries.

    A rate of exactly 0 or 1 gives a zero-width interval: the bootstrap cannot see rarer events.
    """
    names, code = np.unique(np.asarray(boundary_id).astype(str), return_inverse=True)
    score = np.asarray(score, float)
    w = np.ones(len(score)) if weights is None else np.asarray(weights, float)
    draws = boundary_draws(len(names), n_boot, seed)
    means = _boot_means(draws, code, w, _mean_terms(score, strict))
    quantiles = _boot_quantiles(draws, code, w, score, list(QUANTILES.values()))
    out = {k: _interval(means[:, i]) for i, k in enumerate(MEANS)}
    return out | {k: _interval(quantiles[:, i]) for i, k in enumerate(QUANTILES)}


def paired_comparison(
    score_a: np.ndarray,
    score_b: np.ndarray,
    strict_a: np.ndarray,
    strict_b: np.ndarray,
    boundary_id: np.ndarray,
    weights: np.ndarray | None = None,
    n_boot: int = N_BOOT,
    seed: int = 0,
) -> dict[str, dict]:
    """``A - B`` of the mean score and of strict feasibility on the same instances.

    ``strict`` may be an average over seeds (between 0 and 1); ``only_a`` and ``only_b`` then count
    the instances where that side passes more often. ``p`` is the two-sided bootstrap p-value of
    "no difference": twice the smaller share of samples on either side of zero (at least
    ``2 / (n_boot + 1)``).
    """
    names, code = np.unique(np.asarray(boundary_id).astype(str), return_inverse=True)
    sa, sb = np.asarray(strict_a, float), np.asarray(strict_b, float)
    x = np.stack([np.asarray(score_a, float) - np.asarray(score_b, float), sa - sb])
    w = np.ones(len(code)) if weights is None else np.asarray(weights, float)
    boot = _boot_means(boundary_draws(len(names), n_boot, seed), code, w, x)
    out: dict[str, dict] = {}
    for i, name in enumerate(("mean", "strict_feasibility")):
        side = min((boot[:, i] <= 0).sum(), (boot[:, i] >= 0).sum())
        out[name] = {
            "difference": float(np.average(x[i], weights=w)),
            "ci95": _interval(boot[:, i]),
            "p": float(min(1.0, 2 * (side + 1) / (n_boot + 1))),
        }
    out["strict_feasibility"] |= {"only_a": int((sa > sb).sum()), "only_b": int((sb > sa).sum())}
    return out


def compare_frames(a: pd.DataFrame, b: pd.DataFrame, **kw) -> dict[str, dict]:
    """:func:`paired_comparison` of two harness tables, matched by ``requirements_id``."""
    b = b.set_index("requirements_id")
    if set(a["requirements_id"]) != set(b.index):
        raise ValueError("the two tables cover different instances")
    b = b.loc[a["requirements_id"]]
    return paired_comparison(
        a["score"], b["score"], a["strict"], b["strict"], a["boundary_id"], a["weight"], **kw
    )


def violation_stats(violations: np.ndarray, weights: np.ndarray | None = None) -> dict[str, dict]:
    """Per metric: share violated (``v > 1e-3``, the strict tolerance) and median violation among
    the violated instances. Invalid predictions count as violated with ``v = inf``."""
    w = np.ones(len(violations)) if weights is None else np.asarray(weights, float)
    out = {}
    for i, name in enumerate(SHORT_METRIC_NAMES):
        v = violations[:, i]
        bad = v > STRICT_TOL
        median = None
        if bad.any():
            median = float(np.quantile(v[bad], 0.5, weights=w[bad], method="inverted_cdf"))
        out[name] = {
            "violated_share": float(np.average(bad, weights=w)),
            "median_violation": median,
        }
    return out


def groups(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Row masks of the standard views: all, each stratum, without loose, each (N_FP, N_C)."""
    out = {"all": np.ones(len(df), bool)}
    out |= {s: (df["stratum"] == s).to_numpy() for s in STRATA}
    out["no_loose"] = (df["stratum"] != "loose").to_numpy()
    cells = df[["nfp", "nc"]].drop_duplicates().sort_values(["nfp", "nc"])
    if len(cells) > 1:
        for nfp, nc in cells.itertuples(index=False):
            out[f"nfp{nfp}_nc{nc}"] = ((df["nfp"] == nfp) & (df["nc"] == nc)).to_numpy()
    return {k: m for k, m in out.items() if m.any()}


def breakdown(df: pd.DataFrame, n_boot: int = N_BOOT, seed: int = 0) -> dict[str, dict]:
    """Aggregates, intervals and violations of a harness table for each of :func:`groups`."""
    v = df[[f"violation/{m}" for m in SHORT_METRIC_NAMES]].to_numpy()
    out = {}
    for name, m in groups(df).items():
        g = df[m]
        args = (g["score"].to_numpy(), g["strict"].to_numpy())
        w = g["weight"].to_numpy()
        out[name] = {
            "n": len(g),
            "n_boundaries": int(g["boundary_id"].nunique()),
            **aggregate(*args, w),
            "ci95": bootstrap_ci(*args, g["boundary_id"].to_numpy(), w, n_boot, seed),
            "violations": violation_stats(v[m], w),
        }
    return out


def aggregate_seeds(
    runs: Sequence[Mapping[str, float]], keys: Sequence[str] | None = None
) -> dict[str, dict]:
    """Mean and sample standard deviation over seeds of every number in ``runs``.

    ``runs`` are flat mappings with the same keys, e.g. ``summary["groups"]["all"]`` of each seed.
    """
    numbers = [k for k, v in runs[0].items() if isinstance(v, int | float | np.number)]
    out = {}
    for k in keys or numbers:
        x = np.array([r[k] for r in runs], float)
        sd = float(x.std(ddof=1)) if len(x) > 1 else None
        out[k] = {"mean": float(x.mean()), "sd": sd, "values": x.tolist()}
    return out
