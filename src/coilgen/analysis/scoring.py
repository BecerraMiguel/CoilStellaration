"""Vectorised re-implementation of the benchmark score (upstream ``benchmark/scoring.py``).

Same formulas as upstream ``ScoringSettings()`` defaults, on arrays of many instances at once:

- violation ``v_i = max(0, (g_i - t_i) / max(|t_i|, 1e-6))`` for upper bounds (curvature, field
  error) and ``(t_i - g_i) / ...`` for lower bounds (the two distances); non-finite -> ``inf``;
- soft score ``s_i = exp(-v_i / alpha_i)``, ``alpha = (0.10, 0.10, 0.10, 0.25)``;
- instance score ``S = (prod s_i)^(1/4)`` (geometric mean); wrong coil count -> ``S = 0``;
- strictly feasible iff every ``v_i <= 1e-3``.

Parity with upstream is tested in ``tests/test_scoring.py``. Metric order everywhere is
``coilgen.data.METRIC_NAMES``: (d_CC, d_CP, kappa, eps).
"""

from __future__ import annotations

import numpy as np

ALPHA = np.array([0.10, 0.10, 0.10, 0.25])
"""Soft-score tolerances alpha_i in metric order (d_CC, d_CP, kappa, eps)."""
LOWER_BOUND = np.array([True, True, False, False])
"""True for lower-bound metrics (distances), False for upper-bound ones."""
TARGET_FLOOR = 1e-6
STRICT_TOL = 1e-3


def violations(achieved: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Normalised violations, shape ``[..., 4]`` (dimensionless, >= 0, ``inf`` if non-finite)."""
    g = np.asarray(achieved, dtype=float)
    t = np.asarray(target, dtype=float)
    denom = np.maximum(np.abs(t), TARGET_FLOOR)
    raw = np.where(LOWER_BOUND, t - g, g - t) / denom
    v = np.maximum(raw, 0.0)
    return np.where(np.isfinite(g) & np.isfinite(t), v, np.inf)


def soft_scores(v: np.ndarray) -> np.ndarray:
    """``s_i = exp(-v_i / alpha_i)``, shape ``[..., 4]``."""
    return np.exp(-np.asarray(v, dtype=float) / ALPHA)


def instance_scores(
    achieved: np.ndarray,
    target: np.ndarray,
    coil_count_ok: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Per-instance score pieces.

    Args:
        achieved: achieved metrics, shape ``[n, 4]``.
        target: benchmark targets, shape ``[n, 4]``.
        coil_count_ok: optional bool ``[n]``; False forces ``S = 0`` and ``v = inf``.

    Returns:
        dict with ``violations`` ``[n, 4]``, ``soft`` ``[n, 4]``, ``score`` ``[n]`` and
        ``strict`` ``[n]`` (bool).
    """
    v = violations(achieved, target)
    if coil_count_ok is not None:
        v = np.where(np.asarray(coil_count_ok)[:, None], v, np.inf)
    s = soft_scores(v)
    with np.errstate(divide="ignore"):
        score = np.where(np.all(s > 0, axis=-1), np.exp(np.log(s).mean(axis=-1)), 0.0)
    strict = np.all(v <= STRICT_TOL, axis=-1)
    return {"violations": v, "soft": s, "score": score, "strict": strict}


def summarize(score: np.ndarray, strict: np.ndarray) -> dict[str, float]:
    """Benchmark aggregates (upstream ``aggregate_instances``)."""
    score = np.asarray(score, dtype=float)
    return {
        "mean": float(score.mean()),
        "median": float(np.median(score)),
        "p10": float(np.quantile(score, 0.10)),
        "feasibility_rate_0p9": float((score >= 0.9).mean()),
        "strict_feasibility": float(np.asarray(strict, dtype=bool).mean()),
    }


def neg_log_score(v: np.ndarray) -> np.ndarray:
    """``-ln S = (1/4) sum_i v_i / alpha_i`` (the score as a loss), shape ``[...]``."""
    return 0.25 * (np.asarray(v, dtype=float) / ALPHA).sum(axis=-1)
