"""Score predicted coilsets on an evaluation set, instance by instance.

Two backends give the same four metrics: ``physics`` (``coilgen.physics`` on the official grids,
float64) and ``desc`` (the official DESC code, through the resumable ``desc_runner``). Scores follow
the benchmark: a wrong coil count, a failed prediction or a non-finite metric gives ``S = 0``.
``crosses_plasma``, ``total_length`` and ``mean_eps`` are informative; the benchmark ignores them.
"""

from __future__ import annotations

import subprocess
import time
from collections.abc import Callable
from functools import cache as memoize
from importlib.metadata import version as package_version
from pathlib import Path

import numpy as np
import pandas as pd

from coilgen.analysis.scoring import instance_scores
from coilgen.data import SHORT_METRIC_NAMES, load_boundaries
from coilgen.data.config import REPO_ROOT
from coilgen.eval.cache import MetricsCache, read_jsonl, repair_jsonl
from coilgen.eval.sets import ID, EvalSet
from coilgen.eval.stats import N_BOOT, breakdown

BACKENDS = ("physics", "desc")
PHYSICS_VERSION = "v1"
"""Bump when ``coilgen.physics.metrics.evaluate`` changes its numbers, so old cache entries are not
reused. ``tests/eval/test_harness.py`` fails if the numbers move and this was forgotten."""

Progress = Callable[[str], None]


class PendingJobs(RuntimeError):
    """The DESC run stopped at ``max_jobs``; call again (in a fresh process) to continue."""

    def __init__(self, left: int):
        super().__init__(f"{left} DESC evaluations still pending")
        self.left = left


@memoize
def evaluator_version(backend: str) -> str:
    """Short string identifying the code and grids that produce the metrics."""
    if backend == "physics":
        from coilgen.physics.metrics import OFFICIAL_GRID

        return "-".join([PHYSICS_VERSION, *map(str, OFFICIAL_GRID)])
    if backend == "desc":
        sub = REPO_ROOT / "external" / "coilstellaration"
        pin = subprocess.run(
            ["git", "-C", str(sub), "rev-parse", "--short=7", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        return f"{package_version('desc-opt')}-{pin}"
    raise ValueError(f"unknown backend {backend!r}; expected one of {BACKENDS}")


def _finite(coeffs: np.ndarray, currents: np.ndarray) -> bool:
    return bool(np.isfinite(coeffs).all() and np.isfinite(currents).all())


def _degenerate(coeffs: np.ndarray, currents: np.ndarray) -> bool:
    """A coil collapsed to a point, or no current at all: DESC returns NaN, while the safeguards
    against division by zero in ``coilgen.physics`` would return 0 (a perfect curvature or field
    error)."""
    shape_modes = np.delete(coeffs, coeffs.shape[-1] // 2, axis=-1)
    return bool((np.abs(shape_modes).max((1, 2)) == 0).any() or np.abs(currents).max() == 0)


def _run_physics(
    jobs: dict[str, int],
    es: EvalSet,
    coeffs: np.ndarray,
    currents: np.ndarray,
    store: MetricsCache,
    progress: Progress | None,
) -> None:
    """Evaluate ``jobs`` (key -> instance), saving to the cache after every few blocks."""
    import jax

    from coilgen.eval.fast import OUTPUTS, evaluate_many

    block = 4 if jax.default_backend() == "cpu" else 32
    keys = np.array(list(jobs))
    index = np.array(list(jobs.values()))
    shapes = np.stack([es.nfp[index], es.n_coils[index]], 1)
    done, t0 = 0, time.time()
    for shape in np.unique(shapes, axis=0):
        group = np.flatnonzero((shapes == shape).all(1))
        for s in range(0, len(group), 4 * block):
            g = group[s : s + 4 * block]
            i = index[g]
            res = evaluate_many(
                es.r_cos[i],
                es.z_sin[i],
                coeffs[i],
                currents[i],
                es.nfp[i],
                es.n_coils[i],
                block=block,
            )
            store.add({k: {o: res[o][j].tolist() for o in OUTPUTS} for j, k in enumerate(keys[g])})
            done += len(g)
            if progress:
                progress(f"{done}/{len(jobs)} evaluated, {(time.time() - t0) / done:.2f} s each")


def _run_desc(
    jobs: dict[str, int],
    es: EvalSet,
    coeffs: np.ndarray,
    currents: np.ndarray,
    store: MetricsCache,
    jsonl: Path,
    max_jobs: int | None,
) -> dict[str, str]:
    """Run the pending DESC ``jobs``; returns the failed ones (key -> message), which are not
    cached. Raises :class:`PendingJobs` if ``max_jobs`` was reached."""
    from coilgen.analysis.desc_runner import DescJob, run_jobs

    repair_jsonl(jsonl)  # desc_runner does not tolerate an interrupted last line
    ids = es.requirements_id
    todo = []
    for key, i in jobs.items():
        k = es.n_coils[i]
        coilset = {f"coil_{a}_n": coeffs[i, :k, j].tolist() for j, a in enumerate("xyz")}
        coilset |= {
            "currents": currents[i, :k].tolist(),
            "n_field_periods": int(es.nfp[i]),
            "is_stellarator_symmetric": True,
        }
        todo.append(DescJob(key, ids[i], "eval", coilset))
    equilibria = load_boundaries(np.unique(es.boundary_id))["desc_equilibrium_id"].to_dict()
    left = run_jobs(todo, es.rows.set_index(ID), jsonl, equilibria, max_jobs=max_jobs)
    records = [r for r in read_jsonl(jsonl) if r["key"] in jobs]
    store.add({r["key"]: {"metrics": r["achieved"]} for r in records if not r["error"]})
    if left:
        raise PendingJobs(left)
    return {r["key"]: r["error"] for r in records if r["error"]}


def _geometry_checks(es: EvalSet, coeffs: np.ndarray, currents: np.ndarray, i: int) -> dict:
    """``crosses_plasma`` and ``total_length`` of instance ``i``, as in ``physics.evaluate``."""
    import jax
    import jax.numpy as jnp

    from coilgen.physics import curves, surface
    from coilgen.physics.metrics import OFFICIAL_GRID

    with jax.enable_x64(True):
        c = jnp.asarray(coeffs[i, : es.n_coils[i]], jnp.float64)
        points = curves.evaluate(c, curves.parameter_grid(OFFICIAL_GRID.coil)).reshape(-1, 3)
        r, z = jnp.asarray(es.r_cos[i]), jnp.asarray(es.z_sin[i])
        return {
            "crosses_plasma": float(surface.inside(r, z, int(es.nfp[i]), points).any()),
            "total_length": float(curves.length(c).sum()),
        }


def evaluate_coilsets(
    eval_set: EvalSet,
    coeffs: np.ndarray,
    currents: np.ndarray,
    n_coils: np.ndarray,
    backend: str = "physics",
    *,
    jsonl: Path | None = None,
    max_jobs: int | None = None,
    cache_root: Path | None = None,
    n_boot: int = N_BOOT,
    progress: Progress | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Metrics and scores of one coilset per instance of ``eval_set``.

    Args:
        coeffs: ``[n, >= max(n_coils), 3, 2N + 1]`` metres, DESC layout; currents ``[n, ...]`` A.
        n_coils: coils predicted for each instance (0 = the model failed).
        backend: ``"physics"`` or ``"desc"``.
        jsonl, max_jobs: checkpoint (required) and jobs per call of the DESC backend.
        cache_root: folder of the metrics cache (default ``outputs/cache``).

    Returns:
        One row per instance (in set order) and the summary of :func:`summarize`.

    Raises:
        PendingJobs: the DESC backend stopped after ``max_jobs`` with work left.
    """
    n = len(eval_set)
    coeffs, currents = np.asarray(coeffs, float), np.asarray(currents, float)
    n_coils = np.asarray(n_coils, int)
    if not len(coeffs) == len(currents) == len(n_coils) == n:
        raise ValueError(f"expected {n} predictions, got {len(coeffs)}")
    if backend == "desc" and jsonl is None:
        raise ValueError("the desc backend needs a jsonl checkpoint path")
    store = MetricsCache(backend, evaluator_version(backend), cache_root)

    count_ok = n_coils == eval_set.n_coils
    keys: dict[int, str] = {}
    n_invalid = 0
    for i in np.flatnonzero(count_ok):
        c, cur = coeffs[i, : n_coils[i]], currents[i, : n_coils[i]]
        if not _finite(c, cur) or (backend == "physics" and _degenerate(c, cur)):
            n_invalid += 1
            continue
        keys[i] = store.key(eval_set.boundary_id[i], eval_set.nfp[i], c, cur)
    jobs: dict[str, int] = {}
    for i, k in keys.items():
        if k not in store:
            jobs.setdefault(k, i)
    if progress and keys:
        progress(f"{len(set(keys.values()) - set(jobs))} cached, {len(jobs)} to evaluate")
    failed: dict[str, str] = {}
    if jobs and backend == "physics":
        _run_physics(jobs, eval_set, coeffs, currents, store, progress)
    elif jobs:
        failed = _run_desc(jobs, eval_set, coeffs, currents, store, Path(jsonl), max_jobs)

    achieved = np.full((n, 4), np.nan)
    extras = {k: np.full(n, np.nan) for k in ("crosses_plasma", "total_length", "mean_eps")}
    for i, k in keys.items():
        record = store.get(k) or {}
        if "metrics" in record:
            achieved[i] = record["metrics"]
        if backend == "desc":
            record = _geometry_checks(eval_set, coeffs, currents, i)
        for name, column in extras.items():
            column[i] = record.get(name, np.nan)

    sc = instance_scores(achieved, eval_set.targets, count_ok)
    df = pd.DataFrame(
        {
            "requirements_id": eval_set.requirements_id,
            "boundary_id": eval_set.boundary_id,
            "stratum": eval_set.stratum,
            "nfp": eval_set.nfp,
            "nc": eval_set.n_coils,
            "n_coils_predicted": n_coils,
            "weight": eval_set.weights,
            **{f"target/{m}": eval_set.targets[:, j] for j, m in enumerate(SHORT_METRIC_NAMES)},
            **{f"achieved/{m}": achieved[:, j] for j, m in enumerate(SHORT_METRIC_NAMES)},
            **{f"violation/{m}": sc["violations"][:, j] for j, m in enumerate(SHORT_METRIC_NAMES)},
            "score": sc["score"],
            "strict": sc["strict"],
            **extras,
            "error": [failed.get(keys.get(i, "")) for i in range(n)],
            "backend": backend,
        }
    )
    summary = summarize(df, n_boot) | {
        "track": eval_set.track,
        "set": eval_set.name,
        "backend": backend,
        "evaluator_version": store.version,
        "n_wrong_coil_count": int((~count_ok).sum()),
        "n_invalid": n_invalid,
        "n_evaluator_errors": sum(k in failed for k in keys.values()),
    }
    return df, summary


def summarize(df: pd.DataFrame, n_boot: int = N_BOOT) -> dict:
    """Aggregates of a harness table: ``groups`` (see ``stats.breakdown``) and plasma crossings."""
    w = df["weight"].to_numpy()
    crossing = (df["crosses_plasma"] > 0).to_numpy()
    strict = df["strict"].to_numpy()
    return {
        "n": len(df),
        "weighted": bool(np.ptp(w) > 0),
        "groups": breakdown(df, n_boot),
        "crosses_plasma_share": float(np.average(crossing, weights=w)),
        "strict_not_crossing": float(np.average(strict & ~crossing, weights=w)),
        "median_total_length_m": float(df["total_length"].median()),
    }
