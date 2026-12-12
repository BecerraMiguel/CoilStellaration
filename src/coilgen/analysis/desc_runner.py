"""Resumable, single-process DESC evaluation of many coilsets (the official metric code path).

Each job = (key, ``requirements_id`` of a ``results`` row, variant name, coilset dict). The coilset
is evaluated with upstream ``metrics_utils_v2.evaluate_coilset_metrics`` on the DESC equilibrium of
the row's boundary (exactly what the leaderboard does) and scored against the row's targets.
Results are appended to a JSONL file; finished keys are skipped on restart.

Memory (PC Ryzen, 5.7 GB): one evaluation peaks at ~3.5-3.9 GB. Run ONE such process at a time.
Jobs are grouped by evaluator shape (N_FP, coil count) so compiled evaluators are reused; the
upstream evaluator LRU cache is capped at 2 entries to bound memory.
"""

from __future__ import annotations

import gc
import json
import os
import resource
import time
import warnings
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from coilgen.analysis.scoring import instance_scores
from coilgen.data.loading import METRIC_NAMES, metrics_array


@dataclass
class DescJob:
    key: str
    requirements_id: str
    variant: str
    coilset: dict
    meta: dict | None = None


def done_keys(path: Path) -> set[str]:
    if not path.exists():
        return set()
    keys = set()
    for line in path.read_text().splitlines():
        if line.strip():
            keys.add(json.loads(line)["key"])
    return keys


def read_results(path: Path) -> pd.DataFrame:
    """Load a JSONL results file as a flat DataFrame."""
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return pd.json_normalize(rows)


def _peak_rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def run_jobs(
    jobs: Iterable[DescJob],
    rows: pd.DataFrame,
    out_path: Path,
    equilibrium_ids: dict[str, str],
    log_every: int = 10,
    max_jobs: int | None = None,
) -> int | None:
    """Evaluate ``jobs`` and append one JSON line per job to ``out_path``.

    Args:
        jobs: jobs to run (already-done keys in ``out_path`` are skipped).
        rows: ``results`` rows indexed by ``requirements_id`` with the target-metric source
            columns, ``constellaration_boundary_id`` and ``reqs/n_coils_per_half_period``.
        out_path: JSONL checkpoint.
        equilibrium_ids: boundary id -> ConStellaration ``desc_equilibrium_id``.
        max_jobs: run at most this many pending jobs, then return. Memory of a long DESC process
            grows with every new equilibrium (JAX/DESC caches); on a 5.7 GB machine run chunks of
            ~40 jobs in fresh processes (``scripts/fase1/run_desc_chunks.sh``).

    Returns:
        Number of jobs still pending after this call, or ``None`` if nothing was pending.
    """
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    from coilstellaration import coilset_utils, data_utils, desc_utils, metrics_utils_v2, types

    metrics_utils_v2._EVALUATOR_CACHE_MAX = 2  # bound memory (runtime setting, upstream untouched)

    done = done_keys(out_path)
    todo = [j for j in jobs if j.key not in done]
    if not todo:
        print(f"{out_path.name}: nothing to do ({len(done)} done)")
        return None
    # group by evaluator shape, then boundary, to reuse compilation and equilibria
    todo.sort(
        key=lambda j: (
            j.coilset["n_field_periods"],
            len(j.coilset["currents"]),
            len(j.coilset["coil_x_n"][0]),
            rows.loc[j.requirements_id, "constellaration_boundary_id"],
            j.key,
        )
    )
    n_pending = len(todo)
    if max_jobs is not None:
        todo = todo[:max_jobs]
    boundaries = sorted({rows.loc[j.requirements_id, "constellaration_boundary_id"] for j in todo})
    t0 = time.perf_counter()
    eq_records = data_utils.load_desc_equilibria_by_ids([equilibrium_ids[b] for b in boundaries])
    print(
        f"{time.strftime('%H:%M:%S')} {out_path.name}: running {len(todo)} of {n_pending} "
        f"pending jobs ({len(done)} already done), {len(boundaries)} "
        f"boundaries; equilibria loaded in {time.perf_counter() - t0:.0f}s"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    current_boundary, eq = None, None
    t_start = time.perf_counter()
    for i, job in enumerate(todo):
        row = rows.loc[job.requirements_id]
        bid = row["constellaration_boundary_id"]
        t0 = time.perf_counter()
        if bid != current_boundary:
            eq = None
            gc.collect()
            eq = desc_utils.desc_equilibrium_to_desc_object(eq_records[equilibrium_ids[bid]])
            current_boundary = bid
        record: dict = {"key": job.key, "requirements_id": job.requirements_id}
        record["variant"] = job.variant
        record["boundary_id"] = bid
        record["meta"] = job.meta or {}
        try:
            coilset = coilset_utils.coilstellaration_to_desc(
                types.Coilset.model_validate(job.coilset), check_intersection=False
            )
            with warnings.catch_warnings(action="ignore"):
                metrics = metrics_utils_v2.evaluate_coilset_metrics(eq=eq, coilset=coilset)
            achieved = data_utils.metrics_to_requirement_metrics(metrics)
            g = np.array([float(getattr(achieved, m)) for m in METRIC_NAMES])
            n_coils = int(achieved.n_coils_per_half_period)
            record["error"] = None
        except Exception as exc:  # noqa: BLE001 - record and continue
            g = np.full(4, np.nan)
            n_coils = -1
            record["error"] = f"{type(exc).__name__}: {exc}"[:300]
        target = metrics_array(row.to_frame().T)[0]
        ok = n_coils == int(row["reqs/n_coils_per_half_period"])
        sc = instance_scores(g[None], target[None], np.array([ok]))
        record.update(
            {
                "achieved": g.tolist(),
                "target": target.tolist(),
                "n_coils": n_coils,
                "violations": [float(x) for x in sc["violations"][0]],
                "score": float(sc["score"][0]),
                "strict": bool(sc["strict"][0]),
                "seconds": time.perf_counter() - t0,
                "peak_rss_mb": _peak_rss_mb(),
            }
        )
        with out_path.open("a") as f:
            f.write(json.dumps(record) + "\n")
        if (i + 1) % log_every == 0 or i == len(todo) - 1:
            el = time.perf_counter() - t_start
            print(
                f"  {time.strftime('%H:%M:%S')} {i + 1}/{len(todo)} done, {el / 60:.1f} min, "
                f"last {record['seconds']:.1f}s, peak RSS {record['peak_rss_mb']:.0f} MB",
                flush=True,
            )
    return n_pending - len(todo)
