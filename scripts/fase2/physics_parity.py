"""Parity of ``coilgen.physics`` with the official evaluator, without running DESC (gate P1).

Two sources of ground truth computed by DESC elsewhere:

- ``refs``: the dataset's stored metrics of reference coilsets (own train split), stratified over
  every (N_FP, N_C) cell and stratum.
- ``public``: per-instance violations published by the leaderboard for submitted models, together
  with the coilsets they predicted. Where a violation is positive the achieved metric is known:
  ``g = t (1 -+ v)``. These coilsets are far from optimal, some cross the plasma. ANALYSIS ONLY:
  eval-split instances, never used for training.

Writes ``docs/reports/figures/fase2/numbers_parity.json``.

    uv run python scripts/fase2/physics_parity.py refs --n 2400
    uv run python scripts/fase2/physics_parity.py public --per-model 300
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import jax
import numpy as np
import pandas as pd

from coilgen.analysis import scoring
from coilgen.analysis.public_results import aligned_instances, benchmark_instances, list_submissions
from coilgen.data import (
    METRIC_NAMES,
    SHORT_METRIC_NAMES,
    assign_own_split,
    benchmark_mask,
    coilset_index,
    load_boundaries,
    load_coilset_cache,
    load_results,
    metrics_array,
)
from coilgen.eval.fast import evaluate_many, pack_coilsets

OUT = Path(__file__).resolve().parents[2] / "docs/reports/figures/fase2/numbers_parity.json"
NFP_COLUMN, NC_COLUMN = "boundary.n_field_periods", "reqs/n_coils_per_half_period"
PUBLIC = {  # one good and several bad models per track
    "fixed_shape": ("direct@083eae4:model", "circle-baseline", "models@6bafa33:mlp_DHm"),
    "variable_shape": ("direct@dfbb872:variable", "models@6bafa33:per_coil_D39"),
}


def relative_error_stats(rel: np.ndarray) -> dict:
    """Statistics of |relative error| per metric (columns), ignoring NaN (unknown truth)."""
    out = {}
    for i, name in enumerate(SHORT_METRIC_NAMES):
        x = np.abs(rel[:, i])
        x = x[np.isfinite(x)]
        if not len(x):
            out[name] = {"n": 0}
            continue
        out[name] = {
            "n": len(x),
            "median": float(np.median(x)),
            "p99": float(np.quantile(x, 0.99)),
            "max": float(x.max()),
            "share_above_1e-3": float((x > 1e-3).mean()),
        }
    return out


def run(rows: pd.DataFrame, coeffs, currents) -> tuple[dict, float]:
    b = load_boundaries().loc[rows["constellaration_boundary_id"]]
    t0 = time.time()
    res = evaluate_many(
        np.stack(b["r_cos"].to_list()),
        np.stack(b["z_sin"].to_list()),
        coeffs,
        currents,
        rows[NFP_COLUMN].to_numpy(int),
        rows[NC_COLUMN].to_numpy(int),
        progress=lambda m: print("  " + m, flush=True),
    )
    return res, (time.time() - t0) / len(rows)


def refs(n: int, seed: int) -> dict:
    df = load_results()
    df = df[benchmark_mask(df, "variable_shape") & (assign_own_split(df) == "train")]
    groups = df.groupby([NFP_COLUMN, NC_COLUMN, "benchmark/stratification"])
    per = int(np.ceil(n / groups.ngroups))
    rows = pd.concat([g.sample(min(per, len(g)), random_state=seed) for _, g in groups])
    cache = load_coilset_cache("desc")
    index = coilset_index(cache)
    c = cache.take([index[i] for i in rows["desc_coilset_id"]])
    res, seconds = run(rows, c.xyz, c.currents)
    target = metrics_array(rows)
    rel = res["metrics"] / target - 1
    strict = scoring.instance_scores(res["metrics"], target)["strict"]
    worst = rows.assign(**{f"rel_{m}": rel[:, i] for i, m in enumerate(SHORT_METRIC_NAMES)})
    worst = worst.loc[np.abs(rel).max(1) > 1e-4]
    cols = ["requirements_id", NFP_COLUMN, NC_COLUMN, *[f"rel_{m}" for m in SHORT_METRIC_NAMES]]
    print(worst[cols].head(20).to_string())
    crossing = pd.Series(res["crosses_plasma"] > 0, index=rows["benchmark/stratification"])
    return {
        "n": len(rows),
        "cells": groups.ngroups,
        "relative_error": relative_error_stats(rel),
        "reference_is_strict": float(strict.mean()),
        "reference_crosses_plasma": crossing.groupby(level=0).mean().to_dict(),
        "seconds_per_instance": seconds,
        "device": str(jax.devices()[0]),
    }


def public(per_model: int, seed: int) -> dict:
    subs, out = list_submissions(), {}
    for track, wanted in PUBLIC.items():
        inst = benchmark_instances(track)
        for pattern in wanted:
            sub = next(s for s in subs if pattern in s.label)
            cols = ("boundary_id", "score", "strictly_feasible", "coilset_json")
            pub = aligned_instances(sub, track, (*cols, *(f"violation/{m}" for m in METRIC_NAMES)))
            assert (pub["boundary_id"] == inst["constellaration_boundary_id"]).all()
            pick = np.sort(np.random.default_rng(seed).permutation(len(pub))[:per_model])
            pub, rows = pub.iloc[pick], inst.iloc[pick]
            coeffs, currents, _ = pack_coilsets([json.loads(c) for c in pub["coilset_json"]])
            res, seconds = run(rows, coeffs, currents)
            target = metrics_array(rows)
            v = pub[[f"violation/{m}" for m in METRIC_NAMES]].to_numpy()
            truth = np.where(scoring.LOWER_BOUND, target * (1 - v), target * (1 + v))
            rel = np.where(v > 0, res["metrics"] / np.where(truth == 0, np.nan, truth) - 1, np.nan)
            ours = scoring.instance_scores(res["metrics"], target)
            gap = np.abs(ours["score"] - pub["score"].to_numpy())
            out[f"{track}/{sub.label}"] = {
                "n": len(pick),
                "relative_error_where_violated": relative_error_stats(rel),
                "max_violation_difference": float(np.nanmax(np.abs(ours["violations"] - v))),
                "strict_agreement": float(
                    (ours["strict"] == pub["strictly_feasible"].to_numpy()).mean()
                ),
                "max_score_difference": float(gap.max()),
                "mean_score_ours": float(ours["score"].mean()),
                "mean_score_official": float(pub["score"].mean()),
                "crosses_plasma": float(res["crosses_plasma"].mean()),
                "seconds_per_instance": seconds,
            }
            print(sub.label, json.dumps(out[f"{track}/{sub.label}"], indent=1), flush=True)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("what", choices=["refs", "public"])
    p.add_argument("--n", type=int, default=2400)
    p.add_argument("--per-model", type=int, default=300)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=OUT)
    a = p.parse_args()
    result = refs(a.n, a.seed) if a.what == "refs" else public(a.per_model, a.seed)
    numbers = json.loads(a.out.read_text()) if a.out.exists() else {}
    numbers[a.what] = result
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(numbers, indent=2) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
