"""How many DESC reference coilsets are physically broken, and which filters remove them.

For every benchmark row of the official train split (fixed_shape: all; variable_shape: a random
sample): does a reference coil enter the plasma, and is the target degenerate
(``coilgen.training.data.is_degenerate``)? Reported per stratum, for all rows and for those kept by
upstream's baseline filter. Writes ``docs/reports/figures/fase2/numbers_references.json``.

    uv run python scripts/fase2/reference_quality.py
"""

from __future__ import annotations

import json
from pathlib import Path

import jax
import numpy as np

from coilgen.data import (
    STRATA,
    benchmark_mask,
    coilset_index,
    load_boundaries,
    load_coilset_cache,
    load_results,
    metrics_array,
)
from coilgen.physics import curves, surface
from coilgen.training.data import FILTER_COLUMN, is_degenerate

OUT = Path(__file__).resolve().parents[2] / "docs/reports/figures/fase2/numbers_references.json"
SAMPLE = {"fixed_shape": None, "variable_shape": 30_000}
BLOCK = 256


def crosses(r_cos, z_sin, coeffs, nfp: int) -> jax.Array:
    points = curves.evaluate(coeffs, curves.parameter_grid(128)).reshape(-1, 3)
    return surface.inside(r_cos, z_sin, nfp, points, 64).any()


def plasma_crossings(rows, cache, index, boundaries) -> np.ndarray:
    b = boundaries.loc[rows["constellaration_boundary_id"]]
    r_cos, z_sin = np.stack(b["r_cos"].to_list()), np.stack(b["z_sin"].to_list())
    pos = np.array([index[i] for i in rows["desc_coilset_id"]])
    nfp = rows["boundary.n_field_periods"].to_numpy(int)
    nc = rows["reqs/n_coils_per_half_period"].to_numpy(int)
    out = np.zeros(len(rows), bool)
    for f, k in np.unique(np.stack([nfp, nc], 1), axis=0):
        run = jax.jit(jax.vmap(lambda r, z, c: crosses(r, z, c, int(f))))  # noqa: B023
        where = np.flatnonzero((nfp == f) & (nc == k))
        for s in range(0, len(where), BLOCK):
            i = where[s : s + BLOCK]
            out[i] = run(r_cos[i], z_sin[i], np.asarray(cache.xyz[pos[i], :k], float))
    return out


def main() -> None:
    jax.config.update("jax_enable_x64", True)
    df, boundaries, cache = load_results(), load_boundaries(), load_coilset_cache("desc")
    index, result = coilset_index(cache), {}
    for track, sample in SAMPLE.items():
        rows = df[benchmark_mask(df, track, split="train")]
        if sample:
            rows = rows.sample(sample, random_state=0)
        cross = plasma_crossings(rows, cache, index, boundaries)
        kept = rows[FILTER_COLUMN[track]].eq(True).to_numpy()
        degenerate = is_degenerate(metrics_array(rows))
        stratum = rows["benchmark/stratification"].to_numpy(str)
        result[track] = {
            s: {
                "n": int((q := stratum == s).sum()),
                "kept_by_filter": float(kept[q].mean()),
                "crosses_plasma": float(cross[q].mean()),
                "crosses_plasma_kept": float(cross[q & kept].mean()),
                "crosses_plasma_not_degenerate": float(cross[q & ~degenerate].mean()),
                "degenerate": float(degenerate[q].mean()),
                "degenerate_kept": float(degenerate[q & kept].mean()),
            }
            for s in STRATA
        }
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
