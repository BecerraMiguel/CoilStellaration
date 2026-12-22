"""How many official training rows are physically sound, over EVERY row of a track (no sampling).

For each row of our own train and validation splits: is the target degenerate (failed reference
optimisation, ``is_degenerate``), does any point of the reference coils lie inside the plasma, and
does some section of the plasma cross itself. Resumable: each block of rows is saved under
``outputs/fase3/count/`` and skipped when the script runs again.

    JAX_PLATFORMS=cpu uv run python scripts/fase3/count_training_data.py fixed_shape variable_shape
"""

from __future__ import annotations

import argparse
import json
from functools import partial

import jax
import numpy as np
from diagnostics_summary import FIG, self_crossing

from coilgen.data import STRATA, benchmark_mask, load_results
from coilgen.data.config import REPO_ROOT
from coilgen.physics import curves, surface
from coilgen.training.config import DataConfig
from coilgen.training.data import is_degenerate, load_rows

OUT = REPO_ROOT / "outputs" / "fase3" / "count"
BLOCK = 2048
TARGET_NAMES = ("d_CC", "d_CP", "curvature", "field_error")
SLOTS = {"fixed_shape": 5, "variable_shape": 8}


@partial(jax.jit, static_argnums=4)
def _crosses(r_cos, z_sin, coeffs, real, nfp):
    """Whether some point of the real coils of each row is inside the plasma (401 per coil)."""
    t = curves.parameter_grid(401)

    def one(rc, zs, c, m):
        pts = curves.evaluate(c, t)  # [K, 401, 3]
        inside = surface.inside(rc, zs, nfp, pts.reshape(-1, 3)).reshape(len(c), -1)
        return (inside.any(1) & m).any()

    return jax.lax.map(lambda a: one(*a), (r_cos, z_sin, coeffs, real), batch_size=16)


def crosses(rows, track: str, split: str) -> np.ndarray:
    out = np.zeros(len(rows), bool)
    real = np.arange(rows.coeffs.shape[1])[None] < rows.n_coils[:, None]
    OUT.mkdir(parents=True, exist_ok=True)
    for start in range(0, len(rows), BLOCK):
        path = OUT / f"{track}_{split}_{start}.npy"
        i = np.arange(start, min(start + BLOCK, len(rows)))
        if not path.exists():
            done = np.zeros(len(i), bool)
            for nfp in np.unique(rows.nfp[i]):
                j = np.flatnonzero(rows.nfp[i] == nfp)
                b = rows.boundary[i[j]]
                args = (rows.r_cos[b], rows.z_sin[b], rows.coeffs[i[j]], real[i[j]])
                done[j] = np.asarray(_crosses(*args, int(nfp)))
            np.save(path, done)
            print(f"{track} {split}: rows {start}-{i[-1]}", flush=True)
        out[i] = np.load(path)
    return out


def signed_area(x: np.ndarray) -> np.ndarray:
    """Mean signed area of the plasma section in the (R, Z) plane over 16 toroidal angles (> 0: the
    section runs anticlockwise, the minority sense of theta)."""
    theta = np.linspace(0, 2 * np.pi, 256, endpoint=False)
    m, n = np.arange(5)[:, None, None], (np.arange(9) - 4)[None, :, None]
    total = np.zeros(len(x))
    for zeta in np.linspace(0, 2 * np.pi, 16, endpoint=False):
        phase = m * theta - n * zeta
        r = np.einsum("bmn,mnt->bt", x[:, :45].reshape(-1, 5, 9), np.cos(phase))
        z = np.einsum("bmn,mnt->bt", x[:, 45:].reshape(-1, 5, 9), np.sin(phase))
        total += 0.5 * (r * np.roll(z, -1, 1) - np.roll(r, -1, 1) * z).sum(1)
    return total / 16


def count(track: str, split: str) -> dict:
    rows = load_rows(DataConfig(track=track, rows="benchmark"), split, SLOTS[track])
    bad = is_degenerate(rows.target)
    inside = crosses(rows, track, split)
    x = np.concatenate([rows.r_cos.reshape(-1, 45), rows.z_sin.reshape(-1, 45)], 1).astype(float)
    tip = np.concatenate([self_crossing(x[s : s + 500], 128, 24) for s in range(0, len(x), 500)])
    tip_row = tip[rows.boundary]
    keep = ~bad & ~inside & ~tip_row
    reversed_ = signed_area(x) > 0
    boundary_nfp = np.zeros(len(x), int)
    boundary_nfp[rows.boundary] = rows.nfp
    cc, cp, kappa, eps = rows.target.T

    def n(mask) -> int:
        return int(mask.sum())

    def groups(mask) -> dict:
        b = rows.boundary[mask]
        return {
            "rows": n(mask),
            "boundaries": len(np.unique(b)),
            "degenerate": n(mask & bad),
            "coils_inside_plasma": n(mask & inside),
            "coils_inside_plasma_healthy": n(mask & inside & ~bad),
            "tip_rows": n(mask & tip_row),
            "kept_rows": n(mask & keep),
            "kept_boundaries": len(np.unique(rows.boundary[mask & keep])),
        }

    per_boundary = np.bincount(rows.boundary, minlength=len(x))
    quantiles = (0.05, 0.25, 0.5, 0.75, 0.95)
    out = groups(np.ones(len(rows), bool))
    out |= {
        "rows_per_boundary": {
            "mean": float(per_boundary.mean()),
            "min": int(per_boundary.min()),
            "max": int(per_boundary.max()),
        },
        "tip_boundaries": n(tip),
        "tip_rows_healthy": n(tip_row & ~bad),
        "degenerate_criteria": {
            "d_CP below 0.05": n(cp < 0.05),
            "d_CC below 0.02": n(cc < 0.02),
            "curvature at least 10": n(kappa >= 10),
            "field error at least 0.5": n(eps >= 0.5),
        },
        "theta_reversed_boundaries": {
            str(f): [n(reversed_ & (boundary_nfp == f)), n(boundary_nfp == f)]
            for f in np.unique(rows.nfp)
        },
        "theta_reversed_disagrees_with_z_sin_1_0": n(reversed_ != (x[:, 45 + 13] > 0)),
        "by_stratum": {name: groups(rows.stratum == j) for j, name in enumerate(STRATA)},
        "by_cell": {
            f"{f},{c}": groups((rows.nfp == f) & (rows.n_coils == c))
            for f, c in sorted(set(zip(rows.nfp.tolist(), rows.n_coils.tolist(), strict=True)))
        },
        "kept_targets": {
            name: [float(v) for v in np.quantile(t[keep], quantiles)]
            for name, t in zip(TARGET_NAMES, rows.target.T, strict=True)
        },
        "kept_cost_vs_fixed": float(np.mean(rows.nfp[keep] * rows.n_coils[keep] ** 2) / 75),
    }
    return out


def official(track: str) -> dict:
    """Row counts of the official splits (metadata only: no physics on the eval split)."""
    df = load_results()
    out = {}
    for split in ("train", "eval"):
        m = benchmark_mask(df, track, split=split)
        out[split] = {"rows": int(m.sum())}
        out[split] |= {s: int(benchmark_mask(df, track, s, split).sum()) for s in STRATA}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("tracks", nargs="+", choices=list(SLOTS))
    tracks = ap.parse_args().tracks
    path = FIG / "numbers_training_data.json"
    numbers = json.loads(path.read_text()) if path.exists() else {}
    for track in tracks:
        for split in ("train", "val"):
            numbers[f"{track}/{split}"] = count(track, split)
            print(track, split, numbers[f"{track}/{split}"], flush=True)
            path.write_text(json.dumps(numbers, indent=1) + "\n")
        numbers[f"{track}/official"] = official(track)
    df = load_results()
    fixed = benchmark_mask(df, "fixed_shape", split="train")
    variable = benchmark_mask(df, "variable_shape", split="train")
    numbers["fixed_inside_variable_official_train"] = int((fixed & variable).sum())
    path.write_text(json.dumps(numbers, indent=1) + "\n")


if __name__ == "__main__":
    main()
