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

from coilgen.data import STRATA
from coilgen.data.config import REPO_ROOT
from coilgen.physics import curves, surface
from coilgen.training.config import DataConfig
from coilgen.training.data import is_degenerate, load_rows

OUT = REPO_ROOT / "outputs" / "fase3" / "count"
BLOCK = 2048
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


def count(track: str, split: str) -> dict:
    rows = load_rows(DataConfig(track=track, rows="benchmark"), split, SLOTS[track])
    bad = is_degenerate(rows.target)
    inside = crosses(rows, track, split)
    x = np.concatenate([rows.r_cos.reshape(-1, 45), rows.z_sin.reshape(-1, 45)], 1).astype(float)
    tip = np.concatenate([self_crossing(x[s : s + 500], 128, 24) for s in range(0, len(x), 500)])
    tip_row = tip[rows.boundary]
    keep = ~bad & ~inside & ~tip_row

    def n(mask) -> int:
        return int(mask.sum())

    return {
        "rows": len(rows),
        "boundaries": len(x),
        "degenerate_rows": n(bad),
        "coils_inside_plasma_rows": n(inside),
        "coils_inside_plasma_degenerate": n(inside & bad),
        "coils_inside_plasma_healthy": n(inside & ~bad),
        "tip_boundaries": n(tip),
        "tip_rows": n(tip_row),
        "tip_rows_healthy": n(tip_row & ~bad),
        "kept_rows": n(keep),
        "kept_boundaries": len(np.unique(rows.boundary[keep])),
        "by_stratum_rows_degenerate_inside": {
            name: [n(s), n(bad & s), n(inside & s)]
            for name, s in ((name, rows.stratum == j) for j, name in enumerate(STRATA))
        },
    }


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


if __name__ == "__main__":
    main()
