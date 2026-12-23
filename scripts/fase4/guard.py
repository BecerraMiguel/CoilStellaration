"""C5 of Phase 4: does the guard against collapsed coils touch any valid reference?

    uv run python scripts/fase4/guard.py

Relative current and relative length (``training.losses.coil_strength``) of every reference coil
that passes the four checks of D-039 and D-040, in our train and validation splits. Writes
``docs/reports/figures/fase4/numbers_guard.json``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from coilgen.data.config import REPO_ROOT
from coilgen.physics import surface
from coilgen.training.config import DataConfig
from coilgen.training.data import load_rows
from coilgen.training.losses import GUARD

OUT = REPO_ROOT / "docs" / "reports" / "figures" / "fase4"
USED = REPO_ROOT / "outputs" / "fase5" / "lamina"


def measure(split: str) -> dict:
    import jax

    from coilgen.training.physics import weakest_coils

    rows = load_rows(DataConfig(track="variable_shape", rows="benchmark"), split, 8)
    good = np.flatnonzero(np.load(USED / f"used_{split}.npy"))
    a = np.empty(len(rows.r_cos))
    of_boundary = np.empty(len(rows.r_cos), int)
    of_boundary[rows.boundary] = rows.nfp
    for nfp in range(2, 6):
        i = np.flatnonzero(of_boundary == nfp)
        a[i] = jax.jit(jax.vmap(lambda r, z, n=nfp: surface.minor_radius(r, z, n)))(
            rows.r_cos[i], rows.z_sin[i]
        )
    parts = [
        weakest_coils(rows.coeffs[i], rows.currents[i], rows.n_coils[i], a[rows.boundary[i]])
        for i in np.array_split(good, max(1, len(good) // 8192))
    ]
    out = {"rows": len(good)}
    for name, x, floor in zip(("current", "length"), zip(*parts, strict=True), GUARD, strict=True):
        x = np.concatenate(x)
        out[name] = {
            "floor": floor,
            "least": float(x.min()),
            "percentiles_0.01_0.1_1_5_50": np.percentile(x, [0.01, 0.1, 1, 5, 50]).tolist(),
            "below_floor": int((x < floor).sum()),
        }
    return out


if __name__ == "__main__":
    result = {split: measure(split) for split in ("train", "val")}
    OUT.mkdir(parents=True, exist_ok=True)
    Path(OUT / "numbers_guard.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))
