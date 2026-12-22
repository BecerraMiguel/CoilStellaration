"""Physical checks of the official fixed-shape training data, before any Phase 5 training.

Shape: no section of a plasma crosses itself; unifying the sense of theta leaves the same surface.
Targets: the four metrics of the reference coils, recomputed with ``coilgen.physics`` on the
evaluator's grid, equal the targets of their row; and how many reference coils enter the plasma.

    JAX_PLATFORMS=cpu uv run python scripts/fase3/official_data_audit.py --n 400
"""

from __future__ import annotations

import argparse
import json

import numpy as np
from diagnostics_summary import FIG, flip_theta, self_crossing

from coilgen.data.loading import METRIC_NAMES
from coilgen.eval.fast import evaluate_many
from coilgen.training.config import DataConfig
from coilgen.training.data import is_degenerate, load_rows


def points(x: np.ndarray, theta: np.ndarray, zeta: np.ndarray) -> np.ndarray:
    """R and Z of boundaries ``x [B, 90]`` at pairs of angles (zeta = N_FP phi)."""
    m, n = np.arange(5)[:, None, None], (np.arange(9) - 4)[None, :, None]
    phase = m * theta - n * zeta
    r_cos, z_sin = x[:, :45].reshape(-1, 5, 9), x[:, 45:].reshape(-1, 5, 9)
    r = np.einsum("bmn,mnt->bt", r_cos, np.cos(phase))
    return np.stack([r, np.einsum("bmn,mnt->bt", z_sin, np.sin(phase))], -1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=400, help="rows whose metrics are recomputed")
    n = ap.parse_args().n
    rows = load_rows(DataConfig(track="fixed_shape", rows="benchmark"), "train", 5)
    x = np.concatenate([rows.r_cos.reshape(-1, 45), rows.z_sin.reshape(-1, 45)], 1).astype(float)
    minority = x[:, 45:].reshape(-1, 5, 9)[:, 1, 4] > 0
    rng = np.random.default_rng(0)
    theta, zeta = rng.uniform(0, 2 * np.pi, (2, 200))
    moved = points(x[minority], theta, zeta) - points(flip_theta(x[minority]), -theta, zeta)
    unified = np.where(minority[:, None], flip_theta(x), x)
    bad = is_degenerate(rows.target)

    pick = rows.take(np.sort(rng.choice(len(rows), n, replace=False)))
    b = pick.boundary
    got = evaluate_many(
        pick.r_cos[b],
        pick.z_sin[b],
        pick.coeffs,
        pick.currents,
        pick.nfp,
        pick.n_coils,
        progress=lambda text: print(text, flush=True),
    )
    error = np.abs(got["metrics"] / pick.target - 1)
    crosses, healthy = np.asarray(got["crosses_plasma"]), ~is_degenerate(pick.target)
    out = {
        "rows": len(rows),
        "boundaries": len(x),
        "degenerate_rows": float(bad.mean()),
        "boundaries_with_a_healthy_row": int(len(np.unique(rows.boundary[~bad]))),
        "self_crossing_boundaries": int(self_crossing(x, 128, 24).sum()),
        "theta_minority": float(minority.mean()),
        "theta_minority_after_unifying": int(
            (unified[:, 45:].reshape(-1, 5, 9)[:, 1, 4] > 0).sum()
        ),
        "largest_surface_change_by_unifying_m": float(np.abs(moved).max()),
        "recomputed_rows": n,
        "relative_error_of_targets": {
            name: {"median": float(np.median(e)), "max": float(e.max())}
            for name, e in zip(METRIC_NAMES, error.T, strict=True)
        },
        "reference_coils_enter_plasma": {
            "healthy": [int(crosses[healthy].sum()), int(healthy.sum())],
            "degenerate": [int(crosses[~healthy].sum()), int((~healthy).sum())],
        },
    }
    text = json.dumps(out, indent=1)
    (FIG / "numbers_official_data.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
