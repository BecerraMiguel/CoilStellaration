"""How many official training rows are physically sound, over EVERY row of a track (no sampling).

For each row of our own train and validation splits: is the target degenerate (failed reference
optimisation, ``is_degenerate``), does any point of the reference coils lie inside the plasma, and
does some section of the plasma cross itself, and does every reference coil go once around the
plasma. Training (D-039, D-040) uses the rows that pass all four checks. Resumable: each block of
rows, and the self-crossing check of each split, is saved under ``outputs/fase3/count/`` and
skipped when the script runs again.

    JAX_PLATFORMS=cpu uv run python scripts/fase3/count_training_data.py fixed_shape variable_shape
"""

from __future__ import annotations

import argparse
import json
from functools import partial

import jax
import numpy as np
from diagnostics_summary import FIG
from diagnostics_summary import _crosses as segments_cross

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


_M, _N = np.arange(5)[:, None, None], (np.arange(9) - 4)[None, :, None]


def _sections(x: np.ndarray, zeta: float, n_theta: int):
    """R, Z and their theta-derivatives of the section at ``zeta = N_FP phi``, ``[B, n_theta]``."""
    theta = 2 * np.pi * np.arange(n_theta) / n_theta
    phase = _M * theta - _N * zeta
    r_cos, z_sin = x[:, :45].reshape(-1, 5, 9), x[:, 45:].reshape(-1, 5, 9)
    cos, sin = np.cos(phase), np.sin(phase)
    r = np.einsum("bmn,mnt->bt", r_cos, cos)
    z = np.einsum("bmn,mnt->bt", z_sin, sin)
    r_t = np.einsum("bmn,mnt->bt", r_cos, -_M * sin)
    z_t = np.einsum("bmn,mnt->bt", z_sin, _M * cos)
    return r, z, r_t, z_t


def tip_boundaries(
    x: np.ndarray, cuts: int = 97, points: int = 256, fine: int = 2048
) -> np.ndarray:
    """Boundaries with a self-crossing section over half a field period (enough by stellarator
    symmetry): two segments of the section cross (``points`` per cut), or the tangent of the section
    does not turn exactly once (``fine`` points, analytic derivative; a simple closed curve turns
    once by Hopf's theorem, so any other turning number means a crossing)."""
    bad = np.zeros(len(x), bool)
    for start in range(0, len(x), 50):
        y = x[start : start + 50]
        for zeta in np.pi * np.arange(cuts) / (cuts - 1):
            r, z, _, _ = _sections(y, zeta, points)
            crossing = segments_cross(np.stack([r, z], -1))
            _, _, r_t, z_t = _sections(y, zeta, fine)
            angle = np.arctan2(z_t, r_t)
            step = (np.diff(angle, axis=1, append=angle[:, :1]) + np.pi) % (2 * np.pi) - np.pi
            turns = np.rint(step.sum(1) / (2 * np.pi))
            bad[start : start + 50] |= crossing | (np.abs(turns) != 1)
    return bad


def _winds_once(r, z, ra, za) -> np.ndarray:
    """Whether the closed polygons (r, z) ``[B, T]`` go exactly once around the points (ra, za)."""
    angle = np.arctan2(z - za[:, None], r - ra[:, None])
    step = (np.diff(angle, axis=1, append=angle[:, :1]) + np.pi) % (2 * np.pi) - np.pi
    return np.abs(np.rint(step.sum(1) / (2 * np.pi))) == 1


def reference_curve(x: np.ndarray, samples: int = 96) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A curve inside the plasma, one point per toroidal angle: ``(R, Z)`` at ``samples`` values of
    zeta = N_FP phi over a period, and whether it was validated. It is the m = 0 part of the
    boundary when that lies inside every section, else the area centroid of each section."""
    zetas = 2 * np.pi * np.arange(samples) / samples
    n = np.arange(9) - 4
    r0, z0 = x[:, :45].reshape(-1, 5, 9)[:, 0], x[:, 45:].reshape(-1, 5, 9)[:, 0]
    axis_r, axis_z = np.zeros((2, len(x), samples))
    cent_r, cent_z = np.zeros((2, len(x), samples))
    axis_ok, cent_ok = np.ones((2, len(x)), bool)
    for k, zeta in enumerate(zetas):
        r, z, _, _ = _sections(x, zeta, 256)
        axis_r[:, k] = (r0 * np.cos(-zeta * n)).sum(1)
        axis_z[:, k] = (z0 * np.sin(-zeta * n)).sum(1)
        cross = r * np.roll(z, -1, 1) - np.roll(r, -1, 1) * z
        area = cross.sum(1) / 2
        cent_r[:, k] = ((r + np.roll(r, -1, 1)) * cross).sum(1) / (6 * area)
        cent_z[:, k] = ((z + np.roll(z, -1, 1)) * cross).sum(1) / (6 * area)
        axis_ok &= _winds_once(r, z, axis_r[:, k], axis_z[:, k])
        cent_ok &= _winds_once(r, z, cent_r[:, k], cent_z[:, k])
    use_axis = axis_ok[:, None]
    curve_r = np.where(use_axis, axis_r, cent_r)
    curve_z = np.where(use_axis, axis_z, cent_z)
    return curve_r, curve_z, axis_ok | cent_ok


def coil_windings(rows) -> tuple[np.ndarray, np.ndarray]:
    """How many times each reference coil ``[N, K]`` turns around the plasma (empty slots: -1), and
    whether a reference curve inside the plasma was found for each boundary.

    Each coil point is compared with the reference curve (``reference_curve``) at the point's own
    toroidal angle; following the angle of (R - R_ref, Z - Z_ref) along the coil, a modular coil
    turns once. Equivalent to a linking number of 1 with the reference curve."""
    t = 2 * np.pi * np.arange(401) / 401
    k = np.arange(1, 8)[:, None] * t
    basis = np.concatenate([np.sin(k)[::-1], np.ones((1, 401)), np.cos(k)])  # [15, 401]
    x = np.concatenate([rows.r_cos.reshape(-1, 45), rows.z_sin.reshape(-1, 45)], 1).astype(float)
    curve_r, curve_z, valid = reference_curve(x)
    samples = curve_r.shape[1]
    windings = np.full(rows.coeffs.shape[:2], -1)
    real = np.arange(rows.coeffs.shape[1])[None] < rows.n_coils[:, None]
    for start in range(0, len(rows), 4096):
        i = np.arange(start, min(start + 4096, len(rows)))
        b = rows.boundary[i]
        pts = np.einsum("bkcm,mt->bktc", rows.coeffs[i].astype(float), basis)
        phi = np.arctan2(pts[..., 1], pts[..., 0])
        zeta = (rows.nfp[i][:, None, None] * phi) % (2 * np.pi) / (2 * np.pi) * samples
        low = np.floor(zeta).astype(int)
        frac = zeta - low
        rr, zz = (c[b][:, None, None, :] for c in (curve_r, curve_z))

        def at(c, j):
            return np.take_along_axis(c, (j % samples)[..., None], -1)[..., 0]

        ref_r = (1 - frac) * at(rr, low) + frac * at(rr, low + 1)
        ref_z = (1 - frac) * at(zz, low) + frac * at(zz, low + 1)
        angle = np.arctan2(pts[..., 2] - ref_z, np.hypot(pts[..., 0], pts[..., 1]) - ref_r)
        step = (np.diff(angle, axis=-1, append=angle[..., :1]) + np.pi) % (2 * np.pi) - np.pi
        winds = np.abs(np.rint(step.sum(-1) / (2 * np.pi))).astype(int)
        windings[i] = np.where(real[i], winds, -1)
    return windings, valid


def coils_not_encircling(rows) -> tuple[np.ndarray, np.ndarray]:
    """Rows with a real reference coil that does not go exactly once around the plasma (a
    saddle-like loop beside it), and the boundaries where no reference curve inside the plasma was
    found (their rows cannot be checked and are not flagged)."""
    windings, valid = coil_windings(rows)
    flagged = ((windings != 1) & (windings >= 0)).any(1) & valid[rows.boundary]
    return flagged, ~valid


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


def cached_tips(x: np.ndarray, track: str, split: str) -> np.ndarray:
    """``tip_boundaries`` saved under ``outputs/fase3/count/`` (slow: ~1 h per 10,000 boundaries on
    one CPU core). The boundaries of a split never change; delete the file to recompute."""
    path = OUT / f"tips_{track}_{split}_97x256x2048.npy"
    if path.exists():
        tip = np.load(path)
        if len(tip) == len(x):
            return tip
    tip = tip_boundaries(x)
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(path, tip)
    return tip


def count(track: str, split: str) -> dict:
    rows = load_rows(DataConfig(track=track, rows="benchmark"), split, SLOTS[track])
    bad = is_degenerate(rows.target)
    inside = crosses(rows, track, split)
    x = np.concatenate([rows.r_cos.reshape(-1, 45), rows.z_sin.reshape(-1, 45)], 1).astype(float)
    tip = cached_tips(x, track, split)
    tip_row = tip[rows.boundary]
    keep = ~bad & ~inside & ~tip_row
    loop, unchecked = coils_not_encircling(rows)
    # D-040: training uses the rows that pass all four checks (unchecked boundaries are dropped too)
    use = keep & ~loop & ~unchecked[rows.boundary]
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
            "coil_not_encircling_rows": n(mask & loop),
            "coil_not_encircling_kept_rows": n(mask & loop & keep),
            "kept_rows_without_non_encircling": n(mask & keep & ~loop),
            "training_rows": n(mask & use),
            "training_boundaries": len(np.unique(rows.boundary[mask & use])),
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
        "reference_curve_unchecked_boundaries": n(unchecked),
        "reference_curve_unchecked_rows": n(unchecked[rows.boundary]),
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
            name: [float(v) for v in np.quantile(t[use], quantiles)]
            for name, t in zip(TARGET_NAMES, rows.target.T, strict=True)
        },
        "kept_cost_vs_fixed": float(np.mean(rows.nfp[use] * rows.n_coils[use] ** 2) / 75),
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
