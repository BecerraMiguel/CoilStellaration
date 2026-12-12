"""Phase 1 experiments that need the official DESC metric evaluation (run in the background).

All instances come from our own validation split (configs/splits/val_boundaries_v1.txt); the
pools for the "mean" and "nearest neighbour" baselines come from our own train split (official
train minus validation boundaries). The official eval split is not touched.

Experiments (``--exp``):
  gauge        12 jobs: invariance of the 4 metrics under coil permutation, shift of the curve
               parameter origin, orientation reversal (+ current sign flip) and global current
               scale x2, on 3 fixed-shape instances.
  ladder       trivial-baseline ladder: planar circles (re-implementation of
               phanerozoic/coilstellaration-circle-baseline model.onnx), mean coilset of the
               (N_FP, N_C) cell, nearest-neighbour coilset; 60 fixed + 60 variable instances.
  sensitivity  Gaussian noise on reference coilsets (24 fixed instances): isotropic coefficient
               noise sigma in {1e-5..1e-2} m (R = 1 m), relative current noise, low/high-mode
               band-limited noise.
  midpoint     average of two DESC coilsets of the same boundary with close requirements
               (30 pairs): does averaging two valid coilsets give a valid one?

Results: data/fase1/desc/<exp>.jsonl (resumable; one line per job).
Usage:
    uv run python scripts/fase1/desc_experiments.py --exp gauge ladder sensitivity midpoint
    bash scripts/fase1/run_desc_chunks.sh      # same, in fresh processes of 40 jobs (5.7 GB PC)
"""

from __future__ import annotations

import argparse
import hashlib
import sys

import numpy as np
import pandas as pd

from coilgen.analysis import curves
from coilgen.analysis.desc_runner import DescJob, run_jobs
from coilgen.analysis.surface import major_radius
from coilgen.data import (
    MAX_COILS,
    N_MODES,
    STRATA,
    assign_own_split,
    benchmark_mask,
    coilset_index,
    load_boundaries,
    load_coilset_cache,
    load_results,
    local_path,
    metrics_array,
)

MU0 = 4e-7 * np.pi
N_PER_STRATUM = 20
SIGMAS = (1e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2)
CURRENT_SIGMAS = (1e-3, 1e-2, 1e-1)


def h(text: str) -> float:
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big") / 2**64


def coilset_dict(xyz: np.ndarray, currents: np.ndarray, nfp: int) -> dict:
    """Upstream ``types.Coilset`` dict from ``[n_coils, 3, n_modes]`` and ``[n_coils]``."""
    return {
        "coil_x_n": xyz[:, 0].tolist(),
        "coil_y_n": xyz[:, 1].tolist(),
        "coil_z_n": xyz[:, 2].tolist(),
        "currents": np.asarray(currents, dtype=float).tolist(),
        "n_field_periods": int(nfp),
        "is_stellarator_symmetric": True,
    }


def circle_coilset(r0: float, nfp: int, n_coils: int, radius_factor: float = 0.3) -> dict:
    """Planar circles of radius ``0.3 R0`` centred on the midplane circle of radius ``R0``.

    Same construction as ``phanerozoic/coilstellaration-circle-baseline`` ``model.onnx``: coil i
    at toroidal angle ``(i + 1/2) pi / (NFP N_C)``; every coil carries
    ``I = 2 pi R0 B0 / (mu0 * 2 NFP N_C)`` (1 T on the circle of radius R0); Fourier order 1
    zero-padded to order 7 so the compiled evaluator is shared with other order-7 coilsets.
    """
    n = (N_MODES - 1) // 2
    xyz = np.zeros((n_coils, 3, N_MODES))
    phi = (np.arange(n_coils) + 0.5) * np.pi / (nfp * n_coils)
    r = radius_factor * r0
    xyz[:, 0, n] = r0 * np.cos(phi)
    xyz[:, 0, n + 1] = r * np.cos(phi)
    xyz[:, 1, n] = r0 * np.sin(phi)
    xyz[:, 1, n + 1] = r * np.sin(phi)
    xyz[:, 2, n - 1] = r
    current = 2 * np.pi * r0 / (MU0 * 2 * nfp * n_coils)
    return coilset_dict(xyz, np.full(n_coils, current), nfp)


def pick_instances(df: pd.DataFrame, mask: np.ndarray, n_per_stratum: int, salt: str) -> list[str]:
    """Up to ``n_per_stratum`` rows per stratum, at most one per boundary, chosen by hash."""
    chosen = []
    sub = df[mask].copy()
    sub["u"] = [h(salt + r) for r in sub["requirements_id"]]
    for stratum in STRATA:
        s = sub[sub["benchmark/stratification"] == stratum].sort_values("u")
        s = s.drop_duplicates("constellaration_boundary_id")
        chosen += s["requirements_id"].iloc[:n_per_stratum].tolist()
    return chosen


class Context:
    def __init__(self) -> None:
        self.df = load_results()
        self.df["own_split"] = assign_own_split(self.df)
        self.boundaries = load_boundaries()
        self.desc = load_coilset_cache("desc")
        self.cidx = coilset_index(self.desc)
        self.rows = self.df.set_index("requirements_id")
        self.eq_ids = self.boundaries["desc_equilibrium_id"].to_dict()
        self.is_val = (self.df["own_split"] == "val").to_numpy()
        self.is_train = (self.df["own_split"] == "train").to_numpy()
        self.fixed_val = benchmark_mask(self.df, "fixed_shape") & self.is_val
        self.var_val = benchmark_mask(self.df, "variable_shape") & self.is_val

    def reference(self, rid: str) -> tuple[np.ndarray, np.ndarray, int]:
        row = self.rows.loc[rid]
        i = self.cidx[row["desc_coilset_id"]]
        nc = int(self.desc.n_coils[i])
        return (
            np.asarray(self.desc.xyz[i, :nc]),
            self.desc.currents[i, :nc].copy(),
            int(self.desc.n_field_periods[i]),
        )


def gauge_jobs(ctx: Context) -> list[DescJob]:
    rng = np.random.default_rng(0)
    jobs = []
    for rid in pick_instances(ctx.df, ctx.fixed_val, 1, "gauge"):
        xyz, cur, nfp = ctx.reference(rid)
        variants = {
            "reference": (xyz, cur),
            "permute": (xyz[::-1], cur[::-1]),
            "shift_origin": (curves.shift_origin(xyz, rng.uniform(0, 2 * np.pi, len(xyz))), cur),
            "reverse_flip_current": (curves.reverse(xyz), -cur),
            "current_scale_x2": (xyz, 2 * cur),
        }
        for name, (x, c) in variants.items():
            jobs.append(DescJob(f"gauge|{rid}|{name}", rid, name, coilset_dict(x, c, nfp)))
    return jobs


def ladder_jobs(ctx: Context) -> list[DescJob]:
    df = ctx.df
    bfeat_cols = ctx.boundaries
    jobs = []
    instances = pick_instances(df, ctx.fixed_val, N_PER_STRATUM, "ladder-fixed")
    instances += pick_instances(df, ctx.var_val & ~ctx.fixed_val, N_PER_STRATUM, "ladder-var")
    pool_mask = benchmark_mask(df, "variable_shape") & ctx.is_train
    pool = df[pool_mask]
    pool_idx = np.array([ctx.cidx[c] for c in pool["desc_coilset_id"]])
    pool_targets = metrics_array(pool)
    # standardisation of requirement targets (log for the field error)
    tfeat = pool_targets.copy()
    tfeat[:, 3] = np.log(tfeat[:, 3])
    t_mu, t_sd = tfeat.mean(0), tfeat.std(0)
    bmat = np.stack(
        [
            np.concatenate([r.ravel(), z.ravel()])
            for r, z in zip(bfeat_cols.r_cos, bfeat_cols.z_sin, strict=False)
        ]
    )
    b_mu, b_sd = bmat.mean(0), bmat.std(0) + 1e-12
    bnorm = pd.DataFrame((bmat - b_mu) / b_sd, index=bfeat_cols.index)
    cell_cache: dict[tuple[int, int], dict] = {}
    for rid in instances:
        row = ctx.rows.loc[rid]
        nfp, nc = int(row["boundary.n_field_periods"]), int(row["reqs/n_coils_per_half_period"])
        key = (nfp, nc)
        if key not in cell_cache:
            m = (pool["boundary.n_field_periods"] == nfp).to_numpy() & (
                pool["reqs/n_coils_per_half_period"] == nc
            ).to_numpy()
            idx = pool_idx[m]
            xyz = np.asarray(ctx.desc.xyz[idx, :nc])
            cell_cache[key] = {
                "mean_xyz": xyz.mean(0),
                "mean_cur": ctx.desc.currents[idx, :nc].mean(0),
                "rows": pool[m],
                "idx": idx,
                "tz": (np.c_[pool_targets[m, :3], np.log(pool_targets[m, 3])] - t_mu) / t_sd,
            }
        cell = cell_cache[key]
        bid = row["constellaration_boundary_id"]
        r0 = major_radius(ctx.boundaries.loc[bid, "r_cos"])
        jobs.append(DescJob(f"ladder|{rid}|circles", rid, "circles", circle_coilset(r0, nfp, nc)))
        jobs.append(
            DescJob(
                f"ladder|{rid}|mean",
                rid,
                "mean",
                coilset_dict(cell["mean_xyz"], cell["mean_cur"], nfp),
            )
        )
        # nearest neighbour: 3 nearest training boundaries of the cell, then closest targets
        cand_b = cell["rows"]["constellaration_boundary_id"].unique()
        d_b = ((bnorm.loc[cand_b].to_numpy() - bnorm.loc[bid].to_numpy()) ** 2).mean(1)
        near_b = set(cand_b[np.argsort(d_b)[:3]])
        t = metrics_array(row.to_frame().T)[0]
        tz = (np.r_[t[:3], np.log(t[3])] - t_mu) / t_sd
        in_near = cell["rows"]["constellaration_boundary_id"].isin(near_b).to_numpy()
        d_t = ((cell["tz"] - tz) ** 2).sum(1)
        d_t[~in_near] = np.inf
        j = int(np.argmin(d_t))
        i = cell["idx"][j]
        nn = coilset_dict(np.asarray(ctx.desc.xyz[i, :nc]), ctx.desc.currents[i, :nc], nfp)
        meta = {"nn_boundary": cell["rows"]["constellaration_boundary_id"].iloc[j]}
        jobs.append(DescJob(f"ladder|{rid}|nearest", rid, "nearest", nn, meta))
    return jobs


def sensitivity_jobs(ctx: Context) -> list[DescJob]:
    rng = np.random.default_rng(1)
    jobs = []
    n = (N_MODES - 1) // 2
    absn = np.abs(np.arange(-n, n + 1))
    for rid in pick_instances(ctx.df, ctx.fixed_val, 8, "sens"):
        xyz, cur, nfp = ctx.reference(rid)
        for sigma in SIGMAS:
            x = xyz + rng.normal(0, sigma, xyz.shape)
            jobs.append(
                DescJob(
                    f"sens|{rid}|coef|{sigma:g}",
                    rid,
                    "coef",
                    coilset_dict(x, cur, nfp),
                    {"sigma": sigma},
                )
            )
        for sigma in CURRENT_SIGMAS:
            c = cur * (1 + rng.normal(0, sigma, cur.shape))
            jobs.append(
                DescJob(
                    f"sens|{rid}|current|{sigma:g}",
                    rid,
                    "current",
                    coilset_dict(xyz, c, nfp),
                    {"sigma": sigma},
                )
            )
        # band-limited noise with the same 3D RMS displacement as isotropic sigma = 1e-3
        for band, sel in (("low", absn <= 2), ("high", absn >= 5)):
            sigma = 1e-3 * np.sqrt(8.0 / 3.0)
            noise = rng.normal(0, sigma, xyz.shape) * sel
            jobs.append(
                DescJob(
                    f"sens|{rid}|band_{band}|1e-3",
                    rid,
                    f"band_{band}",
                    coilset_dict(xyz + noise, cur, nfp),
                    {"sigma_equiv": 1e-3},
                )
            )
    return jobs


def midpoint_jobs(ctx: Context) -> list[DescJob]:
    df = ctx.df[ctx.fixed_val].copy()
    t = metrics_array(df)
    tz = np.c_[t[:, :3], np.log(t[:, 3])]
    tz = (tz - tz.mean(0)) / tz.std(0)
    df["u"] = [h("mid" + b) for b in df["constellaration_boundary_id"]]
    jobs = []
    for bid in df.drop_duplicates("constellaration_boundary_id").sort_values("u")[
        "constellaration_boundary_id"
    ]:
        m = (df["constellaration_boundary_id"] == bid).to_numpy()
        if m.sum() < 2:
            continue
        sub, z = df[m], tz[m]
        d = ((z[:, None] - z[None]) ** 2).sum(-1)
        d[np.diag_indices_from(d)] = np.inf
        a, b = np.unravel_index(np.argmin(d), d.shape)
        ra, rb = sub["requirements_id"].iloc[a], sub["requirements_id"].iloc[b]
        xa, ca, nfp = ctx.reference(ra)
        xb, cb, _ = ctx.reference(rb)
        mid = coilset_dict(0.5 * (xa + xb), 0.5 * (ca + cb), nfp)
        meta = {"pair": rb, "req_dist": float(d[a, b])}
        jobs.append(DescJob(f"mid|{ra}|{rb}|A", ra, "midpoint", mid, meta))
        jobs.append(DescJob(f"mid|{ra}|{rb}|B", rb, "midpoint", mid, {**meta, "pair": ra}))
        if len(jobs) >= 60:
            break
    return jobs


BUILDERS = {
    "gauge": gauge_jobs,
    "ladder": ladder_jobs,
    "sensitivity": sensitivity_jobs,
    "midpoint": midpoint_jobs,
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--exp", nargs="+", default=list(BUILDERS), choices=list(BUILDERS))
    parser.add_argument("--dry-run", action="store_true", help="only build and count the jobs")
    parser.add_argument(
        "--max-jobs",
        type=int,
        default=None,
        help="run at most N pending jobs of the first unfinished experiment, then exit "
        "(exit code 3 = work remains). Use scripts/fase1/run_desc_chunks.sh on small machines.",
    )
    args = parser.parse_args()
    ctx = Context()
    assert MAX_COILS >= 8
    for exp in args.exp:
        jobs = BUILDERS[exp](ctx)
        print(f"[{exp}] {len(jobs)} jobs", flush=True)
        if args.dry_run:
            continue
        left = run_jobs(
            jobs,
            ctx.rows,
            local_path("fase1", "desc", f"{exp}.jsonl"),
            ctx.eq_ids,
            max_jobs=args.max_jobs,
        )
        if left is None:
            continue
        if args.max_jobs is not None and left > 0:
            print(f"[{exp}] {left} jobs left; exiting so the next chunk starts fresh", flush=True)
            return 3
        if args.max_jobs is not None and left == 0 and exp != args.exp[-1]:
            # finished this experiment inside the chunk: stop anyway to release memory
            return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
