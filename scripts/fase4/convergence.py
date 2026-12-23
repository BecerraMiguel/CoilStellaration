"""Mesh convergence study of Phase 4 (criteria: docs/reports/04_criterios.md).

    uv run python scripts/fase4/convergence.py sample            # 304 designs, once
    uv run python scripts/fase4/convergence.py run --nfp 3       # ~10 min; one process per N_FP
    uv run python scripts/fase4/convergence.py steps --mesh recipe --nfp 3
    uv run python scripts/fase4/convergence.py patience          # d_CC after 10 to 320 steps
    uv run python scripts/fase4/convergence.py summary

``run`` computes the real values and the resolution ladders; ``steps`` evaluates the training loss's
own meshes at 20 random shifts. Both write one file per block to ``outputs/fase4/`` and skip those
already there. The designs come from the own validation split, never from ``test``.
"""

from __future__ import annotations

import argparse
import json
import time
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from coilgen.analysis import convergence as cg
from coilgen.data.config import REPO_ROOT
from coilgen.physics import curves, surface
from coilgen.physics.metrics import pair_distance2
from coilgen.training.losses import Offsets, PenaltyGrid, penalties

jax.config.update("jax_enable_x64", True)

OUT = REPO_ROOT / "outputs" / "fase4"
FIGURES = REPO_ROOT / "docs" / "reports" / "figures" / "fase4"
USED = REPO_ROOT / "outputs" / "fase5" / "lamina"
RECIPE = "outputs/kaggle/coilgen-recipe-final/out/runs/recipe_d026_d027_s1/seed1.npz"
PER_MACHINE, PREDICTIONS, SHIFTS, BLOCK, PATIENCE = 12, 100, 20, 6, 320
MESHES = {
    "recipe": PenaltyGrid(),
    "fine": PenaltyGrid(coil=96, spacing=96, clearance=64),  # too expensive (C4)
    "new": PenaltyGrid(coil=80, spacing=64, clearance=64),  # configs/fase5/loss.yaml
}
"""Training meshes measured by ``steps``; the first one is the Phase 2 recipe's."""


def log(message: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {message}", flush=True)


def sample() -> None:
    """12 references of each (N_FP, N_C) that pass the four checks, and 100 recipe predictions."""
    from coilgen.eval.sets import load_eval_set
    from coilgen.models.predictor import Predictor
    from coilgen.training.config import DataConfig
    from coilgen.training.data import is_degenerate, load_rows

    rng = np.random.default_rng(4)
    rows = load_rows(DataConfig(track="variable_shape", rows="benchmark"), "val", 8)
    good = np.load(USED / "used_val.npy")
    cell = rows.nfp * 10 + rows.n_coils
    picks = [
        rng.choice(np.flatnonzero(good & (cell == c)), PER_MACHINE, replace=False)
        for c in np.unique(cell[good])
    ]
    i = np.concatenate(picks)
    parts = {
        "r_cos": [rows.r_cos[rows.boundary[i]]],
        "z_sin": [rows.z_sin[rows.boundary[i]]],
        "target": [rows.target[i]],
        "nfp": [rows.nfp[i]],
        "n_coils": [rows.n_coils[i]],
    }
    coils = [cg.pad(rows.coeffs[j], rows.currents[j], rows.n_coils[j]) for j in i]

    es = load_eval_set("val-full", "fixed_shape")
    es = es.take(
        np.sort(rng.choice(np.flatnonzero(~is_degenerate(es.targets)), PREDICTIONS, False))
    )
    with jax.enable_x64(False):
        c, current = Predictor.load(REPO_ROOT / RECIPE).predict(
            es.r_cos, es.z_sin, es.targets, es.nfp, es.n_coils
        )
    coils += [cg.pad(np.asarray(x), np.asarray(y), 5) for x, y in zip(c, current, strict=True)]
    new = (es.r_cos, es.z_sin, es.targets, es.nfp, es.n_coils)
    for name, x in zip(parts, new, strict=True):
        parts[name].append(np.asarray(x))
    data = {k: np.concatenate(v) for k, v in parts.items()}
    data["coeffs"], data["currents"], data["real"] = map(np.stack, zip(*coils, strict=True))
    data["prediction"] = np.arange(len(coils)) >= len(i)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "sample.npz", **data)
    log(f"{len(coils)} designs, {len(picks)} machines")


def designs(data, i) -> cg.Design:
    names = "r_cos", "z_sin", "coeffs", "currents"
    return cg.Design(
        *(jnp.asarray(data[n][i], jnp.float64) for n in names), jnp.asarray(data["real"][i])
    )


def blocks(folder: str, rows: np.ndarray, size: int, work) -> None:
    path = OUT / folder
    path.mkdir(parents=True, exist_ok=True)
    t0, done = time.time(), 0
    for s in range(0, len(rows), size):
        i = rows[s : s + size]
        name = path / f"{i[0]:04d}.npz"
        if not name.exists():
            np.savez(name, i=i, **{k: np.asarray(v) for k, v in work(i).items()})
            done += len(i)
            log(f"{folder} {name.stem}: {(time.time() - t0) / done:.1f} s per design")


def run(nfp: int, limit: int | None) -> None:
    data = dict(np.load(OUT / "sample.npz"))
    rows = np.flatnonzero(data["nfp"] == nfp)[:limit]
    double = cg.Start(*(2 * v for v in cg.Start()))
    compiled = {
        "": jax.jit(partial(cg.truth, nfp=nfp)),
        "double_": jax.jit(partial(cg.truth, nfp=nfp, start=double)),
        "ladder_": jax.jit(partial(cg.ladders, nfp=nfp, shifts=SHIFTS)),
    }

    def one(i: int) -> dict:
        d = designs(data, i)
        out = compiled[""](d)
        extra = compiled["ladder_"](d, key=jax.random.key(int(i)))
        out |= {f"ladder_{k}": v for k, v in extra.items()}
        # C0 on one design in four
        again = compiled["double_"](d)["metrics"] if i % 4 == 0 else np.full(4, np.nan)
        return jax.device_get(out | {"double": again})

    def work(i):
        results = [one(j) for j in i]
        return {k: np.stack([r[k] for r in results]) for k in results[0]}

    blocks("truth", rows, BLOCK, work)


def steps(mesh: str, nfp: int, limit: int | None) -> None:
    """The loss's own metrics at 20 random shifts, with both ends of d_CC together and apart."""
    data = dict(np.load(OUT / "sample.npz"))
    grid = MESHES[mesh]
    cell = data["nfp"] * 10 + data["n_coils"]

    for k in np.unique(data["n_coils"][data["nfp"] == nfp]):
        rows = np.flatnonzero(cell == nfp * 10 + k)[:limit]

        def one(d, target, shift, apart, k=k):
            offsets = Offsets(*shift[:3], shift[3] if apart else None)
            args = d.r_cos, d.z_sin, target, d.coeffs[:k], d.currents[:k], nfp, offsets
            field, geometry, achieved = penalties(*args, signed=True, grid=grid)
            return {"field": field, "geometry": geometry, "achieved": achieved}

        @jax.jit
        def both(d, target, shifts, one=one):
            return {
                f"{name}_{key}": v
                for name, apart in (("together", False), ("apart", True))
                for key, v in jax.lax.map(
                    lambda s, apart=apart: one(d, target, s, apart), shifts
                ).items()
            }

        def work(i, both=both):
            results = []
            for j in i:
                shifts = jax.random.uniform(jax.random.key(1000 + int(j)), (SHIFTS, 4))
                single = jax.tree.map(lambda x: x.astype(jnp.float32), designs(data, j)[:4])
                d = cg.Design(*single, None)
                target = jnp.asarray(data["target"][j], jnp.float32)
                results.append(jax.device_get(both(d, target, shifts.astype(jnp.float32))))
            return {key: np.stack([r[key] for r in results]) for key in results[0]}

        blocks(f"steps_{mesh}", rows, len(rows) if limit else 12, work)


def patience(nfp: int, limit: int | None) -> None:
    """What d_CC still misses after more and more steps, with both ends together and apart."""
    data = dict(np.load(OUT / "sample.npz"))
    rows = np.flatnonzero(data["nfp"] == nfp)[:limit]
    arms = (("together_64", 64, False), ("apart_64", 64, True), ("apart_96", 96, True))

    @jax.jit
    def seen(d, key):
        ci, cj = (c.astype(jnp.float32) for c in cg.close_pairs(d, nfp, 96))
        a = surface.minor_radius(d.r_cos, d.z_sin, nfp)
        shifts = jax.random.uniform(key, (PATIENCE, 2), jnp.float32)

        def spacing(u, n, apart):
            p = curves.evaluate(ci, curves.parameter_grid(n, u[0]))
            q = curves.evaluate(cj, curves.parameter_grid(n, u[1] if apart else u[0]))
            return jnp.sqrt(jax.vmap(pair_distance2)(p, q).min()) / a

        return {
            name: jax.lax.map(lambda u, n=n, apart=apart: spacing(u, n, apart), shifts)
            for name, n, apart in arms
        }

    def work(i):
        got = [jax.device_get(seen(designs(data, j), jax.random.key(int(j)))) for j in i]
        return {k: np.minimum.accumulate(np.stack([g[k] for g in got]), 1) for k in got[0]}

    blocks("patience", rows, 24, work)


# ------------------------------------------------------------------------------------------------
METRICS = ("d_CC", "d_CP", "kappa", "eps")
LIMIT_KEPT = (2.0, 1.0, 1.0, 5.0)  # C1, % of the real value
MARGIN = (4.0, 3.0, 3.0, 15.0)  # C2


def read(folder: str) -> dict[str, np.ndarray]:
    parts = [dict(np.load(p)) for p in sorted((OUT / folder).glob("*.npz"))]
    data = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    order = np.argsort(data["i"])
    return {k: v[order] for k, v in data.items()}


def spread(x: np.ndarray) -> dict:
    x = np.asarray(x, float).ravel()
    size = np.abs(x)
    return {
        "median": float(np.median(x)),
        "median_abs": float(np.median(size)),
        "p95_abs": float(np.percentile(size, 95)),
        "worst_abs": float(size.max()),
        "n": len(x),
    }


def real_values() -> dict:
    """Real metrics of the designs measured so far, plus their descriptors."""
    sample, got = dict(np.load(OUT / "sample.npz")), read("truth")
    i = got["i"]
    return got | {k: sample[k][i] for k in ("target", "nfp", "n_coils", "prediction")}


def step_errors(mesh: str, end: str, t: dict) -> tuple[np.ndarray, ...]:
    """``(one step [n, shifts, 4], kept after all shifts [n, 4], usable [n, 4])`` in %, and the
    positions in ``t`` of the ``n`` designs measured by both."""
    got = read(f"steps_{mesh}")
    _, at, where = np.intersect1d(got["i"], t["i"], return_indices=True)
    seen = got[f"{end}_achieved"][at] * t["target"][where][:, None]
    real = t["metrics"][where]
    one = np.stack([cg.optimism(seen[..., m], real[:, None, m], m) for m in range(4)], -1)
    # a coil inside the plasma has no plasma distance to compare, and breaks the quadrature
    usable = np.ones((len(where), 4), bool)
    usable[t["crosses"][where]] = [True, False, True, False]
    return one, one.min(1), usable, where


def numbers() -> dict:
    t = real_values()
    out = {"designs": len(t["i"]), "predictions": int(t["prediction"].sum())}
    out["crossing"] = int(t["crosses"].sum())
    again = ~np.isnan(t["double"][:, 0])
    ok = ~t["crosses"]
    change = 100 * (t["double"] / t["metrics"] - 1)
    out["C0"] = {n: spread(change[again & ok, m]) for m, n in enumerate(METRICS)}
    reference = ~t["prediction"]
    out["official_mesh"] = {  # a reference's targets are its metrics on the official mesh
        n: spread(cg.optimism(t["target"][reference, m], t["metrics"][reference, m], m))
        for m, n in enumerate(METRICS)
    }

    ladder = {}
    for name, values, metric, real in (
        ("quadrature", cg.QUADRATURE, 3, t["ladder_quadrature_ref"]),
        ("surface", cg.SURFACE, 3, t["metrics"][:, 3]),
        ("curvature", cg.CURVATURE, 2, t["metrics"][:, 2]),
        ("spacing_together", cg.SPACING, 0, t["metrics"][:, 0]),
        ("spacing_apart", cg.SPACING, 0, t["metrics"][:, 0]),
        ("clearance", cg.CLEARANCE, 1, t["metrics"][:, 1]),
        ("plasma", cg.SURFACE, 1, t["metrics"][:, 1]),
    ):
        keep = ok if metric in (1, 3) else np.ones_like(ok)
        seen = t[f"ladder_{name}"].reshape(len(ok), len(values), -1)
        error = cg.optimism(seen, real[:, None, None], metric)[keep]
        rows = []
        for j, v in enumerate(values):
            row = {"points": v} | spread(error[:, j])
            if error.shape[2] >= SHIFTS:
                row["kept"] = spread(error[:, j].min(1))
            rows.append(row)
        ladder[name] = rows
    out["ladders"] = ladder

    if (OUT / "patience").exists():
        got = read("patience")
        _, at, where = np.intersect1d(got.pop("i"), t["i"], return_indices=True)
        after, cell = 10 * 2 ** np.arange(6), 10 * t["nfp"] + t["n_coils"]
        out["patience"] = {"steps": after.tolist()}
        for k, v in got.items():
            error = cg.optimism(v[at], t["metrics"][where, :1], 0)
            out["patience"][k] = [spread(error[:, n - 1]) for n in after]
            out["patience"][f"{k}_by_machine"] = {
                f"{f}_{c}": spread(error[g, -1])
                for f in range(2, 6)
                for c in range(4, 9)
                if (g := reference[where] & (cell[where] == 10 * f + c)).any()
            }

    out["meshes"] = {}
    for mesh in MESHES:
        if not (OUT / f"steps_{mesh}").exists():
            continue
        out["meshes"][mesh] = {"grid": MESHES[mesh]._asdict()}
        for end in ("together", "apart"):
            one, kept, usable, where = step_errors(mesh, end, t)
            r, cell = {}, (10 * t["nfp"] + t["n_coils"])[where]
            for m, n in enumerate(METRICS):
                u = usable[:, m]
                r[n] = {"step": spread(one[u, :, m]), "kept": spread(kept[u, m])}
                r[n]["C1"] = r[n]["kept"]["p95_abs"] <= LIMIT_KEPT[m]
                r[n]["C2"] = r[n]["step"]["median"] < MARGIN[m]
                for label, group in (("references", reference), ("predictions", ~reference)):
                    g = group[where] & u
                    r[n][label] = spread(kept[g, m]) if g.any() else None
                r[n]["by_machine"] = {
                    f"{f}_{k}": spread(kept[g, m])
                    for f in range(2, 6)
                    for k in range(4, 9)
                    if (g := u & (cell == 10 * f + k) & reference[where]).any()
                }
            out["meshes"][mesh][end] = r
            # d_CC failures of the recipe's predictions that its own loss cannot see
            got = read(f"steps_{mesh}")
            _, at, where = np.intersect1d(got["i"], t["i"], return_indices=True)
            seen = got[f"{end}_achieved"][at, :, 0].min(1)
            fails = t["prediction"] & (t["metrics"][:, 0] < 0.999 * t["target"][:, 0])
            r["d_CC"]["hidden"] = {
                "predictions": int(t["prediction"][where].sum()),
                "real_failures": int(fails[where].sum()),
                "seen_as_met": int((fails[where] & (seen >= 1)).sum()),
                "without_penalty": int((fails[where] & (seen >= 1.04)).sum()),
            }
    return out


def summary() -> None:
    out = numbers()
    FIGURES.mkdir(parents=True, exist_ok=True)
    (FIGURES / "numbers_convergence.json").write_text(json.dumps(out, indent=1) + "\n")
    print({k: out[k] for k in ("designs", "predictions", "crossing")})
    for name in ("C0", "official_mesh"):
        print(
            name, {k: (round(v["median"], 4), round(v["p95_abs"], 4)) for k, v in out[name].items()}
        )
    for name, rows in out["ladders"].items():
        print(name)
        for r in rows:
            kept = f"  kept p95 {r['kept']['p95_abs']:.3f}" if "kept" in r else ""
            print(
                f"  {r['points']:>5}: median {r['median']:.3f}  p95 {r['p95_abs']:.3f}"
                f"  worst {r['worst_abs']:.2f}{kept}"
            )
    for name, rows in out.get("patience", {}).items():
        if not name.endswith("machine"):
            print(name, [r if name == "steps" else round(r["p95_abs"], 3) for r in rows])
    for mesh, r in out["meshes"].items():
        for end in ("together", "apart"):
            for n, v in r[end].items():
                print(
                    f"{mesh:8} {end:8} {n:5} step median {v['step']['median']:6.2f} "
                    f"kept median {v['kept']['median']:6.3f} p95 {v['kept']['p95_abs']:6.2f} "
                    f"worst {v['kept']['worst_abs']:7.2f}  C1 {v['C1']} C2 {v['C2']}"
                )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("what", choices=("sample", "run", "steps", "patience", "summary"))
    ap.add_argument("--nfp", type=int, nargs="+", default=[2, 3, 4, 5])
    ap.add_argument("--mesh", choices=MESHES, default="recipe")
    ap.add_argument("--limit", type=int, help="designs per N_FP, for a quick look")
    args = ap.parse_args()
    if args.what == "sample":
        sample()
    if args.what == "summary":
        summary()
    for nfp in args.nfp if args.what in ("run", "steps", "patience") else ():
        if args.what == "steps":
            steps(args.mesh, nfp, args.limit)
        else:
            {"run": run, "patience": patience}[args.what](nfp, args.limit)
