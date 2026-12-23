"""C6 of Phase 4: does the new loss harm the network? Old against new, 3 seeds, one T4.

    python scripts/fase4/loss_check.py train --seed 0 --out OUT --used DIR      # ~10 min
    python scripts/fase4/loss_check.py summary --out OUT

The ResMLP, data, machines and optimiser of ``scripts/fase5/lamina_pilot.py``. Each seed imitates
once; both losses start from those weights and see the same batches and grid shifts, so the only
difference is the loss. ``old`` is the Phase 2 recipe with D-026 and D-027; ``new`` is
``configs/fase5/loss.yaml``. Scores on the evaluator's own grid, on 560 validation rows. It looks
for harm: it selects no model, and 4,000 steps are 4 % of a full training.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from coilgen.data.config import REPO_ROOT
from coilgen.physics import surface
from coilgen.physics.metrics import OFFICIAL_GRID
from coilgen.training.config import PhysicsConfig, load_physics
from coilgen.training.losses import penalties

sys.path.insert(0, str(REPO_ROOT / "scripts" / "fase5"))
import lamina_pilot as pilot  # noqa: E402

FIGURES = REPO_ROOT / "docs" / "reports" / "figures" / "fase4"
LOSSES = {
    "old": PhysicsConfig(random_coil_origin=True, signed_plasma_distance=True),
    "new": load_physics(REPO_ROOT / "configs" / "fase5" / "loss.yaml"),
}


def use(loss: str) -> None:
    """Make the pilot train with ``loss``."""
    h = LOSSES[loss]
    options = h.penalty_options()

    def replaced(rc, zs, t, c, i, nfp, offsets, *_, **__):
        if h.random_partner_origin:  # a shift of its own, drawn from the step's others
            key = jax.random.key(jax.lax.bitcast_convert_type(offsets.theta, jnp.uint32))
            offsets = offsets._replace(partner=jax.random.uniform(key))
        return penalties(rc, zs, t, c, i, nfp, offsets, **options)

    pilot.penalties = replaced


def weakest(model, val, per_machine: int) -> dict:
    """Least relative current and length of the predicted coils."""
    from coilgen.training.physics import weakest_coils

    current, length = [], []
    for f, c in pilot.MACHINES:
        i = np.flatnonzero((val.nfp == f) & (val.nc == c))
        i = i[np.linspace(0, len(i) - 1, min(per_machine, len(i))).astype(int)]
        coils, currents, _ = pilot.predict(model, val, i, (f, c))
        b = val.plasma[i]
        a = jax.vmap(lambda r, z, f=f: surface.minor_radius(r, z, f))(val.r_cos[b], val.z_sin[b])
        x = weakest_coils(coils, currents, val.nc[i], np.asarray(a))
        current.append(x[0])
        length.append(x[1])
    return {
        "least_current": float(np.concatenate(current).min()),
        "least_length": float(np.concatenate(length).min()),
    }


def train(args) -> None:
    args.out.mkdir(parents=True, exist_ok=True)
    args.experiment = "physics"
    data, val = pilot.Data("train", args.used), pilot.Data("val", args.used)
    machines = zip(data.nfp, data.nc, strict=True)
    rows = np.flatnonzero([m in pilot.MACHINES for m in machines])
    model = pilot.Model("resmlp", data, rows, args.seed)
    result = {"seed": args.seed, "rows": len(rows)}
    result["fit"] = pilot.train(model, data, rows, "fit", args.fit, 96, 1e-3, args)
    start = model.params
    for loss in LOSSES:
        model.params = start
        use(loss)
        spent = pilot.train(model, data, rows, "physics", args.steps, 64, 3e-4, args)
        dump = args.out / f"{loss}_{args.seed}_rows.npz"
        score = pilot.measure(model, val, args.rows, OFFICIAL_GRID, dump)
        result[loss] = {"train": spent, "val": score} | weakest(model, val, args.rows)
        print(loss, json.dumps(result[loss]), flush=True)
        (args.out / f"seed{args.seed}.json").write_text(json.dumps(result, indent=1) + "\n")
    print("DONE", flush=True)


def summary(args) -> None:
    """Paired difference of S and strict; intervals over plasmas and seeds."""
    seeds = sorted(int(p.stem[4:]) for p in args.out.glob("seed*.json"))
    rows = {k: [np.load(args.out / f"{k}_{s}_rows.npz") for s in seeds] for k in LOSSES}
    runs = [json.loads((args.out / f"seed{s}.json").read_text()) for s in seeds]
    plasma = rows["old"][0]["plasma"]
    _, at = np.unique(plasma, return_inverse=True)
    n, rng = np.bincount(at), np.random.default_rng(0)
    out = {"seeds": seeds, "rows": len(plasma), "plasmas": len(n)}
    for name in ("S", "strict"):
        value = {k: np.stack([z[name].astype(float) for z in v]) for k, v in rows.items()}
        delta = value["new"] - value["old"]
        total = np.stack([np.bincount(at, d) for d in delta])
        boot = []
        for _ in range(4000):
            p = rng.integers(len(n), size=len(n))
            s = rng.integers(len(seeds), size=len(seeds))
            boot.append(total[s][:, p].sum() / (n[p].sum() * len(seeds)))
        out[name] = {k: v.mean(1).tolist() for k, v in value.items()} | {
            "difference": float(delta.mean()),
            "interval_95": np.percentile(boot, [2.5, 97.5]).tolist(),
        }
    for k in LOSSES:
        out[k] = {
            "met": np.mean([r[k]["val"]["met"] for r in runs], 0).tolist(),
            "median_over_target": np.mean(
                [r[k]["val"]["median_over_target"] for r in runs], 0
            ).tolist(),
            "crosses_plasma": float(np.mean([r[k]["val"]["crosses_plasma"] for r in runs])),
            "skipped_steps": sum(r[k]["train"]["skipped_steps"] for r in runs),
            "seconds": [r[k]["train"]["seconds"] for r in runs],
            "least_current": min(r[k]["least_current"] for r in runs),
            "least_length": min(r[k]["least_length"] for r in runs),
        }
    FIGURES.mkdir(parents=True, exist_ok=True)
    (FIGURES / "numbers_loss_check.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("what", choices=("train", "summary"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--used", type=Path)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fit", type=int, default=2500)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--rows", type=int, default=112, help="validation rows per machine")
    args = ap.parse_args()
    train(args) if args.what == "train" else summary(args)
