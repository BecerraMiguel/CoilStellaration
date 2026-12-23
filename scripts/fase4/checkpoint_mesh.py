"""C3 of Phase 4: does the mesh that picks the checkpoint decide like the official one?

    uv run python scripts/fase4/checkpoint_mesh.py --seed 0        # resumable; one per seed
    uv run python scripts/fase4/checkpoint_mesh.py --summary

Recomputes the D-026/D-027 recipe's coils on ``val-full`` (fixed shape, 2,755 rows) and measures
them on ``training.physics.VALIDATION_GRID``; Phase 2 already stored the official-grid results.
Writes ``docs/reports/figures/fase4/numbers_checkpoint_mesh.json``.
"""

from __future__ import annotations

import argparse
import json
import time

import jax
import numpy as np
import pandas as pd

from coilgen.analysis import scoring
from coilgen.data.config import REPO_ROOT
from coilgen.eval.fast import evaluate_many
from coilgen.eval.sets import load_eval_set
from coilgen.models.predictor import Predictor
from coilgen.training.config import RECIPE_VALIDATION_GRID
from coilgen.training.data import is_degenerate

OUT = REPO_ROOT / "outputs" / "fase4" / "checkpoint_mesh"
FIGURES = REPO_ROOT / "docs" / "reports" / "figures" / "fase4"
KERNEL = {0: "coilgen-recipe-final", 1: "coilgen-recipe-final", 2: "coilgen-recipe-final-2"}
SIZE = 250


def folder(seed: int, what: str):
    return REPO_ROOT / "outputs/kaggle" / KERNEL[seed] / "out" / what / f"recipe_d026_d027_s{seed}"


def run(seed: int) -> None:
    es = load_eval_set("val-full", "fixed_shape")
    predictor = Predictor.load(folder(seed, "runs") / f"seed{seed}.npz")
    with jax.enable_x64(False):
        c, i = predictor.predict(es.r_cos, es.z_sin, es.targets, es.nfp, es.n_coils)
    OUT.mkdir(parents=True, exist_ok=True)
    for s in range(0, len(es.nfp), SIZE):
        path, k = OUT / f"{seed}_{s:04d}.npy", slice(s, s + SIZE)
        if not path.exists():
            t0 = time.time()
            args = es.r_cos[k], es.z_sin[k], c[k], i[k], es.nfp[k], es.n_coils[k]
            np.save(path, evaluate_many(*args, RECIPE_VALIDATION_GRID)["metrics"])
            print(path.stem, f"{time.time() - t0:.0f} s", flush=True)


def summary() -> None:
    es = load_eval_set("val-full", "fixed_shape")
    healthy = ~is_degenerate(es.targets)
    out = {}
    for seed in KERNEL:
        if sum(len(np.load(p)) for p in OUT.glob(f"{seed}_*.npy")) < len(es.nfp):
            print("seed", seed, "is not complete")
            continue
        got = np.concatenate([np.load(p) for p in sorted(OUT.glob(f"{seed}_*.npy"))])
        table = pd.read_parquet(folder(seed, "eval") / f"seed{seed}_val-full" / "instances.parquet")
        table = table.set_index("requirements_id").loc[es.requirements_id]
        official = table["strict"].to_numpy(bool)
        strict = scoring.instance_scores(got, es.targets)["strict"].astype(bool)
        out[seed] = {
            name: {
                "rows": int(m.sum()),
                "same_decision": float((strict == official)[m].mean()),
                "strict_official": float(official[m].mean()),
                "strict_mesh": float(strict[m].mean()),
                "passes_only_on_the_mesh": int((strict & ~official & m).sum()),
                "passes_only_officially": int((~strict & official & m).sum()),
            }
            for name, m in (("all", np.ones_like(healthy)), ("healthy", healthy))
        }
    FIGURES.mkdir(parents=True, exist_ok=True)
    (FIGURES / "numbers_checkpoint_mesh.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--seed", type=int, choices=KERNEL)
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()
    summary() if args.summary else run(args.seed)
