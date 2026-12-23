"""Speed and memory of the training step and of the evaluator (Phase 4, C4 and C7). For a T4.

    python scripts/fase4/benchmark.py step --out OUT --used DIR        # ~10 min, mostly compiling
    python scripts/fase4/benchmark.py evaluator --out OUT              # ~10 min

``step``: network, loss and gradient of the pilot's ResMLP by batch, machine and loss. Memory is
XLA's own count for the compiled step. ``evaluator``: the reference coilsets of ``val-full`` (fixed
shape) on the official grid, against the metrics published with the dataset.
"""

from __future__ import annotations

import argparse
import json
import time
from functools import partial
from pathlib import Path

import jax
import numpy as np
from loss_check import LOSSES, pilot, use

from coilgen.training.losses import PenaltyGrid

BATCHES = (32, 64, 96, 128, 192)
MESHES = {  # what each refinement costs, all with the rest of the new loss
    "new, recipe mesh": PenaltyGrid(),
    "new, 96 in d_CC": PenaltyGrid(spacing=96),
    "new, 96 in the field": PenaltyGrid(coil=96, spacing=64, clearance=64),
    "new, 96 in both": PenaltyGrid(coil=96, spacing=96, clearance=64),
}
CELLS = ((3, 5), (5, 7), (2, 8))


def step(args) -> dict:
    data = pilot.Data("train", args.used)
    model = pilot.Model("resmlp", data, np.arange(len(data.nc)), 0)
    u = np.array([0.3, 0.6, 0.2], np.float32)
    out = []
    variants = {k: LOSSES["new"].model_copy(update={"grid": g}) for k, g in MESHES.items()}
    LOSSES.update(variants)
    for loss in LOSSES:
        use(loss)
        for cell in CELLS:
            pool = np.flatnonzero((data.nfp == cell[0]) & (data.nc == cell[1]))
            for size in (96,) if loss in variants else args.batches:
                b, *labels = data.batch(pool[:size])
                f = partial(pilot.objective, model, "physics", cell)
                run = jax.jit(jax.value_and_grad(f, has_aux=True))
                compiled = run.lower(model.params, b, labels, u).compile()
                memory = compiled.memory_analysis()
                jax.block_until_ready(compiled(model.params, b, labels, u))
                times = []
                for _ in range(args.repeat):
                    t0 = time.perf_counter()
                    jax.block_until_ready(compiled(model.params, b, labels, u))
                    times.append(time.perf_counter() - t0)
                row = {"loss": loss, "nfp": cell[0], "n_coils": cell[1], "batch": size}
                row["ms"] = 1e3 * float(np.median(times))
                row["gb"] = (memory.temp_size_in_bytes + memory.argument_size_in_bytes) / 1e9
                row["ms_per_design"] = row["ms"] / size
                out.append(row)
                print(row, flush=True)
    return {"device": str(jax.devices()[0]), "rows": out}


def evaluator(args) -> dict:
    from coilgen.eval.fast import evaluate_many
    from coilgen.training.config import DataConfig
    from coilgen.training.data import load_rows

    rows = load_rows(DataConfig(track="fixed_shape", rows="benchmark"), "val", 5)
    rows = rows.take(np.arange(len(rows))[: args.limit])
    b, seconds = rows.boundary, []
    for _ in range(2):  # the first time includes compiling
        t0 = time.time()
        got = evaluate_many(
            rows.r_cos[b], rows.z_sin[b], rows.coeffs, rows.currents, rows.nfp, rows.n_coils
        )
        seconds.append(time.time() - t0)
        print(len(rows), "coilsets", f"{seconds[-1]:.1f} s", flush=True)
    error = np.abs(got["metrics"] / rows.target - 1)
    return {
        "device": str(jax.devices()[0]),
        "coilsets": len(rows),
        "seconds_with_compile": seconds[0],
        "seconds": seconds[1],
        "largest_relative_error": error.max(0).tolist(),
        "percentile_99_relative_error": np.percentile(error, 99, axis=0).tolist(),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("what", choices=("step", "evaluator"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--used", type=Path)
    ap.add_argument("--batches", type=int, nargs="+", default=BATCHES)
    ap.add_argument("--repeat", type=int, default=20)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    result = step(args) if args.what == "step" else evaluator(args)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"benchmark_{args.what}.json").write_text(json.dumps(result, indent=1) + "\n")
    print("DONE", flush=True)
