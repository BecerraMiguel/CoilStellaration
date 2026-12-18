"""Train the paper's MLP with UPSTREAM's own loop on our train/validation split.

Checks that our pipeline (``coilgen.training.supervised``) is equivalent: same data, same
hyper-parameters (Table 14), different code. The result is saved as one of our checkpoints, to be
scored by ``scripts/evaluate.py`` like any other model.

    JAX_PLATFORMS=cpu WANDB_MODE=offline python scripts/fase2/upstream_mlp.py OUT_DIR [--steps N]
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

from coilstellaration import data_utils, types
from coilstellaration.machine_learning import model_definition, train

from coilgen.data import read_split_file
from coilgen.models.upstream import from_upstream


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("out", type=Path)
    p.add_argument("--steps", type=int, default=600_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-hours", type=float, default=3.0)
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    df = data_utils.load_ml_baseline_dataframe(track="fixed_shape", split="train")
    val = df["constellaration_boundary_id"].isin(read_split_file())
    cfg = types.TrainConfig(
        seed=a.seed,
        steps=a.steps,
        warmup_steps=1_000,
        batch_size=16,
        eval_batch_size=256,
        eval_every=500,
        early_stopping_patience=100_000,
        max_wall_time_s=int(a.max_hours * 3600),
        checkpoint_best=True,
        model_kind="mlp",
    )
    t0 = time.time()
    checkpoint, summary = train.train_on_dataframes(cfg, df[~val], df[val])
    meta = {"name": "upstream_mlp", "seed": a.seed, "track": "fixed_shape"}
    meta |= summary.model_dump() | {"seconds": time.time() - t0}
    model = model_definition.read_model_from_checkpoint(checkpoint)
    from_upstream(model, meta).save(a.out / f"seed{a.seed}.npz")
    print(meta)


if __name__ == "__main__":
    main()
