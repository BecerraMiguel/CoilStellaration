"""Train the predictors of a config: supervised baselines or the physics-informed recipe.

    uv run python scripts/train.py configs/baselines/mlp_fixed.yaml
    uv run python scripts/train.py configs/recipes/direct_faithful.yaml --set physics.fresh=0.25
    uv run python scripts/train.py configs/baselines/mlp_fixed.yaml --debug     # a few steps

Writes to ``<out>/<name>/``: ``seed<k>.npz`` checkpoints, ``log.jsonl``, ``config.json`` (resolved
config, git commit, dataset revision, device) and an offline Weights & Biases run. Restarting the
same command resumes from the last snapshot.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def git_state() -> tuple[str, bool]:
    def git(*args):
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout

    return git("rev-parse", "HEAD").strip(), bool(git("status", "--porcelain", "-uno").strip())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("config", type=Path)
    p.add_argument("--out", type=Path, default=ROOT / "outputs" / "runs")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="config overrides")
    p.add_argument("--name", help="run name (default: the config's)")
    p.add_argument("--debug", action="store_true", help="tiny run that exercises every step")
    p.add_argument("--fresh-start", action="store_true", help="ignore a saved snapshot")
    p.add_argument("--no-wandb", action="store_true")
    a = p.parse_args()

    import jax

    from coilgen.data import load_data_config
    from coilgen.training.config import load_config

    cfg = load_config(a.config, a.set)
    if a.debug:
        cfg.name += "-debug"
        if cfg.supervised:
            small = {"steps": 400, "warmup": 50, "eval_every": 100}
            cfg.supervised = cfg.supervised.model_copy(update=small)
        else:
            cfg.seeds = cfg.seeds[:1]
            small = {"fit_steps": 100, "steps": 100, "batch": 4, "eval_every": 100, "eval_rows": 4}
            cfg.physics = cfg.physics.model_copy(update=small)
    cfg.name = a.name or cfg.name
    out = a.out / cfg.name
    out.mkdir(parents=True, exist_ok=True)
    commit, dirty = git_state()
    record = {
        "config": cfg.model_dump(),
        "commit": commit,
        "dirty_tree": dirty,
        "dataset_revision": load_data_config().coilstellaration.revision,
        "device": str(jax.devices()[0]),
        "jax": jax.__version__,
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    (out / "config.json").write_text(json.dumps(record, indent=2) + "\n")

    run = None
    if not a.no_wandb:
        os.environ.setdefault("WANDB_MODE", "offline")
        import wandb

        run = wandb.init(project="coilgen", name=cfg.name, dir=str(out), config=record)

    def log(row: dict) -> None:
        print(json.dumps(row), flush=True)
        with (out / "log.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")
        if run:
            run.log({k: v for k, v in row.items() if not isinstance(v, list)})

    if cfg.supervised:
        from coilgen.training.supervised import train

        paths = train(cfg, out, log, resume=not a.fresh_start)
    else:
        from coilgen.training.physics import train_seed

        paths = [train_seed(cfg, s, out, log, resume=not a.fresh_start) for s in cfg.seeds]
    if run:
        run.finish()
    print("done:", *paths, flush=True)


if __name__ == "__main__":
    main()
