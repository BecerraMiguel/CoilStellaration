"""Supervised training of the paper's baselines: all seeds at once (``vmap``), data on the device.

Protocol of the paper (Table 14): AdamW with warm-up and cosine decay, global-norm clipping, batches
from a fresh permutation every epoch, evaluation on one fixed validation batch every 500 updates,
best checkpoint kept, stop after ``patience`` updates without improvement. Differences: validation
rows come from our own split, not the official eval split, and all seeds run until the last stops.
"""

from __future__ import annotations

import pickle
import time
from collections.abc import Callable
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from coilgen.models import networks
from coilgen.models.predictor import Predictor, decode, features, n_features
from coilgen.training.config import TrainConfig
from coilgen.training.data import Rows, coil_mask, inliers, load_rows, paper_transform
from coilgen.training.losses import supervised_loss


class _Batches:
    """Row indices ``[chunk, batch]``: consecutive slices of one permutation per epoch."""

    def __init__(self, n: int, batch: int, seed: int):
        self.n, self.batch, self.rng = n, batch, np.random.default_rng(seed)
        self.order, self.at = self.rng.permutation(n), 0

    def take(self, chunk: int) -> np.ndarray:
        out = np.empty((chunk, self.batch), np.int32)
        for i in range(chunk):
            if self.at + self.batch > self.n:
                self.order, self.at = self.rng.permutation(self.n), 0
            out[i] = self.order[self.at : self.at + self.batch]
            self.at += self.batch
        return out


def device_rows(rows: Rows) -> dict:
    names = ("r_cos", "z_sin", "boundary", "target", "coeffs", "currents", "nfp", "n_coils")
    return {k: jnp.asarray(getattr(rows, k)) for k in names} | {
        "mask": jnp.asarray(coil_mask(rows), jnp.float32),
        "weight": jnp.asarray(rows.weight),
    }


def batch_loss(params, model, transform, data: dict, idx: jax.Array, key=None) -> jax.Array:
    """Supervised loss on rows ``idx``; dropout is active when ``key`` is given."""
    b = data["boundary"][idx]
    r_cos, z_sin = data["r_cos"][b], data["z_sin"][b]
    target, nfp, nc = data["target"][idx], data["nfp"][idx], data["n_coils"][idx]
    x = features(transform, model, r_cos, z_sin, target, nfp, nc)
    c, i = decode(transform, *networks.apply(params, model, x, key), r_cos)
    ref = data["coeffs"][idx], data["currents"][idx], data["mask"][idx]
    return supervised_loss(c, i, *ref, transform["i_std"], data["weight"][idx])


def train(
    cfg: TrainConfig, out: Path, log: Callable[[dict], None], resume: bool = True
) -> list[Path]:
    """Train ``cfg.seeds`` and write ``seed<k>.npz`` checkpoints (best weights). Returns paths."""
    s = cfg.supervised
    train_rows = load_rows(cfg.data, "train", cfg.model.max_coils)
    val_rows = load_rows(cfg.data, "val", cfg.model.max_coils)
    if cfg.data.drop_outliers:
        keep_val = inliers(val_rows, train_rows)
        train_rows = train_rows.take(inliers(train_rows, train_rows))
        val_rows = val_rows.take(keep_val)
    transform = paper_transform(train_rows)
    n_seeds, n = len(cfg.seeds), len(train_rows)
    print(f"{cfg.name}: {n} train rows, {len(val_rows)} val rows, seeds {cfg.seeds}", flush=True)

    schedule = optax.warmup_cosine_decay_schedule(
        0.0, s.learning_rate, s.warmup, s.steps, s.end_learning_rate
    )
    tx = optax.chain(
        optax.clip_by_global_norm(s.grad_clip), optax.adamw(schedule, weight_decay=s.weight_decay)
    )
    n_in = n_features(transform, cfg.model)
    keys = jnp.stack([jax.random.key(k) for k in cfg.seeds])
    params = jax.vmap(lambda k: networks.init(k, cfg.model, n_in))(keys)
    state = {
        "params": params,
        "opt": jax.vmap(tx.init)(params),
        "best": params,
        "best_loss": jnp.full(n_seeds, jnp.inf),
        "best_step": jnp.zeros(n_seeds, jnp.int32),
    }
    data = device_rows(train_rows)
    val = device_rows(val_rows)
    val_idx = jnp.asarray(
        np.stack(
            [
                np.random.default_rng(1000 + k).permutation(len(val_rows))[: s.eval_batch]
                for k in cfg.seeds
            ]
        )
    )
    model = cfg.model

    @jax.jit
    def chunk(params, opt, idx, keys, data):
        def one_seed(params, opt, idx, key):
            def step(carry, i_key):
                params, opt = carry
                i, k = i_key
                k = k if model.dropout > 0 else None
                value, grads = jax.value_and_grad(batch_loss)(params, model, transform, data, i, k)
                updates, opt = tx.update(grads, opt, params)
                return (optax.apply_updates(params, updates), opt), value

            (params, opt), values = jax.lax.scan(
                step, (params, opt), (idx, jax.random.split(key, idx.shape[0]))
            )
            return params, opt, values.mean()

        return jax.vmap(one_seed)(params, opt, idx, keys)

    @jax.jit
    def evaluate(state, step, val):
        loss = jax.vmap(lambda p, i: batch_loss(p, model, transform, val, i))(
            state["params"], val_idx
        )
        running = step - state["best_step"] <= s.patience  # a stopped seed keeps its best weights
        better = (loss < state["best_loss"]) & running
        pick = jax.tree.map(
            lambda new, old: jnp.where(better.reshape(-1, *[1] * (new.ndim - 1)), new, old),
            state["params"],
            state["best"],
        )
        return loss, state | {
            "best": pick,
            "best_loss": jnp.where(better, loss, state["best_loss"]),
            "best_step": jnp.where(better, step, state["best_step"]),
        }

    batches = [_Batches(n, s.batch, k) for k in cfg.seeds]
    step, spent = 0, 0.0
    snapshot = out / "state.pkl"
    if resume and snapshot.exists():
        saved = pickle.loads(snapshot.read_bytes())
        state, batches = jax.tree.map(jnp.asarray, saved["state"]), saved["batches"]
        step, spent = saved["step"], saved["seconds"]
        print(f"resumed at step {step}", flush=True)
    t0 = last = time.time()
    end = min(s.steps, s.stop_at or s.steps)
    while step < end:
        size = min(s.eval_every, end - step)
        idx = jnp.asarray(np.stack([b.take(size) for b in batches]))
        step_keys = jax.vmap(lambda k: jax.random.fold_in(k, step + 1))(keys)  # noqa: B023
        params, opt, loss = chunk(state["params"], state["opt"], idx, step_keys, data)
        step += size
        val_loss, state = evaluate(state | {"params": params, "opt": opt}, step, val)
        done = bool((step - state["best_step"] > s.patience).all())
        if step % (20 * s.eval_every) == 0 or done or step >= end:
            log(
                {
                    "step": step,
                    "train_loss": np.asarray(loss).tolist(),
                    "val_loss": np.asarray(val_loss).tolist(),
                    "best_val_loss": np.asarray(state["best_loss"]).tolist(),
                    "best_step": np.asarray(state["best_step"]).tolist(),
                    "learning_rate": float(schedule(step)),
                    "seconds": spent + time.time() - t0,
                }
            )
        if time.time() - last > 120 or done or step >= end:
            last = time.time()
            saved = {
                "state": jax.device_get(state),
                "batches": batches,
                "step": step,
                "seconds": spent + time.time() - t0,
            }
            out.mkdir(parents=True, exist_ok=True)
            snapshot.with_suffix(".tmp").write_bytes(pickle.dumps(saved))
            snapshot.with_suffix(".tmp").replace(snapshot)
        if done:
            break
    paths = []
    for j, seed in enumerate(cfg.seeds):
        params = jax.tree.map(lambda p: np.asarray(p[j]), state["best"])  # noqa: B023
        meta = {
            "name": cfg.name,
            "seed": seed,
            "track": cfg.data.track,
            "best_step": int(state["best_step"][j]),
            "best_val_loss": float(state["best_loss"][j]),
            "stopped_at": step,
            "n_train_rows": n,
            "seconds_all_seeds": spent + time.time() - t0,
        }
        paths.append(out / f"seed{seed}.npz")
        Predictor(model, transform, params, meta).save(paths[-1])
    return paths
