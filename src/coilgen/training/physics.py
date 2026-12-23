"""Physics-informed training (recipe of ``phanerozoic/coilstellaration-direct``, MIT), fixed shape.

1. Fit: squared error to the standardised reference coilsets (one-cycle Adam, no weight decay).
2. Physics: mean of ``log1p(field + mu * geometry + anchor * squared error)`` on sampling grids
   that move every step; optionally some rows take a blended, unlabelled boundary. Exponential
   moving average of the weights; the checkpoint is the average with the best strict feasibility on
   a fixed sample of our validation rows (coarse float64 grid).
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

from coilgen.analysis import scoring
from coilgen.data import STRATA
from coilgen.models import networks
from coilgen.models.predictor import Predictor, decode, features, n_features
from coilgen.physics.metrics import EvalGrid
from coilgen.training.config import RECIPE_VALIDATION_GRID, TrainConfig
from coilgen.training.data import Rows, load_rows, standard_transform
from coilgen.training.losses import GUARD, Offsets, coil_strength, penalties

NFP = 3
VALIDATION_GRID = RECIPE_VALIDATION_GRID


def one_cycle(peak: float, steps: int, pct_start: float):
    """PyTorch ``OneCycleLR`` (cosine) with its default cycling of Adam's beta1 (0.95 -> 0.85)."""
    up = max(pct_start * steps - 1, 1e-9)
    down = max(steps - 1 - up, 1e-9)

    def cosine(start, end, share):
        return end + (start - end) / 2 * (1 + jnp.cos(jnp.pi * jnp.clip(share, 0, 1)))

    def schedule(a, b, c):
        return lambda n: jnp.where(n <= up, cosine(a, b, n / up), cosine(b, c, (n - up) / down))

    return schedule(peak / 25, peak, peak / 25e4), schedule(0.95, 0.85, 0.95)


def _adam(peak: float, steps: int, pct_start: float, clip: float | None):
    rate, beta1 = one_cycle(peak, max(steps, 2), pct_start)
    adam = optax.inject_hyperparams(optax.adam)(learning_rate=rate, b1=beta1)
    return optax.chain(optax.clip_by_global_norm(clip), adam) if clip else adam


def new_shaper(n_out: int) -> dict:
    """State of the gradient evening (``physics.even``): running second moment of the gradient with
    respect to the outputs, number of updates, and the matrix applied to that gradient."""
    return {
        "moment": jnp.zeros((n_out, n_out), jnp.float32),
        "count": jnp.zeros((), jnp.int32),
        "matrix": jnp.eye(n_out, dtype=jnp.float32),
    }


def observe(shaper: dict, g: jax.Array) -> dict:
    """Add one batch's output gradient ``g [batch, n_out]`` to the running second moment."""
    live = jnp.abs(g).max(1) > 0
    count = shaper["count"]
    w = jnp.where(count >= 50, 0.02, 1.0 / (count + 1)).astype(g.dtype)
    moment = (1 - w) * shaper["moment"] + w * (g.T @ g) / jnp.maximum(live.sum(), 1)
    some = live.any()
    return shaper | {
        "moment": jnp.where(some, moment, shaper["moment"]),
        "count": count + some,
    }


def evening_matrix(moment: np.ndarray, kind: str, damp: float) -> np.ndarray:
    """Inverse square root of ``moment`` (``full``) or of its diagonal (``diag``), scaled so the
    gradient keeps its mean square."""
    moment = np.asarray(moment, np.float64)
    if kind == "diag":
        matrix = np.diag(np.maximum(np.diag(moment), 1e-30) ** -0.5)
    else:
        lam, vec = np.linalg.eigh(moment)
        matrix = (vec * (np.maximum(lam, 0) + damp * lam.max()) ** -0.5) @ vec.T
    scale = np.sqrt(np.trace(moment) / np.trace(matrix @ moment @ matrix))
    return (matrix * scale).astype(np.float32)


def weakest_coils(coeffs, currents, n_coils, minor_radius) -> tuple[np.ndarray, np.ndarray]:
    """Least relative current and least length over ``2 pi a`` of each padded coilset, ``[n]``."""
    real = np.arange(np.shape(currents)[1]) < np.asarray(n_coils)[:, None]
    scale = np.shape(currents)[1] / np.asarray(n_coils)  # the mean runs over the empty slots too
    current, length = jax.vmap(coil_strength)(
        jnp.asarray(coeffs), jnp.asarray(currents * real), jnp.asarray(minor_radius)
    )
    current = np.where(real, np.asarray(current) / scale[:, None], np.inf)
    return current.min(1), np.where(real, np.asarray(length), np.inf).min(1)


def validate(predictor: Predictor, rows: Rows, grid: EvalGrid = VALIDATION_GRID) -> dict:
    """Strict feasibility and score on ``rows`` with exact metrics on ``grid``."""
    from coilgen.eval.fast import evaluate_many

    b = rows.boundary
    args = rows.r_cos[b], rows.z_sin[b]
    # a TPU only emulates float64: use its host's CPU
    host = jax.local_devices(backend="cpu")[0] if jax.default_backend() == "tpu" else None
    with jax.default_device(host):
        c, i = predictor.predict(*args, rows.target, rows.nfp, rows.n_coils)
        got = evaluate_many(*args, c, i, rows.nfp, rows.n_coils, grid)
        weakest = weakest_coils(np.asarray(c), np.asarray(i), rows.n_coils, got["minor_radius"])
    s = scoring.instance_scores(got["metrics"], rows.target)
    out = {
        "strict": float(s["strict"].mean()),
        "mean_score": float(s["score"].mean()),
        "missed": (s["violations"] > scoring.STRICT_TOL).mean(0).tolist(),
        "median_eps_over_target": float(np.median(got["metrics"][:, 3] / rows.target[:, 3])),
        "crosses_plasma": float(got["crosses_plasma"].mean()),
        # watch for coils that switch off or collapse (Phase 4)
        "least_current": float(weakest[0].min()),
        "least_length": float(weakest[1].min()),
        "weak_coils": float(((weakest[0] < GUARD[0]) | (weakest[1] < GUARD[1])).mean()),
    }
    for j, name in enumerate(STRATA):
        out[f"strict_{name}"] = float(s["strict"][rows.stratum == j].mean())
    return out


def train_seed(
    cfg: TrainConfig, seed: int, out: Path, log: Callable[[dict], None], resume: bool = True
) -> Path:
    """Train one seed; writes ``seed<k>.npz`` (best average) and ``seed<k>_last.npz``."""
    h, model = cfg.physics, cfg.model
    rows = load_rows(cfg.data, "train", model.max_coils)
    sane = np.abs(rows.coeffs).reshape(len(rows), -1).max(1) <= 3.0  # recipe's only filter
    rows = rows.take(sane)
    val = load_rows(cfg.data.model_copy(update={"rows": "benchmark"}), "val", model.max_coils)
    val = val.take(np.linspace(0, len(val) - 1, h.eval_rows).astype(int))
    transform = standard_transform(rows)
    n, n_fresh = len(rows), round(h.fresh * h.batch)
    names = ("r_cos", "z_sin", "boundary", "target", "coeffs", "currents")
    data = {k: jnp.asarray(getattr(rows, k)) for k in names}
    flat = jnp.concatenate([data["r_cos"].reshape(-1, 45), data["z_sin"].reshape(-1, 45)], 1)
    blend_mean = flat.mean(0)
    print(f"{cfg.name} seed {seed}: {n} train rows, {len(val)} val rows, {n_fresh} blended")

    def forward(params, r_cos, z_sin, target):
        nfp = n_coils = jnp.zeros(len(target), jnp.int32)  # unused by the standard transform
        x = features(transform, model, r_cos, z_sin, target, nfp, n_coils)
        return networks.apply(params, model, x)

    def labels(i):
        c = (data["coeffs"][i] - transform["c_mean"]) / transform["c_std"]
        return c, (data["currents"][i] - transform["i_mean"]) / transform["i_std"]

    def squared_error(pred, i):
        c, cur = labels(i)
        err = ((pred[0] - c) ** 2).sum((1, 2, 3)) + ((pred[1] - cur) ** 2).sum(1)
        return err / (model.n_coefficients + model.max_coils)

    def fit_loss(params, key):
        i = jax.random.randint(key, (h.fit_batch,), 0, n)
        b = data["boundary"][i]
        pred = forward(params, data["r_cos"][b], data["z_sin"][b], data["target"][i])
        return squared_error(pred, i).mean(), {}

    options = h.penalty_options()
    penalty = jax.vmap(
        lambda rc, zs, t, c, i, o: penalties(rc, zs, t, c, i, NFP, o, **options),
        in_axes=(0, 0, 0, 0, 0, None),
    )

    own_partner = h.random_partner_origin

    def physics_batch(key):
        k_row, k_other, k_move, k_grid = jax.random.split(key, 4)
        i = jax.random.randint(k_row, (h.batch,), 0, n)
        x = flat[data["boundary"][i]]
        if n_fresh:
            other = flat[jax.random.randint(k_other, (n_fresh,), 0, len(flat))]
            w = h.move * jax.random.uniform(k_move, (n_fresh, 1))
            mixed = jnp.sqrt(1 - w * w) * (x[:n_fresh] - blend_mean) + w * (other - blend_mean)
            x = jnp.concatenate([blend_mean + mixed, x[n_fresh:]])
        r_cos, z_sin = x[:, :45].reshape(-1, 5, 9), x[:, 45:].reshape(-1, 5, 9)
        u = jax.random.uniform(k_grid, (3,))
        # a separate draw, so the recipe's other shifts stay the same
        partner = jax.random.uniform(jax.random.fold_in(k_grid, 1)) if own_partner else None
        return i, (r_cos, z_sin, data["target"][i]), (u, partner)

    def objective(pred, i, inputs, shifts):
        r_cos, z_sin, target = inputs
        c, cur = decode(transform, *pred, r_cos)
        u, partner = shifts
        offsets = Offsets(u[0], u[1], u[2] if h.random_coil_origin else 0.0, partner)
        field, geometry, _ = penalty(r_cos, z_sin, target, c, cur, offsets)
        labelled = jnp.arange(h.batch) >= n_fresh
        per = field + h.mu * geometry + h.anchor * squared_error(pred, i) * labelled
        aux = {"field": jnp.median(field), "geometry": jnp.median(geometry)}
        return jnp.log1p(per).mean(), aux

    def fit_grads(params, key, shaper):
        return *jax.value_and_grad(fit_loss, has_aux=True)(params, key), shaper

    def physics_grads(params, key, shaper):
        i, inputs, u = physics_batch(key)
        pred, pull = jax.vjp(lambda p: forward(p, *inputs), params)
        value, g = jax.value_and_grad(objective, has_aux=True)(pred, i, inputs, u)
        if shaper is not None:
            row = jnp.concatenate([g[0].reshape(h.batch, -1), g[1]], 1)
            shaper = observe(shaper, row)
            row = row @ shaper["matrix"]
            n_c = g[0][0].size
            g = (row[:, :n_c].reshape(g[0].shape), row[:, n_c:])
        return value, pull(g)[0], shaper

    def runner(grad_fn, tx, ema: float):
        @jax.jit
        def run(params, opt, average, shaper, keys):
            def step(carry, key):
                params, opt, average, shaper = carry
                (value, aux), grads, shaper = grad_fn(params, key, shaper)
                updates, opt = tx.update(grads, opt, params)
                params = optax.apply_updates(params, updates)
                average = jax.tree.map(lambda a, p: a + ema * (p - a), average, params)
                return (params, opt, average, shaper), {"loss": value} | aux

            carry, values = jax.lax.scan(step, (params, opt, average, shaper), keys)
            return *carry, jax.tree.map(jnp.mean, values)

        return run

    root = jax.random.key(seed)
    snapshot, path = out / f"seed{seed}_state.pkl", out / f"seed{seed}.npz"
    out.mkdir(parents=True, exist_ok=True)
    phases = [
        ("fit", fit_grads, _adam(h.fit_learning_rate, h.fit_steps, 0.3, None), h.fit_steps),
        ("physics", physics_grads, _adam(h.learning_rate, h.steps, 0.05, 1.0), h.steps),
    ]
    saved = {"phase": 0, "step": 0, "best": -1.0, "seconds": 0.0, "shaper": None}
    if resume and snapshot.exists():
        saved |= pickle.loads(snapshot.read_bytes())
        print(f"resumed at {phases[saved['phase']][0]} step {saved['step']}", flush=True)
    else:
        params = networks.init(root, model, n_features(transform, model))
        saved |= {"params": params, "opt": phases[0][2].init(params)}
        saved["average"] = params
    t0 = time.time() - saved["seconds"]
    for p in range(saved["phase"], len(phases)):
        name, grad_fn, tx, steps = phases[p]
        run = runner(grad_fn, tx, h.ema if name == "physics" else 1.0)
        if p != saved["phase"]:
            start = saved["params"]
            saved |= {"phase": p, "step": 0, "opt": tx.init(start), "average": start}
            if h.even != "none":
                n_out = model.n_coefficients + model.max_coils
                saved["shaper"] = new_shaper(n_out)
        while saved["step"] < steps:
            # 100-step calls keep each compiled call short; validation every `eval_every`
            size = min(100, steps - saved["step"])
            key = jax.random.fold_in(jax.random.fold_in(root, p + 1), saved["step"])
            params, opt, average, shaper, info = run(
                *(saved[k] for k in ("params", "opt", "average", "shaper")),
                jax.random.split(key, size),
            )
            if shaper is not None:
                matrix = evening_matrix(jax.device_get(shaper["moment"]), h.even, h.damp)
                shaper = shaper | {"matrix": jnp.asarray(matrix)}
            saved |= {"params": params, "opt": opt, "average": average, "shaper": shaper}
            saved["step"] += size
            if saved["step"] % h.eval_every and saved["step"] < steps:
                continue
            weights = jax.device_get(average)
            meta = {"name": cfg.name, "seed": seed, "track": cfg.data.track, "phase": name}
            meta |= {"step": saved["step"], "n_train_rows": n}
            predictor = Predictor(model, transform, weights, meta)
            result = validate(predictor, val, h.eval_grid)
            saved["seconds"] = time.time() - t0
            row = {"seed": seed, "phase": name, "step": saved["step"]}
            row |= {k: float(v) for k, v in info.items()}
            log(row | {"val": result, "seconds": saved["seconds"]})
            predictor.meta |= {"val": result, "seconds": saved["seconds"]}
            predictor.save(out / f"seed{seed}_{'last' if name == 'physics' else 'fit'}.npz")
            if name == "physics" and result["strict"] > saved["best"]:
                saved["best"] = result["strict"]
                predictor.save(path)
            snapshot.with_suffix(".tmp").write_bytes(pickle.dumps(jax.device_get(saved)))
            snapshot.with_suffix(".tmp").replace(snapshot)
    return path
