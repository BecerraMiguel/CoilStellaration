"""Networks as pure functions ``apply(params, config, x, key) -> raw output`` on batches.

``mlp``, ``res_mlp`` and ``per_coil`` re-implement the paper's baselines (arXiv:2611.12689, App. G;
upstream ``machine_learning/model_definition.py``); equality of outputs for equal weights is tested.
``direct`` is the residual MLP of ``phanerozoic/coilstellaration-direct`` (``train.py`` at commit
44c12b3, MIT licence).
"""

from __future__ import annotations

from typing import Literal

import jax
import jax.numpy as jnp
import pydantic

Params = dict


class ModelConfig(pydantic.BaseModel, extra="forbid"):
    kind: Literal["mlp", "res_mlp", "per_coil", "direct"]
    hidden: int = 512
    layers: int = 4
    """Hidden stages (paper's L); for ``direct``, number of residual blocks."""
    dropout: float = 0.0
    currents_hidden: int = 64
    max_coils: int = 5
    """Coil slots of the output (``per_coil`` shares its weights across slots)."""
    n_modes: int = 15

    @property
    def n_coefficients(self) -> int:
        return self.max_coils * 3 * self.n_modes


def _lecun(key, n_in, n_out) -> Params:
    w = jax.nn.initializers.lecun_normal()(key, (n_in, n_out), jnp.float32)
    return {"w": w, "b": jnp.zeros(n_out)}


def _torch(key, n_in, n_out) -> Params:
    """PyTorch's default ``nn.Linear`` initialisation."""
    kw, kb = jax.random.split(key)
    bound = n_in**-0.5
    return {
        "w": jax.random.uniform(kw, (n_in, n_out), jnp.float32, -bound, bound),
        "b": jax.random.uniform(kb, (n_out,), jnp.float32, -bound, bound),
    }


def _norm(n: int) -> Params:
    return {"scale": jnp.ones(n), "bias": jnp.zeros(n)}


def _linear(p: Params, x: jax.Array) -> jax.Array:
    return x @ p["w"] + p["b"]


def _layer_norm(p: Params, x: jax.Array, eps: float) -> jax.Array:
    mean = x.mean(-1, keepdims=True)
    var = jnp.mean((x - mean) ** 2, -1, keepdims=True)
    return (x - mean) / jnp.sqrt(var + eps) * p["scale"] + p["bias"]


def init(key: jax.Array, cfg: ModelConfig, n_in: int, n_cond: int = 4) -> Params:
    """Random parameters. ``n_in`` = features per row (per slot for ``per_coil``); ``n_cond`` = the
    trailing standardised requirements that the ``res_mlp`` currents head also reads."""
    keys = iter(jax.random.split(key, cfg.layers * 2 + 8))
    h, n_out = cfg.hidden, cfg.n_coefficients + cfg.max_coils
    if cfg.kind == "direct":
        blocks = [
            {"norm": _norm(h), "a": _torch(next(keys), h, h), "b": _torch(next(keys), h, h)}
            for _ in range(cfg.layers)
        ]
        first, last = _torch(next(keys), n_in, h), _torch(next(keys), h, n_out)
        return {"first": first, "blocks": blocks, "norm": _norm(h), "last": last}
    params: Params = {"first": _lecun(next(keys), n_in, h)}
    if cfg.kind in ("mlp", "per_coil"):
        params["blocks"] = [_lecun(next(keys), h, h) for _ in range(cfg.layers - 1)]
        params["last"] = _lecun(next(keys), h, 3 * cfg.n_modes + 1 if _shared(cfg) else n_out)
        return params
    params["blocks"] = [
        {"norm": _norm(h), "linear": _lecun(next(keys), h, h)} for _ in range(cfg.layers - 1)
    ]
    small = jax.nn.initializers.variance_scaling(0.01, "fan_in", "truncated_normal")
    params["coils"] = {
        "w": small(next(keys), (h, cfg.n_coefficients), jnp.float32),
        "b": jnp.zeros(cfg.n_coefficients),
    }
    n_head = cfg.n_coefficients + n_cond
    params["currents"] = {
        "norm": _norm(n_head),
        "fc1": _lecun(next(keys), n_head, cfg.currents_hidden),
        "fc2": {
            "w": jnp.zeros((cfg.currents_hidden, cfg.max_coils)),
            "b": jnp.zeros(cfg.max_coils),
        },
    }
    return params


def _shared(cfg: ModelConfig) -> bool:
    return cfg.kind == "per_coil"


def apply(
    params: Params, cfg: ModelConfig, x: jax.Array, key: jax.Array | None = None, n_cond: int = 4
) -> tuple[jax.Array, jax.Array]:
    """Normalised coefficients ``[B, K, 3, n_modes]`` and currents ``[B, K]``.

    Args:
        x: features ``[B, n_in]``, or ``[B, K, n_in]`` (one row per coil slot) for ``per_coil``.
        key: PRNG key; dropout is active only when given.
    """
    k, m = cfg.max_coils, cfg.n_modes
    h = _linear(params["first"], x)
    if cfg.kind == "direct":
        for p in params["blocks"]:
            z = jax.nn.silu(_linear(p["a"], _layer_norm(p["norm"], h, 1e-5)))
            h = h + _linear(p["b"], z)
        y = _linear(params["last"], _layer_norm(params["norm"], h, 1e-5))
        return y[:, : k * 3 * m].reshape(-1, k, 3, m), y[:, k * 3 * m :]
    if cfg.kind in ("mlp", "per_coil"):
        for p in params["blocks"]:
            h = _linear(p, jax.nn.gelu(h))
        y = _linear(params["last"], jax.nn.gelu(h))
        if _shared(cfg):
            return y[..., : 3 * m].reshape(-1, k, 3, m), y[..., 3 * m]
        # the paper's flat layout is component-major: all x, then all y, then all z
        c = y[:, : k * 3 * m].reshape(-1, 3, k, m).transpose(0, 2, 1, 3)
        return c, y[:, k * 3 * m :]
    for i, p in enumerate(params["blocks"]):
        z = _linear(p["linear"], jax.nn.gelu(_layer_norm(p["norm"], h, 1e-6)))
        if key is not None and cfg.dropout > 0:
            keep = jax.random.bernoulli(jax.random.fold_in(key, i), 1 - cfg.dropout, z.shape)
            z = jnp.where(keep, z / (1 - cfg.dropout), 0.0)
        h = h + z
    flat = _linear(params["coils"], jax.nn.gelu(h))
    head = params["currents"]
    c_in = _layer_norm(head["norm"], jnp.concatenate([flat, x[:, -n_cond:]], -1), 1e-6)
    currents = _linear(head["fc2"], jax.nn.gelu(_linear(head["fc1"], c_in)))
    return flat.reshape(-1, 3, k, m).transpose(0, 2, 1, 3), currents


def n_parameters(params: Params) -> int:
    return sum(int(p.size) for p in jax.tree.leaves(params))
