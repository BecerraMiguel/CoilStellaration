"""A trained predictor: network + input/output scalings, with a portable checkpoint.

The scalings (``transform``) are plain arrays, in two flavours:

- ``paper``: boundary coefficients over R0 and over ``1.2^-q`` (q = max(|m|, |n|)), robustly
  standardised requirements, one-hot N_FP/N_C for ``per_coil``; outputs times ``1.2^-k`` and R0,
  currents times a robust scale (paper, App. G).
- ``standard``: features that vary in the training set (boundary coefficients and log targets)
  standardised; outputs standardised coefficient by coefficient (``direct`` recipe).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from coilgen.models import networks
from coilgen.models.networks import ModelConfig

ALPHA = 1.2
NFP_VALUES, NC_VALUES = (2, 3, 4, 5), (4, 5, 6, 7, 8)


def _surface_scale() -> np.ndarray:
    m, n = np.meshgrid(np.arange(5), np.abs(np.arange(9) - 4), indexing="ij")
    return (ALPHA ** -np.maximum(m, n).astype(float)).astype(np.float32)


def features(transform: dict, cfg: ModelConfig, r_cos, z_sin, target, nfp, n_coils) -> jax.Array:
    """Network inputs of a batch: ``[B, n_in]``, or ``[B, K, n_in]`` for ``per_coil``.

    Args:
        r_cos, z_sin: ``[B, 5, 9]``; target ``[B, 4]``; nfp, n_coils ``[B]`` integers.
    """
    b = r_cos.shape[0]
    if transform["kind"] == "standard":
        raw = jnp.concatenate([r_cos.reshape(b, -1), z_sin.reshape(b, -1), jnp.log(target)], 1)
        return (raw[:, transform["pick"]] - transform["x_mean"]) / transform["x_std"]
    radius = r_cos[:, 0, 4][:, None, None]
    scale = _surface_scale()
    parts = [
        (r_cos / radius / scale).reshape(b, -1),
        (z_sin / radius / scale).reshape(b, -1),
        (target - transform["req_mean"]) / transform["req_std"],
    ]
    if cfg.kind != "per_coil":
        return jnp.concatenate(parts, 1)
    parts.append((nfp[:, None] == jnp.array(NFP_VALUES)).astype(r_cos.dtype))
    parts.append((n_coils[:, None] == jnp.array(NC_VALUES)).astype(r_cos.dtype))
    context = jnp.concatenate(parts, 1)
    k = cfg.max_coils
    position = (jnp.arange(k) + 0.5)[None] / n_coils[:, None]
    slots = jnp.broadcast_to(jnp.eye(k), (b, k, k))
    context = jnp.broadcast_to(context[:, None], (b, k, context.shape[1]))
    return jnp.concatenate([context, slots, position[..., None]], -1).astype(r_cos.dtype)


def decode(transform: dict, coeffs, currents, r_cos) -> tuple[jax.Array, jax.Array]:
    """Network outputs to coil coefficients (m) and currents (A)."""
    if transform["kind"] == "standard":
        return (
            coeffs * transform["c_std"] + transform["c_mean"],
            currents * transform["i_std"] + transform["i_mean"],
        )
    radius = r_cos[:, 0, 4]
    order = (coeffs.shape[-1] - 1) // 2
    scale = (ALPHA ** -np.abs(np.arange(-order, order + 1)).astype(float)).astype(np.float32)
    currents = (currents * transform["i_std"] + transform["i_mean"]) * radius[:, None]
    return coeffs * scale * radius[:, None, None, None], currents


def n_features(transform: dict, cfg: ModelConfig) -> int:
    if transform["kind"] == "standard":
        return len(transform["pick"])
    extra = len(NFP_VALUES) + len(NC_VALUES) + cfg.max_coils + 1 if cfg.kind == "per_coil" else 0
    return 94 + extra


@dataclass
class Predictor:
    config: ModelConfig
    transform: dict
    params: dict
    meta: dict = field(default_factory=dict)

    def __call__(self, r_cos, z_sin, target, nfp, n_coils):
        """Coil coefficients ``[B, K, 3, 15]`` and currents ``[B, K]`` (slots >= N_C are junk)."""
        x = features(self.transform, self.config, r_cos, z_sin, target, nfp, n_coils)
        c, i = networks.apply(self.params, self.config, x)
        return decode(self.transform, c, i, r_cos)

    def predict(self, r_cos, z_sin, target, nfp, n_coils, batch: int = 1024):
        """NumPy predictions in float32, padded slots set to zero."""
        args = [np.asarray(a, np.float32) for a in (r_cos, z_sin, target)]
        args += [np.asarray(a, np.int32) for a in (nfp, n_coils)]
        run, out = jax.jit(self.__call__), []
        for s in range(0, len(args[0]), batch):
            out.append(jax.device_get(run(*(jnp.asarray(a[s : s + batch]) for a in args))))
        coeffs, currents = (np.concatenate(x) for x in zip(*out, strict=True))
        mask = np.arange(self.config.max_coils) < np.asarray(n_coils)[:, None]
        return coeffs * mask[:, :, None, None], currents * mask

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        leaves = {jax.tree_util.keystr(k): v for k, v in _with_path(self.params)}
        arrays = {f"params{k}": np.asarray(v) for k, v in leaves.items()}
        arrays |= {f"transform/{k}": np.asarray(v) for k, v in self.transform.items()}
        header = {"config": self.config.model_dump(), "meta": self.meta}
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, header=json.dumps(header), **arrays)
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> Predictor:
        with np.load(path, allow_pickle=False) as z:
            header = json.loads(str(z["header"]))
            cfg = ModelConfig(**header["config"])
            transform = {k.split("/", 1)[1]: z[k] for k in z.files if k.startswith("transform/")}
            transform["kind"] = str(transform["kind"])
            shape = jax.eval_shape(
                lambda: networks.init(jax.random.key(0), cfg, n_features(transform, cfg))
            )
            params = jax.tree_util.tree_map_with_path(
                lambda p, _: z[f"params{jax.tree_util.keystr(p)}"], shape
            )
        return cls(cfg, transform, params, header["meta"])


def _with_path(tree):
    return jax.tree_util.tree_flatten_with_path(tree)[0]
