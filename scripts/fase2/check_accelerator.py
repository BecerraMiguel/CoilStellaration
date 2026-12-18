"""Physics loss and gradient on the accelerator against the CPU in float64, same inputs.

    JAX_DEFAULT_MATMUL_PRECISION=highest .venv/bin/python scripts/fase2/check_accelerator.py

Inputs: reference coilsets of our training rows with 1 % noise, so every penalty is active.
"""

from __future__ import annotations

import time

import jax
import jax.numpy as jnp
import numpy as np

from coilgen.training.config import load_config
from coilgen.training.data import load_rows
from coilgen.training.losses import Offsets, penalties

N = 96
cfg = load_config("configs/recipes/direct_faithful.yaml")
h = cfg.physics
rows = load_rows(cfg.data, "train", cfg.model.max_coils)
rows = rows.take(np.linspace(0, len(rows) - 1, N).astype(int))
rng = np.random.default_rng(0)
coeffs = rows.coeffs * (1 + 0.01 * rng.standard_normal(rows.coeffs.shape))
b = rows.boundary
inputs = (rows.r_cos[b], rows.z_sin[b], rows.target, coeffs, rows.currents)


def loss(c, i, rc, zs, t):
    f, g, _ = jax.vmap(
        lambda *a: penalties(*a, 3, Offsets(0.3, 0.6, 0.0), h.theta, h.margins, False)
    )(rc, zs, t, c, i)
    return jnp.log1p(f + h.mu * g).sum(), jnp.log1p(f + h.mu * g)


def run(device, dtype):
    with jax.default_device(device), jax.enable_x64(dtype == np.float64):
        rc, zs, t, c, i = (jnp.asarray(a, dtype) for a in inputs)
        fn = jax.jit(jax.value_and_grad(loss, argnums=(0, 1), has_aux=True))
        jax.block_until_ready(fn(c, i, rc, zs, t))
        t0 = time.time()
        for _ in range(10):
            out = jax.block_until_ready(fn(c, i, rc, zs, t))
        (_, per), (gc, gi) = jax.device_get(out)
    flat = np.concatenate([gc.reshape(N, -1), gi * 1e5], 1).astype(np.float64)
    return per.astype(np.float64), flat, (time.time() - t0) / 10


cpu = jax.local_devices(backend="cpu")[0]
truth, g_true, _ = run(cpu, np.float64)
live = np.linalg.norm(g_true, axis=1) > 0  # rows with some active penalty
for device in dict.fromkeys([jax.devices()[0], cpu]):
    per, g, seconds = run(device, np.float32)
    norms = np.linalg.norm(g[live], axis=1) * np.linalg.norm(g_true[live], axis=1)
    cos = (g * g_true)[live].sum(1) / np.maximum(norms, 1e-300)
    print(
        f"{device} float32 vs CPU float64: loss max abs diff {np.abs(per - truth).max():.2e}, "
        f"gradient cosine min {cos.min():.6f} ({live.sum()} active rows), "
        f"{1e3 * seconds:.1f} ms per batch of {N}",
        flush=True,
    )
