"""Official-grid metrics of many coilsets with ``coilgen.physics`` (the ``physics`` backend).

Coilsets are padded arrays (``MAX_COILS`` slots); instances are grouped by (N_FP, N_C) so each
shape compiles once, and evaluated in float64 one after another inside ``lax.map`` (one instance
already saturates a CPU or a T4).
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np

from coilgen.data import MAX_COILS, N_MODES
from coilgen.physics.metrics import OFFICIAL_GRID, EvalGrid, evaluate

OUTPUTS = ("metrics", "mean_eps", "minor_radius", "crosses_plasma", "total_length")


def pack_coilsets(coilsets: Sequence[Mapping]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Coilset dicts (``types.Coilset`` fields) as padded ``(coeffs, currents, n_coils)`` arrays.

    Lower Fourier orders are centre-padded with zeros up to the highest one (at least order 7; the
    benchmark accepts any order).
    """
    n_modes = max([N_MODES, *(len(c["coil_x_n"][0]) for c in coilsets)])
    coeffs = np.zeros((len(coilsets), MAX_COILS, 3, n_modes))
    currents = np.zeros((len(coilsets), MAX_COILS))
    n_coils = np.zeros(len(coilsets), int)
    for i, c in enumerate(coilsets):
        xyz = np.stack([np.asarray(c[f"coil_{a}_n"], float) for a in "xyz"], 1)
        k, _, modes = xyz.shape
        pad = (n_modes - modes) // 2
        coeffs[i, :k, :, pad : n_modes - pad] = xyz
        currents[i, :k], n_coils[i] = c["currents"], k
    return coeffs, currents, n_coils


@lru_cache(maxsize=32)
def _compiled(nfp: int, grid: EvalGrid):
    return jax.jit(lambda args: jax.lax.map(lambda a: evaluate(*a, nfp, grid), args))


def evaluate_many(
    r_cos: np.ndarray,
    z_sin: np.ndarray,
    coeffs: np.ndarray,
    currents: np.ndarray,
    n_field_periods: np.ndarray,
    n_coils: np.ndarray,
    grid: EvalGrid = OFFICIAL_GRID,
    block: int | None = None,
    progress: Callable[[str], None] | None = None,
) -> dict[str, np.ndarray]:
    """Metrics of ``n`` coilsets.

    Args:
        r_cos, z_sin: ``[n, 5, 9]`` metres.
        coeffs: ``[n, >=max(n_coils), 3, n_modes]`` metres; currents ``[n, ...]`` amperes.
        n_field_periods, n_coils: ``[n]`` integers.
        block: instances per compiled call (default 4 on CPU, 32 on an accelerator).

    Returns:
        Arrays of length ``n`` for each of :data:`OUTPUTS` (``metrics`` is ``[n, 4]``).
    """
    n = len(r_cos)
    block = block or (4 if jax.default_backend() == "cpu" else 32)
    out = {k: np.full((n, 4) if k == "metrics" else n, np.nan) for k in OUTPUTS}
    shapes = np.stack([n_field_periods, n_coils], 1)
    done, t0, last = 0, time.time(), time.time()
    with jax.enable_x64(True):
        for nfp, k in np.unique(shapes, axis=0):
            idx = np.flatnonzero((shapes == (nfp, k)).all(1))
            run = _compiled(int(nfp), grid)
            for s in range(0, len(idx), block):
                i = idx[s : s + block]
                pad = np.concatenate([i, np.repeat(i[-1:], min(block, len(idx)) - len(i))])
                args = (r_cos[pad], z_sin[pad], coeffs[pad, :k], currents[pad, :k])
                res = jax.device_get(run(tuple(jnp.asarray(a, jnp.float64) for a in args)))
                for name in OUTPUTS:
                    out[name][i] = res[name][: len(i)]
                done += len(i)
                if progress and time.time() - last > 20:
                    last = time.time()
                    progress(f"{done}/{n} instances, {(last - t0) / done:.2f} s each")
    return out
