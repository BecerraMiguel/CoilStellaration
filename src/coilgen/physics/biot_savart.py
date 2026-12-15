"""Vacuum field of a filamentary coilset: Biot-Savart with the trapezoidal rule in ``t``."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from coilgen.physics import curves
from coilgen.physics.symmetry import image_maps

MU0_OVER_4PI = 1e-7


def field(
    x: jax.Array,
    coeffs: jax.Array,
    currents: jax.Array,
    nfp: int,
    n_quad: int = 401,
    t_offset: jax.Array | float = 0.0,
    chunk: int | None = 512,
) -> jax.Array:
    """Field in tesla of the full coilset at ``x [X, 3]``, shape ``[X, 3]``.

    Args:
        coeffs: unique coils ``[K, 3, 2N + 1]`` in metres; currents ``[K]`` in amperes.
        n_quad: quadrature points per coil.
        chunk: evaluation points handled at once (``None`` = all, for small training grids).
    """
    t = curves.parameter_grid(n_quad, t_offset)
    src = curves.evaluate(coeffs, t).reshape(-1, 3)
    dl = (currents[:, None, None] * curves.evaluate(coeffs, t, 1)).reshape(-1, 3)
    dl = dl * (2 * jnp.pi / n_quad * MU0_OVER_4PI)
    # sum_q dl_q x (x - s_q) / |x - s_q|^3 = (sum_q dl_q / d^3) x x - sum_q (dl_q x s_q) / d^3
    sources = jnp.concatenate([dl, jnp.cross(dl, src)], axis=1)
    src2 = (src * src).sum(-1)
    maps, signs = (jnp.asarray(a, x.dtype) for a in image_maps(nfp))

    @jax.checkpoint
    def one_image(points, m, sign):
        # field of image m = m @ (field of the unique coils at m^T x): all maps are rotations
        q = points @ m
        if x.dtype == jnp.float64:  # fastest on a CPU; cancellation is harmless in float64
            d2 = (q * q).sum(-1)[:, None] + src2[None] - 2 * q @ src.T
        else:
            d2 = sum((q[:, None, i] - src[None, :, i]) ** 2 for i in range(3))
        d2 = jnp.maximum(d2, 1e-12)
        sums = (1.0 / (d2 * jnp.sqrt(d2))) @ sources
        return sign * (jnp.cross(sums[:, :3], q) - sums[:, 3:]) @ m.T

    def total(points):
        def step(acc, image):
            return acc + one_image(points, *image), None

        return jax.lax.scan(step, jnp.zeros_like(points), (maps, signs))[0]

    n = x.shape[0]
    if chunk is None or n <= chunk:
        return total(x)
    head = n // chunk * chunk
    out = jax.lax.map(total, x[:head].reshape(-1, chunk, 3)).reshape(-1, 3)
    return out if head == n else jnp.concatenate([out, total(x[head:])])
