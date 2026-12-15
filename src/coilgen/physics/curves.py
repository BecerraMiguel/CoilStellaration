"""Filamentary coils as Fourier curves (JAX).

A coil is ``r(t) = sum_k c[:, k] phi_k(t)`` with DESC's ``FourierXYZCoil`` layout
``[sin N t .. sin t, 1, cos t .. cos N t]``. Coefficients have shape ``[..., 3, 2N + 1]`` (metres).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np


def parameter_grid(n_points: int, offset: jax.Array | float = 0.0) -> jax.Array:
    """``n_points`` equispaced parameters in ``[0, 2 pi)``, moved by ``offset`` grid spacings."""
    return 2 * jnp.pi * (jnp.arange(n_points) + offset) / n_points


def fourier_basis(t: jax.Array, n_modes: int, derivative: int = 0) -> jax.Array:
    """``derivative``-th derivative of the basis at ``t``, shape ``[len(t), n_modes]``."""
    order = (n_modes - 1) // 2
    n = np.arange(-order, order + 1)
    k = np.abs(n)
    phase = t[:, None] * k + derivative * np.pi / 2
    basis = jnp.where(n >= 0, jnp.cos(phase), jnp.sin(phase)) * k.astype(float) ** derivative
    return basis if derivative == 0 else jnp.where(n == 0, 0.0, basis)


def evaluate(coeffs: jax.Array, t: jax.Array, derivative: int = 0) -> jax.Array:
    """Positions (or derivatives with respect to ``t``), shape ``[..., len(t), 3]``."""
    basis = fourier_basis(t, coeffs.shape[-1], derivative).astype(coeffs.dtype)
    return jnp.einsum("...cm,tm->...tc", coeffs, basis)


def curvature(coeffs: jax.Array, t: jax.Array) -> jax.Array:
    """Curvature ``|r' x r''| / |r'|^3`` in 1/m, shape ``[..., len(t)]``."""
    d1, d2 = evaluate(coeffs, t, 1), evaluate(coeffs, t, 2)
    speed2 = jnp.maximum((d1 * d1).sum(-1), 1e-24)
    cross = jnp.cross(d1, d2)
    # double-where: finite gradient where the curve is straight
    c2 = (cross * cross).sum(-1)
    norm = jnp.where(c2 > 0, jnp.sqrt(jnp.where(c2 > 0, c2, 1.0)), 0.0)
    return norm / speed2**1.5


def length(coeffs: jax.Array, n_points: int = 256) -> jax.Array:
    """Curve length in metres (trapezoidal rule, spectrally accurate), shape ``[...]``."""
    d1 = evaluate(coeffs, parameter_grid(n_points), 1)
    return jnp.linalg.norm(d1, axis=-1).mean(-1) * 2 * jnp.pi
