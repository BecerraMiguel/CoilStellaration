"""Plasma boundary from ``r_cos``/``z_sin`` (JAX), ConStellaration convention.

``R = sum r_cos[m, n] cos(m theta - N_FP n phi)``, ``Z = sum z_sin[m, n] sin(m theta - N_FP n phi)``
with arrays ``[n_pol, n_tor]``, ``m = 0..n_pol-1``, ``n = -(n_tor-1)/2..(n_tor-1)/2``; metres.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np


def _modes(shape: tuple[int, int], nfp: int) -> tuple[np.ndarray, np.ndarray]:
    m, n = np.meshgrid(np.arange(shape[0]), np.arange(shape[1]) - shape[1] // 2, indexing="ij")
    return m.ravel().astype(float), (n.ravel() * nfp).astype(float)


def _rz(r_cos, z_sin, nfp, theta, phi):
    """R, Z and their theta/phi derivatives at paired angles ``[X]``."""
    m, n = _modes(r_cos.shape, nfp)
    rc, zs = r_cos.reshape(-1), z_sin.reshape(-1)
    ang = (theta[:, None] * m - phi[:, None] * n).astype(rc.dtype)
    c, s = jnp.cos(ang), jnp.sin(ang)
    return (c @ rc, s @ zs), (-s @ (rc * m), c @ (zs * m)), (s @ (rc * n), -c @ (zs * n))


def points(r_cos, z_sin, nfp: int, theta: jax.Array, phi: jax.Array) -> jax.Array:
    """Cartesian points at paired angles, shape ``[X, 3]``."""
    (r, z), _, _ = _rz(r_cos, z_sin, nfp, theta, phi)
    return jnp.stack([r * jnp.cos(phi), r * jnp.sin(phi), z], axis=-1).astype(r_cos.dtype)


def points_and_normals(r_cos, z_sin, nfp: int, theta: jax.Array, phi: jax.Array):
    """Cartesian points and unit normals at paired angles, ``[X, 3]`` each."""
    (r, z), (rt, zt), (rp, zp) = _rz(r_cos, z_sin, nfp, theta, phi)
    cp, sp = jnp.cos(phi), jnp.sin(phi)
    x = jnp.stack([r * cp, r * sp, z], -1)
    e_theta = jnp.stack([rt * cp, rt * sp, zt], -1)
    e_phi = jnp.stack([rp * cp - r * sp, rp * sp + r * cp, zp], -1)
    nrm = jnp.cross(e_phi, e_theta)
    nrm = nrm / jnp.linalg.norm(nrm, axis=-1, keepdims=True)
    return x.astype(r_cos.dtype), nrm.astype(r_cos.dtype)


def signed_area(r_cos, z_sin, nfp: int, n_theta: int = 33, n_phi: int = 33) -> jax.Array:
    """Mean cross-section area (m^2), positive if theta runs counterclockwise in (R, Z).

    The area is the contour integral of ``R dZ`` at constant phi; the trapezoidal rule is exact for
    the boundary's few modes. DESC averages 33 toroidal sections (``QuadratureGrid(N=16)``).
    """
    theta = 2 * jnp.pi * jnp.arange(n_theta) / n_theta
    phi = 2 * jnp.pi / nfp * jnp.arange(n_phi) / n_phi
    th, ph = (g.ravel() for g in jnp.meshgrid(theta, phi, indexing="ij"))
    (r, _), (_, zt), _ = _rz(r_cos, z_sin, nfp, th, ph)
    return 2 * jnp.pi * (r * zt).mean()


def minor_radius(r_cos, z_sin, nfp: int) -> jax.Array:
    """Average minor radius ``sqrt(mean cross-section area / pi)`` (DESC's ``a``), metres."""
    return jnp.sqrt(jnp.abs(signed_area(r_cos, z_sin, nfp)) / jnp.pi)


def desc_theta_offset(r_cos, z_sin, nfp: int) -> jax.Array:
    """Offset, in spacings, of DESC's full theta grid seen in our theta (odd number of nodes).

    DESC wants a fixed orientation of theta. The dataset's equilibria use ``theta_DESC = -theta``
    when our theta is counterclockwise and ``theta + pi`` when it is clockwise; with an odd number
    of nodes the latter moves the grid by half a spacing. It only matters for the unsigned plasma
    distance: the field-error grid is symmetric under both maps.
    """
    return jnp.where(signed_area(r_cos, z_sin, nfp) > 0, 0.0, 0.5)


def torus_grid(n_theta: int, n_phi: int, span: float, du=0.0, dv=0.0):
    """Paired angles of an ``n_theta x n_phi`` grid on ``[0, 2 pi) x [0, span)``, moved by
    ``du``/``dv`` spacings."""
    theta = 2 * jnp.pi * (jnp.arange(n_theta) + du) / n_theta
    phi = span * (jnp.arange(n_phi) + dv) / n_phi
    th, ph = jnp.meshgrid(theta, phi, indexing="ij")
    return th.ravel(), ph.ravel()


def inside(r_cos, z_sin, nfp: int, x: jax.Array, n_theta: int = 128) -> jax.Array:
    """Whether each point ``x [P, 3]`` is inside the plasma, by the winding number of the boundary's
    section at the point's own toroidal angle."""
    phi = jnp.arctan2(x[:, 1], x[:, 0])
    rho = jnp.hypot(x[:, 0], x[:, 1])
    theta = 2 * jnp.pi * jnp.arange(n_theta) / n_theta
    # cos(m theta - n phi) split into products: memory [P, n_theta], not [P, n_theta, modes]
    n = (jnp.arange(r_cos.shape[1]) - r_cos.shape[1] // 2) * nfp
    cos_n, sin_n = jnp.cos(phi[:, None] * n), jnp.sin(phi[:, None] * n)
    mt = jnp.arange(r_cos.shape[0])[:, None] * theta
    cos_m, sin_m = jnp.cos(mt), jnp.sin(mt)
    r = (cos_n @ r_cos.T) @ cos_m + (sin_n @ r_cos.T) @ sin_m
    z = (cos_n @ z_sin.T) @ sin_m - (sin_n @ z_sin.T) @ cos_m
    ang = jnp.arctan2(z - x[:, 2:3], r - rho[:, None])
    step = jnp.diff(ang, axis=1, append=ang[:, :1])
    step = (step + jnp.pi) % (2 * jnp.pi) - jnp.pi
    return jnp.abs(step.sum(1)) > jnp.pi
