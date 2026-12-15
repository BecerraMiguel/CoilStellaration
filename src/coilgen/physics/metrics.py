"""The benchmark's four metrics of one coilset (JAX).

Two modes (D-026, D-027):

- :func:`evaluate` reproduces the official evaluator (upstream ``metrics_utils_v2`` with its
  defaults): 401 fixed points per coil (``LinearGrid(N=200)`` has ``2N + 1`` nodes), the field error
  on 81 x 161 points of the half section and the **unsigned** plasma distance on 161 x 161 points
  per field period. Use float64. For parity and reporting only.
- :mod:`coilgen.training.losses` builds the training penalties from the same pieces on coarse,
  randomly shifted grids.

Metric order is ``coilgen.data.METRIC_NAMES``: (d_CC/a, d_CP/a, a kappa_max, eps_max).
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from coilgen.physics import biot_savart, curves, surface
from coilgen.physics.symmetry import image_maps


class EvalGrid(NamedTuple):
    """Resolution of :func:`evaluate`; the defaults are the official evaluator's."""

    coil: int = 401
    surf_theta: int = 81
    surf_phi: int = 161
    plasma_theta: int = 161
    plasma_phi: int = 161


OFFICIAL_GRID = EvalGrid()


def pair_distance2(u: jax.Array, v: jax.Array) -> jax.Array:
    """Squared distances ``[U, V]`` through a matrix product (fast; use float64)."""
    return jnp.maximum((u * u).sum(-1)[:, None] + (v * v).sum(-1)[None] - 2 * u @ v.T, 0.0)


def all_images(points: jax.Array, nfp: int) -> jax.Array:
    """Points of the unique coils ``[K, P, 3]`` under every symmetry: ``[2 N_FP, K, P, 3]``."""
    maps = jnp.asarray(image_maps(nfp)[0], points.dtype)
    return jnp.einsum("jac,kpc->jkpa", maps, points)


def coil_coil_min(points: jax.Array, nfp: int) -> jax.Array:
    """Minimum distance (m) from each unique coil to every other coil of the torus, ``[K]``."""
    k, p, _ = points.shape
    images = all_images(points, nfp).reshape(-1, 3)
    owner = jnp.repeat(jnp.arange(2 * nfp * k), p)

    def one(args):
        i, pts = args
        d2 = jnp.where(owner[None] == i, jnp.inf, pair_distance2(pts, images))
        return jnp.sqrt(d2.min())

    return jax.lax.map(one, (jnp.arange(k), points))


def coil_plasma_min(points: jax.Array, boundary_points: jax.Array) -> jax.Array:
    """Unsigned minimum distance (m) from each unique coil to the boundary points, ``[K]``."""
    return jax.lax.map(lambda p: jnp.sqrt(pair_distance2(p, boundary_points).min()), points)


def normalized_field_error(x, normals, coeffs, currents, nfp: int, n_quad: int, **kw):
    """``|B.n| / |B|`` at surface points ``x [X, 3]``."""
    b = biot_savart.field(x, coeffs, currents, nfp, n_quad, **kw)
    return jnp.abs((b * normals).sum(-1)) / jnp.maximum(jnp.linalg.norm(b, axis=-1), 1e-30)


def field_error_grid(nfp: int, grid: EvalGrid = OFFICIAL_GRID):
    """Nodes of DESC's ``LinearGrid(M, N, NFP, sym=True)``: theta at half spacings in (0, pi)."""
    theta = jnp.pi * (jnp.arange(grid.surf_theta) + 0.5) / grid.surf_theta
    phi = 2 * jnp.pi / nfp * jnp.arange(grid.surf_phi) / grid.surf_phi
    th, ph = jnp.meshgrid(theta, phi, indexing="ij")
    return th.ravel(), ph.ravel()


def evaluate(
    r_cos: jax.Array,
    z_sin: jax.Array,
    coeffs: jax.Array,
    currents: jax.Array,
    nfp: int,
    grid: EvalGrid = OFFICIAL_GRID,
) -> dict[str, jax.Array]:
    """Official-grid metrics of one coilset.

    Args:
        r_cos, z_sin: boundary ``[5, 9]``; coeffs ``[K, 3, 2N + 1]``; currents ``[K]``.

    Returns:
        ``metrics [4]``, ``mean_eps``, ``minor_radius`` and two checks the benchmark does not make:
        ``crosses_plasma`` (a coil point lies inside the plasma) and ``total_length`` (m, unique
        coils).
    """
    a = surface.minor_radius(r_cos, z_sin, nfp)
    t = curves.parameter_grid(grid.coil)
    pts = curves.evaluate(coeffs, t)
    x, normals = surface.points_and_normals(r_cos, z_sin, nfp, *field_error_grid(nfp, grid))
    eps = normalized_field_error(x, normals, coeffs, currents, nfp, grid.coil)
    du = surface.desc_theta_offset(r_cos, z_sin, nfp)
    full = surface.torus_grid(grid.plasma_theta, grid.plasma_phi * nfp, 2 * jnp.pi, du)
    boundary = surface.points(r_cos, z_sin, nfp, *full)
    metrics = jnp.stack(
        [
            coil_coil_min(pts, nfp).min() / a,
            coil_plasma_min(pts, boundary).min() / a,
            curves.curvature(coeffs, t).max() * a,
            eps.max(),
        ]
    )
    return {
        "metrics": metrics,
        "mean_eps": eps.mean(),
        "minor_radius": a,
        "crosses_plasma": surface.inside(r_cos, z_sin, nfp, pts.reshape(-1, 3)).any(),
        "total_length": curves.length(coeffs).sum(),
    }
