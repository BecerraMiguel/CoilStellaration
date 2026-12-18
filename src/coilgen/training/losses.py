"""Training losses: the paper's supervised loss and the physics penalties of a public recipe.

The physics loss re-implements in JAX the recipe of ``phanerozoic/coilstellaration-direct``
(``train.py``/``physics.py`` at commit 44c12b3, MIT licence), with two optional changes of ours:
random coil sampling origins (D-026) and a signed plasma distance (D-027).
"""

from __future__ import annotations

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp

from coilgen.physics import biot_savart, curves, surface
from coilgen.physics.metrics import all_images


# ------------------------------------------------------------------------------------------------
# Supervised loss of the paper
# ------------------------------------------------------------------------------------------------
def supervised_loss(coeffs, currents, ref_coeffs, ref_currents, mask, i_std, weight) -> jax.Array:
    """Upstream ``train._coilset_loss``: squared error over every coefficient and current of the
    real coil slots; each of x, y, z is divided by its standard deviation over the batch, currents
    by the training set's robust scale. ``weight [B]`` multiplies whole rows (all ones = upstream).
    """
    m = mask[:, :, None, None].astype(coeffs.dtype)  # [B, K, 1, 1]
    n = jnp.maximum(m.sum() * coeffs.shape[-1], 1.0)
    mean = (ref_coeffs * m).sum((0, 1, 3)) / n
    var = (((ref_coeffs - mean[:, None]) ** 2) * m).sum((0, 1, 3)) / n
    err = (coeffs - ref_coeffs) ** 2 / jnp.where(var > 1e-8, var, 1.0)[:, None] * m
    err_i = ((currents - ref_currents) / i_std) ** 2 * mask
    total = (err.sum((1, 2, 3)) + err_i.sum(1)) * weight
    entries = mask.sum(1) * (3 * coeffs.shape[-1] + 1) * weight
    return total.sum() / entries.sum()


# ------------------------------------------------------------------------------------------------
# Physics penalties
# ------------------------------------------------------------------------------------------------
@partial(jax.custom_vjp, nondiff_argnums=(3,))
def pair_hinge(u, v, scale, margin, skip, inside):
    """``sum relu(margin - s d(u_i, v_j) / scale)^2`` over pairs, and the least signed distance.

    Args:
        u: points ``[U, 3]`` that carry the gradient; v: fixed points ``[V, 3]``.
        skip: bool ``[U, V]`` or ``None``: pairs left out.
        inside: bool ``[U]``: points whose distance counts as negative (s = -1). For those only the
            nearest ``v`` is penalised, so the gradient points straight out of the plasma.

    The gradient with respect to ``u`` is written by hand so no residual of the pair sums is kept.
    """
    return _pair_hinge(u, v, scale, margin, skip, inside)[0]


def _pair_hinge(u, v, scale, margin, skip, inside):
    d2 = sum((u[:, None, i] - v[None, :, i]) ** 2 for i in range(3))
    if skip is not None:
        d2 = jnp.where(skip, 1e6, d2)
    reach = (margin * scale) ** 2
    d = jnp.sqrt(jnp.maximum(d2, 1e-24))
    h = jnp.where(d2 < reach, margin - d / scale, 0.0)
    h = jnp.where(inside[:, None], 0.0, h)
    nearest = d2.argmin(1)
    d_min = jnp.take_along_axis(d, nearest[:, None], 1)[:, 0]
    h_in = jnp.where(inside, margin + d_min / scale, 0.0)
    loss = (h * h).sum() + (h_in * h_in).sum()
    signed_min = jnp.where(inside, -d_min, d_min).min()
    # d loss / d u = sum_j c_ij (u_i - v_j)
    c = -2.0 * h / (scale * d)
    grad = u * c.sum(1)[:, None] - c @ v
    grad = grad + (2.0 * h_in / (scale * d_min))[:, None] * (u - v[nearest])
    return (loss, signed_min), grad


def _hinge_fwd(u, v, scale, margin, skip, inside):
    out, grad = _pair_hinge(u, v, scale, margin, skip, inside)
    return out, (grad, v, scale)


def _hinge_bwd(margin, residual, g):
    grad, v, scale = residual
    return grad * g[0], jnp.zeros_like(v), jnp.zeros_like(scale), None, None


pair_hinge.defvjp(_hinge_fwd, _hinge_bwd)


class PenaltyGrid(NamedTuple):
    """The recipe's training resolution."""

    theta: int = 32
    phi_per_coil: float = 3.2
    coil: int = 64
    curvature: int = 128
    plasma_theta: int = 32
    plasma_phi_per_image: int = 16


DEFAULT_GRID = PenaltyGrid()


class Offsets(NamedTuple):
    """Shifts of the sampling grids, in grid spacings."""

    theta: jax.Array | float = 0.0
    phi: jax.Array | float = 0.0
    coil: jax.Array | float = 0.0


def penalties(
    r_cos,
    z_sin,
    target,
    coeffs,
    currents,
    nfp: int,
    offsets: Offsets,
    theta: float = 0.85,
    margins: tuple[float, float, float] = (1.04, 1.03, 0.985),
    signed: bool = False,
    grid: PenaltyGrid = DEFAULT_GRID,
):
    """Hinged penalties of one coilset.

    Returns:
        ``(field, geometry, achieved over target [4])``; each penalty is a sum of squared relative
        excesses over grid points (field), point pairs (distances) and coil points (curvature).
    """
    k, images = coeffs.shape[0], 2 * nfp
    a = jax.lax.stop_gradient(surface.minor_radius(r_cos, z_sin, nfp))
    n_phi = round(grid.phi_per_coil * k)
    angles = surface.torus_grid(grid.theta, n_phi, jnp.pi / nfp, offsets.theta, offsets.phi)
    x, normals = surface.points_and_normals(r_cos, z_sin, nfp, *angles)
    b = biot_savart.field(x, coeffs, currents, nfp, grid.coil, offsets.coil, chunk=None)
    eps = jnp.abs((b * normals).sum(-1)) / jnp.maximum(jnp.linalg.norm(b, axis=-1), 1e-30)
    f = eps / target[3]
    field = (jax.nn.relu(f - theta) ** 2).sum()

    pts = curves.evaluate(coeffs, curves.parameter_grid(grid.coil, offsets.coil))
    u = pts.reshape(-1, 3)
    coil = jnp.repeat(jnp.arange(k), grid.coil)
    other = jnp.repeat(jnp.arange(images * k), grid.coil)
    outside = jnp.zeros(len(u), bool)
    v = jax.lax.stop_gradient(all_images(pts, nfp).reshape(-1, 3))
    l_cc, d_cc = pair_hinge(u, v, a * target[0], margins[0], coil[:, None] == other[None], outside)
    # The images form a group, so the sum is symmetric in its two ends: the gradient through the
    # second end equals the one through the first.
    l_cc = 2 * l_cc - jax.lax.stop_gradient(l_cc)

    full = surface.torus_grid(
        grid.plasma_theta,
        grid.plasma_phi_per_image * images,
        2 * jnp.pi,
        offsets.theta,
        offsets.phi,
    )
    boundary = surface.points(r_cos, z_sin, nfp, *full)
    inside = outside
    if signed:
        inside = surface.inside(r_cos, z_sin, nfp, jax.lax.stop_gradient(u), 64)
    l_cp, d_cp = pair_hinge(u, boundary, a * target[1], margins[1], None, inside)

    t = curves.parameter_grid(grid.curvature, offsets.coil)
    kappa = curves.curvature(coeffs, t) * a / target[2]
    l_k = (jax.nn.relu(kappa - margins[2]) ** 2).sum()
    achieved = jnp.stack([d_cc / (a * target[0]), d_cp / (a * target[1]), kappa.max(), f.max()])
    return field, l_cc + l_cp + l_k, achieved
