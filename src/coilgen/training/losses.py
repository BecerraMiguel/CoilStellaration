"""Training losses: the paper's supervised loss and the physics penalties of a public recipe.

The physics loss re-implements in JAX the recipe of ``phanerozoic/coilstellaration-direct``
(``train.py``/``physics.py`` at commit 44c12b3, MIT licence), with two optional changes of ours:
random coil sampling origins (D-026) and a signed plasma distance (D-027). Phase 4 adds, all of
them off by default so the recipe keeps its numbers: a sampling origin of its own for the second
coil of each pair, finer grids, weights that do not depend on the grid, and a guard against coils
that collapse or carry almost no current (``docs/reports/04_fase4_informe.md``).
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
    """Training resolution; the defaults are the recipe's.

    ``theta`` x ``phi_per_coil * K`` points of half a field period for the field error;
    ``plasma_theta`` x ``plasma_phi_per_image`` points per half period for the plasma distance.
    Points per coil: ``coil`` for Biot-Savart, ``curvature``, ``spacing`` for the coil-coil and
    ``clearance`` for the coil-plasma distance (0 = as many as ``coil``).
    """

    theta: int = 32
    phi_per_coil: float = 3.2
    coil: int = 64
    curvature: int = 128
    plasma_theta: int = 32
    plasma_phi_per_image: int = 16
    spacing: int = 0
    clearance: int = 0


DEFAULT_GRID = PenaltyGrid()
RECIPE_FIELD_POINTS = 32 * 16
"""Field points of the recipe, which only trains N_C = 5."""
GUARD = (0.15, 0.8)
"""Phase 4 floors of :func:`coil_strength`: current and length. Every reference coilset that passes
the checks of D-039 and D-040 stays above them (``scripts/fase4/guard.py``)."""


class MeshWeights(NamedTuple):
    """Factors of the four sums over points: field, coil-coil, coil-plasma, curvature."""

    field: float
    spacing: float
    clearance: float
    curvature: float


def mesh_weights(grid: PenaltyGrid, n_field: int) -> MeshWeights:
    """Factors that make each sum independent of its number of points (Phase 4).

    Every penalty is a sum over points, so a finer grid would raise its weight in the loss. The
    factors are 1 for the recipe's grid with five coils. ``n_field``: points of the field grid.
    """
    d = DEFAULT_GRID
    spacing, clearance = grid.spacing or grid.coil, grid.clearance or grid.coil
    plasma = grid.plasma_theta * grid.plasma_phi_per_image
    return MeshWeights(
        field=RECIPE_FIELD_POINTS / n_field,
        spacing=(d.coil / spacing) ** 2,
        clearance=d.coil / clearance * d.plasma_theta * d.plasma_phi_per_image / plasma,
        curvature=d.curvature / grid.curvature,
    )


def coil_strength(coeffs, currents, minor_radius, n_points: int = 64):
    """What the guard watches, per coil ``[K]``: |current| over the coilset's mean |current|, and
    length over the perimeter ``2 pi a`` of the plasma. Finite gradients for a collapsed coil."""
    size = jnp.abs(currents)
    d1 = curves.evaluate(coeffs, curves.parameter_grid(n_points), 1)
    speed = jnp.sqrt(jnp.maximum((d1 * d1).sum(-1), 1e-24))
    return size / jnp.maximum(size.mean(), 1e-30), speed.mean(-1) / minor_radius


class Offsets(NamedTuple):
    """Shifts of the sampling grids, in grid spacings."""

    theta: jax.Array | float = 0.0
    phi: jax.Array | float = 0.0
    coil: jax.Array | float = 0.0
    partner: jax.Array | float | None = None
    """Shift of the second coil of each pair in the coil-coil distance. ``None`` moves both coils
    together: their relative position on the grid never changes, so a close approach that falls
    between points stays hidden for ever (Phase 4)."""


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
    even_mesh: bool = False,
    floors: tuple[float, float] = (0.0, 0.0),
):
    """Hinged penalties of one coilset.

    Args:
        even_mesh: multiply every sum by its :func:`mesh_weights`.
        floors: least current (share of the mean) and length (share of ``2 pi a``) of a coil,
            see :func:`coil_strength`; below them the geometry term grows. 0 = no guard.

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

    n_cc, n_cp = grid.spacing or grid.coil, grid.clearance or grid.coil
    pts = curves.evaluate(coeffs, curves.parameter_grid(n_cc, offsets.coil))
    u = pts.reshape(-1, 3)
    coil = jnp.repeat(jnp.arange(k), n_cc)
    other = jnp.repeat(jnp.arange(images * k), n_cc)
    outside = jnp.zeros(len(u), bool)
    ends = pts
    if offsets.partner is not None:
        ends = curves.evaluate(coeffs, curves.parameter_grid(n_cc, offsets.partner))
    v = jax.lax.stop_gradient(all_images(ends, nfp).reshape(-1, 3))
    l_cc, d_cc = pair_hinge(u, v, a * target[0], margins[0], coil[:, None] == other[None], outside)
    # The images form a group, so the sum is symmetric in its two ends: the gradient through the
    # second end equals the one through the first (on average over the shifts, if the two ends
    # have their own).
    l_cc = 2 * l_cc - jax.lax.stop_gradient(l_cc)

    full = surface.torus_grid(
        grid.plasma_theta,
        grid.plasma_phi_per_image * images,
        2 * jnp.pi,
        offsets.theta,
        offsets.phi,
    )
    boundary = surface.points(r_cos, z_sin, nfp, *full)
    if n_cp != n_cc:
        u = curves.evaluate(coeffs, curves.parameter_grid(n_cp, offsets.coil)).reshape(-1, 3)
    inside = jnp.zeros(len(u), bool)
    if signed:
        inside = surface.inside(r_cos, z_sin, nfp, jax.lax.stop_gradient(u), 64)
    l_cp, d_cp = pair_hinge(u, boundary, a * target[1], margins[1], None, inside)

    t = curves.parameter_grid(grid.curvature, offsets.coil)
    kappa = curves.curvature(coeffs, t) * a / target[2]
    l_k = (jax.nn.relu(kappa - margins[2]) ** 2).sum()
    if even_mesh:
        w = mesh_weights(grid, grid.theta * n_phi)
        field, l_cc, l_cp, l_k = (x * y for x, y in zip((field, l_cc, l_cp, l_k), w, strict=True))
    geometry = l_cc + l_cp + l_k
    if any(floors):
        for size, floor in zip(coil_strength(coeffs, currents, a), floors, strict=True):
            if floor:
                geometry = geometry + (jax.nn.relu(1 - size / floor) ** 2).sum()
    achieved = jnp.stack([d_cc / (a * target[0]), d_cp / (a * target[1]), kappa.max(), f.max()])
    return field, geometry, achieved
