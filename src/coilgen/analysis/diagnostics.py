"""Diagnostics of Phase 3 (E1-E5): where a predicted coilset's field error lives, whether field and
geometry can be corrected separately, and how far predictions are from feasibility.

Analysis only: nothing here trains a network or belongs in an inference graph. Use float64.
Coefficients are flattened as ``[K, 3, 15] -> 45 K`` metres; currents enter as relative changes.
"""

from __future__ import annotations

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from coilgen.physics import biot_savart, curves, surface
from coilgen.physics.metrics import all_images, pair_distance2


# ------------------------------------------------------------------------------------------------
# E1: spectra
# ------------------------------------------------------------------------------------------------
@partial(jax.jit, static_argnums=(4, 5, 6, 7))
def field_error_map(r_cos, z_sin, coeffs, currents, nfp, n_theta=64, n_phi=64, n_quad=128):
    """Signed ``B.n / |B|`` on a full field period, ``[n_theta, n_phi]``."""
    angles = surface.torus_grid(n_theta, n_phi, 2 * jnp.pi / nfp)
    x, normals = surface.points_and_normals(r_cos, z_sin, nfp, *angles)
    b = biot_savart.field(x, coeffs, currents, nfp, n_quad)
    f = (b * normals).sum(-1) / jnp.linalg.norm(b, axis=-1)
    return f.reshape(n_theta, n_phi)


def mode_numbers(shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """``(|m|, |n|)`` (n per field period) of every entry of ``np.fft.fft2`` of a map."""
    m = np.abs(np.fft.fftfreq(shape[0], 1 / shape[0])).round().astype(int)
    n = np.abs(np.fft.fftfreq(shape[1], 1 / shape[1])).round().astype(int)
    return np.meshgrid(m, n, indexing="ij")


def mode_energy(f: np.ndarray, size: int = 25) -> np.ndarray:
    """Share of the map's mean square in each ``(|m|, |n|) < size``, shape ``[size, size]``."""
    power = np.abs(np.fft.fft2(f)) ** 2
    m, n = mode_numbers(f.shape)
    out = np.zeros((max(size, m.max() + 1), max(size, n.max() + 1)))
    np.add.at(out, (m, n), power / power.sum())
    return out[:size, :size]


def max_without_modes(f: np.ndarray, k_max: int) -> float:
    """``max |f|`` after removing every mode with ``|m|, |n| <= k_max`` (a perfect corrector)."""
    m, n = mode_numbers(f.shape)
    rest = np.where((m <= k_max) & (n <= k_max), 0, np.fft.fft2(f))
    return float(np.abs(np.fft.ifft2(rest).real).max())


class Offset(NamedTuple):
    points: jax.Array
    e_theta: jax.Array
    e_phi: jax.Array
    regular: jax.Array
    """The offset surface keeps its orientation everywhere (no fold)."""


def offset_surface(r_cos, z_sin, nfp: int, distance, theta, phi) -> Offset:
    """Surface at ``distance`` along the outward normal, with its tangent vectors."""
    out = jnp.where(surface.signed_area(r_cos, z_sin, nfp) > 0, 1.0, -1.0)

    def at(t, p):
        x, n = surface.points_and_normals(r_cos, z_sin, nfp, t[None], p[None])
        return x[0] + out * distance * n[0], n[0]

    def one(t, p):
        (x, n), (e_t, _) = jax.jvp(lambda s: at(s, p), (t,), (1.0,))
        _, (e_p, _) = jax.jvp(lambda s: at(t, s), (p,), (1.0,))
        return x, e_t, e_p, (jnp.cross(e_p, e_t) * n).sum() > 0

    x, e_t, e_p, ok = jax.vmap(one)(theta, phi)
    return Offset(x, e_t, e_p, ok.all())


@partial(jax.jit, static_argnums=(2, 4, 5, 6, 7))
def current_potential_operator(
    r_cos, z_sin, nfp, distance, m_max=6, n_max=6, n_source=48, n_target=24
):
    """Normal field on the boundary of each current-potential mode ``sin(m theta - N_FP n phi)``
    on the surface at ``distance`` (m), in the same Fourier basis.

    Returns:
        ``(matrix [modes out, modes in], total energy per input mode, regular)``; the energies
        include what falls outside the output basis.
    """
    th, ph = surface.torus_grid(n_source, n_source * nfp, 2 * jnp.pi)
    s = offset_surface(r_cos, z_sin, nfp, distance, th, ph)
    tt, tp = surface.torus_grid(n_target, n_target, 2 * jnp.pi / nfp)
    x, normals = surface.points_and_normals(r_cos, z_sin, nfp, tt, tp)
    modes = [(0, n) for n in range(1, n_max + 1)]
    modes += [(m, n) for m in range(1, m_max + 1) for n in range(-n_max, n_max + 1)]
    m, n = jnp.array(modes, dtype=x.dtype).T
    phase = th[:, None] * m - nfp * ph[:, None] * n
    d_theta, d_phi = m * jnp.cos(phase), -nfp * n * jnp.cos(phase)

    def normal_field(args):
        p, nrm = args
        r = p - s.points
        # (K x r) . n = K . (r x n) with K dA = (dPhi/dphi e_theta - dPhi/dtheta e_phi) du dv
        w = jnp.cross(r, nrm) / ((r * r).sum(-1) ** 1.5)[:, None]
        return (w * s.e_theta).sum(-1) @ d_phi - (w * s.e_phi).sum(-1) @ d_theta

    bn = jax.lax.map(normal_field, (x, normals), batch_size=64)
    basis = jnp.sin(tt[:, None] * m - nfp * tp[:, None] * n)
    return 2 * basis.T @ bn / len(tt), 2 * (bn * bn).mean(0), s.regular


# ------------------------------------------------------------------------------------------------
# E2: field and geometry directions
# ------------------------------------------------------------------------------------------------
class Problem(NamedTuple):
    """One instance. ``target`` in metric order, ``a`` the minor radius."""

    r_cos: jax.Array
    z_sin: jax.Array
    target: jax.Array
    a: jax.Array
    x: jax.Array
    normals: jax.Array
    boundary: jax.Array


def make_problem(r_cos, z_sin, target, nfp: int, n_theta=64, n_phi=48) -> Problem:
    """Grids: field error on half a period, plasma distance on the full torus."""
    half = surface.torus_grid(n_theta, n_phi, jnp.pi / nfp, 0.5, 0.5)
    x, normals = surface.points_and_normals(r_cos, z_sin, nfp, *half)
    full = surface.torus_grid(48, 48 * nfp, 2 * jnp.pi)
    a = surface.minor_radius(r_cos, z_sin, nfp)
    boundary = surface.points(r_cos, z_sin, nfp, *full)
    return Problem(r_cos, z_sin, target, a, x, normals, boundary)


def split(u: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Unknowns ``[46 K]`` to coefficients ``[K, 3, 15]`` and relative currents ``[K]``."""
    k = u.shape[0] // 46
    return u[: 45 * k].reshape(k, 3, 15), u[45 * k :]


def field_residual(u, p: Problem, i0, nfp: int, n_quad: int = 64) -> jax.Array:
    """Signed ``B.n / |B|`` over its target at the points of ``p``; ``i0`` scales currents."""
    c, i = split(u)
    b = biot_savart.field(p.x, c, i * i0, nfp, n_quad, chunk=None)
    return (b * p.normals).sum(-1) / jnp.linalg.norm(b, axis=-1) / p.target[3]


def field_jacobian(u, p: Problem, i0, nfp: int, n_quad: int = 64) -> tuple[jax.Array, jax.Array]:
    """:func:`field_residual` and its Jacobian ``[X, 46 K]``; each coil only moves its own field."""
    c, i = split(u)
    k = len(i)

    def coil_field(flat):
        one = flat.reshape(1, 3, 15)
        return biot_savart.field(p.x, one, i0[None], nfp, n_quad, chunk=None)

    def both(flat):
        b, push = jax.linearize(coil_field, flat)
        return b, jax.vmap(push)(jnp.eye(45, dtype=flat.dtype))

    b_k, db_k = jax.lax.map(both, c.reshape(k, 45))  # [K, X, 3], [K, 45, X, 3]
    b = (i[:, None, None] * b_k).sum(0)
    db = jnp.concatenate([(i[:, None, None, None] * db_k).reshape(45 * k, -1, 3), b_k])
    size = jnp.linalg.norm(b, axis=-1)
    bn = (b * p.normals).sum(-1)
    jac = (db * p.normals).sum(-1) / size - bn * (db * b).sum(-1) / size**3
    return bn / size / p.target[3], jac.T / p.target[3]


def geometry_metrics(c: jax.Array, p: Problem, nfp: int, n_points: int = 128) -> jax.Array:
    """``(d_CC, signed d_CP, kappa_max)`` over their targets."""
    cc, cp, kappa = geometry_profiles(c, p, nfp, n_points)
    return jnp.stack([cc.min(), cp.min(), kappa.max()])


def soft_geometry_metrics(c, p: Problem, nfp: int, tau: float = 0.02, n_points: int = 128):
    """:func:`geometry_metrics` with log-sum-exp extrema. Trained coils have many almost tied
    points; the gradient of the exact extremum would follow only one of them."""
    cc, cp, kappa = geometry_profiles(c, p, nfp, n_points)
    top = partial(jax.scipy.special.logsumexp, axis=0)
    return tau * jnp.stack([-top(-cc / tau), -top(-cp / tau), top(kappa / tau)])


def geometry_profiles(c, p: Problem, nfp: int, n_points: int = 128):
    """Per coil point: distance to the nearest other coil, signed distance to the plasma and
    curvature (twice as many points), each over its target."""
    k = c.shape[0]
    pts = curves.evaluate(c, curves.parameter_grid(n_points))
    u = pts.reshape(-1, 3)
    images = all_images(pts, nfp).reshape(-1, 3)
    own = jnp.repeat(jnp.arange(k), n_points)
    other = jnp.repeat(jnp.arange(2 * nfp * k), n_points)
    frozen = jax.lax.stop_gradient
    near = jnp.where(own[:, None] == other, jnp.inf, pair_distance2(frozen(u), frozen(images)))
    d_cc = jnp.linalg.norm(u - images[near.argmin(1)], axis=-1)
    closest = p.boundary[pair_distance2(frozen(u), p.boundary).argmin(1)]
    d_cp = jnp.linalg.norm(u - closest, axis=-1)
    inside = surface.inside(p.r_cos, p.z_sin, nfp, frozen(u), 64)
    d_cp = jnp.where(inside, -d_cp, d_cp)
    kappa = curves.curvature(c, curves.parameter_grid(2 * n_points)).reshape(-1)
    return d_cc / (p.a * p.target[0]), d_cp / (p.a * p.target[1]), kappa * p.a / p.target[2]


def null_space(jac: np.ndarray, cut: float) -> tuple[np.ndarray, int]:
    """Orthonormal basis of the directions whose singular value is below ``cut`` times the largest
    (columns), and the number of directions above it."""
    _, s, vt = np.linalg.svd(np.asarray(jac), full_matrices=True)
    rank = int((s > cut * s[0]).sum())
    return vt[rank:].T, rank


# ------------------------------------------------------------------------------------------------
# E5: ideal correctors
# ------------------------------------------------------------------------------------------------
FIELD_AIM = 0.92
"""The correctors push |B.n|/|B| below this share of its target (coarse grid)."""
GEOMETRY_AIM = (1.03, 1.03, 0.975)
GEOMETRY_WEIGHT = 3.0
SOLVED = 1e-9
"""A sum of squared hinges below this counts as zero."""
MIN_DAMPING = 1e-3
"""Floor of the damping, as a share of the mean squared singular value: it keeps the steps along
weak directions (which barely change the residuals but move the coils far) short."""


def field_hinge(f: jax.Array) -> jax.Array:
    return jnp.sign(f) * jax.nn.relu(jnp.abs(f) - FIELD_AIM)


def geometry_hinge(c, p: Problem, nfp: int) -> jax.Array:
    cc, cp, kappa = geometry_profiles(c, p, nfp)
    lo_cc, lo_cp, hi_k = GEOMETRY_AIM
    parts = [jax.nn.relu(lo_cc - cc), jax.nn.relu(lo_cp - cp), jax.nn.relu(kappa - hi_k)]
    return GEOMETRY_WEIGHT * jnp.concatenate(parts)


@partial(jax.jit, static_argnums=(3,))
def _field_system(u, p, i0, nfp):
    f, jac = field_jacobian(u, p, i0, nfp)
    r = field_hinge(f)
    active = jac * (jnp.abs(f) > FIELD_AIM)[:, None]
    return (r * r).sum(), active.T @ r, active.T @ active


@partial(jax.jit, static_argnums=(2,))
def _geometry_system(u, p, nfp):
    def residual(v):
        return geometry_hinge(split(v)[0], p, nfp)

    r, push = jax.linearize(residual, u)
    jac = jax.vmap(push)(jnp.eye(len(u), dtype=u.dtype))
    return (r * r).sum(), jac @ r, jac @ jac.T


@partial(jax.jit, static_argnums=(3,))
def _field_cost(u, p, i0, nfp):
    return (field_hinge(field_residual(u, p, i0, nfp)) ** 2).sum()


@partial(jax.jit, static_argnums=(2,))
def _geometry_cost(u, p, nfp):
    return (geometry_hinge(split(u)[0], p, nfp) ** 2).sum()


def levenberg(u, system, cost, iterations: int, basis: np.ndarray | None = None, lam=1e-2):
    """Levenberg-Marquardt on ``system(u) -> (cost, J'r, J'J)``, optionally within ``basis``.

    Returns the new ``u``, the iterations used and whether the cost reached zero."""
    for it in range(iterations):
        value, g, h = (np.asarray(x) for x in system(u))
        if value < SOLVED:
            return u, it, True
        if basis is not None:
            g, h = basis.T @ g, basis.T @ h @ basis
        scale = np.trace(h) / len(h)
        for _ in range(6):
            step = -np.linalg.solve(h + lam * scale * np.eye(len(h)), g)
            new = u + (step if basis is None else basis @ step)
            if float(cost(new)) < value:
                u, lam = new, max(lam / 3, MIN_DAMPING)
                break
            lam *= 6
        else:
            return u, it + 1, False
    return u, iterations, float(cost(u)) < SOLVED


def correct(u, p: Problem, i0, nfp: int, mode: str, rounds=4, n_field=3, n_geometry=5, cut=0.01):
    """Ideal correction of one prediction.

    Args:
        mode: ``joint`` (all residuals at once), ``free`` (field, then geometry, alternating) or
            ``null`` (geometry restricted to the null space of the field's Jacobian).

    Returns:
        The unknowns after each round (``joint``: the same number of iterations per round)."""
    u, trail = np.asarray(u), []

    def f_sys(v):
        return _field_system(v, p, i0, nfp)

    def g_sys(v):
        return _geometry_system(v, p, nfp)

    def f_cost(v):
        return _field_cost(v, p, i0, nfp)

    def g_cost(v):
        return _geometry_cost(v, p, nfp)

    def joint_system(v):
        return tuple(a + b for a, b in zip(f_sys(v), g_sys(v), strict=True))

    for _ in range(rounds):
        if mode == "joint":
            total = n_field + n_geometry
            u, _, _ = levenberg(u, joint_system, lambda v: f_cost(v) + g_cost(v), total)
        else:
            u, _, _ = levenberg(u, f_sys, f_cost, n_field)
            basis = None
            if mode == "null":
                _, jac = jax.jit(field_jacobian, static_argnums=3)(u, p, i0, nfp)
                basis, _ = null_space(jac, cut)
            u, _, _ = levenberg(u, g_sys, g_cost, n_geometry, basis)
        trail.append(u)
        if float(f_cost(u)) + float(g_cost(u)) < SOLVED:
            break
    return trail


def rms_displacement(c: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """RMS distance (m) over the curve parameter between coilsets ``[..., K, 3, 15]``."""
    d2 = (np.asarray(c) - np.asarray(reference)) ** 2
    weight = np.full(d2.shape[-1], 0.5)
    weight[d2.shape[-1] // 2] = 1.0
    return np.sqrt((d2 * weight).sum((-1, -2)).mean(-1))


# ------------------------------------------------------------------------------------------------
# E3: conflicts between losses
# ------------------------------------------------------------------------------------------------
def pcgrad(grads: np.ndarray, seed: int = 0) -> np.ndarray:
    """Sum of the task gradients ``[T, P]`` after projecting conflicts away (Yu et al. 2020)."""
    rng = np.random.default_rng(seed)
    out = np.array(grads, float)
    for i in range(len(grads)):
        for j in rng.permutation(len(grads)):
            dot = out[i] @ grads[j]
            if i != j and dot < 0:
                out[i] -= dot / (grads[j] @ grads[j]) * grads[j]
    return out.sum(0)
