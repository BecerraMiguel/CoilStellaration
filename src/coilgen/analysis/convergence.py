"""How much of each metric a mesh misses (Phase 4, criteria in ``docs/reports/04_criterios.md``).

``truth`` finds the four extremes on a fine start grid and then zooms in around the best
candidates, so its error does not depend on where the points fall. ``ladders`` changes one
resolution at a time with the others fine. Everything works on one design padded to 8 coils (see
:func:`pad`), so a jitted function serves every number of coils. Lengths in metres, distances and
curvature returned in minor radii, as the benchmark does.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from coilgen.physics import curves, surface
from coilgen.physics.metrics import all_images, normalized_field_error, pair_distance2

SLOTS = 8
SECTORS = 8
QUADRATURE = (32, 48, 64, 96, 128, 192, 256, 401)
CURVATURE = (32, 64, 128, 256, 512)
SPACING = (32, 48, 64, 96, 128, 192, 256)
CLEARANCE = (32, 48, 64, 128, 256)
SURFACE = (0.5, 0.75, 1.0, 1.5, 2.0)
"""Refinement of the two surface grids, in each direction, over the recipe's."""


class Start(NamedTuple):
    """Start grid of :func:`truth`, before the zoom."""

    curvature: int = 1024
    spacing: int = 192
    clearance: int = 128
    plasma: int = 64  # theta; half as many per half period
    field: int = 64  # theta; as many over half a period
    quadrature: int = 512


START = Start()


class Design(NamedTuple):
    """One coilset on its plasma; ``real`` marks the slots with a coil."""

    r_cos: jax.Array
    z_sin: jax.Array
    coeffs: jax.Array
    currents: jax.Array
    real: jax.Array


def pad(coeffs: np.ndarray, currents: np.ndarray, n_coils: int):
    """Coils ``[>=K, 3, 15]`` in 8 slots. Empty slots hold a point far away, off every symmetry
    axis, without current: it changes no minimum, no maximum and no field."""
    c, i = np.zeros((SLOTS, 3, coeffs.shape[-1])), np.zeros(SLOTS)
    c[:n_coils], i[:n_coils] = coeffs[:n_coils], currents[:n_coils]
    far = np.arange(n_coils, SLOTS)
    c[far, :, coeffs.shape[-1] // 2] = (far[:, None] + 1) * np.array([100.0, 37.0, 11.0])
    return c, i, np.arange(SLOTS) < n_coils


def zoom(f, start, width, points: int = 9, rounds: int = 18):
    """Minimum of ``f(p [D])`` near ``start`` by a grid of ``points ** D`` around the best point so
    far. The window halves only when that point is not on its edge: two coils that run side by side
    make a long narrow valley, and a window that always shrinks stops before its bottom."""
    axes = jnp.meshgrid(*[jnp.linspace(-1, 1, points)] * len(start), indexing="ij")
    nodes = jnp.stack([x.ravel() for x in axes], -1)
    edge = (jnp.abs(nodes) == 1).any(-1)

    def step(carry, _):
        p, w = carry
        trial = p + w * nodes
        value = jax.vmap(f)(trial)
        best = jnp.argmin(value)
        return (trial[best], jnp.where(edge[best], w, w / 2)), value[best]

    init = start, jnp.broadcast_to(width, start.shape)
    return jax.lax.scan(step, init, None, rounds)[1].min()


def _curve_point(c, t):
    return curves.evaluate(c, t[None])[0]


def close_pairs(d: Design, nfp: int, n: int, keep: int = 24):
    """Coefficients of the two coils of the ``keep`` closest (coil, image of a coil) pairs, judged
    with ``n`` points per coil."""
    images = _image_coeffs(d.coeffs, nfp)
    t = curves.parameter_grid(n)
    p, q = curves.evaluate(d.coeffs, t), curves.evaluate(images, t)

    def one(k):
        d2 = pair_distance2(p[k], q.reshape(-1, 3)).reshape(n, -1, n).min((0, 2))
        return jnp.where(jnp.arange(len(images)) == k, jnp.inf, d2)

    order = jnp.argsort(jax.lax.map(one, jnp.arange(SLOTS)).ravel())[:keep]
    return d.coeffs[order // len(images)], images[order % len(images)]


def sector_minima(d2: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Best node of a distance table ``[P, Q]`` in each of ``SECTORS`` stretches of its first
    axis: two stretches of the same coils can be almost equally close."""
    p, q = d2.shape
    size = p // SECTORS
    best = d2.reshape(SECTORS, size * q).argmin(1)
    return best // q + jnp.arange(SECTORS) * size, best % q


def _image_coeffs(coeffs, nfp):
    """Coefficients of every image; the first ``SLOTS`` are the coils themselves."""
    return all_images(coeffs.transpose(0, 2, 1), nfp).reshape(-1, coeffs.shape[-1], 3).mT


def truth(d: Design, nfp: int, start: Start = START) -> dict[str, jax.Array]:
    """``metrics [4]`` without mesh error (float64), and whether a coil enters the plasma. The
    plasma distance is unsigned, as in the benchmark."""
    a = surface.minor_radius(d.r_cos, d.z_sin, nfp)

    t = curves.parameter_grid(start.curvature)
    peak = t[jnp.argmax(curves.curvature(d.coeffs, t), 1)]
    kappa = jax.vmap(
        lambda c, t0: -zoom(lambda p: -curves.curvature(c, p)[0], t0[None], 2 * jnp.pi / len(t))
    )(d.coeffs, peak)

    ts = curves.parameter_grid(start.spacing)

    def spacing(args):
        c, e = args

        def f(p):
            return ((_curve_point(c, p[0]) - _curve_point(e, p[1])) ** 2).sum()

        i, j = sector_minima(pair_distance2(curves.evaluate(c, ts), curves.evaluate(e, ts)))
        starts = jnp.stack([ts[i], ts[j]], -1)
        return jax.vmap(lambda p: zoom(f, p, 2 * jnp.pi / start.spacing))(starts).min()

    d_cc = jax.lax.map(spacing, close_pairs(d, nfp, start.spacing))

    grid = (start.plasma, start.plasma * nfp, 2 * jnp.pi)
    th, ph = surface.torus_grid(*grid)
    wall = surface.points(d.r_cos, d.z_sin, nfp, th, ph)
    t = curves.parameter_grid(start.clearance)
    pts = curves.evaluate(d.coeffs, t)

    def clearance(args):
        c, p = args
        width = 2 * jnp.pi / jnp.array([len(t), start.plasma, start.plasma * nfp])

        def f(q):
            x = surface.points(d.r_cos, d.z_sin, nfp, q[1:2], q[2:3])[0]
            return ((_curve_point(c, q[0]) - x) ** 2).sum()

        i, j = sector_minima(pair_distance2(p, wall))
        starts = jnp.stack([t[i], th[j], ph[j]], -1)
        return jax.vmap(lambda q: zoom(f, q, width, 7))(starts).min()

    d_cp = jax.lax.map(clearance, (d.coeffs, pts))

    n = start.field
    th, ph = surface.torus_grid(n, n, jnp.pi / nfp, 0.5, 0.5)
    rough = field_error(d, nfp, th, ph, 256, 0.0).reshape(n, n)
    wrap = jnp.pad(jnp.pad(rough, ((1, 1), (0, 0)), mode="wrap"), ((0, 0), (1, 1)))
    around = jnp.stack(
        [jnp.roll(wrap, (i, j), (0, 1)) for i in (-1, 0, 1) for j in (-1, 0, 1) if i or j]
    )
    top = jnp.where(wrap >= around.max(0), wrap, -1.0)[1:-1, 1:-1].ravel()
    best = jnp.argsort(-top)[:6]
    eps = _zoom_field(d, nfp, th[best], ph[best], n, start.quadrature)
    return {
        "metrics": jnp.stack(
            [jnp.sqrt(d_cc.min()) / a, jnp.sqrt(d_cp.min()) / a, kappa.max() * a, eps]
        ),
        "crosses": surface.inside(d.r_cos, d.z_sin, nfp, pts.reshape(-1, 3)).any(),
    }


def field_error(d: Design, nfp: int, theta, phi, n_quad: int, t_offset=0.0, single: bool = True):
    """``|B.n| / |B|`` at paired angles, in float32 unless ``single`` is off."""
    x, normals = surface.points_and_normals(d.r_cos, d.z_sin, nfp, theta, phi)
    args = x, normals, d.coeffs, d.currents
    if single:
        args = tuple(v.astype(jnp.float32) for v in args)
    return normalized_field_error(*args, nfp, n_quad, t_offset=t_offset, chunk=256)


def _zoom_field(d, nfp, theta, phi, n, n_quad, points: int = 7, rounds: int = 9):
    """Largest field error near several starts at once (float64), as :func:`zoom`."""
    axis = jnp.linspace(-1, 1, points)
    nodes = jnp.stack([v.ravel() for v in jnp.meshgrid(axis, axis)], -1)
    edge = (jnp.abs(nodes) == 1).any(-1)
    each = jnp.arange(len(theta))

    def step(carry, _):
        p, w = carry
        trial = p[:, None] + w[:, None] * nodes
        flat = trial.reshape(-1, 2)
        f = field_error(d, nfp, flat[:, 0], flat[:, 1], n_quad, single=False)
        f = f.reshape(len(p), -1)
        best = f.argmax(1)
        return (trial[each, best], jnp.where(edge[best, None], w, w / 2)), f.max()

    width = jnp.broadcast_to(jnp.array([2 * jnp.pi / n, jnp.pi / nfp / n]), (len(theta), 2))
    return jax.lax.scan(step, (jnp.stack([theta, phi], -1), width), None, rounds)[1].max()


def ladders(d: Design, nfp: int, key: jax.Array, shifts: int = 20) -> dict[str, jax.Array]:
    """Every metric against the resolution, one knob at a time.

    Returns, in minor radii or as a plain ratio:
        ``quadrature [n]`` field error at 32 x 32 points for each number of source points, and
        ``quadrature_ref`` with 512; ``surface [n]`` for each surface grid, one shift each, 256
        source points; ``curvature``, ``spacing_together``, ``spacing_apart`` ``[n, shifts]``;
        ``clearance [n, 4]`` against the coil points with a fine plasma, ``plasma [n, 4]`` the
        other way round.
    """
    a = surface.minor_radius(d.r_cos, d.z_sin, nfp)
    keys = jax.random.split(key, 6)
    out = {}

    u = jax.random.uniform(keys[0], (3,))
    at = surface.torus_grid(32, 32, jnp.pi / nfp, u[0], u[1])
    out["quadrature"] = jnp.stack([field_error(d, nfp, *at, n, u[2]).max() for n in QUADRATURE])
    out["quadrature_ref"] = field_error(d, nfp, *at, 512, u[2]).max()

    u = jax.random.uniform(keys[1], (len(SURFACE), 2))
    n_coils = d.real.sum()
    values = []
    for f, (du, dv) in zip(SURFACE, u, strict=True):
        n_phi = jnp.round(3.2 * f * n_coils)
        most = round(3.2 * f * SLOTS)
        theta = 2 * jnp.pi * (jnp.arange(round(32 * f)) + du) / round(32 * f)
        phi = jnp.pi / nfp * (jnp.arange(most) % n_phi + dv) / n_phi  # repeats a few points
        th, ph = jnp.meshgrid(theta, phi, indexing="ij")
        values.append(field_error(d, nfp, th.ravel(), ph.ravel(), 256).max())
    out["surface"] = jnp.stack(values)

    u = jax.random.uniform(keys[2], (len(CURVATURE), shifts))
    out["curvature"] = a * jnp.stack(
        [
            jax.vmap(lambda s, n=n: curves.curvature(d.coeffs, curves.parameter_grid(n, s)).max())(
                v
            )
            for n, v in zip(CURVATURE, u, strict=True)
        ]
    )

    ci, cj = close_pairs(d, nfp, 96)
    u = jax.random.uniform(keys[3], (len(SPACING), shifts, 2))

    def spacing(n, s, r):
        p = curves.evaluate(ci, curves.parameter_grid(n, s))
        q = curves.evaluate(cj, curves.parameter_grid(n, r))
        return jnp.sqrt(jax.vmap(pair_distance2)(p, q).min()) / a

    def over(n, v, apart):
        return jax.lax.map(lambda x: spacing(n, x[0], x[1] if apart else x[0]), v)

    out["spacing_together"] = jnp.stack(
        [over(n, v, False) for n, v in zip(SPACING, u, strict=True)]
    )
    out["spacing_apart"] = jnp.stack([over(n, v, True) for n, v in zip(SPACING, u, strict=True)])

    def clearance(n, theta, phi, s):
        p = curves.evaluate(d.coeffs, curves.parameter_grid(n, s[0])).reshape(-1, 3)
        grid = surface.torus_grid(theta, phi * 2 * nfp, 2 * jnp.pi, s[1], s[2])
        return jnp.sqrt(pair_distance2(p, surface.points(d.r_cos, d.z_sin, nfp, *grid)).min()) / a

    u = jax.random.uniform(keys[4], (len(CLEARANCE), 4, 3))
    out["clearance"] = jnp.stack(
        [
            jax.lax.map(lambda s, n=n: clearance(n, 64, 32, s), v)
            for n, v in zip(CLEARANCE, u, strict=True)
        ]
    )
    u = jax.random.uniform(keys[5], (len(SURFACE), 4, 3))
    out["plasma"] = jnp.stack(
        [
            jax.lax.map(lambda s, f=f: clearance(256, round(32 * f), round(16 * f), s), v)
            for f, v in zip(SURFACE, u, strict=True)
        ]
    )
    return out


def optimism(seen: np.ndarray, real: np.ndarray, metric: int) -> np.ndarray:
    """Error of a mesh in % of the real value; positive = the design looks better than it is
    (longer distances, less curvature or field error), the dangerous side."""
    return 100 * (seen / real - 1) * (1 if metric < 2 else -1)
