"""Analytic cases, symmetries and gradients of ``coilgen.physics``.

Parity with the official evaluator is measured by ``scripts/fase2/physics_parity.py``.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from coilgen.analysis import curves as np_curves
from coilgen.analysis import scoring
from coilgen.physics import EvalGrid, biot_savart, curves, evaluate, metrics, score, surface
from coilgen.physics.symmetry import image_maps

NFP = 3
SMALL = EvalGrid(coil=65, surf_theta=9, surf_phi=17, plasma_theta=33, plasma_phi=17)


def circle(center, e1, e2, radius):
    """Fourier coefficients (order 7) of a circle ``center + radius (cos t e1 + sin t e2)``."""
    c = np.zeros((3, 15))
    c[:, 7], c[:, 8], c[:, 6] = center, radius * np.array(e1), radius * np.array(e2)
    return c


def torus_boundary(a=0.2, sign=1.0):
    r_cos, z_sin = np.zeros((5, 9)), np.zeros((5, 9))
    r_cos[0, 4], r_cos[1, 4], z_sin[1, 4] = 1.0, a, sign * a
    return jnp.asarray(r_cos), jnp.asarray(z_sin)


def modular_coils(k=5, radius=0.45, wiggle=0.0, seed=0):
    phi = np.pi / NFP * (np.arange(k) + 0.5) / k
    c = np.stack(
        [
            circle([np.cos(p), np.sin(p), 0], [np.cos(p), np.sin(p), 0], [0, 0, 1], radius)
            for p in phi
        ]
    )
    c += wiggle * np.random.default_rng(seed).normal(size=c.shape)
    return jnp.asarray(c), jnp.full(k, 3e5)


def test_field_on_the_axis_of_one_loop():
    # N_FP = 1: the second image is the same loop at z = 0 with the opposite current and the
    # opposite orientation, so the field is twice that of one loop.
    c = jnp.asarray(circle([0, 0, 0], [1, 0, 0], [0, 1, 0], 0.7))[None]
    z = jnp.array([0.0, 0.3, 1.1])
    x = jnp.stack([0 * z, 0 * z, z], -1)
    b = biot_savart.field(x, c, jnp.array([1e5]), 1, 64)
    expected = 4e-7 * np.pi * 1e5 * 0.7**2 / (2 * (0.7**2 + z**2) ** 1.5)
    np.testing.assert_allclose(b[:, 2], 2 * expected, rtol=1e-12)
    np.testing.assert_allclose(b[:, :2], 0.0, atol=1e-15)


def test_field_of_two_coaxial_loops():
    """Unique coils of different size, place and current, plus the image of each at -z: every loop
    must add with its own position and sign (Phase 4)."""
    loops = [(0.7, 0.4, 1e5), (0.45, 1.1, -3e4)]  # radius, height, current
    c = jnp.asarray(np.stack([circle([0, 0, h], [1, 0, 0], [0, 1, 0], r) for r, h, _ in loops]))
    z = jnp.array([-0.9, 0.0, 0.3, 1.1, 2.0])
    x = jnp.stack([0 * z, 0 * z, z], -1)
    b = biot_savart.field(x, c, jnp.array([i for *_, i in loops]), 1, 64)
    expected = sum(
        4e-7 * np.pi * i * r**2 / (2 * (r**2 + (z - s * h) ** 2) ** 1.5)
        for r, h, i in loops
        for s in (1, -1)
    )
    np.testing.assert_allclose(b[:, 2], expected, rtol=1e-12)
    np.testing.assert_allclose(b[:, :2], 0.0, atol=1e-15)


def test_chunked_field_is_the_same():
    c, i = modular_coils(wiggle=0.01)
    x = surface.points(*torus_boundary(), NFP, *surface.torus_grid(10, 7, 2.0))
    full = biot_savart.field(x, c, i, NFP, 64, chunk=None)
    np.testing.assert_allclose(biot_savart.field(x, c, i, NFP, 64, chunk=32), full, rtol=1e-12)


def test_toroidal_field_is_tangent_to_an_axisymmetric_torus():
    c, i = modular_coils(k=12)
    out = evaluate(*torus_boundary(), c, i, NFP, SMALL)
    assert out["metrics"][3] < 2e-2
    np.testing.assert_allclose(out["minor_radius"], 0.2, rtol=1e-12)
    np.testing.assert_allclose(out["metrics"][2], 0.2 / 0.45, rtol=1e-12)
    np.testing.assert_allclose(out["metrics"][1], 0.25 / 0.2, rtol=1e-3)
    np.testing.assert_allclose(out["total_length"], 12 * 2 * np.pi * 0.45, rtol=1e-12)
    assert not out["crosses_plasma"]


def test_images_match_the_numpy_desc_tested_ones():
    c, i = modular_coils(wiggle=0.02)
    maps, signs = image_maps(NFP)
    ours = np.einsum("jac,kcm->jkam", maps, c).reshape(-1, 3, 15)
    partners = np_curves.stellarator_symmetric_images(np.asarray(c), NFP)
    for partner in partners:
        assert np.abs(ours - partner).max((1, 2)).min() < 1e-13
    assert signs.tolist() == [1.0, -1.0] * NFP


def test_inside_and_crossing():
    r_cos, z_sin = torus_boundary()
    x = jnp.array([[1.0, 0, 0], [0, 1.19, 0], [1.21, 0, 0], [1.0, 0, 0.21], [0.0, 0, 0]])
    assert surface.inside(r_cos, z_sin, NFP, x).tolist() == [True, True, False, False, False]
    c, i = modular_coils(radius=0.1)  # circles inside the plasma
    assert evaluate(r_cos, z_sin, c, i, NFP, SMALL)["crosses_plasma"]


def test_desc_theta_offset_depends_on_orientation():
    assert surface.desc_theta_offset(*torus_boundary(sign=1.0), NFP) == 0.0
    assert surface.desc_theta_offset(*torus_boundary(sign=-1.0), NFP) == 0.5
    np.testing.assert_allclose(surface.minor_radius(*torus_boundary(sign=-1.0), NFP), 0.2)


def test_evaluator_symmetries():
    c, i = modular_coils(wiggle=0.01)
    b = torus_boundary()
    ref = evaluate(*b, c, i, NFP, SMALL)["metrics"]
    perm = jnp.array([3, 1, 0, 4, 2])
    reversed_c = jnp.asarray(np_curves.reverse(np.asarray(c)))
    for c2, i2 in ((c[perm], i[perm]), (c, 2 * i), (reversed_c, -i)):
        np.testing.assert_allclose(evaluate(*b, c2, i2, NFP, SMALL)["metrics"], ref, rtol=1e-11)


@pytest.mark.parametrize("which", range(4))
def test_gradients_match_finite_differences(which):
    c, i = modular_coils(wiggle=0.01)
    b = torus_boundary()
    direction = jnp.asarray(np.random.default_rng(1).normal(size=c.shape))

    def f(s):
        return evaluate(*b, c + s * direction, i, NFP, SMALL)["metrics"][which]

    h = 1e-6
    numeric = (f(h) - f(-h)) / (2 * h)
    np.testing.assert_allclose(jax.grad(f)(0.0), numeric, rtol=1e-5)


def test_curvature_gradient_is_finite_for_a_degenerate_coil():
    g = jax.grad(lambda c: curves.curvature(c, curves.parameter_grid(16)).max())(jnp.zeros((3, 15)))
    assert jnp.isfinite(g).all()


def test_coil_coil_ignores_only_the_coil_itself():
    c, _ = modular_coils(k=2)
    pts = curves.evaluate(c, curves.parameter_grid(65))
    d = metrics.coil_coil_min(pts, NFP)
    images = metrics.all_images(pts, NFP).reshape(-1, 65, 3)
    for k in range(2):
        others = np.delete(np.asarray(images), k, 0).reshape(-1, 3)
        brute = np.linalg.norm(np.asarray(pts[k])[:, None] - others[None], axis=-1).min()
        np.testing.assert_allclose(d[k], brute, rtol=1e-10)


def test_score_equals_numpy_score():
    rng = np.random.default_rng(0)
    t = np.abs(rng.normal(size=(200, 4))) + 1e-3
    g = t * (1 + 0.2 * rng.normal(size=t.shape))
    g[0, 2], g[1, 3] = np.nan, np.inf
    ref = scoring.instance_scores(g, t)
    v = score.violations(jnp.asarray(g), jnp.asarray(t))
    np.testing.assert_allclose(v, ref["violations"])
    np.testing.assert_allclose(score.score(v), ref["score"], atol=1e-15)
    assert (np.asarray(score.strict(v)) == ref["strict"]).all()
