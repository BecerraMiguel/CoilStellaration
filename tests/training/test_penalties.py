"""Physics penalties: hand-written gradients, symmetry of the pair sums, D-026 and D-027."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from coilgen.physics import curves
from coilgen.physics.metrics import all_images
from coilgen.training.losses import Offsets, penalties
from tests.physics.test_physics import NFP, modular_coils, torus_boundary

TARGET = np.array([1.0, 1.6, 0.3, 0.01])  # every constraint of the toy coils is violated


@pytest.fixture(autouse=True)
def _x64():
    with jax.enable_x64(True):
        yield


def brute_geometry(coeffs, target, margins=(1.04, 1.03, 0.985)):
    """The distance and curvature penalties from explicit tensors (no custom gradient)."""
    from coilgen.physics import surface

    r_cos, z_sin = torus_boundary()
    a = 0.2
    pts = curves.evaluate(coeffs, curves.parameter_grid(64))
    k = len(coeffs)
    images = all_images(pts, NFP)

    def hinge(u, v, need, margin, skip=None):
        d = jnp.sqrt(((u[:, None] - v[None]) ** 2).sum(-1) + (0 if skip is None else skip * 1e6))
        return (jax.nn.relu(margin - d / need) ** 2).sum()

    cc = 0.0
    for i in range(k):
        for j in range(2 * NFP):
            for m in range(k):
                if (j, m) != (0, i):
                    cc += hinge(pts[i], images[j, m], a * target[0], margins[0])
    grid = surface.torus_grid(32, 16 * 2 * NFP, 2 * jnp.pi)
    cp = hinge(
        pts.reshape(-1, 3), surface.points(r_cos, z_sin, NFP, *grid), a * target[1], margins[1]
    )
    kappa = curves.curvature(coeffs, curves.parameter_grid(128)) * a / target[2]
    return cc + cp + (jax.nn.relu(kappa - margins[2]) ** 2).sum()


def test_geometry_value_and_gradient_match_brute_force():
    c, i = modular_coils(wiggle=0.01)
    b = torus_boundary()

    def ours(c):
        return penalties(*b, TARGET, c, i, NFP, Offsets())[1]

    value, grad = jax.value_and_grad(ours)(c)
    brute, brute_grad = jax.value_and_grad(brute_geometry)(c, TARGET)
    assert value > 1
    np.testing.assert_allclose(value, brute, rtol=1e-10)
    np.testing.assert_allclose(grad, brute_grad, rtol=1e-7, atol=1e-7 * np.abs(grad).max())


@pytest.mark.parametrize("signed", [False, True])
def test_gradients_match_finite_differences(signed):
    c, i = modular_coils(radius=0.19 if signed else 0.45, wiggle=0.003)
    b = torus_boundary()
    direction = jnp.asarray(np.random.default_rng(2).normal(size=c.shape))

    def f(s):
        offsets = Offsets(0.3, 0.6, 0.2)
        field, geometry, _ = penalties(
            *b, TARGET, c + s * direction, i, NFP, offsets, signed=signed
        )
        return jnp.log(field) + jnp.log(geometry)

    h = 1e-7
    np.testing.assert_allclose(jax.grad(f)(0.0), (f(h) - f(-h)) / (2 * h), rtol=1e-4)


def test_signed_distance_sees_coils_inside_the_plasma():
    """D-027: with a degenerate target the unsigned penalty lets a coil sit inside the plasma."""
    c, i = modular_coils(radius=0.1)  # circles of radius 0.1 inside a plasma of radius 0.2
    target = np.array([1.0, 0.02, 0.3, 0.01])
    _, unsigned, got = penalties(*torus_boundary(), target, c, i, NFP, Offsets())
    _, signed, got_signed = penalties(*torus_boundary(), target, c, i, NFP, Offsets(), signed=True)
    assert got[1] > 1 and got_signed[1] < 0
    assert signed > unsigned + 100
    grown = penalties(
        *torus_boundary(),
        target,
        1.05 * c
        - 0.05 * c.at[:, :, 7].set(0) * 0
        - 0.05 * jnp.zeros_like(c).at[:, :, 7].set(c[:, :, 7]),
        i,
        NFP,
        Offsets(),
        signed=True,
    )[1]
    assert grown < signed  # larger circles are closer to leaving the plasma


def test_coil_offset_moves_the_sampled_points():
    c, i = modular_coils(wiggle=0.0005)
    a = penalties(*torus_boundary(), TARGET, c, i, NFP, Offsets(coil=0.0))[2]
    b = penalties(*torus_boundary(), TARGET, c, i, NFP, Offsets(coil=0.5))[2]
    assert not np.allclose(a[2], b[2], rtol=1e-6)
    np.testing.assert_allclose(a[:3], b[:3], rtol=0.05)


def test_float32_is_accurate_enough():
    c, i = modular_coils(wiggle=0.01)
    args = (*torus_boundary(), TARGET, c, i)
    exact = penalties(*args, NFP, Offsets())
    single = penalties(*(x.astype(jnp.float32) for x in args), NFP, Offsets())
    for s, e in zip(single, exact, strict=True):
        np.testing.assert_allclose(s, e, rtol=1e-4)
