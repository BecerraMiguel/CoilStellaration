"""The mesh study of Phase 4 against designs whose extremes are known exactly."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from coilgen.analysis import convergence as cg
from tests.physics.test_physics import NFP, modular_coils, torus_boundary


def design(wiggle=0.0):
    c, i = modular_coils(wiggle=wiggle)
    c, i, real = cg.pad(np.asarray(c), np.asarray(i), len(i))
    return cg.Design(*torus_boundary(), jnp.asarray(c), jnp.asarray(i), jnp.asarray(real))


@pytest.fixture(scope="module")
def measure():
    return jax.jit(partial(cg.truth, nfp=NFP)), jax.jit(partial(cg.ladders, nfp=NFP, shifts=4))


def test_truth_of_circles_around_a_circular_torus(measure):
    """Circles of radius 0.45 around the axis of a torus with R = 1 and a = 0.2."""
    got = measure[0](design())
    half = np.pi / NFP / 5 / 2  # half the angle between neighbours
    expected = [2 * 0.55 * np.sin(half) / 0.2, 0.25 / 0.2, 0.2 / 0.45]
    np.testing.assert_allclose(got["metrics"][:3], expected, rtol=1e-7)
    assert not got["crosses"]


def test_no_mesh_finds_a_closer_or_sharper_point_than_the_truth(measure):
    d = design(wiggle=0.01)
    real = np.asarray(measure[0](d)["metrics"])
    seen = measure[1](d, key=jax.random.key(0))
    for name, metric in [
        ("spacing_together", 0),
        ("spacing_apart", 0),
        ("clearance", 1),
        ("plasma", 1),
        ("curvature", 2),
        ("surface", 3),
    ]:
        error = cg.optimism(np.asarray(seen[name]), real[metric], metric)
        assert error.min() > -1e-3, name
        assert np.abs(error[-1]).min() < 1.0, name  # and the finest mesh gets close


def test_zoom_follows_a_long_narrow_valley():
    """The bottom lies ten windows away from the start, along the diagonal."""

    def valley(p):
        return (p[0] - p[1]) ** 2 + 1e-3 * (p[0] + p[1] - 2.0) ** 2

    assert cg.zoom(valley, jnp.zeros(2), 0.1, rounds=40) < 1e-12


def test_every_stretch_gives_a_start():
    d2 = jnp.asarray(np.random.default_rng(0).uniform(size=(32, 5)))
    i, j = cg.sector_minima(d2)
    np.testing.assert_array_equal(d2[i, j], d2.reshape(8, -1).min(1))
