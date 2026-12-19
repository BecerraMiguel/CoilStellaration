"""The architecture skeletons of the Phase 3 catalogue: sizes, outputs and shared input maps."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from coilgen.models import catalog, networks
from coilgen.physics import surface

BATCH = catalog.batch_of(2)
OUR_BEST = networks.ModelConfig(kind="direct", hidden=768, layers=6)


@pytest.fixture(scope="module")
def our_parameters():
    shape = jax.eval_shape(lambda: networks.init(jax.random.key(0), OUR_BEST, 85))
    return networks.n_parameters(shape)


@pytest.mark.parametrize("name", catalog.ARCHITECTURES)
def test_architecture_maps_the_same_input_to_230_numbers(name, our_parameters):
    report = catalog.run(name, BATCH)
    assert report.output.shape == (2, 230)
    assert np.isfinite(report.output).all()
    assert abs(report.output[0] - report.output[1]).max() > 0
    assert report.parameters == pytest.approx(our_parameters, rel=0.05)


def test_res_mlp_is_our_network(our_parameters):
    assert catalog.run("res_mlp", BATCH).parameters == our_parameters


def test_boundary_geometry_matches_the_physics_package():
    maps = np.asarray(catalog.boundary_geometry(BATCH, points=32, modes=16)[1])
    phi = 2 * jnp.pi / catalog.NFP
    angles = surface.torus_grid(32, 32, phi)
    x, normal = surface.points_and_normals(BATCH.r_cos[1], BATCH.z_sin[1], catalog.NFP, *angles)
    x, normal = (np.asarray(a).reshape(32, 32, 3) for a in (x, normal))
    angle = np.arctan2(x[..., 1], x[..., 0])
    radial = np.stack([np.cos(angle), np.sin(angle), 0 * angle], -1)
    toroidal = np.stack([-np.sin(angle), np.cos(angle), 0 * angle], -1)
    expected = np.stack(
        [(normal * radial).sum(-1), (normal * toroidal).sum(-1), normal[..., 2]], -1
    )
    np.testing.assert_allclose(maps[..., 0], np.hypot(x[..., 0], x[..., 1]), atol=1e-5)
    np.testing.assert_allclose(maps[..., 1], x[..., 2], atol=1e-5)
    sign = np.sign((maps[..., 2:5] * expected).sum())
    np.testing.assert_allclose(sign * maps[..., 2:5], expected, atol=2e-3)
