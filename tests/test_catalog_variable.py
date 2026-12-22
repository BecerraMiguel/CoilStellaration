"""The variable-coil skeletons of the second catalogue: sizes, empty slots and shared inputs."""

import jax.numpy as jnp
import numpy as np
import pytest

from coilgen.models import catalog
from coilgen.models import catalog_variable as cv

OUR_BEST = 7_340_774
MACHINES = ((3, 5), (2, 8), (5, 4))


@pytest.mark.parametrize("name", [n for n in cv.ARCHITECTURES if n != "fno_biot_savart"])
def test_architecture_fills_the_real_slots_only(name):
    for nfp, nc in MACHINES:
        report = cv.run(name, cv.batch_of(2, nfp, nc))
        coils = np.asarray(cv.per_coil(report.output))
        assert report.output.shape == (2, 368)
        assert np.isfinite(coils).all()
        assert np.abs(coils[:, nc:]).max(initial=0) == 0
        assert np.abs(coils[:, :nc]).max() > 0
        assert report.parameters == pytest.approx(OUR_BEST, rel=0.05)


def test_hybrid_runs_for_another_machine():
    report = cv.run("fno_biot_savart", cv.batch_of(2, nfp=4, n_coils=6))
    coils = np.asarray(cv.per_coil(report.output))
    assert np.isfinite(coils).all() and np.abs(coils[:, 6:]).max() == 0
    assert report.parameters == pytest.approx(OUR_BEST, rel=0.05)


def test_geometry_maps_agree_with_the_fixed_version():
    fixed = np.asarray(catalog.boundary_geometry(catalog.batch_of(2)))
    variable = np.asarray(cv.boundary_geometry(cv.batch_of(2, nfp=3, n_coils=5)))
    np.testing.assert_allclose(variable, fixed, atol=1e-5)


def test_one_machine_per_batch():
    b = cv.batch_of(2)
    with pytest.raises(AssertionError):
        cv.shape_of(b._replace(n_coils=np.array([5, 6])))


@pytest.mark.parametrize("name", [n for n in cv.ARCHITECTURES if n != "fno_biot_savart"])
def test_empty_slots_never_reach_the_real_coils(name, monkeypatch):
    """Changing the learned vectors and the noise of the empty slots leaves the real coils equal."""
    nfp, nc = 4, 5
    b = cv.batch_of(2, nfp, nc)
    empty = ~np.asarray(cv.real_numbers(b))
    draw = cv.raw_noise

    def run(shift: float):
        def noise(net, shape):
            z = draw(net, shape)
            return z + shift * empty if shape[-1] == cv.N_OUT else z

        monkeypatch.setattr(cv, "raw_noise", noise)
        net = cv.Net()
        cv.ARCHITECTURES[name](net, b)  # creates the parameters
        if "slots" in net.params:
            net.params["slots"] = net.params["slots"].at[nc:].add(shift)
        net.rng = np.random.default_rng(1)
        return np.asarray(cv.per_coil(cv.ARCHITECTURES[name](net, b)))[:, :nc]

    np.testing.assert_allclose(run(0.0), run(3.0), atol=1e-5)
    assert jnp.isfinite(run(3.0)).all()
