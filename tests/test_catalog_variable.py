"""The variable-coil skeletons of the second catalogue: sizes, empty slots and shared inputs."""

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
