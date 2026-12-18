import numpy as np
import pandas as pd
import pytest

from coilgen.eval.sets import EvalSet
from tests.conftest import cpu_has_avx

# the harness needs jaxlib, which needs AVX
collect_ignore = [] if cpu_has_avx() else ["test_harness.py", "test_onnx.py"]


def circles(k: int, radius: float = 0.45, nfp: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """``k`` planar modular coils of order 7 around a torus of major radius 1."""
    c = np.zeros((k, 3, 15))
    phi = np.pi / nfp * (np.arange(k) + 0.5) / k
    c[:, 0, 7], c[:, 1, 7] = np.cos(phi), np.sin(phi)
    c[:, 0, 8], c[:, 1, 8], c[:, 2, 6] = radius * np.cos(phi), radius * np.sin(phi), radius
    return c, np.full(k, 3e5)


@pytest.fixture
def toy_set() -> EvalSet:
    """Six instances on two axisymmetric tori (minor radii 0.2 and 0.25), 5 or 4 coils."""
    n = 6
    boundary = np.array(["A", "A", "A", "B", "B", "B"])
    r_cos, z_sin = np.zeros((n, 5, 9)), np.zeros((n, 5, 9))
    a = np.where(boundary == "A", 0.2, 0.25)
    r_cos[:, 0, 4], r_cos[:, 1, 4], z_sin[:, 1, 4] = 1.0, a, a
    ids = [f"r{i}" for i in range(n)]
    rows = pd.DataFrame({"requirements_id": ids, "constellaration_boundary_id": boundary})
    return EvalSet(
        name="toy",
        track="variable_shape",
        rows=rows,
        r_cos=r_cos,
        z_sin=z_sin,
        targets=np.tile([0.3, 0.8, 5.0, 0.5], (n, 1)),
        nfp=np.full(n, 3),
        n_coils=np.array([5, 5, 4, 5, 5, 4]),
        stratum=np.array(["tight", "medium", "loose"] * 2, dtype=object),
        boundary_id=boundary.astype(object),
        weights=np.ones(n),
    )


@pytest.fixture
def toy_predictions(toy_set):
    coeffs, currents = np.zeros((6, 8, 3, 15)), np.zeros((6, 8))
    for i, k in enumerate(toy_set.n_coils):
        coeffs[i, :k], currents[i, :k] = circles(k)
    return coeffs, currents, toy_set.n_coils.copy()
