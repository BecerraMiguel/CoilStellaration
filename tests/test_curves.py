import numpy as np
import pytest

from coilgen.analysis import curves
from tests.conftest import requires_avx

N = 7
M = 2 * N + 1


def circle(r0=1.0, r=0.3, phi=0.2):
    """Planar circle in the plane of toroidal angle phi (DESC layout, order 7)."""
    c = np.zeros((3, M))
    c[0, N], c[1, N] = r0 * np.cos(phi), r0 * np.sin(phi)
    c[0, N + 1], c[1, N + 1] = r * np.cos(phi), r * np.sin(phi)  # cos(s) -> e_R
    c[2, N - 1] = r  # sin(s) -> z
    return c


def random_coil(rng):
    c = circle()
    c += rng.normal(0, 0.01, c.shape) * (1.3 ** -np.abs(np.arange(-N, N + 1)))
    return c


def test_circle_geometry():
    c = circle(r=0.3)
    s = curves.default_s(64)
    p = curves.evaluate(c, s)
    centre = np.array([np.cos(0.2), np.sin(0.2), 0.0])
    np.testing.assert_allclose(np.linalg.norm(p - centre, axis=-1), 0.3, atol=1e-12)
    np.testing.assert_allclose(curves.curvature(c, 64), 1 / 0.3, rtol=1e-10)
    area = curves.vector_area(c)
    assert np.linalg.norm(area) == pytest.approx(np.pi * 0.09)
    np.testing.assert_allclose(curves.centroid(c), centre)
    assert curves.origin_poloidal_angle(c) == pytest.approx(0.0)


def test_derivative_basis_matches_finite_differences():
    rng = np.random.default_rng(1)
    c = random_coil(rng)
    s = curves.default_s(50)
    h = 1e-6
    fd = (curves.evaluate(c, s + h) - curves.evaluate(c, s - h)) / (2 * h)
    np.testing.assert_allclose(curves.evaluate(c, s, 1), fd, atol=1e-7)


def test_gauge_transforms_preserve_the_curve():
    rng = np.random.default_rng(2)
    c = random_coil(rng)
    s = curves.default_s(400)
    base = curves.evaluate(c, s)
    shifted = curves.shift_origin(c, 0.7)
    np.testing.assert_allclose(curves.evaluate(shifted, s), curves.evaluate(c, s + 0.7), atol=1e-12)
    rev = curves.reverse(c)
    np.testing.assert_allclose(curves.evaluate(rev, s), curves.evaluate(c, -s), atol=1e-12)
    assert curves.orientation(rev) == -curves.orientation(c)
    for other in (shifted, rev):
        assert curves.chamfer_distance(base, curves.evaluate(other, s)) < 5e-3


def test_mode_energy_parseval():
    rng = np.random.default_rng(3)
    c = random_coil(rng)
    s = curves.default_s(256)
    p = curves.evaluate(c, s) - curves.centroid(c)
    e = curves.mode_energy(c)
    assert np.mean(np.sum(p**2, axis=-1)) == pytest.approx(0.5 * e[1:].sum(), rel=1e-10)


def test_canonicalize_orders_and_orients():
    coils = np.stack([circle(phi=p) for p in (0.5, 0.1, 0.3)])
    coils[1] = curves.reverse(coils[1])
    cur = np.array([1.0, -1.0, 1.0])
    c, j = curves.canonicalize(coils, cur, 3)
    assert np.all(np.diff(curves.centroid_toroidal_angle(c)) > 0)
    assert len(set(curves.orientation(c).tolist())) == 1
    assert np.all(j == j[0])


@requires_avx
def test_stellarator_images_match_desc():
    from desc.coils import CoilSet, FourierXYZCoil

    rng = np.random.default_rng(4)
    nfp = 3
    coils = np.stack([random_coil(rng) for _ in range(2)])
    cs = CoilSet(
        *[FourierXYZCoil(X_n=c[0], Y_n=c[1], Z_n=c[2], current=1.0) for c in coils],
        NFP=nfp,
        sym=True,
        check_intersection=False,
    )
    desc_pts = np.asarray(cs._compute_position(grid=32))  # first period: 2 coils + 2 images
    images = curves.stellarator_symmetric_images(coils, nfp)
    dense = curves.evaluate(images, curves.default_s(20_000))
    # every DESC image point must lie on our image curve (DESC's grid differs from ours)
    for k in range(2):
        d = np.linalg.norm(desc_pts[2 + k][:, None] - dense[k][None], axis=-1).min(axis=1)
        assert d.max() < 2e-4  # ~ the 20k-point sampling resolution (curve length ~2 m)
