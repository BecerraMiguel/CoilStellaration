"""LAMINA skeletons: exact reading of the sheet, symmetry, exact error maps, sizes and gradients."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from coilgen.models import catalog_variable as cv
from coilgen.models import lamina
from coilgen.physics import curves, surface

OUR_BEST = 7_340_774
MACHINES = ((3, 5), (2, 8), (5, 4))


@pytest.fixture(autouse=True)
def _x32():
    """Networks train in float32; importing DESC in an earlier test turns float64 on."""
    with jax.enable_x64(False):
        yield


def random_sheet(n: int, seed: int = 0) -> lamina.Sheet:
    rng = np.random.default_rng(seed)
    decay = 0.1 / (1 + lamina.SHEET_M**2 + lamina.SHEET_N**2)[None, :, None]
    even, odd = (jnp.asarray(rng.normal(size=(n, 128, c)) * decay, jnp.float32) for c in (1, 2))
    even = even.at[:, 0].add(1.0)
    return lamina.Sheet(even, odd, jnp.asarray(1 + 0.1 * rng.normal(size=(n, 9)), jnp.float32))


@pytest.mark.parametrize("name", lamina.ARCHITECTURES)
def test_twin_fills_the_real_slots_only(name):
    for nfp, nc in MACHINES:
        report = lamina.run(name, cv.batch_of(2, nfp, nc))
        coils = np.asarray(cv.per_coil(report.output))
        assert np.isfinite(coils).all()
        assert np.abs(coils[:, nc:]).max(initial=0) == 0
        assert np.abs(coils[:, :nc]).max() > 0
        assert report.parameters == pytest.approx(OUR_BEST, rel=0.05)


def test_pure_twin_mixes_machines_in_a_batch():
    apart = [cv.batch_of(1, *machine) for machine in MACHINES]
    together = cv.Batch(*(jnp.concatenate(x) for x in zip(*apart, strict=True)))
    net = lamina.Net()
    mixed = lamina.lamina_pure(net, together)
    alone = jnp.concatenate([lamina.lamina_pure(net, b) for b in apart])
    np.testing.assert_allclose(mixed, alone, atol=2e-5)


@pytest.mark.parametrize("nc", [4, 5, 6, 7, 8])
def test_any_coilset_is_a_sheet(nc):
    """The sheet's modes reproduce any N_C coils (no loss of expressiveness)."""
    b = cv.batch_of(1, 3, nc)

    def read(vector):
        even, odd = vector[:128, None], vector[128:].reshape(128, 2)
        sheet = lamina.Sheet(even[None], odd[None], jnp.zeros((1, 9)))
        return lamina.read_coils(sheet, b)[0][0, :nc].ravel()

    matrix = np.asarray(jax.jacobian(read)(jnp.zeros(384)))
    assert matrix.shape == (45 * nc, 384)
    assert np.linalg.matrix_rank(matrix, tol=1e-4) == 45 * nc


def test_transforms_are_inverse_and_agree_on_any_grid():
    rng = np.random.default_rng(0)
    theta, zeta = (g.ravel() for g in np.meshgrid(lamina._ANGLE, lamina._ANGLE, indexing="ij"))
    for waves in (lamina.COS, lamina.SIN, lamina.SHEET_COS, lamina.SHEET_SIN):
        c = rng.normal(size=(2, len(waves.m), 3)).astype(np.float32)
        if waves.odd:
            c[:, 0] = 0  # sin(0) is not a wave
        x = lamina.synthesise(jnp.asarray(c), waves)
        phase = np.outer(theta, waves.m) - np.outer(zeta, waves.n)
        exact = np.einsum("bkc,xk->bxc", c, np.sin(phase) if waves.odd else np.cos(phase))
        np.testing.assert_allclose(x.reshape(2, -1, 3), exact, atol=1e-4)
        np.testing.assert_allclose(lamina.analyse(x, waves), c, atol=1e-5)
        flat = x.reshape(2, -1, 3)
        np.testing.assert_allclose(lamina.project(flat, waves, theta, zeta), c, atol=1e-5)


def test_sheet_is_stellarator_symmetric():
    """The cut at -s is the image (x, -y, -z) of the cut at s, run backwards."""
    sheet = random_sheet(1)
    points = jnp.concatenate(
        [
            lamina.synthesise(sheet.even, lamina.SHEET_COS),
            lamina.synthesise(sheet.odd, lamina.SHEET_SIN),
        ],
        -1,
    )[0]
    back = (-np.arange(lamina.GRID)) % lamina.GRID
    mirrored = points[back][:, back] * jnp.array([1.0, -1.0, -1.0])
    np.testing.assert_allclose(points, mirrored, atol=1e-5)


def test_reading_agrees_with_the_sheet():
    b, sheet = cv.batch_of(1, 4, 8), random_sheet(1)
    c = np.asarray(lamina.read_coils(sheet, b)[0][0], float)
    s = (np.arange(8) + 0.5) * np.pi / 8  # these cuts are points 1, 3, 5... of a grid of 32
    t = curves.parameter_grid(lamina.GRID)
    got = np.asarray(curves.evaluate(jnp.asarray(c), t))
    grid_even = np.asarray(lamina.synthesise(sheet.even, lamina.SHEET_COS))[0, :, 1:16:2, 0]
    grid_odd = np.asarray(lamina.synthesise(sheet.odd, lamina.SHEET_SIN))[0, :, 1:16:2]
    phi = s / 4
    radial = got[..., 0] * np.cos(phi)[:, None] + got[..., 1] * np.sin(phi)[:, None]
    toroidal = -got[..., 0] * np.sin(phi)[:, None] + got[..., 1] * np.cos(phi)[:, None]
    np.testing.assert_allclose(radial, grid_even.T, atol=1e-5)
    np.testing.assert_allclose(toroidal, grid_odd[..., 0].T, atol=1e-5)
    np.testing.assert_allclose(got[..., 2], grid_odd[..., 1].T, atol=1e-5)


def test_first_sheet_encircles_the_plasma():
    for machine in MACHINES:
        p = lamina.prepare(cv.batch_of(2, *machine))
        coeffs, _ = lamina.read_coils(lamina.base_sheet(p), p.batch)
        points = curves.evaluate(coeffs[0, : machine[1]], curves.parameter_grid(64)).reshape(-1, 3)
        inside = surface.inside(p.batch.r_cos[0], p.batch.z_sin[0], machine[0], points)
        assert not inside.any()
        radius = np.hypot(points[:, 0], points[:, 1]).reshape(machine[1], -1)
        assert (radius.min(1) < 1 - p.a[0]).all() and (radius.max(1) > 1 + p.a[0]).all()


def test_one_sense_of_theta_and_same_surface():
    b = cv.batch_of(1)
    p = lamina.prepare(b)
    assert surface.signed_area(b.r_cos[0], b.z_sin[0], 3) < 0
    assert surface.signed_area(p.batch.r_cos[0], p.batch.z_sin[0], 3) > 0
    theta = jnp.linspace(0, 6, 7)
    phi = jnp.linspace(0, 1, 7)
    before = surface.points(b.r_cos[0], b.z_sin[0], 3, -theta, phi)
    after = surface.points(p.batch.r_cos[0], p.batch.z_sin[0], 3, theta, phi)
    np.testing.assert_allclose(before, after, atol=1e-6)


@pytest.mark.parametrize("nc", [4, 7])
def test_spread_inverts_the_reading(nc):
    """An even field known only on the coils comes back exactly on the coils."""
    b, s = cv.batch_of(1, 3, nc), (np.arange(nc) + 0.5) * np.pi / nc
    values = jnp.asarray(np.random.default_rng(0).normal(size=(1, nc, 5)), jnp.float32)
    basis = jnp.asarray(np.cos(np.outer(np.arange(5), lamina._ANGLE)), jnp.float32)
    curve = values @ basis  # smooth in t, arbitrary from coil to coil
    field = np.asarray(lamina.spread(curve, b))[0]
    modes = np.fft.fft(field, axis=1) / lamina.GRID
    at_coils = (modes @ np.exp(1j * np.outer(np.fft.fftfreq(32, 1 / 32), s))).real
    np.testing.assert_allclose(at_coils.T, curve[0], atol=1e-4)


def test_demodulated_maps_keep_the_ripple():
    """A wave near n = 2 N_C, invisible for 8 modes, is moved into them for every N_C."""
    zeta = np.arange(48) * 2 * np.pi / 48
    theta, zeta = (g.ravel() for g in np.meshgrid(lamina._ANGLE, zeta, indexing="ij"))
    for nc in (5, 8):
        r = jnp.asarray(np.sin(2 * theta - (2 * nc + 1) * zeta), jnp.float32)[None]
        even, odd = lamina.demodulate(r, theta, zeta, nc)
        smooth, ripple = (float(jnp.square(odd[..., j]).mean()) for j in (0, 1))
        assert smooth < 1e-6
        assert ripple == pytest.approx(0.5, rel=1e-3)
        assert float(jnp.square(even).mean()) == pytest.approx(0.5, rel=1e-3)


def test_untrained_modules_change_nothing_and_keep_their_place():
    """The arbiter starts at zero; the clearance module only acts along the plasma's normal and the
    spacing one only toroidally."""
    b = cv.batch_of(1, 4, 6)
    net = lamina.Net(trace={})
    x = lamina.forward(net, b, "lamina_pure")
    for first, last in zip(x.first, x.last, strict=True):
        np.testing.assert_array_equal(first, last)
    push = net.trace["proposal_height"]
    assert float(jnp.abs(push).max()) > 0
    np.testing.assert_allclose(jnp.cross(push, x.plasma.normal), 0, atol=1e-5)
    slide = net.trace["proposal_spacing"]
    assert float(jnp.abs(slide[..., 1]).max()) > 0
    assert float(jnp.abs(slide[..., jnp.array([0, 2])]).max()) == 0


@pytest.mark.parametrize("name", lamina.ARCHITECTURES)
def test_gradients_reach_every_module(name, monkeypatch):
    """Narrow twins (same paths, a fraction of the memory)."""
    monkeypatch.setitem(lamina.SIZES, name, {"c": 6, "layers": 1, "c_module": 4, "c_sense": 4})
    b = cv.batch_of(1, 3, 4)
    net = lamina.Net()
    lamina.ARCHITECTURES[name](net, b)
    rng = np.random.default_rng(0)
    params = {
        k: v + jnp.asarray(1e-3 * rng.normal(size=v.shape), v.dtype) for k, v in net.params.items()
    }

    def loss(params):
        n = lamina.Net(params=params)
        return jnp.square(lamina.ARCHITECTURES[name](n, b)).sum()

    grads = jax.jit(jax.grad(loss))(params)
    assert all(np.isfinite(g).all() for g in grads.values())
    for module in (*lamina.MODULES, "trunk0", "arbiter/weights", "sheet"):
        assert any(np.abs(g).max() > 0 for k, g in grads.items() if k.startswith(module)), module


@pytest.mark.parametrize("name", lamina.ARCHITECTURES)
def test_twin_runs_with_x64_on(name, monkeypatch):
    """DESC turns float64 on for the whole process; the float32 inputs must still go through."""
    monkeypatch.setitem(lamina.SIZES, name, {"c": 6, "layers": 1, "c_module": 4, "c_sense": 4})
    b = cv.batch_of(1, 3, 4)
    expected = lamina.ARCHITECTURES[name](lamina.Net(), b)
    with jax.enable_x64(True):
        got = lamina.ARCHITECTURES[name](lamina.Net(), b)
    np.testing.assert_allclose(got, expected, atol=1e-4)
