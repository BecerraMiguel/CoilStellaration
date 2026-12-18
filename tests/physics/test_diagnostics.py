"""Phase 3 diagnostics: spectra, operator, Jacobians and correctors on simple cases."""

import jax
import jax.numpy as jnp
import numpy as np

from coilgen.analysis import diagnostics as dg
from tests.physics.test_physics import NFP, modular_coils, torus_boundary

TARGET = jnp.array([0.3, 0.6, 2.0, 0.05])


def wiggly_boundary():
    r_cos, z_sin = torus_boundary(a=0.15, sign=-1.0)
    return r_cos.at[1, 5].set(0.02), z_sin.at[1, 5].set(0.02)


def test_mode_energy_and_removal():
    th, ph = np.meshgrid(*(2 * np.pi * np.arange(32) / 32,) * 2, indexing="ij")
    f = 3 * np.sin(2 * th - 5 * ph) + 4 * np.sin(7 * th + ph)
    e = dg.mode_energy(f)
    np.testing.assert_allclose([e[2, 5], e[7, 1], e.sum()], [9 / 25, 16 / 25, 1.0], atol=1e-12)
    np.testing.assert_allclose(dg.max_without_modes(f, 5), 4.0, rtol=1e-2)
    assert dg.max_without_modes(f, 7) < 1e-12


def test_current_potential_operator_of_a_circular_torus():
    # axisymmetry: toroidal modes do not mix; a thin torus is close to a cylinder (diagonal)
    r_cos, z_sin = torus_boundary(a=0.1, sign=-1.0)
    a, energy, regular = dg.current_potential_operator(r_cos, z_sin, NFP, 0.1, 3, 3, 32, 16)
    assert bool(regular)
    n = np.array([0] * 0 + [1, 2, 3] + list(range(-3, 4)) * 3)
    m = np.array([0, 0, 0] + [1] * 7 + [2] * 7 + [3] * 7)
    a = np.asarray(a)
    # sin(m t - n p) and sin(-m t - n p) share |n|: only those blocks may be non-zero
    mixed = np.abs(n[:, None]) != np.abs(n[None])
    assert np.abs(a[mixed]).max() < 1e-6 * np.abs(a).max()
    assert (np.diag(a) ** 2).sum() / float(energy.sum()) > 0.9
    # decays with the poloidal number faster than the source amplitude grows
    per_unit = np.abs(np.diag(a))
    assert per_unit[(m == 3) & (n == 0)] < per_unit[(m == 1) & (n == 0)]


def test_offset_surface_detects_folds():
    r_cos, z_sin = torus_boundary(a=0.2, sign=-1.0)
    angles = dg.surface.torus_grid(16, 12, 2 * jnp.pi)
    s = dg.offset_surface(r_cos, z_sin, NFP, 0.1, *angles)
    rho = jnp.hypot(jnp.hypot(s.points[:, 0], s.points[:, 1]) - 1, s.points[:, 2])
    np.testing.assert_allclose(rho, 0.3, rtol=1e-12)
    assert bool(s.regular)
    assert not bool(dg.offset_surface(r_cos, z_sin, NFP, 0.9, *angles).regular)


def test_field_jacobian_matches_autodiff():
    r_cos, z_sin = wiggly_boundary()
    c, i = modular_coils(wiggle=0.01)
    p = dg.make_problem(r_cos, z_sin, TARGET, NFP, 6, 5)
    u, i0 = jnp.concatenate([c.ravel(), i / i.mean()]), i.mean()
    f, jac = dg.field_jacobian(u, p, i0, NFP, 32)
    np.testing.assert_allclose(f, dg.field_residual(u, p, i0, NFP, 32), rtol=1e-10)
    direct = jax.jacfwd(lambda v: dg.field_residual(v, p, i0, NFP, 32))(u)
    np.testing.assert_allclose(jac, direct, rtol=1e-8, atol=1e-10)
    # scaling all currents leaves B.n / |B| unchanged
    np.testing.assert_allclose(jac @ np.r_[np.zeros(225), i / i.mean()], 0, atol=1e-9)


def test_geometry_metrics_sign_and_gradient():
    r_cos, z_sin = torus_boundary(a=0.2)
    p = dg.make_problem(r_cos, z_sin, TARGET, NFP)
    c, _ = modular_coils(radius=0.45)
    cc, cp, kappa = dg.geometry_metrics(c, p, NFP)
    np.testing.assert_allclose(cp, 0.25 / (0.2 * 0.6), rtol=2e-2)
    np.testing.assert_allclose(kappa, 0.2 / 0.45 / 2.0, rtol=1e-6)
    inner, _ = modular_coils(radius=0.1)
    assert dg.geometry_metrics(inner, p, NFP)[1] < 0
    c, _ = modular_coils(radius=0.45, wiggle=0.003)  # the symmetric coils have tied minima
    cc = dg.geometry_metrics(c, p, NFP)[0]
    g = jax.grad(lambda v: dg.geometry_metrics(v, p, NFP)[0])(c)
    step = 1e-7 * g / jnp.linalg.norm(g)
    change = dg.geometry_metrics(c + step, p, NFP)[0] - cc
    np.testing.assert_allclose(change, (g * step).sum(), rtol=1e-3)


def test_soft_geometry_metrics_are_close_to_the_exact_ones():
    p = dg.make_problem(*torus_boundary(a=0.2), TARGET, NFP)
    c, _ = modular_coils(radius=0.45, wiggle=0.003)
    soft = dg.soft_geometry_metrics(c, p, NFP, 0.01)
    np.testing.assert_allclose(soft, dg.geometry_metrics(c, p, NFP), atol=0.08)


def test_null_space():
    jac = np.diag([1.0, 0.5, 0.005, 0.0])[:3]
    basis, rank = dg.null_space(jac, 0.01)
    assert rank == 2 and basis.shape == (4, 2)
    assert np.abs(jac @ basis).max() <= 0.005 + 1e-12


def test_correctors_reduce_the_violations():
    r_cos, z_sin = wiggly_boundary()
    c, i = modular_coils(wiggle=0.004)
    p = dg.make_problem(r_cos, z_sin, jnp.array([0.4, 1.0, 1.0, 0.03]), NFP, 12, 8)
    u, i0 = jnp.concatenate([c.ravel(), i / i.mean()]), i.mean()
    before = float(dg._field_cost(u, p, i0, NFP))
    assert before > 0
    for mode in ("joint", "free", "null"):
        trail = dg.correct(u, p, i0, NFP, mode, rounds=2)
        after = float(dg._field_cost(trail[-1], p, i0, NFP))
        assert after < 0.5 * before


def test_rms_displacement_and_pcgrad():
    c = np.zeros((2, 3, 15))
    moved = c.copy()
    moved[:, 0, 7] = 3e-3  # both coils shift 3 mm
    np.testing.assert_allclose(dg.rms_displacement(moved, c), 3e-3)
    agree = np.array([[1.0, 0.0], [1.0, 1.0]])
    np.testing.assert_allclose(dg.pcgrad(agree), [2.0, 1.0])
    clash = np.array([[1.0, 0.0], [-1.0, 1.0]])
    out = dg.pcgrad(clash)  # each is projected onto the normal plane of the other
    np.testing.assert_allclose(out, [0.5, 1.5])
