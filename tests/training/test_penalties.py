"""Physics penalties: hand-written gradients, symmetry of the pair sums, D-026, D-027 and the
options of Phase 4."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from coilgen.physics import curves
from coilgen.physics.metrics import all_images
from coilgen.training.losses import GUARD, Offsets, PenaltyGrid, penalties
from tests.physics.test_physics import NFP, modular_coils, torus_boundary

TARGET = np.array([1.0, 1.6, 0.3, 0.01])  # every constraint of the toy coils is violated
RECIPE_SHIFT = Offsets(0.3, 0.6, 0.2)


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


# ------------------------------------------------------------------------------------------------
# Phase 4: optional changes of the loss
# ------------------------------------------------------------------------------------------------
def loss(c, i, offsets=RECIPE_SHIFT, **options):
    field, geometry, achieved = penalties(*torus_boundary(), TARGET, c, i, NFP, offsets, **options)
    return jnp.log1p(field + 300 * geometry), (field, geometry, *achieved)


@pytest.mark.parametrize(
    ("k", "signed", "numbers", "gradient"),
    [
        (
            5,
            True,
            [2056.689906876454, 9872.216040132766, 0.2911398720302574]
            + [0.5610439915550729, 25.98132427665995, 6.598999951998663],
            [48.758433738984586, 1.1332200734497522e-08],
        ),
        (
            7,
            False,
            [3307.5305865163555, 15920.899749301238, 0.03789916627705376]
            + [0.5565522833996926, 24.58401446615513, 6.006647086740524],
            [34.136922738403264, 8.361009393718132e-09],
        ),
    ],
)
def test_defaults_keep_the_numbers_of_the_phase_2_recipe(k, signed, numbers, gradient):
    """Values computed with the code of commit 740d96d, before the options existed."""
    c, i = modular_coils(k=k, wiggle=0.01)
    i = i * (1 + 0.1 * jnp.arange(k))
    f = jax.value_and_grad(loss, argnums=(0, 1), has_aux=True)
    (_, parts), grads = f(c, i, signed=signed)
    np.testing.assert_allclose(parts, numbers, rtol=1e-12)
    np.testing.assert_allclose([jnp.linalg.norm(g) for g in grads], gradient, rtol=1e-10)


def test_separate_shift_finds_a_close_approach_hidden_between_the_points():
    """Two coils that come closest half a grid step apart: moving both together never sees it."""
    from tests.physics.test_physics import circle

    # closer to each other than to any symmetric image, whose nearest points do lie on the grid
    outward = [np.array([np.cos(p), np.sin(p), 0]) for p in np.pi / NFP * np.array([0.4, 0.6])]
    c = np.stack([circle(e, e, [0, 0, 1], 0.3) for e in outward])
    half = np.pi / 64  # half a step of the training grid: the second coil starts that much later
    cos_1, sin_1 = c[1, :, 8].copy(), c[1, :, 6].copy()
    c[1, :, 8] = np.cos(half) * cos_1 + np.sin(half) * sin_1
    c[1, :, 6] = np.cos(half) * sin_1 - np.sin(half) * cos_1
    c, i = jnp.asarray(c), jnp.ones(2)
    target = np.array([1.0, 0.1, 1.0, 1.0])

    @jax.jit
    @jax.vmap
    def closest(first, second):
        offsets = Offsets(coil=first, partner=second)
        return penalties(*torus_boundary(), target, c, i, NFP, offsets)[2][0]

    pts = curves.evaluate(c, curves.parameter_grid(2048))
    images = np.asarray(all_images(pts, NFP)).reshape(-1, 3)
    owner = np.repeat(np.arange(2 * NFP * 2), 2048)
    true = min(
        np.linalg.norm(np.asarray(pts[k])[s, None] - images[owner != k], axis=-1).min() / 0.2
        for k in range(2)
        for s in range(0, 2048, 16)
    )
    shifts = np.linspace(0, 1, 9)
    first, second = (x.ravel() for x in np.meshgrid(shifts, shifts))
    together, apart = closest(shifts, shifts).min(), closest(first, second).min()
    assert together > 1.004 * true
    assert apart < true * (1 + 1e-4)


def test_gradient_with_separate_shifts_is_unbiased():
    """The pair (s, r) plus the pair (r, s) has the exact gradient of the two ends."""
    c, i = modular_coils(wiggle=0.01)
    direction = jnp.asarray(np.random.default_rng(4).normal(size=c.shape))

    def both(s):
        x = c + s * direction
        return sum(
            penalties(*torus_boundary(), TARGET, x, i, NFP, Offsets(coil=p, partner=q))[1]
            for p, q in ((0.2, 0.7), (0.7, 0.2))
        )

    h = 1e-6
    np.testing.assert_allclose(jax.grad(both)(0.0), (both(h) - both(-h)) / (2 * h), rtol=1e-5)


def test_mesh_weights_make_the_sums_independent_of_the_grid():
    """The recipe's grid at every combination of half-step shifts is the grid twice as fine, so
    the mean of its weighted sums must equal the weighted sums of the fine grid."""
    c, i = modular_coils(wiggle=0.01)
    fine = PenaltyGrid(64, 6.4, 64, 256, 64, 32, spacing=128, clearance=128)
    shifts = jnp.stack(jnp.meshgrid(*[jnp.array([0.0, 0.5])] * 4), -1).reshape(-1, 4)

    def sums(offsets, **options):
        return jnp.stack(loss(c, i, Offsets(*offsets), **options)[1][:2])

    recipe = jax.jit(jax.vmap(lambda o: sums(o, even_mesh=True)))(shifts)
    plain = jax.jit(sums)(shifts[3])
    np.testing.assert_allclose(recipe[3], plain, rtol=1e-12)  # factors of 1 for the recipe
    unweighted, weighted = jax.jit(
        lambda o: (sums(o, grid=fine), sums(o, grid=fine, even_mesh=True))
    )(shifts[0])
    np.testing.assert_allclose(weighted, recipe.mean(0), rtol=1e-3)
    assert (unweighted > 2 * weighted).all()


def test_guard_acts_only_on_weak_or_collapsed_coils():
    c, i = modular_coils(wiggle=0.003)
    base = loss(c, i)[1][1]
    assert loss(c, i, floors=GUARD)[1][1] == base
    off = i.at[2].multiply(0.05)
    small = c.at[1].multiply(0.2).at[1, :, 7].set(c[1, :, 7])
    share, length = 0.05 / (4.05 / 5), curves.length(small)[1] / (2 * np.pi * 0.2)  # a = 0.2
    for coils, size, floor in (((c, off), share, 0.15), ((small, i), length, 0.8)):
        extra = loss(*coils, floors=GUARD)[1][1] - loss(*coils)[1][1]
        np.testing.assert_allclose(extra, (1 - size / floor) ** 2, rtol=1e-6)
    grad = jax.grad(lambda x: loss(c, x, floors=GUARD)[0])(off)
    assert grad[2] < 0  # more current lowers the loss


@pytest.mark.parametrize("what", ["no current", "a point"])
def test_guard_is_finite_and_active_for_a_fully_collapsed_coil(what):
    c, i = modular_coils(wiggle=0.003)
    if what == "no current":
        i = i.at[0].set(0.0)
    else:
        c = c.at[0].multiply(0.0).at[0, :, 7].set(c[0, :, 7])
    (_, guarded), grads = jax.value_and_grad(loss, argnums=(0, 1), has_aux=True)(c, i, floors=GUARD)
    assert all(jnp.isfinite(g).all() for g in grads)
    np.testing.assert_allclose(guarded[1] - loss(c, i)[1][1], 1.0, rtol=1e-6)


def test_weakest_coils_ignores_the_empty_slots():
    from coilgen.training.physics import weakest_coils

    c, i = modular_coils()
    c, i = np.concatenate([c, np.zeros((3, 3, 15))]), np.concatenate([i, np.zeros(3)])
    i[4] *= 0.5
    current, length = weakest_coils(c[None], i[None], np.array([5]), np.array([0.2]))
    np.testing.assert_allclose(current, 0.5 / 0.9, rtol=1e-12)
    np.testing.assert_allclose(length, 0.45 / 0.2, rtol=1e-12)


def test_phase_4_options_reach_the_loss_from_the_config():
    from coilgen.training.config import PhysicsConfig

    assert PhysicsConfig().penalty_options()["grid"] == PenaltyGrid()
    h = PhysicsConfig(grid={"spacing": 96}, even_mesh=True, min_current=0.15, min_length=0.8)
    options = h.penalty_options()
    assert options["grid"] == PenaltyGrid(spacing=96) and options["floors"] == GUARD
    c, i = modular_coils(wiggle=0.01)
    assert np.isfinite(loss(c, i, **options)[0])


def test_the_common_loss_of_phase_5_loads_and_can_be_changed(tmp_path):
    from coilgen.data.config import REPO_ROOT
    from coilgen.training.config import load_config, load_physics

    common = load_physics(REPO_ROOT / "configs" / "fase5" / "loss.yaml")
    assert common.fresh == 0 and common.random_partner_origin and common.even_mesh
    assert common.penalty_options()["floors"] == GUARD
    path = tmp_path / "x.yaml"
    path.write_text(
        "name: x\ndata: {track: fixed_shape, rows: benchmark, drop_outliers: false}\n"
        "model: {kind: direct, hidden: 8, layers: 1, max_coils: 5}\n"
        "physics: {common: configs/fase5/loss.yaml, steps: 7}\n"
    )
    h = load_config(path).physics
    assert h.steps == 7 and h.margins == common.margins and h.grid == common.grid
