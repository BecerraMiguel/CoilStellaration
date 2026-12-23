"""LAMINA: spectral operators with specialised modules on a sheet of current (untrained skeletons).

Design and evidence: ``docs/reports/03d_arquitectura_lamina.md``. The coils of one half period are
read as cuts of one smooth sheet ``U(t, s)`` (``t`` runs along a coil, ``s = N_FP phi`` from coil to
coil), so the plasma boundary and the answer are functions on the same torus and N_C only decides
where the sheet is read. Two twins share every block but one:

- :func:`lamina_pure`: a small learned operator guesses the four error maps of the first sheet.
- :func:`lamina_physics`: Biot-Savart and the coil geometry compute those maps, exactly once.

Both follow the conventions of :mod:`coilgen.models.catalog_variable`: 8 output slots, the ones
beyond N_C equal to zero. The pure twin accepts batches that mix machines; the physical one needs a
single (N_FP, N_C) pair, as the training physics does. Unlike there, the output numbers are
physical: Fourier coefficients in metres and relative currents.

    run("lamina_pure", catalog_variable.batch_of(2, nfp=4, n_coils=7)) -> catalog.Report

Fields come in pairs ``(even, odd)`` under stellarator symmetry ``(theta, zeta) -> -(theta, zeta)``.
Even fields are cosine series and odd ones sine series, so every spectral weight is real.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from coilgen.models import catalog
from coilgen.models import catalog_variable as cv
from coilgen.models.catalog import GRID, Report
from coilgen.physics import biot_savart, curves, surface
from coilgen.physics.metrics import all_images, pair_distance2

Pair = tuple[jax.Array, jax.Array]
"""Even and odd channels of a field on the torus, ``[B, 32, 32, C]`` each."""

BASE_HEIGHT = 2.0
"""The weightless first sheet lies at this many target d_CP from the plasma (the best of the heights
tried on 340 training rows, report section 4.5)."""
FIELD_ZETA = 48
"""Toroidal points per period of the field map: resolves the ripple (n = 2 N_C <= 16) and its
sidebands. Stellarator symmetry halves the points that are evaluated."""
COIL_POINTS = 64


# ------------------------------------------------------------------------------------------------
# Modes and fixed transforms
# ------------------------------------------------------------------------------------------------
def half_plane(m_max: int, n_max: int) -> tuple[np.ndarray, np.ndarray]:
    """Modes ``cos/sin(m theta - n zeta)`` without repetitions: ``m = 0`` keeps ``n >= 0``."""
    pairs = [(0, n) for n in range(n_max + 1)]
    pairs += [(m, n) for m in range(1, m_max + 1) for n in range(-n_max, n_max + 1)]
    m, n = np.array(pairs).T
    return m, n


class Waves(NamedTuple):
    """The waves ``cos(m theta - n zeta)``, or the sines if ``odd``."""

    m: np.ndarray
    n: np.ndarray
    odd: bool


_ANGLE = np.arange(GRID) * 2 * np.pi / GRID
M, N = half_plane(8, 8)
"""The 145 modes of the operators."""
COS, SIN = Waves(M, N, False), Waves(M, N, True)
SHEET_M, SHEET_N = half_plane(7, 8)
"""The 128 modes of the sheet: order 7 along the coil (the dataset's) and 8 from coil to coil,
enough for an exact fit of any N_C <= 8 coils."""
SHEET_COS, SHEET_SIN = Waves(SHEET_M, SHEET_N, False), Waves(SHEET_M, SHEET_N, True)


def analyse(x: jax.Array, waves: Waves) -> jax.Array:
    """Real Fourier coefficients ``[B, modes, C]`` of maps ``[B, 32, 32, C]``."""
    f = jnp.fft.fft(jnp.fft.rfft(x, axis=1), axis=2) / GRID**2
    f = f[:, waves.m, -waves.n]
    constant = ((waves.m == 0) & (waves.n == 0))[:, None]
    return -2 * f.imag if waves.odd else jnp.where(constant, 1, 2) * f.real


def synthesise(c: jax.Array, waves: Waves) -> jax.Array:
    """The maps ``[B, 32, 32, C]`` of those coefficients."""
    half = c * (-0.5j if waves.odd else 0.5)
    axis = np.flatnonzero(waves.m == 0)  # these need both signs of n
    f = jnp.zeros((c.shape[0], GRID // 2 + 1, GRID, c.shape[-1]), half.dtype)
    f = f.at[:, waves.m, -waves.n].add(half)
    f = f.at[:, 0, waves.n[axis]].add(jnp.conj(half[:, axis]))
    return jnp.fft.irfft(jnp.fft.ifft(f, axis=2), GRID, axis=1) * GRID**2


def project(x: jax.Array, waves: Waves, theta: np.ndarray, zeta: np.ndarray) -> jax.Array:
    """:func:`analyse` on any uniform grid of paired angles: ``[B, X, C]`` to ``[B, modes, C]``."""
    phase = np.outer(theta, waves.m) - np.outer(zeta, waves.n)
    basis = np.sin(phase) if waves.odd else np.cos(phase)
    scale = np.where((waves.m == 0) & (waves.n == 0), 1, 2) / len(theta)
    return jnp.einsum("bxc,xk->bkc", x, jnp.asarray(basis * scale, x.dtype))


# ------------------------------------------------------------------------------------------------
# Input: one sense of theta, geometry maps, physical wavenumbers
# ------------------------------------------------------------------------------------------------
class Plasma(NamedTuple):
    batch: cv.Batch
    """With theta anticlockwise in every plasma, as the reference coils."""
    a: jax.Array
    """Minor radius ``[B]``."""
    maps: Pair
    normal: jax.Array
    """Outward unit normal in the local (radial, toroidal, vertical) frame ``[B, 32, 32, 3]``."""
    position: jax.Array
    """Boundary in the same frame ``[B, 32, 32, 3]``."""


def prepare(b: cv.Batch) -> Plasma:
    """Weightless and exact: the surface of the plasma does not change."""
    order = jnp.arange(5)[:, None]
    area = jnp.pi * (order * b.r_cos * b.z_sin).sum((1, 2))  # mean section, > 0 if anticlockwise
    flip = (area < 0)[:, None, None] & (order > 0)
    r_cos = jnp.where(flip, b.r_cos[:, :, ::-1], b.r_cos)
    z_sin = jnp.where(flip, -b.z_sin[:, :, ::-1], b.z_sin)
    b = b._replace(r_cos=r_cos, z_sin=z_sin)
    a = jnp.sqrt(jnp.abs(area) / jnp.pi)
    r, z, n_r, n_phi, n_z, size = jnp.moveaxis(cv.boundary_geometry(b), -1, 0)
    normal = -jnp.stack([n_r, n_phi, n_z], -1)
    normal = normal / jnp.linalg.norm(normal, axis=-1, keepdims=True)
    scale = a[:, None, None]
    shape = r.shape
    t = jnp.broadcast_to(jnp.asarray(_ANGLE, r.dtype)[:, None], shape)
    s = jnp.broadcast_to(jnp.asarray(_ANGLE, r.dtype), shape)
    even = [(r - 1) / scale, normal[..., 0], size / scale, jnp.cos(t), jnp.cos(s)]
    odd = [z / scale, normal[..., 1], normal[..., 2], jnp.sin(t), jnp.sin(s)]
    position = jnp.stack([r, jnp.zeros_like(r), z], -1)
    return Plasma(b, a, (jnp.stack(even, -1), jnp.stack(odd, -1)), normal, position)


def symbol_features(p: Plasma, m: np.ndarray, n: np.ndarray) -> jax.Array:
    """What the physics says a wave's weight should depend on, ``[B, modes, 4]``: its wavenumber in
    minor radii, the same times the requested coil-plasma distance (how much the wave decays on
    its way), and its poloidal and toroidal parts. Numbers of the input only."""
    poloidal = jnp.broadcast_to(jnp.asarray(m, jnp.float32), (len(p.a), len(m)))
    r0 = p.batch.r_cos[:, 0, 4]
    toroidal = (p.batch.nfp * p.a / r0)[:, None] * jnp.abs(jnp.asarray(n, jnp.float32))
    k = jnp.sqrt(poloidal**2 + toroidal**2)
    d = p.batch.target[:, 1][:, None]
    return jnp.stack([jnp.log1p(k), k * jnp.log1p(d), poloidal / 8, toroidal], -1)


# ------------------------------------------------------------------------------------------------
# Sheet and coils
# ------------------------------------------------------------------------------------------------
class Sheet(NamedTuple):
    even: jax.Array  # [B, 128, 1]: radial, cosine coefficients
    odd: jax.Array  # [B, 128, 2]: toroidal and vertical, sine coefficients
    current: jax.Array  # [B, 9]: cosine series in s, relative


def base_sheet(p: Plasma) -> Sheet:
    """The plasma's own section pushed outwards: it encircles the plasma by construction."""
    height = BASE_HEIGHT * p.batch.target[:, 1] * p.a
    x = p.position + height[:, None, None, None] * p.normal
    current = jnp.zeros((len(p.a), 9)).at[:, 0].set(1.0)
    return Sheet(analyse(x[..., :1], SHEET_COS), analyse(x[..., 1:], SHEET_SIN), current)


def read_coils(sheet: Sheet, b: cv.Batch) -> tuple[jax.Array, jax.Array]:
    """The coils in 8 slots: ``([B, 8, 3, 15] metres, [B, 8] relative currents)``, zero beyond N_C.

    A fixed linear map: evaluate the sheet at ``s_i = pi (i + 1/2) / N_C`` and turn each coil to its
    place. Machines may be mixed in a batch: N_FP and N_C only enter through the angles."""
    real = cv.slot_mask(b)
    s = jnp.pi * cv.slot_position(b)[..., 0]  # [B, 8]
    cos_s, sin_s = jnp.cos(s[..., None] * SHEET_N), jnp.sin(s[..., None] * SHEET_N)
    pick = jnp.asarray(SHEET_M[None] == np.arange(8)[:, None], jnp.float32)  # [8, 128]

    def gather(c, weight):
        return jnp.einsum("bk,bik,mk->bim", c, weight, pick)

    def series(cosine, sine):
        """DESC's order: sin 7t .. sin t, 1, cos t .. cos 7t."""
        return jnp.concatenate([sine[..., :0:-1], cosine], -1)

    # cos(mt - ns) = cos mt cos ns + sin mt sin ns;  sin(mt - ns) = sin mt cos ns - cos mt sin ns
    even, (v, w) = sheet.even[..., 0], jnp.moveaxis(sheet.odd, -1, 0)
    radial = series(gather(even, cos_s), gather(even, sin_s))
    toroidal, vertical = (series(-gather(c, sin_s), gather(c, cos_s)) for c in (v, w))
    phi = (s / b.nfp[:, None])[..., None]
    x = radial * jnp.cos(phi) - toroidal * jnp.sin(phi)
    y = radial * jnp.sin(phi) + toroidal * jnp.cos(phi)
    current = jnp.einsum("bk,bik->bi", sheet.current, jnp.cos(s[..., None] * np.arange(9)))
    return jnp.stack([x, y, vertical], 2) * real[..., None, None], current * real


def output(sheet: Sheet, b: cv.Batch) -> jax.Array:
    """``[B, 368]`` in the common layout."""
    coeffs, current = read_coils(sheet, b)
    coeffs = coeffs.reshape(len(current), cv.SLOTS, 45)
    return cv.flat_output(jnp.concatenate([coeffs, current[..., None]], -1))


def spread(values: jax.Array, b: cv.Batch) -> jax.Array:
    """Even field ``[B, 32, 32]`` through ``values [B, N_C, 32]`` given on the coils (the inverse of
    reading: trigonometric interpolation in s)."""
    _, nc = cv.shape_of(b)
    s = (np.arange(nc) + 0.5) * np.pi / nc
    t_modes = np.fft.rfftfreq(GRID, 1 / GRID)[:16]
    cos_t, sin_t = np.cos(np.outer(_ANGLE, t_modes)), np.sin(np.outer(_ANGLE, t_modes))
    k = np.arange(len(s))
    to_cos = np.cos(np.outer(_ANGLE, k)) @ np.linalg.inv(np.cos(np.outer(s, k)))
    to_sin = np.sin(np.outer(_ANGLE, k + 1)) @ np.linalg.inv(np.sin(np.outer(s, k + 1)))
    scale = np.where(t_modes == 0, 1, 2) / GRID
    even_t, odd_t = (cos_t * scale) @ cos_t.T, (sin_t * scale) @ sin_t.T
    as_jax = [jnp.asarray(m, values.dtype) for m in (to_cos, even_t, to_sin, odd_t)]
    return jnp.einsum("si,bit,xt->bxs", as_jax[0], values, as_jax[1]) + jnp.einsum(
        "si,bit,xt->bxs", as_jax[2], values, as_jax[3]
    )


# ------------------------------------------------------------------------------------------------
# Senses: the four error maps of the first sheet
# ------------------------------------------------------------------------------------------------
class Errors(NamedTuple):
    field: Pair
    """B.n over its limit (compressed): smooth part and ripple envelopes. 1 even map, 2 odd."""
    spacing: jax.Array
    height: jax.Array
    bend: jax.Array
    """Even maps ``[B, 32, 32, 1]``: log of d_CC, d_CP and curvature over their targets."""


def demodulate(r: jax.Array, theta: np.ndarray, zeta: np.ndarray, nc: int) -> Pair:
    """Low-pass maps that keep the ripple of 2 N_C coils per period: ``r`` itself and ``r`` times
    the carrier ``cos/sin(2 N_C zeta)``. The operators then need the same 8 modes for every N_C."""
    carrier = 2 * nc * zeta
    r = r.reshape(len(r), -1, 1)
    c, s = (jnp.asarray(f(carrier), r.dtype)[None, :, None] for f in (np.cos, np.sin))
    odd = project(jnp.concatenate([r, 2 * r * c], -1), SIN, theta, zeta)
    even = project(2 * r * s, COS, theta, zeta)
    return synthesise(even, COS), synthesise(odd, SIN)


def exact_errors(sheet: Sheet, p: Plasma) -> Errors:
    """One evaluation of Biot-Savart and of the coil geometry (no weights)."""
    nfp, nc = cv.shape_of(p.batch)
    # one dtype for coils and plasma: with x64 on (importing DESC does it) they would differ
    dtype = p.batch.r_cos.dtype
    coeffs, current = (x[:, :nc].astype(dtype) for x in read_coils(sheet, p.batch))
    half = (np.arange(FIELD_ZETA // 2) + 0.5) * 2 * np.pi / FIELD_ZETA
    theta, zeta = (g.ravel() for g in np.meshgrid(_ANGLE, half, indexing="ij"))
    t = curves.parameter_grid(GRID)
    owner, other = jnp.repeat(jnp.arange(nc), GRID), jnp.repeat(jnp.arange(2 * nfp * nc), GRID)
    whole = surface.torus_grid(32, 16 * nfp * 2, 2 * jnp.pi)

    def one(r_cos, z_sin, target, a, c, i):
        x, normal = surface.points_and_normals(r_cos, z_sin, nfp, theta, zeta / nfp)
        f = biot_savart.field(x, c, i, nfp, COIL_POINTS, chunk=None)
        ratio = (f * normal).sum(-1) / jnp.linalg.norm(f, axis=-1) / target[3]
        points = curves.evaluate(c, t)
        u = points.reshape(-1, 3)
        d2 = pair_distance2(u, all_images(points, nfp).reshape(-1, 3))
        spacing = jnp.sqrt(jnp.where(owner[:, None] == other, jnp.inf, d2).min(1) + 1e-12)
        to_plasma = pair_distance2(u, surface.points(r_cos, z_sin, nfp, *whole))
        height = jnp.sqrt(to_plasma.min(1) + 1e-12)
        height = jnp.where(surface.inside(r_cos, z_sin, nfp, u, 64), -height, height)
        logs = [
            jnp.log(spacing / (a * target[0])),
            jnp.arcsinh(height / (a * target[1])),
            jnp.log(curves.curvature(c, t).reshape(-1) * a / target[2] + 1e-3),
        ]
        return ratio.reshape(GRID, -1), jnp.stack(logs).reshape(3, nc, GRID)

    b = p.batch
    ratio, logs = jax.vmap(one)(b.r_cos, b.z_sin, b.target, p.a, coeffs, current)
    # the other half period by symmetry: r(-theta, -zeta) = -r(theta, zeta)
    mirror = -ratio[:, (-np.arange(GRID)) % GRID][:, :, ::-1]
    full = jnp.arcsinh(jnp.concatenate([ratio, mirror], 2))
    grid = np.meshgrid(_ANGLE, np.concatenate([half, 2 * np.pi - half[::-1]]), indexing="ij")
    field = demodulate(full, *(g.ravel() for g in grid), nc)
    return Errors(field, *(spread(logs[:, j], b)[..., None] for j in range(3)))


# ------------------------------------------------------------------------------------------------
# Layers
# ------------------------------------------------------------------------------------------------
@dataclass
class Net(cv.Net):
    """``film`` holds the global vector (requirements, N_FP, N_C and the 81 coefficients).
    ``mean`` and ``std`` standardise the 94 inputs; ``trace``, if a dict, keeps every stage."""

    film: jax.Array | None = None
    mean: jax.Array | float = 0.0
    std: jax.Array | float = 1.0
    trace: dict | None = None

    def stage(self, name: str, x: jax.Array) -> jax.Array:
        if self.trace is not None:
            self.trace[name] = x
        return super().stage(name, x)

    def mix(self, name: str, x: Pair, c: int, ratio: int = 2) -> Pair:
        """Pointwise MLP that keeps the parity: odd channels only pass through gates of even ones.
        The global vector scales and shifts the even channels and scales the odd ones."""
        even, odd = x
        width = ratio * c
        scale, shift, gate = jnp.split(
            self.dense(f"{name}/film", self.film, 3 * width, zero=True)[:, None, None], 3, -1
        )
        h = self.norm(f"{name}/norm", even)
        g = jax.nn.silu(self.dense(f"{name}/even", h, width) * (1 + scale) + shift)
        signal = self.dense(f"{name}/odd", odd, width, bias=False)
        gates = jax.nn.sigmoid(self.dense(f"{name}/gate", h, width) + gate)
        out = self.dense(f"{name}/even_out", g, c)
        return out, self.dense(f"{name}/odd_out", signal * gates, c, bias=False)

    def symbol(self, name: str, p: Plasma, m, n, c: int) -> jax.Array:
        """Multiplier of every wave from its physical wavenumber, ``[B, modes, c]``; 1 at first."""
        x = symbol_features(p, m, n)
        return 1 + self.dense(
            f"{name}/out", jax.nn.silu(self.dense(f"{name}/in", x, 32)), c, zero=True
        )

    def spectral2d(self, name: str, x: Pair, p: Plasma) -> Pair:
        """Global operator: a real matrix per wave, times its physical symbol."""
        c = x[0].shape[-1]
        z = jnp.concatenate([analyse(x[0], COS), analyse(x[1], SIN)], -1)
        z = z * self.symbol(f"{name}/symbol", p, M, N, 2 * c)
        w = self.param(f"{name}/w", (len(M), 2 * c, 2 * c), 0.5 / c)
        self.multiplications += len(M) * 4 * c * c
        z = jnp.einsum("bkc,kcd->bkd", z, w)
        return synthesise(z[..., :c], COS), synthesise(z[..., c:], SIN)

    def spectral1d(self, name: str, x: Pair, axis: int, modes: int) -> Pair:
        """Operator along one direction only: ``axis`` 1 = along the coil, 2 = from coil to coil.
        Even and odd channels mix through imaginary weights (as a derivative does)."""
        c = x[0].shape[-1]
        f = jnp.moveaxis(jnp.fft.rfft(jnp.concatenate(x, -1), axis=axis), axis, 1)[:, :modes]
        w = self.param(f"{name}/w", (modes, 2 * c, 2 * c), 0.5 / c)
        self.multiplications += 2 * modes * GRID * 4 * c * c
        same = np.kron(np.eye(2), np.ones((c, c)))
        g = jnp.einsum("bmkc,mcd->bmkd", f, w * jnp.asarray(same + 1j * (1 - same), f.dtype))
        full = jnp.zeros((g.shape[0], GRID // 2 + 1, *g.shape[2:]), g.dtype).at[:, :modes].set(g)
        out = jnp.moveaxis(jnp.fft.irfft(full, GRID, axis=1), 1, axis)
        return out[..., :c], out[..., c:]

    def lift(self, name: str, x: Pair, c: int) -> Pair:
        return self.dense(f"{name}/even", x[0], c), self.dense(f"{name}/odd", x[1], c, bias=False)

    def block(self, name: str, x: Pair, operator) -> Pair:
        """Residual: ``x + mix(operator(x))``, with a pointwise path beside the operator."""
        c = x[0].shape[-1]
        y = operator(x)
        y = self.mix(f"{name}/mix", (y[0] + x[0], y[1] + x[1]), c)
        return x[0] + y[0], x[1] + y[1]


def joined(*pairs: Pair) -> Pair:
    return tuple(jnp.concatenate(x, -1) for x in zip(*pairs, strict=True))


def even_only(*maps: jax.Array) -> Pair:
    even = jnp.concatenate(maps, -1)
    return even, jnp.zeros_like(even[..., :1])


# ------------------------------------------------------------------------------------------------
# Blocks shared by the twins
# ------------------------------------------------------------------------------------------------
def trunk(net: Net, p: Plasma, c: int, layers: int) -> Pair:
    """Reads the plasma: ``layers`` global operators over the boundary torus."""
    v = net.lift("trunk/lift", p.maps, c)
    for i in range(layers):
        v = net.block(f"trunk{i}", v, lambda x, i=i: net.spectral2d(f"trunk{i}", x, p))
    return v


def first_sheet(net: Net, v: Pair, p: Plasma) -> Sheet:
    """A matrix per wave turns the trunk into displacements (minor radii) of the base sheet."""
    even, odd = analyse(v[0], SHEET_COS), analyse(v[1], SHEET_SIN)
    z = jnp.concatenate([even, odd], -1)
    w = net.param("sheet/w", (len(SHEET_M), z.shape[-1], 3), 0.02 / z.shape[-1] ** 0.5)
    net.multiplications += w.size
    d = jnp.einsum("bkc,kcd->bkd", z, w) * p.a[:, None, None]
    base = base_sheet(p)
    current = 0.1 * net.dense("sheet/current", even[:, :9], 1)[..., 0]
    return Sheet(base.even + d[..., :1], base.odd + d[..., 1:], base.current + current)


def sheet_maps(sheet: Sheet, p: Plasma) -> Pair:
    """The sheet as seen by the modules: its height over the plasma's surface, in minor radii."""
    scale = p.a[:, None, None, None]
    even = (synthesise(sheet.even, SHEET_COS) - p.position[..., :1]) / scale
    odd = (synthesise(sheet.odd, SHEET_SIN) - p.position[..., 1:]) / scale
    return even, odd


def guessed_errors(net: Net, v: Pair, sheet: Sheet, p: Plasma, c: int, layers: int) -> Errors:
    """The learned sense of the pure twin. In training its output is compared with
    :func:`exact_errors`; nothing is computed from the coils at inference."""
    x = net.lift("sense/lift", joined(v, sheet_maps(sheet, p), p.maps), c)
    for i in range(layers):
        x = net.block(f"sense{i}", x, lambda y, i=i: net.spectral2d(f"sense{i}", y, p))
    even, odd = net.dense("sense/even", x[0], 4), net.dense("sense/odd", x[1], 2, bias=False)
    return Errors((even[..., :1], odd), *(even[..., j : j + 1] for j in (1, 2, 3)))


MODULES = ("field", "spacing", "bend", "height")


def modules(net: Net, v: Pair, sheet: Sheet, errors: Errors, p: Plasma, c: int):
    """Four proposals, all of them always active, and a change of the currents.

    Each module reads its own error map and can only act through the kind of operator that its
    requirement is (report, section 4.1). A proposal is a displacement of the sheet in minor radii,
    ``(radial, (toroidal, vertical))``, so it can be drawn."""
    around = net.lift("modules/context", joined(v, sheet_maps(sheet, p)), c)
    own = {
        "field": errors.field,
        "spacing": even_only(errors.spacing),
        "bend": even_only(errors.bend),
        "height": even_only(errors.height),
    }
    operator = {
        "field": lambda name, x: net.spectral2d(name, x, p),
        "spacing": lambda name, x: net.spectral1d(name, x, axis=2, modes=9),
        "bend": lambda name, x: net.spectral1d(name, x, axis=1, modes=9),
        "height": lambda name, x: x,
    }
    proposals = []
    for name in MODULES:
        x = net.lift(f"{name}/lift", joined(own[name], around), c)
        for at in (f"{name}0", f"{name}1"):
            x = net.block(at, x, lambda y, at=at, name=name: operator[name](at, y))
        even = net.dense(f"{name}/even_out", x[0], 1)
        if name == "height":  # it only pushes along the plasma's normal
            move = even * p.normal[..., :1], even * p.normal[..., 1:]
        else:
            move = even, net.dense(f"{name}/odd_out", x[1], 2, bias=False)
        if name == "spacing":  # it only slides coils toroidally
            move = 0 * even, move[1] * jnp.array([1.0, 0.0])
        if name == "field":  # the only one that touches the currents
            waves = analyse(x[0], SHEET_COS)[:, :9]
            current = net.dense("field/current", waves, 1, zero=True)[..., 0]
        net.stage(f"proposal_{name}", jnp.concatenate(move, -1))
        proposals.append(move)
    return proposals, current


def arbiter(net: Net, proposals: list[Pair], p: Plasma) -> tuple[jax.Array, jax.Array]:
    """Weighs the four proposals wave by wave and adds them. One damped Gauss-Newton step has this
    form: the proposals play the ``J_j' r_j`` and the weights the inverse of the summed curvature.

    A weight is a function of the wave's physical wavenumber and the global vector, times a gain
    per wave that starts at zero. It never mixes the three components, so what a module cannot do
    stays impossible. Returns the change ``[B, 128, 3]`` in minor radii and the weights
    ``[B, 128, 4]`` (to compare with the measured fingerprints of the requirements)."""
    x = symbol_features(p, SHEET_M, SHEET_N)
    who = net.dense("arbiter/context", net.film, 64)[:, None]
    h = jax.nn.silu(net.dense("arbiter/in", x, 64) + who)
    weight = jax.nn.softplus(net.dense("arbiter/weights", h, len(MODULES)))
    weight = net.stage("arbiter", weight * net.param("arbiter/gain", (len(SHEET_M), len(MODULES))))
    moves = [
        jnp.concatenate([analyse(even, SHEET_COS), analyse(odd, SHEET_SIN)], -1)
        for even, odd in proposals
    ]
    change = net.stage("change", jnp.einsum("bkj,bkjd->bkd", weight, jnp.stack(moves, 2)))
    return change, weight


class Pass(NamedTuple):
    """Everything a training loss may need from one forward pass."""

    plasma: Plasma
    first: Sheet
    errors: Errors
    last: Sheet
    weight: jax.Array


def forward(net: Net, b: cv.Batch, name: str) -> Pass:
    size = SIZES[name]
    p = prepare(b)
    x = net.stage("input", (cv.vector_input(p.batch) - net.mean) / net.std)
    net.film = jax.nn.silu(net.stage("global", net.mlp("global", x, (256,), 192)))
    net.stage("maps", jnp.concatenate(p.maps, -1))
    v = net.block("skin", trunk(net, p, size["c"], size["layers"]), lambda y: y)
    net.stage("trunk", jnp.concatenate(v, -1))
    first = first_sheet(net, v, p)
    net.stage("sheet", jnp.concatenate([first.even, first.odd], -1))
    if name == "lamina_physics":
        errors = exact_errors(first, p)
    else:
        errors = guessed_errors(net, v, first, p, size["c_sense"], layers=2)
    seen = [*errors.field, errors.spacing, errors.height, errors.bend]
    net.stage("errors", jnp.concatenate(seen, -1))
    proposals, current = modules(net, v, first, errors, p, size["c_module"])
    change, weight = arbiter(net, proposals, p)
    d = change * p.a[:, None, None]
    last = Sheet(first.even + d[..., :1], first.odd + d[..., 1:], first.current + current)
    return Pass(p, first, errors, last, weight)


# ------------------------------------------------------------------------------------------------
# The twins
# ------------------------------------------------------------------------------------------------
SIZES = {
    "lamina_pure": {"c": 45, "layers": 4, "c_module": 24, "c_sense": 30},
    "lamina_physics": {"c": 50, "layers": 4, "c_module": 24},
}
"""Channels of each parity. The physical twin spends on the trunk what it saves on the sense."""


def lamina_pure(net: Net, b: cv.Batch) -> jax.Array:
    x = forward(net, b, "lamina_pure")
    return output(x.last, x.plasma.batch)


def lamina_physics(net: Net, b: cv.Batch) -> jax.Array:
    x = forward(net, b, "lamina_physics")
    return output(x.last, x.plasma.batch)


ARCHITECTURES = {"lamina_pure": lamina_pure, "lamina_physics": lamina_physics}


def run(name: str, batch: cv.Batch) -> Report:
    """One forward pass with random weights, as :func:`catalog_variable.run`."""
    net = Net()
    y = net.stage("output", ARCHITECTURES[name](net, batch))
    size = sum(int(v.size) for v in net.params.values())
    return catalog.Report(y, net.stages, size, 0, net.multiplications)
