"""Runnable skeletons of the networks in ``docs/reports/03b_catalogo_arquitecturas.md``.

Every skeleton maps the same input (one plasma boundary and four requirements, fixed shape) to the
same output (230 numbers: 5 coils x 45 Fourier coefficients and 5 currents), with about as many
parameters as our best pure network (7.34 M). They fix the sizes drawn in the catalogue: a forward
pass records the shape after each stage, the parameters and the multiplications. They are untrained
and are not the Phase 5 implementation, which must also cover training, scaling and ONNX export.

    run("fno", batch_of(2)) -> Report(output, stages, parameters, training_only, multiplications)
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from coilgen.physics import biot_savart, surface
from coilgen.training.losses import Offsets, penalties

NFP, COILS, MODES = 3, 5, 15
N_COIL = 3 * MODES + 1
"""Numbers per coil: 45 Fourier coefficients and the current."""
N_OUT = COILS * N_COIL
GRID = 32
"""Points per angle (theta, zeta) over one field period."""


class Batch(NamedTuple):
    r_cos: jax.Array  # [B, 5, 9]
    z_sin: jax.Array  # [B, 5, 9]
    target: jax.Array  # [B, 4]


def batch_of(n: int) -> Batch:
    """Simple analytic plasmas (slightly different rotating ellipses), enough to check shapes."""
    r_cos, z_sin = np.zeros((2, n, 5, 9), np.float32)
    s = np.arange(n) / 50
    r_cos[:, 0, 4], r_cos[:, 1, 4], z_sin[:, 1, 4] = 1.0, 0.10 + s, -0.12
    r_cos[:, 0, 5], z_sin[:, 0, 5], r_cos[:, 1, 5] = 0.05, -0.04, 0.02
    target = np.tile(np.float32([0.5, 0.8, 3.0, 0.02]), (n, 1))
    return Batch(*map(jnp.asarray, (r_cos, z_sin, target)))


# ------------------------------------------------------------------------------------------------
# Inputs
# ------------------------------------------------------------------------------------------------
_M, _N = np.meshgrid(np.arange(5), np.arange(9) - 4, indexing="ij")
R_VARIES = (_M > 0) | (_N >= 0)  # 41 coefficients
Z_VARIES = (_M > 0) | (_N > 0)  # 40 coefficients


def vector_input(b: Batch) -> jax.Array:
    """The 85 numbers our networks read: 81 boundary coefficients and 4 log-requirements."""
    return jnp.concatenate([b.r_cos[:, R_VARIES], b.z_sin[:, Z_VARIES], jnp.log(b.target)], 1)


def mode_tokens(b: Batch) -> jax.Array:
    """One token per boundary mode: ``[B, 41, 2]`` (its R and Z coefficients)."""
    return jnp.stack([b.r_cos[:, R_VARIES], b.z_sin[:, R_VARIES]], -1)


def low_pass(f: jax.Array, modes: int, size: int) -> jax.Array:
    """Keep ``|m|, |n| <= modes`` of periodic maps ``[B, P, P, C]`` and resample on ``size``."""
    p = f.shape[1]
    c = jnp.fft.fft2(f, axes=(1, 2)) / p**2
    keep = np.r_[0 : modes + 1, -modes:0]
    out = jnp.zeros((f.shape[0], size, size, f.shape[3]), c.dtype)
    out = out.at[:, keep[:, None], keep[None]].set(c[:, keep[:, None], keep[None]])
    return jnp.fft.ifft2(out, axes=(1, 2)).real * size**2


def boundary_geometry(b: Batch, points: int = GRID, modes: int = 8) -> jax.Array:
    """Maps of R, Z, the unit normal in cylindrical components and the area element over one field
    period, ``[B, points, points, 6]``, computed on 64 x 64 and filtered to avoid aliasing."""
    angle = jnp.arange(64) * 2 * jnp.pi / 64
    theta, zeta = jnp.meshgrid(angle, angle, indexing="ij")
    phase = _M[..., None, None] * theta - _N[..., None, None] * zeta  # zeta = N_FP phi
    cos, sin = jnp.cos(phase), jnp.sin(phase)

    def total(c, basis, factor=1.0):
        return jnp.einsum("bmn,mntz->btz", c * factor, basis)

    r, z = total(b.r_cos, cos), total(b.z_sin, sin)
    r_t, z_t = total(b.r_cos, -sin, _M), total(b.z_sin, cos, _M)
    r_p, z_p = total(b.r_cos, sin, NFP * _N), total(b.z_sin, cos, -NFP * _N)
    normal = jnp.stack([-z_t * r, z_t * r_p - r_t * z_p, r_t * r], -1)
    area = jnp.linalg.norm(normal, axis=-1, keepdims=True)
    maps = jnp.concatenate([r[..., None], z[..., None], normal / area, area], -1)
    return low_pass(maps, modes, points)


def mesh_input(b: Batch, extra: jax.Array | None = None) -> jax.Array:
    """``[B, 32, 32, 14]``: the six geometric maps, cos/sin of both angles, the log-requirements
    and optionally ``extra`` maps."""
    n = len(b.target)
    angle = jnp.arange(GRID) * 2 * jnp.pi / GRID
    t, z = jnp.meshgrid(angle, angle, indexing="ij")
    angles = jnp.stack([jnp.cos(t), jnp.sin(t), jnp.cos(z), jnp.sin(z)], -1)
    log_target = jnp.log(b.target)[:, None, None]
    parts = [boundary_geometry(b), jnp.broadcast_to(angles, (n, GRID, GRID, 4))]
    parts += [jnp.broadcast_to(log_target, (n, GRID, GRID, 4))]
    return jnp.concatenate(parts + ([extra] if extra is not None else []), -1)


# ------------------------------------------------------------------------------------------------
# Layers: parameters are created the first time a name is used, and shared afterwards
# ------------------------------------------------------------------------------------------------
@dataclass
class Net:
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(0))
    params: dict = field(default_factory=dict)
    stages: list = field(default_factory=list)
    multiplications: int = 0
    """Products by a weight or between features, per instance (physics not included)."""

    def stage(self, name: str, x: jax.Array) -> jax.Array:
        self.stages.append((name, tuple(x.shape[1:])))
        return x

    def param(self, name: str, shape: tuple, scale: float = 0.0) -> jax.Array:
        if name not in self.params:
            self.params[name] = jnp.asarray(scale * self.rng.normal(size=shape), jnp.float32)
        assert self.params[name].shape == shape, name
        return self.params[name]

    def count(self, x: jax.Array, per_row: int) -> None:
        self.multiplications += per_row * math.prod(x.shape[1:-1])

    def dense(self, name, x, n_out, bias=True, zero=False):
        n_in = x.shape[-1]
        if not name.startswith("train/"):
            self.count(x, n_in * n_out)
        y = x @ self.param(f"{name}/w", (n_in, n_out), 0.0 if zero else n_in**-0.5)
        return y + self.param(f"{name}/b", (n_out,)) if bias else y

    def norm(self, name, x):
        mean, var = x.mean(-1, keepdims=True), x.var(-1, keepdims=True)
        scale = 1 + self.param(f"{name}/scale", (x.shape[-1],))
        return (x - mean) / jnp.sqrt(var + 1e-5) * scale + self.param(f"{name}/b", (x.shape[-1],))

    def mlp(self, name, x, hidden: tuple, n_out):
        for i, h in enumerate(hidden):
            x = jax.nn.silu(self.dense(f"{name}/{i}", x, h))
        return self.dense(f"{name}/out", x, n_out)

    def residual(self, name, h):
        """The block of our networks: h + B(silu(A(norm(h))))."""
        z = jax.nn.silu(self.dense(f"{name}/a", self.norm(f"{name}/norm", h), h.shape[-1]))
        return h + self.dense(f"{name}/b", z, h.shape[-1])

    def res_mlp(self, name, x, width, blocks, n_out, zero=False):
        h = self.dense(f"{name}/first", x, width)
        for i in range(blocks):
            h = self.residual(f"{name}/block{i}", h)
        return self.dense(f"{name}/last", self.norm(f"{name}/norm", h), n_out, zero=zero)

    def attention(self, name, query, memory, heads=8):
        d = query.shape[-1]
        q = self.dense(f"{name}/q", query, d)
        k, v = (self.dense(f"{name}/{s}", memory, d) for s in "kv")
        q, k, v = (a.reshape(*a.shape[:-1], heads, d // heads) for a in (q, k, v))
        self.multiplications += 2 * q.shape[1] * k.shape[1] * d
        w = jax.nn.softmax(jnp.einsum("bqhd,bkhd->bhqk", q, k) / (d // heads) ** 0.5, -1)
        return self.dense(f"{name}/o", jnp.einsum("bhqk,bkhd->bqhd", w, v).reshape(query.shape), d)

    def feed_forward(self, name, x, ratio=4):
        d = x.shape[-1]
        return x + self.mlp(name, self.norm(f"{name}/norm", x), (ratio * d,), d)

    def self_block(self, name, x):
        z = self.norm(f"{name}/norm", x)
        return self.feed_forward(f"{name}/ff", x + self.attention(f"{name}/self", z, z))

    def cross_block(self, name, x, memory):
        """Attention among the coils, attention from the coils to ``memory``, and a small MLP."""
        z = self.norm(f"{name}/norm1", x)
        x = x + self.attention(f"{name}/self", z, z)
        x = x + self.attention(f"{name}/cross", self.norm(f"{name}/norm2", x), memory)
        return self.feed_forward(f"{name}/ff", x)

    def spectral(self, name, x, modes):
        """Factorised Fourier layer (F-FNO): one learned complex matrix per mode and axis."""
        c, total = x.shape[-1], 0.0
        for axis in (1, 2):
            f = jnp.moveaxis(jnp.fft.rfft(x, axis=axis), axis, 1)[:, :modes]
            re, im = (self.param(f"{name}/{axis}/{s}", (modes, c, c), 1 / c) for s in ("re", "im"))
            self.multiplications += 4 * modes * x.shape[1] * c * c
            g = jnp.einsum("bmkc,mcd->bmkd", f, re + 1j * im)
            full = jnp.zeros((x.shape[0], GRID // 2 + 1, x.shape[3 - axis], c), g.dtype)
            total = total + jnp.moveaxis(
                jnp.fft.irfft(full.at[:, :modes].set(g), GRID, axis=1), 1, axis
            )
        return x + self.mlp(f"{name}/mlp", total, (4 * c,), c)

    def f_fno(self, name, x, channels=64, layers=4, modes=8):
        x = self.dense(f"{name}/lift", x, channels)
        for i in range(layers):
            x = self.spectral(f"{name}/layer{i}", x, modes)
        return x

    def coil_queries(self, d, context):
        """One learned vector per coil slot plus the requirements: ``[B, 5, d]``."""
        slots = self.param("slots", (COILS, d), 0.02)
        return slots[None] + self.dense("requirements", context, d)[:, None]


def flat_output(per_coil: jax.Array) -> jax.Array:
    """``[B, 5, 46]`` to ``[B, 230]`` (all coefficients, then the currents)."""
    b = per_coil.shape[0]
    return jnp.concatenate([per_coil[..., :-1].reshape(b, -1), per_coil[..., -1]], 1)


def to_coils(y: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Stand-in for the output scaling: small changes of five circles around the plasma axis."""
    phi = (jnp.arange(COILS) + 0.5) * jnp.pi / NFP / COILS
    base = jnp.zeros((COILS, 3, MODES))
    base = base.at[:, 0, 7].set(jnp.cos(phi)).at[:, 1, 7].set(jnp.sin(phi))
    base = base.at[:, 0, 8].set(0.3 * jnp.cos(phi)).at[:, 1, 8].set(0.3 * jnp.sin(phi))
    base = base.at[:, 2, 6].set(0.3)
    coeffs = base + 1e-3 * y[:, : N_OUT - COILS].reshape(-1, COILS, 3, MODES)
    return coeffs, 1.7e5 * (1 + 1e-3 * y[:, N_OUT - COILS :])


# ------------------------------------------------------------------------------------------------
# Group 1: candidates for Phase 5
# ------------------------------------------------------------------------------------------------
def res_mlp(net: Net, b: Batch, width=768, blocks=6):
    x = net.stage("input", vector_input(b))
    h = net.stage("hidden", net.dense("first", x, width))
    for i in range(blocks):
        h = net.residual(f"block{i}", h)
    return net.dense("last", net.norm("norm", h), N_OUT)


def res_mlp_deep(net: Net, b: Batch):
    return res_mlp(net, b, 384, 24)


def fno(net: Net, b: Batch):
    maps = net.stage("maps", mesh_input(b))
    v = net.stage("f_fno", net.f_fno("fno", maps))
    # summary: the 45 lowest modes of each channel (m = 0..4, n = -4..4), real and imaginary
    c = jnp.fft.fft2(v, axes=(1, 2))[:, np.arange(5)[:, None], (np.arange(9) - 4)[None]] / GRID**2
    modes = jnp.concatenate([c.real, c.imag], -1).reshape(len(v), -1)
    summary = net.stage("summary", net.dense("summary", net.stage("low_modes", modes), 256))
    x = net.stage("joined", jnp.concatenate([vector_input(b), summary], 1))
    return net.res_mlp("mlp", x, 768, 4, N_OUT)


def field_maps(b: Batch, y: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Physics of the hybrid: signed B.n / (|B| eps_target) on the plasma mesh, ``[B, 32, 32]``,
    and the four metrics over their targets ``[B, 4]``, for the coils in ``y``."""
    precision = jnp.result_type(float)  # the physics runs in the session's default precision
    inputs = [jnp.asarray(a, precision) for a in (*b, *to_coils(y))]
    angles = surface.torus_grid(GRID, GRID, 2 * jnp.pi / NFP)

    def one(r_cos, z_sin, target, c, i):
        x, normal = surface.points_and_normals(r_cos, z_sin, NFP, *angles)
        f = biot_savart.field(x, c, i, NFP, 64, chunk=None)
        ratio = (f * normal).sum(-1) / jnp.linalg.norm(f, axis=-1) / target[3]
        return ratio.reshape(GRID, GRID), penalties(
            r_cos, z_sin, target, c, i, NFP, Offsets(), signed=True
        )[2]

    error, ratios = jax.vmap(one)(*inputs)
    return error.astype(y.dtype), ratios.astype(y.dtype)


def fno_biot_savart(net: Net, b: Batch, rounds=2, d=320):
    x = net.stage("input", vector_input(b))
    y = net.stage("first_coils", net.res_mlp("base", x, 768, 4, N_OUT))
    for _ in range(rounds):  # the same weights in every round
        error, ratios = field_maps(b, y)
        maps = net.stage("maps", mesh_input(b, jnp.arcsinh(error)[..., None]))
        v = net.stage("f_fno", net.f_fno("fno", maps, channels=56, modes=12))
        tokens = v.reshape(len(v), GRID // 2, 2, GRID // 2, 2, -1).mean((2, 4))
        tokens = net.stage("tokens", tokens.reshape(len(v), -1, v.shape[-1]))
        coils = jnp.concatenate(
            [y[:, : N_OUT - COILS].reshape(-1, COILS, 45), y[:, -COILS:, None]], -1
        )
        context = jnp.concatenate([jnp.log(b.target), jnp.log(jnp.abs(ratios) + 1e-6)], 1)
        q = net.stage("queries", net.coil_queries(d, context) + net.dense("coils", coils, d))
        q = net.cross_block("read", q, tokens)
        y = y + flat_output(net.dense("change", net.norm("out", q), N_COIL, zero=True))
    return y


def modules(net: Net, b: Batch, width=732):
    x = net.stage("input", vector_input(b))
    h = net.dense("first", x, width)
    for i in range(4):
        h = net.residual(f"trunk{i}", h)
    h = net.stage("trunk", h)
    c0 = net.stage("c0", net.dense("base", net.norm("base_norm", h), N_OUT))
    z = net.residual("field", h + net.dense("read_c0", c0, width))
    c1 = net.stage("c1", c0 + net.dense("field_out", net.norm("field_norm", z), N_OUT, zero=True))
    z = net.residual("geometry", h + net.dense("read_c1", c1, width))
    change = net.dense("geometry_out", net.norm("geometry_norm", z), N_OUT - COILS, zero=True)
    return c1 + jnp.pad(change, ((0, 0), (0, COILS)))  # the geometry module leaves the currents


def transformer(net: Net, b: Batch, d=320, encoder=2, decoder=3):
    tokens = net.stage("modes", mode_tokens(b))
    t = net.dense("embed", tokens, d) + net.param("mode", (tokens.shape[1], d), 0.02)
    for i in range(encoder):
        t = net.self_block(f"encoder{i}", t)
    memory = net.stage("memory", net.norm("memory", t))
    q = net.stage("queries", net.coil_queries(d, jnp.log(b.target)))
    for i in range(decoder):
        q = net.cross_block(f"decoder{i}", q, memory)
    return flat_output(
        net.stage("per_coil", net.dense("head", net.norm("out", net.stage("read", q)), N_COIL))
    )


def multi_hypothesis(net: Net, b: Batch, k=4):
    x = net.stage("input", vector_input(b))
    h = net.dense("first", x, 768)
    for i in range(5):
        h = net.residual(f"block{i}", h)
    h = net.norm("norm", net.stage("trunk", h))
    c = net.stage("candidates", net.dense("heads", h, k * N_OUT).reshape(-1, k, N_OUT))
    joined = jnp.concatenate([c, jnp.repeat(x[:, None], k, 1)], -1)
    guess = net.stage("predicted_metrics", net.mlp("selector", joined, (512, 512), 4))
    best = guess.max(-1).argmin(-1)  # smallest predicted worst violation
    return jnp.take_along_axis(c, best[:, None, None], 1)[:, 0]


def flow_matching(net: Net, b: Batch, steps=4, width=756):
    x = net.stage("input", vector_input(b))
    y = net.stage("noise", jnp.asarray(net.rng.normal(size=(len(x), N_OUT)), jnp.float32))
    for s in range(steps):  # the same network, evaluated `steps` times
        w = (s / steps) * 2.0 ** jnp.arange(16) * jnp.pi
        time = jnp.broadcast_to(jnp.concatenate([jnp.sin(w), jnp.cos(w)]), (len(x), 32))
        joined = net.stage("joined", jnp.concatenate([y, x, time], 1))
        y = y + net.res_mlp("velocity", joined, width, 6, N_OUT) / steps
    return y


def one_step(net: Net, b: Batch, width=756):
    x = net.stage("input", vector_input(b))
    z = net.stage("noise", jnp.asarray(net.rng.normal(size=(len(x), N_OUT)), jnp.float32))
    return net.res_mlp(
        "generator", net.stage("joined", jnp.concatenate([z, x], 1)), width, 6, N_OUT
    )


# ------------------------------------------------------------------------------------------------
# Group 2: reserve
# ------------------------------------------------------------------------------------------------
def transolver(net: Net, b: Batch, d=320, layers=5, slices=32, heads=8):
    maps = net.stage("maps", mesh_input(b))
    x = net.stage("points", net.dense("lift", maps.reshape(len(maps), -1, maps.shape[-1]), d))
    for i in range(layers):
        z = net.norm(f"layer{i}/norm", x)
        shape = (*z.shape[:2], heads, d // heads)
        f, p = (net.dense(f"layer{i}/{s}", z, d).reshape(shape) for s in ("value", "assign"))
        w = jax.nn.softmax(net.dense(f"layer{i}/slice", p, slices), -1)  # point -> slice
        net.multiplications += 2 * z.shape[1] * slices * d
        token = jnp.einsum("bphs,bphd->bhsd", w, f) / (w.sum(1)[..., None] + 1e-5)
        q, k, v = (net.dense(f"layer{i}/{s}", token, d // heads, bias=False) for s in "qkv")
        a = jax.nn.softmax(jnp.einsum("bhsd,bhtd->bhst", q, k) / (d // heads) ** 0.5, -1)
        token = net.stage("slices", jnp.einsum("bhst,bhtd->bhsd", a, v)) if i == 0 else a @ v
        back = jnp.einsum("bphs,bhsd->bphd", w, token).reshape(z.shape)
        x = net.feed_forward(f"layer{i}/ff", x + net.dense(f"layer{i}/out", back, d))
    q = net.coil_queries(d, jnp.log(b.target))
    q = net.stage("read", net.cross_block("read", q, net.norm("memory", x)))
    return flat_output(net.dense("head", net.norm("out", q), N_COIL))


def deeponet(net: Net, b: Batch, basis=32, points=64):
    x = net.stage("input", vector_input(b))
    out = net.res_mlp("branch", x, 764, 6, COILS * 3 * basis + COILS)
    weights = net.stage("weights", out[:, :-COILS].reshape(-1, COILS, 3, basis))
    t = jnp.arange(points) * 2 * jnp.pi / points
    trunk = net.mlp("trunk", jnp.stack([jnp.cos(t), jnp.sin(t)], -1)[None], (128, 128), basis)
    trunk = net.stage("functions", trunk)[0]
    net.multiplications += COILS * 3 * points * basis
    curve = net.stage("curves", jnp.einsum("bkxp,tp->bkxt", weights, trunk))
    k = jnp.arange(1, 8)[:, None] * t
    rows = [jnp.sin(k)[::-1] * 2, jnp.ones((1, points)), jnp.cos(k) * 2]
    coeffs = curve @ (jnp.concatenate(rows) / points).T  # fixed matrix: curve points to modes
    return jnp.concatenate([coeffs.reshape(len(x), -1), out[:, -COILS:]], 1)


def recurrent(net: Net, b: Batch, width=756, cycles=4):
    x = net.stage("input", vector_input(b))
    entry = net.dense("read_x", x, width)
    h, y = jnp.zeros_like(entry), jnp.zeros((len(x), N_OUT))
    for _ in range(cycles):  # the same six blocks in every cycle
        h = h + entry + net.dense("read_y", y, width)
        for i in range(6):
            h = net.residual(f"block{i}", h)
        h = net.stage("state", h)
        y = net.stage("answer", y + net.dense("last", net.norm("norm", h), N_OUT))
    return y


# ------------------------------------------------------------------------------------------------
# Group 3: studied for completeness
# ------------------------------------------------------------------------------------------------
def cvae(net: Net, b: Batch, latent=32):
    """Decoder only in inference; ``train/`` marks what exists only while training."""
    x = net.stage("input", vector_input(b))
    net.res_mlp("train/encoder", jnp.zeros((len(x), N_OUT + x.shape[1])), 512, 2, 2 * latent)
    z = net.stage("latent", jnp.asarray(net.rng.normal(size=(len(x), latent)), jnp.float32))
    joined = net.stage("joined", jnp.concatenate([z, x], 1))
    return net.res_mlp("decoder", joined, 768, 6, N_OUT)


def cgan(net: Net, b: Batch, latent=32):
    x = net.stage("input", vector_input(b))
    z = net.stage("latent", jnp.asarray(net.rng.normal(size=(len(x), latent)), jnp.float32))
    y = net.res_mlp("generator", net.stage("joined", jnp.concatenate([z, x], 1)), 768, 6, N_OUT)
    net.res_mlp("train/critic", jnp.concatenate([y, x], 1), 512, 2, 1)
    return y


def coupling_flow(net: Net, b: Batch, layers=12, hidden=596):
    x = net.stage("input", vector_input(b))
    y = net.stage("noise", jnp.asarray(net.rng.normal(size=(len(x), N_OUT)), jnp.float32))
    half = N_OUT // 2
    for i in range(layers):
        kept, moved = y[:, :half], y[:, half:]
        joined = jnp.concatenate([kept, x], 1)
        s, t = jnp.split(net.mlp(f"layer{i}", joined, (hidden, hidden), N_OUT), 2, 1)
        if i == 0:
            net.stage("half", kept)
            net.stage("scale_shift", jnp.stack([s, t], 1))
        y = jnp.concatenate([moved * jnp.exp(jnp.tanh(s)) + t, kept], 1)  # swap the halves
    return y


def graph(net: Net, b: Batch, d=400, rounds=3, side=8, neighbours=16):
    maps = mesh_input(b)[:, :: GRID // side, :: GRID // side].reshape(len(b.target), side**2, -1)
    plasma = net.dense("plasma", net.stage("plasma_nodes", maps), d)
    coils = net.stage("coil_nodes", net.coil_queries(d, jnp.log(b.target)))
    # fixed graph: each coil and its closest plasma points in the toroidal angle; adjacent coils
    zeta = np.tile(np.arange(side) / side, side)
    slot = (np.arange(COILS) + 0.5) / COILS / 2
    gap = np.abs((zeta[None] - slot[:, None] + 0.5) % 1 - 0.5)
    near = np.argsort(gap, 1, kind="stable")[:, :neighbours]
    beside = np.clip(np.arange(COILS)[:, None] + np.array([-1, 1]), 0, COILS - 1)
    for i in range(rounds):

        def messages(name, receiver, sender, index, at=f"round{i}"):
            pair = jnp.repeat(receiver[:, :, None], index.shape[1], 2)
            return net.mlp(f"{at}/{name}", jnp.concatenate([pair, sender[:, index]], -1), (d,), d)

        from_plasma = net.stage("messages", messages("plasma_coil", coils, plasma, near))
        from_coils = messages("coil_coil", coils, coils, beside)
        to_plasma = messages("coil_plasma", coils, plasma, near).reshape(len(maps), -1, d)
        received = jnp.zeros_like(plasma).at[:, near.reshape(-1)].add(to_plasma)
        total = from_plasma.sum(2) + from_coils.sum(2)
        coils = coils + net.mlp(f"round{i}/coil", jnp.concatenate([coils, total], -1), (d,), d)
        joined = jnp.concatenate([plasma, received], -1)
        plasma = plasma + net.mlp(f"round{i}/plasma", joined, (d,), d)
    return flat_output(net.dense("head", net.norm("out", coils), N_COIL))


def kan(net: Net, b: Batch, width=713, grid=5, order=3):
    x = net.stage("input", vector_input(b))
    knots = jnp.linspace(-1 - 2 * order / grid, 1 + 2 * order / grid, grid + 2 * order + 1)
    for i, n_out in enumerate((width, width, N_OUT)):
        n_in = x.shape[-1]
        u = jnp.tanh(x)[..., None]
        basis = ((u >= knots[:-1]) & (u < knots[1:])).astype(x.dtype)
        for k in range(1, order + 1):  # B-splines by the Cox-de Boor recursion
            left = (u - knots[: -k - 1]) / (knots[k:-1] - knots[: -k - 1])
            right = (knots[k + 1 :] - u) / (knots[k + 1 :] - knots[1:-k])
            basis = left * basis[..., :-1] + right * basis[..., 1:]
        shape = (n_in, n_out)
        curve = net.param(f"layer{i}/curve", (*shape, grid + order), 0.1 * n_in**-0.5)
        scale = 1 + net.param(f"layer{i}/scale", shape)
        net.count(x, n_in * n_out * (grid + order + 2))
        bent = jnp.einsum("big,iog,io->bo", basis, curve, scale)
        x = bent + jax.nn.silu(x) @ net.param(f"layer{i}/base", shape, n_in**-0.5)
        net.stage(f"layer{i}", x)
    return x


def mamba(net: Net, b: Batch, d=320, layers=11, state=16):
    modes = net.dense("embed", mode_tokens(b), d) + net.param("mode", (41, d), 0.02)
    x = jnp.concatenate([modes, net.coil_queries(d, jnp.log(b.target))], 1)
    x, inner, rank = net.stage("sequence", x), 2 * d, d // 16
    for i in range(layers):
        at = f"layer{i}"
        u, gate = jnp.split(net.dense(f"{at}/in", net.norm(f"{at}/norm", x), 2 * inner), 2, -1)
        conv = net.param(f"{at}/conv", (4, inner), 0.5)  # short causal convolution per channel
        padded = jnp.pad(u, ((0, 0), (3, 0), (0, 0)))
        u = jax.nn.silu(sum(conv[j] * padded[:, j : j + u.shape[1]] for j in range(4)))
        pars = net.dense(f"{at}/select", u, rank + 2 * state, bias=False)
        step = jax.nn.softplus(net.dense(f"{at}/step", pars[..., :rank], inner))[..., None]
        decay = -jnp.exp(net.param(f"{at}/decay", (inner, state), 0.5))
        keep, enter = jnp.exp(step * decay), step * pars[..., None, rank : rank + state]
        read = pars[..., None, rank + state :]

        def advance(memory, at_token):
            a, e, r, value = at_token
            memory = a * memory + e * value[..., None]
            return memory, (memory * r).sum(-1)

        tokens_first = tuple(jnp.moveaxis(a, 1, 0) for a in (keep, enter, read, u))
        _, out = jax.lax.scan(advance, jnp.zeros((len(x), inner, state)), tokens_first)
        net.multiplications += 3 * x.shape[1] * inner * state
        out = jnp.moveaxis(out, 0, 1) + net.param(f"{at}/skip", (inner,)) * u
        x = x + net.dense(f"{at}/out", out * jax.nn.silu(gate), d)
    coils = net.stage("read", x[:, -COILS:])
    return flat_output(net.dense("head", net.norm("out", coils), N_COIL))


ARCHITECTURES: dict[str, Callable[[Net, Batch], jax.Array]] = {
    f.__name__: f
    for f in (
        res_mlp,
        res_mlp_deep,
        fno,
        fno_biot_savart,
        modules,
        transformer,
        multi_hypothesis,
        flow_matching,
        one_step,
        transolver,
        deeponet,
        recurrent,
        cvae,
        cgan,
        coupling_flow,
        graph,
        kan,
        mamba,
    )
}


@dataclass
class Report:
    output: jax.Array
    stages: list[tuple[str, tuple]]
    """Shape after each named stage, without the batch axis."""
    parameters: int
    training_only: int
    multiplications: int


def run(name: str, batch: Batch) -> Report:
    """One forward pass of an architecture with random weights."""
    net = Net()
    y = net.stage("output", ARCHITECTURES[name](net, batch))
    sizes = {k: int(v.size) for k, v in net.params.items()}
    training = sum(v for k, v in sizes.items() if k.startswith("train/"))
    return Report(y, net.stages, sum(sizes.values()) - training, training, net.multiplications)
