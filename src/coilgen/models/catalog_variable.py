"""Skeletons of the catalogue adapted to a variable number of coils (``variable_shape``).

Second version of :mod:`coilgen.models.catalog` (which stays as it was, for ``fixed_shape``), for
``docs/reports/03b_catalogo_arquitecturas_v2.md``. The input adds N_FP (2-5) and N_C (4-8) to the
plasma boundary and the requirements; the output always has 8 coil slots (368 numbers: 8 x 45
Fourier coefficients and 8 currents), and the slots beyond N_C are set to zero. Every coil slot also
knows where it sits: ``(i + 0.5) / N_C`` of the half period.

The skeletons are untrained and only fix sizes. A batch must hold a single (N_FP, N_C) pair, as the
Phase 5 training will do so the physics compiles once per pair.

    run("fno", batch_of(2, nfp=4, n_coils=7)) -> catalog.Report
"""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from coilgen.models import catalog
from coilgen.models.catalog import GRID, MODES, N_COIL, R_VARIES, Z_VARIES, Report, low_pass
from coilgen.physics import biot_savart, surface
from coilgen.training.losses import Offsets, penalties

SLOTS = 8
"""Coil slots of the output: the largest N_C of the benchmark."""
N_OUT = SLOTS * N_COIL
NFP_VALUES, NC_VALUES = (2, 3, 4, 5), (4, 5, 6, 7, 8)
N_CONTEXT = 4 + len(NFP_VALUES) + len(NC_VALUES)
"""Log-requirements and one-hot N_FP and N_C."""


class Batch(NamedTuple):
    r_cos: jax.Array  # [B, 5, 9]
    z_sin: jax.Array  # [B, 5, 9]
    target: jax.Array  # [B, 4]
    nfp: jax.Array  # [B] integers, all equal
    n_coils: jax.Array  # [B] integers, all equal


def batch_of(n: int, nfp: int = 3, n_coils: int = 5) -> Batch:
    """The analytic plasmas of :func:`catalog.batch_of`, for a given machine."""
    b = catalog.batch_of(n)
    full = jnp.full(n, nfp, jnp.int32), jnp.full(n, n_coils, jnp.int32)
    return Batch(b.r_cos, b.z_sin, b.target, *full)


def shape_of(b: Batch) -> tuple[int, int]:
    nfp, nc = np.asarray(b.nfp), np.asarray(b.n_coils)
    assert (nfp == nfp[0]).all() and (nc == nc[0]).all(), "one (N_FP, N_C) pair per batch"
    return int(nfp[0]), int(nc[0])


# ------------------------------------------------------------------------------------------------
# Inputs and outputs
# ------------------------------------------------------------------------------------------------
def context(b: Batch) -> jax.Array:
    """``[B, 13]``: the 4 log-requirements and one-hot N_FP and N_C."""
    nfp = (b.nfp[:, None] == jnp.array(NFP_VALUES)).astype(jnp.float32)
    nc = (b.n_coils[:, None] == jnp.array(NC_VALUES)).astype(jnp.float32)
    return jnp.concatenate([jnp.log(b.target), nfp, nc], 1)


def vector_input(b: Batch) -> jax.Array:
    """The 94 numbers of the dense networks: 81 boundary coefficients and the 13 of ``context``."""
    return jnp.concatenate([b.r_cos[:, R_VARIES], b.z_sin[:, Z_VARIES], context(b)], 1)


def slot_mask(b: Batch) -> jax.Array:
    """``[B, 8]``: True for the N_C real coil slots."""
    return jnp.arange(SLOTS)[None] < b.n_coils[:, None]


def slot_position(b: Batch) -> jax.Array:
    """``[B, 8, 1]``: toroidal place of each real slot, ``(i + 0.5) / N_C`` of the half period."""
    i = jnp.arange(SLOTS)[None]
    return jnp.where(slot_mask(b), (i + 0.5) / b.n_coils[:, None], 0.0)[..., None]


def flat_output(per_coil: jax.Array) -> jax.Array:
    """``[B, 8, 46]`` to ``[B, 368]`` (all coefficients, then the currents)."""
    b = per_coil.shape[0]
    return jnp.concatenate([per_coil[..., :-1].reshape(b, -1), per_coil[..., -1]], 1)


def per_coil(y: jax.Array) -> jax.Array:
    """``[B, 368]`` to ``[B, 8, 46]``."""
    return jnp.concatenate([y[:, : SLOTS * 45].reshape(-1, SLOTS, 45), y[:, -SLOTS:, None]], -1)


def raw_noise(net: catalog.Net, shape: tuple) -> jax.Array:
    """Standard normal noise for the generative skeletons (a separate function so tests can check
    that the noise of empty slots never reaches the real ones)."""
    return jnp.asarray(net.rng.normal(size=shape), jnp.float32)


def real_numbers(b: Batch) -> jax.Array:
    """``[B, 368]`` mask, in the flat layout, of the numbers that belong to the N_C real coils."""
    return flat_output(jnp.broadcast_to(slot_mask(b)[..., None], (len(b.target), SLOTS, N_COIL)))


def masked(y: jax.Array, b: Batch) -> jax.Array:
    """Zero the slots beyond N_C (the last operation of every network)."""
    return flat_output(per_coil(y) * slot_mask(b)[..., None])


def boundary_geometry(b: Batch, points: int = GRID, modes: int = 8) -> jax.Array:
    """:func:`catalog.boundary_geometry` for any N_FP (the toroidal derivative scales with it)."""
    m, n = catalog._M, catalog._N
    angle = jnp.arange(64) * 2 * jnp.pi / 64
    theta, zeta = jnp.meshgrid(angle, angle, indexing="ij")
    phase = m[..., None, None] * theta - n[..., None, None] * zeta
    cos, sin = jnp.cos(phase), jnp.sin(phase)
    nfp = b.nfp.astype(jnp.float32)[:, None, None]

    def total(c, basis, factor=1.0):
        return jnp.einsum("bmn,mntz->btz", c * factor, basis)

    r, z = total(b.r_cos, cos), total(b.z_sin, sin)
    r_t, z_t = total(b.r_cos, -sin, m), total(b.z_sin, cos, m)
    r_p, z_p = total(b.r_cos, sin, nfp * n), total(b.z_sin, cos, -nfp * n)
    normal = jnp.stack([-z_t * r, z_t * r_p - r_t * z_p, r_t * r], -1)
    area = jnp.linalg.norm(normal, axis=-1, keepdims=True)
    maps = jnp.concatenate([r[..., None], z[..., None], normal / area, area], -1)
    return low_pass(maps, modes, points)


def mesh_input(b: Batch, extra: jax.Array | None = None) -> jax.Array:
    """``[B, 32, 32, 23]``: the six geometric maps over one field period, cos/sin of both angles and
    the 13 numbers of ``context`` as constant maps."""
    n = len(b.target)
    angle = jnp.arange(GRID) * 2 * jnp.pi / GRID
    t, z = jnp.meshgrid(angle, angle, indexing="ij")
    angles = jnp.stack([jnp.cos(t), jnp.sin(t), jnp.cos(z), jnp.sin(z)], -1)
    flat = jnp.broadcast_to(context(b)[:, None, None], (n, GRID, GRID, N_CONTEXT))
    parts = [boundary_geometry(b), jnp.broadcast_to(angles, (n, GRID, GRID, 4)), flat]
    return jnp.concatenate(parts + ([extra] if extra is not None else []), -1)


def to_coils(y: jax.Array, b: Batch) -> tuple[jax.Array, jax.Array]:
    """Stand-in for the output scaling: small changes of N_C circles, only the real slots."""
    nfp, nc = shape_of(b)
    phi = (jnp.arange(nc) + 0.5) * jnp.pi / nfp / nc
    base = jnp.zeros((nc, 3, MODES))
    base = base.at[:, 0, 7].set(jnp.cos(phi)).at[:, 1, 7].set(jnp.sin(phi))
    base = base.at[:, 0, 8].set(0.3 * jnp.cos(phi)).at[:, 1, 8].set(0.3 * jnp.sin(phi))
    base = base.at[:, 2, 6].set(0.3)
    coils = per_coil(y)[:, :nc]
    coeffs = base + 1e-3 * coils[..., :45].reshape(-1, nc, 3, MODES)
    return coeffs, 1.7e5 * (1 + 1e-3 * coils[..., 45])


# ------------------------------------------------------------------------------------------------
# Layers: attention that ignores the empty slots, and queries that know their slot
# ------------------------------------------------------------------------------------------------
class Net(catalog.Net):
    def attention(self, name, query, memory, heads=8, keys=None):
        """Attention of ``query`` to ``memory``; ``keys [B, K]`` (bool) hides memory entries."""
        d = query.shape[-1]
        q = self.dense(f"{name}/q", query, d)
        k, v = (self.dense(f"{name}/{s}", memory, d) for s in "kv")
        q, k, v = (a.reshape(*a.shape[:-1], heads, d // heads) for a in (q, k, v))
        self.multiplications += 2 * q.shape[1] * k.shape[1] * d
        logits = jnp.einsum("bqhd,bkhd->bhqk", q, k) / (d // heads) ** 0.5
        if keys is not None:
            logits = jnp.where(keys[:, None, None], logits, -1e9)
        w = jax.nn.softmax(logits, -1)
        return self.dense(f"{name}/o", jnp.einsum("bhqk,bkhd->bqhd", w, v).reshape(query.shape), d)

    def cross_block(self, name, x, memory, slots=None):
        """As in the first version; the coils only look at the real coils (``slots``)."""
        z = self.norm(f"{name}/norm1", x)
        x = x + self.attention(f"{name}/self", z, z, keys=slots)
        x = x + self.attention(f"{name}/cross", self.norm(f"{name}/norm2", x), memory)
        return self.feed_forward(f"{name}/ff", x)

    def coil_queries(self, d, b):
        """``[B, 8, d]``: a learned vector per slot, plus its place and the 13 context numbers."""
        slots = self.param("slots", (SLOTS, d), 0.02)
        where = self.dense("position", slot_position(b), d)
        return slots[None] + where + self.dense("context", context(b), d)[:, None]


# ------------------------------------------------------------------------------------------------
# Group 1
# ------------------------------------------------------------------------------------------------
def res_mlp(net: Net, b: Batch, width=768, blocks=6):
    x = net.stage("input", vector_input(b))
    h = net.stage("hidden", net.dense("first", x, width))
    for i in range(blocks):
        h = net.residual(f"block{i}", h)
    return masked(net.dense("last", net.norm("norm", h), N_OUT), b)


def res_mlp_deep(net: Net, b: Batch):
    return res_mlp(net, b, 384, 24)


def res_mlp_per_coil(net: Net, b: Batch, width=768, blocks=6):
    """The same ResMLP run once per slot (the paper's PerCoilMLP idea): it reads the 94 inputs, a
    one-hot of the slot and its place, and returns the 46 numbers of that coil."""
    x = jnp.repeat(vector_input(b)[:, None], SLOTS, 1)
    slot = jnp.broadcast_to(jnp.eye(SLOTS), (len(x), SLOTS, SLOTS))
    x = net.stage("per_slot_input", jnp.concatenate([x, slot, slot_position(b)], -1))
    h = net.stage("hidden", net.dense("first", x, width))
    for i in range(blocks):
        h = net.residual(f"block{i}", h)
    out = net.stage("per_coil", net.dense("last", net.norm("norm", h), N_COIL))
    return masked(flat_output(out), b)


def fno(net: Net, b: Batch):
    maps = net.stage("maps", mesh_input(b))
    v = net.stage("f_fno", net.f_fno("fno", maps))
    c = jnp.fft.fft2(v, axes=(1, 2))[:, np.arange(5)[:, None], (np.arange(9) - 4)[None]] / GRID**2
    modes = jnp.concatenate([c.real, c.imag], -1).reshape(len(v), -1)
    summary = net.stage("summary", net.dense("summary", net.stage("low_modes", modes), 256))
    x = net.stage("joined", jnp.concatenate([vector_input(b), summary], 1))
    return masked(net.res_mlp("mlp", x, 768, 4, N_OUT), b)


def field_maps(b: Batch, y: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Physics of the hybrid for any machine: signed B.n / (|B| eps_target) on one field period,
    ``[B, 32, 32]``, and the four metrics over their targets ``[B, 4]``."""
    nfp, _ = shape_of(b)
    precision = jnp.result_type(float)
    inputs = [jnp.asarray(a, precision) for a in (b.r_cos, b.z_sin, b.target, *to_coils(y, b))]
    angles = surface.torus_grid(GRID, GRID, 2 * jnp.pi / nfp)

    def one(r_cos, z_sin, target, c, i):
        x, normal = surface.points_and_normals(r_cos, z_sin, nfp, *angles)
        f = biot_savart.field(x, c, i, nfp, 64, chunk=None)
        ratio = (f * normal).sum(-1) / jnp.linalg.norm(f, axis=-1) / target[3]
        return ratio.reshape(GRID, GRID), penalties(
            r_cos, z_sin, target, c, i, nfp, Offsets(), signed=True
        )[2]

    error, ratios = jax.vmap(one)(*inputs)
    return error.astype(y.dtype), ratios.astype(y.dtype)


def fno_biot_savart(net: Net, b: Batch, rounds=2, d=320):
    x = net.stage("input", vector_input(b))
    y = net.stage("first_coils", masked(net.res_mlp("base", x, 768, 4, N_OUT), b))
    for _ in range(rounds):
        error, ratios = field_maps(b, y)
        maps = net.stage("maps", mesh_input(b, jnp.arcsinh(error)[..., None]))
        v = net.stage("f_fno", net.f_fno("fno", maps, channels=56, modes=12))
        tokens = v.reshape(len(v), GRID // 2, 2, GRID // 2, 2, -1).mean((2, 4))
        tokens = net.stage("tokens", tokens.reshape(len(v), -1, v.shape[-1]))
        metrics = net.dense("metrics", jnp.log(jnp.abs(ratios) + 1e-6), d)[:, None]
        q = net.coil_queries(d, b) + net.dense("coils", per_coil(y), d) + metrics
        q = net.cross_block("read", net.stage("queries", q), tokens, slot_mask(b))
        y = y + masked(flat_output(net.dense("change", net.norm("out", q), N_COIL, zero=True)), b)
    return y


def modules(net: Net, b: Batch, width=700):
    x = net.stage("input", vector_input(b))
    h = net.dense("first", x, width)
    for i in range(4):
        h = net.residual(f"trunk{i}", h)
    h = net.stage("trunk", h)
    c0 = net.stage("c0", masked(net.dense("base", net.norm("base_norm", h), N_OUT), b))
    z = net.residual("field", h + net.dense("read_c0", c0, width))
    change = net.dense("field_out", net.norm("field_norm", z), N_OUT, zero=True)
    c1 = net.stage("c1", c0 + masked(change, b))
    z = net.residual("geometry", h + net.dense("read_c1", c1, width))
    change = net.dense("geometry_out", net.norm("geometry_norm", z), N_OUT - SLOTS, zero=True)
    return c1 + masked(jnp.pad(change, ((0, 0), (0, SLOTS))), b)


def transformer(net: Net, b: Batch, d=320, encoder=2, decoder=3):
    tokens = net.stage("modes", catalog.mode_tokens(b))
    t = net.dense("embed", tokens, d) + net.param("mode", (tokens.shape[1], d), 0.02)
    for i in range(encoder):
        t = net.self_block(f"encoder{i}", t)
    memory = net.stage("memory", net.norm("memory", t))
    q = net.stage("queries", net.coil_queries(d, b))
    for i in range(decoder):
        q = net.cross_block(f"decoder{i}", q, memory, slot_mask(b))
    out = net.dense("head", net.norm("out", net.stage("read", q)), N_COIL)
    return masked(flat_output(net.stage("per_coil", out)), b)


def multi_hypothesis(net: Net, b: Batch, k=4, width=740):
    x = net.stage("input", vector_input(b))
    h = net.dense("first", x, width)
    for i in range(5):
        h = net.residual(f"block{i}", h)
    h = net.norm("norm", net.stage("trunk", h))
    c = net.dense("heads", h, k * N_OUT).reshape(-1, k, N_OUT)
    c = net.stage("candidates", jax.vmap(lambda y: masked(y, b), 1, 1)(c))
    joined = jnp.concatenate([c, jnp.repeat(x[:, None], k, 1)], -1)
    guess = net.stage("predicted_metrics", net.mlp("selector", joined, (512, 512), 4))
    best = guess.max(-1).argmin(-1)
    return jnp.take_along_axis(c, best[:, None, None], 1)[:, 0]


def flow_matching(net: Net, b: Batch, steps=4, width=740):
    x = net.stage("input", vector_input(b))
    y = net.stage("noise", masked(raw_noise(net, (len(x), N_OUT)), b))
    for s in range(steps):
        w = (s / steps) * 2.0 ** jnp.arange(16) * jnp.pi
        time = jnp.broadcast_to(jnp.concatenate([jnp.sin(w), jnp.cos(w)]), (len(x), 32))
        joined = net.stage("joined", jnp.concatenate([y, x, time], 1))
        y = y + masked(net.res_mlp("velocity", joined, width, 6, N_OUT), b) / steps
    return y


def one_step(net: Net, b: Batch, width=740):
    x = net.stage("input", vector_input(b))
    z = masked(raw_noise(net, (len(x), N_OUT)), b)
    joined = net.stage("joined", jnp.concatenate([net.stage("noise", z), x], 1))
    return masked(net.res_mlp("generator", joined, width, 6, N_OUT), b)


# ------------------------------------------------------------------------------------------------
# Group 2
# ------------------------------------------------------------------------------------------------
def transolver(net: Net, b: Batch, d=320, layers=5, slices=32, heads=8):
    maps = net.stage("maps", mesh_input(b))
    x = net.stage("points", net.dense("lift", maps.reshape(len(maps), -1, maps.shape[-1]), d))
    for i in range(layers):
        z = net.norm(f"layer{i}/norm", x)
        shape = (*z.shape[:2], heads, d // heads)
        f, p = (net.dense(f"layer{i}/{s}", z, d).reshape(shape) for s in ("value", "assign"))
        w = jax.nn.softmax(net.dense(f"layer{i}/slice", p, slices), -1)
        net.multiplications += 2 * z.shape[1] * slices * d
        token = jnp.einsum("bphs,bphd->bhsd", w, f) / (w.sum(1)[..., None] + 1e-5)
        q, k, v = (net.dense(f"layer{i}/{s}", token, d // heads, bias=False) for s in "qkv")
        a = jax.nn.softmax(jnp.einsum("bhsd,bhtd->bhst", q, k) / (d // heads) ** 0.5, -1)
        token = net.stage("slices", jnp.einsum("bhst,bhtd->bhsd", a, v)) if i == 0 else a @ v
        back = jnp.einsum("bphs,bhsd->bphd", w, token).reshape(z.shape)
        x = net.feed_forward(f"layer{i}/ff", x + net.dense(f"layer{i}/out", back, d))
    q = net.cross_block("read", net.coil_queries(d, b), net.norm("memory", x), slot_mask(b))
    q = net.stage("read", q)
    return masked(flat_output(net.dense("head", net.norm("out", q), N_COIL)), b)


def deeponet(net: Net, b: Batch, basis=32, points=64, width=744):
    x = net.stage("input", vector_input(b))
    out = net.res_mlp("branch", x, width, 6, SLOTS * 3 * basis + SLOTS)
    weights = net.stage("weights", out[:, :-SLOTS].reshape(-1, SLOTS, 3, basis))
    t = jnp.arange(points) * 2 * jnp.pi / points
    trunk = net.mlp("trunk", jnp.stack([jnp.cos(t), jnp.sin(t)], -1)[None], (128, 128), basis)
    trunk = net.stage("functions", trunk)[0]
    net.multiplications += SLOTS * 3 * points * basis
    curve = net.stage("curves", jnp.einsum("bkxp,tp->bkxt", weights, trunk))
    k = jnp.arange(1, 8)[:, None] * t
    rows = [jnp.sin(k)[::-1] * 2, jnp.ones((1, points)), jnp.cos(k) * 2]
    coeffs = curve @ (jnp.concatenate(rows) / points).T
    return masked(jnp.concatenate([coeffs.reshape(len(x), -1), out[:, -SLOTS:]], 1), b)


def recurrent(net: Net, b: Batch, width=744, cycles=4):
    x = net.stage("input", vector_input(b))
    entry = net.dense("read_x", x, width)
    h, y = jnp.zeros_like(entry), jnp.zeros((len(x), N_OUT))
    for _ in range(cycles):
        h = h + entry + net.dense("read_y", y, width)
        for i in range(6):
            h = net.residual(f"block{i}", h)
        h = net.stage("state", h)
        y = net.stage("answer", y + masked(net.dense("last", net.norm("norm", h), N_OUT), b))
    return y


# ------------------------------------------------------------------------------------------------
# Group 3
# ------------------------------------------------------------------------------------------------
def cvae(net: Net, b: Batch, latent=32):
    x = net.stage("input", vector_input(b))
    net.res_mlp("train/encoder", jnp.zeros((len(x), N_OUT + x.shape[1])), 512, 2, 2 * latent)
    z = net.stage("latent", jnp.asarray(net.rng.normal(size=(len(x), latent)), jnp.float32))
    joined = net.stage("joined", jnp.concatenate([z, x], 1))
    return masked(net.res_mlp("decoder", joined, 768, 6, N_OUT), b)


def cgan(net: Net, b: Batch, latent=32):
    x = net.stage("input", vector_input(b))
    z = net.stage("latent", jnp.asarray(net.rng.normal(size=(len(x), latent)), jnp.float32))
    joined = net.stage("joined", jnp.concatenate([z, x], 1))
    y = masked(net.res_mlp("generator", joined, 768, 6, N_OUT), b)
    net.res_mlp("train/critic", jnp.concatenate([y, x], 1), 512, 2, 1)
    return y


def coupling_flow(net: Net, b: Batch, layers=12, hidden=520):
    """Empty slots get zero noise and zero scale and shift in every layer, so the flow is an
    invertible map of the 46 N_C real numbers alone (exact likelihood on those)."""
    x = net.stage("input", vector_input(b))
    real = real_numbers(b)
    y = net.stage("noise", masked(raw_noise(net, (len(x), N_OUT)), b))
    half = N_OUT // 2
    for i in range(layers):
        kept, moved = y[:, :half], y[:, half:]
        joined = jnp.concatenate([kept, x], 1)
        s, t = jnp.split(net.mlp(f"layer{i}", joined, (hidden, hidden), N_OUT), 2, 1)
        s, t = s * real[:, half:], t * real[:, half:]
        if i == 0:
            net.stage("half", kept)
            net.stage("scale_shift", jnp.stack([s, t], 1))
        y = jnp.concatenate([moved * jnp.exp(jnp.tanh(s)) + t, kept], 1)
        real = jnp.concatenate([real[:, half:], real[:, :half]], 1)  # the halves swap too
    assert layers % 2 == 0, "an even number of layers returns the numbers to their places"
    return masked(y, b)


def graph(net: Net, b: Batch, d=400, rounds=3, side=8, neighbours=16):
    _, nc = shape_of(b)
    maps = mesh_input(b)[:, :: GRID // side, :: GRID // side].reshape(len(b.target), side**2, -1)
    plasma = net.dense("plasma", net.stage("plasma_nodes", maps), d)
    coils = net.stage("coil_nodes", net.coil_queries(d, b))
    real = slot_mask(b)[..., None, None]
    zeta = np.tile(np.arange(side) / side, side)
    slot = (np.minimum(np.arange(SLOTS), nc - 1) + 0.5) / nc / 2
    near = np.argsort(np.abs((zeta[None] - slot[:, None] + 0.5) % 1 - 0.5), 1, kind="stable")
    near = near[:, :neighbours]
    beside = np.clip(np.arange(SLOTS)[:, None] + np.array([-1, 1]), 0, nc - 1)
    for i in range(rounds):

        def messages(name, receiver, sender, index, at=f"round{i}"):
            pair = jnp.repeat(receiver[:, :, None], index.shape[1], 2)
            return net.mlp(f"{at}/{name}", jnp.concatenate([pair, sender[:, index]], -1), (d,), d)

        from_plasma = net.stage("messages", messages("plasma_coil", coils, plasma, near) * real)
        from_coils = messages("coil_coil", coils, coils, beside) * real
        to_plasma = (messages("coil_plasma", coils, plasma, near) * real).reshape(len(maps), -1, d)
        received = jnp.zeros_like(plasma).at[:, near.reshape(-1)].add(to_plasma)
        total = from_plasma.sum(2) + from_coils.sum(2)
        coils = coils + net.mlp(f"round{i}/coil", jnp.concatenate([coils, total], -1), (d,), d)
        joined = jnp.concatenate([plasma, received], -1)
        plasma = plasma + net.mlp(f"round{i}/plasma", joined, (d,), d)
    return masked(flat_output(net.dense("head", net.norm("out", coils), N_COIL)), b)


def kan(net: Net, b: Batch, width=656, grid=5, order=3):
    x = net.stage("input", vector_input(b))
    knots = jnp.linspace(-1 - 2 * order / grid, 1 + 2 * order / grid, grid + 2 * order + 1)
    for i, n_out in enumerate((width, width, N_OUT)):
        n_in = x.shape[-1]
        u = jnp.tanh(x)[..., None]
        basis = ((u >= knots[:-1]) & (u < knots[1:])).astype(x.dtype)
        for k in range(1, order + 1):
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
    return masked(x, b)


def mamba(net: Net, b: Batch, d=320, layers=11, state=16):
    """The coil slots go last, so in a left-to-right reading the empty ones touch nothing real."""
    modes = net.dense("embed", catalog.mode_tokens(b), d) + net.param("mode", (41, d), 0.02)
    x = jnp.concatenate([modes, net.coil_queries(d, b)], 1)
    x, inner, rank = net.stage("sequence", x), 2 * d, d // 16
    for i in range(layers):
        at = f"layer{i}"
        u, gate = jnp.split(net.dense(f"{at}/in", net.norm(f"{at}/norm", x), 2 * inner), 2, -1)
        conv = net.param(f"{at}/conv", (4, inner), 0.5)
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
    coils = net.stage("read", x[:, -SLOTS:])
    return masked(flat_output(net.dense("head", net.norm("out", coils), N_COIL)), b)


ARCHITECTURES: dict[str, Callable[[Net, Batch], jax.Array]] = {
    f.__name__: f
    for f in (
        res_mlp,
        res_mlp_deep,
        res_mlp_per_coil,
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


def run(name: str, batch: Batch) -> Report:
    """One forward pass of an architecture with random weights."""
    net = Net()
    y = net.stage("output", ARCHITECTURES[name](net, batch))
    sizes = {k: int(v.size) for k, v in net.params.items()}
    training = sum(v for k, v in sizes.items() if k.startswith("train/"))
    return Report(y, net.stages, sum(sizes.values()) - training, training, net.multiplications)
