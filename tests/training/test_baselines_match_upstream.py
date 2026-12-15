"""Our baselines equal upstream's: same outputs and same loss for equal weights."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from coilstellaration import types
from coilstellaration.machine_learning import model_definition
from coilstellaration.machine_learning import train as upstream_train
from constellaration.geometry import surface_rz_fourier
from flax import nnx

from coilgen.models import networks
from coilgen.models.networks import ModelConfig
from coilgen.models.predictor import Predictor, decode, features
from coilgen.training.losses import supervised_loss

REQ_MEAN, REQ_STD = [0.5, 0.9, 3.3, 0.03], [0.2, 0.2, 1.4, 0.05]
I_MEAN, I_STD = 3.5e5, 5e4
B = 6


def to_ours(kind: str, m) -> dict:
    def linear(layer):
        return {"w": layer.kernel[...], "b": layer.bias[...]}

    def norm(layer):
        return {"scale": layer.scale[...], "bias": layer.bias[...]}

    out = {"first": linear(m.input_layer)}
    if kind != "res_mlp":
        blocks = [linear(x) for x in m.block_linears]
        return out | {"blocks": blocks, "last": linear(m.output_layer)}
    pairs = zip(m.block_norms, m.block_linears, strict=True)
    out["blocks"] = [{"norm": norm(a), "linear": linear(b)} for a, b in pairs]
    out["coils"] = linear(m.coil_head)
    h = m.currents_head
    return out | {"currents": {"norm": norm(h.norm), "fc1": linear(h.fc1), "fc2": linear(h.fc2)}}


def upstream_model(kind: str):
    common = {
        "is_stellarator_symmetric": True,
        "n_poloidal_modes": 5,
        "n_toroidal_modes": 9,
        "n_modes_coils_max": 15,
        "coil_currents_mean": I_MEAN,
        "coil_currents_std": I_STD,
        "requirement_metrics_means": REQ_MEAN,
        "requirement_metrics_stds": REQ_STD,
        "hidden_dim": 32,
    }
    rngs = nnx.Rngs(0)
    if kind == "mlp":
        cfg = types.CoilPredictorConfig(**common, n_field_periods=3, n_unique_coils=5)
        return model_definition.CoilPredictor(cfg, rngs=rngs)
    if kind == "res_mlp":
        cfg = types.ResMlpCoilPredictorConfig(**common, n_field_periods=3, n_unique_coils=5)
        m = model_definition.ResMlpCoilPredictor(cfg, rngs=rngs)
        kernel = m.currents_head.fc2.kernel
        kernel[...] = 0.1 * jax.random.normal(jax.random.key(1), kernel[...].shape)
        m.eval()
        return m
    cfg = types.PerCoilCoilPredictorConfig(
        **common, n_field_periods_values=[2, 3, 4, 5], n_coils_values=[4, 5, 6, 7, 8], max_coils=8
    )
    return model_definition.PerCoilCoilPredictor(cfg, rngs=rngs)


def random_batch(kind: str):
    rng = np.random.default_rng(0)
    r_cos, z_sin = 0.05 * rng.normal(size=(2, B, 5, 9)).astype(np.float32)
    # stellarator symmetry, as upstream validates
    r_cos[:, 0, :4], z_sin[:, 0, :5] = 0, 0
    r_cos[:, 0, 4] = rng.uniform(0.9, 1.1, B)
    target = (np.array(REQ_MEAN) * rng.uniform(0.5, 1.5, (B, 4))).astype(np.float32)
    fixed = kind != "per_coil"
    nfp = np.full(B, 3) if fixed else rng.integers(2, 6, B)
    nc = np.full(B, 5) if fixed else rng.integers(4, 9, B)
    return r_cos, z_sin, target, nfp, nc


@pytest.mark.parametrize("kind", ["mlp", "res_mlp", "per_coil"])
def test_outputs_and_loss_equal_upstream(kind):
    up = upstream_model(kind)
    r_cos, z_sin, target, nfp, nc = random_batch(kind)
    k = 5 if kind != "per_coil" else 8
    boundaries = [
        surface_rz_fourier.SurfaceRZFourier(
            r_cos=r_cos[i],
            z_sin=z_sin[i],
            n_field_periods=int(nfp[i]),
            is_stellarator_symmetric=True,
        )
        for i in range(B)
    ]
    names = list(types.RequirementMetrics.model_fields)[:4]
    reqs = [
        types.RequirementMetrics(
            **dict(zip(names, map(float, target[i]), strict=True)),
            n_coils_per_half_period=int(nc[i]),
        )
        for i in range(B)
    ]
    theirs = [up(b, r) for b, r in zip(boundaries, reqs, strict=True)]
    their_c = np.stack([np.stack([c.coil_x_n, c.coil_y_n, c.coil_z_n], 1) for c in theirs])
    their_i = np.stack([np.asarray(c.currents) for c in theirs])

    cfg = ModelConfig(kind=kind, hidden=32, layers=4, max_coils=k)
    transform = {
        "kind": "paper",
        "req_mean": np.float32(REQ_MEAN),
        "req_std": np.float32(REQ_STD),
        "i_mean": np.float32(I_MEAN),
        "i_std": np.float32(I_STD),
    }
    ours = Predictor(cfg, transform, to_ours(kind, up))
    args = [jnp.asarray(a) for a in (r_cos, z_sin, target, nfp, nc)]
    c, i = ours(*args)
    np.testing.assert_allclose(c, their_c, atol=2e-6)
    np.testing.assert_allclose(i, their_i, rtol=2e-5)

    rng = np.random.default_rng(1)
    ref_c = (0.3 * rng.normal(size=their_c.shape)).astype(np.float32)
    ref_i = (I_MEAN + I_STD * rng.normal(size=their_i.shape)).astype(np.float32)
    mask = (np.arange(k) < nc[:, None]).astype(np.float32)

    def batched(c, i):
        return types.Coilset.model_construct(
            coil_x_n=c[:, :, 0], coil_y_n=c[:, :, 1], coil_z_n=c[:, :, 2], currents=i
        )

    ref_masked = ref_c * mask[..., None, None], ref_i * mask
    expected, _ = upstream_train._coilset_loss(
        batched(jnp.asarray(their_c), jnp.asarray(their_i)),
        batched(*map(jnp.asarray, ref_masked)),
        jnp.ones((B, 15), bool),
        jnp.asarray(mask),
        jnp.float32(I_STD),
        per_member=False,
    )
    ref = [jnp.asarray(a) for a in (*ref_masked, mask)]
    got = supervised_loss(c, i, *ref, I_STD, jnp.ones(B))
    np.testing.assert_allclose(got, expected, rtol=1e-5)


def test_checkpoint_round_trip(tmp_path):
    cfg = ModelConfig(kind="res_mlp", hidden=16, layers=3)
    transform = {"kind": "paper", "req_mean": np.zeros(4), "req_std": np.ones(4)}
    transform |= {"i_mean": np.float32(1), "i_std": np.float32(2)}
    p = Predictor(cfg, transform, networks.init(jax.random.key(0), cfg, 94), {"seed": 0})
    p.save(tmp_path / "x.npz")
    q = Predictor.load(tmp_path / "x.npz")
    r_cos, z_sin, target, nfp, nc = random_batch("res_mlp")
    for a, b in zip(
        p.predict(r_cos, z_sin, target, nfp, nc),
        q.predict(r_cos, z_sin, target, nfp, nc),
        strict=True,
    ):
        np.testing.assert_array_equal(a, b)
    assert q.meta == {"seed": 0}


def test_standard_transform_round_trip():
    cfg = ModelConfig(kind="direct", hidden=16, layers=1)
    r_cos, z_sin, target, nfp, nc = random_batch("mlp")
    transform = {
        "kind": "standard",
        "pick": np.arange(3, 90),
        "x_mean": np.zeros(87, np.float32),
        "x_std": np.ones(87, np.float32),
        "c_mean": np.full((5, 3, 15), 2.0, np.float32),
        "c_std": np.full((5, 3, 15), 3.0, np.float32),
        "i_mean": np.full(5, 1e5, np.float32),
        "i_std": np.full(5, 1e4, np.float32),
    }
    x = features(transform, cfg, *map(jnp.asarray, (r_cos, z_sin, target, nfp, nc)))
    raw = np.concatenate([r_cos.reshape(B, -1), z_sin.reshape(B, -1), np.log(target)], 1)
    np.testing.assert_allclose(x, raw[:, 3:90], rtol=1e-6)
    c, i = decode(transform, jnp.ones((B, 5, 3, 15)), jnp.ones((B, 5)), r_cos)
    assert (c == 5).all() and np.allclose(i, 1.1e5)
