"""ONNX export of small random predictors (hidden=32): contract, equality with JAX, NaN poison."""

import jax
import numpy as np
import onnxruntime as ort
import pytest

from coilgen.export import (
    export_predictor,
    save_model,
    supported_counts,
    supported_tracks,
    validate_contract,
    verify_export,
)
from coilgen.export.onnx import OUTPUT_NAMES
from coilgen.models import networks
from coilgen.models.networks import ModelConfig
from coilgen.models.predictor import Predictor, n_features

KINDS = ["mlp", "res_mlp", "per_coil", "direct"]


def make_predictor(kind: str, seed: int = 0) -> Predictor:
    cfg = ModelConfig(
        kind=kind, hidden=32, layers=2, currents_hidden=8, max_coils=8 if kind == "per_coil" else 5
    )
    rng = np.random.default_rng(seed)
    if kind == "direct":
        pick = np.arange(94)
        transform = {
            "kind": "standard",
            "pick": pick,
            "x_mean": rng.normal(size=94).astype(np.float32),
            "x_std": rng.uniform(0.5, 2, 94).astype(np.float32),
            "c_mean": rng.normal(size=(cfg.max_coils, 3, 15)).astype(np.float32),
            "c_std": rng.uniform(0.5, 2, (cfg.max_coils, 3, 15)).astype(np.float32),
            "i_mean": rng.normal(size=cfg.max_coils).astype(np.float32),
            "i_std": rng.uniform(0.5, 2, cfg.max_coils).astype(np.float32),
        }
    else:
        transform = {
            "kind": "paper",
            "req_mean": np.array([0.3, 0.7, 3.0, 0.01], np.float32),
            "req_std": np.array([0.1, 0.2, 1.0, 0.01], np.float32),
            "i_mean": np.float32(0.0),
            "i_std": np.float32(1e6),
        }
    params = networks.init(jax.random.key(seed), cfg, n_features(transform, cfg))
    # random init leaves some heads at zero; make every output non-trivial
    params = jax.tree.map(
        lambda p: p + 0.05 * jax.random.normal(jax.random.key(1), p.shape), params
    )
    return Predictor(cfg, transform, params)


def make_inputs(n: int, nfp, n_coils, seed: int = 0):
    rng = np.random.default_rng(seed)
    r_cos = 0.05 * rng.normal(size=(n, 5, 9)).astype(np.float32)
    r_cos[:, 0, 4] = rng.uniform(0.9, 1.1, n)
    z_sin = 0.05 * rng.normal(size=(n, 5, 9)).astype(np.float32)
    ranges = [(0.2, 0.6), (0.5, 1.0), (1.5, 5.0), (1e-3, 3e-2)]
    target = np.stack([rng.uniform(lo, hi, n) for lo, hi in ranges], 1).astype(np.float32)
    return r_cos, z_sin, target, np.broadcast_to(nfp, n).copy(), np.broadcast_to(n_coils, n).copy()


@pytest.fixture(scope="module", params=KINDS)
def exported(request, tmp_path_factory):
    predictor = make_predictor(request.param)
    proto = export_predictor(predictor)
    path = save_model(proto, tmp_path_factory.mktemp("onnx") / f"{request.param}.onnx")
    return predictor, proto, path


def test_contract_valid(exported):
    predictor, _, path = exported
    assert validate_contract(path) == []
    meta = ort.InferenceSession(str(path)).get_modelmeta().custom_metadata_map
    expected = (
        "fixed_shape,variable_shape" if predictor.config.kind == "per_coil" else "fixed_shape"
    )
    assert meta["supported_tracks"] == expected
    assert ",".join(supported_tracks(predictor)) == expected
    session = ort.InferenceSession(str(path))
    types = {i.name: i.type for i in session.get_inputs()}
    assert types["n_field_periods"] == types["n_coils_per_half_period"] == "tensor(int64)"
    assert types["boundary_r_cos"] == "tensor(float)"
    assert [o.name for o in session.get_outputs()] == list(OUTPUT_NAMES)


def test_outputs_equal_jax(exported):
    predictor, proto, _ = exported
    counts = supported_counts(predictor)
    nfp, n_coils = zip(*(counts[i % len(counts)] for i in range(12)), strict=True)
    args = make_inputs(12, np.array(nfp), np.array(n_coils))
    result = verify_export(predictor, proto, *args)
    assert result["n_supported"] == 12
    assert result["ok"], result
    assert max(result["rel_error"].values()) < 1e-5


def test_unsupported_counts_give_nan(exported):
    predictor, proto, _ = exported
    # N_FP = 7 is in no model's vocabulary
    args = make_inputs(3, np.array([7, 3, 3]), np.array([5, 5, 5]))
    result = verify_export(predictor, proto, *args)
    assert result["nan_ok"] and result["ok"]
    session = ort.InferenceSession(proto.SerializeToString())
    out = session.run(None, _feed(args, 0))
    assert all(np.isnan(o).all() for o in out)
    bad_nc = make_inputs(1, 3, 9)
    out = session.run(None, _feed(bad_nc, 0))
    assert all(np.isnan(o).all() for o in out)
    if predictor.config.kind != "per_coil":  # a fixed-shape model has a single valid pair
        other = make_inputs(1, 2, 4)
        assert all(np.isnan(o).all() for o in session.run(None, _feed(other, 0)))


def test_per_coil_returns_n_coils_rows():
    predictor = make_predictor("per_coil")
    session = ort.InferenceSession(export_predictor(predictor).SerializeToString())
    for n_coils in (4, 5, 6, 7, 8):
        args = make_inputs(1, 4, n_coils)
        x, y, z, currents = session.run(None, _feed(args, 0))
        assert x.shape == y.shape == z.shape == (n_coils, 15)
        assert currents.shape == (n_coils,)
        assert np.isfinite(x).all() and np.isfinite(currents).all()


def test_fixed_models_return_five_rows(exported):
    predictor, proto, _ = exported
    if predictor.config.kind == "per_coil":
        pytest.skip("per_coil is variable")
    session = ort.InferenceSession(proto.SerializeToString())
    x, _, _, currents = session.run(None, _feed(make_inputs(1, 3, 5), 0))
    assert x.shape == (5, 15) and currents.shape == (5,)


def _feed(args, i):
    r_cos, z_sin, target, nfp, n_coils = args
    return {
        "boundary_r_cos": r_cos[i],
        "boundary_z_sin": z_sin[i],
        "requirement_metrics": target[i],
        "n_field_periods": np.asarray(nfp[i], np.int64),
        "n_coils_per_half_period": np.asarray(n_coils[i], np.int64),
    }
