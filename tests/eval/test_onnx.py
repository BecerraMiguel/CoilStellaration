"""ONNX runner: a tiny hand-made graph offline; published submissions with ``-m network``."""

import sys

import numpy as np
import pytest

from coilgen.data.config import REPO_ROOT
from coilgen.eval import onnx_model


def tiny_model(path, tracks="fixed_shape", outputs=onnx_model.OUTPUT_NAMES, order=1):
    """x, y, z = n_coils rows filled with requirement 0, 1, 2; currents = requirement 3."""
    import onnx
    from onnx import TensorProto as T
    from onnx import helper as h

    dtypes = [T.FLOAT] * 3 + [T.INT64] * 2
    shapes = [[5, 9], [5, 9], [4], [], []]
    inputs = [
        h.make_tensor_value_info(n, t, s)
        for n, t, s in zip(onnx_model.REQUIRED_INPUTS, dtypes, shapes, strict=True)
    ]
    const = [
        h.make_tensor("modes", T.INT64, [1], [2 * order + 1]),
        h.make_tensor("axis", T.INT64, [1], [0]),
        *[h.make_tensor(f"i{i}", T.INT64, [], [i]) for i in range(4)],
    ]
    nodes = [
        h.make_node("Unsqueeze", ["n_coils_per_half_period", "axis"], ["k"]),
        h.make_node("Concat", ["k", "modes"], ["shape"], axis=0),
    ]
    for i, name in enumerate(outputs):
        nodes.append(h.make_node("Gather", ["requirement_metrics", f"i{i}"], [f"g{i}"]))
        nodes.append(h.make_node("Expand", [f"g{i}", "shape" if i < 3 else "k"], [name]))
    out = [h.make_tensor_value_info(n, T.FLOAT, None) for n in outputs]
    graph = h.make_graph(nodes, "tiny", inputs, out, const)
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=8)
    if tracks:
        h.set_model_props(model, {"supported_tracks": tracks})
    onnx.save(model, str(path))
    return path


def test_predict_and_contract(tmp_path, toy_set):
    path = tiny_model(tmp_path / "m.onnx")
    assert onnx_model.validate_onnx_contract(path) == ([], ["fixed_shape"])
    p = onnx_model.predict(path, toy_set)
    assert not p.errors and p.mean_time_s > 0
    np.testing.assert_array_equal(p.n_coils, toy_set.n_coils)
    assert p.coeffs.shape == (6, 8, 3, 15) and p.coeffs.dtype == np.float64
    # order 1 is centre-padded to order 7; values went through float32
    np.testing.assert_array_equal(p.coeffs[0, :5, 2, 6:9], float(np.float32(5.0)))
    np.testing.assert_array_equal(p.coeffs[0, 0, 0, 6:9], float(np.float32(0.3)))
    assert p.coeffs[0, 0, 0, 5] == 0 and p.coeffs[2, 4].max() == 0


def test_bad_models(tmp_path, toy_set):
    path = tiny_model(tmp_path / "a.onnx", tracks=None, outputs=("coil_x_n", "coil_y_n"))
    errors, tracks = onnx_model.validate_onnx_contract(path)
    assert len(errors) == 3 and tracks == []
    (tmp_path / "b.onnx").write_bytes(b"not a model")
    assert "Could not load" in onnx_model.validate_onnx_contract(tmp_path / "b.onnx")[0][0]
    p = onnx_model.predict(path, toy_set)
    assert len(p.errors) == 6 and (p.n_coils == 0).all()


def test_malformed_outputs():
    good = {k: np.zeros((5, 15), np.float32) for k in onnx_model.OUTPUT_NAMES[:3]}
    good["currents"] = np.zeros((5, 1), np.float32)
    assert onnx_model._coilset(good)["currents"].shape == (5,)
    for bad in (
        {"currents": np.zeros(4)},
        {"coil_y_n": np.zeros((4, 15))},
        {k: np.zeros((5, 14)) for k in onnx_model.OUTPUT_NAMES[:3]},
    ):
        with pytest.raises(ValueError):
            onnx_model._coilset(good | bad)


PUBLISHED = [
    ("fixed_shape", "models@6bafa33:mlp_DHm"),
    ("fixed_shape", "direct@083eae4:model"),
    ("variable_shape", "models@6bafa33:per_coil_D39"),
    ("variable_shape", "direct@dfbb872:variable"),
]


@pytest.mark.network
@pytest.mark.parametrize(("track", "label"), PUBLISHED)
def test_published_coilsets_are_reproduced(track, label):
    import json

    from coilgen.analysis.public_results import aligned_instances, list_submissions, results_root
    from coilgen.eval.fast import pack_coilsets
    from coilgen.eval.sets import load_eval_set

    sub = next(s for s in list_submissions(results_root(download_onnx=True)) if label in s.label)
    es = load_eval_set("test", track).subset(40)
    p = onnx_model.predict(sub.onnx_path, es)
    pub = aligned_instances(sub, track, ("coilset_json",)).iloc[es.rows["instance"]]
    coeffs, currents, n_coils = pack_coilsets([json.loads(c) for c in pub["coilset_json"]])
    np.testing.assert_array_equal(p.n_coils, n_coils)
    print(label, "max |dc| =", np.abs(p.coeffs - coeffs).max(), "m")
    np.testing.assert_allclose(p.coeffs, coeffs, atol=1e-6)
    np.testing.assert_allclose(p.currents, currents, rtol=1e-5)


@pytest.mark.network
def test_contract_agrees_with_upstream(tmp_path, monkeypatch):
    from coilgen.analysis.public_results import list_submissions, results_root

    monkeypatch.syspath_prepend(str(REPO_ROOT / "external" / "coilstellaration"))
    from leaderboard.src.backend.onnx_model import inspect_onnx

    subs = list_submissions(results_root(download_onnx=True))
    paths = [  # small graphs only: opening the in-graph optimizers takes minutes and ~2 GB
        next(s.onnx_path for s in subs if label in s.label)
        for label in ("circle-baseline", *(label for _, label in PUBLISHED))
    ]
    paths.append(tiny_model(tmp_path / "bad.onnx", tracks="variable_shape"))
    for path in paths:
        errors, tracks = onnx_model.validate_onnx_contract(path)
        theirs, their_tracks = inspect_onnx(str(path))
        assert (len(errors), tracks) == (len(theirs), their_tracks)
    assert "leaderboard" in sys.modules
