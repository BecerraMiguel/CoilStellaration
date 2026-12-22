"""Export a :class:`~coilgen.models.predictor.Predictor` to an ONNX graph for the leaderboard.

The graph covers everything the submission contract asks of a model (see ``docs/BENCHMARK.md`` and
upstream ``leaderboard/scripts/export_coilstellaration_onnx.py``, which this module follows): the
input features and the output decoding are part of the graph, so the unscaled boundary and
requirements go in and physical coil coefficients and currents come out.

- inputs: ``boundary_r_cos``, ``boundary_z_sin`` float32 ``[5, 9]``, ``requirement_metrics``
  float32 ``[4]``, ``n_field_periods`` and ``n_coils_per_half_period`` int64 scalars;
- outputs: ``coil_x_n``, ``coil_y_n``, ``coil_z_n`` ``[n_coils, 15]`` and ``currents``
  ``[n_coils]``;
- a ``(N_FP, N_C)`` pair the model was not built for turns every output into NaN, so the
  evaluator fails that instance instead of scoring a plausible but wrong coilset.

The graph is traced with ``jax2onnx`` from the very same JAX code that trains the model, then
patched: int64 scalar inputs, the NaN poison, a ``Slice`` to ``n_coils`` rows for ``per_coil`` and
the ``supported_tracks`` metadata.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import onnx
from onnx import helper

from coilgen.models.predictor import NC_VALUES, NFP_VALUES, Predictor

# Gelu is a first-class ONNX operator from opset 20 (onnxruntime >= 1.17).
OPSET = 20
MAX_BYTES = 50 * 1024 * 1024
INPUT_NAMES = (
    "boundary_r_cos",
    "boundary_z_sin",
    "requirement_metrics",
    "n_field_periods",
    "n_coils_per_half_period",
)
OUTPUT_NAMES = ("coil_x_n", "coil_y_n", "coil_z_n", "currents")
TRACKS_KEY = "supported_tracks"
FIXED_SHAPE_COUNTS = (3, 5)
"""The only ``(N_FP, N_C)`` of the ``fixed_shape`` track."""
BOUNDARY_SHAPE = (5, 9)
REL_TOL = 1e-5

_UPSTREAM = Path(__file__).resolve().parents[3] / "external" / "coilstellaration"


class ExportError(RuntimeError):
    """The exported graph is invalid or disagrees with the JAX model."""


def supported_counts(predictor: Predictor) -> list[tuple[int, int]]:
    """``(N_FP, N_C)`` pairs the exported graph accepts (all others give NaN).

    ``per_coil`` takes any pair of the dataset's vocabulary that fits its coil slots. The other
    kinds ignore the counts (their output size is fixed), so they are tied to the fixed-shape
    track's single pair, which is also the only one they were trained on.
    """
    cfg = predictor.config
    if cfg.kind == "per_coil":
        return [(f, c) for f in NFP_VALUES for c in NC_VALUES if c <= cfg.max_coils]
    if cfg.max_coils != FIXED_SHAPE_COUNTS[1]:
        raise ValueError(
            f"a {cfg.kind} model with {cfg.max_coils} coil slots has no benchmark track"
            f" (fixed_shape needs {FIXED_SHAPE_COUNTS[1]})"
        )
    return [FIXED_SHAPE_COUNTS]


def supported_tracks(predictor: Predictor) -> list[str]:
    tracks = ["fixed_shape"] if FIXED_SHAPE_COUNTS in supported_counts(predictor) else []
    if predictor.config.kind == "per_coil":
        tracks.append("variable_shape")
    return tracks


def export_predictor(predictor: Predictor) -> onnx.ModelProto:
    """Contract-conforming ONNX graph of ``predictor`` (checked with ``onnx.checker``)."""
    import jax2onnx

    cfg = predictor.config
    counts = supported_counts(predictor)
    pairs = jnp.asarray(counts)

    def run(r_cos, z_sin, target, nfp, n_coils):
        coeffs, currents = predictor(
            r_cos[None], z_sin[None], target[None], nfp[None], n_coils[None]
        )
        coeffs, currents = coeffs[0], currents[0]
        ok = jnp.any((pairs[:, 0] == nfp) & (pairs[:, 1] == n_coils))
        poison = jnp.where(ok, 1.0, jnp.nan).astype(jnp.float32)
        coeffs, currents = coeffs * poison, currents * poison
        return coeffs[:, 0], coeffs[:, 1], coeffs[:, 2], currents

    f32, i32 = jnp.float32, jnp.int32
    proto = jax2onnx.to_onnx(
        run,
        [
            jax.ShapeDtypeStruct(BOUNDARY_SHAPE, f32),
            jax.ShapeDtypeStruct(BOUNDARY_SHAPE, f32),
            jax.ShapeDtypeStruct((4,), f32),
            jax.ShapeDtypeStruct((), i32),
            jax.ShapeDtypeStruct((), i32),
        ],
        input_names=list(INPUT_NAMES),
        output_names=list(OUTPUT_NAMES),
        model_name=f"coilgen_{cfg.kind}",
        opset=OPSET,
    )
    _widen_int_inputs(proto, ("n_field_periods", "n_coils_per_half_period"))
    if cfg.kind == "per_coil":
        _slice_to_n_coils(proto)
    helper.set_model_props(proto, {TRACKS_KEY: ",".join(supported_tracks(predictor))})
    onnx.checker.check_model(proto)
    return proto


def save_model(proto: onnx.ModelProto, path: Path | str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(proto, path)
    return path


def validate_contract(path: Path | str) -> list[str]:
    """Errors of a saved model against the leaderboard's contract check and size limit.

    Uses upstream's ``validate_onnx_contract`` (the ``leaderboard`` package is not installed, so
    the submodule is put on ``sys.path``); an empty list means the Space would accept the file.
    """
    if str(_UPSTREAM) not in sys.path:
        sys.path.append(str(_UPSTREAM))
    from leaderboard.src.backend.onnx_model import validate_onnx_contract

    errors = list(validate_onnx_contract(str(path)))
    size = Path(path).stat().st_size
    if size > MAX_BYTES:
        errors.append(f"model.onnx is {size / 2**20:.1f} MiB, over the {MAX_BYTES >> 20} MiB limit")
    return errors


def verify_export(predictor: Predictor, proto: onnx.ModelProto, r_cos, z_sin, target, nfp, n_coils):
    """Compare JAX with onnxruntime (CPU) on a batch of instances, one instance per ONNX call.

    The error of every output is ``max|jax - onnx|`` over the batch divided by that output's
    ``max|jax|`` (``currents`` are ~1e6 A, so an absolute error would be meaningless). Rows the
    graph rejects (unsupported counts) must be all NaN; ``nan_ok`` reports it.

    Returns a dict with ``rel_error`` (per output), ``ok`` (all below :data:`REL_TOL`),
    ``nan_ok``, ``n_supported`` and ``mean_time_s`` of the ONNX calls.
    """
    import onnxruntime as ort

    r_cos, z_sin, target = (np.asarray(a, np.float32) for a in (r_cos, z_sin, target))
    nfp, n_coils = np.asarray(nfp, np.int64), np.asarray(n_coils, np.int64)
    expected = [np.asarray(a) for a in predictor(r_cos, z_sin, target, nfp, n_coils)]
    expected = [expected[0][:, :, 0], expected[0][:, :, 1], expected[0][:, :, 2], expected[1]]
    session = ort.InferenceSession(proto.SerializeToString(), providers=["CPUExecutionProvider"])
    supported = set(supported_counts(predictor))
    worst = np.zeros(len(OUTPUT_NAMES))
    scale = np.array([max(float(np.abs(e).max()), 1e-30) for e in expected])
    nan_ok, n_supported, times = True, 0, []
    for i in range(len(r_cos)):
        feed = {
            "boundary_r_cos": r_cos[i],
            "boundary_z_sin": z_sin[i],
            "requirement_metrics": target[i],
            "n_field_periods": np.asarray(nfp[i], np.int64),
            "n_coils_per_half_period": np.asarray(n_coils[i], np.int64),
        }
        start = time.perf_counter()
        out = session.run(list(OUTPUT_NAMES), feed)
        times.append(time.perf_counter() - start)
        if (int(nfp[i]), int(n_coils[i])) not in supported:
            nan_ok &= all(np.isnan(o).all() for o in out)
            continue
        n_supported += 1
        for k, (exp, act) in enumerate(zip(expected, out, strict=True)):
            exp = exp[i][: int(n_coils[i])]
            if exp.shape != act.shape:
                raise ExportError(f"{OUTPUT_NAMES[k]}: ONNX shape {act.shape} != JAX {exp.shape}")
            worst[k] = max(worst[k], float(np.abs(exp - act).max()))
    rel = worst / scale
    return {
        "rel_error": dict(zip(OUTPUT_NAMES, rel.tolist(), strict=True)),
        "ok": bool((rel < REL_TOL).all()) and nan_ok,
        "nan_ok": nan_ok,
        "n_supported": n_supported,
        "mean_time_s": float(np.mean(times)),
    }


def _rename(graph: onnx.GraphProto, old: str, new: str, *, producers: bool = True) -> None:
    for node in graph.node:
        node.input[:] = [new if n == old else n for n in node.input]
        if producers:
            node.output[:] = [new if n == old else n for n in node.output]


def _widen_int_inputs(proto: onnx.ModelProto, names: tuple[str, ...]) -> None:
    """Declare int32 graph inputs as int64 (the contract) and cast them back inside the graph."""
    graph, casts = proto.graph, []
    for graph_input in graph.input:
        if graph_input.name not in names:
            continue
        narrow = f"{graph_input.name}_int32"
        _rename(graph, graph_input.name, narrow, producers=False)
        graph_input.type.tensor_type.elem_type = onnx.TensorProto.INT64
        casts.append(
            helper.make_node(
                "Cast",
                [graph_input.name],
                [narrow],
                to=onnx.TensorProto.INT32,
                name=f"{narrow}_cast",
            )
        )
    nodes = [*casts, *graph.node]
    del graph.node[:]
    graph.node.extend(nodes)


def _slice_to_n_coils(proto: onnx.ModelProto) -> None:
    """Keep the first ``n_coils_per_half_period`` rows of every output (dynamic first axis)."""
    graph = proto.graph
    graph.initializer.append(
        helper.make_tensor("coil_slice_zero", onnx.TensorProto.INT64, [1], [0])
    )
    graph.node.append(
        helper.make_node(
            "Unsqueeze",
            ["n_coils_per_half_period", "coil_slice_zero"],
            ["coil_slice_end"],
            name="coil_slice_end",
        )
    )
    for output in graph.output:
        padded = f"{output.name}_padded"
        _rename(graph, output.name, padded)
        graph.node.append(
            helper.make_node(
                "Slice",
                [padded, "coil_slice_zero", "coil_slice_end", "coil_slice_zero"],
                [output.name],
                name=f"{output.name}_coil_slice",
            )
        )
        dim = output.type.tensor_type.shape.dim[0]
        dim.ClearField("dim_value")
        dim.dim_param = "n_coils_per_half_period"
