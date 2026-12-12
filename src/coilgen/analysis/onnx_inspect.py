"""Static inspection of submitted ONNX graphs: what does the graph actually compute?

Used to classify leaderboard submissions with evidence from the file itself (independent of what
the model card claims). Counts nodes and op types **recursively** (``Loop``/``Scan``/``If``
bodies included), parameters, and the largest initializers (an embedded training database shows
up as an initializer whose leading dimension is tens of thousands of coilsets).

Heuristic signals (documented in ``docs/reports/01b_public_results.md``):

- ``n_loop + n_scan > 0`` -> iterative computation inside the graph;
- a 2-D initializer with >= 10,000 rows of >= 45 columns (one coil is 45 coefficients) ->
  embedded coilset data (retrieval), e.g. ``(53206, 225)`` = every fixed-shape training coilset;
- an MLP alone is a few hundred nodes of ``MatMul``/``Gemm``/``Add``/activations; graphs with
  thousands of nodes and no ``Loop`` evaluate geometry/physics in straight-line (unrolled) form.
  Curves can be evaluated with constant basis matrices, so the absence of ``Sin``/``Cos`` proves
  nothing.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np

TRIG_OPS = {"Sin", "Cos", "Atan", "Acos", "Asin"}
PHYSICS_HINT_OPS = {"Sqrt", "Pow", "ReduceMin", "ReduceMax", "Abs", "Div"}
CONTROL_OPS = {"Loop", "Scan", "If"}


def _walk(graph, counter: Counter) -> None:
    for node in graph.node:
        counter[node.op_type] += 1
        for attr in node.attribute:
            if attr.g is not None and len(attr.g.node) > 0:
                _walk(attr.g, counter)
            for g in attr.graphs:
                _walk(g, counter)


def _initializers(graph, out: list) -> None:
    out.extend(graph.initializer)
    for node in graph.node:
        for attr in node.attribute:
            if attr.g is not None and len(attr.g.node) > 0:
                _initializers(attr.g, out)
            for g in attr.graphs:
                _initializers(g, out)


def inspect_onnx(path: Path) -> dict:
    """Summary of one ONNX file (no inference is run)."""
    import onnx

    model = onnx.load(str(path), load_external_data=False)
    ops: Counter = Counter()
    _walk(model.graph, ops)
    inits: list = []
    _initializers(model.graph, inits)
    sizes = [int(np.prod(t.dims)) if len(t.dims) else 1 for t in inits]
    lead = [int(t.dims[0]) if len(t.dims) else 1 for t in inits]
    db_rows = [int(t.dims[0]) for t in inits if len(t.dims) == 2 and t.dims[1] >= 45]
    meta = {p.key: p.value for p in model.metadata_props}
    big = sorted(zip(sizes, [tuple(t.dims) for t in inits], strict=False), reverse=True)[:3]
    return {
        "file_mb": path.stat().st_size / 2**20,
        "opset": max(
            (o.version for o in model.opset_import if o.domain in ("", "ai.onnx")), default=0
        ),
        "n_nodes": int(sum(ops.values())),
        "n_top_nodes": len(model.graph.node),
        "n_loop": ops.get("Loop", 0),
        "n_scan": ops.get("Scan", 0),
        "n_if": ops.get("If", 0),
        "n_trig": int(sum(ops.get(o, 0) for o in TRIG_OPS)),
        "n_matmul": ops.get("MatMul", 0) + ops.get("Gemm", 0),
        "n_init_params": int(sum(sizes)),
        "max_init_rows": int(max(lead, default=0)),
        "max_db_rows": int(max(db_rows, default=0)),
        "largest_inits": "; ".join(f"{s}:{d}" for s, d in big),
        "supported_tracks": meta.get("supported_tracks", ""),
        "top_ops": ", ".join(f"{k}:{v}" for k, v in ops.most_common(8)),
    }


def graph_family(info: dict) -> str:
    """Coarse family from graph structure alone (cross-checked against model cards)."""
    iterative = info["n_loop"] + info["n_scan"] > 0
    embedded_db = info["max_db_rows"] >= 10_000
    physics = info["n_nodes"] > 1_000
    if iterative and embedded_db:
        return "optimizer+retrieval"
    if iterative:
        return "optimizer (Loop)"
    if physics:
        return "physics in graph (no Loop)"
    if info["n_matmul"] == 0:
        return "geometric formula (no weights)"
    return "pure network"
