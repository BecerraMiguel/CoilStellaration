from pathlib import Path

from coilgen.analysis.onnx_inspect import graph_family
from coilgen.analysis.public_results import Submission, classify, load_approach_rules


def sub(model, commit="abcdef0123", onnx="model"):
    return Submission(
        sub_id=f"{model}@{commit[:7]}:{onnx}",
        model=model,
        commit=commit,
        onnx_stem=onnx,
        submitted="2026-11-20",
        n_parameters=1,
        json_path=Path("x.json"),
        parquet_path=Path("x.parquet"),
        onnx_path=Path("x.onnx"),
        summary={},
    )


def test_rules_file_is_complete():
    rules = load_approach_rules()
    for r in rules:
        assert {"model", "family", "pure", "verified", "method", "source"} <= set(r)
        assert isinstance(r["pure"], bool)


def test_classification_examples():
    rules = load_approach_rules()
    assert classify(sub("proxima-fusion/coilstellaration-models", onnx="mlp_X"), rules)["pure"]
    assert classify(sub("phanerozoic/coilstellaration-direct", onnx="model"), rules)["pure"]
    corr = classify(sub("phanerozoic/coilstellaration-direct", onnx="corrected_variable"), rules)
    assert corr["family"] == "corrector_physics" and not corr["pure"]
    loopfree = classify(sub("Oursdesvosges/coilstellaration-phys-resnet-loopfree-fixed"), rules)
    assert loopfree["family"] == "physics_unrolled" and not loopfree["pure"]
    mart = classify(sub("mart1401/pinn-resmlp-coilstellaration", commit="3f4e9a6xx"), rules)
    assert mart["family"] == "optimizer_loop"
    assert classify(sub("someone/new-model"), rules)["family"] == "unclassified"


def test_graph_family_rules():
    base = {"n_loop": 0, "n_scan": 0, "max_db_rows": 0, "n_nodes": 120, "n_matmul": 5}
    assert graph_family(base) == "pure network"
    assert graph_family({**base, "n_matmul": 0}) == "geometric formula (no weights)"
    assert graph_family({**base, "n_nodes": 50_000}) == "physics in graph (no Loop)"
    assert graph_family({**base, "n_loop": 3}) == "optimizer (Loop)"
    assert graph_family({**base, "n_loop": 3, "max_db_rows": 53206}) == "optimizer+retrieval"
