"""Conversion of upstream (Flax NNX) baselines to our :class:`Predictor`."""

from __future__ import annotations

import numpy as np

from coilgen.models.networks import ModelConfig
from coilgen.models.predictor import Predictor

KINDS = {"mlp": "mlp", "res_mlp": "res_mlp", "per_coil": "per_coil"}


def convert_params(kind: str, model) -> dict:
    """Weights of an upstream ``mlp``, ``res_mlp`` or ``per_coil`` module as our pytree."""

    def linear(layer):
        return {"w": np.asarray(layer.kernel[...]), "b": np.asarray(layer.bias[...])}

    def norm(layer):
        return {"scale": np.asarray(layer.scale[...]), "bias": np.asarray(layer.bias[...])}

    out = {"first": linear(model.input_layer)}
    if kind != "res_mlp":
        blocks = [linear(x) for x in model.block_linears]
        return out | {"blocks": blocks, "last": linear(model.output_layer)}
    pairs = zip(model.block_norms, model.block_linears, strict=True)
    out["blocks"] = [{"norm": norm(a), "linear": linear(b)} for a, b in pairs]
    out["coils"] = linear(model.coil_head)
    h = model.currents_head
    return out | {"currents": {"norm": norm(h.norm), "fc1": linear(h.fc1), "fc2": linear(h.fc2)}}


def from_upstream(model, meta: dict | None = None) -> Predictor:
    """An upstream single model (not an ensemble) as a :class:`Predictor`."""
    c = model.config
    kind = KINDS[c.model_kind]
    cfg = ModelConfig(
        kind=kind,
        hidden=c.hidden_dim,
        layers=c.num_layers,
        dropout=getattr(c, "dropout", 0.0),
        max_coils=c.max_coils if kind == "per_coil" else c.n_unique_coils,
        n_modes=c.n_modes_coils_max,
    )
    transform = {
        "kind": "paper",
        "req_mean": np.float32(c.requirement_metrics_means),
        "req_std": np.float32(c.requirement_metrics_stds),
        "i_mean": np.float32(c.coil_currents_mean),
        "i_std": np.float32(c.coil_currents_std),
    }
    return Predictor(cfg, transform, convert_params(kind, model), meta or {})
