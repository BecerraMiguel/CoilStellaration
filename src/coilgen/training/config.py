"""Typed training configs, read from YAML (``configs/baselines``, ``configs/recipes``)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import pydantic
import yaml

from coilgen.models.networks import ModelConfig


class DataConfig(pydantic.BaseModel, extra="forbid"):
    track: Literal["fixed_shape", "variable_shape"]
    rows: Literal["benchmark", "proxima", "proxima_thresholds"] = "proxima"
    """``benchmark``: every row of the track; ``proxima``: upstream's baseline filter;
    ``proxima_thresholds``: that filter minus the degenerate references still in it."""
    degenerate_weight: float = 1.0
    """Loss weight of degenerate references (``coilgen.training.data.is_degenerate``)."""
    drop_outliers: bool = True
    """Upstream's robust cut of currents and curvatures (10 robust sigmas)."""


class SupervisedConfig(pydantic.BaseModel, extra="forbid"):
    """Paper, Table 14."""

    steps: int = 600_000
    batch: int = 16
    learning_rate: float = 1e-3
    end_learning_rate: float = 1e-5
    warmup: int = 1_000
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    eval_batch: int = 256
    eval_every: int = 500
    patience: int = 100_000
    stop_at: int | None = None
    """Stop here without changing the learning-rate schedule (which is set by ``steps``)."""


class PhysicsConfig(pydantic.BaseModel, extra="forbid"):
    """Recipe of ``phanerozoic/coilstellaration-direct`` (its defaults) plus two switches."""

    fit_steps: int = 3_000
    fit_batch: int = 512
    fit_learning_rate: float = 1e-3
    steps: int = 20_000
    batch: int = 96
    learning_rate: float = 3e-4
    mu: float = 300.0
    """Weight of the three geometric penalties."""
    theta: float = 0.85
    """The field error is penalised above this share of its target."""
    margins: tuple[float, float, float] = (1.04, 1.03, 0.985)
    """Shares of the d_CC, d_CP and curvature targets where their penalties begin."""
    anchor: float = 0.02
    """Weight of the squared error to the reference coilset."""
    fresh: float = 0.0
    """Share of each batch that takes a made-up (blended) boundary."""
    move: float = 0.6
    """Largest weight of the other boundary in a blend."""
    even: Literal["none", "diag", "full"] = "none"
    """Even out the loss's pull on the outputs: their gradient is multiplied by the inverse square
    root of its running second moment (refreshed every 100 steps; off in the first 100)."""
    damp: float = 1e-3
    """With ``even: full``, the share of the largest eigenvalue added to every eigenvalue."""
    ema: float = 0.002
    eval_every: int = 1_000
    eval_rows: int = 512
    random_coil_origin: bool = False
    """D-026: shift the coils' sampling points at random every step."""
    signed_plasma_distance: bool = False
    """D-027: a coil point inside the plasma counts as a negative distance."""


class TrainConfig(pydantic.BaseModel, extra="forbid"):
    name: str
    data: DataConfig
    model: ModelConfig
    seeds: list[int] = [0, 1, 2]
    supervised: SupervisedConfig | None = None
    physics: PhysicsConfig | None = None

    @pydantic.model_validator(mode="after")
    def _one_loop(self):
        if (self.supervised is None) == (self.physics is None):
            raise ValueError("give exactly one of `supervised` and `physics`")
        return self


def load_config(path: Path | str, overrides: list[str] = ()) -> TrainConfig:
    """Read a YAML config; ``overrides`` are ``dotted.key=value`` strings (YAML values)."""
    raw = yaml.safe_load(Path(path).read_text())
    for item in overrides:
        key, value = item.split("=", 1)
        *parents, last = key.split(".")
        node = raw
        for p in parents:
            node = node.setdefault(p, {})
        node[last] = yaml.safe_load(value)
    return TrainConfig(**raw)
