"""Own validation split: a deterministic, stratified 5 % of the TRAIN boundaries.

The official ``eval`` split is our *test* set and is used sparingly. Model selection uses this
validation split, disjoint by boundary (like the official split) so no boundary leaks between
train and validation.

Algorithm (``make_validation_boundaries``):

1. Take the boundaries of the official ``train`` split.
2. Cell = (N_FP, has at least one ``fixed_shape`` benchmark row). N_FP drives retention and
   difficulty; the fixed-shape flag keeps the fixed track represented in proportion.
3. Within each cell, rank boundaries by ``sha256(salt + boundary_id)`` and keep the first
   ``round(fraction * n_cell)``.

The chosen ids are written to ``configs/splits/val_boundaries_<version>.txt`` (versioned in git),
so the split never changes silently if the dataset or this code changes.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from coilgen.data.config import load_data_config
from coilgen.data.tracks import benchmark_mask


def boundary_hash(boundary_id: str, salt: str) -> float:
    """Deterministic pseudo-uniform number in [0, 1) from ``sha256(salt + id)``."""
    digest = hashlib.sha256(f"{salt}{boundary_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def make_validation_boundaries(df: pd.DataFrame, fraction: float, salt: str) -> list[str]:
    """Pick the validation boundaries from a ``results`` frame (needs key + track columns)."""
    train = df[df["split"] == "train"]
    fixed = pd.Series(benchmark_mask(train, "fixed_shape"), index=train.index)
    per_boundary = pd.DataFrame(
        {
            "nfp": train.groupby("constellaration_boundary_id")["boundary.n_field_periods"].first(),
            "has_fixed": fixed.groupby(train["constellaration_boundary_id"]).any(),
        }
    )
    per_boundary["u"] = [boundary_hash(b, salt) for b in per_boundary.index]
    chosen: list[str] = []
    for _, cell in per_boundary.groupby(["nfp", "has_fixed"]):
        k = int(round(fraction * len(cell)))
        chosen.extend(cell.sort_values("u").index[:k].tolist())
    return sorted(chosen)


def write_split_file(boundary_ids: list[str], path: Path, header: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"# {line}" for line in header.splitlines()] + sorted(boundary_ids)
    path.write_text("\n".join(lines) + "\n")


def read_split_file(path: Path | None = None) -> list[str]:
    """Boundary ids of the versioned validation split (comment lines start with ``#``)."""
    path = path or load_data_config().validation_split.index_file
    return [
        line.strip()
        for line in Path(path).read_text().splitlines()
        if line.strip() and not line.startswith("#")
    ]


def assign_own_split(df: pd.DataFrame, val_boundaries: list[str] | None = None) -> np.ndarray:
    """Per-row label: ``"train"``, ``"val"`` (own validation) or ``"test"`` (official eval)."""
    val = set(val_boundaries if val_boundaries is not None else read_split_file())
    out = np.where(df["split"].astype(str) == "eval", "test", "train").astype(object)
    out[df["constellaration_boundary_id"].isin(val).to_numpy()] = "val"
    if np.any((out == "val") & (df["split"].astype(str) == "eval").to_numpy()):
        raise ValueError("validation boundaries overlap the official eval split")
    return out
