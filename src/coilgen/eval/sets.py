"""Evaluation sets of each benchmark track.

- ``test``: the official eval split, in ``benchmark_instances`` order. Use sparingly and log every
  use in the journal; never for model selection.
- ``val-full``: every row of our own validation boundaries (``coilgen.data.splits``).
- ``dev-300``: 300 rows of ``val-full`` (120 tight, 120 medium, 60 loose), small enough for DESC.
  Its ids are versioned in ``configs/splits/dev300_<track>_v1.txt``.

``dev-300`` selection (:func:`make_dev300`), per stratum: the quota is shared among the (N_FP, N_C)
cells in proportion to their rows (at least one row per cell); inside a cell, rows are ordered by
``sha256(salt + boundary_id)``, then ``sha256(salt + requirements_id)``, and taken at a constant
step (systematic sampling). A boundary thus contributes in proportion to its rows, never more than
its share rounded up. One row per boundary would spread them further, but it over-represents
boundaries with few rows and moves the mean targets by 0.2-0.35 standard deviations on fixed_shape.
``EvalSet.weights`` undo the oversampling: each row stands for the ``val-full`` rows of its
(stratum, cell), so weighted averages have the natural proportions of both.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as pads

from coilgen.analysis.public_results import benchmark_instances
from coilgen.data import (
    TRACKS,
    benchmark_mask,
    load_boundaries,
    load_data_config,
    load_results,
    metrics_array,
    read_split_file,
)
from coilgen.data.config import REPO_ROOT
from coilgen.data.splits import boundary_hash, write_split_file

SETS = ("dev-300", "val-full", "test")
DEV300_VERSION = "v1"
DEV300_SALT = "coilgen-dev300-v1"
DEV300_QUOTA = {"tight": 120, "medium": 120, "loose": 60}

ID, BOUNDARY = "requirements_id", "constellaration_boundary_id"
NFP, NC, STRATUM = (
    "boundary.n_field_periods",
    "reqs/n_coils_per_half_period",
    "benchmark/stratification",
)
STRATUM_ORDER = ("loose", "medium", "tight")  # same as the official evaluator


@dataclass(frozen=True)
class EvalSet:
    """``n`` benchmark instances as aligned arrays.

    Attributes:
        rows: ``results`` rows (reset index).
        r_cos, z_sin: boundary coefficients ``[n, 5, 9]`` in metres.
        targets: ``[n, 4]`` in ``METRIC_NAMES`` order.
        weights: ``[n]``, mean 1 (all ones unless the set is ``dev-300``).
    """

    name: str
    track: str
    rows: pd.DataFrame
    r_cos: np.ndarray
    z_sin: np.ndarray
    targets: np.ndarray
    nfp: np.ndarray
    n_coils: np.ndarray
    stratum: np.ndarray
    boundary_id: np.ndarray
    weights: np.ndarray

    def __len__(self) -> int:
        return len(self.rows)

    @property
    def requirements_id(self) -> np.ndarray:
        return self.rows[ID].to_numpy()

    def take(self, index: np.ndarray) -> EvalSet:
        """The instances at positions ``index`` (weights renormalised to mean 1)."""
        w = self.weights[index]
        arrays = ("r_cos", "z_sin", "targets", "nfp", "n_coils", "stratum", "boundary_id")
        return replace(
            self,
            rows=self.rows.iloc[index].reset_index(drop=True),
            weights=w / w.mean(),
            **{a: getattr(self, a)[index] for a in arrays},
        )

    def subset(self, n: int) -> EvalSet:
        """``n`` instances chosen by hash (nested: a larger ``n`` adds rows), in set order."""
        if n >= len(self):
            return self
        u = [boundary_hash(r, "coilgen-subset") for r in self.requirements_id]
        return self.take(np.sort(np.argsort(u)[:n]))


def _own_validation_rows(track: str) -> pd.DataFrame:
    val = pads.field(BOUNDARY).isin(read_split_file())
    df = load_results(split="train", filter_expr=val)
    df = df[benchmark_mask(df, track)]
    order = pd.Categorical(df[STRATUM], STRATUM_ORDER).codes
    return (
        df.assign(_s=order).sort_values(["_s", BOUNDARY, ID], ignore_index=True).drop(columns="_s")
    )


def _cell_quota(sizes: np.ndarray, total: int) -> np.ndarray:
    """Share ``total`` among cells in proportion to ``sizes`` (>= 1 each, largest remainder)."""
    if total >= sizes.sum():
        return sizes.copy()
    if total < len(sizes):
        raise ValueError(f"{total} rows cannot cover {len(sizes)} cells")
    share = total * sizes / sizes.sum()
    quota = np.maximum(np.floor(share).astype(int), 1)
    while quota.sum() != total:
        gap = share - quota
        if quota.sum() < total:
            quota[np.argmax(np.where(quota < sizes, gap, -np.inf))] += 1
        else:
            quota[np.argmin(np.where(quota > 1, gap, np.inf))] -= 1
    return quota


def make_dev300(
    rows: pd.DataFrame, quota: dict[str, int] | None = None, salt: str = DEV300_SALT
) -> list[str]:
    """Choose the ``dev-300`` ids among the validation ``rows`` of one track (see module doc)."""
    rows = rows.assign(
        _b=[boundary_hash(b, salt) for b in rows[BOUNDARY]],
        _u=[boundary_hash(r, salt) for r in rows[ID]],
    ).sort_values(["_b", "_u"])
    chosen: list[str] = []
    for stratum, total in (quota or DEV300_QUOTA).items():
        cells = [g[ID] for _, g in rows[rows[STRATUM] == stratum].groupby([NFP, NC])]
        for ids, k in zip(cells, _cell_quota(np.array([*map(len, cells)]), total), strict=True):
            chosen += ids.iloc[((np.arange(k) + 0.5) * len(ids) / k).astype(int)].tolist()
    return sorted(chosen)


def dev300_path(track: str) -> Path:
    return REPO_ROOT / "configs" / "splits" / f"dev300_{track}_{DEV300_VERSION}.txt"


def write_dev300(track: str) -> list[str]:
    """Generate and write the versioned id file of ``track``."""
    ids = make_dev300(_own_validation_rows(track))
    d = load_data_config().coilstellaration
    quota = ", ".join(f"{n} {s}" for s, n in DEV300_QUOTA.items())
    header = (
        f"coilgen dev-300 set {DEV300_VERSION}, track {track}: {len(ids)} requirements_id\n"
        f"of the own validation split (val_boundaries_v1.txt): {quota};\n"
        "systematic sample per (N_FP, N_C) cell of the rows ordered by boundary and row\n"
        f"hash, sha256('{DEV300_SALT}' + id). Generated by coilgen.eval.sets.write_dev300.\n"
        f"Dataset {d.repo}@{d.revision[:7]}."
    )
    write_split_file(ids, dev300_path(track), header)
    return ids


def natural_weights(full: pd.DataFrame, sample: pd.DataFrame) -> np.ndarray:
    """Weight (mean 1) of each ``sample`` row: rows of ``full`` per sampled row of its group."""
    keys = [STRATUM, NFP, NC]
    ratio = full.groupby(keys, observed=True).size() / sample.groupby(keys, observed=True).size()
    w = ratio.loc[pd.MultiIndex.from_frame(sample[keys])].to_numpy(float)
    return w / w.mean()


def load_eval_set(name: str, track: str) -> EvalSet:
    """One of :data:`SETS` for ``track``."""
    if track not in TRACKS:
        raise ValueError(f"unknown track {track!r}; expected one of {TRACKS}")
    weights = None
    if name == "test":
        rows = benchmark_instances(track)
    elif name == "val-full":
        rows = _own_validation_rows(track)
    elif name == "dev-300":
        full = _own_validation_rows(track)
        ids = read_split_file(dev300_path(track))
        rows = full[full[ID].isin(ids)].reset_index(drop=True)
        if len(rows) != len(ids):
            raise ValueError(f"{len(ids) - len(rows)} ids of {dev300_path(track)} not in the data")
        weights = natural_weights(full, rows)
    else:
        raise ValueError(f"unknown evaluation set {name!r}; expected one of {SETS}")
    b = load_boundaries(rows[BOUNDARY])
    if not b["is_stellarator_symmetric"].all():
        raise ValueError("non-stellarator-symmetric boundaries are not supported")
    return EvalSet(
        name=name,
        track=track,
        rows=rows,
        r_cos=np.stack(b["r_cos"].to_list()),
        z_sin=np.stack(b["z_sin"].to_list()),
        targets=metrics_array(rows),
        nfp=rows[NFP].to_numpy(int),
        n_coils=rows[NC].to_numpy(int),
        stratum=rows[STRATUM].to_numpy(str).astype(object),
        boundary_id=rows[BOUNDARY].to_numpy(),
        weights=np.ones(len(rows)) if weights is None else weights,
    )
