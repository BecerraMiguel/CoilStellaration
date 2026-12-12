"""Exact reconstruction of the benchmark tracks and strata from the ``results`` columns.

Upstream's benchmark loader (``data_utils.load_benchmark_dataframe`` + ``load_dataframes``) keeps a
row of track ``T`` and stratum ``s`` iff

1. ``benchmark/<T>_track`` is True,
2. ``benchmark/stratification == s`` (rows without a stratum never enter the benchmark), and
3. the row has a DESC coilset and all target-metric columns are non-null (``dropna``).

Strata are tertiles of ``desc_metrics/normalized_field_error/mean`` over **all** rows with DESC
metrics (train + eval, both tracks): 163,908 rows -> 54,636 per stratum.

Verified counts (Phase 1, ``scripts/fase1/eda_dataset.py``): fixed_shape 53,206 train / 2,771 eval;
variable_shape 155,850 / 8,058, identical to the paper. The raw ``benchmark/variable_shape_track``
column is True for every DESC row (168,576 / 8,765); the difference (13,433 rows) are DESC coilsets
without DESC metrics, hence without a stratum.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd

from coilgen.data.loading import metric_source_columns

Track = Literal["fixed_shape", "variable_shape"]
Stratum = Literal["tight", "medium", "loose"]
TRACKS: tuple[Track, ...] = ("fixed_shape", "variable_shape")
STRATA: tuple[Stratum, ...] = ("tight", "medium", "loose")

FIELD_ERROR_MEAN_COLUMN = "desc_metrics/normalized_field_error/mean"
STRATUM_COLUMN = "benchmark/stratification"


def track_column(track: Track) -> str:
    return f"benchmark/{track}_track"


def benchmark_mask(
    df: pd.DataFrame,
    track: Track,
    stratum: Stratum | None = None,
    split: str | None = None,
) -> np.ndarray:
    """Boolean mask of the rows that belong to the benchmark ``track`` (and ``stratum``/``split``).

    ``stratum=None`` means all three strata (the pooled "All" view).
    """
    m = df[track_column(track)].eq(True).to_numpy()
    strat = df[STRATUM_COLUMN]
    m &= strat.notna().to_numpy() if stratum is None else strat.eq(stratum).to_numpy()
    m &= df["desc_coilset_id"].notna().to_numpy()
    m &= df[list(metric_source_columns("desc_metrics"))].notna().all(axis=1).to_numpy()
    m &= df["reqs/n_coils_per_half_period"].notna().to_numpy()
    if split is not None:
        m &= (df["split"] == split).to_numpy()
    return m


def stratum_thresholds(df: pd.DataFrame) -> tuple[float, float]:
    """Tertile edges of the reference mean field error over all rows that have it.

    Returns ``(tight/medium edge, medium/loose edge)`` as fractions (0.003064 = 0.31 %).
    """
    fe = df[FIELD_ERROR_MEAN_COLUMN].dropna().to_numpy()
    lo, hi = np.quantile(fe, [1 / 3, 2 / 3])
    return float(lo), float(hi)


def assign_stratum(field_error_mean: np.ndarray, thresholds: tuple[float, float]) -> np.ndarray:
    """Stratum label from the mean field error (NaN -> ``None``), using tertile edges."""
    fe = np.asarray(field_error_mean, dtype=float)
    out = np.full(fe.shape, None, dtype=object)
    out[fe <= thresholds[0]] = "tight"
    out[(fe > thresholds[0]) & (fe <= thresholds[1])] = "medium"
    out[fe > thresholds[1]] = "loose"
    return out


def track_counts(df: pd.DataFrame) -> pd.DataFrame:
    """Rows per (track, split, stratum), plus the pooled "all" view."""
    rows = []
    for track in TRACKS:
        for split in ("train", "eval"):
            row = {"track": track, "split": split}
            for stratum in STRATA:
                row[stratum] = int(benchmark_mask(df, track, stratum, split).sum())
            row["all"] = int(benchmark_mask(df, track, None, split).sum())
            rows.append(row)
    return pd.DataFrame(rows)
