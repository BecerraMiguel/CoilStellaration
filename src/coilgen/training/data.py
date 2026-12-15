"""Training arrays of a track: own train/validation rows only (never the official eval split)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from coilgen.data import (
    STRATA,
    assign_own_split,
    benchmark_mask,
    coilset_index,
    load_boundaries,
    load_coilset_cache,
    load_results,
    metrics_array,
)
from coilgen.training.config import DataConfig

FILTER_COLUMN = {
    "fixed_shape": "baseline_labels/used_for_ml_baseline",
    "variable_shape": "baseline_labels/meets_relative_error_thresholds",
}


@dataclass
class Rows:
    """``n`` (boundary, target, reference coilset) rows. Boundaries are stored once."""

    requirements_id: np.ndarray
    r_cos: np.ndarray  # [n_boundaries, 5, 9], metres
    z_sin: np.ndarray
    boundary: np.ndarray  # [n] index into r_cos/z_sin
    target: np.ndarray  # [n, 4] METRIC_NAMES order
    coeffs: np.ndarray  # [n, K, 3, 15], metres
    currents: np.ndarray  # [n, K], amperes
    nfp: np.ndarray
    n_coils: np.ndarray
    stratum: np.ndarray  # index into STRATA
    weight: np.ndarray

    def __len__(self) -> int:
        return len(self.boundary)

    def take(self, idx) -> Rows:
        shared = ("r_cos", "z_sin")
        return Rows(**{k: v if k in shared else v[idx] for k, v in vars(self).items()})


def is_degenerate(target: np.ndarray) -> np.ndarray:
    """Failed reference optimisations (journal, entry 10): coils on the plasma or on each other,
    kinks, or a field error above 50 %."""
    cc, cp, kappa, eps = np.asarray(target).T
    return (cp < 0.05) | (cc < 0.02) | (kappa >= 10) | (eps >= 0.5)


def robust_mean_std(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Median and normal-consistent interquartile range along axis 0 (as upstream)."""
    q25, median, q75 = np.nanpercentile(x, [25, 50, 75], axis=0)
    return median, np.maximum((q75 - q25) / 1.3489795003921634, 1e-8)


def load_rows(cfg: DataConfig, split: str, max_coils: int) -> Rows:
    """Rows of the own ``"train"`` or ``"val"`` split selected by ``cfg.rows``."""
    if split not in ("train", "val"):
        raise ValueError(f"training code reads only the own train/val splits, not {split!r}")
    df = load_results()
    keep = benchmark_mask(df, cfg.track, split="train") & (assign_own_split(df) == split)
    if cfg.rows != "benchmark":
        keep &= df[FILTER_COLUMN[cfg.track]].eq(True).to_numpy()
    df = df[keep]
    target = metrics_array(df)
    bad = is_degenerate(target)
    if cfg.rows == "proxima_thresholds":
        df, target, bad = df[~bad], target[~bad], bad[~bad]
    cache = load_coilset_cache("desc")
    index = coilset_index(cache)
    pos = np.array([index[i] for i in df["desc_coilset_id"]])
    order = np.argsort(pos)  # sequential reads of the memory map
    inverse = np.argsort(order)
    coeffs = np.asarray(cache.xyz[pos[order], :max_coils], np.float32)[inverse]
    currents = np.asarray(cache.currents[pos[order], :max_coils], np.float32)[inverse]
    ids, boundary = np.unique(df["constellaration_boundary_id"], return_inverse=True)
    b = load_boundaries(ids)
    return Rows(
        requirements_id=df["requirements_id"].to_numpy(),
        r_cos=np.stack(b["r_cos"].to_list()).astype(np.float32),
        z_sin=np.stack(b["z_sin"].to_list()).astype(np.float32),
        boundary=boundary.astype(np.int32),
        target=target.astype(np.float32),
        coeffs=coeffs,
        currents=currents,
        nfp=df["boundary.n_field_periods"].to_numpy(np.int32),
        n_coils=df["reqs/n_coils_per_half_period"].to_numpy(np.int32),
        stratum=df["benchmark/stratification"].map(STRATA.index).to_numpy(np.int32),
        weight=np.where(bad, cfg.degenerate_weight, 1.0).astype(np.float32),
    )


def coil_mask(rows: Rows) -> np.ndarray:
    return np.arange(rows.currents.shape[1]) < rows.n_coils[:, None]


def paper_transform(train: Rows) -> dict:
    """Scalings of the paper's baselines (robust statistics of the training rows)."""
    per_radius = train.currents / train.r_cos[train.boundary, 0, 4][:, None]
    i_mean, i_std = robust_mean_std(per_radius[coil_mask(train)])
    req_mean, req_std = robust_mean_std(train.target)
    return {
        "kind": "paper",
        "req_mean": req_mean.astype(np.float32),
        "req_std": req_std.astype(np.float32),
        "i_mean": np.float32(i_mean),
        "i_std": np.float32(i_std),
    }


def inliers(rows: Rows, reference: Rows, max_deviation: float = 10.0) -> np.ndarray:
    """Upstream's outlier cut: currents and curvature within 10 robust sigmas of ``reference``."""

    def currents(r):
        return r.currents / r.r_cos[r.boundary, 0, 4][:, None]

    i_mean, i_std = robust_mean_std(currents(reference)[coil_mask(reference)])
    ok = np.abs(currents(rows) - i_mean) <= max_deviation * i_std
    keep = (ok | ~coil_mask(rows)).all(1)
    k_mean, k_std = robust_mean_std(reference.target[:, 2])
    return keep & (np.abs(rows.target[:, 2] - k_mean) <= max_deviation * k_std)


def standard_transform(train: Rows) -> dict:
    """Per-feature and per-coefficient standardisation (``direct`` recipe, fixed shape only)."""
    b = train.boundary
    raw = np.concatenate(
        [
            train.r_cos.reshape(len(train.r_cos), -1)[b],
            train.z_sin.reshape(len(train.z_sin), -1)[b],
            np.log(train.target),
        ],
        1,
    ).astype(np.float64)
    std = raw.std(0)
    pick = np.flatnonzero(std > 1e-9)
    c, i = train.coeffs.astype(np.float64), train.currents.astype(np.float64)
    out = {
        "x_mean": raw.mean(0)[pick],
        "x_std": std[pick],
        "c_mean": c.mean(0),
        "c_std": np.maximum(c.std(0), 1e-6),
        "i_mean": i.mean(0),
        "i_std": np.maximum(i.std(0), 1.0),
    }
    return {"kind": "standard", "pick": pick, **{k: v.astype(np.float32) for k, v in out.items()}}
