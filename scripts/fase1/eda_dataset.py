"""Phase 1, block A: EDA of the CoilStellaration dataset (no DESC needed).

Writes figures to docs/reports/figures/fase1/ and every number quoted in
docs/reports/01_eda.md to docs/reports/figures/fase1/numbers_block_a.json.

Sections: counts (tracks, strata, discrepancies), requirement/target distributions and
correlations, gauge symmetries of the stored coilsets, real multimodality, Fourier spectra,
exact no-DESC baselines (REGCOIL warm start, same-boundary retrieval), own validation split.

Usage:
    uv run python scripts/fase1/build_caches.py --regcoil   # once
    uv run python scripts/fase1/eda_dataset.py
Runtime ~5-10 min on the PC Ryzen; peak memory ~1.5 GB.
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd
from scipy import stats

from coilgen.analysis import curves, plotting
from coilgen.analysis.scoring import instance_scores, summarize
from coilgen.data import (
    SHORT_METRIC_NAMES,
    STRATA,
    TRACKS,
    assign_own_split,
    assign_stratum,
    benchmark_mask,
    coilset_index,
    load_boundaries,
    load_coilset_cache,
    load_results,
    metrics_array,
    stratum_thresholds,
    track_counts,
)

OUT = plotting.FIG_DIR / "numbers_block_a.json"
NUM: dict = {}
RNG = np.random.default_rng(0)


def section(name: str) -> None:
    print(f"\n=== {name}", flush=True)


def counts(df: pd.DataFrame) -> None:
    section("counts")
    has_desc = df["desc_coilset_id"].notna()
    has_metrics = df["desc_metrics_id"].notna()
    strat = df["benchmark/stratification"].notna()
    NUM["counts"] = {
        "rows": len(df),
        "rows_train": int((df.split == "train").sum()),
        "rows_eval": int((df.split == "eval").sum()),
        "boundaries": int(df.constellaration_boundary_id.nunique()),
        "regcoil_coilsets": int(df.regcoil_coilset_id.notna().sum()),
        "desc_coilsets": int(has_desc.sum()),
        "desc_metrics": int(has_metrics.sum()),
        "desc_without_metrics": int((has_desc & ~has_metrics).sum()),
        "rows_with_stratum": int(strat.sum()),
        "rows_without_stratum": int((~strat).sum()),
        "no_stratum_no_desc": int((~strat & ~has_desc).sum()),
        "no_stratum_with_desc": int((~strat & has_desc).sum()),
        "meets_relative_error_thresholds": int(
            df["baseline_labels/meets_relative_error_thresholds"].eq(True).sum()
        ),
        "used_for_ml_baseline": int(df["baseline_labels/used_for_ml_baseline"].eq(True).sum()),
        "variable_track_column_true_train": int(
            (df["benchmark/variable_shape_track"].eq(True) & (df.split == "train")).sum()
        ),
        "variable_track_column_true_eval": int(
            (df["benchmark/variable_shape_track"].eq(True) & (df.split == "eval")).sum()
        ),
    }
    # hypothesis test: is the paper's variable track = column & meets_relative_error_thresholds?
    meets = df["baseline_labels/meets_relative_error_thresholds"].eq(True)
    for sp in ("train", "eval"):
        m = df["benchmark/variable_shape_track"].eq(True) & (df.split == sp)
        NUM["counts"][f"variable_col_and_meets_{sp}"] = int((m & meets).sum())
    tc = track_counts(df)
    NUM["track_counts"] = tc.to_dict(orient="records")
    print(tc.to_string())
    # where do DESC coilsets without metrics live?
    x = df[has_desc & ~has_metrics]
    NUM["desc_without_metrics_cells"] = (
        x.groupby(["boundary.n_field_periods", "reqs/n_coils_per_half_period"])
        .size()
        .reset_index(name="n")
        .to_dict(orient="records")
    )
    # strata thresholds and exact reconstruction
    lo, hi = stratum_thresholds(df)
    rebuilt = assign_stratum(df["desc_metrics/normalized_field_error/mean"].to_numpy(), (lo, hi))
    col = df["benchmark/stratification"].to_numpy(dtype=object)
    agree = np.mean([(a == b) for a, b in zip(rebuilt, col, strict=True)])
    NUM["strata"] = {
        "threshold_tight_medium": lo,
        "threshold_medium_loose": hi,
        "per_stratum": df["benchmark/stratification"].value_counts().to_dict(),
        "reconstruction_agreement": float(agree),
    }
    print("strata thresholds", lo, hi, "agreement", agree)
    # cell table (benchmark rows, both splits) and DESC retention per N_FP
    bm = benchmark_mask(df, "variable_shape")
    cell = pd.crosstab(df["boundary.n_field_periods"][bm], df["reqs/n_coils_per_half_period"][bm])
    NUM["benchmark_cells"] = {str(k): v for k, v in cell.to_dict(orient="index").items()}
    ret = df.groupby("boundary.n_field_periods").agg(
        rows=("requirements_id", "size"),
        desc=("desc_coilset_id", lambda s: s.notna().sum()),
        with_metrics=("desc_metrics_id", lambda s: s.notna().sum()),
    )
    ret["desc_retention"] = ret.desc / ret.rows
    ret["benchmark_retention"] = ret.with_metrics / ret.rows
    NUM["retention_by_nfp"] = {str(k): v for k, v in ret.to_dict(orient="index").items()}
    print(ret.to_string())
    # sampled requirement ranges (inputs of the pipeline) vs benchmark targets (achieved)
    rq = {
        "d_CC": "reqs/normalized_min_coil_to_coil_distance",
        "d_CP": "reqs/normalized_min_coil_plasma_distance",
        "kappa": "reqs/normalized_max_coil_curvature",
    }
    t = metrics_array(df[bm])
    NUM["ranges"] = {
        "sampled": {k: [float(df[c].min()), float(df[c].max())] for k, c in rq.items()},
        "targets": {
            n: [float(np.nanmin(t[:, i])), float(np.nanmax(t[:, i]))]
            for i, n in enumerate(SHORT_METRIC_NAMES)
        },
        "targets_quantiles": {
            n: np.nanquantile(t[:, i], [0.01, 0.25, 0.5, 0.75, 0.99]).tolist()
            for i, n in enumerate(SHORT_METRIC_NAMES)
        },
    }
    # does DESC meet the sampled requirement? (achieved vs sampled)
    sampled = df.loc[bm, list(rq.values())].to_numpy()
    meet = {
        "d_CC": float(np.mean(t[:, 0] >= sampled[:, 0] * (1 - 1e-3))),
        "d_CP": float(np.mean(t[:, 1] >= sampled[:, 1] * (1 - 1e-3))),
        "kappa": float(np.mean(t[:, 2] <= sampled[:, 2] * (1 + 1e-3))),
    }
    ratio = {
        "d_CC": np.quantile(t[:, 0] / sampled[:, 0], [0.1, 0.5, 0.9]).tolist(),
        "d_CP": np.quantile(t[:, 1] / sampled[:, 1], [0.1, 0.5, 0.9]).tolist(),
        "kappa": np.quantile(t[:, 2] / sampled[:, 2], [0.1, 0.5, 0.9]).tolist(),
    }
    NUM["achieved_vs_sampled"] = {"fraction_meeting": meet, "ratio_quantiles": ratio}
    print("achieved vs sampled", NUM["achieved_vs_sampled"])
    NUM["reqs_categorical"] = {
        "coil_fourier_order": df["reqs/coil_fourier_order"].value_counts().to_dict(),
        "desc_x_scale_mode": df["reqs/desc_x_scale_mode"].value_counts().to_dict(),
    }


def distributions(df: pd.DataFrame, boundaries: pd.DataFrame) -> None:
    section("distributions")
    plt = plotting.plt
    bm = benchmark_mask(df, "variable_shape")
    sub = df[bm]
    t = metrics_array(sub)
    labels = ["d_CC / a", "d_CP / a", "a·κ_max", "ε_max (log10)"]
    fig, axes = plt.subplots(1, 4, figsize=(11, 2.6))
    for i, ax in enumerate(axes):
        x = np.log10(t[:, 3]) if i == 3 else t[:, i]
        bins = np.linspace(np.nanquantile(x, 0.001), np.nanquantile(x, 0.999), 50)
        for s in STRATA:
            m = (sub["benchmark/stratification"] == s).to_numpy()
            ax.hist(
                x[m], bins=bins, histtype="step", lw=1.6, color=plotting.STRATUM_COLORS[s], label=s
            )
        ax.set_title(labels[i])
        ax.set_yticks([])
    axes[0].legend(loc="upper right")
    fig.suptitle("Objetivos del benchmark por estrato (track variable_shape, train + eval)", y=1.04)
    plotting.save(fig, "a2_targets_by_stratum")

    fig, axes = plt.subplots(1, 4, figsize=(11, 2.6))
    nfp = sub["boundary.n_field_periods"].to_numpy()
    for i, ax in enumerate(axes):
        x = np.log10(t[:, 3]) if i == 3 else t[:, i]
        data = [x[nfp == k] for k in (2, 3, 4, 5)]
        ax.boxplot(
            data,
            tick_labels=["2", "3", "4", "5"],
            showfliers=False,
            widths=0.5,
            medianprops={"color": plotting.CATEGORICAL[1]},
        )
        ax.set_title(labels[i])
        ax.set_xlabel("N_FP")
    plotting.save(fig, "a2_targets_by_nfp")

    # Spearman correlations between targets, shape and boundary descriptors
    b = boundaries.loc[sub["constellaration_boundary_id"].to_numpy()]
    feats = pd.DataFrame(
        {
            "d_CC": t[:, 0],
            "d_CP": t[:, 1],
            "a·κ": t[:, 2],
            "log ε": np.log10(t[:, 3]),
            "N_FP": nfp,
            "N_C": sub["reqs/n_coils_per_half_period"].to_numpy(),
            "aspect": b["cst/aspect_ratio"].to_numpy(),
            "elong.": b["cst/max_elongation"].to_numpy(),
            "ι/N_FP": b["cst/edge_rotational_transform_over_n_field_periods"].to_numpy(),
            "L∇B": b["cst/minimum_normalized_magnetic_gradient_scale_length"].to_numpy(),
            "a/R": sub["desc_metrics/minor_radius"].to_numpy(),
        }
    )
    corr = feats.corr(method="spearman")
    NUM["spearman"] = corr.round(3).to_dict()
    fig, ax = plt.subplots(figsize=(6.2, 5))
    im = ax.imshow(corr.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=60, ha="right")
    ax.set_yticks(range(len(corr)), corr.columns)
    ax.grid(False)
    for i in range(len(corr)):
        for j in range(len(corr)):
            v = corr.iloc[i, j]
            ax.text(
                j,
                i,
                f"{v:.2f}",
                ha="center",
                va="center",
                fontsize=6.5,
                color="white" if abs(v) > 0.6 else plotting.TEXT,
            )
    fig.colorbar(im, ax=ax, shrink=0.7, label="Spearman ρ")
    ax.set_title("Correlaciones de Spearman: objetivos, forma y frontera")
    plotting.save(fig, "a2_spearman")
    print(corr.round(2).to_string())
    # per-stratum target medians
    NUM["target_medians_by_stratum"] = {
        s: np.nanmedian(t[(sub["benchmark/stratification"] == s).to_numpy()], axis=0).tolist()
        for s in STRATA
    }
    NUM["stratum_by_nfp"] = (
        pd.crosstab(nfp, sub["benchmark/stratification"], normalize="index").round(3).to_dict()
    )


def gauge(df: pd.DataFrame, desc, regcoil, cidx, ridx) -> None:
    section("gauge")
    plt = plotting.plt
    bm = benchmark_mask(df, "variable_shape")
    ids = df.loc[bm, "desc_coilset_id"].to_numpy()
    idx = np.array([cidx[c] for c in ids])
    res = {
        "sorted": [],
        "in_half_period": [],
        "orient": [],
        "theta0": [],
        "cur_spread": [],
        "orient_x_sign": [],
        "theta0_sd": [],
        "phi_frac": [],
        "cur_level": [],
        "uniform_orient": [],
        "sign_change": [],
    }
    for start in range(0, len(idx), 20000):
        chunk = np.sort(idx[start : start + 20000])
        xyz = np.asarray(desc.xyz[chunk])
        cur = desc.currents[chunk]
        nc = desc.n_coils[chunk]
        nfp = desc.n_field_periods[chunk].astype(float)
        phi = curves.centroid_toroidal_angle(xyz)
        ori = curves.orientation(xyz)
        th0 = curves.origin_poloidal_angle(xyz)
        for k in range(len(chunk)):
            n = int(nc[k])
            p = phi[k, :n]
            res["sorted"].append(bool(np.all(np.diff(p) > 0)))
            res["in_half_period"].append(bool(np.all((p > 0) & (p < np.pi / nfp[k]))))
            res["phi_frac"].extend((p / (np.pi / nfp[k])).tolist())
            res["orient"].extend(ori[k, :n].tolist())
            res["orient_x_sign"].extend((ori[k, :n] * np.sign(cur[k, :n])).tolist())
            res["theta0"].extend(th0[k, :n].tolist())
            res["theta0_sd"].append(float(stats.circstd(th0[k, :n])))
            c = cur[k, :n]
            res["cur_spread"].append(float((c.max() - c.min()) / np.abs(c).max()))
            res["uniform_orient"].append(bool(np.all(ori[k, :n] == ori[k, 0])))
            res["sign_change"].append(bool(np.any(np.sign(c) != np.sign(c[0]))))
            res["cur_level"].append(float(np.abs(c).mean() * 2 * nfp[k] * n))
    o = np.array(res["orient"])
    oxs = np.array(res["orient_x_sign"])
    th = np.array(res["theta0"])
    spread = np.array(res["cur_spread"])
    level = np.array(res["cur_level"])
    NUM["gauge_desc"] = {
        "n_coilsets": len(idx),
        "frac_coils_sorted_by_phi": float(np.mean(res["sorted"])),
        "frac_centroids_in_half_period": float(np.mean(res["in_half_period"])),
        "frac_orientation_positive": float(np.mean(o > 0)),
        "frac_orientation_times_current_sign_positive": float(np.mean(oxs > 0)),
        "theta0_circular_mean_deg": float(np.degrees(stats.circmean(th, high=np.pi, low=-np.pi))),
        "theta0_circular_std_deg": float(np.degrees(stats.circstd(th))),
        "theta0_frac_within_10deg_of_0": float(np.mean(np.abs(th) < np.radians(10))),
        "theta0_within_coilset_circstd_median_deg": float(np.degrees(np.median(res["theta0_sd"]))),
        "frac_coilsets_equal_currents_1e-9": float(np.mean(spread < 1e-9)),
        "frac_coilsets_uniform_orientation": float(np.mean(res["uniform_orient"])),
        "frac_coilsets_with_current_sign_change": float(np.mean(res["sign_change"])),
        "on_axis_B_quantiles": np.quantile(
            df.loc[bm, "desc_metrics/on_axis_average_magnetic_field"].to_numpy(), [0.01, 0.5, 0.99]
        ).tolist(),
        "current_spread_quantiles": np.quantile(spread, [0.5, 0.9, 0.99]).tolist(),
        "total_current_2NFP_NC_I_quantiles_MA": (
            np.quantile(level, [0.01, 0.5, 0.99]) / 1e6
        ).tolist(),
    }
    print(NUM["gauge_desc"])
    # REGCOIL warm starts, same statistics on a sample
    rids = df.loc[bm, "regcoil_coilset_id"].to_numpy()
    samp = np.sort(RNG.choice(len(rids), 20000, replace=False))
    ridx_s = np.sort(np.array([ridx[r] for r in rids[samp]]))
    xyz = np.asarray(regcoil.xyz[ridx_s])
    nc = regcoil.n_coils[ridx_s]
    th_r, o_r, srt = [], [], []
    phi = curves.centroid_toroidal_angle(xyz)
    ori = curves.orientation(xyz)
    th0 = curves.origin_poloidal_angle(xyz)
    for k in range(len(ridx_s)):
        n = int(nc[k])
        th_r.extend(th0[k, :n])
        o_r.extend(ori[k, :n])
        srt.append(bool(np.all(np.diff(phi[k, :n]) > 0)))
    th_r = np.array(th_r)
    NUM["gauge_regcoil_sample"] = {
        "n": len(ridx_s),
        "frac_sorted": float(np.mean(srt)),
        "frac_orientation_positive": float(np.mean(np.array(o_r) > 0)),
        "theta0_circular_std_deg": float(np.degrees(stats.circstd(th_r))),
        "frac_equal_currents": float(
            np.mean(
                np.ptp(regcoil.currents[ridx_s], axis=1)
                < 1e-9 * np.abs(regcoil.currents[ridx_s, 0])
            )
        ),
        "fourier_order_counts": {
            str(k): int(v)
            for k, v in zip(
                *np.unique(
                    (np.abs(xyz).sum(axis=(1, 2)) > 0).sum(axis=-1) // 2, return_counts=True
                ),
                strict=False,
            )
        },
    }
    print(NUM["gauge_regcoil_sample"])
    fig, axes = plt.subplots(1, 3, figsize=(11, 2.8))
    bins = np.linspace(-180, 180, 73)
    axes[0].hist(
        np.degrees(th), bins=bins, color=plotting.CATEGORICAL[0], label="DESC", density=True
    )
    axes[0].hist(
        np.degrees(th_r),
        bins=bins,
        histtype="step",
        color=plotting.CATEGORICAL[1],
        lw=1.6,
        label="REGCOIL",
        density=True,
    )
    axes[0].set_title("Origen de t: ángulo poloidal de r(0) [°]")
    axes[0].legend()
    axes[0].set_yticks([])
    axes[1].hist(res["phi_frac"], bins=60, color=plotting.CATEGORICAL[0])
    axes[1].set_title("φ del centroide / (π/N_FP)")
    axes[1].set_yticks([])
    axes[2].hist(np.log10(np.maximum(spread, 1e-6)), bins=60, color=plotting.CATEGORICAL[0])
    axes[2].set_title("log10 (máx−mín)/máx|I| por coilset")
    axes[2].set_yticks([])
    plotting.save(fig, "a3_gauge")


def multimodality(df: pd.DataFrame, desc, cidx) -> None:
    section("multimodality")
    plt = plotting.plt
    bm = benchmark_mask(df, "fixed_shape") & (df["own_split"] == "train").to_numpy()
    sub = df[bm].copy()
    t = metrics_array(sub)
    tz = np.c_[t[:, :3], np.log(t[:, 3])]
    tz = (tz - tz.mean(0)) / tz.std(0)
    sub["k"] = np.arange(len(sub))
    a = sub["desc_metrics/minor_radius"].to_numpy()
    bids = sub["constellaration_boundary_id"].unique()
    chosen = RNG.choice(bids, 300, replace=False)
    s = curves.default_s(64)
    pts_cache: dict[int, np.ndarray] = {}

    def pts(k: int) -> np.ndarray:
        if k not in pts_cache:
            i = cidx[sub["desc_coilset_id"].iloc[k]]
            c = np.asarray(desc.xyz[i, :5])
            order = np.argsort(curves.centroid_toroidal_angle(c))
            pts_cache[k] = curves.evaluate(c[order], s)
        return pts_cache[k]

    def coef(k: int, canonical: bool) -> np.ndarray:
        i = cidx[sub["desc_coilset_id"].iloc[k]]
        c = np.asarray(desc.xyz[i, :5])
        if canonical:
            c, _ = curves.canonicalize(c, desc.currents[i], 5)
        return c

    within, dreq, raw_c, can_c = [], [], [], []
    for bid in chosen:
        ks = sub.loc[sub.constellaration_boundary_id == bid, "k"].to_numpy()
        if len(ks) < 2:
            continue
        for _ in range(min(6, len(ks) * (len(ks) - 1) // 2)):
            i, j = RNG.choice(ks, 2, replace=False)
            d = curves.chamfer_distance(pts(i), pts(j)).mean() / a[i]
            within.append(d)
            dreq.append(float(np.linalg.norm(tz[i] - tz[j])))
            raw_c.append(float(np.linalg.norm(coef(i, False) - coef(j, False))))
            can_c.append(float(np.linalg.norm(coef(i, True) - coef(j, True))))
    within, dreq = np.array(within), np.array(dreq)
    # cross-boundary baseline (random pairs of different boundaries, same cell)
    across = []
    for _ in range(800):
        i, j = RNG.choice(len(sub), 2, replace=False)
        if sub.constellaration_boundary_id.iloc[i] == sub.constellaration_boundary_id.iloc[j]:
            continue
        across.append(curves.chamfer_distance(pts(i), pts(j)).mean() / a[i])
    across = np.array(across)
    rho = stats.spearmanr(dreq, within)
    near = dreq < 0.5
    NUM["multimodality"] = {
        "n_within_pairs": int(len(within)),
        "within_chamfer_over_a_quantiles": np.quantile(within, [0.1, 0.5, 0.9]).tolist(),
        "within_near_req_dist_lt_0p5_n": int(near.sum()),
        "within_near_req_chamfer_over_a_quantiles": np.quantile(
            within[near], [0.1, 0.5, 0.9]
        ).tolist()
        if near.sum() > 5
        else None,
        "across_chamfer_over_a_quantiles": np.quantile(across, [0.1, 0.5, 0.9]).tolist(),
        "spearman_reqdist_vs_chamfer": [float(rho.statistic), float(rho.pvalue)],
        "coef_dist_raw_median": float(np.median(raw_c)),
        "coef_dist_canonical_median": float(np.median(can_c)),
        "coef_dist_canonical_over_raw_median": float(np.median(np.array(can_c) / np.array(raw_c))),
    }
    print(NUM["multimodality"])
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.scatter(dreq, within, s=8, alpha=0.5, color=plotting.CATEGORICAL[0], label="misma frontera")
    q = np.quantile(across, [0.1, 0.5, 0.9])
    ax.axhspan(
        q[0], q[2], color=plotting.CATEGORICAL[1], alpha=0.12, label="fronteras distintas (p10–p90)"
    )
    ax.axhline(q[1], color=plotting.CATEGORICAL[1], lw=1.5)
    bins = np.quantile(dreq, np.linspace(0, 1, 9))
    centers, med = [], []
    for lo, hi in zip(bins[:-1], bins[1:], strict=True):
        m = (dreq >= lo) & (dreq <= hi)
        centers.append(np.median(dreq[m]))
        med.append(np.median(within[m]))
    ax.plot(centers, med, color=plotting.TEXT, lw=2, label="mediana por tramos (misma frontera)")
    ax.set_xlabel("distancia entre vectores de requisitos (estandarizada)")
    ax.set_ylabel("distancia de Chamfer media / a")
    ax.set_yscale("log")
    ax.legend(loc="lower right")
    ax.set_ylim(bottom=0.03)
    ax.set_title("Coilsets de una misma frontera vs. distancia entre requisitos")
    plotting.save(fig, "a4_multimodality")


def spectrum(df: pd.DataFrame, desc, regcoil, cidx, ridx, boundaries) -> None:
    section("spectrum")
    plt = plotting.plt
    bm = benchmark_mask(df, "variable_shape")
    samp = RNG.choice(np.flatnonzero(bm), 20000, replace=False)
    di = np.sort([cidx[c] for c in df["desc_coilset_id"].to_numpy()[samp]])
    ri = np.sort([ridx[c] for c in df["regcoil_coilset_id"].to_numpy()[samp]])

    def rms_per_n(arr, idx):
        xyz = np.asarray(arr.xyz[idx])
        e = curves.mode_energy(xyz)  # [n, coils, N+1]
        mask = np.arange(xyz.shape[1])[None, :] < arr.n_coils[idx][:, None]
        return np.sqrt((e * mask[..., None]).sum((0, 1)) / mask.sum())

    def median_amp_per_n(arr, idx):
        xyz = np.asarray(arr.xyz[idx])
        e = curves.mode_energy(xyz)
        mask = np.arange(xyz.shape[1])[None, :] < arr.n_coils[idx][:, None]
        return np.median(np.sqrt(e[mask]), axis=0)

    d_rms = rms_per_n(desc, di)
    NUM["spectrum_median_amp"] = {
        "desc": median_amp_per_n(desc, di).tolist(),
        "regcoil": median_amp_per_n(regcoil, ri).tolist(),
    }
    xs = df["reqs/desc_x_scale_mode"].to_numpy()[samp]
    di_unsorted = np.array([cidx[c] for c in df["desc_coilset_id"].to_numpy()[samp]])
    NUM["spectrum_median_amp_by_x_scale_mode"] = {
        mode: median_amp_per_n(desc, np.sort(di_unsorted[xs == mode])).tolist()
        for mode in np.unique(xs)
    }
    r_rms = rms_per_n(regcoil, ri)
    n = np.arange(len(d_rms))
    # fit exponential decay over n = 1..7
    d_med = np.array(NUM["spectrum_median_amp"]["desc"])
    r_med = np.array(NUM["spectrum_median_amp"]["regcoil"])
    slope = np.polyfit(n[1:8], np.log(d_med[1:8]), 1)[0]
    NUM["spectrum"] = {
        "desc_rms_per_n": d_rms.tolist(),
        "regcoil_rms_per_n": r_rms.tolist(),
        "desc_median_decay_factor_per_mode": float(np.exp(-slope)),
        "ess_factor": 1.2,
        "desc_rms_n7_over_n1": float(d_rms[7] / d_rms[1]),
        "regcoil_energy_frac_above_7": float((r_rms[8:] ** 2).sum() / (r_rms[1:] ** 2).sum()),
    }
    # boundary spectrum by max(|m|, |n|)
    rc = np.stack(boundaries.r_cos.to_numpy())
    zs = np.stack(boundaries.z_sin.to_numpy())
    mm = np.arange(5)[:, None] * np.ones((1, 9))
    nn = np.abs(np.arange(9) - 4)[None, :] * np.ones((5, 1))
    order = np.maximum(mm, nn).astype(int)
    b_rms = [float(np.sqrt(((rc**2 + zs**2)[:, order == q]).sum(1).mean())) for q in range(5)]
    NUM["spectrum"]["boundary_rms_by_maxmn"] = b_rms
    print(NUM["spectrum"])
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2))
    ax = axes[0]
    ax.semilogy(n[1:8], d_med[1:8], "o-", color=plotting.CATEGORICAL[0], label="DESC (mediana)")
    ax.semilogy(
        n[1:8],
        d_rms[1:8],
        "o:",
        color=plotting.CATEGORICAL[0],
        lw=1.2,
        ms=3,
        label="DESC (RMS, dominada por atípicos)",
    )
    ax.semilogy(
        np.arange(1, len(r_med)),
        r_med[1:],
        "s--",
        color=plotting.CATEGORICAL[1],
        lw=1.5,
        label="REGCOIL (mediana)",
    )
    ax.semilogy(
        n[1:8],
        d_med[1] * 1.2 ** -(n[1:8] - 1.0),
        ":",
        color=plotting.TEXT_2,
        label="1.2^-n (escalado ESS de los baselines)",
    )
    ax.set_xlabel("|n| (modo de Fourier de la bobina)")
    ax.set_ylabel("amplitud por modo y bobina [m, R = 1 m]")
    ax.legend()
    ax.set_title("Espectro de las bobinas")
    ax = axes[1]
    ax.semilogy(range(5), b_rms, "o-", color=plotting.CATEGORICAL[2], label="fronteras")
    ax.semilogy(
        range(5),
        b_rms[1] * 1.2 ** -(np.arange(5) - 1.0),
        ":",
        color=plotting.TEXT_2,
        label="1.2^-q",
    )
    ax.set_xlabel("q = máx(|m|, |n|) (modo de la frontera)")
    ax.set_ylabel("amplitud RMS [m]")
    ax.legend()
    ax.set_title("Espectro de las fronteras")
    plotting.save(fig, "a5_spectrum")


def exact_baselines(df: pd.DataFrame) -> None:
    """REGCOIL warm start and same-boundary retrieval, scored without DESC.

    Both coilsets live on the same boundary (same equilibrium), so their stored achieved metrics
    are exactly what the evaluator would compute (assuming the stored REGCOIL metrics come from
    the same metric code; see report caveat).
    """
    section("exact baselines")
    out = {}
    for track in TRACKS:
        bm = benchmark_mask(df, track)
        sub = df[bm].reset_index(drop=True)
        target = metrics_array(sub)
        reg = metrics_array(sub, "regcoil_metrics")
        nc_ok = (
            (
                sub["regcoil_metrics/n_coils_per_half_period"]
                == sub["reqs/n_coils_per_half_period"]
            ).to_numpy()
            if "regcoil_metrics/n_coils_per_half_period" in sub
            else None
        )
        sc = instance_scores(reg, target, nc_ok)
        # same-boundary retrieval: other DESC coilsets of the same boundary and coil count
        best_s = np.zeros(len(sub))
        nearest_s = np.zeros(len(sub))
        strict_any = np.zeros(len(sub), dtype=bool)
        tz = np.c_[target[:, :3], np.log(target[:, 3])]
        tz = (tz - tz.mean(0)) / tz.std(0)
        groups = sub.groupby(
            ["constellaration_boundary_id", "reqs/n_coils_per_half_period"]
        ).indices
        for ix in groups.values():
            if len(ix) < 2:
                continue
            for i in ix:
                others = ix[ix != i]
                s = instance_scores(target[others], np.repeat(target[i : i + 1], len(others), 0))
                best_s[i] = s["score"].max()
                strict_any[i] = s["strict"].any()
                j = np.argmin(((tz[others] - tz[i]) ** 2).sum(1))
                nearest_s[i] = s["score"][j]
        single = np.array(
            [
                len(groups[(b, n)]) < 2
                for b, n in zip(
                    sub.constellaration_boundary_id,
                    sub["reqs/n_coils_per_half_period"],
                    strict=True,
                )
            ]
        )
        res = {}
        for split in ("train", "eval"):
            for stratum in (*STRATA, "all"):
                m = (sub.split == split).to_numpy()
                if stratum != "all":
                    m &= (sub["benchmark/stratification"] == stratum).to_numpy()
                res[f"{split}/{stratum}"] = {
                    "n": int(m.sum()),
                    "regcoil": summarize(sc["score"][m], sc["strict"][m]),
                    "regcoil_dominant_violation_eps_frac": float(
                        np.mean(np.argmax(sc["violations"][m] / [0.1, 0.1, 0.1, 0.25], 1) == 3)
                    ),
                    "same_boundary_nearest": summarize(nearest_s[m], nearest_s[m] >= 1 - 1e-12),
                    "same_boundary_oracle_mean": float(best_s[m].mean()),
                    "same_boundary_oracle_strict": float(strict_any[m].mean()),
                    "frac_without_sibling": float(single[m].mean()),
                }
        out[track] = res
        print(track, json.dumps(res["eval/all"], indent=0)[:600])
        regv = sc["violations"]
        out[track]["regcoil_violation_medians"] = np.median(regv, 0).tolist()
    NUM["exact_baselines"] = out


def degenerate_targets(df: pd.DataFrame) -> None:
    """How many benchmark targets are physically degenerate (trivially easy or broken refs)?"""
    section("degenerate targets")
    out = {}
    for track in TRACKS:
        for split in ("train", "eval"):
            m = benchmark_mask(df, track, split=split)
            t = metrics_array(df[m])
            strat = df.loc[m, "benchmark/stratification"].to_numpy()
            flags = {
                "eps_ge_0p10": t[:, 3] >= 0.10,
                "eps_ge_0p50": t[:, 3] >= 0.50,
                "kappa_ge_10": t[:, 2] >= 10,
                "d_CC_lt_0p05": t[:, 0] < 0.05,
                "d_CP_lt_0p05": t[:, 1] < 0.05,
            }
            out[f"{track}/{split}"] = {
                k: {"all": float(v.mean()), **{s: float(v[strat == s].mean()) for s in STRATA}}
                for k, v in flags.items()
            }
    NUM["degenerate_targets"] = out
    print(json.dumps(out["fixed_shape/eval"], indent=0))


def own_split(df: pd.DataFrame) -> None:
    section("own split")
    rows = []
    for track in TRACKS:
        for sp in ("train", "val", "test"):
            m = benchmark_mask(df, track) & (df["own_split"] == sp).to_numpy()
            row = {
                "track": track,
                "own_split": sp,
                "rows": int(m.sum()),
                "boundaries": int(df.loc[m, "constellaration_boundary_id"].nunique()),
            }
            for s in STRATA:
                row[s] = int((m & (df["benchmark/stratification"] == s).to_numpy()).sum())
            rows.append(row)
    NUM["own_split"] = rows
    print(pd.DataFrame(rows).to_string())


def main() -> int:
    t0 = time.perf_counter()
    plotting.setup()
    cols = None
    df = load_results(cols)
    extra = load_results(
        ["regcoil_metrics/n_coils_per_half_period", "desc_metrics/on_axis_average_magnetic_field"]
    )
    for c in extra.columns.drop("split"):
        df[c] = extra[c].to_numpy()
    df["own_split"] = assign_own_split(df)
    boundaries = load_boundaries()
    desc = load_coilset_cache("desc")
    regcoil = load_coilset_cache("regcoil")
    cidx, ridx = coilset_index(desc), coilset_index(regcoil)
    counts(df)
    distributions(df, boundaries)
    gauge(df, desc, regcoil, cidx, ridx)
    multimodality(df, desc, cidx)
    spectrum(df, desc, regcoil, cidx, ridx, boundaries)
    exact_baselines(df)
    degenerate_targets(df)
    own_split(df)
    OUT.write_text(
        json.dumps(NUM, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
        + "\n"
    )
    print(f"\nwrote {OUT} in {time.perf_counter() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
