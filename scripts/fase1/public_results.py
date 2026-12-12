"""Phase 1, block B: study of the public per-instance leaderboard results.

Source: proxima-fusion/coilstellaration-bench-results at the revision pinned in configs/data.yaml.
These are eval-split instances: ANALYSIS ONLY (never training data, never used to tune anything
that will be trained). Classification of approaches: configs/fase1/public_approaches.yaml
(model cards at the submitted commit + static ONNX inspection).

Writes figures to docs/reports/figures/fase1/ (b*_*.png), the approach table to
docs/reports/figures/fase1/approaches_table.md and every number quoted in
docs/reports/01b_public_results.md to docs/reports/figures/fase1/numbers_block_b.json.

Usage:
    uv run python scripts/fase1/public_results.py            # ~3-5 min, < 1.5 GB RAM
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd
from scipy import stats

from coilgen.analysis import plotting
from coilgen.analysis import public_results as pr
from coilgen.analysis.onnx_inspect import graph_family, inspect_onnx
from coilgen.data import load_boundaries, load_data_config, load_results, local_path

OUT = plotting.FIG_DIR / "numbers_block_b.json"
NUM: dict = {}
RNG = np.random.default_rng(0)
V = ["v/d_CC", "v/d_CP", "v/kappa", "v/eps"]
ALPHA = np.array([0.1, 0.1, 0.1, 0.25])
FAMILY_ORDER = [
    "trivial_geometry",
    "paper_baseline_mse",
    "pure_supervised",
    "pure_physics_loss",
    "heuristic_geometry",
    "corrector_physics",
    "physics_unrolled",
    "optimizer_unrolled",
    "optimizer_loop",
    "optimizer_retrieval",
    "generative_plus_optimizer",
]
FAMILY_LABEL = {
    "trivial_geometry": "círculos (sin aprendizaje)",
    "paper_baseline_mse": "baselines del paper (MSE)",
    "pure_supervised": "puro supervisado",
    "pure_physics_loss": "puro + pérdida física",
    "heuristic_geometry": "heurística geométrica",
    "corrector_physics": "corrector (física, sin bucle)",
    "physics_unrolled": "física desenrollada",
    "optimizer_unrolled": "optimizador desenrollado",
    "optimizer_loop": "optimizador (Loop)",
    "optimizer_retrieval": "optimizador + retrieval",
    "generative_plus_optimizer": "generativo + optimizador",
}
FAMILY_COLOR = dict(
    zip(
        FAMILY_ORDER,
        [
            "#666666",
            "#84b9f3",
            "#257de0",
            "#1757ac",
            "#f2a600",
            "#ee7fac",
            "#00b894",
            "#008a17",
            "#f47230",
            "#ec4647",
            "#6a4ce2",
        ],
        strict=True,
    )
)


def section(name: str) -> None:
    print(f"\n=== {name}", flush=True)


def build_catalog() -> pd.DataFrame:
    """One row per submission: identity, classification, ONNX inspection, official aggregates."""
    section("catalog")
    subs = pr.list_submissions(pr.results_root(download_onnx=True))
    rules = pr.load_approach_rules()
    insp_path = local_path("public_results", "onnx_inspection.csv")
    if insp_path.exists():
        insp = pd.read_csv(insp_path).set_index("sub_id")
    else:
        rows = []
        for s in subs:
            info = inspect_onnx(s.onnx_path)
            info["sub_id"] = s.sub_id
            rows.append(info)
        insp = pd.DataFrame(rows).set_index("sub_id")
        insp.to_csv(insp_path)
    rows = []
    for s in subs:
        c = pr.classify(s, rules)
        info = insp.loc[s.sub_id].to_dict()
        info["graph_family"] = graph_family(info)
        rows.append(
            {
                "sub_id": s.sub_id,
                "model": s.model,
                "commit": s.commit[:7],
                "onnx": s.onnx_stem,
                "submitted": s.submitted[:10],
                "n_parameters": s.n_parameters,
                **c,
                **info,
            }
        )
    cat = pd.DataFrame(rows).set_index("sub_id")
    summ = pr.summary_table(subs).set_index(["sub_id", "track"])
    NUM["n_submissions"] = len(cat)
    NUM["n_model_repos"] = int(cat.model.nunique())
    NUM["n_users"] = int(cat.model.str.split("/").str[0].nunique())
    NUM["family_counts"] = cat.family.value_counts().to_dict()
    NUM["pure_count"] = int(cat.pure.eq(True).sum())
    NUM["unclassified"] = cat.index[cat.family == "unclassified"].tolist()
    # consistency check: card-based "pure" vs graph structure
    incons = cat[
        (cat.pure.eq(True))
        & (
            cat.graph_family.isin(
                ["optimizer (Loop)", "optimizer+retrieval", "physics in graph (no Loop)"]
            )
        )
    ]
    NUM["pure_but_graph_says_physics"] = incons.index.tolist()
    print(cat.family.value_counts())
    return cat, summ


def approaches_table(cat: pd.DataFrame, summ: pd.DataFrame) -> None:
    """Markdown table: one row per (model repo, family) with best official numbers and sources."""
    rows = []
    for (model, fam), g in cat.groupby(["model", "family"], sort=False):
        best = None
        for sid in g.index:
            if (sid, "fixed_shape") in summ.index:
                r = summ.loc[(sid, "fixed_shape")]
                if best is None or r["strict"] > best[1]["strict"]:
                    best = (sid, r)
        var_best = max(
            (
                summ.loc[(sid, "variable_shape"), "strict"]
                for sid in g.index
                if (sid, "variable_shape") in summ.index
            ),
            default=np.nan,
        )
        first = g.iloc[0]
        rows.append(
            {
                "Modelo (repo HF)": f"`{model}`",
                "Envíos": len(g),
                "Familia": FAMILY_LABEL.get(fam, fam),
                "Puro (Track A)": "sí" if first.pure else "no",
                "Mejor strict fixed": f"{best[1]['strict']:.3f}" if best else "—",
                "S̄ fixed": f"{best[1]['mean']:.3f}" if best else "—",
                "strict tight": f"{best[1]['strict_tight']:.3f}" if best else "—",
                "strict variable": "—" if np.isnan(var_best) else f"{var_best:.3f}",
                "t (ms)": f"{1e3 * best[1]['time_mean_s']:.0f}"
                if best and best[1]["time_mean_s"]
                else "—",
                "Loop/nodos ONNX": f"{int(g.n_loop.max())}/{int(g.n_nodes.max()):,}",
                "Método (resumen)": first.method,
                "Fuente": first.source,
                "Verificado": first.verified,
            }
        )
    tab = pd.DataFrame(rows).sort_values("Mejor strict fixed")
    path = plotting.FIG_DIR / "approaches_table.md"
    path.write_text(tab.to_markdown(index=False) + "\n")
    print(f"wrote {path}")


def panels(cat: pd.DataFrame, summ: pd.DataFrame, track: str) -> dict[str, list[str]]:
    """De-duplicated panels: the best-strict submission per (model repo, ONNX family)."""
    have = [sid for sid in cat.index if (sid, track) in summ.index]
    df = cat.loc[have].copy()
    df["strict"] = [summ.loc[(sid, track), "strict"] for sid in have]
    df["key"] = df.model + "|" + df.family
    best = df.sort_values("strict", ascending=False).groupby("key").head(1)
    out = {
        "pure": best.index[best.pure.eq(True) & (best.family != "trivial_geometry")].tolist(),
        "hybrid": best.index[best.pure.eq(False)].tolist(),
        "all": best.index.tolist(),
    }
    # Proxima baselines: keep the best per model kind instead of one overall
    prox = df[df.model.str.startswith("proxima-fusion")].copy()
    prox["kind"] = prox.onnx.str.replace(r"_D[A-Za-z0-9]+$", "", regex=True)
    prox_best = prox.sort_values("strict", ascending=False).groupby("kind").head(1).index.tolist()
    out["pure"] = sorted(set(out["pure"]) - set(prox.index) | set(prox_best))
    return out


def instance_frame(track: str, cat: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Wide matrices instance x submission for strict and score, plus instance features."""
    mt = pr.master_table(track)
    strict = mt.pivot(index="instance", columns="sub_id", values="strictly_feasible").astype(bool)
    bi = pr.benchmark_instances(track)
    return mt, strict, bi


def difficulty(track: str, cat, summ, mt, strict, bi, boundaries) -> pd.DataFrame:
    section(f"difficulty {track}")
    plt = plotting.plt
    pnl = panels(cat, summ, track)
    NUM[f"{track}/panels"] = {k: len(v) for k, v in pnl.items()}
    NUM[f"{track}/panel_members"] = pnl
    inst = bi[
        [
            "instance",
            "constellaration_boundary_id",
            "benchmark/stratification",
            "boundary.n_field_periods",
            "reqs/n_coils_per_half_period",
            "desc_metrics/minor_radius",
        ]
    ].copy()
    for c in [c for c in bi.columns if c.startswith("t/")]:
        inst[c] = bi[c].to_numpy()
    inst["solve_pure"] = strict[pnl["pure"]].mean(1).to_numpy()
    inst["solve_hybrid"] = strict[pnl["hybrid"]].mean(1).to_numpy()
    inst["any_pure"] = strict[pnl["pure"]].any(axis=1).to_numpy()
    inst["any_hybrid"] = strict[pnl["hybrid"]].any(axis=1).to_numpy()
    inst["any_all"] = strict.any(axis=1).to_numpy()
    inst["n_solvers_all"] = strict.sum(axis=1).to_numpy()
    b = boundaries.loc[inst.constellaration_boundary_id]
    inst["L_gradB"] = b["cst/minimum_normalized_magnetic_gradient_scale_length"].to_numpy()
    inst["aspect"] = b["cst/aspect_ratio"].to_numpy()
    inst["elongation"] = b["cst/max_elongation"].to_numpy()
    inst["iota"] = b["cst/edge_rotational_transform_over_n_field_periods"].to_numpy()
    # circle baseline solves
    circ = [s for s in strict.columns if "circle-baseline" in s and s.endswith(":model")]
    inst["circle_strict"] = strict[circ[0]].to_numpy() if circ else False
    hard = ~inst.any_all
    NUM[f"{track}/difficulty"] = {
        "n_instances": len(inst),
        "frac_solved_by_nobody": float(hard.mean()),
        "n_solved_by_nobody": int(hard.sum()),
        "frac_solved_by_any_pure": float(inst.any_pure.mean()),
        "frac_solved_by_any_hybrid": float(inst.any_hybrid.mean()),
        "frac_solved_by_circle": float(inst.circle_strict.mean()),
        "pure_solve_rate_by_stratum": inst.groupby("benchmark/stratification")
        .solve_pure.mean()
        .to_dict(),
        "hybrid_solve_rate_by_stratum": inst.groupby("benchmark/stratification")
        .solve_hybrid.mean()
        .to_dict(),
        "any_pure_by_stratum": inst.groupby("benchmark/stratification").any_pure.mean().to_dict(),
        "nobody_by_stratum": (~inst.groupby("benchmark/stratification").any_all.mean()).to_dict()
        if False
        else (1 - inst.groupby("benchmark/stratification").any_all.mean()).to_dict(),
        "circle_by_stratum": inst.groupby("benchmark/stratification")
        .circle_strict.mean()
        .to_dict(),
    }
    if track == "variable_shape":
        NUM[f"{track}/difficulty"]["pure_solve_rate_by_nfp"] = (
            inst.groupby("boundary.n_field_periods").solve_pure.mean().to_dict()
        )
        NUM[f"{track}/difficulty"]["hybrid_solve_rate_by_nfp"] = (
            inst.groupby("boundary.n_field_periods").solve_hybrid.mean().to_dict()
        )
        NUM[f"{track}/difficulty"]["pure_solve_rate_by_nc"] = (
            inst.groupby("reqs/n_coils_per_half_period").solve_pure.mean().to_dict()
        )
    # Spearman of pure solve rate with features
    feats = [
        "t/min_normalized_coil_to_coil_distance",
        "t/min_normalized_coil_to_plasma_distance",
        "t/max_normalized_coil_curvature",
        "t/max_normalized_field_error",
        "L_gradB",
        "aspect",
        "elongation",
        "iota",
        "desc_metrics/minor_radius",
    ]
    if track == "variable_shape":
        feats += ["boundary.n_field_periods", "reqs/n_coils_per_half_period"]
    NUM[f"{track}/spearman_solve_pure"] = {
        f: float(stats.spearmanr(inst[f], inst.solve_pure).statistic) for f in feats
    }
    NUM[f"{track}/spearman_solve_hybrid"] = {
        f: float(stats.spearmanr(inst[f], inst.solve_hybrid).statistic) for f in feats
    }
    # logistic model: can features predict whether ANY pure model solves the instance?
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold

    X = inst[feats].to_numpy(dtype=float)
    X[:, 3] = np.log(X[:, 3])
    X = (X - X.mean(0)) / X.std(0)
    y = inst.any_pure.to_numpy()
    groups = inst.constellaration_boundary_id.to_numpy()
    auc_feat, auc_strat = [], []
    strat_code = (
        inst["benchmark/stratification"].map({"tight": 0, "medium": 1, "loose": 2}).to_numpy()
    )
    for tr, te in GroupKFold(5).split(X, y, groups):
        m = LogisticRegression(max_iter=2000).fit(X[tr], y[tr])
        auc_feat.append(roc_auc_score(y[te], m.predict_proba(X[te])[:, 1]))
        auc_strat.append(roc_auc_score(y[te], strat_code[te]))
    coef = LogisticRegression(max_iter=2000).fit(X, y).coef_[0]
    NUM[f"{track}/predict_any_pure"] = {
        "auc_features_groupcv": float(np.mean(auc_feat)),
        "auc_stratum_only": float(np.mean(auc_strat)),
        "std_coefs": dict(zip(feats, coef.round(3).tolist(), strict=True)),
    }
    print(json.dumps(NUM[f"{track}/difficulty"], indent=0)[:1500])
    print(NUM[f"{track}/predict_any_pure"])

    # figure: solve-rate distributions and strata
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3))
    bins = np.linspace(0, 1, 21)
    for ax, col, title in (
        (axes[0], "solve_pure", "Panel puro"),
        (axes[1], "solve_hybrid", "Panel híbrido"),
    ):
        for s in ("tight", "medium", "loose"):
            m = (inst["benchmark/stratification"] == s).to_numpy()
            ax.hist(
                inst[col][m],
                bins=bins,
                histtype="step",
                lw=1.6,
                color=plotting.STRATUM_COLORS[s],
                label=s,
            )
        ax.set_xlabel("fracción del panel que la resuelve (strict)")
        ax.set_title(f"{title} ({len(pnl['pure' if col == 'solve_pure' else 'hybrid'])} modelos)")
        ax.set_yscale("log")
    axes[0].legend()
    ax = axes[2]
    x = np.log10(inst["t/max_normalized_field_error"])
    q = np.quantile(x, np.linspace(0, 1, 11))
    cen = [(a + b) / 2 for a, b in zip(q[:-1], q[1:], strict=True)]
    for col, lab, colr in (
        ("solve_pure", "puro", plotting.CATEGORICAL[0]),
        ("solve_hybrid", "híbrido", plotting.CATEGORICAL[1]),
        ("circle_strict", "círculos", "#666666"),
    ):
        ys = [inst[col][(x >= a) & (x <= b)].mean() for a, b in zip(q[:-1], q[1:], strict=True)]
        ax.plot(cen, ys, "o-", color=colr, label=lab, ms=4)
    ax.axvline(np.log10(0.003064), color=plotting.AXIS, ls=":")
    ax.axvline(np.log10(0.012538), color=plotting.AXIS, ls=":")
    ax.set_xlabel("log10 ε_max objetivo")
    ax.set_ylabel("tasa media de resolución")
    ax.set_title("Dificultad vs. objetivo de error de campo")
    ax.legend()
    plotting.save(fig, f"b1_difficulty_{track}")
    return inst, pnl


def circle_intersections(track: str, inst: pd.DataFrame, boundaries: pd.DataFrame) -> None:
    """Does the 0.3 R0 circle of the circle baseline cut through the plasma cross-section?

    In the coil's plane (toroidal angle phi_i) the circle is centred at (R0, 0): it crosses the
    boundary if some boundary point of that cross-section is farther than 0.3 R0 from the centre.
    """
    from coilgen.analysis import surface

    cuts = []
    for _, r in inst.iterrows():
        bb = boundaries.loc[r.constellaration_boundary_id]
        nfp, nc = int(r["boundary.n_field_periods"]), int(r["reqs/n_coils_per_half_period"])
        phi = (np.arange(nc) + 0.5) * np.pi / (nfp * nc)
        th = np.linspace(0, 2 * np.pi, 256, endpoint=False)
        rr, zz = surface.surface_rz(bb.r_cos, bb.z_sin, nfp, th, phi)
        r0 = surface.major_radius(bb.r_cos)
        cuts.append(bool(np.hypot(rr - r0, zz).max() > 0.3 * r0))
    cuts = np.array(cuts)
    strict = inst.circle_strict.to_numpy()
    NUM[f"{track}/circle_cuts_plasma"] = {
        "frac_instances": float(cuts.mean()),
        "frac_among_circle_strict": float(cuts[strict].mean()),
        "n_circle_strict": int(strict.sum()),
        "n_circle_strict_and_cut": int((cuts & strict).sum()),
    }
    print(NUM[f"{track}/circle_cuts_plasma"])


def failure_taxonomy(track, cat, mt, pnl) -> None:
    section(f"failures {track}")
    plt = plotting.plt
    mt = mt.copy()
    v = mt[V].to_numpy()
    viol = v > 1e-3
    fail = ~mt.strictly_feasible.to_numpy()
    w = np.where(np.isfinite(v), v, 1e6) / ALPHA
    dom = np.argmax(w, axis=1)
    mt["dominant"] = np.where(fail, dom, -1)
    for i, c in enumerate(["d_CC", "d_CP", "kappa", "eps"]):
        mt[f"viol_{c}"] = viol[:, i]
    mt["family"] = cat.loc[mt.sub_id.astype(str), "family"].to_numpy()
    sel = mt[mt.sub_id.isin(pnl["all"]) & ~mt.strictly_feasible]
    fam = sel.groupby("family")[[f"viol_{c}" for c in ["d_CC", "d_CP", "kappa", "eps"]]].mean()
    domf = sel.groupby("family").dominant.value_counts(normalize=True).unstack(fill_value=0)
    domf.columns = [["d_CC", "d_CP", "kappa", "eps"][int(c)] for c in domf.columns]
    NUM[f"{track}/failure_violated_frac_by_family"] = fam.round(3).to_dict(orient="index")
    NUM[f"{track}/failure_dominant_by_family"] = domf.round(3).to_dict(orient="index")
    # median violations among failures per family
    NUM[f"{track}/failure_median_v_by_family"] = (
        sel.groupby("family")[V].median().round(4).to_dict(orient="index")
    )
    print(fam.round(2))
    order = [f for f in FAMILY_ORDER if f in fam.index]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4), sharey=True)
    for ax, data, title in (
        (axes[0], fam.loc[order], "Métrica violada (v > 1e-3) entre los fallos"),
        (
            axes[1],
            domf.reindex(order).fillna(0)[["d_CC", "d_CP", "kappa", "eps"]],
            "Métrica dominante (máx v/α) entre los fallos",
        ),
    ):
        im = ax.imshow(data.to_numpy(), cmap="Blues", vmin=0, vmax=1, aspect="auto")
        ax.set_xticks(range(4), ["d_CC", "d_CP", "κ", "ε"])
        ax.set_yticks(range(len(order)), [FAMILY_LABEL[f] for f in order])
        ax.grid(False)
        for i in range(data.shape[0]):
            for j in range(4):
                val = data.to_numpy()[i, j]
                ax.text(
                    j,
                    i,
                    f"{val:.2f}",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="white" if val > 0.6 else plotting.TEXT,
                )
        ax.set_title(title)
    fig.colorbar(im, ax=axes, shrink=0.8)
    plotting.save(fig, f"b2_failures_{track}")
    # failure correlation between panel models (phi coefficient of fail indicators)
    strict = mt.pivot(index="instance", columns="sub_id", values="strictly_feasible").astype(bool)
    cols = [c for c in pnl["all"] if c in strict.columns]
    F = (~strict[cols]).astype(float)
    corr = F.corr().fillna(0)
    fams = cat.loc[cols, "family"]
    same, diff = [], []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            (same if fams.iloc[i] == fams.iloc[j] else diff).append(corr.iloc[i, j])
    pure_cols = [c for c in cols if cat.loc[c, "pure"] == True]  # noqa: E712
    hyb_cols = [c for c in cols if cat.loc[c, "pure"] == False]  # noqa: E712
    ph = [corr.loc[a, b] for a in pure_cols for b in hyb_cols]
    pp = [corr.loc[a, b] for i, a in enumerate(pure_cols) for b in pure_cols[i + 1 :]]
    hh = [corr.loc[a, b] for i, a in enumerate(hyb_cols) for b in hyb_cols[i + 1 :]]
    NUM[f"{track}/failure_corr"] = {
        "mean_same_family": float(np.mean(same)) if same else None,
        "mean_diff_family": float(np.mean(diff)) if diff else None,
        "mean_pure_pure": float(np.mean(pp)) if pp else None,
        "mean_hybrid_hybrid": float(np.mean(hh)) if hh else None,
        "mean_pure_hybrid": float(np.mean(ph)) if ph else None,
    }
    print(NUM[f"{track}/failure_corr"])
    if track == "fixed_shape":
        order_c = sorted(cols, key=lambda c: (FAMILY_ORDER.index(cat.loc[c, "family"]), c))
        cm = corr.loc[order_c, order_c].to_numpy()
        fig, ax = plt.subplots(figsize=(7.5, 6.5))
        im = ax.imshow(cm, cmap="RdBu_r", vmin=-1, vmax=1)
        labels = [
            cat.loc[c, "model"].split("/")[-1].replace("coilstellaration-", "")[:22]
            + ":"
            + cat.loc[c, "onnx"][:10]
            for c in order_c
        ]
        ax.set_xticks(range(len(cols)), labels, rotation=90, fontsize=6)
        ax.set_yticks(range(len(cols)), labels, fontsize=6)
        for k, c in enumerate(order_c):
            ax.add_patch(
                plotting.plt.Rectangle(
                    (-1.6, k - 0.5), 0.5, 1, color=FAMILY_COLOR[cat.loc[c, "family"]], clip_on=False
                )
            )
        ax.grid(False)
        fig.colorbar(im, ax=ax, shrink=0.7, label="correlación de fallos (φ)")
        ax.set_title("¿Fallan los modelos en las mismas instancias? (fixed_shape)")
        plotting.save(fig, "b3_failure_corr_fixed")


def pure_hybrid_gap(track, inst, mt, pnl, cat) -> None:
    section(f"gap {track}")
    plt = plotting.plt
    gap = (inst.solve_hybrid >= 0.8) & (~inst.any_pure)
    best_pure = max(pnl["pure"], key=lambda s: mt[mt.sub_id == s].strictly_feasible.mean())
    bp = mt[mt.sub_id == best_pure].set_index("instance")
    gi = inst.instance[gap].to_numpy()
    v_gap = bp.loc[gi, V]
    NUM[f"{track}/gap"] = {
        "best_pure_submission": best_pure,
        "best_pure_strict": float(bp.strictly_feasible.mean()),
        "union_pure_strict": float(inst.any_pure.mean()),
        "n_gap_instances": int(gap.sum()),
        "frac_gap": float(gap.mean()),
        "gap_by_stratum": inst[gap]["benchmark/stratification"]
        .value_counts(normalize=True)
        .to_dict(),
        "best_pure_violated_frac_in_gap": (v_gap > 1e-3).mean().round(3).to_dict(),
        "best_pure_median_v_in_gap": v_gap.median().round(4).to_dict(),
        "best_pure_median_eps_v_when_failing": float(
            bp.loc[~bp.strictly_feasible, "v/eps"].median()
        ),
        "best_pure_frac_fail_only_eps": float(
            ((bp[V] > 1e-3).to_numpy() == [False, False, False, True])
            .all(1)[~bp.strictly_feasible.to_numpy()]
            .mean()
        ),
        "best_pure_frac_fail_eps_within_10pct": float(
            (((bp["v/eps"] <= 0.10) & (bp["v/eps"] > 1e-3)) & ~bp.strictly_feasible).sum()
            / (~bp.strictly_feasible).sum()
        ),
    }
    # score as a function of K best pure models (oracle selection)
    strict = mt.pivot(index="instance", columns="sub_id", values="strictly_feasible").astype(bool)
    pure_sorted = sorted(pnl["pure"], key=lambda s: -strict[s].mean())
    NUM[f"{track}/oracle_union_curve"] = [
        float(strict[pure_sorted[:k]].any(axis=1).mean()) for k in range(1, len(pure_sorted) + 1)
    ]
    print(NUM[f"{track}/gap"])
    if track == "fixed_shape":
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.2))
        ax = axes[0]
        for col, lab, colr in (
            ("v/eps", "ε", plotting.CATEGORICAL[0]),
            ("v/d_CC", "d_CC", plotting.CATEGORICAL[1]),
            ("v/d_CP", "d_CP", plotting.CATEGORICAL[2]),
            ("v/kappa", "κ", plotting.CATEGORICAL[3]),
        ):
            x = np.sort(np.clip(bp.loc[~bp.strictly_feasible, col].to_numpy(), 1e-6, 1e3))
            ax.plot(x, np.linspace(0, 1, len(x)), color=colr, label=lab)
        ax.set_xscale("log")
        ax.axvline(1e-3, color=plotting.AXIS, ls=":")
        ax.set_xlabel("violación v_i (instancias no strict del mejor puro)")
        ax.set_ylabel("CDF")
        ax.legend()
        ax.set_title("Mejor modelo puro: ¿cuánto falla cada métrica?")
        ax = axes[1]
        ax.plot(
            range(1, len(pure_sorted) + 1),
            NUM[f"{track}/oracle_union_curve"],
            "o-",
            ms=3,
            color=plotting.CATEGORICAL[0],
        )
        ax.axhline(
            inst.solve_hybrid.gt(0).mean(),
            color=plotting.CATEGORICAL[1],
            ls="--",
            label="algún híbrido",
        )
        ax.set_xlabel("K mejores modelos puros (unión, oráculo)")
        ax.set_ylabel("fracción resuelta (strict)")
        ax.set_ylim(0, 1)
        ax.legend()
        ax.set_title("Oráculo best-of-K entre modelos puros")
        plotting.save(fig, "b4_gap_fixed")


def quality_cost(cat, summ) -> None:
    section("quality-cost")
    plt = plotting.plt
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for k, track in enumerate(("fixed_shape", "variable_shape")):
        ax = axes[k]
        s = summ.xs(track, level="track").join(cat[["family", "pure"]])
        t = np.maximum(s.time_mean_s.fillna(0).to_numpy() * 1e3, 0.1)
        for fam in FAMILY_ORDER:
            m = (s.family == fam).to_numpy()
            if m.any():
                ax.scatter(
                    t[m],
                    s.strict[m],
                    s=22,
                    color=FAMILY_COLOR[fam],
                    label=FAMILY_LABEL[fam],
                    edgecolor="white",
                    linewidth=0.6,
                    zorder=3,
                )
        order = np.argsort(t)
        best, fx, fy = -1, [], []
        for i in order:
            if s.strict.iloc[i] > best:
                best = s.strict.iloc[i]
                fx.append(t[i])
                fy.append(best)
        ax.step(fx, fy, where="post", color=plotting.TEXT, lw=1.2, zorder=2)
        ax.set_xscale("log")
        ax.set_xlabel("tiempo medio por instancia (ms)")
        ax.set_ylabel("strict feasibility")
        ax.set_title(f"Calidad vs. coste — {track}")
        NUM[f"{track}/pareto_strict_time"] = [
            {"t_ms": float(a), "strict": float(b)} for a, b in zip(fx, fy, strict=True)
        ]
        NUM[f"{track}/best_pure"] = (
            s[s.pure.eq(True)]
            .sort_values("strict")
            .iloc[-1][["strict", "mean", "strict_tight", "time_mean_s"]]
            .to_dict()
        )
        NUM[f"{track}/best_hybrid"] = (
            s[s.pure.eq(False)]
            .sort_values("strict")
            .iloc[-1][["strict", "mean", "strict_tight", "time_mean_s"]]
            .to_dict()
        )
    axes[0].legend(fontsize=6.5, loc="upper left", bbox_to_anchor=(0.0, -0.22), ncol=4)
    ax = axes[2]
    s = summ.xs("fixed_shape", level="track").join(cat[["family", "pure"]])
    s = s.sort_values("submitted")
    for pure, lab, colr in (
        (True, "mejor puro", plotting.CATEGORICAL[0]),
        (False, "mejor híbrido", plotting.CATEGORICAL[1]),
    ):
        g = s[s.pure.eq(pure) & (s.family != "trivial_geometry")]
        d = pd.to_datetime(g.submitted)
        ax.step(d, g.strict.cummax(), where="post", color=colr, label=lab)
        ax.scatter(d, g.strict, s=10, color=colr, alpha=0.5)
    ax.set_ylabel("strict (fixed_shape)")
    ax.set_title("Evolución temporal del mejor envío")
    ax.legend()
    for lbl in ax.get_xticklabels():
        lbl.set_rotation(30)
    plotting.save(fig, "b5_quality_cost")


def ranking_robustness(cat, summ, mt, bi, track="fixed_shape") -> None:
    section("ranking robustness")
    plt = plotting.plt
    strict = mt.pivot(index="instance", columns="sub_id", values="strictly_feasible").astype(float)
    score = mt.pivot(index="instance", columns="sub_id", values="score")
    top = strict.mean().sort_values(ascending=False).index[:10].tolist()
    # cluster bootstrap over boundaries (instances of one boundary are correlated)
    groups = bi.groupby("constellaration_boundary_id").indices
    gkeys = list(groups)
    B = 1000
    S = strict[top].to_numpy()
    ranks = np.zeros((B, len(top)), dtype=int)
    means = np.zeros((B, len(top)))
    for b in range(B):
        pick = RNG.choice(len(gkeys), len(gkeys), replace=True)
        idx = np.concatenate([groups[gkeys[p]] for p in pick])
        m = S[idx].mean(0) + 1e-9 * score[top].to_numpy()[idx].mean(0)
        means[b] = S[idx].mean(0)
        ranks[b] = (-m).argsort().argsort()
    lo, hi = np.quantile(means, [0.025, 0.975], axis=0)
    NUM["ranking/top10_fixed"] = [
        {
            "sub_id": s,
            "strict": float(strict[s].mean()),
            "ci95": [float(lo[i]), float(hi[i])],
            "p_rank1": float(np.mean(ranks[:, i] == 0)),
            "rank_ci95": np.quantile(ranks[:, i] + 1, [0.025, 0.975]).tolist(),
        }
        for i, s in enumerate(top)
    ]
    # paired difference between rank 1 and rank 2
    d12 = S[:, 0] - S[:, 1]
    NUM["ranking/rank1_minus_rank2_strict"] = float(d12.mean())
    # Kendall tau between strict and mean rankings (all submissions)
    allsubs = strict.columns
    tau = stats.kendalltau(strict[allsubs].mean(), score[allsubs].mean())
    NUM["ranking/kendall_strict_vs_mean_all"] = float(tau.statistic)
    # effect of the loose stratum: strict with and without loose
    nl = (bi["benchmark/stratification"] != "loose").to_numpy()
    s_all, s_nl = strict.mean(), strict[nl].mean()
    tau2 = stats.kendalltau(s_all, s_nl)
    NUM["ranking/kendall_with_vs_without_loose"] = float(tau2.statistic)
    circ = [s for s in strict.columns if "circle-baseline" in s and s.endswith(":model")][0]
    prox = [s for s in strict.columns if s.startswith("proxima")]
    NUM["ranking/circle_vs_paper_baselines"] = {
        "circle_strict": float(s_all[circ]),
        "circle_mean": float(score[circ].mean()),
        "circle_strict_no_loose": float(s_nl[circ]),
        "paper_best_strict": float(s_all[prox].max()),
        "paper_best_mean": float(score[prox].mean().max()),
        "paper_best_strict_no_loose": float(s_nl[prox].max()),
        "paper_baselines_beaten_by_circle_on_strict": int((s_all[prox] < s_all[circ]).sum()),
        "paper_baselines_beaten_by_circle_on_mean": int(
            (score[prox].mean() < score[circ].mean()).sum()
        ),
        "n_paper": len(prox),
    }
    print(NUM["ranking/circle_vs_paper_baselines"], NUM["ranking/kendall_strict_vs_mean_all"])
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    labels = [
        cat.loc[s, "model"]
        .split("/")[-1]
        .replace("coilstellaration-", "")
        .replace("Coilstellaration-", "")[:26]
        + "@"
        + cat.loc[s, "commit"]
        for s in top
    ]
    y = np.arange(len(top))[::-1]
    ax.errorbar(
        strict[top].mean(),
        y,
        xerr=[strict[top].mean() - lo, hi - strict[top].mean()],
        fmt="o",
        color=plotting.CATEGORICAL[0],
        ms=4,
        capsize=2,
    )
    for i, _s in enumerate(top):
        ax.text(
            1.003,
            y[i],
            f"P(1º)={np.mean(ranks[:, i] == 0):.2f}",
            va="center",
            fontsize=7,
            color=plotting.TEXT_2,
        )
    ax.set_yticks(y, labels, fontsize=7)
    ax.set_xlabel("strict feasibility (IC 95 %, bootstrap por fronteras)")
    ax.set_title("Top-10 fixed_shape: ¿es robusto el orden?")
    ax.set_xlim(right=1.06)
    plotting.save(fig, "b6_ranking_bootstrap")


def main() -> int:
    t0 = time.perf_counter()
    plotting.setup()
    cfg = load_data_config()
    NUM["source"] = f"{cfg.bench_results.repo}@{cfg.bench_results.revision}"
    cat, summ = build_catalog()
    cat.to_csv(local_path("public_results", "catalog.csv"))
    approaches_table(cat, summ)
    boundaries = load_boundaries()
    results = load_results(split="eval")
    for track in ("fixed_shape", "variable_shape"):
        mt = pr.master_table(track)
        strict = mt.pivot(index="instance", columns="sub_id", values="strictly_feasible").astype(
            bool
        )
        bi = pr.benchmark_instances(track, results)
        inst, pnl = difficulty(track, cat, summ, mt, strict, bi, boundaries)
        inst.to_parquet(local_path("public_results", f"instances_{track}.parquet"))
        circle_intersections(track, inst, boundaries)
        failure_taxonomy(track, cat, mt, pnl)
        pure_hybrid_gap(track, inst, mt, pnl, cat)
        if track == "fixed_shape":
            ranking_robustness(cat, summ, mt, bi)
    quality_cost(cat, summ)
    OUT.write_text(
        json.dumps(NUM, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
        + "\n"
    )
    print(f"\nwrote {OUT} in {time.perf_counter() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
