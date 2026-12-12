"""Summarise the DESC experiments of scripts/fase1/desc_experiments.py (figures + numbers).

Reads data/fase1/desc/{gauge,ladder,sensitivity,midpoint}.jsonl and writes
docs/reports/figures/fase1/numbers_desc.json and the figures a6_ladder.png, a7_sensitivity.png.
The ladder table also includes two rungs that need no DESC because their coilsets live on the
instance's own boundary (stored metrics are exact): the REGCOIL warm start of the same sample and
the nearest-requirements DESC coilset of the same boundary.

Usage:
    uv run python scripts/fase1/desc_summary.py
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from coilgen.analysis import plotting
from coilgen.analysis.desc_runner import read_results
from coilgen.analysis.scoring import instance_scores, summarize
from coilgen.data import load_results, local_path, metrics_array

OUT = plotting.FIG_DIR / "numbers_desc.json"
NUM: dict = {}
DIR = local_path("fase1", "desc", "x").parent
SHORT = ["d_CC", "d_CP", "kappa", "eps"]
RNG = np.random.default_rng(0)


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    """95 % Wilson interval of a proportion k/n (honest for small n and k = 0)."""
    if n == 0:
        return [float("nan"), float("nan")]
    p = k / n
    den = 1 + z**2 / n
    c = (p + z**2 / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
    return [float(max(0.0, c - h)), float(min(1.0, c + h))]


def boot_mean(x: np.ndarray, reps: int = 2000) -> list[float]:
    """95 % percentile-bootstrap interval of the mean."""
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return [float("nan"), float("nan")]
    m = RNG.choice(x, (reps, len(x)), replace=True).mean(1)
    return np.quantile(m, [0.025, 0.975]).tolist()


def load(name: str) -> pd.DataFrame | None:
    path = DIR / f"{name}.jsonl"
    if not path.exists():
        print(f"missing {path}")
        return None
    df = read_results(path)
    NUM[f"{name}/n_jobs"] = len(df)
    NUM[f"{name}/n_errors"] = int(df["error"].notna().sum())
    NUM[f"{name}/seconds_median"] = float(df["seconds"].median())
    NUM[f"{name}/seconds_total_h"] = float(df["seconds"].sum() / 3600)
    NUM[f"{name}/peak_rss_mb"] = float(df["peak_rss_mb"].max())
    return df


def gauge(df: pd.DataFrame) -> None:
    out = {}
    for _rid, g in df.groupby("requirements_id"):
        ref = np.array(g[g.variant == "reference"].achieved.iloc[0])
        for _, r in g.iterrows():
            rel = (np.array(r.achieved) - ref) / np.abs(ref)
            out.setdefault(r.variant, []).append(
                {"rel_change": rel.tolist(), "strict": bool(r.strict), "score": r.score}
            )
    NUM["gauge"] = {
        v: {
            "max_abs_rel_change_per_metric": np.max(
                np.abs([x["rel_change"] for x in xs]), axis=0
            ).tolist(),
            "n_strict": int(sum(x["strict"] for x in xs)),
            "n": len(xs),
            "min_score": float(min(x["score"] for x in xs)),
        }
        for v, xs in out.items()
    }
    print(json.dumps(NUM["gauge"], indent=0))


def ladder(df: pd.DataFrame, results: pd.DataFrame) -> None:
    plt = plotting.plt
    rows = results.set_index("requirements_id")
    df = df.copy()
    df["track"] = np.where(
        rows.loc[df.requirements_id, "benchmark/fixed_shape_track"].to_numpy(), "fixed", "variable*"
    )
    df["stratum"] = rows.loc[df.requirements_id, "benchmark/stratification"].to_numpy()
    # exact rungs on the same instances
    inst = df.drop_duplicates("requirements_id")[["requirements_id", "track", "stratum"]]
    sub = rows.loc[inst.requirements_id]
    t = metrics_array(sub)
    reg = metrics_array(sub, "regcoil_metrics")
    ok = (
        sub["regcoil_metrics/n_coils_per_half_period"] == sub["reqs/n_coils_per_half_period"]
    ).to_numpy()
    sc_reg = instance_scores(reg, t, ok)
    # same-boundary nearest-requirements coilset (exact)
    allrows = results[results["benchmark/stratification"].notna() & results.desc_coilset_id.notna()]
    tall = metrics_array(allrows)
    z = np.c_[tall[:, :3], np.log(tall[:, 3])]
    z = (z - z.mean(0)) / z.std(0)
    zser = pd.DataFrame(z, index=allrows.requirements_id)
    sb_score, sb_strict = [], []
    for rid in inst.requirements_id:
        r = rows.loc[rid]
        cand = allrows[
            (allrows.constellaration_boundary_id == r.constellaration_boundary_id)
            & (allrows["reqs/n_coils_per_half_period"] == r["reqs/n_coils_per_half_period"])
            & (allrows.requirements_id != rid)
        ]
        if cand.empty:
            sb_score.append(np.nan)
            sb_strict.append(False)
            continue
        d = ((zser.loc[cand.requirements_id].to_numpy() - zser.loc[rid].to_numpy()) ** 2).sum(1)
        j = int(np.argmin(d))
        jrow = (allrows.requirements_id == cand.requirements_id.iloc[j]).to_numpy()
        s = instance_scores(tall[jrow], metrics_array(r.to_frame().T))
        sb_score.append(float(s["score"][0]))
        sb_strict.append(bool(s["strict"][0]))
    extra = pd.concat(
        [
            inst.assign(
                variant="regcoil (misma muestra)", score=sc_reg["score"], strict=sc_reg["strict"]
            ),
            inst.assign(variant="misma frontera, req. cercanos", score=sb_score, strict=sb_strict),
        ]
    )
    allv = pd.concat(
        [df[["requirements_id", "track", "stratum", "variant", "score", "strict"]], extra]
    )
    allv["score"] = allv["score"].fillna(0.0)
    table = {}
    for (track, variant), g in allv.groupby(["track", "variant"]):
        entry = {
            "all": summarize(g.score.to_numpy(), g.strict.to_numpy()),
            "n": len(g),
            "mean_ci95": boot_mean(g.score.to_numpy()),
            "strict_ci95": wilson(int(g.strict.sum()), len(g)),
        }
        for s, gs in g.groupby("stratum"):
            entry[s] = {
                "mean": float(gs.score.mean()),
                "strict": float(gs.strict.mean()),
                "n": len(gs),
                "n_strict": int(gs.strict.sum()),
                "strict_ci95": wilson(int(gs.strict.sum()), len(gs)),
            }
        table[f"{track}/{variant}"] = entry
    NUM["ladder"] = table
    # median violations of DESC-evaluated rungs
    viol = {}
    for (track, variant), g in df.groupby(["track", "variant"]):
        v = np.array(g.violations.tolist())
        viol[f"{track}/{variant}"] = {
            "median_v": np.median(v, 0).tolist(),
            "frac_violated": (v > 1e-3).mean(0).tolist(),
        }
    NUM["ladder_violations"] = viol
    for k, v in table.items():
        print(k, round(v["all"]["mean"], 3), round(v["all"]["strict_feasibility"], 3), v["n"])
    order = [
        "circles",
        "mean",
        "nearest",
        "regcoil (misma muestra)",
        "misma frontera, req. cercanos",
    ]
    labels = [
        "círculos",
        "coilset medio",
        "vecino más próximo",
        "REGCOIL (misma muestra)",
        "misma frontera",
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.3), sharey=True)
    for ax, track in zip(axes, ("fixed", "variable*"), strict=True):
        x = np.arange(len(order))
        for stratum, off in (("tight", -0.27), ("medium", 0), ("loose", 0.27)):
            ys = [table.get(f"{track}/{v}", {}).get(stratum, {}).get("mean", np.nan) for v in order]
            ax.bar(
                x + off,
                ys,
                width=0.26,
                color=plotting.STRATUM_COLORS[stratum],
                label=stratum,
                edgecolor="white",
                linewidth=1,
            )
        st = [
            table.get(f"{track}/{v}", {}).get("all", {}).get("strict_feasibility", np.nan)
            for v in order
        ]
        ax.plot(x, st, "D", color=plotting.CATEGORICAL[1], label="strict (todas)", ms=6)
        ax.set_xticks(x, labels, rotation=20, ha="right")
        name = "fixed_shape" if track == "fixed" else "variable_shape (sin 3×5)"
        ax.set_title(f"Escalera trivial — {name}")
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("S medio por estrato / strict")
    axes[0].legend(fontsize=7)
    plotting.save(fig, "a6_ladder")


def sensitivity(df: pd.DataFrame) -> None:
    plt = plotting.plt
    df = df.copy()
    df["sigma"] = df["meta.sigma"] if "meta.sigma" in df else np.nan
    out = {}
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2))
    g = df[df.variant == "coef"]
    sig = np.sort(g.sigma.unique())
    med = [g[g.sigma == s].score.median() for s in sig]
    p10 = [g[g.sigma == s].score.quantile(0.1) for s in sig]
    st = [g[g.sigma == s].strict.mean() for s in sig]
    out["coef"] = {"sigma": sig.tolist(), "median_score": med, "p10_score": p10, "strict": st}
    out["coef"]["n_per_sigma"] = [int((g.sigma == s).sum()) for s in sig]
    out["coef"]["q25_score"] = [float(g[g.sigma == s].score.quantile(0.25)) for s in sig]
    out["coef"]["q75_score"] = [float(g[g.sigma == s].score.quantile(0.75)) for s in sig]
    out["coef"]["strict_ci95"] = [
        wilson(int(g[g.sigma == s].strict.sum()), int((g.sigma == s).sum())) for s in sig
    ]
    # relative change of each metric vs the target (= reference achieved)
    rel = {}
    for s in sig:
        x = g[g.sigma == s]
        a = np.array(x.achieved.tolist())
        t = np.array(x.target.tolist())
        rel[float(s)] = np.median(np.abs(a - t) / np.abs(t), axis=0).tolist()
    out["coef_median_rel_change"] = rel
    disp = np.sqrt(24) * sig  # 3D RMS displacement of a coil point (m, R = 1 m)
    ax = axes[0]
    ax.semilogx(disp, med, "o-", label="S mediano", color=plotting.CATEGORICAL[0])
    ax.semilogx(disp, p10, "s--", label="S p10", color=plotting.CATEGORICAL[0], lw=1.2)
    ax.semilogx(disp, st, "D-", label="strict", color=plotting.CATEGORICAL[1])
    ax.set_xlabel("desplazamiento RMS 3D de la bobina [m] (R = 1 m)")
    ax.set_title("Ruido gaussiano en los coeficientes")
    ax.legend(fontsize=7)
    ax.set_ylim(0, 1.02)
    ax = axes[1]
    relm = np.array([rel[float(s)] for s in sig])
    for i, name in enumerate(["d_CC", "d_CP", "κ", "ε"]):
        ax.loglog(
            disp, np.maximum(relm[:, i], 1e-8), "o-", label=name, color=plotting.CATEGORICAL[i]
        )
    ax.axhline(1e-3, color=plotting.AXIS, ls=":")
    ax.set_xlabel("desplazamiento RMS 3D [m]")
    ax.set_title("Cambio relativo mediano de cada métrica")
    ax.legend(fontsize=7)
    ax = axes[2]
    gc = df[df.variant == "current"]
    sc = np.sort(gc.sigma.unique())
    out["current"] = {
        "sigma": sc.tolist(),
        "median_score": [gc[gc.sigma == s].score.median() for s in sc],
        "strict": [gc[gc.sigma == s].strict.mean() for s in sc],
        "median_rel_change": [
            np.median(
                np.abs(
                    np.array(gc[gc.sigma == s].achieved.tolist())
                    - np.array(gc[gc.sigma == s].target.tolist())
                )
                / np.abs(np.array(gc[gc.sigma == s].target.tolist())),
                axis=0,
            ).tolist()
            for s in sc
        ],
    }
    ax.semilogx(
        sc, out["current"]["median_score"], "o-", color=plotting.CATEGORICAL[0], label="S mediano"
    )
    ax.semilogx(sc, out["current"]["strict"], "D-", color=plotting.CATEGORICAL[1], label="strict")
    ax.set_xlabel("ruido relativo en las corrientes")
    ax.set_title("Ruido en las corrientes (geometría intacta)")
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=7)
    plotting.save(fig, "a7_sensitivity")
    for band in ("band_low", "band_high"):
        x = df[df.variant == band]
        if len(x):
            a = np.array(x.achieved.tolist())
            t = np.array(x.target.tolist())
            out[band] = {
                "median_score": float(x.score.median()),
                "strict": float(x.strict.mean()),
                "median_rel_change": np.median(np.abs(a - t) / np.abs(t), axis=0).tolist(),
            }
    NUM["sensitivity"] = out
    print(json.dumps(out, indent=0)[:2500])


def midpoint(df: pd.DataFrame) -> None:
    v = np.array(df.violations.tolist())
    NUM["midpoint"] = {
        "n_evals": len(df),
        "n_pairs": len(df) // 2,
        "summary": summarize(df.score.to_numpy(), df.strict.to_numpy()),
        "n_strict": int(df.strict.sum()),
        "strict_ci95": wilson(int(df.strict.sum()), len(df)),
        "mean_ci95": boot_mean(df.score.to_numpy()),
        "median_v": np.median(v, 0).tolist(),
        "frac_violated": (v > 1e-3).mean(0).tolist(),
        "req_dist_median": float(df["meta.req_dist"].median()) if "meta.req_dist" in df else None,
    }
    print(NUM["midpoint"])


def main() -> int:
    plotting.setup()
    results = load_results(None)
    extra = load_results(["regcoil_metrics/n_coils_per_half_period"])
    results["regcoil_metrics/n_coils_per_half_period"] = extra.iloc[:, 0].to_numpy()
    for name, fn in (
        ("gauge", gauge),
        ("ladder", None),
        ("sensitivity", sensitivity),
        ("midpoint", midpoint),
    ):
        df = load(name)
        if df is None:
            continue
        if name == "ladder":
            ladder(df, results)
        else:
            fn(df)
    OUT.write_text(json.dumps(NUM, indent=1, default=float) + "\n")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
