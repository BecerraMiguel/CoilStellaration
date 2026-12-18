"""Every result number and figure of the Phase 2 report, from the stored evaluations.

    uv run python scripts/fase2/results.py            # numbers + charts
    uv run python scripts/fase2/results.py --coils    # also the 3D figure (predicts and evaluates)

Reads the per-instance results under ``outputs/`` (local only) and writes
``docs/reports/figures/fase2/numbers_results.json`` and the PNG figures next to it. Intervals are
95 % bootstrap intervals over boundaries; ``_seeds`` ones also resample the three seeds. Public
submissions are used for analysis only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from coilgen.analysis import plotting, public_results
from coilgen.analysis.plotting import CATEGORICAL, STRATUM_COLORS, TEXT, TEXT_2, plt
from coilgen.data.config import REPO_ROOT
from coilgen.training.data import is_degenerate

OUT = REPO_ROOT / "outputs"
KAGGLE, COLAB = OUT / "kaggle", OUT / "colab/out"
METRICS = ("d_CC", "d_CP", "kappa", "eps")
STRATA = ("tight", "medium", "loose")
TOL = 1e-3
N_BOOT = 4000
BLUE, ORANGE, AQUA = CATEGORICAL[:3]

FINAL = KAGGLE / "coilgen-recipe-final/out"
VAL = {
    "mlp": [COLAB / f"eval/mlp_fixed/seed{s}_val-full" for s in range(3)],
    "res_mlp": [COLAB / f"eval/res_mlp_fixed/seed{s}_val-full" for s in range(3)],
    "per_coil": [COLAB / f"eval/per_coil_variable/seed{s}_val-full" for s in range(3)],
    "refs_unfiltered": [COLAB / f"eval/refs_unfiltered/seed{s}_val-full" for s in range(3)],
    "refs_thresholds": [COLAB / f"eval/refs_thresholds/seed{s}_val-full" for s in range(3)],
    "refs_downweighted": [COLAB / f"eval/refs_downweighted/seed{s}_val-full" for s in range(3)],
    "recipe_faithful": [
        OUT / "eval/long_even_none/seed0_val-full",
        FINAL / "eval/recipe_faithful_s1/seed1_val-full",
        FINAL / "eval/recipe_faithful_s2/seed2_val-full",
    ],
    "recipe_d026_d027": [
        FINAL / "eval/recipe_d026_d027_s0/seed0_val-full",
        FINAL / "eval/recipe_d026_d027_s1/seed1_val-full",
        KAGGLE / "coilgen-recipe-final-2/out/eval/recipe_d026_d027_s2/seed2_val-full",
    ],
}
TEST = ("mlp", "upstream_mlp", "res_mlp", "per_coil", "recipe_faithful", "recipe_d026_d027")
PAPER = {  # mean and std over seeds of S and strict (%), paper tables, official test split
    "mlp": (0.067, 0.002, 2.6, 0.4),
    "res_mlp": (0.076, 0.017, 3.8, 0.6),
    "per_coil": (0.082, 0.005, 2.5, 0.1),
}
DIRECT = "phanerozoic/coilstellaration-direct@"


def load(path: Path | str) -> pd.DataFrame:
    return pd.read_parquet(Path(path) / "instances.parquet").set_index("requirements_id")


def load_seeds(paths) -> list[pd.DataFrame]:
    frames = [load(p) for p in paths]
    return [f.loc[frames[0].index] for f in frames]


def stack(frames: list[pd.DataFrame], column: str) -> np.ndarray:
    return np.array([f[column].to_numpy(float) for f in frames])


def degenerate(frame: pd.DataFrame) -> np.ndarray:
    return is_degenerate(frame[[f"target/{m}" for m in METRICS]].to_numpy())


def boot(values: np.ndarray, boundary: np.ndarray, seeds: bool = False) -> list[float]:
    """95 % interval of the mean of ``values [seeds, n]`` over boundaries (and seeds)."""
    rng = np.random.default_rng(0)
    _, code = np.unique(boundary, return_inverse=True)
    n = np.bincount(code)
    sums = np.array([np.bincount(code, weights=v) for v in values])
    k, out = len(sums), []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(n), len(n))
        q = rng.integers(0, k, k) if seeds else np.arange(k)
        out.append(sums[q].mean(0)[i].sum() / n[i].sum())
    return np.percentile(out, [2.5, 97.5]).tolist()


def spread(per_seed: np.ndarray) -> dict:
    return {
        "mean": float(per_seed.mean()),
        "std": float(per_seed.std(ddof=1)),
        "seeds": per_seed.tolist(),
    }


def summary(frames: list[pd.DataFrame]) -> dict:
    d = frames[0]
    deg, boundary = degenerate(d), d.boundary_id.to_numpy()
    strict, score = 100 * stack(frames, "strict"), stack(frames, "score")
    out = {
        "n": len(d),
        "strict": spread(strict.mean(1)) | {"ci": boot(strict, boundary)},
        "score": spread(score.mean(1)) | {"ci": boot(score, boundary)},
        "crosses_plasma": float(100 * stack(frames, "crosses_plasma").mean()),
        "missed": {m: float(100 * (stack(frames, f"violation/{m}") > TOL).mean()) for m in METRICS},
        "groups": {},
    }
    masks = {"healthy": ~deg, "degenerate": deg}
    masks |= {s: (d.stratum == s).to_numpy() for s in STRATA}
    for name, m in masks.items():
        out["groups"][name] = {
            "n": int(m.sum()),
            "strict": spread(strict[:, m].mean(1)) | {"ci": boot(strict[:, m], boundary[m])},
            "score": spread(score[:, m].mean(1)),
            "crosses_plasma": float(100 * stack(frames, "crosses_plasma")[:, m].mean()),
            "ci_seeds": {
                "strict": boot(strict[:, m], boundary[m], seeds=True),
                "score": boot(score[:, m], boundary[m], seeds=True),
            },
        }
    return out


def difference(a: list[pd.DataFrame], b: list[pd.DataFrame], mask=None) -> dict:
    """``b - a``; boundaries are resampled jointly, the seeds of each side independently."""
    mask = np.ones(len(a[0]), bool) if mask is None else mask
    boundary = a[0].boundary_id.to_numpy()[mask]
    _, code = np.unique(boundary, return_inverse=True)
    n, rng, out = np.bincount(code), np.random.default_rng(0), {}
    columns = {"strict": lambda f: 100 * f.strict, "score": lambda f: f.score}
    for m in METRICS:
        columns[f"missed_{m}"] = lambda f, m=m: 100 * (f[f"violation/{m}"] > TOL)
    for name, get in columns.items():
        sa, sb = (
            np.array([np.bincount(code, weights=get(f).to_numpy(float)[mask]) for f in x])
            for x in (a, b)
        )
        draws, fixed = [], []
        for _ in range(N_BOOT):
            i = rng.integers(0, len(n), len(n))
            qa, qb = rng.integers(0, len(sa), len(sa)), rng.integers(0, len(sb), len(sb))
            draws.append((sb[qb].mean(0) - sa[qa].mean(0))[i].sum() / n[i].sum())
            fixed.append((sb.mean(0) - sa.mean(0))[i].sum() / n[i].sum())
        out[name] = {
            "mean": float((sb.mean(0) - sa.mean(0)).sum() / n.sum()),
            "ci": np.percentile(fixed, [2.5, 97.5]).tolist(),
            "ci_seeds": np.percentile(draws, [2.5, 97.5]).tolist(),
        }
    return out


def public_direct(order: np.ndarray, deg: np.ndarray, ours: dict) -> tuple[dict, dict]:
    """Published results of the public models on the same instances, and our paired differences."""
    table = public_results.master_table("fixed_shape")
    rid = public_results.benchmark_instances("fixed_shape").requirements_id.to_numpy()
    keep = (DIRECT, "circle-baseline@", "direct-phys-resmlp@")
    out, strata = {}, {}
    for sub, x in table[table.sub_id.str.contains("|".join(keep))].groupby("sub_id", observed=True):
        x = x.sort_values("instance").set_index(rid).loc[order]
        strict = 100 * x.strictly_feasible.to_numpy(float)
        label = sub.split("/")[1]
        out[label] = {
            "strict": float(strict.mean()),
            "strict_healthy": float(strict[~deg].mean()),
            "strict_degenerate": float(strict[deg].mean()),
            "score": float(x.score.mean()),
            "score_healthy": float(x.score[~deg].mean()),
            "missed": {m: float(100 * (x[f"v/{m}"] > TOL).mean()) for m in METRICS},
        }
        strata[label] = [strict[(x.stratum == s).to_numpy()].mean() for s in STRATA]
        out[label]["strata"] = dict(zip(STRATA, map(float, strata[label]), strict=True))
        if label.split("@")[0] == "coilstellaration-direct" and "corrected" not in label:
            for name, frames in ours.items():
                delta = 100 * stack(frames, "strict") - strict
                boundary = frames[0].boundary_id.to_numpy()
                out[label][f"{name}_minus_this"] = {
                    "mean": float(delta.mean()),
                    "ci_seeds": boot(delta, boundary, seeds=True),
                    "agreement": float(100 * (delta == 0).mean()),
                }
    return out, strata


def mlp_study() -> dict:
    control = KAGGLE / "coilgen-mlp-control/out/eval"
    groups = {
        "full": VAL["mlp"] + sorted(control.glob("mlp_fixed*/*_val-full")),
        "stopped_55k": sorted(KAGGLE.glob("coilgen-mlp-55k/out/eval/*/*_val-full")),
        "upstream_loop": sorted(FINAL.glob("eval/upstream_mlp/*_val-full"))
        + sorted(control.glob("upstream*/*_val-full")),
    }
    means = {k: np.array([load(p).score.mean() for p in v]) for k, v in groups.items()}
    strict = {k: np.array([100 * load(p).strict.mean() for p in v]) for k, v in groups.items()}
    out = {k: {"score": spread(means[k]), "strict": spread(strict[k])} for k in groups}
    out["p_stopped_vs_full_paired"] = float(
        stats.ttest_rel(means["stopped_55k"], means["full"]).pvalue
    )
    out["p_upstream_vs_stopped"] = float(
        stats.ttest_ind(means["upstream_loop"], means["stopped_55k"], equal_var=False).pvalue
    )
    return out


def failures(frames: list[pd.DataFrame]) -> dict:
    """Which constraints fail, and by how much, on healthy targets."""
    ok = ~degenerate(frames[0])
    v = np.stack([stack(frames, f"violation/{m}")[:, ok] for m in METRICS], -1)
    missed = v > TOL
    fail = missed.any(-1)
    eps = v[..., 3][missed[..., 3]]
    hits = stack(frames, "strict")[:, ok].mean(0)
    boundary = frames[0].boundary_id.to_numpy()[ok]
    per_boundary = pd.Series(hits).groupby(boundary).mean()
    return {
        "failed_share": float(100 * fail.mean()),
        "only_eps_share_of_failures": float(
            100 * (missed[..., 3] & (missed.sum(-1) == 1))[fail].mean()
        ),
        "eps_share_of_failures": float(100 * missed[..., 3][fail].mean()),
        "median_eps_violation_when_missed": float(np.median(eps)),
        "share_eps_within_5pct": float(100 * (eps < 0.05).mean()),
        "share_eps_within_10pct": float(100 * (eps < 0.10).mean()),
        "never_hit_by_any_seed": float(100 * (hits == 0).mean()),
        "hit_by_all_seeds": float(100 * (hits == 1).mean()),
        "boundaries_never_hit": float(100 * (per_boundary == 0).mean()),
        "boundaries_always_hit": float(100 * (per_boundary == 1).mean()),
        "n_boundaries": len(per_boundary),
    }


def desc_confirmation(val: dict) -> dict:
    """Official evaluator (DESC, dev-300 subset of the validation split) against our metrics."""
    folders = {
        "recipe_faithful_s0": (KAGGLE / "coilgen-desc-1/out/eval", "recipe_faithful", 0),
        "recipe_d026_d027_s1": (KAGGLE / "coilgen-desc-1/out/eval", "recipe_d026_d027", 1),
        "desc_res_mlp": (OUT / "eval", "res_mlp", 0),
        "desc_mlp": (OUT / "eval", "mlp", 0),
        "desc_per_coil": (OUT / "eval", "per_coil", 0),
    }
    out = {}
    for name, (root, model, seed) in folders.items():
        desc = load(next((root / name).glob("*_desc*")))
        ours = val[model][seed]
        desc = desc.loc[desc.index.intersection(ours.index)]
        ours = ours.loc[desc.index]
        columns = [f"achieved/{m}" for m in METRICS]
        a, b = desc[columns].to_numpy(float), ours[columns].to_numpy(float)
        relative = dict(zip(METRICS, np.abs(a / b - 1).max(0).tolist(), strict=True))
        w = desc.weight.to_numpy()
        out[name] = {
            "n": len(desc),
            "max_relative_error": relative,
            "max_score_difference": float(np.abs(desc.score - ours.score).max()),
            "strict_disagreements": int((desc.strict != ours.strict).sum()),
            "strict_hits": int(desc.strict.sum()),
            "weighted_strict": float(100 * np.average(desc.strict.astype(float), weights=w)),
            "weighted_score": float(np.average(desc.score, weights=w)),
            "evaluator_errors": int(desc.error.fillna("").astype(str).ne("").sum()),
        }
    return out


# --------------------------------------------------------------------------------------- figures


def label_bars(ax, bars, fmt="{:.0f}", size=7.5):
    for b in bars:
        ax.annotate(
            fmt.format(b.get_height()),
            (b.get_x() + b.get_width() / 2, b.get_height()),
            xytext=(0, 2),
            textcoords="offset points",
            ha="center",
            fontsize=size,
            color=TEXT_2,
        )


def figure_test(test: dict, public: dict) -> None:
    """Strict feasibility on all, degenerate and healthy targets."""
    rows = [
        ("Círculos\n(público)", public["coilstellaration-circle-baseline@77e1917:model"]),
        ("MLP", test["mlp"]),
        ("ResMLP", test["res_mlp"]),
        ("Receta\nfiel", test["recipe_faithful"]),
        ("Receta\nD-026/D-027", test["recipe_d026_d027"]),
        ("direct\n(público, mejor)", public["coilstellaration-direct@083eae4:model"]),
    ]

    def triple(r):
        if "groups" in r:
            g = r["groups"]
            return [
                r["strict"]["mean"],
                *(g[k]["strict"]["mean"] for k in ("degenerate", "healthy")),
            ]
        return [r["strict"], r["strict_degenerate"], r["strict_healthy"]]

    y = np.array([triple(r) for _, r in rows])
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 2.9), sharey=True)
    titles = ("Todos (2,771)", "Objetivos degenerados (500)", "Objetivos sanos (2,271)")
    for ax, title, v in zip(axes, titles, y.T, strict=True):
        label_bars(ax, ax.bar(np.arange(len(rows)), v, 0.62, color=BLUE), "{:.1f}")
        ax.set_title(title)
        ax.set_xticks(
            np.arange(len(rows)), [r[0] for r in rows], fontsize=6, rotation=35, ha="right"
        )
        ax.grid(axis="x", visible=False)
        ax.set_ylim(0, 110)
    axes[0].set_ylabel("Strict (%)")
    plotting.save(fig, "r1_strict_by_target")


def figure_strata(test: dict, public: dict) -> None:
    series = {
        "Receta fiel": [test["recipe_faithful"]["groups"][s]["strict"]["mean"] for s in STRATA],
        "Receta D-026/D-027": [
            test["recipe_d026_d027"]["groups"][s]["strict"]["mean"] for s in STRATA
        ],
        "direct público (083eae4)": list(
            public["coilstellaration-direct@083eae4:model"]["strata"].values()
        ),
    }
    fig, ax = plt.subplots(figsize=(6.2, 2.9))
    for i, (name, v) in enumerate(series.items()):
        bars = ax.bar(np.arange(3) + (i - 1) * 0.27, v, 0.25, label=name, color=CATEGORICAL[i])
        label_bars(ax, bars, "{:.1f}")
    ax.set_xticks(range(3), STRATA)
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Strict en test (%)")
    ax.legend(loc="upper left")
    plotting.save(fig, "r2_strict_by_stratum")


def training_logs() -> dict[str, list[pd.DataFrame]]:
    paths = {
        "Receta fiel": [
            COLAB / "runs/long_even_none/log.jsonl",
            FINAL / "runs/recipe_faithful_s1/log.jsonl",
            FINAL / "runs/recipe_faithful_s2/log.jsonl",
        ],
        "Receta D-026/D-027": [
            FINAL / "runs/recipe_d026_d027_s0/log.jsonl",
            FINAL / "runs/recipe_d026_d027_s1/log.jsonl",
            KAGGLE / "coilgen-recipe-final-2/out/runs/recipe_d026_d027_s2/log.jsonl",
        ],
    }
    out = {}
    for name, files in paths.items():
        out[name] = []
        for f in files:
            rows = [json.loads(x) for x in f.read_text().splitlines()]
            rows = [r for r in rows if r.get("phase") == "physics" and "val" in r]
            frame = pd.DataFrame(
                {
                    "step": [r["step"] for r in rows],
                    "strict": [100 * r["val"]["strict"] for r in rows],
                }
            )
            out[name].append(frame.drop_duplicates("step", keep="last").set_index("step"))
    return out


def figure_training(logs: dict[str, list[pd.DataFrame]]) -> dict:
    fig, ax = plt.subplots(figsize=(6.2, 2.9))
    out = {}
    for (name, frames), color in zip(logs.items(), CATEGORICAL, strict=False):
        table = pd.concat(frames, axis=1, join="inner").sort_index()
        for c in range(table.shape[1]):
            ax.plot(table.index / 1e3, table.iloc[:, c], color=color, lw=0.8, alpha=0.3)
        ax.plot(table.index / 1e3, table.mean(axis=1), color=color, label=name)
        mean = table.mean(axis=1)
        out[name] = {
            str(s): float(mean.iloc[mean.index.get_indexer([s], "nearest")[0]])
            for s in (10_000, 20_000, 40_000, 60_000, 80_000, 100_000)
        }
    ax.set_xlabel("Pasos de la fase física (miles)")
    ax.set_ylabel("Strict en validación (%)")
    ax.set_ylim(0, None)
    ax.legend(loc="lower right")
    plotting.save(fig, "r3_training")
    return out


def figure_mlp(study: dict) -> None:
    rows = [
        ("Nuestro bucle,\nentrenamiento completo", "full"),
        ("Nuestro bucle,\nparado en 55,000 pasos", "stopped_55k"),
        ("Bucle de upstream,\nlímite de 30 min", "upstream_loop"),
    ]
    fig, ax = plt.subplots(figsize=(6.2, 2.1))
    for i, (_, key) in enumerate(rows):
        s = study[key]["score"]
        ax.plot(s["seeds"], [i] * len(s["seeds"]), "o", ms=8, mfc=BLUE, mec="white", mew=1.2)
        ax.plot([s["mean"]] * 2, [i - 0.28, i + 0.28], color=TEXT, lw=1.5)
        ax.annotate(
            f"media {s['mean']:.3f}",
            (s["mean"], i - 0.3),
            ha="center",
            va="bottom",
            fontsize=7.5,
            color=TEXT_2,
        )
    ax.set_yticks(range(3), [r[0] for r in rows])
    ax.set_ylim(2.5, -0.65)
    ax.set_xlabel("S medio en validación (cada punto es una seed)")
    ax.grid(axis="y", visible=False)
    plotting.save(fig, "r4_mlp_training_length")


def figure_failures(frames: list[pd.DataFrame]) -> None:
    ok = ~degenerate(frames[0])
    eps = stack(frames, "violation/eps")[:, ok].ravel()
    eps = eps[eps > TOL]
    stratum = np.tile(frames[0].stratum.to_numpy()[ok], len(frames))
    stratum = stratum[stack(frames, "violation/eps")[:, ok].ravel() > TOL]
    fig, ax = plt.subplots(figsize=(6.2, 2.7))
    edges = np.logspace(-3, 1, 33)
    ax.hist(
        [eps[stratum == s] for s in STRATA],
        edges,
        stacked=True,
        color=[STRATUM_COLORS[s] for s in STRATA],
        label=list(STRATA),
        edgecolor="white",
        linewidth=0.6,
    )
    ax.axvline(np.median(eps), color=TEXT, lw=1.2)
    ax.annotate(
        f"mediana {100 * np.median(eps):.0f} %",
        (np.median(eps), ax.get_ylim()[1] * 0.96),
        xytext=(5, 0),
        textcoords="offset points",
        fontsize=8,
        color=TEXT,
        va="top",
    )
    ax.set_xscale("log")
    ax.set_xticks([1e-3, 1e-2, 1e-1, 1, 10], ["0.1 %", "1 %", "10 %", "100 %", "1000 %"])
    ax.set_xlabel("Exceso de ε sobre su objetivo")
    ax.set_ylabel("Predicciones (3 seeds)")
    ax.legend(loc="upper left")
    plotting.save(fig, "r5_eps_excess")


def figure_coils(frames: list[pd.DataFrame]) -> dict:
    """Success, typical failure and severe failure of one recipe seed on validation targets."""
    import jax

    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    from coilgen.eval.sets import load_eval_set
    from coilgen.models.predictor import Predictor
    from coilgen.physics import curves, metrics, surface
    from coilgen.physics.symmetry import image_maps

    x = frames[1]  # seed 1, the median seed on validation
    ok = ~degenerate(x)
    tight = x[ok & (x.stratum == "tight")]
    failed = x[ok & ~x.strict.astype(bool)]
    order = failed.score.sort_values()
    picks = {
        "Acierto (tight)": tight[tight.strict.astype(bool)].score.sort_index().index[0],
        "Fallo típico (S mediano)": order.index[len(order) // 2],
        "Fallo grave (percentil 2)": order.index[len(order) // 50],
    }
    es = load_eval_set("val-full", "fixed_shape")
    position = {r: i for i, r in enumerate(es.requirements_id)}
    model = Predictor.load(KAGGLE / "push/checkpoints/recipe_d026_d027_s1.npz")
    fig = plt.figure(figsize=(9.2, 3.0))
    out, images = {}, []
    for c, (title, rid) in enumerate(picks.items()):
        e = es.take(np.array([position[rid]]))
        coeffs, currents = model.predict(e.r_cos, e.z_sin, e.targets, e.nfp, e.n_coils)
        nfp, k = int(e.nfp[0]), int(e.n_coils[0])
        r, z = jnp.asarray(e.r_cos[0]), jnp.asarray(e.z_sin[0])
        cf, cu = jnp.asarray(coeffs[0, :k], float), jnp.asarray(currents[0, :k], float)
        th, ph = np.meshgrid(
            np.linspace(0, 2 * np.pi, 65), np.linspace(-np.pi / nfp, np.pi / nfp, 129)
        )  # one field period
        p, normals = surface.points_and_normals(
            r, z, nfp, jnp.asarray(th.ravel()), jnp.asarray(ph.ravel())
        )
        eps = np.asarray(metrics.normalized_field_error(p, normals, cf, cu, nfp, 401))
        p, eps = np.asarray(p).reshape(*th.shape, 3), eps.reshape(th.shape)
        lines = np.asarray(curves.evaluate(cf, curves.parameter_grid(200)))
        lines = np.einsum("jac,kpc->jkpa", image_maps(nfp)[0][:2], lines).reshape(-1, 200, 3)
        ax = fig.add_subplot(1, 3, c + 1, projection="3d", computed_zorder=False)
        images.append(plt.matplotlib.colors.LogNorm(1e-4, 1e-1))
        ramp = plt.matplotlib.colors.LinearSegmentedColormap.from_list(
            "blue", ["#e4effc", "#84b9f3", "#257de0", "#0e3d7e"]
        )
        ax.plot_surface(
            p[..., 0],
            p[..., 1],
            p[..., 2],
            facecolors=ramp(images[-1](np.maximum(eps, 1e-4))),
            rstride=1,
            cstride=1,
            shade=False,
            linewidth=0,
            antialiased=False,
            zorder=1,
        )
        view = np.array([np.cos(np.radians(25)), 0.0, np.sin(np.radians(25))])
        for line in np.concatenate([lines, lines[:, :1]], 1):
            axis = line[:-1].mean(0)
            front = (line - axis) @ view > 0  # nearer than the coil's centre
            for keep, z_order, alpha in ((~front, 0, 0.45), (front, 2, 1.0)):
                part = np.where((keep | np.roll(keep, 1))[:, None], line, np.nan)
                ax.plot(*part.T, color=TEXT, lw=1.3, alpha=alpha, zorder=z_order)
        low, high = lines.min((0, 1)), lines.max((0, 1))
        ax.set(xlim=(low[0], high[0]), ylim=(low[1], high[1]), zlim=(low[2], high[2]))
        ax.set_box_aspect(high - low, zoom=1.2)
        ax.view_init(25, 0)
        ax.set_axis_off()
        row = x.loc[rid]
        ax.set_title(
            f"{title}\nS = {row.score:.2f} · ε = {100 * row['achieved/eps']:.2f} % "
            f"(objetivo {100 * row['target/eps']:.2f} %)",
            fontsize=8,
        )
        out[title] = {"requirements_id": rid, "stratum": row.stratum, "score": float(row.score)} | {
            m: [float(row[f"achieved/{m}"]), float(row[f"target/{m}"])] for m in METRICS
        }
    bar = fig.colorbar(
        plt.cm.ScalarMappable(images[0], ramp), ax=fig.axes, shrink=0.6, pad=0.02, fraction=0.02
    )
    bar.set_label("|B·n| / |B|")
    plotting.save(fig, "r6_coils")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--coils", action="store_true", help="also draw the 3D figure")
    args = parser.parse_args()
    plotting.setup()
    plt.rcParams["axes.axisbelow"] = True
    plotting.FIG_DIR = REPO_ROOT / "docs/reports/figures/fase2"
    path = plotting.FIG_DIR / "numbers_results.json"
    numbers = json.loads(path.read_text()) if path.exists() else {}

    val = {k: load_seeds(v) for k, v in VAL.items()}
    root = KAGGLE / "coilgen-test-1/out/eval"
    test = {k: load_seeds(next(root.glob(f"{k}_s{s}/*_test")) for s in range(3)) for k in TEST}
    numbers["val"] = {k: summary(v) for k, v in val.items()}
    numbers["test"] = {k: summary(v) for k, v in test.items()}
    numbers["paper"] = {
        k: dict(zip(("score", "score_std", "strict", "strict_std"), v, strict=True))
        for k, v in PAPER.items()
    }
    recipes = ("recipe_faithful", "recipe_d026_d027")
    numbers["d026_d027_minus_faithful"] = {
        "val": difference(*(val[r] for r in recipes)),
        "test": difference(*(test[r] for r in recipes)),
    }
    healthy = ~degenerate(val["res_mlp"][0])
    numbers["references_minus_proxima_healthy"] = {
        k: difference(val["res_mlp"], val[k], healthy)
        for k in ("refs_unfiltered", "refs_thresholds", "refs_downweighted")
    }
    d = test["recipe_faithful"][0]
    numbers["public"], _ = public_direct(
        d.index.to_numpy(), degenerate(d), {r: test[r] for r in recipes}
    )
    numbers["mlp_training_length"] = mlp_study()
    numbers["failures_healthy_test"] = {r: failures(test[r]) for r in recipes}

    numbers["desc"] = desc_confirmation(val)

    figure_test(numbers["test"], numbers["public"])
    figure_strata(numbers["test"], numbers["public"])
    numbers["strict_by_step"] = figure_training(training_logs())
    figure_mlp(numbers["mlp_training_length"])
    figure_failures(test["recipe_d026_d027"])
    if args.coils:
        numbers["coil_examples"] = figure_coils(val["recipe_d026_d027"])
    path.write_text(json.dumps(numbers, indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
