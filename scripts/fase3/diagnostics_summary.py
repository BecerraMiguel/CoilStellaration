"""Numbers and figures of the Phase 3 diagnostics (called by ``diagnostics.py summary``).

Reads ``outputs/fase3/`` and the Phase 2 result tables; writes ``numbers_diagnostics.json`` and the
figures of ``docs/reports/figures/fase3/``. Besides E1-E6 it computes three analyses that were
added after seeing E6 or came from the literature notes (marked ``exploratory``): error against the
distance to the nearest training boundary, ConStellaration boundaries without coils, and whether
the geometric penalties are active where the field fails.
"""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.dataset as pads
from diagnostics import MAIN, OUT, SEEDS, healthy_validation, known_results, load
from scipy.stats import spearmanr

from coilgen.analysis import plotting
from coilgen.analysis.scoring import STRICT_TOL, instance_scores
from coilgen.data import STRATA, load_data_config
from coilgen.data.config import REPO_ROOT
from coilgen.data.loading import load_boundaries, load_results, snapshot_dir
from coilgen.eval.stats import bootstrap_ci, paired_comparison
from coilgen.training.config import DataConfig
from coilgen.training.data import load_rows

FIG = REPO_ROOT / "docs" / "reports" / "figures" / "fase3"
BLUE, ORANGE, GREEN = plotting.CATEGORICAL[:3]
BOUNDARY_KEYS = ["boundary.r_cos", "boundary.z_sin"]


def quantiles(x, qs=(0.05, 0.5, 0.95)) -> list[float]:
    return [float(v) for v in np.quantile(np.asarray(x, float), qs)]


def save(fig, name: str) -> None:
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def has(name: str) -> bool:
    return any(".tmp" not in p.name for p in (OUT / name).glob("*.npz"))


# ------------------------------------------------------------------------------------------------
def spectra() -> dict:
    d, out = load("e1a"), {}
    strict = d["strict"].astype(bool)
    sizes = np.arange(25)
    inside = {
        who: np.stack([d[f"{who}_energy"][:, : k + 1, : k + 1].sum((1, 2)) for k in sizes], 1)
        for who in ("model", "reference")
    }
    for who in inside:
        for label, m in {"pass": strict, "fail": ~strict}.items():
            share = np.median(inside[who][m], 0)
            rest = d[f"{who}_max"][m] / d["target"][m][:, 3:]
            out[f"{who}_{label}"] = {
                "n": int(m.sum()),
                "energy_within_4": float(share[4]),
                "k_for_90_percent": int(np.argmax(share >= 0.9)),
                "eps_over_target": float(np.median(rest[:, 0])),
                "eps_over_target_without_modes_up_to": {
                    k: float(np.median(rest[:, k])) for k in (4, 6, 8, 12, 16)
                },
                "share_meeting_eps_without_modes_up_to": {
                    k: float((rest[:, k] <= 1).mean()) for k in (0, 4, 6, 7, 8)
                },
                "max_over_rms": float(np.median(d[f"{who}_max"][m][:, 0] / d[f"{who}_rms"][m])),
                "rms_over_target": float(np.median(d[f"{who}_rms"][m] / d["target"][m][:, 3])),
            }
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.6, 3.2))
    for who, label, color in (
        ("model", "predicción que falla", ORANGE),
        ("reference", "referencia DESC (mismos casos)", BLUE),
    ):
        low, mid, high = np.quantile(inside[who][~strict], (0.1, 0.5, 0.9), axis=0)
        a.plot(sizes, mid, color=color, label=label)
        a.fill_between(sizes, low, high, color=color, alpha=0.15, lw=0)
    a.axvline(4, color=plotting.AXIS, lw=1, ls="--")
    a.text(4.3, 0.03, "modos de la frontera", color=plotting.TEXT_2, fontsize=8)
    a.set(xlabel="k: modos con |m|, |n| ≤ k", ylabel="parte de la energía de B·n/|B|")
    a.set(xlim=(0, 20), ylim=(0, 1.02), xticks=range(0, 21, 4))
    a.legend(loc="lower right", bbox_to_anchor=(1, 0.12))
    rest = d["model_max"][~strict] / d["target"][~strict][:, 3:]
    low, mid, high = np.quantile(rest, (0.1, 0.5, 0.9), axis=0)
    ks = np.arange(rest.shape[1])
    b.plot(ks, mid, color=ORANGE)
    b.fill_between(ks, low, high, color=ORANGE, alpha=0.15, lw=0)
    b.axhline(1, color=plotting.TEXT_2, lw=1, ls="--")
    b.text(20, 1.05, "objetivo", ha="right", color=plotting.TEXT_2, fontsize=8)
    b.set(xlabel="k: se anulan los modos con |m|, |n| ≤ k", ylabel="ε que quedaría / objetivo")
    b.set(xlim=(0, 20), ylim=(0, None), xticks=range(0, 21, 4))
    fig.tight_layout()
    save(fig, "d1_spectrum")
    return out


def operator() -> dict:
    d, out = load("e1b"), {}
    for key, name in (("d05", "0.5 a"), ("dtarget", "target d_CP"), ("d10", "1.0 a")):
        ok = d[f"{key}_regular"].astype(bool)
        s = d[f"{key}_singular"][ok]
        out[name] = {
            "diagonal_share": quantiles(d[f"{key}_diagonal"][ok]),
            "regular_surfaces": [int(ok.sum()), len(ok)],
            "condition_number": float(np.median(s[:, 0] / s[:, -1])),
        }
    return out


def directions() -> dict:
    d, out = load("e2"), {}
    out["n"] = len(d["singular"])
    out["field_directions_above"] = {
        c: float(np.median(d[f"rank_{c}"])) for c in (0.1, 0.01, 0.001)
    }
    for j, name in enumerate(("d_CC", "d_CP", "kappa")):
        out[name] = {"eps_change_free": quantiles(d[f"eps_free_{j}"], (0.1, 0.5, 0.9))}
        change = d[f"eps_free_{j}"] - 1
        out[name]["share_eps_changes_over_5_percent"] = float((np.abs(change) > 0.05).mean())
        out[name]["share_eps_worsens_over_5_percent"] = float((change > 0.05).mean())
        for c in (0.1, 0.01):
            out[name][f"gradient_kept_cut_{c}"] = float(np.median(d[f"kept_{c}_{j}"]))
            out[name][f"eps_change_null_cut_{c}"] = quantiles(
                d[f"eps_null_{c}_{j}"], (0.1, 0.5, 0.9)
            )
    cos = np.median(d["geometry_cosines"], 0)
    out["median_cosines_between_geometry_gradients"] = [cos[0, 1], cos[0, 2], cos[1, 2]]
    s = np.median(d["singular"] / d["singular"][:, :1], 0)
    out["singular_value_share"] = {k: float(s[k - 1]) for k in (10, 50, 100, 150, 200)}
    return out


def conflicts() -> dict:
    d = load("e3")
    names = ("field", "d_CC", "d_CP", "kappa")
    cos, f = d["cosines"], d["field_direction"].astype(float)
    between = (f @ f.T)[np.triu_indices(len(f), 1)]
    rows = d["row_cosines"][:, :, 0].reshape(-1, 4)  # with the field, where both are active
    row = [float(np.median(rows[rows[:, j] != 0, j])) for j in (1, 2, 3)]
    active = (d["values"] > 0).mean((0, 1))
    gram = cos * d["norms"][:, :, None] * d["norms"][:, None]
    geometry = gram[:, 1:, 1:].sum((1, 2))
    with_geometry = gram[:, 0, 1:].sum(1) / np.sqrt(gram[:, 0, 0] * np.maximum(geometry, 1e-30))
    return {
        "batches": len(cos),
        "gradient_norm_over_field": dict(
            zip(names, np.median(d["norms"] / d["norms"][:, :1], 0).tolist(), strict=True)
        ),
        "cosine_with_field": {
            n: quantiles(cos[:, 0, j], (0.1, 0.5, 0.9)) for j, n in enumerate(names) if j
        },
        "cosine_of_field_with_all_geometry": quantiles(with_geometry, (0.1, 0.5, 0.9)),
        "batches_with_negative_cosine_with_geometry": float((with_geometry < 0).mean()),
        "cosine_of_field_gradient_between_batches": quantiles(between, (0.1, 0.5, 0.9)),
        "pcgrad_relative_change": quantiles(d["pcgrad_change"], (0.1, 0.5, 0.9)),
        "rows_with_active_penalty": dict(zip(names, active.tolist(), strict=True)),
        "median_row_cosine_with_field": dict(zip(names[1:], row, strict=True)),
    }


# ------------------------------------------------------------------------------------------------
def rates(score, strict, boundary) -> dict:
    ci = bootstrap_ci(score, strict, boundary)
    return {
        "strict": [float(np.mean(strict)), *ci["strict_feasibility"]],
        "S": [float(np.mean(score)), *ci["mean"]],
    }


def seeds_table(es) -> tuple[np.ndarray, np.ndarray]:
    tables = [known_results(k, es) for k in SEEDS]
    return tuple(np.stack([t[c].to_numpy(float) for t in tables]) for c in ("score", "strict"))


def ensembles(es) -> dict:
    score, strict = seeds_table(es)
    b = es.boundary_id
    out = {"n": len(es), "mean_seed": rates(score.mean(0), strict.mean(0), b)}
    best = strict.max(0)
    out["best_of_6_oracle"] = rates(score.max(0), best, b)
    diff = paired_comparison(score.max(0), score.mean(0), best, strict.mean(0), b)
    out["best_of_6_minus_mean_seed"] = diff
    out["solved_by"] = {"all": float(strict.min(0).mean()), "none": float(1 - best.mean())}
    if not has("e4"):
        return out
    d = load("e4")
    where = {r: k for k, r in enumerate(es.requirements_id)}
    pos = np.array([where[r] for r in d["id"]])
    out["averages_n"] = len(pos)
    for name in ("average_6", "average_ours"):
        s = instance_scores(d[name], es.targets[pos])
        members = [j for j, k in enumerate(SEEDS) if name == "average_6" or k.startswith("ours")]
        ref_score, ref_strict = score[members][:, pos].mean(0), strict[members][:, pos].mean(0)
        out[name] = rates(s["score"], s["strict"], b[pos]) | {
            "members": rates(ref_score, ref_strict, b[pos]),
            "minus_members": paired_comparison(
                s["score"], ref_score, s["strict"], ref_strict, b[pos]
            ),
            "eps_over_target": float(np.median(d[name][:, 3] / es.targets[pos, 3])),
            "meets": (s["violations"] <= STRICT_TOL).mean(0).tolist(),
        }
    return out


def correctors() -> dict:
    d, out = load("e5"), {}
    n = len(d["target"])
    start = instance_scores(d["start"], d["target"])
    out["n"] = n
    out["start"] = {"strict": float(start["strict"].mean()), "S": float(start["score"].mean())}
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.6, 3.1))
    styles = {
        "joint": ("conjunto (control)", BLUE),
        "null": ("alternado, espacio nulo", GREEN),
        "free": ("alternado, libre", ORANGE),
    }
    for mode, (label, color) in styles.items():
        m = d[f"{mode}_metrics"]
        s = instance_scores(m, d["target"][:, None])
        solved = s["strict"][:, -1]
        out[mode] = {
            "strict_by_round": s["strict"].mean(0).tolist(),
            "S_by_round": s["score"].mean(0).tolist(),
            "median_eps_over_target": float(np.median(m[:, -1, 3] / d["target"][:, 3])),
            "missed": (s["violations"][:, -1] > STRICT_TOL).mean(0).tolist(),
            "moved_mm": quantiles(1e3 * d[f"{mode}_moved"][:, -1], (0.1, 0.5, 0.9)),
            "moved_mm_if_solved": quantiles(1e3 * d[f"{mode}_moved"][solved, -1], (0.1, 0.5, 0.9))
            if solved.any()
            else None,
        }
        rounds = np.arange(m.shape[1] + 1)
        a.plot(rounds, 100 * np.r_[0, s["strict"].mean(0)], "o-", color=color, label=label, ms=4)
        b.plot(rounds, np.r_[start["score"].mean(), s["score"].mean(0)], "o-", color=color, ms=4)
    a.set(xlabel="ronda", ylabel="strict (%)", ylim=(0, 102), xticks=rounds)
    b.set(xlabel="ronda", ylabel="S media", ylim=(0, 1.02), xticks=rounds)
    a.legend(loc="upper left")
    fig.tight_layout()
    save(fig, "d4_correctors")
    return out


# ------------------------------------------------------------------------------------------------
def generalisation(es) -> dict:
    d = load("e6")
    val = known_results(MAIN, es)
    tr = instance_scores(d["metrics"], d["target"])
    out = {
        "train": rates(tr["score"], tr["strict"], d["boundary"]) | {"n": len(d["target"])},
        "validation": rates(val["score"], val["strict"], es.boundary_id) | {"n": len(es)},
    }
    ratio = {
        "train": d["metrics"][:, 3] / d["target"][:, 3],
        "validation": (val["achieved/eps"] / val["target/eps"]).to_numpy(),
    }
    out["train"]["eps_over_target"] = float(np.median(ratio["train"]))
    out["validation"]["eps_over_target"] = float(np.median(ratio["validation"]))
    out["train"]["meets_eps"] = float((tr["violations"][:, 3] <= STRICT_TOL).mean())
    out["validation"]["meets_eps"] = float((val["violation/eps"] <= STRICT_TOL).mean())
    by = {"train": [], "validation": []}
    for j, name in enumerate(STRATA):
        by["train"].append(float(tr["strict"][d["stratum"] == j].mean()))
        by["validation"].append(float(val["strict"][es.stratum == name].mean()))
        share = [float((d["stratum"] == j).mean()), float((es.stratum == name).mean())]
        out[name] = {"train": by["train"][-1], "validation": by["validation"][-1], "share": share}
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.6, 3.1))
    labels = ["todos los sanos", *STRATA]
    for k, (who, color, text) in enumerate(
        (("train", BLUE, "fronteras de entrenamiento"), ("validation", ORANGE, "fronteras nuevas"))
    ):
        y = 100 * np.array([out[who]["strict"][0], *by[who]])
        bars = a.bar(np.arange(4) + 0.38 * k - 0.19, y, 0.35, color=color, label=text)
        a.bar_label(bars, fmt="%.0f", fontsize=8, color=plotting.TEXT_2)
        x = np.sort(ratio[who])
        b.plot(x, 100 * np.arange(1, len(x) + 1) / len(x), color=color)
    a.set_xticks(range(4), labels)
    a.set(ylabel="strict (%)", ylim=(0, 105))
    a.legend(loc="upper left")
    b.axvline(1, color=plotting.TEXT_2, lw=1, ls="--")
    b.set(xlabel="ε conseguido / objetivo", ylabel="instancias por debajo (%)")
    b.set(xlim=(0.3, 5), ylim=(0, 100), xscale="log")
    b.set_xticks([0.5, 1, 2, 4], ["0.5", "1", "2", "4"])
    b.minorticks_off()
    fig.tight_layout()
    save(fig, "d2_generalisation")
    return out


def blends() -> dict:
    """Exploratory (asked by the cold review): E6's model on fresh blended boundaries."""
    d = load("e7")
    s = instance_scores(d["metrics"], d["target"])
    crossing = self_crossing(d["x"])
    opposite = d["opposite"].astype(bool)
    out = rates(s["score"], s["strict"], d["boundary"]) | {
        "n": len(crossing),
        "meets_eps": float((s["violations"][:, 3] <= STRICT_TOL).mean()),
        "eps_over_target": float(np.median(d["metrics"][:, 3] / d["target"][:, 3])),
        "crossing_share": float(crossing.mean()),
    }
    groups = {
        "no_crossing": ~crossing,
        "crossing": crossing,
        "same_sense": ~opposite,
        "same_sense_small_weight": ~opposite & (d["weight"] < 0.2),
    }
    for name, m in groups.items():
        ci = bootstrap_ci(s["score"][m], s["strict"][m], d["boundary"][m])
        out[name] = {
            "n": int(m.sum()),
            "strict": [float(s["strict"][m].mean()), *ci["strict_feasibility"]],
        }
    return out


def nearest(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Distance from each row of ``a`` to the nearest row of ``b``."""
    out, b2 = [], (b * b).sum(1)
    for s in range(0, len(a), 250):
        x = a[s : s + 250]
        out.append(np.sqrt(np.maximum(((x * x).sum(1)[:, None] + b2 - 2 * x @ b.T).min(1), 0)))
    return np.concatenate(out)


def flat(r_cos, z_sin) -> np.ndarray:
    parts = [np.asarray(v, np.float64).reshape(len(v), -1) for v in (r_cos, z_sin)]
    return np.concatenate(parts, 1).astype(np.float32)


def unused_boundaries() -> np.ndarray:
    """Symmetric N_FP = 3 ConStellaration boundaries that CoilStellaration never uses."""
    cfg = load_data_config()
    root = snapshot_dir(cfg.constellaration, allow_patterns=["data/*", "README.md"]) / "data"
    ds = pads.dataset(sorted(root.glob("*.parquet")), format="parquet")
    keep = (pads.field("boundary.n_field_periods") == 3) & pads.field(
        "boundary.is_stellarator_symmetric"
    )
    df = ds.to_table(columns=["plasma_config_id", *BOUNDARY_KEYS], filter=keep).to_pandas()
    df = df.drop_duplicates("plasma_config_id")
    used = set(load_results(["constellaration_boundary_id"])["constellaration_boundary_id"])
    df = df[~df["plasma_config_id"].isin(used)]
    return flat(*(np.stack([np.stack(v) for v in df[k]]) for k in BOUNDARY_KEYS))


def coverage(es) -> dict:
    """Exploratory: error against the distance (in boundary coefficients) to the training set."""
    score, strict = seeds_table(es)
    tables = [known_results(k, es) for k in SEEDS]
    ratio = np.exp(np.mean([np.log(t["achieved/eps"] / t["target/eps"]) for t in tables], 0))
    rows = load_rows(DataConfig(track="fixed_shape", rows="benchmark"), "train", 5)
    train = flat(rows.r_cos, rows.z_sin)[np.unique(rows.boundary)]
    _, first, back = np.unique(es.boundary_id, return_index=True, return_inverse=True)
    val = flat(es.r_cos[first], es.z_sin[first])
    d = nearest(val, train)
    dist = d[back]
    edges = np.quantile(dist, np.linspace(0, 1, 6))
    group = np.clip(np.searchsorted(edges, dist, side="right") - 1, 0, 4)
    per_boundary = pd.DataFrame({"b": back, "S": score.mean(0), "r": np.log(ratio)})
    per_boundary = per_boundary.groupby("b").mean()
    out = {
        "train_boundaries": len(train),
        "validation_boundaries": len(val),
        "distance": quantiles(d),
        "spearman_by_boundary": {
            "S": [float(x) for x in spearmanr(d, per_boundary["S"])],
            "eps_over_target": [float(x) for x in spearmanr(d, per_boundary["r"])],
        },
        "quintiles": [
            {
                "distance": [float(edges[q]), float(edges[q + 1])],
                "strict": float(strict.mean(0)[group == q].mean()),
                "S": float(score.mean(0)[group == q].mean()),
                "eps_over_target": float(np.median(ratio[group == q])),
                "tight_share": float((es.stratum[group == q] == "tight").mean()),
            }
            for q in range(5)
        ],
    }
    pool = unused_boundaries()
    with_pool = np.minimum(d, nearest(val, pool))
    out["unused_nfp3_boundaries"] = {
        "n": len(pool),
        "distance_with_pool": quantiles(with_pool),
        "median_ratio": float(np.median(with_pool / d)),
        "share_closer": float((with_pool < 0.999 * d).mean()),
    }
    # exact symmetry phi -> phi + pi / N_FP: coefficients times (-1)^n
    sign = np.tile((-1.0) ** np.abs(np.arange(9) - 4), 10).astype(np.float32)
    used = load_boundaries()
    used = used[used["n_field_periods"] == 3]
    everything = flat(np.stack(used["r_cos"].to_list()), np.stack(used["z_sin"].to_list()))
    out["half_period_shift"] = {
        "distance_of_images_to_training": quantiles(nearest(train * sign, train)),
        "training_spacing": quantiles(_spacing(train)),
        "n_used_nfp3": len(everything),
        "median_distance_with_images": float(
            np.median(np.minimum(d, nearest(val, train * sign)) / d)
        ),
    }
    fig, ax = plt.subplots(figsize=(5.4, 3.0))
    x = np.arange(5)
    y = [q["S"] for q in out["quintiles"]]
    bars = ax.bar(x, y, 0.6, color=BLUE)
    ax.bar_label(bars, fmt="%.2f", fontsize=8, color=plotting.TEXT_2)
    ticks = [f"{edges[q]:.3f}–{edges[q + 1]:.3f}" for q in range(5)]
    ax.set_xticks(x, ticks, fontsize=8)
    ax.set(xlabel="distancia a la frontera de entrenamiento más cercana (m)", ylabel="S media")
    ax.set(ylim=(0, 0.85))
    save(fig, "d3_distance")
    return out


def flip_theta(x: np.ndarray) -> np.ndarray:
    """Coefficients of the same surface with theta reversed (``x [n, 90]``: r_cos, z_sin)."""
    r, z = x[:, :45].reshape(-1, 5, 9), x[:, 45:].reshape(-1, 5, 9)
    r_new, z_new = r[:, :, ::-1].copy(), -z[:, :, ::-1]
    r_new[:, 0], z_new[:, 0] = r[:, 0], z[:, 0]  # m = 0 does not depend on theta
    return np.concatenate([r_new.reshape(len(x), -1), z_new.reshape(len(x), -1)], 1)


def _crosses(p: np.ndarray) -> np.ndarray:
    """Whether each closed polygon ``p [B, T, 2]`` has two edges that cross."""
    i, j = np.triu_indices(p.shape[1], 2)
    keep = ~((i == 0) & (j == p.shape[1] - 1))
    i, j = i[keep], j[keep]
    q = np.roll(p, -1, 1)

    def side(a, b, c):
        u, v = b - a, c - a
        return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0] > 0

    a, b, c, d = p[:, i], q[:, i], p[:, j], q[:, j]
    return ((side(a, b, c) != side(a, b, d)) & (side(c, d, a) != side(c, d, b))).any(1)


def self_crossing(x: np.ndarray, n_theta: int = 64, n_phi: int = 6) -> np.ndarray:
    """Whether some constant-phi section of each boundary crosses itself."""
    theta = 2 * np.pi * np.arange(n_theta) / n_theta
    bad = np.zeros(len(x), bool)
    m, n = np.arange(5)[:, None, None], (np.arange(9) - 4)[None, :, None]
    r_cos, z_sin = x[:, :45].reshape(-1, 5, 9), x[:, 45:].reshape(-1, 5, 9)
    for phase in np.pi * np.arange(n_phi) / (n_phi - 1):  # N_FP phi over half a period
        ang = m * theta - n * phase
        r = np.einsum("bmn,mnt->bt", r_cos, np.cos(ang))
        bad |= _crosses(np.stack([r, np.einsum("bmn,mnt->bt", z_sin, np.sin(ang))], -1))
    return bad


def section(x: np.ndarray, phase: float, theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(R, Z)`` of one boundary (``x [90]``) at ``N_FP phi = phase``."""
    m, n = np.arange(5)[:, None, None], (np.arange(9) - 4)[None, :, None]
    ang = m * theta - n * phase
    r, z = x[:45].reshape(5, 9, 1), x[45:].reshape(5, 9, 1)
    return (r * np.cos(ang)).sum((0, 1)), (z * np.sin(ang)).sum((0, 1))


def blend_figure(train, canonical, blend, i, j, mean, c_mean, candidates) -> None:
    """One blend of two training boundaries, before and after unifying the sense of theta."""
    k = int(np.flatnonzero(candidates)[0])
    theta = np.linspace(0, 2 * np.pi, 200)
    raw, clean = blend(train, mean)[k], blend(canonical, c_mean)[k]
    phases = np.pi * np.arange(6) / 5
    phase = next(p for p in phases if self_crossing_at(raw, p))
    fig, axes = plt.subplots(1, 3, figsize=(8.6, 3.0), sharex=True, sharey=True)
    arrow = {"arrowstyle": "-|>", "lw": 1.6, "shrinkA": 0, "shrinkB": 0}
    for x, color, label in ((train[i[k]], BLUE, "frontera A"), (train[j[k]], GREEN, "frontera B")):
        r, z = section(x, phase, theta)
        axes[0].plot(r, z, color=color, label=label)
        axes[0].annotate("", (r[14], z[14]), (r[6], z[6]), arrowprops=arrow | {"color": color})
    for ax, x in ((axes[1], raw), (axes[2], clean)):
        ax.plot(*section(x, phase, theta), color=ORANGE)
    titles = ("dos fronteras reales", "su mezcla hoy", "su mezcla con θ unificado")
    for ax, title in zip(axes, titles, strict=True):
        ax.set_title(title)
        ax.set_aspect("equal")
        ax.set_xlabel("R (m)")
    axes[0].set_ylabel("Z (m)")
    axes[0].legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=7)
    fig.tight_layout()
    save(fig, "d5_theta_blend")


def self_crossing_at(x: np.ndarray, phase: float, n_theta: int = 64) -> bool:
    theta = 2 * np.pi * np.arange(n_theta) / n_theta
    p = np.stack(section(x, phase, theta), -1)[None]
    return bool(_crosses(p)[0])


def orientation(es) -> dict:
    """Exploratory (finding of the L5 notes): the boundaries come with both senses of theta."""
    rows = load_rows(DataConfig(track="fixed_shape", rows="benchmark"), "train", 5)
    train = flat(rows.r_cos, rows.z_sin)[np.unique(rows.boundary)]
    z10 = 45 + 9 + 4  # z_sin[1, 0]
    minority = train[:, z10] > 0
    score, strict = seeds_table(es)
    val = flat(es.r_cos, es.z_sin)
    group = val[:, z10] > 0
    _, code = np.unique(es.boundary_id, return_inverse=True)
    rng = np.random.default_rng(0)
    boot = []
    for _ in range(4000):
        w = np.bincount(rng.integers(0, code.max() + 1, code.max() + 1), minlength=code.max() + 1)
        w = w[code]
        boot.append(
            [
                np.average(x[group], weights=w[group]) - np.average(x[~group], weights=w[~group])
                for x in (score.mean(0), strict.mean(0))
            ]
        )
    # the recipe's blend: sqrt(1 - w^2) (x - mean) + w (other - mean), w = 0.6 U(0, 1)
    k = 3000
    i, j, w = (
        rng.integers(0, len(train), k),
        rng.integers(0, len(train), k),
        0.6 * rng.random((k, 1)),
    )
    mean = flat(rows.r_cos, rows.z_sin)[rows.boundary].mean(0)

    def blend(x, centre):
        return centre + np.sqrt(1 - w * w) * (x[i] - centre) + w * (x[j] - centre)

    crossing = self_crossing(blend(train, mean).astype(np.float32))
    same = minority[i] == minority[j]
    canonical = np.where(minority[:, None], flip_theta(train), train)
    c_mean = canonical[np.searchsorted(np.unique(rows.boundary), rows.boundary)].mean(0)
    fixed = self_crossing(blend(canonical, c_mean).astype(np.float32))
    e6 = load("e6")
    solved = instance_scores(e6["metrics"], e6["target"])["strict"]
    seen = flat(rows.r_cos, rows.z_sin)[e6["boundary"]][:, z10] > 0
    blend_figure(train, canonical, blend, i, j, mean, c_mean, crossing & ~same & ~fixed)
    out = {
        "minority_share_of_training_boundaries": float(minority.mean()),
        "minority_share_of_validation_rows": float(group.mean()),
        "S": {
            "minority": float(score.mean(0)[group].mean()),
            "majority": float(score.mean(0)[~group].mean()),
        },
        "strict": {
            "minority": float(strict.mean(0)[group].mean()),
            "majority": float(strict.mean(0)[~group].mean()),
        },
        "strict_on_training_rows": {
            "minority": [float(solved[seen].mean()), int(seen.sum())],
            "majority": [float(solved[~seen].mean()), int((~seen).sum())],
        },
        "difference_ci95": np.quantile(boot, (0.025, 0.975), axis=0).T.tolist(),
        "by_stratum_strict": {
            s: [float(strict.mean(0)[g & (es.stratum == s)].mean()) for g in (group, ~group)]
            for s in STRATA
        },
        "self_crossing_sections": {
            "real": float(self_crossing(train).mean()),
            "blends": float(crossing.mean()),
            "blends_same_sense": float(crossing[same].mean()),
            "blends_opposite_sense": float(crossing[~same].mean()),
            "blends_after_canonicalising": float(fixed.mean()),
        },
        "nearest_training_boundary_of_minority": {
            "as_given_same_sense": float(
                np.median(nearest(train[minority][:500], train[minority][500:]))
            ),
            "flipped_to_majority": float(
                np.median(nearest(flip_theta(train[minority]), train[~minority]))
            ),
            "majority_spacing": float(np.median(_spacing(train[~minority]))),
        },
    }
    return out


def _spacing(x: np.ndarray) -> np.ndarray:
    out = []
    for s in range(0, len(x), 250):
        y = x[s : s + 250]
        d2 = (y * y).sum(1)[:, None] + (x * x).sum(1) - 2 * y @ x.T
        d2[np.arange(len(y)), np.arange(s, s + len(y))] = np.inf
        out.append(np.sqrt(np.maximum(d2.min(1), 0)))
    return np.concatenate(out)


def slack(es) -> dict:
    """Exploratory (idea of the L6 notes): are the geometric penalties on where the field fails?"""
    rows = []
    for label in (k for k in SEEDS if k.startswith("ours")):
        t = known_results(label, es)
        eps = t["violation/eps"] > STRICT_TOL
        geo = (t[[f"violation/{m}" for m in ("d_CC", "d_CP", "kappa")]] > STRICT_TOL).any(axis=1)
        off = (
            (t["achieved/d_CC"] >= 1.04 * t["target/d_CC"])
            & (t["achieved/d_CP"] >= 1.03 * t["target/d_CP"])
            & (t["achieved/kappa"] <= 0.985 * t["target/kappa"])
        )
        rows.append(
            {
                "eps_in_failures": float(eps[eps | geo].mean()),
                "only_eps_in_failures": float((eps & ~geo)[eps | geo].mean()),
                "geometry_off_if_only_eps_fails": float(off[eps & ~geo].mean()),
                "geometry_off_if_eps_fails": float(off[eps].mean()),
                "geometry_off_if_geometry_met": float(off[~geo].mean()),
                "geometry_off_if_strict": float(off[~eps & ~geo].mean()),
            }
        )
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


def designs() -> None:
    """Block diagrams of the two architectures proposed for Phase 5."""
    fig, axes = plt.subplots(2, 1, figsize=(8.6, 5.4))

    def box(ax, x, y, w, text, color, h=0.9):
        patch = plt.Rectangle((x, y), w, h, fc=color + "22", ec=color, lw=1.3)
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7.6)

    def arrow(ax, start, end, style="-", color=plotting.TEXT_2):
        props = {"arrowstyle": "-|>", "color": color, "lw": 1.1, "ls": style}
        ax.annotate("", end, start, arrowprops=props)

    grey = plotting.TEXT_2
    a, b = axes
    a.set_title("X7. Rama FNO como codificador de la frontera", loc="left")
    box(a, 0.0, 0.0, 1.9, "coeficientes de la\nfrontera y requisitos", grey)
    box(a, 0.0, 1.6, 1.9, "frontera en malla:\nR, Z, normal, área", grey)
    box(a, 2.5, 1.6, 2.3, "F-FNO: 4 capas,\n64 canales, 8 modos", BLUE)
    box(a, 5.4, 1.6, 1.7, "resumen:\n256 números", BLUE)
    box(a, 5.4, 0.0, 1.7, "ResMLP\n768 × 4", ORANGE)
    box(a, 7.8, 0.0, 1.9, "5 bobinas\n(230 números)", grey)
    arrow(a, (0.95, 0.9), (0.95, 1.6))
    for start, end in (((1.9, 2.05), (2.5, 2.05)), ((4.8, 2.05), (5.4, 2.05))):
        arrow(a, start, end)
    arrow(a, (6.25, 1.6), (6.25, 0.9))
    arrow(a, (1.9, 0.45), (5.4, 0.45))
    arrow(a, (7.1, 0.45), (7.8, 0.45))
    b.set_title("X9. Módulos en cadena, todos activos", loc="left")
    box(b, 0.0, 0.0, 1.7, "frontera y\nrequisitos", grey)
    box(b, 2.2, 0.0, 1.7, "tronco ResMLP\n4 bloques", ORANGE)
    box(b, 4.4, 0.0, 1.9, "módulo de campo\n1 bloque: + Δcampo", BLUE)
    box(b, 6.8, 0.0, 2.0, "módulo geométrico\n1 bloque: + Δgeo", GREEN)
    for x0, x1 in ((1.7, 2.2), (3.9, 4.4), (6.3, 6.8), (8.8, 9.3)):
        arrow(b, (x0, 0.45), (x1, 0.45))
    b.text(9.35, 0.45, "bobinas", va="center", fontsize=8)
    box(b, 4.4, 1.6, 1.9, "pérdida de campo", BLUE, 0.7)
    box(b, 6.8, 1.6, 2.4, "d_CC, d_CP, κ\n+ no empeorar el campo", GREEN, 0.7)
    arrow(b, (5.35, 1.6), (5.35, 0.9), "--", BLUE)
    arrow(b, (7.8, 1.6), (7.8, 0.9), "--", GREEN)
    b.text(2.2, 1.95, "solo al entrenar:", va="center", fontsize=8, color=grey)
    for ax in axes:
        ax.set(xlim=(-0.1, 10.2), ylim=(-0.15, 2.65))
        ax.axis("off")
    fig.tight_layout()
    save(fig, "a1_designs")


# ------------------------------------------------------------------------------------------------
def summary() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    plotting.setup()
    plt.rcParams["axes.axisbelow"] = True
    es = healthy_validation()
    out = {"main_checkpoint": MAIN, "healthy_validation_rows": len(es)}
    jobs = {
        "E1a_spectrum": ("e1a", spectra),
        "E1b_operator": ("e1b", operator),
        "E2_directions": ("e2", directions),
        "E3_conflicts": ("e3", conflicts),
        "E4_seeds": (None, lambda: ensembles(es)),
        "E5_correctors": ("e5", correctors),
        "E6_generalisation": ("e6", lambda: generalisation(es)),
        "exploratory_blends": ("e7", blends),
        "exploratory_coverage": (None, lambda: coverage(es)),
        "exploratory_orientation": (None, lambda: orientation(es)),
        "exploratory_slack": (None, lambda: slack(es)),
    }
    for name, (folder, job) in jobs.items():
        if folder is None or has(folder):
            out[name] = job()
        else:
            print(f"{name}: no data in {OUT / folder}")
    designs()
    path = FIG / "numbers_diagnostics.json"
    path.write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(f"wrote {path.relative_to(REPO_ROOT)}")
