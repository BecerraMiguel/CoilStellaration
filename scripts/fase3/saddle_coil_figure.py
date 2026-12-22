"""Figure of a reference coil that does not go around the plasma (a saddle-like loop), for the
training-data reference (`docs/reports/03c_datos_entrenamiento.md`, section 4.4).

Over the rows that pass the other three checks (no degenerate target, no coil inside the plasma,
no self-crossing tip), measures the coils that do not go around the plasma: how long they are
next to the modular coils of the same row and how large the field error of those rows is. Draws
two `fixed_shape` examples, a short loop and a long one: (left) the whole machine in 3D, (right)
every coil of the half period seen along the plasma, as the position of each coil point relative
to a curve that runs inside the plasma. A modular coil goes once around that curve; these coils
do not go around it at all.

    JAX_PLATFORMS=cpu uv run python scripts/fase3/saddle_coil_figure.py
"""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
from count_training_data import SLOTS, coil_windings, crosses, reference_curve, tip_boundaries
from diagnostics_summary import FIG

from coilgen.training.config import DataConfig
from coilgen.training.data import is_degenerate, load_rows

RED, GREY, BLUE = "#c0392b", "#7f8c8d", "#2e86c1"


def coil_points(coeffs: np.ndarray, n: int = 401) -> np.ndarray:
    """Points ``[K, n, 3]`` of Fourier coils ``[K, 3, 15]`` (DESC layout: sin 7..1, 1, cos 1..7)."""
    t = 2 * np.pi * np.arange(n + 1) / n
    k = np.arange(1, 8)[:, None] * t
    basis = np.concatenate([np.sin(k)[::-1], np.ones((1, n + 1)), np.cos(k)])
    return np.einsum("kcm,mt->ktc", coeffs, basis)


def boundary_rz(r_cos, z_sin, nfp, theta, phi):
    m, n = np.arange(5)[:, None, None, None], (np.arange(9) - 4)[None, :, None, None]
    phase = m * theta - n * nfp * phi
    r = (r_cos[:, :, None, None] * np.cos(phase)).sum((0, 1))
    z = (z_sin[:, :, None, None] * np.sin(phase)).sum((0, 1))
    return r, z


def symmetric_copies(p: np.ndarray, nfp: int) -> list[np.ndarray]:
    """The coil ``[n, 3]`` in every field period, with its stellarator-symmetric twin."""
    out = []
    for q in (p, p * np.array([1, -1, -1])):
        for k in range(nfp):
            a = 2 * np.pi * k / nfp
            rot = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
            out.append(q @ rot.T)
    return out


def odd_rows(track: str):
    """Rows that pass the other three checks and have a coil not going around the plasma."""
    rows = load_rows(DataConfig(track=track, rows="benchmark"), "train", SLOTS[track])
    x = np.concatenate([rows.r_cos.reshape(-1, 45), rows.z_sin.reshape(-1, 45)], 1).astype(float)
    windings, valid = coil_windings(rows)
    odd = (windings != 1) & (windings >= 0)
    sound = ~is_degenerate(rows.target) & ~crosses(rows, track, "train") & valid[rows.boundary]
    candidate = sound & odd.any(1)
    # the tip check is slow: run it only on the candidate boundaries
    tip = np.zeros(len(x), bool)
    ub = np.unique(rows.boundary[candidate])
    tip[ub] = tip_boundaries(x[ub])
    sound &= ~tip[rows.boundary]
    idx = np.flatnonzero(sound & odd.any(1))
    ratio = np.full(len(rows), np.nan)
    for i in idx:
        nc = rows.n_coils[i]
        p = coil_points(rows.coeffs[i, :nc].astype(float), 200)
        length = np.linalg.norm(np.diff(p, axis=1), axis=-1).sum(1)
        o = odd[i, :nc]
        if (~o).any():
            ratio[i] = length[o].max() / length[~o].mean()
    return rows, x, windings, odd, sound, idx, ratio


def stats(rows, odd, sound, idx, ratio) -> dict:
    eps = rows.target[:, 3]
    short, long_ = idx[ratio[idx] < 1.5], idx[ratio[idx] >= 1.5]
    return {
        "rows": len(idx),
        "rows_by_stratum": np.bincount(rows.stratum[idx], minlength=3).tolist(),
        "odd_coils_per_row": {
            str(k): int(v)
            for k, v in zip(*np.unique(odd[idx].sum(1), return_counts=True), strict=True)
        },
        "short_loops_rows": len(short),
        "long_loops_rows": len(long_),
        "length_ratio_quantiles_10_50_90": np.nanquantile(ratio[idx], [0.1, 0.5, 0.9]).tolist(),
        "field_error_median_these_rows": float(np.median(eps[idx])),
        "field_error_median_short": float(np.median(eps[short])),
        "field_error_median_long": float(np.median(eps[long_])),
        "field_error_median_other_sound_rows": float(np.median(eps[sound & ~odd.any(1)])),
    }


def along_plasma(rows, x, i: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Each coil of row ``i`` seen along the plasma: its points relative to the inner reference
    curve at their own toroidal angle (radial, vertical). The turns of this curve around the origin
    are the coil's turns around the plasma."""
    b, nfp = rows.boundary[i], int(rows.nfp[i])
    curve_r, curve_z, _ = reference_curve(x[b : b + 1])
    samples = curve_r.shape[1]
    grid = 2 * np.pi * np.arange(samples + 1) / samples
    ring_r, ring_z = np.append(curve_r[0], curve_r[0, 0]), np.append(curve_z[0], curve_z[0, 0])
    out = []
    for p in coil_points(rows.coeffs[i, : rows.n_coils[i]].astype(float)):
        zeta = (nfp * np.arctan2(p[:, 1], p[:, 0])) % (2 * np.pi)
        du = np.hypot(p[:, 0], p[:, 1]) - np.interp(zeta, grid, ring_r)
        out.append((du, p[:, 2] - np.interp(zeta, grid, ring_z)))
    return out


def draw(fig, row_axes, rows, x, windings, odd, i, title):
    b, nfp = rows.boundary[i], int(rows.nfp[i])
    r_cos, z_sin = rows.r_cos[b].astype(float), rows.z_sin[b].astype(float)
    pts = coil_points(rows.coeffs[i].astype(float))
    saddle = int(np.flatnonzero(odd[i])[0])
    ax = fig.add_subplot(*row_axes[0], projection="3d")
    theta, phi = np.meshgrid(np.linspace(0, 2 * np.pi, 60), np.linspace(0, 2 * np.pi, 240))
    r, z = boundary_rz(r_cos, z_sin, nfp, theta, phi)
    ax.plot_surface(r * np.cos(phi), r * np.sin(phi), z, color="#f5b041", alpha=0.35, lw=0)
    for k, p in enumerate(pts):
        for q in symmetric_copies(p, nfp):
            ax.plot(*q.T, color=RED if k == saddle else GREY, lw=2.0 if k == saddle else 0.9)
    ax.set_box_aspect((1, 1, 0.45))
    ax.view_init(elev=38, azim=-62)
    ax.set_axis_off()
    ax.set_title(
        f"{title}: la máquina entera.\nPlasma (naranja), bobinas que lo rodean (gris),\n"
        "bobina que no lo rodea y sus copias por simetría (rojo)",
        fontsize=9,
    )

    ax = fig.add_subplot(*row_axes[1])
    curve_r, curve_z, _ = reference_curve(x[b : b + 1])
    samples = curve_r.shape[1]
    grid = 2 * np.pi * np.arange(samples + 1) / samples
    ring_r, ring_z = np.append(curve_r[0], curve_r[0, 0]), np.append(curve_z[0], curve_z[0, 0])
    for k, (du, dz) in enumerate(along_plasma(rows, x, i)):
        turns = windings[i, k]
        label = f"bobina {k + 1}: " + (
            "la rodea 1 vez" if turns == 1 else f"la rodea {turns} veces"
        )
        ax.plot(
            du, dz, color=RED if k == saddle else BLUE, lw=2.0 if k == saddle else 0.9, label=label
        )
    centre = pts[saddle].mean(0)
    phi0 = np.arctan2(centre[1], centre[0])
    t = np.linspace(0, 2 * np.pi, 400)
    r, z = boundary_rz(r_cos, z_sin, nfp, t[:, None], np.full((400, 1), phi0))
    zeta0 = (nfp * phi0) % (2 * np.pi)
    r0, z0 = np.interp(zeta0, grid, ring_r), np.interp(zeta0, grid, ring_z)
    ax.fill(r[:, 0] - r0, z[:, 0] - z0, color="#f5b041", alpha=0.45, label="sección del plasma")
    ax.plot(0, 0, "k+", ms=12, mew=2, label="curva que va por dentro del plasma")
    ax.set_aspect("equal")
    ax.set_xlabel("distancia radial a la curva interior (m)", fontsize=8)
    ax.set_ylabel("distancia vertical (m)", fontsize=8)
    ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1.02, 0.5))
    ax.set_title(
        f"{title}: las bobinas del medio periodo vistas a lo largo del plasma.\n"
        "Las azules dan una vuelta a la cruz; la roja, ninguna",
        fontsize=9,
    )


def main() -> None:
    numbers = {}
    for track in ("variable_shape", "fixed_shape"):
        rows, x, windings, odd, sound, idx, ratio = odd_rows(track)
        numbers[track] = stats(rows, odd, sound, idx, ratio)
        print(track, numbers[track], flush=True)
    one = idx[(odd[idx].sum(1) == 1) & np.isfinite(ratio[idx])]

    # the clearest examples to read: the loop that stays farthest from the inner curve, seen along
    # the plasma, relative to its own size
    def clearance(i: int) -> float:
        du, dz = along_plasma(rows, x, i)[int(np.flatnonzero(odd[i])[0])]
        return float(np.hypot(du, dz).min() / np.ptp(np.hypot(du, dz)))

    score = np.array([clearance(i) for i in one])
    short = int(one[np.argmax(np.where(ratio[one] < 1.5, score, -np.inf))])
    long_ = int(one[np.argmax(np.where(ratio[one] >= 1.5, score, -np.inf))])
    fig = plt.figure(figsize=(13, 10))
    draw(fig, ((2, 2, 1), (2, 2, 2)), rows, x, windings, odd, short, "(a) Lazo corto")
    draw(fig, ((2, 2, 3), (2, 2, 4)), rows, x, windings, odd, long_, "(b) Lazo largo")
    fig.tight_layout()
    out = FIG / "datos_bobina_silla.png"
    fig.savefig(out, dpi=110)
    for name, i in (("short_example", short), ("long_example", long_)):
        numbers[name] = {
            "requirements_id": str(rows.requirements_id[i]),
            "stratum": int(rows.stratum[i]),
            "targets": dict(
                zip(
                    ("d_CC", "d_CP", "curvature", "field_error"),
                    rows.target[i].astype(float).tolist(),
                    strict=True,
                )
            ),
            "windings": windings[i].tolist(),
            "length_ratio": float(ratio[i]),
            "currents_over_mean": (
                np.abs(rows.currents[i]) / np.abs(rows.currents[i]).mean()
            ).tolist(),
        }
    (FIG / "numbers_saddle_coils.json").write_text(json.dumps(numbers, indent=1) + "\n")
    print(out, numbers["short_example"], numbers["long_example"])


if __name__ == "__main__":
    main()
