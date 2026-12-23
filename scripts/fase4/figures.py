"""Figures of the Phase 4 report (docs/reports/figures/fase4/).

    uv run python scripts/fase4/figures.py                 # all
    uv run python scripts/fase4/figures.py points peak     # some

Needs ``outputs/fase4`` (``convergence.py``) and the ``numbers_*.json`` files next to the figures.
"""

from __future__ import annotations

import json
import sys

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from convergence import MARGIN, OUT, designs

from coilgen.analysis import convergence as cg
from coilgen.analysis import plotting
from coilgen.data.config import REPO_ROOT
from coilgen.physics import curves, surface

jax.config.update("jax_enable_x64", True)
plotting.FIG_DIR = REPO_ROOT / "docs" / "reports" / "figures" / "fase4"
BLUE, ORANGE, GREEN = plotting.CATEGORICAL[:3]
INK, GREY = plotting.TEXT, plotting.TEXT_2
STEPS = ["#f3f8fe", "#519ced", "#0c3a78"]
RAMP = plt.matplotlib.colors.LinearSegmentedColormap.from_list("blue", STEPS)
RING = {"markeredgecolor": "white", "markeredgewidth": 1.2}


def numbers(name: str) -> dict:
    return json.loads((plotting.FIG_DIR / f"numbers_{name}.json").read_text())


def limit(ax, y, text, x=0.99, ha="right", va="bottom"):
    ax.axhline(y, color=GREY, lw=1.5, ls=(0, (6, 4)), zorder=1)
    ax.text(x, y, text, transform=ax.get_yaxis_transform(), ha=ha, va=va, color=GREY, fontsize=8)


def example(nfp=3, k=5):
    """One reference of the fixed-shape machine: the same in every figure that shows a design."""
    data = dict(np.load(OUT / "sample.npz"))
    i = np.flatnonzero((data["nfp"] == nfp) & (data["n_coils"] == k) & ~data["prediction"])
    return data, i


def points() -> None:
    """Where the mesh points are: on the coils, and on the plasma over the field error."""
    data, i = example()
    d, nfp, k = designs(data, i[3]), 3, 5
    fig = plt.figure(figsize=(10.5, 4.4))
    ax = fig.add_axes((0.0, 0.0, 0.5, 0.9), projection="3d")
    th, ph = np.meshgrid(np.linspace(0, 2 * np.pi, 60), np.linspace(0, np.pi / nfp, 40))
    x = np.asarray(surface.points(d.r_cos, d.z_sin, nfp, jnp.ravel(th), jnp.ravel(ph)))
    x = x.reshape(*th.shape, 3)
    ax.plot_surface(*np.moveaxis(x, -1, 0), color="#b6d5f8", alpha=0.45, lw=0, rcount=40, ccount=60)
    dots = surface.torus_grid(32, 16, np.pi / nfp, 0.5, 0.5)
    p = np.asarray(surface.points(d.r_cos, d.z_sin, nfp, *dots))
    ax.scatter(*p.T, s=1.5, color="#1757ac", depthshade=False)
    fine = np.asarray(curves.evaluate(d.coeffs[:k], curves.parameter_grid(401)))
    few = np.asarray(curves.evaluate(d.coeffs[:k], curves.parameter_grid(64)))
    for a, b in zip(fine, few, strict=True):
        ax.plot(*np.vstack([a, a[:1]]).T, color=ORANGE, lw=0.7, alpha=0.6)
        ax.scatter(*b.T, s=5, color=ORANGE, depthshade=False)
    both = np.vstack([x.reshape(-1, 3), fine.reshape(-1, 3)])
    for axis, lo, hi in zip("xyz", both.min(0), both.max(0), strict=True):
        getattr(ax, f"set_{axis}lim")(lo, hi)
    ax.set_box_aspect(np.ptp(both, axis=0), zoom=1.25)
    ax.view_init(18, 20)
    ax.set_axis_off()
    fig.text(0.02, 0.94, "5 bobinas × 64 puntos; medio periodo de plasma, 32 × 16", color=INK)

    b = fig.add_axes((0.53, 0.13, 0.46, 0.76))
    th = np.linspace(0, 2 * np.pi, 97)
    ph = np.linspace(0, np.pi / nfp, 65)
    grid = [jnp.asarray(g.ravel()) for g in np.meshgrid(th, ph, indexing="ij")]
    eps = 100 * np.asarray(cg.field_error(d, nfp, *grid, 256)).reshape(97, 65)
    deg = np.degrees
    mesh = b.pcolormesh(deg(ph), deg(th), eps, cmap=RAMP, shading="gouraud")
    tt, pp = (np.asarray(v) for v in dots)
    b.scatter(deg(pp), deg(tt), s=5, color=INK, lw=0)
    real = 100 * float(cg.truth(d, nfp)["metrics"][3])
    seen = 100 * float(np.asarray(cg.field_error(d, nfp, *dots, 256)).max())
    at = np.unravel_index(eps.argmax(), eps.shape)
    b.plot(deg(ph[at[1]]), deg(th[at[0]]), "o", ms=11, mfc="none", mec=ORANGE, mew=2.2)
    b.set(xlabel="φ, medio periodo (grados)", ylabel="θ (grados)")
    title = f"Error de campo: máximo real {real:.2f} %, visto por los puntos {seen:.2f} %"
    fig.text(0.53, 0.94, title, color=INK)
    b.grid(False)
    fig.colorbar(mesh, ax=b, label="|B·n| / |B| (%)")
    plotting.save(fig, "f1_puntos")


def peak() -> None:
    """Curvature of one coil near its peak: fixed points against shifted ones."""
    data, i = example()
    n = 64
    best = None
    for j in i:  # the sharpest peak that falls between two fixed points: chosen to be visible
        c = jnp.asarray(data["coeffs"][j][:5])
        fine = np.asarray(curves.curvature(c, curves.parameter_grid(4096)))
        coarse = np.asarray(curves.curvature(c, curves.parameter_grid(n)))
        gap = 1 - coarse.max() / fine.max()
        if best is None or gap > best[0]:
            best = gap, j, int(fine.max(1).argmax()), fine
    gap, j, k, fine = best
    c = jnp.asarray(data["coeffs"][j][k : k + 1])
    a = float(surface.minor_radius(*(jnp.asarray(data[v][j]) for v in ("r_cos", "z_sin")), 3))
    t = np.asarray(curves.parameter_grid(4096))
    centre, step = t[fine[k].argmax()], 2 * np.pi / n
    window = np.linspace(centre - 4 * step, centre + 4 * step, 600)
    f = lambda s: a * np.asarray(curves.curvature(c, jnp.asarray(s)))[0]  # noqa: E731
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4), sharey=True)
    rng = np.random.default_rng(3)
    for ax, shifts in zip(axes, ([0.0], rng.uniform(size=6)), strict=True):
        ax.plot(np.degrees(window), f(window), color=BLUE, zorder=2)
        for r, s in enumerate(shifts):
            q = step * (np.arange(n * 2) - n // 2 + s)
            q = q[(q > window[0]) & (q < window[-1])]
            ax.plot(
                np.degrees(q), f(q), "o", ms=7, color=ORANGE, alpha=1 - 0.1 * r, zorder=3, **RING
            )
        seen = max(f(step * (np.arange(n) + s)).max() for s in shifts)
        limit(ax, f(window).max(), f"máximo real {f(window).max():.2f}", 0.02, "left")
        ax.set_xlabel("parámetro t de la bobina (grados)")
        name = "Puntos fijos" if len(shifts) == 1 else "Seis pasos con origen aleatorio"
        ax.set_title(f"{name}: el mayor valor visto es {seen:.2f}", loc="left")
    axes[0].set_ylabel("curvatura × radio menor")
    axes[0].set_ylim(top=f(window).max() * 1.12)
    fig.tight_layout()
    plotting.save(fig, "f2_pico")


def convergence() -> None:
    """Error against the number of points, one knob at a time."""
    r = numbers("convergence")["ladders"]
    panels = [
        ("quadrature", "Campo: puntos por bobina\n(Biot–Savart)", 64),
        ("surface", "Campo: puntos del plasma\n(factor sobre 32 × 16)", 1),
        ("curvature", "Curvatura:\npuntos por bobina", 128),
        ("spacing", "Bobina–bobina:\npuntos por bobina", 64),
        ("clearance", "Bobina–plasma:\npuntos por bobina", 64),
        ("plasma", "Bobina–plasma: puntos del\nplasma (factor sobre 32 × 16)", 1),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(10, 6))
    for ax, (name, title, now) in zip(axes.flat, panels, strict=True):
        if name == "spacing":
            for key, color, label in (
                ("spacing_together", BLUE, "un desplazamiento para las dos"),
                ("spacing_apart", ORANGE, "uno para cada una"),
            ):
                n = [q["points"] for q in r[key]]
                y = [q["kept"]["p95_abs"] for q in r[key]]
                ax.plot(n, y, "o-", color=color, ms=6, label=label, **RING)
            style = {"frameon": True, "framealpha": 1, "edgecolor": "none"}
            title_2 = "lo que queda tras 20 pasos"
            ax.legend(loc="lower left", title=title_2, title_fontsize=8, **style)
            values = n
        else:
            values = [q["points"] for q in r[name]]
            one = [max(q["p95_abs"], 1e-3) for q in r[name]]
            ax.plot(values, one, "o-", color=BLUE, ms=6, label="un paso", **RING)
            if "kept" in r[name][0]:
                kept = [max(q["kept"]["p95_abs"], 1e-3) for q in r[name]]
                ax.plot(values, kept, "o-", color=ORANGE, ms=6, label="tras 20 pasos", **RING)
                ax.legend(loc="lower left")
        ax.axvline(now, color=GREY, lw=1.5, ls=(0, (6, 4)), zorder=1)
        ax.text(now, 0.99, " receta", transform=ax.get_xaxis_transform(), va="top", color=GREY)
        if name == "quadrature":
            ax.axvline(80, color=ORANGE, lw=1.5, zorder=1)
            ax.text(80, 0.88, " nueva", transform=ax.get_xaxis_transform(), va="top", color=GREY)
        ax.set(xscale="log", yscale="log", ylim=(1e-3, 300))
        ax.set_xticks(values, [f"{v:g}" for v in values], fontsize=8)
        ax.minorticks_off()
        ax.set_title(title, loc="left")
    for ax in axes[:, 0]:
        ax.set_ylabel("error, percentil 95 (%)")
    fig.tight_layout()
    plotting.save(fig, "f3_convergencia")


def machines() -> None:
    """What the coil-coil mesh never sees, machine by machine: recipe against new."""
    r = numbers("convergence")["patience"]
    old, new = r["together_64_by_machine"], r["apart_64_by_machine"]
    names = list(old)
    fig, ax = plt.subplots(figsize=(8, 4.6))
    y = np.arange(len(names))[::-1]
    a, b = ([v[n]["worst_abs"] for n in names] for v in (old, new))
    ax.hlines(y, b, a, color=plotting.AXIS, lw=2, zorder=1)
    ax.plot(a, y, "o", color=BLUE, ms=8, label="un desplazamiento para todas (receta)", **RING)
    ax.plot(b, y, "o", color=ORANGE, ms=8, label="uno para cada bobina del par (nueva)", **RING)
    ax.axvline(MARGIN[0], color=GREY, lw=1.5, ls=(0, (6, 4)), zorder=1)
    ax.text(
        MARGIN[0], 1.0, " margen 4 %", transform=ax.get_xaxis_transform(), va="bottom", color=GREY
    )
    ax.set_yticks(y, ["{} periodos, {} bobinas".format(*n.split("_")) for n in names], fontsize=8)
    ax.set(
        xscale="symlog",
        xlabel="d_CC: peor error que queda tras 320 pasos, de 12 diseños por máquina (%)",
    )
    ax.set_xticks([0, 1, 10, 100], ["0", "1", "10", "100"])
    ax.set_xlim(left=0)
    ax.legend(loc="lower right")
    fig.tight_layout()
    plotting.save(fig, "f4_maquinas")


def margin() -> None:
    """The penalty and its margin, for a distance and for the curvature."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.5, 3.3))
    x = np.linspace(0.9, 1.1, 400)
    a.plot(x, 1e3 * np.maximum(0, 1.04 - x) ** 2, color=BLUE)
    a.axvspan(1.0, 1.04, color=BLUE, alpha=0.1, lw=0)
    for q in (0.98, 1.02, 1.05):
        a.plot(q, 1e3 * max(0, 1.04 - q) ** 2, "o", color=ORANGE, ms=8, **RING)
    a.annotate(
        "ya cumple, pero\nsigue empujando",
        (1.02, 0.4),
        (1.028, 7),
        color=GREY,
        fontsize=8,
        arrowprops={"arrowstyle": "-", "color": GREY, "lw": 0.8},
    )
    a.text(0.95, 15.5, "no cumple", color=GREY, fontsize=8)
    a.text(1.052, 1.0, "la deja en paz", color=GREY, fontsize=8)
    a.set(xlabel="distancia lograda / pedida", ylabel="penalización (× 1000)")
    a.set_title("Bobina–bobina: margen del 4 %", loc="left")
    for m, color, label in ((0.985, BLUE, "receta: 1.5 %"), (0.97, ORANGE, "nueva: 3 %")):
        b.plot(x, 1e3 * np.maximum(0, x - m) ** 2, color=color, label=label)
    b.axvline(1, color=GREY, lw=1.5, ls=(0, (6, 4)), zorder=1)
    b.text(1.003, 0.9, "límite", transform=b.get_xaxis_transform(), color=GREY, fontsize=8)
    b.set(xlabel="curvatura lograda / máxima permitida")
    b.set_title("Curvatura: del 1.5 al 3 %", loc="left")
    b.legend(loc="upper left")
    fig.tight_layout()
    plotting.save(fig, "f5_margen")


def check() -> None:
    """Change of the scores with the new loss: each seed, and the mean with its interval."""
    r = numbers("loss_check")
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 2.3))
    panels = (("S", 1, 0.035, "Nota S"), ("strict", 100, 3.5, "Strict (puntos)"))
    for ax, (name, scale, limit, title) in zip(axes, panels, strict=True):
        seeds = scale * (np.array(r[name]["new"]) - np.array(r[name]["old"]))
        lo, hi = (scale * v for v in r[name]["interval_95"])
        ax.axvline(0, color=plotting.AXIS, lw=1.2, zorder=1)
        ax.plot([lo, hi], [1, 1], color=ORANGE, lw=2.5, zorder=2)
        ax.plot(scale * r[name]["difference"], 1, "o", color=ORANGE, ms=9, **RING)
        ax.plot(seeds, 0 * seeds, "o", color=BLUE, ms=8, **RING)
        ax.set_yticks([0, 1], ["cada seed", "media e IC 95 %"])
        ax.set(xlim=(-limit, limit), ylim=(-0.6, 1.7), xlabel="pérdida nueva − vieja")
        ax.set_title(title, loc="left")
    axes[0].axvline(-0.03, color=GREY, ls=(0, (6, 4)), lw=1.2)
    axes[0].text(-0.0292, 0.42, "límite C6", color=GREY, fontsize=8)
    fig.tight_layout()
    plotting.save(fig, "f6_perdidas")


ALL = {f.__name__: f for f in (points, peak, convergence, machines, margin, check)}

if __name__ == "__main__":
    plotting.setup()
    for name in sys.argv[1:] or ALL:
        ALL[name]()
        print(name, flush=True)
