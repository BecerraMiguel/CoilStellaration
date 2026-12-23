"""Evidence and pilot figures of ``docs/reports/03d_arquitectura_lamina.md``.

Reads what ``lamina_evidence.py`` and ``lamina_pilot.py`` saved in ``outputs/fase5/lamina/`` and
writes ``l_*.png`` to ``docs/reports/figures/fase5/``.

    uv run python scripts/fase5/lamina_figures.py [premises fingerprints ripple correction ...]
"""

from __future__ import annotations

import json
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

from coilgen.analysis import plotting
from coilgen.data.config import REPO_ROOT

OUT = REPO_ROOT / "outputs" / "fase5" / "lamina"
FIG = REPO_ROOT / "docs" / "reports" / "figures" / "fase5"
BLUE, ORANGE, AQUA, YELLOW = plotting.CATEGORICAL[:4]
GREY = "#9a9a9a"
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#f3f7fd", "#b6d5f8", "#519ced", "#1757ac", "#0b2f63"]
)


def numbers(name: str) -> dict:
    return json.loads((OUT / f"{name}.json").read_text())


def save(fig, name: str) -> None:
    path = FIG / f"{name}.png"
    fig.savefig(path, dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    Image.open(path).convert("RGB").quantize(96).save(path, optimize=True)
    print(path.name, f"{path.stat().st_size / 1024:.0f} KB")


def bars(ax, groups: list[str], series: dict[str, tuple[list[float], str]], fmt="{:.2f}") -> None:
    width = 0.8 / len(series)
    for i, (label, (values, color)) in enumerate(series.items()):
        x = np.arange(len(groups)) + (i - (len(series) - 1) / 2) * width
        ax.bar(x, values, width * 0.9, color=color, label=label)
        for a, v in zip(x, values, strict=True):
            ax.text(
                a, v, fmt.format(v), ha="center", va="bottom", fontsize=6.5, color=plotting.TEXT_2
            )
    ax.set_xticks(range(len(groups)), groups)
    ax.grid(axis="x", visible=False)


# ------------------------------------------------------------------------------------------------
def premises() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.3), width_ratios=(1, 1.35, 1.2))
    s = numbers("sheet")["median"]
    names = (
        "otro N_C,\nleyendo la lámina",
        "otro N_C,\nranura más cercana",
        "techo: misma\nmáquina",
        "plasmas\nbarajados",
    )
    values = [s[k] for k in ("sheet", "nearest_slot", "ceiling", "shuffled")]
    ax = axes[0]
    ax.barh(range(4), values, 0.6, color=[BLUE, "#b6d5f8", GREY, GREY])
    for i, v in enumerate(values):
        ax.text(v + 0.02, i, f"{v:.2f}", va="center", fontsize=8, color=plotting.TEXT)
    ax.set_yticks(range(4), names, fontsize=7.5)
    ax.set(
        xlim=(0, 1.05),
        xlabel="R² de lo propio de cada plasma",
        title="Las bobinas de un N_C\nanticipan las de otro",
    )
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)

    s = numbers("spectral")
    ax = axes[1]
    pick = {
        "todas las ondas": ("all", GREY),
        "la misma o vecina (20 %)": ("same_or_neighbour", BLUE),
        "20 % al azar": ("random", "#b6d5f8"),
        "solo lejanas": ("far", ORANGE),
    }
    bars(
        ax,
        [f"N_FP {f}" for f in s],
        {k: ([s[f][key] for f in s], c) for k, (key, c) in pick.items()},
    )
    ax.set(
        ylim=(0, 1.02),
        ylabel="R² en plasmas nuevos",
        title="Cada onda de la lámina depende\nde las mismas ondas del plasma",
    )
    ax.legend(ncol=2, loc="upper center", fontsize=7)

    z, s = np.load(OUT / "symbol.npz"), numbers("symbol")
    ax = axes[2]
    slope, power, constant = s["slopes"]
    y = np.log(z["gain"]) - power * np.log(z["k"]) - constant
    for f, color in zip((2, 3, 4, 5), (BLUE, ORANGE, AQUA, YELLOW), strict=True):
        i = z["nfp"] == f
        ax.scatter(z["decay"][i], y[i], s=7, color=color, alpha=0.55, lw=0, label=f"N_FP {f}")
    x = np.array([0, z["decay"].max()])
    ax.plot(x, slope * x, color=plotting.TEXT, lw=1.5)
    note = f"pendiente {slope:.2f}\n(teoría plana: −1)".replace("-", "−")
    ax.text(0.97, 0.93, note, transform=ax.transAxes, ha="right", va="top", fontsize=8)
    ax.set(
        xlabel="cuánto decae la onda: k·a·ln(1 + d/a)",
        ylabel="log de la ganancia, sin el factor de k",
        title="El campo de cada onda sigue una ley física,\nno el número de onda",
    )
    ax.legend(ncol=2, loc="lower left", fontsize=7, markerscale=2)
    fig.tight_layout(w_pad=2)
    save(fig, "l_premisas")


def fingerprints() -> None:
    z = np.load(OUT / "fingerprints.npz")["4_6"]  # [side, k_t, k_s, metric]
    order = (
        (3, "Campo ε", "filtro global"),
        (0, "Separación d_CC", "crece con k_s"),
        (2, "Curvatura κ", "solo depende de k_t"),
        (1, "Holgura d_CP", "igual en todas"),
    )
    fig, axes = plt.subplots(2, 4, figsize=(10.4, 4.9), sharex=True, sharey=True)
    for j, (q, name, note) in enumerate(order):
        x = z[..., q]
        top = x[:, :, :].max()
        for side in range(2):
            ax = axes[side, j]
            im = ax.imshow(x[side], origin="lower", cmap=BLUES, vmin=0, vmax=top, aspect="auto")
            ax.grid(False)
            ax.set_xticks(range(7))
            ax.set_yticks(range(8))
            if side == 0:
                ax.set_title(f"{name}\n{note}")
            else:
                ax.set_xlabel("k_s: de bobina a bobina")
            if j == 0:
                ax.set_ylabel(("hacia fuera", "toroidal")[side] + "\nk_t: a lo largo")
        fig.colorbar(im, ax=axes[:, j], shrink=0.8, pad=0.03).ax.tick_params(labelsize=7)
    save(fig, "l_huellas")


def ripple() -> None:
    s = numbers("ripple")
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 2.7), sharey=True)
    for ax, c in zip(axes, (4, 6, 8), strict=True):
        d = s[f"4_{c}"]
        n = np.arange(len(d["by_n"]))
        near = np.abs(n - 2 * c) <= 8
        color = np.where(n <= 8, BLUE, np.where(near, ORANGE, GREY))
        ax.bar(n, 100 * np.array(d["by_n"]), 0.75, color=color)
        ax.set(xlabel="onda toroidal n", title=f"{c} bobinas: rizado hacia n = {2 * c}")
        ax.text(
            0.98,
            0.95,
            f"8 ondas: {100 * d['energy_8_modes']:.0f} % de la energía\n"
            f"con la banda del rizado: {100 * d['energy_with_ripple']:.0f} %",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=7.5,
            color=plotting.TEXT,
        )
        ax.grid(axis="x", visible=False)
    axes[2].plot([16.5, 16.5], [0, 9], color=plotting.TEXT_2, lw=1, ls=":")
    axes[0].set_ylabel("% de la energía de B·n")
    axes[2].text(
        16.8,
        6.5,
        "límite de una\nmalla de 32",
        fontsize=7,
        color=plotting.TEXT_2,
    )
    fig.tight_layout()
    save(fig, "l_rizado")


def correction() -> None:
    s = numbers("correction")
    damping = [k.split("_")[1] for k in s if k.startswith("joint_")]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3))
    for ax, key, scale, title in (
        (axes[0], "S", 1, "S media"),
        (axes[1], "strict", 100, "strict (%)"),
    ):
        for kind, label, color in (
            ("joint", "los cuatro requisitos a la vez", BLUE),
            ("field", "solo el campo", ORANGE),
        ):
            y = [scale * s[f"{kind}_{d}"][key] for d in damping]
            ax.plot(range(len(y)), y, "o-", color=color, label=label, ms=5)
        first = scale * s["first"][key]
        ax.axhline(first, color=GREY, lw=1.2, ls="--")
        ax.text(0.1, first, "sin corregir", fontsize=7.5, color=plotting.TEXT_2, va="top")
        ax.set_xticks(range(len(damping)), damping)
        ax.set(
            xlabel="amortiguamiento del paso (menor = paso más largo)", title=title, ylim=(0, None)
        )
    axes[0].legend(loc="lower right")
    fig.tight_layout()
    save(fig, "l_correccion")


NETWORKS = {
    "resmlp": ("ResMLP\nmismos pasos", "", "resmlp"),
    "resmlp_long": ("ResMLP\nmismo tiempo", "long/", "resmlp"),
    "lamina_pure": ("LÁMINA-P\n(pura)", "", "lamina_pure"),
    "lamina_physics": ("LÁMINA-F\n(híbrida)", "", "lamina_physics"),
}


def pilot_numbers() -> dict:
    """Everything the report quotes from the pilot, with paired differences between networks."""
    runs, result, rows = OUT / "pilot", {}, {}
    for key, (_, folder, name) in NETWORKS.items():
        full = json.loads((runs / folder / f"physics_{name}_0.json").read_text())
        full.pop("inside", None)
        official = json.loads((runs / folder / f"confirm_{name}_0.json").read_text())
        result[key] = full | {"val_official_grid": official}
        rows[key] = np.load(runs / folder / f"confirm_{name}_0_rows.npz")
    plasmas, at = np.unique(rows["resmlp"]["plasma"], return_inverse=True)
    n = np.bincount(at)
    draws = np.random.default_rng(0).integers(len(plasmas), size=(5000, len(plasmas)))
    result["paired"] = {}
    for x, y in (
        ("lamina_pure", "resmlp"),
        ("lamina_pure", "resmlp_long"),
        ("lamina_physics", "lamina_pure"),
    ):
        assert (rows[x]["row"] == rows[y]["row"]).all()
        for key in ("S", "strict"):
            total = np.bincount(at, rows[x][key].astype(float) - rows[y][key].astype(float))
            boot = total[draws].sum(1) / n[draws].sum(1)
            interval = [total.sum() / n.sum(), *np.percentile(boot, [2.5, 97.5])]
            result["paired"][f"{x} - {y}: {key}"] = [round(float(v), 4) for v in interval]
    for path in sorted(runs.glob("transfer_*.json")) + sorted(runs.glob("switch_off_*.json")):
        result[path.stem] = json.loads(path.read_text())
    (FIG / "numbers_lamina_pilot.json").write_text(json.dumps(result, indent=1) + "\n")
    return result


def pilot() -> None:
    """Short training on five machines (left) and transfer to an unseen number of coils (right)."""
    data = pilot_numbers()
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.3), width_ratios=(1.35, 1.35, 1.1))
    for ax, key, scale, title in (
        (axes[0], "S", 1, "S media"),
        (axes[1], "strict", 100, "strict (%)"),
    ):
        for j, (stage, label, color) in enumerate(
            (
                ("train_rows", "plasmas de entrenamiento", GREY),
                ("val_official_grid", "plasmas nuevos (validación)", BLUE),
            )
        ):
            y = scale * np.array([data[k][stage][key] for k in NETWORKS])
            x = np.arange(4) + (j - 0.5) * 0.38
            ax.bar(x, y[:, 0], 0.34, color=color, label=label)
            ax.errorbar(x, y[:, 0], [y[:, 0] - y[:, 1], y[:, 2] - y[:, 0]], fmt="none",
                        ecolor=plotting.TEXT_2, lw=1)  # fmt: skip
        ax.axvline(2.5, color=GREY, lw=1, ls=":")
        ax.set_xticks(range(4), [v[0] for v in NETWORKS.values()], fontsize=7.5)
        ax.set(title=title, ylim=(0, 1.0 if key == "S" else 64))
        ax.grid(axis="x", visible=False)
    axes[0].legend(loc="upper left", fontsize=7)
    names = {"resmlp": "ResMLP", "percoil": "ResMLP\npor bobina", "lamina_pure": "LÁMINA-P"}
    keys = {
        "plasmas nuevos": ("new_plasmas", BLUE),
        "plasmas nuevos y 6 bobinas (nunca vistas)": ("new_plasmas_and_6_coils", ORANGE),
    }
    series = {
        k: ([data[f"transfer_{n}_0"][q]["median"] for n in names], c) for k, (q, c) in keys.items()
    }
    bars(axes[2], list(names.values()), series)
    top = max(max(v) for v, _ in series.values())
    axes[2].set(ylim=(0, 1.35 * top))
    axes[2].set_title("Distancia a la referencia (radios menores)", fontsize=10)
    axes[2].legend(loc="upper left", fontsize=7)
    fig.tight_layout()
    save(fig, "l_piloto")


def inside() -> None:
    """What the trained parts do: contribution of every module by wave, and the pure sensor."""
    from coilgen.models import lamina

    m, n = np.asarray(lamina.SHEET_M), np.abs(np.asarray(lamina.SHEET_N))
    fig, axes = plt.subplots(2, 5, figsize=(11.2, 4.6), width_ratios=(1, 1, 1, 1, 1.25))
    titles = ("Campo", "Separación", "Curvatura", "Holgura")
    for row, (key, label) in enumerate((("pure", "LÁMINA-P"), ("physics", "LÁMINA-F"))):
        d = json.loads((OUT / "pilot" / f"physics_lamina_{key}_0.json").read_text())["inside"]
        size = np.mean([x["contribution_by_wave"] for x in d["machines"].values()], 0)
        for j, title in enumerate(titles):
            z = np.zeros((8, 9))
            np.maximum.at(z, (m, n), size[j])
            ax = axes[row, j]
            ax.imshow(z / z.max(), origin="lower", cmap=BLUES, vmin=0, vmax=1, aspect="auto")
            ax.grid(visible=False)
            ax.set_xticks(range(0, 9, 2))
            ax.set_yticks(range(0, 8, 2))
            ax.set_title(f"{title}: {100 * size[j].sum() / size.sum():.0f} %", fontsize=9)
            if row:
                ax.set_xlabel("$k_s$ (de bobina a bobina)", fontsize=8)
            if not j:
                ax.set_ylabel(f"{label}\n$k_t$ (en la bobina)", fontsize=8)
        ax = axes[row, 4]
        if key == "pure":
            # even field map: one envelope of the ripple; odd ones: the smooth part and the other
            names = (
                "B·n, solo rizado",
                "B·n, suave y rizado",
                "separación",
                "holgura",
                "curvatura",
            )
            r2 = np.array(list(d["sense_r2"].values()))
            ax.barh(range(5), r2.mean(1).clip(0), 0.6, color=BLUE)
            for i, v in enumerate(r2.mean(1)):
                ax.text(max(v, 0) + 0.02, i, f"{v:.2f}", va="center", fontsize=8)
            ax.set_yticks(range(5), names)
            ax.set(xlim=(0, 1.15), title="Acierto del sensor (R²)")
            ax.invert_yaxis()
            ax.grid(axis="y", visible=False)
        else:
            ax.axis("off")
            ax.text(0.02, 0.6, "El sensor de F es exacto:\nBiot–Savart y distancias", fontsize=9,
                    color=plotting.TEXT_2, transform=ax.transAxes)  # fmt: skip
    fig.tight_layout()
    save(fig, "l_dentro")


def idea() -> None:
    """One sheet of the pilot's pure network, read with three numbers of coils."""
    from coilgen.models import lamina

    path = OUT / "pilot" / "physics_lamina_pure_0_trace.npz"
    trace, tag, i, nfp = np.load(path), "3_5/", 3, 3
    sheet, r_cos, z_sin = (trace[tag + k][i].astype(float) for k in ("last", "r_cos", "z_sin"))
    m, n = np.asarray(lamina.SHEET_M), np.asarray(lamina.SHEET_N)

    def place(local, zeta):
        x, y = local[0] * np.cos(zeta / nfp), local[0] * np.sin(zeta / nfp)
        return x - local[1] * np.sin(zeta / nfp), y + local[1] * np.cos(zeta / nfp), local[2]

    def surface(t, zeta):
        phase = np.multiply.outer(t, m) - np.multiply.outer(zeta, n)
        cos, sin = np.cos(phase) @ sheet[:, 0], np.sin(phase) @ sheet[:, 1:]
        return place((cos, sin[..., 0], sin[..., 1]), zeta)

    order, toroidal = np.meshgrid(np.arange(5), np.arange(-4, 5), indexing="ij")
    t, zeta = np.meshgrid(np.linspace(0, 2 * np.pi, 49), np.linspace(0, np.pi, 41), indexing="ij")
    phase = np.multiply.outer(t, order) - np.multiply.outer(zeta, toroidal)
    r, z = (np.cos(phase) * r_cos).sum((-2, -1)), (np.sin(phase) * z_sin).sum((-2, -1))
    plasma = place((r, 0 * r, z), zeta)
    fig = plt.figure(figsize=(11.2, 3.1))
    titles = ("La lámina", "Cortada en 4", "Cortada en 6", "Cortada en 8")
    for j, (title, nc) in enumerate(zip(titles, (0, 4, 6, 8), strict=True)):
        ax = fig.add_subplot(1, 4, j + 1, projection="3d", computed_zorder=False)
        ax.plot_surface(*plasma, color="#e9b9a6", lw=0, zorder=1, rcount=48, ccount=40)
        ax.plot_surface(*surface(t, zeta), color=BLUE, alpha=0.12 if nc else 0.3, lw=0, zorder=2)
        for c in range(nc):
            line = np.linspace(0, 2 * np.pi, 200)
            curve = surface(line, np.full(200, (c + 0.5) * np.pi / nc))
            ax.plot(*curve, color=ORANGE, lw=1.8, zorder=3)
        ax.set_title(title, y=0.96)
        ax.view_init(28, 12)
        ax.set_box_aspect([np.ptp(q) for q in surface(t, zeta)], zoom=1.45)
        ax.set_axis_off()
    fig.subplots_adjust(0, 0, 1, 0.98, 0, 0)
    save(fig, "l_idea")


def switched_off() -> None:
    """Change in the share of cases that meet each requirement when a trained module is removed."""
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.2))
    change = LinearSegmentedColormap.from_list("change", ["#c8452b", "#f4f3f0", BLUE])
    rows = {"field": "Campo", "spacing": "Separación", "bend": "Curvatura", "height": "Holgura"}
    columns = ("campo\n(ε)", "separación\n(d_CC)", "curvatura\n(κ)", "holgura\n(d_CP)")
    for ax, key, title in (
        (axes[0], "pure", "LÁMINA-P (pura)"),
        (axes[1], "physics", "LÁMINA-F (híbrida)"),
    ):
        d = json.loads((OUT / "pilot" / f"switch_off_lamina_{key}_0.json").read_text())
        met = {k: 100 * np.array(d[k]["met"])[[3, 0, 2, 1]] for k in ("none", *rows)}
        z = np.array([met[k] - met["none"] for k in rows])
        ax.imshow(z, cmap=change, vmin=-30, vmax=30, aspect="auto")
        for i in range(4):
            for j in range(4):
                color = "white" if abs(z[i, j]) > 22 else plotting.TEXT
                ax.text(j, i, f"{z[i, j]:+.0f}", ha="center", va="center", fontsize=10, color=color)
            ax.add_patch(plt.Rectangle((i - 0.5, i - 0.5), 1, 1, fill=False, ec="black", lw=1.4))
        s = [d["none"]["S"][0], *(d[k]["S"][0] for k in rows)]
        ax.set_yticks(
            range(4), [f"{v}  (S {x:.2f})" for v, x in zip(rows.values(), s[1:], strict=True)]
        )
        ax.set_xticks(range(4), columns, fontsize=8)
        ax.set_title(f"{title}: S {s[0]:.2f} con los cuatro", fontsize=10)
        ax.grid(visible=False)
    axes[0].set_ylabel("módulo apagado")
    fig.tight_layout()
    save(fig, "l_apagar")


FIGURES = {
    f.__name__: f
    for f in (
        premises,
        fingerprints,
        ripple,
        correction,
        pilot,
        inside,
        switched_off,
        idea,
    )
}


def main() -> None:
    plotting.setup()
    plt.rcParams["axes.axisbelow"] = True
    FIG.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[1:] or FIGURES:
        FIGURES[name]()


if __name__ == "__main__":
    main()
