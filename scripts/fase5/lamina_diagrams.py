"""Block diagrams of ``docs/reports/03d_arquitectura_lamina.md``, in the style of the catalogue.

The sizes come from one abstract pass of each twin, so a drawing cannot disagree with the code.
Writes ``l_*.png`` and ``numbers_lamina_sizes.json`` to ``docs/reports/figures/fase5/``.

    JAX_PLATFORMS=cpu uv run python scripts/fase5/lamina_diagrams.py
"""

from __future__ import annotations

import json
import sys

import jax

from coilgen.analysis import plotting
from coilgen.data.config import REPO_ROOT
from coilgen.models import catalog_variable as cv
from coilgen.models import lamina

sys.path.insert(0, str(REPO_ROOT / "scripts" / "fase3"))
import architecture_diagrams as base  # noqa: E402

FIG = REPO_ROOT / "docs" / "reports" / "figures" / "fase5"
MODULES = (
    ("field", "Campo", "mapa de B·n", "2 capas espectrales 2D\nmueve bobinas y corrientes"),
    ("spacing", "Separación", "mapa de d_CC", "2 capas espectrales 1D\nde bobina a bobina (s)"),
    ("bend", "Curvatura", "mapa de κ", "2 capas espectrales 1D\na lo largo de la bobina (t)"),
    ("height", "Holgura", "mapa de d_CP", "2 capas punto a punto\nsolo según la normal"),
)


def sizes() -> dict:
    out = {}
    for name in lamina.ARCHITECTURES:
        net = lamina.Net()
        forward, batch = lamina.ARCHITECTURES[name], cv.batch_of(1, 4, 6)
        jax.eval_shape(lambda net=net, forward=forward, batch=batch: forward(net, batch))
        out[name] = {
            "parameters": sum(int(v.size) for v in net.params.values()),
            "multiplications_per_instance": net.multiplications,
            "parameters_by_block": {},
            "stages": net.stages,
        }
        blocks = out[name]["parameters_by_block"]
        for key, v in net.params.items():
            block = key.split("/")[0].rstrip("0123456789")
            blocks[block] = blocks.get(block, 0) + int(v.size)
    return out


def architecture(s: dict) -> None:
    pure, physics = (lamina.SIZES[n] for n in ("lamina_pure", "lamina_physics"))
    waves, sheet = len(lamina.M), len(lamina.SHEET_M)
    d = base.Diagram(69)
    d.box("x", 7.5, 62, 13, "Entrada\n94 números", "data")
    d.box(
        "prep", 27, 62, 22, "Preparación\nun solo sentido de θ\nmapas del plasma 32×32×10", "fixed"
    )
    d.box(
        "trunk",
        53,
        62,
        25,
        f"Tronco: {pure['layers']} capas espectrales 2D\n{waves} ondas, 2×{pure['c']} canales (P)\n"
        f"2×{physics['c']} canales (F)",
        copies=3,
    )
    d.box(
        "u0",
        84.5,
        62,
        26,
        f"Primera lámina U₀\n{sheet} ondas × 3 (radial, toroidal, vertical)",
        "data",
    )
    d.box("film", 26, 52.5, 18, "Vector global\n94 → 192, ajusta cada capa")
    d.box("base", 69, 52.5, 22, "Lámina base\nel plasma, alejado 2·d_CP", "fixed")
    d.link("x", "prep")
    d.link("prep", "trunk")
    d.link("trunk", "u0")
    d.link("x", "film", sides="bl", via=[(7.5, 52.5)])
    d.link("film", "trunk", sides="rb", via=[(53, 52.5)])
    d.link("prep", "base", sides="bb", start=37.2, via=[(37.2, 48.3), (69, 48.3)])
    d.link("base", "u0", sides="tb", start=76, end=76)

    d.frame(1, 32.5, 99, 45.8, "El sensor: la única diferencia entre las dos versiones")
    d.box(
        "p",
        24,
        37.5,
        37,
        f"LÁMINA-P: el sensor lo adivina\n2 capas espectrales 2D, 2×{pure['c_sense']} canales\n"
        "(aprende imitando el mapa exacto)",
    )
    d.box(
        "f",
        76,
        37.5,
        37,
        "LÁMINA-F: el sensor lo calcula\nBiot–Savart y distancias, una vez\n"
        "sin pesos, bucles ni optimizador",
        "physics",
    )
    d.text(50, 39.3, "o bien", size=7, weight="bold")
    d.link("u0", "f", sides="bt", start=92, end=92)
    d.link("u0", "p", sides="bt", start=92, via=[(92, 46.9), (24, 46.9)])

    d.frame(1, 14.2, 99, 30.6, "")
    d.text(50, 29, "4 módulos, siempre activos", size=6.6, weight="bold")
    for i, (name, title, reads, how) in enumerate(MODULES):
        x = 13.5 + 24.3 * i
        d.box(name, x, 21, 22, f"{title}\nlee el {reads}\n{how}")
        for sensor in "pf":
            d.link(sensor, name, sides="bt", via=[(24 if sensor == "p" else 76, 31.5), (x, 31.5)])

    d.box(
        "arb",
        19,
        7,
        34,
        "Árbitro espectral\npesa los 4 desplazamientos onda a onda\nempieza en cero",
    )
    d.box("u1", 49, 7, 17, "Lámina final\nU₁ = U₀ + ΔU", "data")
    d.box("read", 70, 7, 18, "Lectura\ncortes en s = (i+½)/N_C", "fixed")
    d.box("y", 91, 7, 16, "N_C bobinas\n46 números cada una", "data")
    for i, (name, *_) in enumerate(MODULES):
        x = 13.5 + 24.3 * i
        d.link(name, "arb", sides="bt", via=[(x, 13), (19, 13)])
    for a, b in (("arb", "u1"), ("u1", "read"), ("read", "y")):
        d.link(a, b)
    d.save("l_arquitectura")


def main() -> None:
    plotting.setup()
    FIG.mkdir(parents=True, exist_ok=True)
    base.FIG = FIG
    s = sizes()
    (FIG / "numbers_lamina_sizes.json").write_text(json.dumps(s, indent=1) + "\n")
    architecture(s)
    for name, n in s.items():
        print(name, f"{n['parameters']:,}", f"{n['multiplications_per_instance'] / 1e6:.0f} M")
        print("  ", n["parameters_by_block"])


if __name__ == "__main__":
    main()
