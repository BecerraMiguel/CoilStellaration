"""Diagrams and sizes of the second catalogue (variable number of coils).

Reuses the drawings of ``architecture_diagrams.py`` (first catalogue). Sizes come from one pass of
every skeleton of ``coilgen.models.catalog_variable``; the texts that depend on the number of coils
are rewritten. Writes ``v*.png`` and ``numbers_architectures_variable.json`` to
``docs/reports/figures/fase3/``.

    JAX_PLATFORMS=cpu uv run python scripts/fase3/architecture_diagrams_variable.py
"""

from __future__ import annotations

import json

import architecture_diagrams as base
from architecture_diagrams import FIG, KINDS, sizes

from coilgen.analysis import plotting
from coilgen.models import catalog_variable as cv

MACHINE = (4, 6)
"""N_FP and N_C of the pass that measures the sizes (the sizes do not depend on them)."""
REWRITE = (
    ("Atención entre\nlas 5 bobinas", "Atención entre\nlas N_C bobinas reales"),
    ("5 consultas de 320", "8 consultas de 320"),
    ("5 consultas\n(una por bobina)", "8 consultas\n(una por ranura)"),
    ("5 bobinas\n5×320", "8 ranuras\n8×320"),
    ("4 requisitos\n+ nº de bobina 1…5", "Requisitos, N_FP, N_C\n+ ranura y su posición"),
    ("5 bobinas finales", "≤ 8 bobinas finales"),
    ("5 bobinas\nlineal 400→46", "≤ 8 bobinas\nlineal 400→46"),
    ("41 modos del plasma\n+ 5 bobinas", "41 modos del plasma\n+ 8 ranuras"),
    ("5 bobinas", "≤ 8 bobinas"),
    ("5 consultas", "8 consultas"),
    ("Nodos bobina", "Nodos bobina (8)"),
    ("Entrada directa\n81 + 4 = 85", "Entrada directa\n81 + 13 = 94"),
    ("85 + 256 =", "94 + 256 ="),
    ("Entrada\n85", "Entrada\n94"),
    ("Lineal\n14 → 64", "Lineal\n23 → 64"),
    ("230 (+ entrada 85)", "368 (+ entrada 94)"),
    ("230+85→512", "368+94→512"),
    ("230 + 85 + 32 (tiempo)", "368 + 94 + 32 (tiempo)"),
    ("MLP, con la entrada (85)\n200→596→596→230", "MLP, con la entrada (94)\n278→520→520→368"),
    (": 230", ": 368"),
    ("Velocidad\n230", "Velocidad\n368"),
    ("Se juntan\n230", "Se juntan\n368"),
    ("Bobinas DESC\n230", "Bobinas DESC\n368"),
    ("756, 6 bloques", "740, 6 bloques"),
    ("764, 6 bloques", "744, 6 bloques"),
    ("756 → 756", "744 → 744"),
    ("85 → 713", "94 → 656"),
    ("713 → 713", "656 → 656"),
    ("713 → 230", "656 → 368"),
)


def rewrite(text: str) -> str:
    for old, new in REWRITE:
        text = text.replace(old, new)
    return text


class Diagram(base.Diagram):
    def box(self, name, x, y, w, text, kind="learned", copies=1):
        super().box(name, x, y, w, rewrite(text), kind, copies)

    def text(self, x, y, text, **kwargs):
        super().text(x, y, rewrite(text), **kwargs)

    def save(self, name):
        super().save("v" + name[1:])


def common_io(s):
    d = Diagram(31)
    d.box("b", 10, 26, 18, "Forma del plasma\n41 números de R\n40 números de Z", "data")
    d.box("r", 10, 16, 18, "4 requisitos\nd_CC, d_CP, κ, ε\n(en logaritmo)", "data")
    d.box("m", 10, 6.5, 18, "La máquina\nN_FP (2 a 5)\nN_C (4 a 8)", "data")
    d.box("net", 37, 16, 16, "La red\ncambia en cada ficha\n~7.3 M de pesos")
    d.box("y", 58, 16, 14, "368 números\n8 ranuras × 46", "data")
    d.box("k", 75, 16, 13, "Máscara\nlas ranuras ≥ N_C\nvalen cero", "fixed")
    d.box("c", 91, 16, 16, "N_C bobinas\n45 coeficientes\ny 1 corriente cada una", "data")
    for name, y in (("b", 26), ("r", 16), ("m", 6.5)):
        d.link(name, "net", via=[(22, y), (22, 16)])
    d.text(25.2, 18.2, f"{s['res_mlp']['input']}", ha="left")
    d.text(23, 10.8, "N_FP y N_C:\nlistas de 0 y 1", ha="left", size=5.9)
    for a, b in (("net", "y"), ("y", "k"), ("k", "c")):
        d.link(a, b)
    d.box("p", 64, 4, 40, "Pérdida física\nsolo con las N_C bobinas reales", "train")
    d.link("c", "p", sides="br", train=True, via=[(91, 4)])
    d.link("p", "net", sides="lb", train=True, via=[(37, 4)])
    d.save("c00_comun")


def res_mlp(s):
    d = Diagram(34)
    rows = (
        (28.5, "res_mlp", "768 → 768", "× 6", "Con máscara"),
        (17, "res_mlp_deep", "384 → 384", "× 24", "Profunda"),
    )
    for y, name, block, times, title in rows:
        k = s[name]
        w = block.split(" ")[0]
        d.text(6, y, title, weight="bold", size=7)
        d.box(f"x{y}", 18, y, 11, f"Entrada\n{k['input']}", "data")
        d.box(f"f{y}", 34, y, 14, f"Lineal\n{k['input']} → {w}")
        d.box(f"b{y}", 54, y, 17, f"Bloque residual\n{block}", copies=4)
        d.text(54, y - 4.5, f"{times}, uno tras otro", size=6.5)
        d.box(f"l{y}", 75, y, 15, f"Norm. + lineal\n{w} → {k['output']}")
        d.box(f"o{y}", 92.5, y, 12, f"≤ 8 bobinas\n{k['output']}", "data")
        for a, b in (("x", "f"), ("f", "b"), ("b", "l"), ("l", "o")):
            d.link(f"{a}{y}", f"{b}{y}")
    k = s["res_mlp_per_coil"]
    y = 5
    d.text(6, y + 0.8, "Por\nbobina", weight="bold", size=7)
    d.box("xp", 18.5, y, 15, f"Una fila por ranura\n{k['per_slot_input']}", "data")
    d.box("fp", 36, y, 16, "La misma ResMLP\n768, 6 bloques")
    d.box("op", 56, y, 15, f"46 por ranura\n{k['per_coil']}", "data")
    d.box("mp", 75, y, 15, "Máscara\nranuras ≥ N_C a cero", "fixed")
    d.box("cp", 92.5, y, 12, "≤ 8 bobinas\n368", "data")
    for a, b in (("xp", "fp"), ("fp", "op"), ("op", "mp"), ("mp", "cp")):
        d.link(a, b)
    d.text(36, 0.9, "94 de entrada + 8 de ranura + 1 de posición", size=6.2)
    d.save("c1_resmlp")


DRAWINGS = (common_io, base.building_blocks, res_mlp, *base.DRAWINGS[3:])


def main() -> None:
    plotting.setup()
    base.Diagram = Diagram  # the first catalogue's drawings now write the second version
    batch = cv.batch_of(1, *MACHINE)
    reports = {name: cv.run(name, batch) for name in cv.ARCHITECTURES}
    numbers = {
        name: {
            "parameters": r.parameters,
            "training_only_parameters": r.training_only,
            "multiplications_per_instance": r.multiplications,
            "stages": r.stages,
        }
        for name, r in reports.items()
    }
    (FIG / "numbers_architectures_variable.json").write_text(json.dumps(numbers, indent=1) + "\n")
    shapes = {name: sizes(r) for name, r in reports.items()}
    for draw in DRAWINGS:
        draw(shapes)
    for name, n in numbers.items():
        products = n["multiplications_per_instance"] / 1e6
        print(f"{name:18s} {n['parameters']:>10,} {products:>9,.1f} M")
    assert KINDS  # shared colours with the first catalogue


if __name__ == "__main__":
    main()
