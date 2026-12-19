"""Block diagrams and sizes of the catalogue ``docs/reports/03b_catalogo_arquitecturas.md``.

Runs every skeleton of ``coilgen.models.catalog`` once and takes the sizes written in the diagrams
from that pass, so a drawing cannot disagree with the code. Writes ``c*.png`` and
``numbers_architectures.json`` to ``docs/reports/figures/fase3/``.

    JAX_PLATFORMS=cpu uv run python scripts/fase3/architecture_diagrams.py
"""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Patch
from PIL import Image

from coilgen.analysis import plotting
from coilgen.data.config import REPO_ROOT
from coilgen.models import catalog

FIG = REPO_ROOT / "docs" / "reports" / "figures" / "fase3"
KINDS = {
    "data": ("#777777", "datos"),
    "learned": (plotting.CATEGORICAL[0], "capas con pesos aprendidos"),
    "fixed": (plotting.CATEGORICAL[2], "operación fija, sin pesos"),
    "physics": (plotting.CATEGORICAL[1], "física (Biot–Savart, distancias)"),
    "train": (plotting.CATEGORICAL[6], "solo al entrenar"),
}
LINE = 2.15  # height of a text line; the figure is 100 units wide
INCHES = 7.4 / 100


class Diagram:
    """Boxes and arrows on a canvas 100 units wide; ``y`` grows upwards."""

    def __init__(self, height: float):
        self.height, self.boxes, self.kinds = height, {}, []
        self.fig = plt.figure(figsize=(100 * INCHES, (height + 4) * INCHES))
        self.ax = self.fig.add_axes((0, 0, 1, 1))
        self.ax.set(xlim=(0, 100), ylim=(-4, height))
        self.ax.axis("off")

    def box(self, name, x, y, w, text, kind="learned", copies=1):
        """Box centred at (x, y); the first line of ``text`` is bold, ``copies`` draws a pile."""
        color = KINDS[kind][0]
        if kind not in self.kinds:
            self.kinds.append(kind)
        lines = text.split("\n")
        h = LINE * len(lines) + 1.8
        style = {"boxstyle": "round,pad=0,rounding_size=0.8", "lw": 1.1, "ec": color}
        for c in range(min(copies, 4) - 1, -1, -1):
            corner = (x - w / 2 + 0.6 * c, y - h / 2 + 0.6 * c)
            self.ax.add_patch(FancyBboxPatch(corner, w, h, fc="white", **style, zorder=2))
            dash = {"ls": "--"} if kind == "train" else {}
            patch = FancyBboxPatch(corner, w, h, fc=color + "20", **style, **dash, zorder=2)
            self.ax.add_patch(patch)
        for i, line in enumerate(lines):
            at = y + LINE * ((len(lines) - 1) / 2 - i)
            weight = "bold" if i == 0 else "normal"
            size = 6.9 if i == 0 else 6.5
            self.ax.text(
                x, at, line, ha="center", va="center", fontsize=size, weight=weight, zorder=3
            )
        self.boxes[name] = (x, y, w, h)

    def side(self, name, side):
        x, y, w, h = self.boxes[name]
        return {
            "r": (x + w / 2, y),
            "l": (x - w / 2, y),
            "t": (x, y + h / 2),
            "b": (x, y - h / 2),
        }[side]

    def link(self, a, b, label="", sides="rl", train=False, via=(), at=None, start=None, end=None):
        """Arrow from a side of box ``a`` to a side of box ``b``. ``via``: corner points; ``start``
        and ``end``: the x of a vertical exit or entry, when it is not the centre of the box."""
        points = [self.side(a, sides[0]), *via, self.side(b, sides[1])]
        if start is not None:
            points[0] = (start, points[0][1])
        if end is not None:
            points[-1] = (end, points[-1][1])
        color = KINDS["train"][0] if train else "#444444"
        if train and "train" not in self.kinds:
            self.kinds.append("train")
        dash = "--" if train else "-"
        self.ax.plot(*zip(*points[:-1], strict=True), color=color, lw=1.1, ls=dash, zorder=1)
        props = {"arrowstyle": "-|>", "color": color, "lw": 1.1, "ls": dash}
        props |= {"shrinkA": 0, "shrinkB": 0, "mutation_scale": 8}
        self.ax.annotate("", points[-1], points[-2], arrowprops=props, zorder=1)
        if label:
            (x0, y0), (x1, y1) = points[0], points[1]
            x, y = at or ((x0 + x1) / 2, (y0 + y1) / 2 + 1.5)
            self.text(x, y, label, color=color)

    def text(self, x, y, text, color="#444444", size=6.3, ha="center", weight="normal"):
        self.ax.text(x, y, text, ha=ha, va="center", fontsize=size, color=color, weight=weight)

    def frame(self, x0, y0, x1, y1, label):
        patch = FancyBboxPatch(
            (x0, y0),
            x1 - x0,
            y1 - y0,
            boxstyle="round,pad=0,rounding_size=1.2",
            fc="none",
            ec="#999999",
            lw=0.9,
            ls=":",
        )
        self.ax.add_patch(patch)
        self.text(x0 + 1, y1 - 1.6, label, color="#555555", ha="left", weight="bold")

    def save(self, name):
        handles = [
            Patch(fc=KINDS[k][0] + "20", ec=KINDS[k][0], label=KINDS[k][1])
            for k in KINDS
            if k in self.kinds
        ]
        self.ax.legend(
            handles=handles,
            loc="lower center",
            ncol=len(handles),
            fontsize=6.2,
            bbox_to_anchor=(0.5, 0.0),
            borderaxespad=0.1,
            handlelength=1.4,
            columnspacing=1.6,
        )
        path = FIG / f"{name}.png"
        self.fig.savefig(path, dpi=140, facecolor="white")
        plt.close(self.fig)
        Image.open(path).convert("RGB").quantize(64).save(path, optimize=True)


def sizes(report) -> dict[str, str]:
    """Stage name to a printable shape, e.g. ``32×32×64`` or ``5,760``."""
    return {k: "×".join(f"{n:,}" for n in shape) for k, shape in report.stages}


# ------------------------------------------------------------------------------------------------
# What all the networks share
# ------------------------------------------------------------------------------------------------
def common_io(s):
    d = Diagram(27)
    d.box("b", 11, 21, 20, "Forma del plasma\n41 números de R\n40 números de Z", "data")
    d.box("r", 11, 10.5, 20, "4 requisitos\nd_CC, d_CP, κ, ε\n(en logaritmo)", "data")
    d.box("net", 40, 16, 18, "La red\ncambia en cada ficha\n~7.3 M de pesos")
    d.box("y", 64, 16, 15, "230 números\n5 × 45 de forma\n5 corrientes", "data")
    d.box("c", 89, 16, 20, "5 bobinas\nx, y, z de cada una:\n15 coeficientes de Fourier", "data")
    d.link("b", "net", via=[(26, 21), (26, 16)])
    d.link("r", "net", via=[(26, 10.5), (26, 16)])
    d.text(26, 23, f"{s['res_mlp']['input']} números")
    d.link("net", "y")
    d.link("y", "c")
    d.text(75.3, 22.3, "se deshace la\nnormalización")
    d.box("p", 64, 4, 42, "Pérdida física\nBiot–Savart, distancias y curvatura", "train")
    d.link("c", "p", sides="br", train=True, via=[(89, 4)])
    d.link("p", "net", sides="lb", train=True, via=[(40, 4)])
    d.text(33.5, 5.6, "corrige los pesos", color=KINDS["train"][0])
    d.save("c00_comun")


def building_blocks(s):
    d = Diagram(52)
    d.frame(0.5, 38, 99.5, 51.5, "a) Bloque residual: suma una corrección a lo que entra")
    y = 43
    d.box("x", 7, y, 9, "entra\n768", "data")
    for i, (x, w, t) in enumerate(
        (
            (22, 12, "Normaliza\nmedia 0, var. 1"),
            (39, 13, "Lineal\n768 → 768"),
            (55, 11, "SiLU\nno lineal"),
            (71, 13, "Lineal\n768 → 768"),
        )
    ):
        d.box(f"a{i}", x, y, w, t, "fixed" if i == 2 else "learned")
    d.box("plus", 84, y, 5, "+", "fixed")
    d.box("o", 94.5, y, 8, "sale\n768", "data")
    d.link("x", "a0")
    for i in range(3):
        d.link(f"a{i}", f"a{i + 1}")
    d.link("a3", "plus")
    d.link("plus", "o")
    d.link("x", "plus", sides="tt", via=[(7, 47.8), (84, 47.8)])

    d.frame(0.5, 18.5, 99.5, 36.5, "b) Capa F-FNO: mezcla puntos lejanos del plasma usando ondas")
    y = 26.5
    d.box("m", 7, y, 10, "mapa\n32×32×64", "data")
    d.box("f1", 25, 30.4, 15, "Fourier en θ\n8 ondas", "fixed")
    d.box("w1", 44, 30.4, 18, "Pesos por onda\n8 matrices 64×64")
    d.box("f2", 25, 23.9, 15, "Fourier en ζ\n8 ondas", "fixed")
    d.box("w2", 44, 23.9, 18, "Pesos por onda\n8 matrices 64×64")
    d.box("inv", 62, y, 12, "Fourier\ninversa, suma", "fixed")
    d.box("mlp", 76.5, y, 12, "MLP por punto\n64→256→64")
    d.box("p2", 86.5, y, 4, "+", "fixed")
    d.box("mo", 94.5, y, 9, "mapa\n32×32×64", "data")
    for k, yy in (("1", 30.4), ("2", 23.9)):
        d.link("m", f"f{k}", via=[(14.5, y), (14.5, yy)])
        d.link(f"f{k}", f"w{k}")
        d.link(f"w{k}", "inv", via=[(54.5, yy), (54.5, y)])
    d.link("inv", "mlp")
    d.link("mlp", "p2")
    d.link("p2", "mo")
    d.link("m", "p2", sides="bb", via=[(7, 19.7), (86.5, 19.7)])

    d.frame(0.5, 0.5, 99.5, 17, "c) Bloque de atención por bobina")
    y = 7
    d.box("q", 8, y, 12, "5 bobinas\n5×320", "data")
    d.box("s", 28, y, 17, "Atención entre\nlas 5 bobinas")
    d.box("c", 51, y, 17, "Atención de bobina\na trozos de plasma")
    d.box("f", 73, y, 16, "MLP por bobina\n320→1,280→320")
    d.box("qo", 92, y, 12, "5 bobinas\n5×320", "data")
    d.box("mem", 51, 13.3, 17, "trozos de plasma", "data")
    for a, b in (("q", "s"), ("s", "c"), ("c", "f"), ("f", "qo")):
        d.link(a, b)
    d.link("mem", "c", sides="bt")
    d.save("c01_bloques")


# ------------------------------------------------------------------------------------------------
# Group 1
# ------------------------------------------------------------------------------------------------
def res_mlp(s):
    d = Diagram(23.5)
    for y, name, w, n, title in (
        (17.5, "res_mlp", 768, 6, "Actual"),
        (5.5, "res_mlp_deep", 384, 24, "Profunda"),
    ):
        k = s[name]
        assert k["hidden"] == str(w)
        d.text(5, y, title, weight="bold", size=7)
        d.box(f"x{y}", 17, y, 12, f"Entrada\n{k['input']}", "data")
        d.box(f"f{y}", 34, y, 14, f"Lineal\n{k['input']} → {w}")
        d.box(f"b{y}", 54, y, 17, f"Bloque residual\n{w} → {w}", copies=4)
        d.text(54, y - 4.5, f"× {n}, uno tras otro", size=6.5)
        d.box(f"l{y}", 75, y, 15, f"Norm. + lineal\n{w} → {k['output']}")
        d.box(f"o{y}", 92.5, y, 11, f"5 bobinas\n{k['output']}", "data")
        for a, b in (("x", "f"), ("f", "b"), ("b", "l"), ("l", "o")):
            d.link(f"{a}{y}", f"{b}{y}")
    d.save("c1_resmlp")


def fno(s):
    k = s["fno"]
    d = Diagram(25)
    d.box("m", 9.5, 19, 17, f"Plasma en malla\n{k['maps']}\nR, Z, normal, área…", "data")
    d.box("p", 28, 19, 13, "Lineal\n14 → 64")
    d.box("f", 47, 19, 16, f"Capa F-FNO\n{k['f_fno']}", copies=4)
    d.text(47, 14.5, "× 4", size=6.5)
    d.box("l", 67.5, 19, 16, f"Ondas bajas\n45 por canal\n{k['low_modes']} números", "fixed")
    d.box("s", 88, 19, 17, f"Lineal (resumen)\n→ {k['summary']}")
    d.box("x", 9.5, 5, 17, "Entrada directa\n81 + 4 = 85", "data")
    d.box("j", 37, 5, 14, f"Se unen\n85 + 256 = {k['joined']}", "fixed")
    d.box("r", 62, 5, 18, "ResMLP\n768, 4 bloques")
    d.box("o", 88, 5, 14, f"5 bobinas\n{k['output']}", "data")
    for a, b in ("mp", "pf", "fl", "ls", "xj", "jr", "ro"):
        d.link(a, b)
    d.link("s", "j", sides="bt", via=[(88, 11.5), (37, 11.5)])
    d.save("c2_fno_pura")


def fno_biot_savart(s):
    k = s["fno_biot_savart"]
    d = Diagram(38)
    d.box("x", 8, 32.5, 13, "Entrada\n85", "data")
    d.box("r", 27, 32.5, 17, "ResMLP\n768, 4 bloques")
    d.box("c", 57, 32.5, 18, f"Bobinas\n{k['first_coils']}", "data")
    d.box("o", 90, 32.5, 17, f"5 bobinas finales\n{k['output']}", "data")
    d.link("x", "r")
    d.link("r", "c", "primer intento")
    d.link("c", "o", "tras la 2.ª vuelta")
    d.frame(0.5, 0.8, 99.5, 26.5, "2 vueltas, con los mismos pesos")
    physics = "Biot–Savart y distancias\nerror de campo en 32×32\ny las 4 métricas"
    d.box("b", 84, 17.5, 24, physics, "physics")
    d.box("m", 84, 5.5, 24, f"Mapa\n{k['maps']}\nerror + forma del plasma", "data")
    d.box("f", 58, 5.5, 17, "F-FNO\n4 capas, 12 ondas\n56 canales")
    d.box("t", 37.5, 5.5, 14, f"Trozos\n{k['tokens']}", "fixed")
    d.box("q", 15, 5.5, 22, "Lectura por bobina\n5 consultas de 320\n(atención)")
    d.box("y", 15, 19.5, 22, "Corrección\nse suma a las bobinas", "fixed")
    d.link("c", "b", sides="bt", via=[(61, 28), (84, 28)], start=61)
    d.link("b", "m", sides="bt")
    for a, b in ("mf", "ft", "tq"):
        d.link(a, b, sides="lr")
    route = [(48, 17.5), (48, 12.3), (21, 12.3)]
    d.link("b", "q", "4 métricas", sides="lt", via=route, end=21, at=(60, 18.9))
    d.link("q", "y", sides="tb", start=10, end=10)
    d.link("y", "c", sides="rb", via=[(53, 19.5)], end=53)
    d.save("c3_fno_biot_savart")


def modules(s):
    k = s["modules"]
    d = Diagram(33)
    y = 14
    d.box("x", 7, y, 11, f"Entrada\n{k['input']}", "data")
    d.box("t", 24, y, 15, f"Tronco\n{k['trunk']}, 4 bloques")
    d.box("a", 44, y, 13, f"Bobinas c₀\n{k['c0']}", "data")
    d.box("b", 67, y, 13, f"Bobinas c₁\n{k['c1']}", "data")
    d.box("c", 91, y, 14, f"Bobinas c₂\n{k['output']}", "data")
    d.box("f", 55.5, 4, 22, "Módulo de campo\n1 bloque; suma Δcampo")
    d.box("g", 82, 4, 24, "Módulo geométrico\n1 bloque; suma Δgeometría")
    d.link("x", "t")
    d.link("t", "a", "lineal", at=(34.5, 15.6))
    d.link("a", "b", "+ Δcampo", at=(55.5, 15.6))
    d.link("b", "c", "+ Δgeometría", at=(78.8, 15.6))
    d.link("a", "f", sides="bl", via=[(41, 4)], start=41)
    d.link("f", "b", sides="tb", start=63, end=63)
    d.link("b", "g", sides="bt", start=71.5, end=71.5)
    d.link("g", "c", sides="tb", start=91, end=91)
    d.link("t", "f", sides="bl", via=[(24, 4)])
    d.text(30, 1.6, "el tronco entra en los dos módulos")
    d.box("la", 44, 25, 19, "Pérdida final\nlas 4 métricas de c₂", "train")
    d.box("lb", 67, 25, 18, "Pérdida de campo\nε de c₁", "train")
    d.box("lc", 90.2, 25, 19, "Pérdida geométrica\ndistancias y κ, y pagar\nsi empeora ε", "train")
    d.link("b", "lb", sides="tb", train=True)
    d.link("c", "lc", sides="tb", train=True, start=90.2)
    d.link("la", "t", "entrena el tronco", sides="lt", train=True, via=[(24, 25)], at=(27, 27))
    d.save("c4_modulos")


def transformer(s):
    k = s["transformer"]
    d = Diagram(28)
    d.box("m", 9.5, 21, 17, f"41 modos del plasma\n{k['modes']}\n(R y Z de cada uno)", "data")
    d.box("e", 29, 21, 14, "Lineal\n2 → 320")
    d.box("s", 51, 21, 21, "Atención entre modos\n+ MLP 320→1,280→320", copies=2)
    d.text(51, 16.4, "× 2 (codificador)", size=6.5)
    d.box("mem", 77, 21, 16, f"Memoria\n{k['memory']}", "data")
    d.box("r", 9.5, 6, 17, "4 requisitos\n+ nº de bobina 1…5", "data")
    d.box("q", 29, 6, 14, f"5 consultas\n{k['queries']}")
    d.box("b", 51, 6, 21, "Atención entre bobinas\natención a la memoria\n+ MLP", copies=3)
    d.text(51, 0.6, "× 3 (decodificador)", size=6.5)
    d.box("h", 74, 6, 14, "Lineal\n320 → 46\npor bobina")
    d.box("o", 92, 6, 13, f"5 bobinas\n{k['per_coil']}\n= {k['output']}", "data")
    d.link("s", "mem")
    for a, b in ("me", "es", "rq", "qb", "bh", "ho"):
        d.link(a, b)
    d.link("mem", "b", sides="bt", via=[(77, 13.8), (53.5, 13.8)], end=53.5)
    d.save("c5_transformer")


def multi_hypothesis(s):
    k = s["multi_hypothesis"]
    d = Diagram(27)
    d.box("x", 7, 16, 11, f"Entrada\n{k['input']}", "data")
    d.box("t", 24, 16, 15, f"Tronco ResMLP\n{k['trunk']}, 5 bloques")
    for i in range(4):
        d.box(f"h{i}", 45, 24.4 - 5.6 * i, 14, f"Cabeza {i + 1}: 230")
        d.link("t", f"h{i}", via=[(34.5, 16), (34.5, 24.4 - 5.6 * i)])
    d.box("sel", 67.5, 16, 20, "Selector\n230+85→512→512→4\npredice las 4 métricas")
    for i in range(4):
        d.link(f"h{i}", "sel", via=[(54.7, 24.4 - 5.6 * i), (54.7, 16)])
    d.box("o", 91, 16, 15, f"5 bobinas\n{k['output']}\nla mejor predicha", "data")
    d.link("x", "t")
    d.link("sel", "o")
    d.link("x", "sel", sides="bb", via=[(7, 3.6), (62, 3.6)], end=62)
    d.text(20, 5.1, "frontera y requisitos")
    d.box("l", 88, 5, 22, "Pérdida: la física premia\na la cabeza que va mejor", "train")
    d.link("sel", "l", sides="bt", train=True, via=[(73, 9.9), (88, 9.9)], start=73)
    d.save("c6_multihipotesis")


def flow_matching(s):
    k = s["flow_matching"]
    d = Diagram(31)
    d.frame(0.5, 14, 99.5, 30.5, "Al usarla: 4 pasos, con la misma red")
    d.box("z", 8, 22, 12, f"Ruido\n{k['noise']}", "data")
    d.box("j", 28, 22, 17, f"Se unen\n230 + 85 + 32 (tiempo)\n= {k['joined']}", "fixed")
    d.box("v", 51, 22, 16, "ResMLP\n756, 6 bloques")
    d.box("u", 71, 22, 14, "Velocidad\n230", "data")
    d.box("o", 91, 22, 13, f"5 bobinas\n{k['output']}", "data")
    for a, b in (("z", "j"), ("j", "v"), ("v", "u")):
        d.link(a, b)
    d.link("u", "o", "tras 4", at=(81.3, 23.7))
    d.link("u", "j", sides="bb", via=[(71, 16.6), (28, 16.6)])
    d.text(50, 15.4, "da un paso de 1/4 hacia las bobinas y repite")
    d.frame(0.5, 0.5, 99.5, 12.5, "Al entrenarla")
    d.box("a", 12, 5, 20, "Bobina DESC + ruido\nmezclados al azar", "train")
    d.box("b", 45, 5, 24, "La red predice la dirección\nruido → bobina", "train")
    d.box("c", 80, 5, 26, "Pérdida: parecerse a la\ndirección real (sin física)", "train")
    d.link("a", "b", train=True)
    d.link("b", "c", train=True)
    d.save("c7_flow_matching")


def one_step(s):
    k = s["one_step"]
    d = Diagram(24)
    d.box("z", 8, 19, 13, f"Ruido\n{k['noise']}", "data")
    d.box("x", 8, 11, 13, f"Entrada\n{k['input']}", "data")
    d.box("j", 29, 15, 14, f"Se unen\n{k['joined']}", "fixed")
    d.box("g", 52, 15, 18, "Generador ResMLP\n756, 6 bloques")
    d.box("o", 78, 15, 16, f"5 bobinas\n{k['output']}\nen un solo paso", "data")
    d.link("z", "j", via=[(18, 19), (18, 15)])
    d.link("x", "j", via=[(18, 11), (18, 15)])
    d.link("j", "g")
    d.link("g", "o")
    d.box("p", 85, 3, 25, "Pérdida física\nsobre las bobinas finales", "train")
    teacher = "Pérdida de parecido al profesor\n(la red de la ficha 7, ya entrenada)"
    d.box("t", 50, 3, 33, teacher, "train")
    d.link("o", "p", sides="bt", train=True, via=[(78, 8), (85, 8)])
    d.link("o", "t", sides="bt", train=True, via=[(78, 8), (50, 8)])
    d.save("c8_un_paso")


# ------------------------------------------------------------------------------------------------
# Group 2
# ------------------------------------------------------------------------------------------------
def transolver(s):
    k = s["transolver"]
    d = Diagram(25)
    d.box("m", 8.5, 18, 15, f"Plasma en malla\n{k['maps']}", "data")
    d.box("p", 27, 18, 14, f"Puntos\n{k['points']}")
    d.frame(37, 8, 83.5, 24.5, "× 5 capas")
    d.box("s", 46, 16, 15, "Agrupar\n1,024 → 32 grupos")
    d.box("a", 62, 16, 13, "Atención\nentre grupos")
    d.box("u", 76.5, 16, 12, "Devolver\na los puntos")
    d.box("q", 46, 3, 17, "5 consultas\n(una por bobina)")
    d.box("r", 70, 3, 18, "Lectura por atención\n+ lineal 320 → 46")
    d.box("o", 92, 3, 13, f"5 bobinas\n{k['output']}", "data")
    d.link("m", "p")
    d.link("p", "s", via=[(35.5, 18), (35.5, 16)])
    d.link("s", "a")
    d.link("a", "u")
    d.link("u", "r", sides="rt", via=[(87, 16), (87, 6.8), (70, 6.8)])
    d.link("q", "r")
    d.link("r", "o")
    d.save("c9_transolver")


def deeponet(s):
    k = s["deeponet"]
    d = Diagram(22)
    d.box("x", 8, 16, 13, f"Entrada\n{k['input']}", "data")
    d.box("b", 31, 16, 21, "Rama: ResMLP\n764, 6 bloques")
    d.box("w", 55, 16, 17, f"Pesos\n{k['weights']}", "data")
    d.box("t", 8, 4, 13, "Posición t\nen la bobina", "data")
    d.box("n", 31, 4, 21, "Tronco: MLP\n2→128→128→32")
    d.box("f", 55, 4, 17, f"32 curvas base\n{k['functions']}", "data")
    d.box("m", 75, 10, 14, f"Suma ponderada\n{k['curves']}", "fixed")
    d.box("o", 93, 10, 12, f"5 bobinas\n{k['output']}", "data")
    d.link("x", "b")
    d.link("b", "w")
    d.link("t", "n")
    d.link("n", "f")
    d.link("w", "m", sides="rt", via=[(75, 16)])
    d.link("f", "m", sides="rb", via=[(75, 4)])
    d.link("m", "o")
    d.text(86, 5.2, "a Fourier; las corrientes\nsalen de la rama")
    d.save("c10_deeponet")


def recurrent(s):
    k = s["recurrent"]
    d = Diagram(22)
    d.frame(17.5, 1, 84, 21.5, "4 vueltas, con los mismos pesos")
    d.box("x", 8, 12, 12, f"Entrada\n{k['input']}", "data")
    d.box("h", 28, 12, 14, f"Estado\n{k['state']}", "data")
    d.box("b", 51, 12, 18, "6 bloques residuales\n756 → 756", copies=3)
    d.box("y", 75, 12, 14, f"Respuesta\n{k['answer']}", "data")
    d.box("o", 93, 12, 11, f"5 bobinas\n{k['output']}", "data")
    d.link("x", "h")
    d.link("h", "b")
    d.link("b", "y", "lineal", at=(64.6, 13.6))
    d.link("y", "o")
    d.link("y", "h", sides="bb", via=[(75, 4.5), (28, 4.5)])
    d.text(51, 3, "la respuesta y el estado vuelven a entrar")
    d.save("c11_recurrente")


# ------------------------------------------------------------------------------------------------
# Group 3
# ------------------------------------------------------------------------------------------------
def cvae(s):
    k = s["cvae"]
    d = Diagram(22)
    d.box("c", 9, 17, 16, "Bobina DESC\n230 (+ entrada 85)", "train")
    d.box("e", 31, 17, 16, "Codificador\n512, 2 bloques", "train")
    d.box("m", 53, 17, 16, "Media y anchura\n32 + 32", "train")
    d.box("z", 53, 5, 16, f"Código z\n{k['latent']} (ruido al usarla)", "data")
    d.box("x", 9, 5, 14, f"Entrada\n{k['input']}", "data")
    d.box("g", 75, 5, 17, "Decodificador\nResMLP 768, 6 bloques")
    d.box("o", 94, 5, 11, f"5 bobinas\n{k['output']}", "data")
    d.link("c", "e", train=True)
    d.link("e", "m", train=True)
    d.link("m", "z", sides="bt", train=True)
    d.link("z", "g")
    d.link("x", "g", sides="rb", via=[(40, 5), (40, 0.4), (75, 0.4)])
    d.link("g", "o")
    d.save("c12_cvae")


def cgan(s):
    k = s["cgan"]
    d = Diagram(23.5)
    d.box("z", 8, 17, 13, f"Ruido\n{k['latent']}", "data")
    d.box("x", 8, 5, 13, f"Entrada\n{k['input']}", "data")
    d.box("g", 34, 11, 19, "Generador\nResMLP 768, 6 bloques")
    d.box("o", 59, 11, 14, f"5 bobinas\n{k['output']}", "data")
    d.box("r", 59, 19, 14, "Bobinas DESC\n230", "train")
    d.box("c", 86, 15, 23, "Crítico: ResMLP 512\n¿real o generada?", "train")
    d.link("z", "g", via=[(20, 17), (20, 11)])
    d.link("x", "g", via=[(20, 5), (20, 11)])
    d.link("g", "o")
    d.link("o", "c", train=True, via=[(70, 11), (70, 15)])
    d.link("r", "c", train=True, via=[(70, 19), (70, 15)])
    d.link("c", "g", sides="bb", train=True, via=[(86, 4), (34, 4)])
    d.text(60, 2.5, "aprende a engañar al crítico", color=KINDS["train"][0])
    d.save("c13_cgan")


def coupling_flow(s):
    k = s["coupling_flow"]
    d = Diagram(24)
    d.box("z", 7.5, 12, 12, f"Ruido\n{k['noise']}", "data")
    d.frame(17, 1, 84, 23.5, "× 12 capas (en cada una se intercambian las mitades)")
    d.box("a", 27, 16.5, 14, f"Mitad A\n{k['half']}", "data")
    d.box("b", 27, 6, 14, f"Mitad B\n{k['half']}", "data")
    d.box("m", 51, 16.5, 22, "MLP, con la entrada (85)\n200→596→596→230")
    d.box("t", 51, 6, 22, "Estirar y desplazar\nB·exp(s) + t", "fixed")
    d.box("j", 75, 11, 12, "Se juntan\n230", "fixed")
    d.box("o", 93, 11, 11, f"5 bobinas\n{k['output']}", "data")
    d.link("z", "a", via=[(16, 12), (16, 16.5)])
    d.link("z", "b", via=[(16, 12), (16, 6)])
    d.link("a", "m")
    d.link("m", "t", "s y t", sides="bt", at=(54, 11.2))
    d.link("b", "t")
    d.link("t", "j", sides="rb", via=[(75, 6)])
    d.link("a", "j", sides="tt", via=[(27, 20.3), (75, 20.3)])
    d.link("j", "o")
    d.save("c14_flujo_normalizante")


def graph(s):
    k = s["graph"]
    d = Diagram(25)
    d.box("p", 11, 19, 20, f"Nodos del plasma\n{k['plasma_nodes']}", "data")
    d.box("c", 11, 6, 20, f"Nodos bobina\n{k['coil_nodes']}", "data")
    d.frame(25, 0.8, 79, 24.5, "× 3 rondas")
    messages = "Mensajes (MLP 800→400)\nplasma ↔ bobina: 16 vecinos\nbobina ↔ bobina vecina"
    d.box("m", 38, 12.5, 22, messages)
    d.box("s", 56.5, 12.5, 10, "Sumar lo\nrecibido", "fixed")
    d.box("u", 70.5, 12.5, 14, "Actualizar nodo\nMLP 800→400")
    d.box("o", 92, 12.5, 13, f"5 bobinas\nlineal 400→46\n= {k['output']}", "data")
    d.link("p", "m", sides="rt", via=[(38, 19)])
    d.link("c", "m", sides="rb", via=[(38, 6)])
    d.link("m", "s")
    d.link("s", "u")
    d.link("u", "o")
    d.link("u", "m", sides="bb", via=[(70.5, 3.2), (38, 3.2)])
    d.save("c15_grafo")


def kan(s):
    k = s["kan"]
    d = Diagram(17)
    d.box("x", 8, 11, 12, f"Entrada\n{k['input']}", "data")
    for i, (x, t) in enumerate(((29, "85 → 713"), (52, "713 → 713"), (75, "713 → 230"))):
        d.box(f"k{i}", x, 11, 17, f"Capa KAN\n{t}")
    d.box("o", 93.5, 11, 11, f"5 bobinas\n{k['output']}", "data")
    for a, b in (("x", "k0"), ("k0", "k1"), ("k1", "k2"), ("k2", "o")):
        d.link(a, b)
    d.text(
        50,
        3.5,
        "Cada conexión es una curva aprendida, no un número (10 pesos: 8 de forma y 2 de escala)",
        size=6.8,
    )
    d.save("c16_kan")


def mamba(s):
    k = s["mamba"]
    d = Diagram(21)
    d.box("m", 9.5, 16, 17, "41 modos del plasma\n+ 5 bobinas", "data")
    d.box("q", 32, 16, 15, f"Fila ordenada\n{k['sequence']}")
    d.box("b", 56, 16, 21, "Bloque Mamba\nmemoria de 16 por canal", copies=4)
    d.text(56, 11.4, "× 11", size=6.5)
    d.box("h", 78, 16, 13, "Lineal\n320 → 46")
    d.box("o", 94, 16, 10, f"5 bobinas\n{k['output']}", "data")
    for a, b in (("m", "q"), ("q", "b"), ("b", "h"), ("h", "o")):
        d.link(a, b)
    inside = (
        "Dentro del bloque: se lee la fila en orden\nmemoria nueva = olvido × memoria + entrada; "
    )
    inside += "cada elemento decide cuánto se olvida y cuánto entra"
    d.box("i", 50, 4, 84, inside, "fixed")
    d.save("c17_mamba")


DRAWINGS = (
    common_io,
    building_blocks,
    res_mlp,
    fno,
    fno_biot_savart,
    modules,
    transformer,
    multi_hypothesis,
    flow_matching,
    one_step,
    transolver,
    deeponet,
    recurrent,
    cvae,
    cgan,
    coupling_flow,
    graph,
    kan,
    mamba,
)


def main() -> None:
    plotting.setup()
    batch = catalog.batch_of(1)
    reports = {name: catalog.run(name, batch) for name in catalog.ARCHITECTURES}
    numbers = {
        name: {
            "parameters": r.parameters,
            "training_only_parameters": r.training_only,
            "multiplications_per_instance": r.multiplications,
            "stages": r.stages,
        }
        for name, r in reports.items()
    }
    (FIG / "numbers_architectures.json").write_text(json.dumps(numbers, indent=1) + "\n")
    shapes = {name: sizes(r) for name, r in reports.items()}
    for draw in DRAWINGS:
        draw(shapes)
    for name, n in numbers.items():
        products = n["multiplications_per_instance"] / 1e6
        print(f"{name:18s} {n['parameters']:>10,} {products:>9,.1f} M")


if __name__ == "__main__":
    main()
