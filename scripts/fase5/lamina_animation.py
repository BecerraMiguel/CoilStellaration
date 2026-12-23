"""Build the animation of LAMINA from the traces of the pilot's networks.

Takes one validation plasma per machine from ``physics_lamina_*_trace.npz`` (every curve, map and
weight in the page is what the two networks computed on it), adds the exact field maps and scores,
and fills ``lamina_animation_template.html``. Output: ``docs/reports/03d_lamina_animacion.html``.

    JAX_PLATFORMS=cpu uv run python scripts/fase5/lamina_animation.py [--traces DIR]
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from coilgen.analysis import diagnostics as dg
from coilgen.data.config import REPO_ROOT
from coilgen.eval.fast import evaluate_many
from coilgen.models import catalog_variable as cv
from coilgen.models import lamina
from coilgen.physics.metrics import OFFICIAL_GRID, EvalGrid
from coilgen.physics.score import score, violations

OUT = REPO_ROOT / "outputs" / "fase5" / "lamina"
HERE = Path(__file__).resolve().parent
PAGE = REPO_ROOT / "docs" / "reports" / "03d_lamina_animacion.html"
MACHINES = ("3_5", "5_4", "2_8")
NETS = {"P": "lamina_pure", "F": "lamina_physics"}
THETA, ZETA = 32, 48
COARSE = EvalGrid(coil=161, surf_theta=33, surf_phi=65, plasma_theta=65, plasma_phi=33)


def pack(x: np.ndarray, width: int = 1) -> dict:
    """An array as base64 integers of ``width`` bytes and their scale."""
    x = np.asarray(x, float)
    top = np.abs(x).max() or 1.0
    scale = top / (2 ** (8 * width - 1) - 1)
    data = np.round(x / scale).astype("<i2" if width == 2 else np.int8).tobytes()
    return {"s": float(f"{scale:.5g}"), "w": width, "d": base64.b64encode(data).decode()}


def believed_field(guess: np.ndarray, nc: int) -> np.ndarray:
    """The map of B.n over its limit that the three guessed channels stand for, on 32 x 48."""
    keep = np.r_[0:9, -8:0]
    waves = np.zeros((32, 48, 3), complex)
    waves[:, keep] = np.fft.fft(guess[..., :3], axis=1)[:, keep] * 48 / 32
    fine = np.fft.ifft(waves, axis=1).real
    zeta = 2 * np.pi * np.arange(48) / 48
    sine, smooth, cosine = np.moveaxis(fine, -1, 0)
    ripple = np.fft.fft(cosine * np.cos(2 * nc * zeta) + sine * np.sin(2 * nc * zeta), axis=1)
    ripple[:, np.abs(np.fft.fftfreq(48, 1 / 48)) <= 8] = 0  # already in the smooth part
    return np.sinh(smooth + np.fft.ifft(ripple, axis=1).real)


def alike(x: np.ndarray, y: np.ndarray) -> float:
    return float(np.corrcoef(np.ravel(x), np.ravel(y))[0, 1])


def measure(z, tag: str, nfp: int, nc: int, which: str, keep: slice, grid: EvalGrid):
    """Metrics over their targets, violations and S of the traced coils of rows ``keep``."""
    z = {k: z[tag + k][keep] for k in ("r_cos", "z_sin", "target", "currents", which)}
    n = len(z["target"])
    coils = [np.pad(z[which], ((0, 0), (0, 8 - nc), (0, 0), (0, 0))).astype(float)]
    coils.append(np.pad(z["currents"], ((0, 0), (0, 8 - nc))) * 1e6)
    shape = np.full(n, nfp), np.full(n, nc)
    m = evaluate_many(z["r_cos"], z["z_sin"], *coils, *shape, grid)["metrics"]
    v = np.asarray(violations(m, z["target"]))
    return m / z["target"], v, np.asarray(score(v))


def network(z, tag: str, i: int, nfp: int, nc: int, plasma: lamina.Plasma, results) -> dict:
    a, target = float(plasma.a[0]), z[tag + "target"][i]
    before, after = results
    moves = z[tag + "moves"][i]
    waves = np.concatenate(
        [
            np.asarray(lamina.analyse(jnp.asarray(moves[..., :1]), lamina.SHEET_COS)),
            np.asarray(lamina.analyse(jnp.asarray(moves[..., 1:]), lamina.SHEET_SIN)),
        ],
        -1,
    )
    parts = waves * z[tag + "weight"][i].T[..., None] * a
    error = z[tag + "last"][i] - z[tag + "first"][i] - parts.sum(0)
    assert np.abs(error).max() < 1e-4, "the four parts must add up to the correction"
    size = np.sqrt((parts**2).sum(-1))
    largest = np.linalg.norm(
        np.concatenate(
            [
                np.asarray(lamina.synthesise(jnp.asarray(parts[..., :1]), lamina.SHEET_COS)),
                np.asarray(lamina.synthesise(jnp.asarray(parts[..., 1:]), lamina.SHEET_SIN)),
            ],
            -1,
        ),
        axis=-1,
    ).max((1, 2))
    r_cos, z_sin = (np.asarray(x[0], float) for x in (plasma.batch.r_cos, plasma.batch.z_sin))
    current = z[tag + "currents"][i].astype(float)
    exact = {
        k: np.asarray(
            dg.field_error_map(
                r_cos, z_sin, z[tag + k][i].astype(float), current, nfp, THETA, ZETA, 128
            )
        )
        / target[3]
        for k in ("before", "after")
    }
    guess, truth = z[tag + "guess"][i], z[tag + "exact_first"][i]
    believed = believed_field(guess, nc)
    base = lamina.base_sheet(plasma)
    trunk = z[tag + "trunk"][i][..., :4]
    trunk = trunk / np.abs(trunk).max((0, 1))
    return {
        "base": pack(np.concatenate([base.even[0], base.odd[0]], -1), 2),
        "first": pack(z[tag + "first"][i], 2),
        "parts": pack(parts, 2),
        "gain": np.clip(0.45 * a / np.maximum(largest, 1e-9), 1, 60).round(1).tolist(),
        "trunk": pack(np.moveaxis(trunk, -1, 0)),
        "believed": pack(np.clip(believed, -4, 4)),
        "errors": pack(np.clip(np.moveaxis(guess[..., 3:], -1, 0), -1.5, 1.5)),
        "before": pack(np.clip(exact["before"], -4, 4)),
        "after": pack(np.clip(exact["after"], -4, 4)),
        "waves": pack(size / a),
        "share": (size.sum(1) / max(size.sum(), 1e-12)).round(3).tolist(),
        "corr": [
            alike(believed, exact["before"]),
            *(alike(guess[..., q], truth[..., q]) for q in (3, 5, 4)),
        ],
        "m0": before[0][0].round(3).tolist(),
        "m1": after[0][0].round(3).tolist(),
        "v0": before[1][0].round(5).tolist(),
        "v1": after[1][0].round(5).tolist(),
        "s0": round(float(before[2][0]), 3),
        "s1": round(float(after[2][0]), 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", type=Path, default=OUT / "pilot")
    parser.add_argument("--output", type=Path, default=PAGE)
    args = parser.parse_args()
    traces = {k: args.traces / f"physics_{name}_0_trace.npz" for k, name in NETS.items()}
    traces = {k: np.load(p) for k, p in traces.items()}
    examples = []
    for machine in MACHINES:
        nfp, nc = map(int, machine.split("_"))
        tag = machine + "/"
        rows = [z[tag + "row"] for z in traces.values()]
        assert (rows[0] == rows[1]).all()
        # a typical plasma, not the best one: the median of the final score of both networks
        every = slice(None)
        final = sum(measure(z, tag, nfp, nc, "after", every, COARSE)[2] for z in traces.values())
        i = int(np.argsort(final)[len(final) // 2])
        one = slice(i, i + 1)
        results = {
            k: [measure(z, tag, nfp, nc, w, one, OFFICIAL_GRID) for w in ("before", "after")]
            for k, z in traces.items()
        }
        z = traces["P"]
        fields = (jnp.asarray(z[tag + k][i : i + 1]) for k in ("r_cos", "z_sin", "target"))
        plasma = lamina.prepare(cv.Batch(*fields, np.array([nfp]), np.array([nc])))
        maps = z[tag + "maps"][i][..., [1, 6, 7, 2]]
        maps[..., 3] -= maps[..., 3].mean()
        maps = maps / np.abs(maps).max((0, 1))
        example = {"nfp": nfp, "nc": nc, "a": float(plasma.a[0]), "row": int(rows[0][i])}
        example["target"] = z[tag + "target"][i].round(5).tolist()
        example |= {
            "r_cos": pack(plasma.batch.r_cos[0], 2),
            "z_sin": pack(plasma.batch.z_sin[0], 2),
            "maps": pack(np.moveaxis(maps, -1, 0)),
        }
        for k, trace in traces.items():
            example[k] = network(trace, tag, i, nfp, nc, plasma, results[k])
            print(
                machine,
                k,
                "S",
                example[k]["s0"],
                "->",
                example[k]["s1"],
                "corr",
                example[k]["corr"],
            )
        examples.append(example)
    base = json.loads((OUT / "base.json").read_text())
    pilot = json.loads((args.traces / "physics_lamina_pure_0.json").read_text())
    steps = pilot["fit"]["steps"], pilot["physics"]["steps"]
    thousands = [f"{n:,}".replace(",", ".") if n >= 10000 else str(n) for n in steps]
    data = {
        "modes": np.stack([lamina.SHEET_M, lamina.SHEET_N], 1).tolist(),
        "examples": examples,
        "base": {
            "offset": f"{base['offset_2.0']:.2f}",
            "circle": f"{base['circle']:.2f}",
            "mean": f"{base['mean_coil']:.2f}",
        },
        "origin": "Todo lo que se mueve son datos reales: plasmas de validación que las redes no "
        "vieron al entrenar, y lo que calculó cada una por dentro. Son redes de un piloto corto "
        f"({thousands[0]} pasos de imitación y {thousands[1]} con física, una sola semilla), no "
        "modelos terminados. De cada máquina se enseña un caso típico, no el mejor.",
    }
    text = (HERE / "lamina_animation_template.html").read_text()
    mark = "/*DATA*/null"
    assert text.count(mark) == 1
    page = text.replace(mark, json.dumps(data, separators=(",", ":"), ensure_ascii=False))
    args.output.write_text(page)
    print(args.output, f"{len(page) / 1024:.0f} KB")


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    main()
