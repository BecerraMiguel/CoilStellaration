"""Phase 3 diagnostics E1-E6 (criteria: docs/reports/03_diagnosticos_criterios.md).

    uv run python scripts/fase3/diagnostics.py e1a e1b e2 e3 e5 e6 e4     # hours on a laptop CPU
    uv run python scripts/fase3/diagnostics.py summary                    # numbers and figures

Needs the Phase 2 checkpoints in ``outputs/`` (local only). Each experiment writes one ``.npz`` per
chunk of instances to ``outputs/fase3/`` and skips the chunks already there. ``summary`` writes
``docs/reports/figures/fase3/`` (PNG files and ``numbers_diagnostics.json``). Fixed shape, healthy
targets, own validation split (plus training rows in E3 and E6); the test split is never read.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import jax
import jax.flatten_util
import jax.numpy as jnp
import numpy as np
import pandas as pd

from coilgen.analysis import diagnostics as dg
from coilgen.data.config import REPO_ROOT
from coilgen.data.splits import boundary_hash
from coilgen.eval.fast import evaluate_many
from coilgen.eval.sets import EvalSet, load_eval_set
from coilgen.models.predictor import Predictor, decode, features
from coilgen.training.config import DataConfig
from coilgen.training.data import is_degenerate, load_rows

jax.config.update("jax_enable_x64", True)

NFP = 3
OUT = REPO_ROOT / "outputs" / "fase3"
_K1 = "outputs/kaggle/coilgen-recipe-final/out/{}/recipe_{}/{}"
_K2 = "outputs/kaggle/coilgen-recipe-final-2/out/{}/recipe_{}/{}"
SEEDS = {  # label: (checkpoint, val-full table)
    "faithful_0": (
        "outputs/colab/out/runs/long_even_none/seed0.npz",
        "outputs/eval/long_even_none/seed0_val-full",
    ),
    **{
        f"{name}_{s}": (
            k.format("runs", f"{run}_s{s}", f"seed{s}.npz"),
            k.format("eval", f"{run}_s{s}", f"seed{s}_val-full"),
        )
        for name, run, s, k in [
            ("faithful", "faithful", 1, _K1),
            ("faithful", "faithful", 2, _K1),
            ("ours", "d026_d027", 0, _K1),
            ("ours", "d026_d027", 1, _K1),
            ("ours", "d026_d027", 2, _K2),
        ]
    },
}
MAIN = "ours_1"


def log(message: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {message}", flush=True)


def healthy_validation() -> EvalSet:
    es = load_eval_set("val-full", "fixed_shape")
    return es.take(np.flatnonzero(~is_degenerate(es.targets)))


def predict(label: str, es: EvalSet) -> tuple[np.ndarray, np.ndarray]:
    p = Predictor.load(REPO_ROOT / SEEDS[label][0])
    with jax.enable_x64(False):
        c, i = p.predict(es.r_cos, es.z_sin, es.targets, es.nfp, es.n_coils)
    return np.asarray(c, float), np.asarray(i, float)


def known_results(label: str, es: EvalSet) -> pd.DataFrame:
    """Phase 2's official-grid results of one seed, in the order of ``es``."""
    df = pd.read_parquet(REPO_ROOT / SEEDS[label][1] / "instances.parquet")
    return df.set_index("requirements_id").loc[es.requirements_id].reset_index()


def chunks(name: str, n: int, size: int, work) -> None:
    """Run ``work(index array) -> dict of arrays`` over ``range(n)``, saving each chunk."""
    folder = OUT / name
    folder.mkdir(parents=True, exist_ok=True)
    t0, done = time.time(), 0
    for s in range(0, n, size):
        path = folder / f"{s:05d}.npz"
        if path.exists():
            continue
        idx = np.arange(s, min(s + size, n))
        out = work(idx)
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, **out)
        tmp.replace(path)
        done += len(idx)
        log(f"{name}: {s + len(idx)}/{n}, {(time.time() - t0) / done:.1f} s each")


def load(name: str) -> dict[str, np.ndarray]:
    files = sorted(p for p in (OUT / name).glob("*.npz") if ".tmp" not in p.name)
    parts = [dict(np.load(f)) for f in files]
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def stack(rows: list[dict]) -> dict[str, np.ndarray]:
    return {k: np.stack([np.asarray(r[k]) for r in rows]) for k in rows[0]}


# ------------------------------------------------------------------------------------------------
def e1a(n: int = 300) -> None:
    """Spectra of the predictions' and the references' field error."""
    es = healthy_validation().subset(n)
    c, cur = predict(MAIN, es)
    strict = known_results(MAIN, es)["strict"].to_numpy()
    reference = reference_coilsets(es)

    def work(idx):
        rows = []
        for i in idx:
            row = {"strict": strict[i], "target": es.targets[i], "id": es.requirements_id[i]}
            for who, (cc, ii) in {"model": (c, cur), "reference": reference}.items():
                f = dg.field_error_map(es.r_cos[i], es.z_sin[i], cc[i], ii[i], NFP, 64, 64, 128)
                f = np.asarray(f)
                row[f"{who}_energy"] = dg.mode_energy(f)
                row[f"{who}_rms"] = np.sqrt((f**2).mean())
                row[f"{who}_max"] = np.array(
                    [np.abs(f).max(), *(dg.max_without_modes(f, k) for k in range(1, 21))]
                )
            rows.append(row)
        return stack(rows)

    chunks("e1a", len(es), 50, work)


def reference_coilsets(es: EvalSet) -> tuple[np.ndarray, np.ndarray]:
    rows = load_rows(DataConfig(track="fixed_shape", rows="benchmark"), "val", 5)
    where = {r: k for k, r in enumerate(rows.requirements_id)}
    pos = [where[r] for r in es.requirements_id]
    return rows.coeffs[pos].astype(float), rows.currents[pos].astype(float)


def e1b(n: int = 60) -> None:
    """How diagonal the current-potential -> B.n operator is, at three distances."""
    es = healthy_validation()
    _, first = np.unique(es.boundary_id, return_index=True)
    es = es.take(np.sort(first)).subset(n)

    def work(idx):
        rows = []
        for i in idx:
            r, z = jnp.asarray(es.r_cos[i]), jnp.asarray(es.z_sin[i])
            a = float(dg.surface.minor_radius(r, z, NFP))
            row = {"target_distance": es.targets[i, 1]}
            for name, d in {"d05": 0.5, "d10": 1.0, "dtarget": es.targets[i, 1]}.items():
                m, energy, ok = dg.current_potential_operator(r, z, NFP, d * a)
                m, energy = np.asarray(m), np.asarray(energy)
                row[f"{name}_diagonal"] = (np.diag(m) ** 2).sum() / energy.sum()
                row[f"{name}_diagonal_by_mode"] = (np.diag(m) ** 2) / energy
                row[f"{name}_singular"] = np.linalg.svd(m, compute_uv=False)
                row[f"{name}_regular"] = bool(ok)
            rows.append(row)
        return stack(rows)

    chunks("e1b", len(es), 10, work)


# ------------------------------------------------------------------------------------------------
def unknowns(c: np.ndarray, cur: np.ndarray) -> tuple[jax.Array, float]:
    i0 = float(np.abs(cur).mean()) * np.sign(cur.sum())
    return jnp.concatenate([jnp.asarray(c).ravel(), jnp.asarray(cur) / i0]), i0


def e2(n: int = 60) -> None:
    """Directions of the field and of the geometry at the model's predictions."""
    es = healthy_validation().subset(n)
    c, cur = predict(MAIN, es)
    gradients = jax.jit(
        jax.value_and_grad(
            lambda v, p, j: dg.soft_geometry_metrics(v.reshape(5, 3, 15), p, NFP)[j]
        ),
        static_argnums=2,
    )
    jacobian = jax.jit(dg.field_jacobian, static_argnums=3)
    field = jax.jit(dg.field_residual, static_argnums=3)

    def work(idx):
        rows = []
        for i in idx:
            p = dg.make_problem(es.r_cos[i], es.z_sin[i], jnp.asarray(es.targets[i]), NFP)
            u, i0 = unknowns(c[i], cur[i])
            f, jac = jacobian(u, p, i0, NFP)
            jac = np.asarray(jac)[:, :225]
            s = np.linalg.svd(jac, compute_uv=False)
            before = float(jnp.abs(f).max())
            row = {"singular": s, "eps_over_target": before}
            grads = []
            for j, sign in enumerate((1, 1, -1)):  # raise distances, lower curvature
                value, g = gradients(u[:225], p, j)
                g = sign * np.asarray(g)
                grads.append(g / np.linalg.norm(g))
                for cut in (0.1, 0.01, 0.001):
                    basis, rank = dg.null_space(jac, cut)
                    row[f"rank_{cut}"] = rank
                    inside = basis @ (basis.T @ g)
                    row[f"kept_{cut}_{j}"] = np.linalg.norm(inside) / np.linalg.norm(g)
                    for name, d in {"free": g, f"null_{cut}": inside}.items():
                        step = d * 0.05 * float(value) / (d @ g)
                        new = field(u.at[:225].add(step), p, i0, NFP)
                        row[f"eps_{name}_{j}"] = float(jnp.abs(new).max()) / before
                        row[f"step_{name}_{j}"] = np.linalg.norm(step)
            row["geometry_cosines"] = np.array(grads) @ np.array(grads).T
            rows.append(row)
        return stack(rows)

    chunks("e2", len(es), 10, work)


# ------------------------------------------------------------------------------------------------
def e3(n_batches: int = 20, batch: int = 96) -> None:
    """Angles between the gradients of the recipe's four penalties (its weights and sampling)."""
    from coilgen.models import networks
    from coilgen.training.losses import Offsets, penalties

    jax.config.update("jax_enable_x64", False)
    predictor = Predictor.load(REPO_ROOT / SEEDS[MAIN][0])
    rows = load_rows(DataConfig(track="fixed_shape", rows="benchmark"), "train", 5)
    rows = rows.take(np.flatnonzero(~is_degenerate(rows.target)))
    off = jnp.array([1e-6, 1e-6, 1e6, 1e9])  # targets that switch a penalty off
    mu = 300.0

    def parts(out, r_cos, z_sin, target, u):
        """The four weighted penalties of one row: field, d_CC, d_CP, curvature."""

        def call(keep):
            t = jnp.where(jnp.arange(4) == keep, target, off)
            return penalties(r_cos, z_sin, t, *out, NFP, Offsets(*u), signed=True)

        field = call(3)[0]
        return jnp.stack([field, *(mu * call(j)[1] for j in range(3))])

    def outputs(params, r_cos, z_sin, target):
        nfp = jnp.zeros(len(target), jnp.int32)
        x = features(predictor.transform, predictor.config, r_cos, z_sin, target, nfp, nfp)
        return decode(predictor.transform, *networks.apply(params, predictor.config, x), r_cos)

    params = jax.tree.map(jnp.asarray, predictor.params)

    @jax.jit
    def gradients(r_cos, z_sin, target, u):
        out, pull = jax.vjp(lambda p: outputs(p, r_cos, z_sin, target), params)

        def one_row(args):
            o, *rest = args
            value, back = jax.vjp(lambda v: parts(v, *rest, u), o)
            return value, jax.lax.map(lambda e: back(e)[0], jnp.eye(4, dtype=value.dtype))

        # a few rows at a time: the field's residuals of a whole batch do not fit in memory
        values, g = jax.lax.map(one_row, (out, r_cos, z_sin, target), batch_size=8)
        weight = 1 / (1 + values.sum(1)) / len(target)  # derivative of mean(log1p(total))
        g = jax.tree.map(lambda x: x * weight.reshape(-1, *[1] * (x.ndim - 1)), g)
        g_par = [
            jax.flatten_util.ravel_pytree(pull(jax.tree.map(lambda x, j=j: x[:, j], g))[0])[0]
            for j in range(4)
        ]
        rows_out = jnp.concatenate([g[0].reshape(len(target), 4, -1), g[1]], -1)
        return values, rows_out.transpose(1, 0, 2), g_par

    def work(idx):
        out = []
        for k in idx:
            rng = np.random.default_rng(k)
            i = rng.integers(0, len(rows), batch)
            b = rows.boundary[i]
            u = jnp.asarray(rng.uniform(size=3), jnp.float32)
            values, g_rows, g_par = gradients(rows.r_cos[b], rows.z_sin[b], rows.target[i], u)
            g = np.stack([np.asarray(x, float) for x in g_par])
            size = np.linalg.norm(g, axis=1)
            unit = g / np.maximum(size, 1e-300)[:, None]
            total = g.sum(0)
            fixed = dg.pcgrad(g)
            o = np.asarray(g_rows, float)  # [4, batch, 230]
            o = o / np.maximum(np.linalg.norm(o, axis=-1, keepdims=True), 1e-300)
            out.append(
                {
                    "values": np.asarray(values),
                    "norms": size,
                    "cosines": unit @ unit.T,
                    "pcgrad_change": np.linalg.norm(fixed - total) / np.linalg.norm(total),
                    "row_cosines": np.einsum("abk,cbk->bac", o, o),
                    "field_direction": unit[0].astype(np.float32),
                    "total_direction": (total / np.linalg.norm(total)).astype(np.float32),
                }
            )
        return stack(out)

    try:
        chunks("e3", n_batches, 4, work)
    finally:
        jax.config.update("jax_enable_x64", True)


# ------------------------------------------------------------------------------------------------
def official(es: EvalSet, idx, c, cur) -> np.ndarray:
    got = evaluate_many(es.r_cos[idx], es.z_sin[idx], c, cur, es.nfp[idx], es.n_coils[idx])
    return got["metrics"]


def e4(n: int | None = None) -> None:
    """Coefficients averaged over seeds, official grid (single seeds: Phase 2 tables)."""
    es = healthy_validation()
    es = es if n is None else es.subset(n)
    pred = {k: predict(k, es) for k in SEEDS}

    def average(labels):
        c = np.mean([pred[k][0] for k in labels], 0)
        relative = [pred[k][1] / pred[k][1].mean(1, keepdims=True) for k in labels]
        return c, np.mean(relative, 0) * pred[labels[0]][1].mean(1, keepdims=True)

    sets = {
        "average_6": list(SEEDS),
        "average_ours": [k for k in SEEDS if k.startswith("ours")],
    }
    order = np.argsort([boundary_hash(r, "coilgen-e4") for r in es.requirements_id])

    def work(idx):
        i = order[idx]
        out = {"id": es.requirements_id[i].astype(str)}
        for name, labels in sets.items():
            c, cur = average(labels)
            out[name] = official(es, i, c[i], cur[i])
        return out

    chunks("e4", len(es), 50, work)


# ------------------------------------------------------------------------------------------------
def e5(n: int = 40) -> None:
    """Ideal correctors from failed predictions."""
    es = healthy_validation()
    es = es.take(np.flatnonzero(~known_results(MAIN, es)["strict"].to_numpy())).subset(n)
    c, cur = predict(MAIN, es)
    rounds = 4

    def work(idx):
        rows = []
        for i in idx:
            p = dg.make_problem(es.r_cos[i], es.z_sin[i], jnp.asarray(es.targets[i]), NFP)
            u, i0 = unknowns(c[i], cur[i])
            row = {"id": es.requirements_id[i], "target": es.targets[i]}
            states = [np.asarray(u)]
            for mode in ("joint", "free", "null"):
                t0 = time.time()
                trail = dg.correct(u, p, i0, NFP, mode, rounds)
                row[f"{mode}_rounds"] = len(trail)
                row[f"{mode}_seconds"] = time.time() - t0
                states += trail + trail[-1:] * (rounds - len(trail))
            coeffs = np.stack([np.asarray(dg.split(s)[0]) for s in states])
            currents = np.stack([np.asarray(dg.split(s)[1]) * i0 for s in states])
            _, first, back = np.unique(coeffs, axis=0, return_index=True, return_inverse=True)
            got = official(es, np.full(len(first), i), coeffs[first], currents[first])
            got = got[back.ravel()]
            row["start"] = got[0]
            moved = dg.rms_displacement(coeffs, c[i])
            for j, mode in enumerate(("joint", "free", "null")):
                s = slice(1 + j * rounds, 1 + (j + 1) * rounds)
                row[f"{mode}_metrics"], row[f"{mode}_moved"] = got[s], moved[s]
            rows.append(row)
        return stack(rows)

    chunks("e5", len(es), 2, work)


def e6(n: int = 600) -> None:
    """The same model on healthy training rows, official grid."""
    rows = load_rows(DataConfig(track="fixed_shape", rows="benchmark"), "train", 5)
    rows = rows.take(np.flatnonzero(~is_degenerate(rows.target)))
    u = [boundary_hash(r, "coilgen-subset") for r in rows.requirements_id]
    rows = rows.take(np.sort(np.argsort(u)[:n]))
    b = rows.boundary
    p = Predictor.load(REPO_ROOT / SEEDS[MAIN][0])
    args = rows.r_cos[b], rows.z_sin[b]
    with jax.enable_x64(False):
        c, cur = p.predict(*args, rows.target, rows.nfp, rows.n_coils)

    def work(idx):
        i = idx
        got = evaluate_many(args[0][i], args[1][i], c[i], cur[i], rows.nfp[i], rows.n_coils[i])
        return {
            "id": rows.requirements_id[i].astype(str),
            "boundary": b[i],
            "stratum": rows.stratum[i],
            "target": rows.target[i],
            "metrics": got["metrics"],
        }

    chunks("e6", len(rows), 50, work)


def e7(n: int = 400) -> None:
    """The same model on blended boundaries, the recipe's unlabelled half of the batch (added after
    the cold review): fresh inputs drawn from the training distribution."""
    rows = load_rows(DataConfig(track="fixed_shape", rows="benchmark"), "train", 5)
    flat = np.concatenate([rows.r_cos.reshape(-1, 45), rows.z_sin.reshape(-1, 45)], 1)
    centre = flat.mean(0)  # as in training.physics
    healthy = np.flatnonzero(~is_degenerate(rows.target))
    rng = np.random.default_rng(7)
    i, j = rng.choice(healthy, n, replace=False), rng.integers(0, len(flat), n)
    w = 0.6 * rng.random((n, 1))
    first = flat[rows.boundary[i]]
    x = centre + np.sqrt(1 - w * w) * (first - centre) + w * (flat[j] - centre)
    r_cos, z_sin = x[:, :45].reshape(-1, 5, 9), x[:, 45:].reshape(-1, 5, 9)
    p = Predictor.load(REPO_ROOT / SEEDS[MAIN][0])
    with jax.enable_x64(False):
        c, cur = p.predict(r_cos, z_sin, rows.target[i], rows.nfp[i], rows.n_coils[i])

    def work(k):
        got = evaluate_many(r_cos[k], z_sin[k], c[k], cur[k], rows.nfp[i[k]], rows.n_coils[i[k]])
        return {
            "x": x[k],
            "weight": w[k, 0],
            "opposite": (first[k, 58] > 0) != (flat[j[k], 58] > 0),
            "boundary": rows.boundary[i[k]],
            "stratum": rows.stratum[i[k]],
            "target": rows.target[i[k]],
            "metrics": got["metrics"],
        }

    chunks("e7", n, 50, work)


EXPERIMENTS = {"e1a": e1a, "e1b": e1b, "e2": e2, "e3": e3, "e4": e4, "e5": e5, "e6": e6, "e7": e7}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("what", nargs="+", choices=[*EXPERIMENTS, "summary"])
    ap.add_argument(
        "--n", type=int, help="instances; do not mix values of --n in one output folder"
    )
    args = ap.parse_args()
    for name in args.what:
        if name == "summary":
            sys.path.insert(0, str(Path(__file__).parent))
            from diagnostics_summary import summary

            summary()
            continue
        log(f"{name} starts")
        EXPERIMENTS[name](*([args.n] if args.n else []))
        log(f"{name} done")
        jax.clear_caches()
    return 0


if __name__ == "__main__":
    sys.exit(main())
