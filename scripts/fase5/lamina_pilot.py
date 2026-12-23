"""Short pilot of LAMINA on one GPU: does it train, does it transfer, do its parts do their job?

It is NOT the Phase 5 comparison (one seed, a few thousand steps, a coarse validation grid) and it
selects nothing. Two experiments, with the same data, steps, optimiser and size (~7.4 M) for every
network:

- ``transfer``: imitation of the reference coils on every N_FP, without any machine of N_C = 6.
  Then the networks are asked for the 6 coils they never saw, on plasmas they never saw.
- ``physics``: five machines that cover every N_FP and N_C. Imitation first, then the physics loss
  of the common recipe (``training.losses.penalties``, signed d_CP, random coil origin).

    python scripts/fase5/lamina_pilot.py transfer resmlp --out OUT --used DIR
    python scripts/fase5/lamina_pilot.py physics lamina_physics --out OUT --used DIR

``DIR`` holds ``used_train.npy`` and ``used_val.npy``: the rows of each split that pass the checks
of D-039 and D-040 (written by ``lamina_evidence.py data``).
"""

from __future__ import annotations

import argparse
import json
import time
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from coilgen.models import catalog_variable as cv
from coilgen.models import lamina
from coilgen.physics.metrics import OFFICIAL_GRID, EvalGrid
from coilgen.physics.score import score, strict, violations
from coilgen.training.config import DataConfig
from coilgen.training.data import load_rows
from coilgen.training.losses import Offsets, penalties

NETWORKS = ("resmlp", "percoil", "lamina_pure", "lamina_physics")
HELD_OUT = 6
MACHINES = ((5, 4), (3, 5), (4, 6), (2, 7), (2, 8))
K = np.abs(np.arange(15) - 7)
WEIGHT = np.where(K == 0, 1.0, 0.5).astype(np.float32)
MU, THETA, MARGINS, ANCHOR = 300.0, 0.85, (1.04, 1.03, 0.985), 0.02  # the common recipe's
GRID = EvalGrid(coil=161, surf_theta=33, surf_phi=65, plasma_theta=65, plasma_phi=33)
"""The recipe's own validation grid; official numbers need the evaluator's."""


# ------------------------------------------------------------------------------------------------
class Data:
    """Rows of one split; labels with t starting on the outer side of each coil and relative
    currents, the same for every network."""

    def __init__(self, split: str, used: Path):
        rows = load_rows(DataConfig(track="variable_shape", rows="benchmark"), split, 8)
        rows = rows.take(np.flatnonzero(np.load(used / f"used_{split}.npy")))
        self.nfp, self.nc, self.plasma = rows.nfp, rows.n_coils, rows.boundary
        self.target, self.stratum = rows.target, rows.stratum
        self.r_cos, self.z_sin = rows.r_cos, rows.z_sin
        real = np.arange(8) < rows.n_coils[:, None]
        phi = (np.arange(8) + 0.5) * np.pi / (rows.n_coils * rows.nfp)[:, None]
        c, s = np.cos(phi)[..., None], np.sin(phi)[..., None]
        x, y, z = np.moveaxis(rows.coeffs, 2, 0)
        q = np.stack([c * x + s * y, c * y - s * x, z], 2) * real[..., None, None]
        q[q[:, :, 0, 8].sum(1) < 0] *= (-1.0) ** K
        self.coils = q.astype(np.float32)
        i = rows.currents * real
        self.currents = (i / (i.sum(1, keepdims=True) / rows.n_coils[:, None])).astype(np.float32)

    def batch(self, i: np.ndarray):
        b = self.plasma[i]
        fields = self.r_cos[b], self.z_sin[b], self.target[i]
        shape = self.nfp[i].astype(np.int32), self.nc[i].astype(np.int32)
        return cv.Batch(*fields, *shape), self.coils[i], self.currents[i]


def turn(c: jax.Array, b: cv.Batch, back: bool = False) -> jax.Array:
    """Local frame to xyz (or back) of ``[B, 8, 3, 15]``."""
    phi = (jnp.pi * cv.slot_position(b)[..., 0] / b.nfp[:, None])[..., None]
    cos, sin = jnp.cos(phi), jnp.sin(phi) * (-1 if back else 1)
    x, y, z = jnp.moveaxis(c, 2, 0)
    return jnp.stack([x * cos - y * sin, x * sin + y * cos, z], 2)


def fixed(b: cv.Batch, machine) -> cv.Batch:
    """The batch with its (N_FP, N_C) as constants, which the physics needs inside ``jit``."""
    if machine is None:
        return b
    n = len(b.target)
    return b._replace(nfp=np.full(n, machine[0]), n_coils=np.full(n, machine[1]))


def slot_statistics(data: Data, rows: np.ndarray):
    """Mean and deviation of every coefficient by (N_FP, N_C, slot), for the dense controls. A
    machine without rows borrows the nearest N_C, slot by slot (nearest place)."""
    mean, std = np.zeros((6, 9, 8, 3, 15), np.float32), np.ones((6, 9, 8, 3, 15), np.float32)
    seen = {}
    for f in range(2, 6):
        for c in range(4, 9):
            i = rows[(data.nfp[rows] == f) & (data.nc[rows] == c)]
            if len(i):
                seen[f, c] = data.coils[i].mean(0), data.coils[i].std(0) + 1e-3
    for f in range(2, 6):
        for c in range(4, 9):
            near = min((k for g, k in seen if g == f), key=lambda k: (abs(k - c), k))
            slot = np.round((np.arange(8) + 0.5) / c * near - 0.5).astype(int).clip(0, near - 1)
            mean[f, c], std[f, c] = (x[slot] for x in seen[f, near])
    return jnp.asarray(mean), jnp.asarray(std)


# ------------------------------------------------------------------------------------------------
class Model:
    """One network behind a common face: batch in, coils in the local frame (metres) out."""

    def __init__(self, name: str, data: Data, rows: np.ndarray, seed: int):
        self.name = name
        some = np.random.default_rng(0).choice(rows, 8192)
        x = np.asarray(cv.vector_input(lamina.prepare(data.batch(some)[0]).batch))
        self.stats = x.mean(0), np.where(x.std(0) > 1e-6, x.std(0), 1.0)
        self.mean, self.std = slot_statistics(data, rows)
        net = lamina.Net(rng=np.random.default_rng(seed), mean=self.stats[0], std=self.stats[1])
        first = np.flatnonzero((data.nfp == 3) & (data.nc == 5))[:2]
        self.run(net, data.batch(first)[0])
        self.params = net.params

    def run(self, net, b):
        if self.name.startswith("lamina"):
            x = lamina.forward(net, b, self.name)
            c, i = lamina.read_coils(x.last, x.plasma.batch)
            return turn(c, b, back=True), i, x
        x = (cv.vector_input(lamina.prepare(b).batch) - self.stats[0]) / self.stats[1]
        if self.name == "percoil":
            slot = jnp.broadcast_to(jnp.eye(8), (len(x), 8, 8))
            x = jnp.concatenate([jnp.repeat(x[:, None], 8, 1), slot, cv.slot_position(b)], -1)
            y = net.res_mlp("net", x, 768, 6, 46)
        else:
            y = net.res_mlp("net", x, 768, 6, 368).reshape(-1, 8, 46)
        mask = cv.slot_mask(b)
        at = b.nfp, b.n_coils
        c = self.mean[at] + self.std[at] * y[..., :45].reshape(-1, 8, 3, 15)
        return c * mask[..., None, None], (1 + 0.1 * y[..., 45]) * mask, None

    def __call__(self, params, b, trace=None):
        net = lamina.Net(params=params, mean=self.stats[0], std=self.stats[1], trace=trace)
        return self.run(net, b)


def imitation(c, i, labels, b) -> jax.Array:
    """Mean square distance between matched points of the curves, in minor radii, per coil."""
    ref_c, ref_i = labels
    a2 = lamina.prepare(b).a[:, None] ** 2
    error = ((c - ref_c) ** 2 * WEIGHT).sum((2, 3)) / a2 + 0.1 * (i - ref_i) ** 2
    return (error * cv.slot_mask(b)).sum(1) / b.n_coils


def sense_loss(x: lamina.Pass) -> jax.Array:
    """The pure twin's guessed maps against the exact ones of the same first sheet."""
    exact = jax.lax.stop_gradient(lamina.exact_errors(x.first, x.plasma))
    pairs = zip(jax.tree.leaves(x.errors), jax.tree.leaves(exact), strict=True)
    return sum(((g - e) ** 2).mean((1, 2, 3)) for g, e in pairs)


def objective(model: Model, stage: str, machine, params, b, labels, u):
    b = fixed(b, machine)
    c, i, x = model(params, b)
    error = imitation(c, i, labels, b)
    loss, info = error.mean(), {"distance": jnp.sqrt(error).mean()}
    if stage == "physics":
        nfp, nc = machine

        def one(rc, zs, t, c, i):
            offsets = Offsets(u[0], u[1], u[2])
            args = rc, zs, t, c[:nc], i[:nc], nfp, offsets, THETA, MARGINS
            return penalties(*args, signed=True)[:2]

        field, geometry = jax.vmap(one)(b.r_cos, b.z_sin, b.target, turn(c, b), i)
        loss = jnp.log1p(field + MU * geometry + ANCHOR * error).mean()
        info |= {"field": jnp.median(field), "geometry": jnp.median(geometry)}
    if model.name == "lamina_pure" and machine is not None:
        extra = sense_loss(x).mean()
        loss, info = loss + 0.1 * extra, info | {"sense": extra}
    return loss, info


def train(model: Model, data: Data, rows, stage: str, steps: int, batch: int, peak: float, args):
    """Adam with a short warm-up and a cosine; returns the averaged weights (last ~200 steps)."""
    schedule = optax.warmup_cosine_decay_schedule(peak / 25, peak, steps // 20, steps, peak / 100)
    # the rate is an argument of the step, so a compiled step serves any schedule and seed
    tx = optax.chain(optax.clip_by_global_norm(1.0), optax.scale_by_adam())
    one_machine = args.experiment == "physics"
    parts = 4 if model.name.startswith("lamina") and batch == 256 else 1
    pools = (
        {m: rows[(data.nfp[rows] == m[0]) & (data.nc[rows] == m[1])] for m in MACHINES}
        if one_machine
        else {None: rows}
    )

    @partial(jax.jit, static_argnums=0)
    def step(machine, params, opt, average, b, labels, u, rate):
        f = partial(objective, model, stage, machine)

        def part(x):
            (_, info), g = jax.value_and_grad(f, has_aux=True)(params, *x, u)
            return info, g

        def split(x):
            return x.reshape(parts, -1, *x.shape[1:])

        if parts == 1:
            info, g = part((b, labels))
        else:  # the mean over equal parts is the gradient of the whole batch, in less memory
            each = jax.lax.map(part, jax.tree.map(split, (b, labels)))
            info, g = jax.tree.map(lambda x: x.mean(0), each)
        good = jnp.isfinite(optax.global_norm(g))
        g = jax.tree.map(lambda x: jnp.where(good, x, 0.0), g)
        updates, opt = tx.update(g, opt, params)
        params = jax.tree.map(lambda p, d: p - rate * d, params, updates)
        average = jax.tree.map(lambda a, p: a + 0.005 * (p - a), average, params)
        return params, opt, average, info | {"skipped": 1.0 - good}

    rng, params = np.random.default_rng(args.seed), model.params
    opt, average, seen, t0 = tx.init(params), params, [], time.time()
    skipped = jnp.zeros(())
    names = list(pools)
    for n in range(steps):
        machine = names[n % len(names)]
        i = rng.choice(pools[machine], batch)
        b, *labels = data.batch(i)
        u = rng.uniform(size=3).astype(np.float32)
        rate = np.float32(schedule(n))
        params, opt, average, info = step(machine, params, opt, average, b, labels, u, rate)
        seen.append(info)
        skipped += info["skipped"]
        if n % 250 == 249 or n + 1 == steps or n == len(names):
            mean = {k: float(np.mean([float(x[k]) for x in seen[-200:]])) for k in info}
            print(
                stage,
                n + 1,
                f"{time.time() - t0:.0f}s",
                {k: round(v, 4) for k, v in mean.items()},
                flush=True,
            )
            seen = seen[-200:]
    model.params = average
    # `mean` covers the last 200 steps; the count, all of them
    spent = {"seconds": time.time() - t0, "steps": steps, "batch": batch}
    return spent | mean | {"skipped_steps": int(skipped)}


# ------------------------------------------------------------------------------------------------
def predict(model: Model, data: Data, i: np.ndarray, machine=None):
    run, out = jax.jit(lambda p, b: model(p, fixed(b, machine))[:2]), []
    size = 32
    for s in range(0, len(i), size):
        j = np.resize(i[s : s + size], size)  # same shape for every call
        b, *labels = data.batch(j)
        c, cur = run(model.params, b)
        d = jnp.sqrt(imitation(c, cur, labels, b))
        keep = min(size, len(i) - s)
        out.append([np.asarray(x)[:keep] for x in (turn(c, b), cur, d)])
    return [np.concatenate(x) for x in zip(*out, strict=True)]


def measure(
    model: Model, data: Data, per_machine: int, grid: EvalGrid = GRID, dump: Path | None = None
) -> dict:
    """Score on at most ``per_machine`` rows of each machine, spread over the split."""
    from coilgen.eval.fast import evaluate_many

    rows, coils, distance = [], [], []
    for f, c in MACHINES:
        i = np.flatnonzero((data.nfp == f) & (data.nc == c))
        i = i[np.linspace(0, len(i) - 1, min(per_machine, len(i))).astype(int)]
        x = predict(model, data, i, (f, c))
        rows.append(i)
        coils.append(x[:2])
        distance.append(x[2])
    i = np.concatenate(rows)
    c, cur = (np.concatenate(x) for x in zip(*coils, strict=True))
    b = data.plasma[i]
    got = evaluate_many(data.r_cos[b], data.z_sin[b], c, cur * 1e6, data.nfp[i], data.nc[i], grid)
    v = np.asarray(violations(got["metrics"], data.target[i]))
    s, ok = np.asarray(score(v)), np.asarray(strict(v))
    if dump is not None:  # row by row, for paired comparisons
        np.savez(dump, row=i, plasma=b, S=s, strict=ok, violation=v)
    plasmas, at = np.unique(b, return_inverse=True)
    n = np.bincount(at)
    draws = np.random.default_rng(0).integers(len(plasmas), size=(2000, len(plasmas)))

    def with_interval(x):
        total = np.bincount(at, x.astype(float))
        boot = total[draws].sum(1) / n[draws].sum(1)
        return [float(x.mean()), *np.percentile(boot, [2.5, 97.5]).tolist()]

    return {
        "rows": len(i),
        "plasmas": len(plasmas),
        "S": with_interval(s),
        "strict": with_interval(ok),
        "met": (v <= 1e-3).mean(0).tolist(),
        "median_over_target": np.median(got["metrics"] / data.target[i], 0).tolist(),
        "crosses_plasma": float(got["crosses_plasma"].mean()),
        "distance": float(np.concatenate(distance).mean()),
        "by_machine": {
            f"{f}_{k}": [float(s[m].mean()), float(ok[m].mean())]
            for f, k in MACHINES
            if (m := (data.nfp[i] == f) & (data.nc[i] == k)).any()
        },
        "by_stratum": [
            [float(s[m].mean()), float(ok[m].mean())]
            for j in range(3)
            if (m := data.stratum[i] == j).any()
        ],
    }


def look_inside(model: Model, data: Data, path: Path) -> dict:
    """What the parts do on validation plasmas: how well the pure twin senses, what each module
    moves, and one full trace per machine (for the figures and the animation)."""
    result, dump = {"sense_r2": {}, "machines": {}}, {}
    for f, k in MACHINES:
        i = np.flatnonzero((data.nfp == f) & (data.nc == k))
        i = i[np.linspace(0, len(i) - 1, 64).astype(int)]
        b, *_ = data.batch(i)

        @jax.jit
        def run(params, b, machine=(f, k)):
            b, trace = fixed(b, machine), {}
            c, cur, x = model(params, b, trace)
            exact = [lamina.exact_errors(s, x.plasma) for s in (x.first, x.last)]
            before, _ = lamina.read_coils(x.first, x.plasma.batch)
            return trace, x, exact, turn(c, b), before, cur

        trace, x, exact, after, before, cur = jax.tree.map(np.asarray, run(model.params, b))
        names = ("field_even", "field_odd", "spacing", "height", "bend")
        for name, g, e in zip(
            names, jax.tree.leaves(x.errors), jax.tree.leaves(exact[0]), strict=True
        ):
            r2 = 1 - ((g - e) ** 2).sum() / ((e - e.mean()) ** 2).sum()
            result["sense_r2"].setdefault(name, []).append(float(r2))
        moves = [trace[f"proposal_{m}"] for m in lamina.MODULES]
        size = []
        for j, move in enumerate(moves):
            z = np.concatenate(
                [
                    np.asarray(lamina.analyse(jnp.asarray(move[..., :1]), lamina.SHEET_COS)),
                    np.asarray(lamina.analyse(jnp.asarray(move[..., 1:]), lamina.SHEET_SIN)),
                ],
                -1,
            )
            size.append(np.sqrt(((z * x.weight[..., j : j + 1]) ** 2).sum(-1).mean(0)))
        result["machines"][f"{f}_{k}"] = {
            "contribution_by_wave": np.array(size).tolist(),
            "largest_field_error_over_target": [
                float(np.median(np.sinh(np.abs(e.field[1][..., 0])).max((1, 2)))) for e in exact
            ],
        }
        keep = slice(0, 64, 8)  # eight examples per machine
        tag = f"{f}_{k}/"
        dump |= {
            tag + "row": i[keep],
            tag + "r_cos": b.r_cos[keep],
            tag + "z_sin": b.z_sin[keep],
            tag + "target": b.target[keep],
            tag + "before": before[keep, :k],
            tag + "after": after[keep, :k],
            tag + "currents": cur[keep, :k],
            tag + "weight": x.weight[keep],
            tag + "change": trace["change"][keep],
            tag + "moves": np.stack(moves, 1)[keep],
            tag + "trunk": trace["trunk"][keep][..., :8],
            tag + "maps": trace["maps"][keep],
            tag + "first": np.concatenate([x.first.even, x.first.odd], -1)[keep],
            tag + "last": np.concatenate([x.last.even, x.last.odd], -1)[keep],
        }
        for name, e in (("guess", x.errors), ("exact_first", exact[0]), ("exact_last", exact[1])):
            dump[tag + name] = np.concatenate([np.asarray(m)[keep] for m in jax.tree.leaves(e)], -1)
    np.savez_compressed(path, **dump)
    return result


def switch_off(model: Model, data: Data, per_machine: int) -> dict:
    """Scores of a trained twin without one of its modules (or without any: its first sheet)."""
    whole, result = model.params, {}
    for name in ("none", *lamina.MODULES, "all"):
        off = [j for j, m in enumerate(lamina.MODULES) if name in (m, "all")]
        gain = whole["arbiter/gain"].at[:, np.array(off, int)].set(0.0)
        model.params = whole | {"arbiter/gain": gain}
        if name in ("field", "all"):  # the module also owns the change of the currents
            zero = {k: 0 * v for k, v in whole.items() if k.startswith("field/current")}
            model.params |= zero
        result[name] = measure(model, data, per_machine)
        print(name, {k: result[name][k] for k in ("S", "met", "median_over_target")}, flush=True)
    model.params = whole
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("experiment", choices=("transfer", "physics", "switch_off", "confirm"))
    parser.add_argument("network", choices=NETWORKS)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--used", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fit", type=int, default=3000)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--rows", type=int, default=112, help="validation rows per machine")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    name = f"{args.experiment}_{args.network}_{args.seed}"
    data, val = Data("train", args.used), Data("val", args.used)
    if args.experiment == "transfer":
        rows = np.flatnonzero(data.nc != HELD_OUT)
    else:
        rows = np.flatnonzero([m in MACHINES for m in zip(data.nfp, data.nc, strict=True)])
    model = Model(args.network, data, rows, args.seed)
    size = sum(v.size for v in model.params.values())
    print(name, len(rows), "rows", size, "weights", jax.devices(), flush=True)
    result = {"name": name, "weights": int(size), "rows": len(rows)}
    if args.experiment in ("switch_off", "confirm"):
        trained = np.load(args.out / f"physics_{args.network}_{args.seed}.npz")
        model.params = {k: jnp.asarray(trained[k]) for k in model.params}
        if args.experiment == "switch_off":
            result = switch_off(model, val, args.rows)
        else:  # the evaluator's own grid, on the same rows
            result = measure(model, val, args.rows, OFFICIAL_GRID, args.out / f"{name}_rows.npz")
            print(json.dumps(result), flush=True)
        (args.out / f"{name}.json").write_text(json.dumps(result, indent=1) + "\n")
        return
    batch = 96 if args.experiment == "physics" else 256  # Biot-Savart inside F needs the memory
    result["fit"] = train(model, data, rows, "fit", args.fit, batch, 1e-3, args)
    if args.experiment == "transfer":
        rng = np.random.default_rng(0)
        sets = {
            "train": (data, rng.choice(rows, 2048, replace=False)),
            "new_plasmas": (val, np.flatnonzero(val.nc != HELD_OUT)),
            "new_plasmas_and_6_coils": (val, np.flatnonzero(val.nc == HELD_OUT)),
        }
        for key, (d, i) in sets.items():
            e = predict(model, d, i)[2]
            result[key] = {"rows": len(i), "mean": float(e.mean()), "median": float(np.median(e))}
    else:
        result["after_fit"] = measure(model, val, args.rows)
        print(json.dumps(result["after_fit"]), flush=True)
        result["physics"] = train(model, data, rows, "physics", args.steps, 64, 3e-4, args)
        result["val"] = measure(model, val, args.rows)
        result["train_rows"] = measure(model, data, args.rows)
        if args.network.startswith("lamina"):
            result["inside"] = look_inside(model, val, args.out / f"{name}_trace.npz")
    (args.out / f"{name}.json").write_text(json.dumps(result, indent=1) + "\n")
    np.savez(args.out / f"{name}.npz", **{k: np.asarray(v) for k, v in model.params.items()})
    print("DONE", json.dumps({k: v for k, v in result.items() if k != "inside"}), flush=True)


if __name__ == "__main__":
    main()
