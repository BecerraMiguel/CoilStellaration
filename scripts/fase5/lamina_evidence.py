"""Measurements behind the design of LAMINA (``docs/reports/03d_arquitectura_lamina.md``).

None of them trains a network: they check the physical premises of each block on the official data.
Each step is independent (``data`` goes first), saves its numbers in ``outputs/fase5/lamina/`` and
can be run alone. ``numbers`` gathers them in ``docs/reports/figures/fase5/numbers_lamina.json``.

    export JAX_PLATFORMS=cpu
    uv run python scripts/fase5/lamina_evidence.py data sheet spectral symbol ripple base
    uv run python scripts/fase5/lamina_evidence.py fingerprints        # ~6 min
    uv run python scripts/fase5/lamina_evidence.py correction --part 0/2   # ~7 min each part
    uv run python scripts/fase5/lamina_evidence.py correction --part 1/2
    uv run python scripts/fase5/lamina_evidence.py readout numbers

Conventions: coils are written in their local frame (radial, toroidal, vertical) at the nominal
angle; ``K`` is the poloidal order of each of DESC's 15 coefficients; only our own train split is
used, except in ``correction``, which analyses the Phase 2 recipe on healthy validation targets.
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

from coilgen.analysis import diagnostics as dg
from coilgen.data.config import REPO_ROOT
from coilgen.physics import biot_savart, curves, surface
from coilgen.physics.metrics import EvalGrid, all_images, evaluate, pair_distance2
from coilgen.physics.score import score, strict, violations
from coilgen.training.config import DataConfig
from coilgen.training.data import is_degenerate, load_rows

sys.path.insert(0, str(REPO_ROOT / "scripts" / "fase3"))

OUT = REPO_ROOT / "outputs" / "fase5" / "lamina"
FIG = REPO_ROOT / "docs" / "reports" / "figures" / "fase5"
MACHINES = [(f, c) for f in (2, 3, 4, 5) for c in (4, 5, 6, 7, 8)]
K = np.abs(np.arange(15) - 7)
IS_COS = np.arange(15) >= 7
EVEN = np.stack([IS_COS, ~IS_COS, ~IS_COS])
"""Coefficients of (radial, toroidal, vertical) that multiply cos(k s); the others, sin(k s)."""
WEIGHT = np.where(np.arange(15) == 7, 1.0, 0.5)  # mean square of each basis function
METRICS = ("d_CC", "d_CP", "curvature", "field")


def save(name: str, numbers: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(numbers, indent=1) + "\n")
    print(json.dumps(numbers), flush=True)


def coil_s(nc: int) -> np.ndarray:
    return (np.arange(nc) + 0.5) * np.pi / nc


def basis(s: np.ndarray, n: int, even: bool) -> np.ndarray:
    return np.cos(np.outer(s, np.arange(n))) if even else np.sin(np.outer(s, np.arange(1, n + 1)))


def anticlockwise(r_cos, z_sin, area):
    """Every plasma with theta in the sense of the coils (same surface)."""
    r, z = np.array(r_cos, float), np.array(z_sin, float)
    cw = area < 0
    r[cw, 1:], z[cw, 1:] = r[cw][:, 1:, ::-1], -z[cw][:, 1:, ::-1]
    return r, z


# ------------------------------------------------------------------------------------------------
def used_rows(split: str):
    """Rows of a split and which of them pass the checks of D-039 and D-040."""
    import count_training_data as count

    rows = load_rows(DataConfig(track="variable_shape", rows="benchmark"), split, 8)
    loop, unchecked = count.coils_not_encircling(rows)
    bad = is_degenerate(rows.target) | count.crosses(rows, "variable_shape", split)
    bad |= loop | unchecked[rows.boundary]
    # The self-crossing check of the plasma's tips takes hours: used if saved (18 rows of 125,143).
    tips = count.OUT / f"tips_variable_shape_{split}_97x256x2048.npy"
    if tips.exists():
        bad |= np.load(tips)[rows.boundary]
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / f"used_{split}.npy", ~bad)
    return rows, ~bad, tips.exists()


def data() -> None:
    """Training rows that pass the checks, in the local frame of each coil."""
    import count_training_data as count

    used_rows("val")
    rows, used, tips_checked = used_rows("train")
    flat = np.concatenate([rows.r_cos.reshape(-1, 45), rows.z_sin.reshape(-1, 45)], 1).astype(float)
    rows = rows.take(np.flatnonzero(used))
    area = count.signed_area(flat)
    phi = (np.arange(8) + 0.5) * np.pi / (rows.n_coils * rows.nfp)[:, None]
    c, s = np.cos(phi)[..., None], np.sin(phi)[..., None]
    x, y, z = np.moveaxis(rows.coeffs.astype(float), 2, 0)
    real = (np.arange(8) < rows.n_coils[:, None])[..., None]
    q = np.stack([(c * x + s * y) * real, (-s * x + c * y) * real, z], 2)
    inboard = q[:, :, 0, 8].sum(1) < 0  # t starts on the inner side: move it half a turn
    q[inboard] *= (-1.0) ** K
    np.savez(
        OUT / "rows.npz",
        q=q.astype(np.float32),
        coeffs=rows.coeffs,
        currents=rows.currents,
        target=rows.target,
        nfp=rows.nfp,
        nc=rows.n_coils,
        b=rows.boundary,
        r_cos=rows.r_cos,
        z_sin=rows.z_sin,
        area=area,
        a=np.sqrt(np.abs(area) / np.pi),
    )
    plasmas = len(np.unique(rows.boundary))
    save("data", {"rows": len(rows), "plasmas": plasmas, "tips_checked": tips_checked})


def rows_of(*names: str) -> list[np.ndarray]:
    z = np.load(OUT / "rows.npz")
    return [z[n] for n in names]


def sample(per_machine: int = 40) -> dict[str, np.ndarray]:
    """At most 40 rows per machine, one per plasma, with their plasma beside them."""
    z = np.load(OUT / "rows.npz")
    rng, pick = np.random.default_rng(0), []
    nfp, nc, b = z["nfp"], z["nc"], z["b"]
    for f, c in MACHINES:
        i = rng.permutation(np.flatnonzero((nfp == f) & (nc == c)))
        pick.append(i[np.sort(np.unique(b[i], return_index=True)[1])][:per_machine])
    p = np.concatenate(pick)
    out = {k: z[k][p] for k in ("q", "coeffs", "currents", "target", "nfp", "nc")}
    return out | {k: z[k][b[p]] for k in ("r_cos", "z_sin", "area", "a")}


# ------------------------------------------------------------------------------------------------
def resample(q: np.ndarray, nc: int, to: int) -> np.ndarray:
    """Read at ``to`` coils the sheet that passes exactly through ``nc`` coils."""
    out = [
        np.einsum(
            "ba,nacm->nbcm", basis(coil_s(to), nc, e) @ np.linalg.inv(basis(coil_s(nc), nc, e)), q
        )
        for e in (True, False)
    ]
    return np.where(EVEN, *out)


def sheet() -> None:
    """Is a coilset a sampling of one sheet, and is that sheet shared between numbers of coils?"""
    q, b, nfp, nc, a = rows_of("q", "b", "nfp", "nc", "a")
    q = q.astype(float)
    trip = max(
        np.abs(resample(q[nc == n][:200, :n], n, n) - q[nc == n][:200, :n]).max()
        for n in range(4, 9)
    )
    rng, table = np.random.default_rng(1), {}

    def energy(x):
        return (x**2 * WEIGHT).sum()

    def r2(x, y):
        return (x * y * WEIGHT).sum() ** 2 / energy(x) / energy(y)

    for f in (2, 3, 4, 5):
        means = {}
        for c in range(4, 9):
            i = np.flatnonzero((nfp == f) & (nc == c))
            if len(i) < 100:
                continue
            i = i[np.argsort(b[i], kind="stable")]
            plasmas, start, n = np.unique(b[i], return_index=True, return_counts=True)
            m = np.add.reduceat(q[i][:, :c], start, 0) / n[:, None, None, None]
            means[c] = (plasmas, m, n, i, start)
        for t, (plasmas, m, n, i, start) in means.items():
            by_sheet, by_slot, w = np.zeros_like(m), np.zeros_like(m), np.zeros(len(plasmas))
            for c in means:
                if c == t:
                    continue
                at = np.searchsorted(means[c][0], plasmas).clip(0, len(means[c][0]) - 1)
                weight = (means[c][0][at] == plasmas) / (c - t) ** 2
                slot = np.round((np.arange(t) + 0.5) / t * c - 0.5).astype(int).clip(0, c - 1)
                for total, guess in (
                    (by_sheet, resample(means[c][1], c, t)),
                    (by_slot, means[c][1][:, slot]),
                ):
                    total += weight[:, None, None, None] * (guess - guess.mean(0))[at]
                w += weight
            ok = (w > 0) & (n >= 3)
            own = m[ok] - m.mean(0)
            by_sheet, by_slot = (x[ok] / w[ok][:, None, None, None] for x in (by_sheet, by_slot))
            halves = np.zeros((2, *m.shape))
            for j in np.flatnonzero(ok):
                r = rng.permutation(i[start[j] : start[j] + n[j]])
                halves[0, j], halves[1, j] = (q[h][:, :t].mean(0) for h in np.array_split(r, 2))
            halves = [h[ok] - h[ok].mean(0) for h in halves]
            table[f"{f}_{t}"] = {
                "plasmas": int(ok.sum()),
                "sheet": r2(by_sheet, own),
                "nearest_slot": r2(by_slot, own),
                "ceiling": r2(*halves) ** 0.5,
                "shuffled": r2(by_sheet[rng.permutation(len(own))], own),
            }
    keys = ("sheet", "nearest_slot", "ceiling", "shuffled")
    median = {k: float(np.median([v[k] for v in table.values()])) for k in keys}
    spectrum = {}
    for c in (5, 8):
        i = np.flatnonzero(nc == c)[::7]
        x = q[i][:, :c] / a[b[i]][:, None, None, None]
        part = []
        for even in (True, False):
            z = np.einsum("sa,nacm->nscm", np.linalg.inv(basis(coil_s(c), c, even)), x)
            part.append((z**2 * WEIGHT * (EVEN if even else ~EVEN)).sum((0, 2, 3)))
        share = 0.5 * (np.r_[part[0][1:], 0] + part[1])
        spectrum[str(c)] = (share / share.sum()).tolist()
    save(
        "sheet",
        {"round_trip_m": trip, "median": median, "machines": table, "share_by_ks": spectrum},
    )


# ------------------------------------------------------------------------------------------------
def masked_ridge(x, y, mask, lam, train, test) -> np.ndarray:
    """Ridge regression where output ``j`` only sees the inputs in ``mask[:, j]``."""
    mu, sd = x[train].mean(0), x[train].std(0) + 1e-9
    a, t, ym = (x[train] - mu) / sd, (x[test] - mu) / sd, y[train].mean(0)
    gram, cross = a.T @ a, a.T @ (y[train] - ym)
    out = np.zeros((len(test), y.shape[1]))
    for pattern in np.unique(mask, axis=1).T:
        j = np.flatnonzero((mask == pattern[:, None]).all(0))
        i = np.flatnonzero(pattern)
        ridge = gram[np.ix_(i, i)] + lam * len(train) * np.eye(len(i))
        out[:, j] = t[:, i] @ np.linalg.solve(ridge, cross[np.ix_(i, j)]) + ym[j]
    return out


def spectral() -> None:
    """Does each wave of the sheet depend mostly on the same waves of the plasma?"""
    q, b, nfp, nc, area = rows_of("q", "b", "nfp", "nc", "area")
    r_cos, z_sin = anticlockwise(*rows_of("r_cos", "z_sin"), area)
    top, table = 5, {}
    m, n = np.meshgrid(np.arange(5), np.arange(9) - 4, indexing="ij")
    in_r, in_z = (m > 0) | (n >= 0), (m > 0) | (n > 0)
    m_in, n_in = np.r_[m[in_r], m[in_z]], np.abs(np.r_[n[in_r], n[in_z]])
    ks, parity, kt = (
        g.ravel() for g in np.broadcast_arrays(np.arange(top)[:, None, None], EVEN, K)
    )
    use = parity | (ks > 0)
    ks, kt = ks[use], kt[use]
    w = np.broadcast_to(WEIGHT, (top, 3, 15)).ravel()[use] * np.where(ks == 0, 1, 0.5)
    for f in (2, 3, 4, 5):
        total, count = np.zeros((len(area), top, 3, 15)), np.zeros(len(area))
        for c in np.unique(nc[nfp == f]):
            j = np.flatnonzero((nfp == f) & (nc == c))
            x, keep = q[j][:, :c].astype(float), min(c, top)
            even, odd = (
                np.einsum("sa,nacm->nscm", np.linalg.inv(basis(coil_s(c), c, e)), x)
                for e in (True, False)
            )
            y = np.zeros((len(j), top, 3, 15))
            y[:, :keep] = np.where(EVEN, even[:, :keep], 0)
            y[:, 1:keep] += np.where(EVEN, 0, odd[:, : keep - 1])
            np.add.at(total, b[j], y - y.mean(0))
            np.add.at(count, b[j], 1)
        u = np.flatnonzero(count)
        y = (total[u] / count[u][:, None, None, None]).reshape(len(u), -1)[:, use]
        x = np.concatenate([r_cos[u][:, in_r], z_sin[u][:, in_z]], 1)
        rng = np.random.default_rng(0)
        test, train = np.split(rng.permutation(len(u)), [len(u) // 5])
        dm, dn = np.abs(m_in[:, None] - kt), np.abs(n_in[:, None] - ks)
        near = (dm <= 1) & (dn <= 1)
        masks = {
            "all": np.ones_like(near),
            "same_or_neighbour": near,
            "far": dn >= 2,
            "random": np.stack([rng.permutation(col) for col in near.T], 1),
        }
        spread = ((y[test] - y[train].mean(0)) ** 2 * w).sum()
        table[str(f)] = {"plasmas": len(u), "share_of_couplings": float(near.mean())}
        for name, mask in masks.items():
            errors = [
                ((y[test] - masked_ridge(x, y, mask, lam, train, test)) ** 2 * w).sum()
                for lam in (1e-3, 1e-2)
            ]
            table[str(f)][name] = float(1 - min(errors) / spread)
    save("spectral", table)


# ------------------------------------------------------------------------------------------------
def symbol() -> None:
    """Does the weight current wave -> field wave follow the physical wavenumber or the index?"""
    z, out = sample(), []
    modes = [(0, n) for n in range(1, 6)] + [(m, n) for m in range(1, 6) for n in range(-5, 6)]
    m, n = np.array(modes).T
    for f in (2, 3, 4, 5):
        i = np.flatnonzero(z["nfp"] == f)
        for j in i[np.linspace(0, len(i) - 1, 14).astype(int)]:
            a, d = z["a"][j], z["target"][j, 1] * z["a"][j]
            r, zz = (jnp.asarray(z[k][j], float) for k in ("r_cos", "z_sin"))
            matrix, _, ok = dg.current_potential_operator(r, zz, f, d, 5, 5, 40, 20)
            if not bool(ok):  # the offset surface crosses itself
                continue
            k = np.sqrt((m / a) ** 2 + (f * n / float(r[0, 4])) ** 2)
            gain = np.abs(np.diag(np.asarray(matrix))) * (2 * np.pi) ** 2 / (40 * 40 * f)
            out.append(np.stack([np.full(len(m), f), m, n, k, k * a * np.log1p(d / a), gain], 1))
    nfp, m, n, k, decay, gain = np.concatenate(out).T
    y = np.log(gain)
    x = np.stack([decay, np.log(k), np.ones(len(k))], 1)
    index = np.unique(m * 100 + np.abs(n), return_inverse=True)[1]

    def table_of(train):
        return np.array([y[train & (index == g)].mean() for g in range(index.max() + 1)])

    everything = np.ones(len(y), bool)
    fit = np.linalg.lstsq(x, y, rcond=None)[0]
    spread = ((y - y.mean()) ** 2).sum()
    result = {
        "boundaries": len(out),
        "r2_physical": 1 - ((y - x @ fit) ** 2).sum() / spread,
        "r2_index": 1 - ((y - table_of(everything)[index]) ** 2).sum() / spread,
        "slopes": fit.tolist(),
        "leave_one_nfp_out": {},
    }
    for f in (2, 3, 4, 5):
        train, test = nfp != f, nfp == f
        fit = np.linalg.lstsq(x[train], y[train], rcond=None)[0]
        errors = y[test] - x[test] @ fit, y[test] - table_of(train)[index[test]]
        factor = [float(np.exp(np.sqrt((e**2).mean()))) for e in errors]
        result["leave_one_nfp_out"][str(f)] = {"physical": factor[0], "index": factor[1]}
    np.savez(OUT / "symbol.npz", nfp=nfp, m=m, n=n, k=k, decay=decay, gain=gain)
    save("symbol", result)


# ------------------------------------------------------------------------------------------------
def _fingerprint(f: int, c: int, points: int = 48, order: int = 14):
    """Linear response of the four local profiles to a wave ``cos(k_t t + k_s s)`` of the sheet."""
    t = curves.parameter_grid(points)
    b = curves.fourier_basis(t, 2 * order + 1)
    fit = jnp.linalg.pinv(b)
    s, kt, ks = jnp.asarray(coil_s(c)), jnp.arange(8), jnp.arange(c + 1)
    toroidal = jnp.stack([-jnp.sin(s / f), jnp.cos(s / f), 0 * s], -1)[:, None]
    near = surface.torus_grid(24, 20, 2 * jnp.pi / f)
    whole = surface.torus_grid(48, 40 * f, 2 * jnp.pi)

    @jax.jit
    def one(r_cos, z_sin, coeffs, currents, target, a):
        x, normal = surface.points_and_normals(r_cos, z_sin, f, *near)
        plasma = surface.points(r_cos, z_sin, f, *whole)
        p, d = curves.evaluate(coeffs, t), curves.evaluate(coeffs, t, 1)
        out = jnp.cross(d, toroidal)
        out = out / jnp.linalg.norm(out, axis=-1, keepdims=True)
        out = out * jnp.sign((out * (p - p.mean(1, keepdims=True))).sum((-1, -2), keepdims=True))
        wide = jnp.pad(coeffs, ((0, 0), (0, 0), (order - 7, order - 7)))
        u = p.reshape(-1, 3)
        own, other = jnp.repeat(jnp.arange(c), points), jnp.repeat(jnp.arange(2 * f * c), points)
        d2 = pair_distance2(u, all_images(p, f).reshape(-1, 3))
        coil = jnp.where(own[:, None] == other, jnp.inf, d2).argmin(1)
        foot = pair_distance2(u, plasma).argmin(1)

        def profiles(move):
            cc = wide + jnp.einsum("ktx,mt->kxm", move, fit)
            q = curves.evaluate(cc, t)
            v = q.reshape(-1, 3)
            field = biot_savart.field(x, cc, currents, f, points, chunk=None)
            return (
                jnp.linalg.norm(v - all_images(q, f).reshape(-1, 3)[coil], axis=-1) / a / target[0],
                jnp.linalg.norm(v - plasma[foot], axis=-1) / a / target[1],
                curves.curvature(cc, t).reshape(-1) * a / target[2],
                (field * normal).sum(-1) / jnp.linalg.norm(field, axis=-1) / target[3],
            )

        _, push = jax.linearize(profiles, jnp.zeros((c, points, 3)))

        def response(wave):
            side, i, j = wave
            total, used = 0.0, 0.0
            for phase in (0, jnp.pi / 2):
                for sign in (1, -1):
                    w = jnp.cos(i * t + sign * j * s[:, None] + phase)[..., None]
                    size = (w**2).mean()
                    move = a * w * jnp.where(side == 0, out, toroidal)
                    power = jnp.stack([(r**2).mean() for r in push(move)])
                    total = total + jnp.where(size > 1e-6, power / (size + 1e-12), 0)
                    used = used + (size > 1e-6)  # some combinations are zero at every coil
            return jnp.sqrt(total / used)

        waves = jnp.stack(
            [g.ravel() for g in jnp.meshgrid(jnp.arange(2), kt, ks, indexing="ij")], 1
        )
        return jax.lax.map(response, waves).reshape(2, 8, c + 1, 4)

    return one


def fingerprints(machines=((4, 6), (3, 5), (2, 8)), n: int = 6) -> None:
    """Which waves of the sheet move each requirement? One map per requirement and direction."""
    z, numbers, maps = sample(), {}, {}
    for f, c in machines:
        i = np.flatnonzero((z["nfp"] == f) & (z["nc"] == c) & (z["target"][:, 3] < 0.1))[:n]
        one = _fingerprint(f, c)
        args = [z[k][i].astype(float) for k in ("r_cos", "z_sin")]
        args += [z[k][i][:, :c].astype(float) for k in ("coeffs", "currents")]
        args += [z["target"][i].astype(float), z["a"][i]]
        r = np.array([one(*(jnp.asarray(x[j]) for x in args)) for j in range(len(i))])
        maps[f"{f}_{c}"] = np.exp(np.log(r + 1e-9).mean(0))
        g, result = np.log(r + 1e-9).mean(0), {}
        for q, metric in enumerate(METRICS):
            for side, name in enumerate(("normal", "toroidal")):
                x = g[side, 1:, 1:, q]  # without the waves that do not vary along t or s
                total = ((x - x.mean()) ** 2).mean()
                result[f"{metric}_{name}"] = {
                    "range": float(np.exp(x.max() - x.min())),
                    "only_kt": float(((x.mean(1) - x.mean()) ** 2).mean() / max(total, 1e-12)),
                    "only_ks": float(((x.mean(0) - x.mean()) ** 2).mean() / max(total, 1e-12)),
                    "mean": float(np.exp(x.mean())),
                }
        numbers[f"{f}_{c}"] = result
        np.savez(OUT / "fingerprints.npz", **maps)
        save("fingerprints", numbers)


# ------------------------------------------------------------------------------------------------
def ripple(n: int = 6) -> None:
    """How much of B.n do 8 modes keep, and how much with the band around n = 2 N_C?"""
    z, table = sample(), {}
    order = np.abs(np.fft.fftfreq(80, 1 / 80)).round().astype(int)
    poloidal = np.abs(np.fft.fftfreq(32, 1 / 32)).round().astype(int)[:, None]
    for f, c in ((2, 8), (4, 4), (4, 6), (4, 8)):
        kept, left, spectrum = [], [], []
        for j in np.flatnonzero((z["nfp"] == f) & (z["nc"] == c) & (z["target"][:, 3] < 0.1))[:n]:
            r_cos, z_sin = (z[k][j].astype(float) for k in ("r_cos", "z_sin"))
            coils = z["coeffs"][j, :c].astype(float), z["currents"][j, :c].astype(float)
            g = np.asarray(dg.field_error_map(r_cos, z_sin, *coils, f, 32, 80, 96))
            h = np.fft.fft2(g)
            power = np.abs(h) ** 2
            smooth = (order <= 8) & (poloidal <= 8)
            both = smooth | ((np.abs(order - 2 * c) <= 8) & (poloidal <= 8))
            kept.append([power[band].sum() / power.sum() for band in (smooth, both)])
            rest = [
                np.abs(np.fft.ifft2(np.where(band, 0, h)).real).max() for band in (smooth, both)
            ]
            left.append(np.array(rest) / np.abs(g).max())
            spectrum.append(np.bincount(order, power.sum(0)) / power.sum())
        table[f"{f}_{c}"] = {
            "energy_8_modes": float(np.mean(kept, 0)[0]),
            "energy_with_ripple": float(np.mean(kept, 0)[1]),
            "max_left_8_modes": float(np.mean(left, 0)[0]),
            "max_left_with_ripple": float(np.mean(left, 0)[1]),
            "by_n": np.mean(spectrum, 0)[:28].tolist(),
        }
    save("ripple", table)


# ------------------------------------------------------------------------------------------------
def base() -> None:
    """Which weightless first sheet is closest to the reference coils? Distance between curves, in
    minor radii, whatever their parametrisation (median over instances)."""
    z = sample()
    r_cos, z_sin = anticlockwise(z["r_cos"], z["z_sin"], z["area"])
    t = np.arange(96) * 2 * np.pi / 96
    b = np.asarray(curves.fourier_basis(jnp.asarray(t), 15), float).T  # [15, 96]
    low_pass = np.linalg.pinv(b) @ b
    m, n = np.arange(5)[:, None, None], (np.arange(9) - 4)[None, :, None]
    heights = (1.0, 1.5, 2.0, 2.5, 3.0)
    mean = {
        (f, c): (z["q"][i][:, :c] / z["a"][i][:, None, None, None]).mean(0)
        for f, c in MACHINES
        if (i := (z["nfp"] == f) & (z["nc"] == c)).any()
    }

    def distance(p, r):
        d = np.linalg.norm(p[:, None] - r[None], axis=-1)
        return np.sqrt(((d.min(0) ** 2).mean() + (d.min(1) ** 2).mean()) / 2)

    rows = []
    for j in range(0, len(z["nc"]), 2):
        f, c, a, out = z["nfp"][j], z["nc"][j], z["a"][j], []
        rc, zs = r_cos[j][..., None], z_sin[j][..., None]
        for i, s in enumerate(coil_s(c)):
            cos, sin = np.cos(m * t - n * s), np.sin(m * t - n * s)
            r, zz = (rc * cos).sum((0, 1)), (zs * sin).sum((0, 1))
            rt, zt = -(rc * m * sin).sum((0, 1)), (zs * m * cos).sum((0, 1))
            rp, zp = (rc * f * n * sin).sum((0, 1)), -(zs * f * n * cos).sum((0, 1))
            normal = np.stack([zt * r, rt * zp - zt * rp, -rt * r], -1)
            normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
            skin = np.stack([r, 0 * r, zz], -1)
            ref = (z["q"][j, i].astype(float) @ b).T
            guess = [np.stack([1 + 0.3 * np.cos(t), 0 * t, 0.3 * np.sin(t)], -1)]
            guess.append((mean[f, c][i] * a @ b).T)
            guess += [((skin + h * z["target"][j, 1] * a * normal).T @ low_pass).T for h in heights]
            out.append([distance(p, ref) / a for p in guess])
        rows.append(np.mean(out, 0))
    names = ["circle", "mean_coil", *(f"offset_{h}" for h in heights)]
    median = np.median(rows, 0)
    save(
        "base", {"instances": len(rows)} | {k: float(v) for k, v in zip(names, median, strict=True)}
    )


# ------------------------------------------------------------------------------------------------
DAMPING = (0.03, 0.1, 0.3, 1.0, 3.0, 10.0)


def correction(part: int, parts: int, n: int = 400) -> None:
    """One damped Gauss-Newton correction of our recipe's coils, with the exact field: all four
    requirements at once, or the field alone. ``fixed_shape`` validation, healthy targets."""
    import diagnostics as phase3

    es = phase3.healthy_validation()
    order = np.random.default_rng(0).permutation(len(es))[:n]
    es = es.take(order[part::parts])
    coeffs, currents = phase3.predict(phase3.MAIN, es)
    grid = EvalGrid(96, 33, 49, 48, 48)
    measure = jax.jit(jax.vmap(evaluate, (None, None, 0, 0, None, None)), static_argnums=(4, 5))

    @jax.jit
    def steps(r_cos, z_sin, target, c, i, i0):
        p = dg.make_problem(r_cos, z_sin, target, 3, 24, 30)
        u = jnp.concatenate([c.ravel(), i / i0])
        r, jac = dg.field_jacobian(u, p, i0, 3, 48)
        active = jac * (jnp.abs(r) > dg.FIELD_AIM)[:, None]
        q, push = jax.linearize(lambda v: dg.geometry_hinge(dg.split(v)[0], p, 3), u)
        geometry = jax.vmap(push)(jnp.eye(len(u)))
        joint = active.T @ active + geometry @ geometry.T
        systems = (joint, active.T @ dg.field_hinge(r) + geometry @ q), (jac.T @ jac, jac.T @ r)
        out = []
        for h, g in systems:
            size = jnp.trace(h) / len(u)
            out += [-jnp.linalg.solve(h + (x * size + 1e-9) * jnp.eye(len(u)), g) for x in DAMPING]
        return jnp.stack(out), dg.field_error_map(r_cos, z_sin, c, i, 3, 32, 32, 48)

    out, t0 = [], time.time()
    for j in range(len(es)):
        plasma = [jnp.asarray(x[j], float) for x in (es.r_cos, es.z_sin, es.targets)]
        c, i = coeffs[j], currents[j]
        i0 = np.abs(i).mean() * np.sign(i.sum())
        step, field = map(np.asarray, steps(*plasma, c, i, i0))
        moved = np.concatenate([c[None], c + step[:, :225].reshape(-1, 5, 3, 15)])
        current = np.concatenate([i[None], i + step[:, 225:] * i0])
        metrics = np.asarray(measure(*plasma[:2], moved, current, 3, grid)["metrics"])
        out.append((step, field * np.sign(i0), metrics))
        if j % 50 == 49:
            print(part, j + 1, f"{time.time() - t0:.0f} s", flush=True)
    step, field, metrics = (np.array(x) for x in zip(*out, strict=True))
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(
        OUT / f"correction_{part}.npz",
        step=step,
        field=field,
        metrics=metrics,
        coeffs=coeffs,
        target=es.targets,
        r_cos=es.r_cos,
        z_sin=es.z_sin,
        plasma=np.unique(es.boundary_id, return_inverse=True)[1] * parts + part,
        boundary=np.array([str(x) for x in es.boundary_id]),
    )


def readout() -> None:
    """Summary of ``correction``, and: does one linear spectral operator, the same for every plasma,
    turn the field map into the correction?"""
    parts = [np.load(p) for p in sorted(OUT.glob("correction_*.npz"))]
    z = {k: np.concatenate([p[k] for p in parts]) for k in parts[0].files}
    n, target = len(z["target"]), z["target"]
    names = ["first", *(f"joint_{x}" for x in DAMPING), *(f"field_{x}" for x in DAMPING)]
    metrics = np.where(np.isfinite(z["metrics"]), z["metrics"], z["metrics"][:, :1])
    result = {"instances": n}
    for i, name in enumerate(names):
        v, f = np.asarray(violations(metrics[:, i], target)), metrics[:, i] / target
        result[name] = {
            "S": float(np.asarray(score(v)).mean()),
            "strict": float(np.asarray(strict(v)).mean()),
            "field_met": float((v[:, 3] <= 1e-3).mean()),
            "geometry_met": float((v[:, :3] <= 1e-3).all(1).mean()),
            "field_over_target": float(np.median(f[:, 3])),
        }

    # both fields on one sense of theta; reversing it also turns the evaluator's normal
    r_cos, z_sin = z["r_cos"].astype(float), z["z_sin"].astype(float)
    area = np.pi * (np.arange(5)[:, None] * r_cos * z_sin).sum((1, 2))
    a, cw, field = np.sqrt(np.abs(area) / np.pi), area < 0, z["field"].copy()
    field[cw] = -field[cw][:, (-np.arange(32)) % 32]
    modes = [(0, k) for k in range(13)] + [(i, k) for i in range(1, 9) for k in range(-12, 13)]
    m, k = np.array(modes).T
    angle = np.arange(32) * 2 * np.pi / 32
    waves = np.sin(np.outer(np.repeat(angle, 32), m) - np.outer(np.tile(angle, 32), k))
    x = field.reshape(n, -1) @ waves
    x /= np.sqrt((x**2).sum(1, keepdims=True))

    nc, s = 5, coil_s(5)
    cos, sin = np.cos(s / 3)[:, None], np.sin(s / 3)[:, None]
    inboard = (cos * z["coeffs"][:, :, 0] + sin * z["coeffs"][:, :, 1])[..., 8].sum(1) < 0

    def to_sheet(d):
        u, v = cos * d[:, :, 0] + sin * d[:, :, 1], cos * d[:, :, 1] - sin * d[:, :, 0]
        q = np.stack([u, v, d[:, :, 2]], 2) / a[:, None, None, None]
        q[inboard] *= (-1.0) ** K
        parts = [
            np.einsum("ks,nsct->nkct", np.linalg.inv(basis(s, nc, e)), q) for e in (True, False)
        ]
        return np.where(EVEN, *parts).reshape(n, -1)

    ks = np.where(EVEN, np.arange(nc)[:, None, None], np.arange(1, nc + 1)[:, None, None]).ravel()
    kt, w = np.broadcast_to(K, (nc, 3, 15)).ravel(), np.broadcast_to(WEIGHT, (nc, 3, 15)).ravel()
    away = np.minimum(np.abs(np.abs(k)[:, None] - ks), np.abs(np.abs(k)[:, None] - (2 * nc - ks)))
    near = (np.abs(m[:, None] - kt) <= 2) & (away <= 2)
    rng = np.random.default_rng(1)
    masks = {
        "same_or_neighbour": near,
        "all": np.ones_like(near),
        "random": np.stack([rng.permutation(col) for col in near.T], 1),
    }
    plasmas, plasma = np.unique(z["boundary"], return_inverse=True)
    fold = (np.random.default_rng(0).permutation(len(plasmas)) % 4)[plasma]
    y = to_sheet(z["step"][:, len(names) - 2, :225].reshape(-1, 5, 3, 15))
    y /= np.sqrt((y**2 * w).sum(1, keepdims=True))
    result["linear_readout"] = {"share_of_couplings": float(near.mean()), "plasmas": len(plasmas)}
    for name, mask in masks.items():
        r2 = []
        for lam in (0.03, 0.3, 3.0, 30.0):
            guess = np.zeros_like(y)
            for i in range(4):
                train, test = np.flatnonzero(fold != i), np.flatnonzero(fold == i)
                guess[test] = masked_ridge(x, y, mask, lam, train, test)
            r2.append(1 - ((y - guess) ** 2 * w).sum() / (y**2 * w).sum())
        result["linear_readout"][name] = float(max(r2))
    save("correction", result)


# ------------------------------------------------------------------------------------------------
def numbers() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    steps = ("data", "sheet", "spectral", "symbol", "fingerprints", "ripple", "base", "correction")
    found = {
        k: json.loads((OUT / f"{k}.json").read_text())
        for k in steps
        if (OUT / f"{k}.json").exists()
    }

    def short(x):
        if isinstance(x, dict):
            return {k: short(v) for k, v in x.items()}
        if isinstance(x, list):
            return [short(v) for v in x]
        return float(f"{x:.4g}") if isinstance(x, float) else x

    (FIG / "numbers_lamina.json").write_text(json.dumps(short(found), indent=1) + "\n")
    print("written", sorted(found))


STEPS = {
    f.__name__: f
    for f in (data, sheet, spectral, symbol, fingerprints, ripple, base, readout, numbers)
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("steps", nargs="+", choices=[*STEPS, "correction"])
    parser.add_argument("--part", default="0/1", help="for correction: which share of the work")
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    for step in args.steps:
        t0 = time.time()
        if step == "correction":
            correction(*map(int, args.part.split("/")))
        else:
            STEPS[step]()
        print(f"[{step}: {time.time() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
