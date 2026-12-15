"""Gradient evening (``physics.even``) against a transcription of the original recipe's hook."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")

from coilgen.training.physics import evening_matrix, new_shaper, observe  # noqa: E402


def original(batches, kind, damp):
    """``even`` of phanerozoic/coilstellaration-direct ``train.py`` (MIT), in float64 NumPy."""
    moment, n = np.zeros((batches.shape[2],) * 2), 0
    for g in batches.astype(np.float64):
        live = np.abs(g).max(1) > 0
        if live.any():
            w = 0.02 if n >= 50 else 1.0 / (n + 1)
            moment = (1 - w) * moment + w * g[live].T @ g[live] / live.sum()
            n += 1
    if kind == "diag":
        mat = np.diag(1 / np.sqrt(np.maximum(np.diag(moment), 1e-30)))
    else:
        lam, vec = np.linalg.eigh(moment)
        mat = (vec * (1 / np.sqrt(np.maximum(lam, 0) + damp * lam.max()))) @ vec.T
    return moment, mat * np.sqrt(np.trace(moment) / np.trace(mat @ moment @ mat))


@pytest.mark.parametrize("kind", ["diag", "full"])
def test_matches_original(kind):
    rng = np.random.default_rng(0)
    mix = rng.normal(size=(12, 12)) * np.logspace(0, -3, 12)
    batches = (rng.normal(size=(80, 16, 12)) @ mix.T * 1e-3).astype(np.float32)
    batches[3, :5] = 0  # rows whose penalties are all met
    batches[7] = 0  # a batch without any pull
    shaper = new_shaper(12)
    for g in batches:
        shaper = observe(shaper, jax.numpy.asarray(g))
    moment, matrix = original(batches, kind, 1e-3)
    assert int(shaper["count"]) == 79
    np.testing.assert_allclose(shaper["moment"], moment, rtol=1e-4, atol=1e-5 * moment.max())
    got = evening_matrix(shaper["moment"], kind, 1e-3)
    np.testing.assert_allclose(got, matrix, rtol=2e-3, atol=2e-3 * np.abs(matrix).max())
