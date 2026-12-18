import functools
import json

import numpy as np
import pytest

from coilgen.eval import harness
from coilgen.eval.stats import groups
from tests.eval.conftest import circles

GOLDEN = [0.43122773988003826, 0.8671278824251436, 1.5855135772528084, 0.1831541914715688]


@pytest.fixture
def coarse(monkeypatch):
    """Coarse grids; records how many coilsets are really evaluated."""
    from coilgen.eval import fast
    from coilgen.physics import EvalGrid

    grid = EvalGrid(coil=65, surf_theta=9, surf_phi=17, plasma_theta=33, plasma_phi=17)
    calls = []
    original = fast.evaluate_many

    def evaluate_many(r_cos, *args, **kw):
        calls.append(len(r_cos))
        return original(r_cos, *args, grid=grid, **kw)

    monkeypatch.setattr(fast, "evaluate_many", functools.wraps(original)(evaluate_many))
    return calls


def test_physics_backend(toy_set, toy_predictions, coarse, tmp_path):
    df, summary = harness.evaluate_coilsets(toy_set, *toy_predictions, cache_root=tmp_path)
    assert sum(coarse) == 4  # rows of one boundary share their coilset
    assert list(df["requirements_id"]) == list(toy_set.requirements_id)
    a = np.where(toy_set.boundary_id == "A", 0.2, 0.25)
    np.testing.assert_allclose(df["achieved/d_CP"], (0.45 - a) / a, rtol=2e-3)
    np.testing.assert_allclose(df["achieved/kappa"], a / 0.45, rtol=1e-6)
    np.testing.assert_allclose(df["total_length"], toy_set.n_coils * 2 * np.pi * 0.45)
    assert not df["crosses_plasma"].any()
    assert summary["groups"]["all"]["mean"] == pytest.approx(df["score"].mean())
    again, _ = harness.evaluate_coilsets(toy_set, *toy_predictions, cache_root=tmp_path)
    assert sum(coarse) == 4  # all from the cache
    np.testing.assert_array_equal(again["score"], df["score"])
    assert set(groups(df)) >= {"all", "no_loose", "nfp3_nc4", "nfp3_nc5"}
    json.dumps(summary)


def test_invalid_predictions_score_zero(toy_set, toy_predictions, coarse, tmp_path):
    coeffs, currents, n_coils = toy_predictions
    n_coils[0] = 4  # wrong count
    n_coils[1] = 0  # model failure
    coeffs[2, 0, 0, 3] = np.nan
    currents[3] = 0.0  # no field: DESC gives NaN
    coeffs[4, 1] = 0.0  # a coil collapsed to a point
    df, summary = harness.evaluate_coilsets(toy_set, coeffs, currents, n_coils, cache_root=tmp_path)
    assert (df["score"][:5] == 0).all() and not df["strict"][:5].any()
    assert np.isinf(df["violation/eps"][:5]).all()
    assert df["score"][5] > 0
    assert summary["n_wrong_coil_count"] == 2 and summary["n_invalid"] == 3
    assert summary["groups"]["all"]["p10"] == 0


def test_desc_backend_resumes(toy_set, toy_predictions, monkeypatch, tmp_path):
    """The DESC backend with a fake evaluator: chunks, cut checkpoint, errors, cache."""
    import pandas as pd

    from coilgen.analysis import desc_runner

    ran = []

    def run_jobs(jobs, rows, out_path, equilibrium_ids, max_jobs=None):
        todo = [j for j in jobs if j.key not in desc_runner.done_keys(out_path)]
        for j in todo[:max_jobs]:
            assert rows.loc[j.requirements_id, "constellaration_boundary_id"] in equilibrium_ids
            ran.append(j.requirements_id)
            k = len(j.coilset["currents"])
            assert np.shape(j.coilset["coil_x_n"]) == (k, 15)
            bad = j.requirements_id == "r5"
            record = {
                "key": j.key,
                "achieved": [np.nan] * 4 if bad else [0.3, 0.8, 5.0, 0.5 * (1 + 0.25 * (k == 4))],
                "error": "boom" if bad else None,
            }
            with out_path.open("a") as f:
                f.write(json.dumps(record) + "\n")
        return len(todo) - len(todo[:max_jobs]) if todo else None

    monkeypatch.setattr(desc_runner, "run_jobs", run_jobs)
    equilibria = pd.DataFrame({"desc_equilibrium_id": ["e1", "e2"]}, index=["A", "B"])
    monkeypatch.setattr(harness, "load_boundaries", lambda ids: equilibria.loc[list(ids)])
    path = tmp_path / "desc.jsonl"
    run = functools.partial(
        harness.evaluate_coilsets,
        toy_set,
        *toy_predictions,
        backend="desc",
        jsonl=path,
        max_jobs=2,
        cache_root=tmp_path,
    )
    with pytest.raises(harness.PendingJobs) as pending:
        run()
    assert pending.value.left == 2
    with path.open("a") as f:
        f.write('{"key": "cut')
    df, summary = run()
    assert sorted(ran) == ["r0", "r2", "r3", "r5"]
    np.testing.assert_allclose(df["score"], [1, 1, np.exp(-0.25), 1, 1, 0])
    assert df["error"][5] == "boom" and summary["n_evaluator_errors"] == 1
    assert not df["crosses_plasma"].any() and (df["total_length"] > 0).all()


def test_physics_numbers_have_not_moved():
    """Golden values of the official grids. If a deliberate change of ``coilgen.physics`` moves
    them, bump ``harness.PHYSICS_VERSION`` (cached metrics become stale) and update them."""
    from coilgen.eval.fast import evaluate_many

    coeffs, currents = circles(5)
    coeffs = coeffs + 0.004 * np.random.default_rng(0).normal(size=coeffs.shape)
    r_cos, z_sin = np.zeros((1, 5, 9)), np.zeros((1, 5, 9))
    r_cos[0, 0, 4], r_cos[0, 1, 4], z_sin[0, 1, 4] = 1.0, 0.2, 0.2
    r_cos[0, 1, 5] = z_sin[0, 1, 5] = 0.05
    one = np.ones(1, int)
    out = evaluate_many(r_cos, z_sin, coeffs[None], currents[None], 3 * one, 5 * one)
    assert harness.evaluator_version("physics") == "v1-401-81-161-161-161"
    np.testing.assert_allclose(out["metrics"][0], GOLDEN, rtol=1e-9)
