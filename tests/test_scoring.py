import math

import numpy as np
import pytest

from coilgen.analysis.scoring import ALPHA, instance_scores, neg_log_score, summarize, violations
from tests.conftest import requires_avx

NAMES = (
    "min_normalized_coil_to_coil_distance",
    "min_normalized_coil_to_plasma_distance",
    "max_normalized_coil_curvature",
    "max_normalized_field_error",
)


def test_perfect_match_scores_one():
    t = np.array([[0.5, 0.8, 3.0, 0.01]])
    out = instance_scores(t, t)
    assert out["score"][0] == pytest.approx(1.0)
    assert out["strict"][0]


def test_directions_and_soft_score():
    t = np.array([0.5, 0.8, 3.0, 0.01])
    g = np.array(
        [0.45, 0.88, 3.3, 0.0125]
    )  # d_CC 10 % short, d_CP better, kappa 10 % over, eps 25 %
    v = violations(g, t)
    np.testing.assert_allclose(v, [0.1, 0.0, 0.1, 0.25], atol=1e-12)
    s = instance_scores(g[None], t[None])["score"][0]
    assert s == pytest.approx(math.exp(-0.25 * (1 + 0 + 1 + 1)))
    assert neg_log_score(v) == pytest.approx(0.75)


def test_nonfinite_and_wrong_coil_count_score_zero():
    t = np.array([[0.5, 0.8, 3.0, 0.01]] * 2)
    g = t.copy()
    g[0, 3] = np.nan
    out = instance_scores(g, t, coil_count_ok=np.array([True, False]))
    assert np.all(out["score"] == 0.0)
    assert not out["strict"].any()


def test_summarize_keys():
    s = summarize(np.array([1.0, 0.5, 0.0]), np.array([True, False, False]))
    assert s["strict_feasibility"] == pytest.approx(1 / 3)
    assert set(s) == {"mean", "median", "p10", "feasibility_rate_0p9", "strict_feasibility"}


@requires_avx
def test_parity_with_upstream_scoring():
    from coilstellaration import types
    from coilstellaration.benchmark import scoring, scoring_types

    rng = np.random.default_rng(0)
    settings = scoring_types.ScoringSettings()
    t = rng.uniform([0.1, 0.5, 1.5, 0.002], [0.7, 1.0, 5.0, 0.2], size=(200, 4))
    g = t * rng.uniform(0.7, 1.3, size=t.shape)
    g[::17] = t[::17]  # exact matches
    ours = instance_scores(g, t)
    for i in range(len(t)):
        mk = lambda a: types.RequirementMetrics(  # noqa: E731
            **dict(zip(NAMES, a.tolist(), strict=True)), n_coils_per_half_period=5
        )
        ref = scoring.score_instance("b", mk(g[i]), mk(t[i]), settings)
        assert ours["score"][i] == pytest.approx(ref.aggregate, rel=1e-12, abs=1e-15)
        assert bool(ours["strict"][i]) == ref.metric_scores.strictly_feasible
        np.testing.assert_allclose(
            ours["violations"][i], [ref.metric_scores.violations[n] for n in NAMES], rtol=1e-12
        )
    assert dict(zip(NAMES, ALPHA, strict=True)) == settings.tolerances
