import time

import numpy as np
import pandas as pd
import pytest

from coilgen.analysis.scoring import summarize
from coilgen.eval import stats


def table(n_boundaries=40, per=6, seed=0, shift=0.0):
    """Synthetic harness table whose scores share a strong per-boundary effect."""
    rng = np.random.default_rng(seed)
    n = n_boundaries * per
    b = np.repeat(np.arange(n_boundaries), per)
    score = np.clip(rng.normal(0.5, 0.25, n_boundaries)[b] + rng.normal(shift, 0.02, n), 0, 1)
    v = np.where(rng.random((n, 4)) < 0.5, 0.0, rng.exponential(0.2, (n, 4)))
    return pd.DataFrame(
        {
            "requirements_id": [f"r{i}" for i in range(n)],
            "boundary_id": [f"b{i}" for i in b],
            "stratum": np.array(["tight", "medium", "loose"])[np.arange(n) % 3],
            "nfp": 3,
            "nc": 4 + np.arange(n) % 2,
            "weight": 1.0,
            "score": score,
            "strict": score > 0.7,
            **{f"violation/{m}": v[:, i] for i, m in enumerate(("d_CC", "d_CP", "kappa", "eps"))},
        }
    )


def test_unweighted_aggregates_are_the_benchmarks():
    df = table()
    expected = summarize(df["score"], df["strict"])
    assert stats.aggregate(df["score"], df["strict"]) == expected
    assert stats.aggregate(df["score"], df["strict"], np.full(len(df), 2.0)) == expected


def test_weights_act_like_repeated_rows():
    rng = np.random.default_rng(1)
    score, k = rng.random(50), rng.integers(1, 5, 50)
    strict = score > 0.5
    got = stats.aggregate(score, strict, k.astype(float))
    rep = np.repeat(score, k)
    assert got["mean"] == pytest.approx(rep.mean())
    assert got["strict_feasibility"] == pytest.approx((rep > 0.5).mean())
    assert got["median"] == np.quantile(rep, 0.5, method="inverted_cdf")


def test_bootstrap_resamples_boundaries():
    """The interval matches a literal resampling of whole boundaries and is much wider than one
    that wrongly treats rows as independent."""
    df = table()
    ci = stats.bootstrap_ci(df["score"], df["strict"], df["boundary_id"])
    by_boundary = [g.to_numpy() for _, g in df.groupby("boundary_id")["score"]]
    rng = np.random.default_rng(5)
    literal = []
    for _ in range(2000):
        pick = rng.integers(0, len(by_boundary), len(by_boundary))
        x = np.concatenate([by_boundary[i] for i in pick])
        literal.append([x.mean(), np.median(x), np.quantile(x, 0.1)])
    for name, sample in zip(("mean", "median", "p10"), np.array(literal).T, strict=True):
        np.testing.assert_allclose(ci[name], np.quantile(sample, [0.025, 0.975]), atol=0.035)
    rows = stats.bootstrap_ci(df["score"], df["strict"], np.arange(len(df)))
    assert np.ptp(ci["mean"]) > 2 * np.ptp(rows["mean"])


def test_bootstrap_is_fast_enough():
    df = table(690, 12)
    t0 = time.perf_counter()
    stats.breakdown(df)
    assert time.perf_counter() - t0 < 20


def test_paired_comparison():
    a, b = table(shift=0.02), table(shift=0.0)
    kw = {"boundary_id": a["boundary_id"]}
    same = stats.paired_comparison(a["score"], a["score"], a["strict"], a["strict"], **kw)
    assert same["mean"] == {"difference": 0.0, "ci95": [0.0, 0.0], "p": 1.0}
    out = stats.compare_frames(a, b.sample(frac=1, random_state=0))
    d = a["score"] - b["score"]
    assert out["mean"]["difference"] == pytest.approx(d.mean())
    assert out["mean"]["ci95"][0] < d.mean() < out["mean"]["ci95"][1]
    assert out["mean"]["p"] < 0.01
    strict = out["strict_feasibility"]
    net = (strict["only_a"] - strict["only_b"]) / len(a)
    assert strict["difference"] == pytest.approx(net)
    with pytest.raises(ValueError, match="different instances"):
        stats.compare_frames(a, b.iloc[1:])


def test_paired_comparison_of_seed_averages():
    """A strict rate averaged over seeds is not rounded up to a pass."""
    b = np.array([0.0, 1 / 3, 1.0, 0.0])
    a = np.array([1 / 3, 1 / 3, 1 / 3, 0.0])
    out = stats.paired_comparison(a, b, a, b, np.arange(4))["strict_feasibility"]
    assert out["difference"] == pytest.approx((a - b).mean())
    assert (out["only_a"], out["only_b"]) == (1, 1)


def test_violation_stats():
    v = np.array([[0, 0.5e-3, 1, np.inf], [0, 0, 3, np.inf], [0, 0, 2, 0.1], [0, 0, 0, 0]])
    out = stats.violation_stats(v)
    assert out["d_CC"] == out["d_CP"] == {"violated_share": 0.0, "median_violation": None}
    assert out["kappa"] == {"violated_share": 0.75, "median_violation": 2.0}
    assert out["eps"]["violated_share"] == 0.75 and np.isinf(out["eps"]["median_violation"])


def test_breakdown_groups():
    df = table()
    out = stats.breakdown(df, n_boot=50)
    assert list(out) == ["all", "tight", "medium", "loose", "no_loose", "nfp3_nc4", "nfp3_nc5"]
    assert out["no_loose"]["n"] == out["tight"]["n"] + out["medium"]["n"]
    tight = df[df["stratum"] == "tight"]
    assert out["tight"]["mean"] == pytest.approx(tight["score"].mean())


def test_aggregate_seeds():
    out = stats.aggregate_seeds([{"mean": 1.0, "n": 5, "ci95": {}}, {"mean": 3.0, "n": 5}])
    assert out["mean"] == {"mean": 2.0, "sd": pytest.approx(2**0.5), "values": [1.0, 3.0]}
    assert set(out) == {"mean", "n"}
