import numpy as np
import pandas as pd
import pytest

from coilgen.data.splits import (
    assign_own_split,
    boundary_hash,
    make_validation_boundaries,
    read_split_file,
    write_split_file,
)
from coilgen.data.tracks import assign_stratum, benchmark_mask, track_counts


def synthetic_results(n_boundaries=400, rows_per=6, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for b in range(n_boundaries):
        nfp = int(rng.integers(2, 6))
        split = "eval" if b % 20 == 0 else "train"
        for _ in range(rows_per):
            nc = 5 if nfp == 3 and rng.random() < 0.5 else int(rng.integers(4, 9))
            has_desc = rng.random() < 0.7
            rows.append(
                {
                    "requirements_id": f"R{len(rows)}",
                    "constellaration_boundary_id": f"B{b}",
                    "split": split,
                    "boundary.n_field_periods": nfp,
                    "reqs/n_coils_per_half_period": nc,
                    "desc_coilset_id": f"C{len(rows)}" if has_desc else None,
                    "benchmark/stratification": rng.choice(["tight", "medium", "loose"])
                    if has_desc
                    else None,
                    "benchmark/fixed_shape_track": has_desc and nfp == 3 and nc == 5,
                    "benchmark/variable_shape_track": has_desc,
                    "desc_metrics/normalized_coil_to_coil_min_distances/min": 0.5,
                    "desc_metrics/normalized_coil_to_plasma_min_distances/min": 0.8,
                    "desc_metrics/normalized_coil_curvatures/min": -1.0,
                    "desc_metrics/normalized_coil_curvatures/max": 3.0,
                    "desc_metrics/normalized_field_error/max": 0.01 if has_desc else np.nan,
                }
            )
    return pd.DataFrame(rows)


def test_boundary_hash_is_deterministic_and_uniform():
    u = [boundary_hash(f"B{i}", "salt") for i in range(2000)]
    assert boundary_hash("B1", "salt") == u[1]
    assert boundary_hash("B1", "other") != u[1]
    assert 0.45 < np.mean(u) < 0.55 and min(u) >= 0 and max(u) < 1


def test_validation_split_is_stratified_and_disjoint(tmp_path):
    df = synthetic_results()
    ids = make_validation_boundaries(df, 0.1, "s")
    train_b = df.loc[df.split == "train", "constellaration_boundary_id"].unique()
    assert set(ids) <= set(train_b)
    assert abs(len(ids) - 0.1 * len(train_b)) <= 8  # rounding per cell
    assert make_validation_boundaries(df, 0.1, "s") == ids
    path = tmp_path / "val.txt"
    write_split_file(ids, path, "header line 1\nline 2")
    assert read_split_file(path) == sorted(ids)
    own = assign_own_split(df, ids)
    assert set(own) == {"train", "val", "test"}
    assert not np.any((own == "val") & (df.split == "eval").to_numpy())


def test_benchmark_mask_requires_stratum_and_coilset():
    df = synthetic_results()
    m = benchmark_mask(df, "variable_shape")
    assert df.loc[m, "desc_coilset_id"].notna().all()
    assert df.loc[m, "benchmark/stratification"].notna().all()
    fixed = benchmark_mask(df, "fixed_shape", "tight", split="train")
    sub = df[fixed]
    assert (sub["boundary.n_field_periods"] == 3).all()
    assert (sub["benchmark/stratification"] == "tight").all()
    tc = track_counts(df)
    assert tc["all"].sum() == tc[["tight", "medium", "loose"]].sum().sum()


@pytest.mark.parametrize(
    ("fe", "expected"),
    [(0.001, "tight"), (0.003064, "tight"), (0.005, "medium"), (0.02, "loose"), (np.nan, None)],
)
def test_assign_stratum(fe, expected):
    assert assign_stratum(np.array([fe]), (0.003064, 0.012538))[0] == expected
