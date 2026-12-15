import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from coilgen.eval import sets
from coilgen.eval.sets import BOUNDARY, ID, NC, NFP, STRATUM


def validation_rows(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    b = rng.integers(0, 200, n)
    return pd.DataFrame(
        {
            ID: [f"r{i}" for i in range(n)],
            BOUNDARY: [f"b{i}" for i in b],
            NFP: 2 + b % 3,
            NC: 4 + (rng.random(n) ** 3 * 4).astype(int),
            STRATUM: rng.choice(["tight", "medium", "loose"], n),
        }
    )


def test_dev300_generator():
    rows = validation_rows()
    ids = sets.make_dev300(rows)
    assert ids == sets.make_dev300(rows.sample(frac=1, random_state=1))  # row order is irrelevant
    dev = rows[rows[ID].isin(ids)]
    assert len(ids) == len(set(ids)) == 300
    assert dev[STRATUM].value_counts().to_dict() == sets.DEV300_QUOTA
    keys = [STRATUM, NFP, NC]
    assert dev.groupby(keys).ngroups == rows.groupby(keys).ngroups  # every cell is present
    assert dev[BOUNDARY].value_counts().max() <= 6


def test_weights_restore_natural_proportions():
    rows = validation_rows()
    dev = rows[rows[ID].isin(sets.make_dev300(rows))]
    w = sets.natural_weights(rows, dev)
    assert w.mean() == pytest.approx(1)
    for column in (STRATUM, NFP, NC):
        for value in rows[column].unique():
            got = np.average(dev[column] == value, weights=w)
            assert got == pytest.approx((rows[column] == value).mean())


def test_cell_quota():
    np.testing.assert_array_equal(sets._cell_quota(np.array([900, 90, 2]), 60), [54, 5, 1])
    np.testing.assert_array_equal(sets._cell_quota(np.array([3, 2]), 60), [3, 2])


def test_subsets_are_nested(toy_set):
    small, large = toy_set.subset(2), toy_set.subset(4)
    assert len(small) == 2 and set(small.requirements_id) < set(large.requirements_id)
    assert toy_set.subset(100) is toy_set


def test_package_does_not_import_jax():
    modules = "coilgen.eval, coilgen.eval." + ", coilgen.eval.".join(
        ("sets", "stats", "cache", "harness", "onnx_model")
    )
    code = f"import sys, {modules}; sys.exit('jax' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


@pytest.mark.network
@pytest.mark.parametrize("track", ["fixed_shape", "variable_shape"])
def test_dev300_file_matches_generator(track):
    from coilgen.data import read_split_file

    ids = read_split_file(sets.dev300_path(track))
    assert ids == sets.make_dev300(sets._own_validation_rows(track))


@pytest.mark.network
@pytest.mark.parametrize("track", ["fixed_shape", "variable_shape"])
def test_real_sets(track):
    from coilgen.data import read_split_file

    dev, full, test = (sets.load_eval_set(s, track) for s in sets.SETS)
    val = set(read_split_file())
    assert len(dev) == 300 and set(dev.requirements_id) <= set(full.requirements_id)
    assert set(full.boundary_id) <= val and not set(test.boundary_id) & val
    assert len(test) == {"fixed_shape": 2771, "variable_shape": 8058}[track]
    for stratum in ("tight", "medium", "loose"):
        share = np.average(dev.stratum == stratum, weights=dev.weights)
        assert share == pytest.approx((full.stratum == stratum).mean())
    assert test.r_cos.shape == (len(test), 5, 9) and np.isfinite(test.targets).all()
