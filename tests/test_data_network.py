"""Checks against the real dataset. Need the Hugging Face cache (or network): opt-in with
``uv run pytest -m network tests/``."""

import pytest

pytestmark = [pytest.mark.network, pytest.mark.slow]


def test_track_and_stratum_counts_match_paper():
    from coilgen.data import load_results, track_counts

    tc = track_counts(load_results()).set_index(["track", "split"])["all"]
    assert tc[("fixed_shape", "train")] == 53_206
    assert tc[("fixed_shape", "eval")] == 2_771
    assert tc[("variable_shape", "train")] == 155_850
    assert tc[("variable_shape", "eval")] == 8_058


def test_validation_split_file_matches_generator():
    from coilgen.data import load_data_config, load_results, make_validation_boundaries
    from coilgen.data.splits import read_split_file

    vs = load_data_config().validation_split
    df = load_results()
    assert make_validation_boundaries(df, vs.fraction, vs.salt) == read_split_file()


@pytest.mark.parametrize("label", ["mlp_DHm", "direct@083eae4:model", "res_mlp_ensemble_DPg"])
def test_published_rows_are_aligned_with_the_dataset(label):
    """The curvature of the published coilsets explains the published violations only if every row
    is matched to its own targets (the October 2026 submissions use another row order)."""
    import json

    import numpy as np

    from coilgen.analysis import curves
    from coilgen.analysis.public_results import (
        aligned_instances,
        benchmark_instances,
        list_submissions,
    )
    from coilgen.data import METRIC_NAMES, load_results
    from coilgen.data.loading import default_columns

    column = f"violation/{METRIC_NAMES[2]}"
    results = load_results([*default_columns(), "desc_metrics/minor_radius"], split="eval")
    inst = benchmark_instances("fixed_shape", results)
    sub = next(s for s in list_submissions() if label in s.label)
    rows = aligned_instances(sub, "fixed_shape", ("coilset_json", column), results)
    kappa = []
    for payload in rows["coilset_json"]:
        c = json.loads(payload)
        xyz = np.stack([c["coil_x_n"], c["coil_y_n"], c["coil_z_n"]], 1)
        kappa.append(curves.curvature(xyz, 401).max())
    target = inst[f"t/{METRIC_NAMES[2]}"].to_numpy()
    v = np.maximum(np.array(kappa) * inst["desc_metrics/minor_radius"].to_numpy() / target - 1, 0)
    np.testing.assert_allclose(v, rows[column], atol=1e-6)
