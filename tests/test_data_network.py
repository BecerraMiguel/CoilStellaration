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
