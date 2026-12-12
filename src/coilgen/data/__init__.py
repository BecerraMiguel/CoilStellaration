"""Data access for coilgen: pinned revisions, column-wise loaders, tracks/strata and splits.

Quick start::

    from coilgen.data import load_results, benchmark_mask, metrics_array

    df = load_results()                                   # 266,549 rows, key columns
    m = benchmark_mask(df, "fixed_shape", "tight", split="eval")
    targets = metrics_array(df[m])                        # [n, 4] benchmark targets
"""

from coilgen.data.config import load_data_config, local_path, snapshot_dir
from coilgen.data.loading import (
    FOURIER_ORDER,
    MAX_COILS,
    METRIC_NAMES,
    N_MODES,
    SHORT_METRIC_NAMES,
    CoilsetArrays,
    boundary_feature_matrix,
    build_coilset_cache,
    coilset_index,
    decode_coilset_json,
    load_boundaries,
    load_coilset_cache,
    load_results,
    metric_source_columns,
    metrics_array,
)
from coilgen.data.splits import assign_own_split, make_validation_boundaries, read_split_file
from coilgen.data.tracks import (
    STRATA,
    TRACKS,
    assign_stratum,
    benchmark_mask,
    stratum_thresholds,
    track_counts,
)

__all__ = [
    "FOURIER_ORDER",
    "MAX_COILS",
    "METRIC_NAMES",
    "N_MODES",
    "SHORT_METRIC_NAMES",
    "STRATA",
    "TRACKS",
    "CoilsetArrays",
    "assign_own_split",
    "assign_stratum",
    "benchmark_mask",
    "boundary_feature_matrix",
    "build_coilset_cache",
    "coilset_index",
    "decode_coilset_json",
    "load_boundaries",
    "load_coilset_cache",
    "load_data_config",
    "load_results",
    "local_path",
    "make_validation_boundaries",
    "metric_source_columns",
    "metrics_array",
    "read_split_file",
    "snapshot_dir",
    "stratum_thresholds",
    "track_counts",
]
