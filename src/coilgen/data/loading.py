"""Column-wise loaders for the CoilStellaration dataset and the ConStellaration boundaries.

Design rules (PC Ryzen, 5.7 GB RAM): read parquet **by columns** with ``pyarrow``; never load the
``coilsets`` JSON column wholesale (it is decoded once, in streaming, into a memory-mapped cache);
never touch the ``metrics`` subset (213 GB).

Conventions (verified in Phase 1, see ``docs/reports/01_eda.md``):

- One ``results`` row = one sample = one (boundary, sampled requirements) pair. ``requirements_id``
  is unique per row and is used as the row key.
- Lengths are normalised to major radius ``R = 1 m`` and currents to an on-axis average field
  ``B0 = 1 T``. Normalised metrics divide/multiply by the minor radius ``a`` that DESC computes on
  the row's equilibrium (``desc_metrics/minor_radius``).
- Coil Fourier coefficients use DESC's ``FourierXYZCoil`` layout
  ``[sin N, ..., sin 1, const, cos 1, ..., cos N]`` with ``N = 7`` (15 coefficients); only the
  unique coils of one half field period are stored.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as pads
import pyarrow.parquet as pq

from coilgen.data.config import load_data_config, local_path, snapshot_dir

FOURIER_ORDER = 7
N_MODES = 2 * FOURIER_ORDER + 1
MAX_COILS = 8

METRIC_NAMES: tuple[str, ...] = (
    "min_normalized_coil_to_coil_distance",
    "min_normalized_coil_to_plasma_distance",
    "max_normalized_coil_curvature",
    "max_normalized_field_error",
)
"""Order of ``RequirementMetrics`` (and of the ONNX ``requirement_metrics`` input)."""

SHORT_METRIC_NAMES: tuple[str, ...] = ("d_CC", "d_CP", "kappa", "eps")

KEY_COLUMNS: tuple[str, ...] = (
    "requirements_id",
    "constellaration_boundary_id",
    "regcoil_coilset_id",
    "desc_coilset_id",
    "desc_metrics_id",
    "boundary.n_field_periods",
    "reqs/n_coils_per_half_period",
    "benchmark/stratification",
    "benchmark/fixed_shape_track",
    "benchmark/variable_shape_track",
    "baseline_labels/used_for_ml_baseline",
    "baseline_labels/meets_relative_error_thresholds",
)

REQS_COLUMNS: tuple[str, ...] = (
    "reqs/normalized_min_coil_to_coil_distance",
    "reqs/normalized_min_coil_plasma_distance",
    "reqs/regcoil_winding_surface_plasma_distance",
    "reqs/normalized_max_coil_curvature",
    "reqs/coil_fourier_order",
    "reqs/desc_objective_lambda_log10",
    "reqs/desc_x_scale_mode",
    "reqs/regcoil_maximum_normalized_field_error",
)


def metric_source_columns(prefix: str = "desc_metrics") -> tuple[str, ...]:
    """Flattened columns needed to build the 4 benchmark metrics of ``prefix``'s coilset.

    Mirrors upstream ``data_utils.REQUIREMENT_METRICS_COLUMNS`` (curvatures are signed by
    convexity, so both their min and max are needed).
    """
    return (
        f"{prefix}/normalized_coil_to_coil_min_distances/min",
        f"{prefix}/normalized_coil_to_plasma_min_distances/min",
        f"{prefix}/normalized_coil_curvatures/min",
        f"{prefix}/normalized_coil_curvatures/max",
        f"{prefix}/normalized_field_error/max",
    )


def metrics_array(df: pd.DataFrame, prefix: str = "desc_metrics") -> np.ndarray:
    """The 4 benchmark metrics of each row as a float array, shape ``[n_rows, 4]``.

    Columns follow :data:`METRIC_NAMES`. For ``prefix="desc_metrics"`` these are exactly the
    benchmark *targets* (upstream ``row_to_requirement_metrics``); for ``"regcoil_metrics"`` they
    are the metrics the REGCOIL warm start achieved. Missing values give NaN.
    """
    cc, cp, kmin, kmax, eps = (df[c].to_numpy(dtype=float) for c in metric_source_columns(prefix))
    kappa = np.fmax(kmax, -kmin)
    kappa[np.isnan(kmax) | np.isnan(kmin)] = np.nan
    return np.stack([cc, cp, kappa, eps], axis=1)


def results_files(split: str | None = None) -> list[Path]:
    """Parquet files of the ``results`` subset (``split`` in {None, "train", "eval"})."""
    cfg = load_data_config()
    root = snapshot_dir(cfg.coilstellaration, allow_patterns=["results/*"]) / "results"
    files = sorted(root.glob("*.parquet"))
    if split is not None:
        files = [f for f in files if f.name.startswith(f"{split}-")]
    if not files:
        raise FileNotFoundError(f"no results parquet files for split={split!r} under {root}")
    return files


def results_schema() -> list[str]:
    """All column names of the ``results`` subset."""
    return pq.read_schema(results_files("eval")[0]).names


def load_results(
    columns: Sequence[str] | None = None,
    split: str | None = None,
    filter_expr: pads.Expression | None = None,
) -> pd.DataFrame:
    """Selected columns of the ``results`` subset as a DataFrame, with a ``split`` column.

    Args:
        columns: Columns to read; defaults to :data:`KEY_COLUMNS` + :data:`REQS_COLUMNS` + the
            DESC and REGCOIL metric source columns + the stratification column inputs.
        split: ``"train"``, ``"eval"`` or ``None`` (both).
        filter_expr: Optional ``pyarrow.dataset`` row filter.

    Memory: the default selection over all 266,549 rows is ~200 MB.
    """
    if columns is None:
        columns = default_columns()
    columns = list(dict.fromkeys(columns))
    frames = []
    for f in results_files(split):
        ds = pads.dataset(f, format="parquet")
        table = ds.to_table(columns=columns, filter=filter_expr)
        frame = table.to_pandas()
        frame["split"] = "eval" if f.name.startswith("eval-") else "train"
        frames.append(frame)
    df = pd.concat(frames, ignore_index=True)
    df["split"] = df["split"].astype("category")
    return df


def default_columns() -> list[str]:
    return [
        *KEY_COLUMNS,
        *REQS_COLUMNS,
        *metric_source_columns("desc_metrics"),
        *metric_source_columns("regcoil_metrics"),
        "desc_metrics/normalized_field_error/mean",
        "regcoil_metrics/normalized_field_error/mean",
        "desc_metrics/minor_radius",
        "regcoil_metrics_id",
    ]


# ----------------------------------------------------------------------------------------------
# Boundaries (ConStellaration `default` subset)
# ----------------------------------------------------------------------------------------------

BOUNDARY_COLUMNS: tuple[str, ...] = (
    "plasma_config_id",
    "boundary.r_cos",
    "boundary.z_sin",
    "boundary.n_field_periods",
    "boundary.is_stellarator_symmetric",
    "misc.desc_equilibrium_id",
    "metrics.aspect_ratio",
    "metrics.max_elongation",
    "metrics.average_triangularity",
    "metrics.edge_rotational_transform_over_n_field_periods",
    "metrics.minimum_normalized_magnetic_gradient_scale_length",
    "metrics.qi",
)


def load_boundaries(boundary_ids: Iterable[str] | None = None, cache: bool = True) -> pd.DataFrame:
    """ConStellaration boundaries referenced by CoilStellaration, indexed by boundary id.

    Columns: ``r_cos`` and ``z_sin`` (object columns holding float arrays of shape
    ``[n_pol, n_tor]`` = ``[5, 9]``, poloidal m = 0..4, toroidal n = -4..4), ``n_field_periods``,
    ``is_stellarator_symmetric``, ``desc_equilibrium_id`` and a few ConStellaration metrics.

    The first call reads the three ``default`` parquet files (~0.6 GB, column subset) and caches
    the 14,496 referenced boundaries in ``data/boundaries.parquet``.
    """
    path = local_path("boundaries.parquet")
    if cache and path.exists():
        df = pd.read_parquet(path)
    else:
        wanted = set(load_results(["constellaration_boundary_id"])["constellaration_boundary_id"])
        cfg = load_data_config()
        root = snapshot_dir(cfg.constellaration, allow_patterns=["data/*", "README.md"]) / "data"
        ds = pads.dataset(sorted(root.glob("*.parquet")), format="parquet")
        table = ds.to_table(
            columns=list(BOUNDARY_COLUMNS),
            filter=pads.field("plasma_config_id").isin(pa.array(sorted(wanted))),
        )
        df = table.to_pandas().drop_duplicates("plasma_config_id").set_index("plasma_config_id")
        df = df.rename(
            columns={
                "boundary.r_cos": "r_cos_list",
                "boundary.z_sin": "z_sin_list",
                "boundary.n_field_periods": "n_field_periods",
                "boundary.is_stellarator_symmetric": "is_stellarator_symmetric",
                "misc.desc_equilibrium_id": "desc_equilibrium_id",
            }
        )
        df.columns = [c.replace("metrics.", "cst/") for c in df.columns]
        if cache:
            df.to_parquet(path)
    df["r_cos"] = [np.stack(list(v)).astype(float) for v in df["r_cos_list"]]
    df["z_sin"] = [np.stack(list(v)).astype(float) for v in df["z_sin_list"]]
    df = df.drop(columns=["r_cos_list", "z_sin_list"])
    if boundary_ids is not None:
        df = df.loc[list(boundary_ids)]
    return df


def boundary_feature_matrix(boundaries: pd.DataFrame) -> np.ndarray:
    """Flattened ``[r_cos, z_sin]`` per boundary, shape ``[n_boundaries, 2 * 5 * 9]`` (m, R=1)."""
    return np.stack(
        [
            np.concatenate([r.ravel(), z.ravel()])
            for r, z in zip(boundaries.r_cos, boundaries.z_sin, strict=False)
        ]
    )


# ----------------------------------------------------------------------------------------------
# Coilsets
# ----------------------------------------------------------------------------------------------


@dataclass
class CoilsetArrays:
    """A batch of coilsets padded to :data:`MAX_COILS` coils.

    Attributes:
        ids: coilset ids, shape ``[n]``.
        xyz: Fourier coefficients, shape ``[n, MAX_COILS, 3, n_modes]`` (x, y, z rows; DESC layout
            ``[sin N..sin 1, const, cos 1..cos N]``; metres with R = 1 m; ``n_modes`` = 15 for DESC,
            21 for REGCOIL). Padded coils/modes are 0.
        currents: shape ``[n, MAX_COILS]`` in A (B0 = 1 T normalisation). Padded coils are 0.
        n_coils: unique coils per half period, shape ``[n]``.
        n_field_periods: shape ``[n]``.
        stellsym: stellarator symmetry flag, shape ``[n]``.
    """

    ids: np.ndarray
    xyz: np.ndarray
    currents: np.ndarray
    n_coils: np.ndarray
    n_field_periods: np.ndarray
    stellsym: np.ndarray

    def __len__(self) -> int:
        return len(self.ids)

    def take(self, idx: np.ndarray | Sequence[int]) -> CoilsetArrays:
        idx = np.asarray(idx)
        return CoilsetArrays(
            ids=self.ids[idx],
            xyz=np.asarray(self.xyz[idx]),
            currents=np.asarray(self.currents[idx]),
            n_coils=self.n_coils[idx],
            n_field_periods=self.n_field_periods[idx],
            stellsym=self.stellsym[idx],
        )

    def coilset_dict(self, i: int) -> dict:
        """Coilset ``i`` as the JSON-like dict upstream ``types.Coilset`` validates."""
        nc = int(self.n_coils[i])
        x = np.asarray(self.xyz[i, :nc])
        return {
            "coil_x_n": x[:, 0].tolist(),
            "coil_y_n": x[:, 1].tolist(),
            "coil_z_n": x[:, 2].tolist(),
            "currents": np.asarray(self.currents[i, :nc]).tolist(),
            "n_field_periods": int(self.n_field_periods[i]),
            "is_stellarator_symmetric": bool(self.stellsym[i]),
        }


def decode_coilset_json(payload: str) -> dict:
    """Decode one coilset JSON into arrays.

    Returns a dict with ``xyz`` (shape ``[n_coils, 3, 2N+1]``), ``currents`` (``[n_coils]``),
    ``n_field_periods`` and ``is_stellarator_symmetric``.
    """
    d = json.loads(payload)
    xyz = np.stack(
        [np.asarray(d["coil_x_n"]), np.asarray(d["coil_y_n"]), np.asarray(d["coil_z_n"])], axis=1
    ).astype(float)
    return {
        "xyz": xyz,
        "currents": np.asarray(d["currents"], dtype=float),
        "n_field_periods": int(d["n_field_periods"]),
        "is_stellarator_symmetric": bool(d["is_stellarator_symmetric"]),
    }


def coilset_files() -> list[Path]:
    cfg = load_data_config()
    root = snapshot_dir(cfg.coilstellaration, allow_patterns=["coilsets/*"]) / "coilsets"
    return sorted(root.glob("part-*.parquet"))


def _cache_paths(kind: str) -> dict[str, Path]:
    names = ("ids", "xyz", "currents", "n_coils", "n_field_periods", "stellsym")
    return {n: local_path("coilsets", f"{kind}_{n}.npy") for n in names}


CACHE_N_MODES = {"desc": N_MODES, "regcoil": 21}
"""Fourier modes stored per kind: DESC coilsets are all order 7; REGCOIL coilsets reach order 10
(shorter ones are zero-padded symmetrically around the constant term, like upstream
``coilset_utils.pad_coilset_to_fourier_order``)."""


def build_coilset_cache(kind: str = "desc", batch_size: int = 2048) -> CoilsetArrays:
    """Decode every ``kind`` coilset (``"desc"`` or ``"regcoil"``) into ``.npy`` files in ``data/``.

    Streams the 2.3 GB ``coilsets`` subset batch by batch (peak memory ~0.5 GB plus the output
    memmap). Coefficients are stored in float64 so cached coilsets can be scored exactly.
    """
    id_col = {"desc": "desc_coilset_id", "regcoil": "regcoil_coilset_id"}[kind]
    n_modes = CACHE_N_MODES[kind]
    wanted_ids = load_results([id_col])[id_col].dropna().unique()
    wanted = set(wanted_ids.tolist())
    n = len(wanted)
    paths = _cache_paths(kind)
    xyz = np.lib.format.open_memmap(
        paths["xyz"], mode="w+", dtype=np.float64, shape=(n, MAX_COILS, 3, n_modes)
    )
    currents = np.zeros((n, MAX_COILS))
    n_coils = np.zeros(n, dtype=np.int8)
    nfp = np.zeros(n, dtype=np.int8)
    stellsym = np.zeros(n, dtype=bool)
    ids: list[str] = []
    k = 0
    for f in coilset_files():
        pf = pq.ParquetFile(f)
        for batch in pf.iter_batches(batch_size=batch_size, columns=["id", "json"]):
            for cid, payload in zip(
                batch.column(0).to_pylist(), batch.column(1).to_pylist(), strict=False
            ):
                if cid not in wanted:
                    continue
                c = decode_coilset_json(payload)
                nc, _, nm = c["xyz"].shape
                if nm > n_modes or nm % 2 == 0:
                    raise ValueError(f"coilset {cid}: unexpected {nm} Fourier modes")
                pad = (n_modes - nm) // 2  # symmetric padding keeps the DESC layout
                xyz[k, :nc, :, pad : n_modes - pad] = c["xyz"]
                currents[k, :nc] = c["currents"]
                n_coils[k] = nc
                nfp[k] = c["n_field_periods"]
                stellsym[k] = c["is_stellarator_symmetric"]
                ids.append(cid)
                k += 1
    if k != n:
        raise RuntimeError(f"found {k} of {n} {kind} coilsets")
    xyz.flush()
    del xyz
    np.save(paths["ids"], np.asarray(ids))
    np.save(paths["currents"], currents)
    np.save(paths["n_coils"], n_coils)
    np.save(paths["n_field_periods"], nfp)
    np.save(paths["stellsym"], stellsym)
    return load_coilset_cache(kind)


def load_coilset_cache(kind: str = "desc", build: bool = True) -> CoilsetArrays:
    """The cached coilsets of ``kind``; ``xyz`` is memory-mapped (read-only)."""
    paths = _cache_paths(kind)
    if not all(p.exists() for p in paths.values()):
        if not build:
            raise FileNotFoundError(f"no {kind} coilset cache; run build_coilset_cache({kind!r})")
        return build_coilset_cache(kind)
    return CoilsetArrays(
        ids=np.load(paths["ids"]),
        xyz=np.load(paths["xyz"], mmap_mode="r"),
        currents=np.load(paths["currents"]),
        n_coils=np.load(paths["n_coils"]),
        n_field_periods=np.load(paths["n_field_periods"]),
        stellsym=np.load(paths["stellsym"]),
    )


def coilset_index(arrays: CoilsetArrays) -> dict[str, int]:
    """Map coilset id -> row in ``arrays``."""
    return {cid: i for i, cid in enumerate(arrays.ids.tolist())}
