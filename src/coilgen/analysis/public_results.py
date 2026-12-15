"""Lazy access to the public per-instance leaderboard results (block B of Phase 1).

Source: ``proxima-fusion/coilstellaration-bench-results`` at the revision pinned in
``configs/data.yaml``. Each finished submission has three files named
``<user>/<repo>_<commit>_<onnx-stem>.{json,parquet,onnx}``: a summary JSON (``model``,
``commit_hash``, ``n_parameters``, ``submitted_time``, ``tracks{...}``), a parquet with one row per
eval instance (``track, stratum, boundary_id, score, strictly_feasible, violation/<4>,
soft_score/<4>, inference_time_s, coilset_json``) and the submitted ONNX graph.

**Rule (D-018):** these are eval-split instances. Use them for analysis only; never for training or
for tuning anything that will be trained. ``coilset_json`` is never loaded here.

Instance alignment: the parquet has no row id, only ``boundary_id``. The evaluator iterates the
benchmark rows of each (track, stratum) in upstream's order: eval ``results`` rows filtered by
track and stratum, in file order, then stably sorted by boundary id. :func:`benchmark_instances`
rebuilds that order; ``scripts/fase1/public_results.py`` verifies it per instance (boundary ids
must match and the circle baseline's curvature violation, which depends only on the row's minor
radius and curvature target, must be reproduced).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from coilgen.data.config import load_data_config, local_path, snapshot_dir
from coilgen.data.loading import METRIC_NAMES, load_results, metrics_array
from coilgen.data.tracks import STRATA, benchmark_mask

SCORE_COLUMNS: tuple[str, ...] = (
    "track",
    "stratum",
    "boundary_id",
    "score",
    "strictly_feasible",
    *(f"violation/{m}" for m in METRIC_NAMES),
    "inference_time_s",
)


@dataclass(frozen=True)
class Submission:
    """One finished leaderboard submission (one ONNX file at one commit)."""

    sub_id: str
    model: str
    commit: str
    onnx_stem: str
    submitted: str
    n_parameters: int | None
    json_path: Path
    parquet_path: Path
    onnx_path: Path
    summary: dict

    @property
    def label(self) -> str:
        return f"{self.model.split('/')[-1]}@{self.commit[:7]}:{self.onnx_stem}"


def results_root(download_onnx: bool = False) -> Path:
    cfg = load_data_config()
    patterns = ["*.json", "*.parquet", "*.md"] + (["*.onnx"] if download_onnx else [])
    return snapshot_dir(cfg.bench_results, allow_patterns=patterns)


def list_submissions(root: Path | None = None) -> list[Submission]:
    """All finished submissions, sorted by submission time."""
    root = root or results_root()
    subs = []
    for jp in sorted(root.glob("*/*.json")):
        d = json.loads(jp.read_text())
        if d.get("status") != "FINISHED":
            continue
        commit = d["commit_hash"]
        stem = jp.name[: -len(".json")]
        onnx_stem = stem.split(f"_{commit}_", 1)[1]
        sub_id = f"{d['model']}@{commit[:7]}:{onnx_stem}"
        subs.append(
            Submission(
                sub_id=sub_id,
                model=d["model"],
                commit=commit,
                onnx_stem=onnx_stem,
                submitted=d.get("submitted_time", ""),
                n_parameters=d.get("n_parameters"),
                json_path=jp,
                parquet_path=jp.with_suffix(".parquet"),
                onnx_path=jp.with_suffix(".onnx"),
                summary=d,
            )
        )
    return sorted(subs, key=lambda s: (s.submitted, s.sub_id))


def summary_table(subs: list[Submission]) -> pd.DataFrame:
    """One row per (submission, track) with the official aggregates and per-stratum strict/mean."""
    rows = []
    for s in subs:
        for track, t in s.summary.get("tracks", {}).items():
            if not t:
                continue
            row = {
                "sub_id": s.sub_id,
                "model": s.model,
                "commit": s.commit[:7],
                "onnx": s.onnx_stem,
                "submitted": s.submitted[:10],
                "n_parameters": s.n_parameters,
                "track": track,
                "n": t.get("n"),
                "mean": t.get("mean"),
                "strict": t.get("strict_feasibility"),
                "median": t.get("median"),
                "p10": t.get("p10"),
                "time_mean_s": (t.get("inference_time") or {}).get("mean"),
            }
            for stratum in STRATA:
                st = t.get("strata", {}).get(stratum, {})
                row[f"strict_{stratum}"] = st.get("strict_feasibility")
                row[f"mean_{stratum}"] = st.get("mean")
            rows.append(row)
    return pd.DataFrame(rows)


def load_instances(sub: Submission, columns: tuple[str, ...] = SCORE_COLUMNS) -> pd.DataFrame:
    """Per-instance results of one submission (never ``coilset_json`` unless asked)."""
    return pq.read_table(sub.parquet_path, columns=list(columns)).to_pandas()


LEGACY_ORDER_BEFORE = "2026-11-01"
"""Submissions scored before this date list the rows of a boundary in another order."""


def legacy_row_order(track: str, results: pd.DataFrame | None = None) -> np.ndarray:
    """``instance`` id of each row of a parquet file scored before :data:`LEGACY_ORDER_BEFORE`.

    The evaluator sorted the rows by boundary with pandas' default (unstable) quicksort until it
    switched to a stable sort, so in the 22 submissions of 2026-10-16 (paper baselines) the rows
    are permuted **within** each boundary with respect to :func:`benchmark_instances`. Found in
    Phase 2: the published violations match the published coilsets only under this order
    (``tests/test_data_network.py`` checks it on this machine's NumPy).
    """
    if results is None:
        results = load_results(split="eval")
    current = benchmark_instances(track, results).set_index("requirements_id")["instance"]
    ids = []
    for stratum in ("loose", "medium", "tight"):
        m = benchmark_mask(results, track, stratum, split="eval")
        ids.append(results[m].sort_values("constellaration_boundary_id")["requirements_id"])
    return current.loc[pd.concat(ids)].to_numpy()


def aligned_instances(
    sub: Submission,
    track: str,
    columns: tuple[str, ...] = SCORE_COLUMNS,
    results: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Rows of ``sub`` for ``track`` in :func:`benchmark_instances` order, with ``instance``."""
    df = load_instances(sub, tuple(dict.fromkeys(("track", *columns))))
    df = df[df["track"] == track].reset_index(drop=True)
    if df.empty:
        return df.assign(instance=[])
    legacy = sub.submitted[:10] < LEGACY_ORDER_BEFORE
    df.insert(0, "instance", legacy_row_order(track, results) if legacy else np.arange(len(df)))
    return df.sort_values("instance", ignore_index=True)


def benchmark_instances(track: str, results: pd.DataFrame | None = None) -> pd.DataFrame:
    """Eval benchmark rows of ``track`` in the evaluator's order (strata concatenated).

    Returns the ``results`` rows plus ``instance`` (0-based position within the track, strata in
    the order loose, medium, tight like the public parquet files) and ``targets`` columns
    ``t/<metric>``.
    """
    if results is None:
        results = load_results(split="eval")
    frames = []
    for stratum in ("loose", "medium", "tight"):
        m = benchmark_mask(results, track, stratum, split="eval")
        sub = results[m].sort_values("constellaration_boundary_id", kind="stable")
        frames.append(sub)
    out = pd.concat(frames, ignore_index=True)
    t = metrics_array(out)
    for i, name in enumerate(METRIC_NAMES):
        out[f"t/{name}"] = t[:, i]
    out["instance"] = np.arange(len(out))
    return out


def master_table(track: str, subs: list[Submission] | None = None, cache: bool = True):
    """Long table instance x submission for ``track`` (cached in ``data/public_results/``).

    Columns: ``sub_id``, ``instance``, ``stratum``, ``boundary_id``, ``score``,
    ``strictly_feasible``, ``v/<short metric>`` (4) and ``inference_time_s``.
    """
    cfg = load_data_config()
    path = local_path(
        "public_results", f"master_{track}_{cfg.bench_results.revision[:7]}_v2.parquet"
    )
    if cache and path.exists():
        return pd.read_parquet(path)
    subs = subs or list_submissions()
    results = load_results(split="eval")
    frames = []
    for s in subs:
        df = aligned_instances(s, track, results=results)
        if df.empty:
            continue
        df.insert(0, "sub_id", s.sub_id)
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    out = out.rename(
        columns={
            f"violation/{m}": f"v/{short}"
            for m, short in zip(METRIC_NAMES, ("d_CC", "d_CP", "kappa", "eps"), strict=True)
        }
    )
    out["sub_id"] = out["sub_id"].astype("category")
    if cache:
        out.to_parquet(path)
    return out


def load_approach_rules(path: Path | None = None) -> list[dict]:
    """Rules of ``configs/fase1/public_approaches.yaml`` (manual classification with sources)."""
    import yaml

    from coilgen.data.config import REPO_ROOT

    path = path or REPO_ROOT / "configs" / "fase1" / "public_approaches.yaml"
    return yaml.safe_load(Path(path).read_text())["rules"]


def classify(sub: Submission, rules: list[dict]) -> dict:
    """First rule matching ``sub`` (model prefix, optional commit and ONNX-stem prefixes)."""
    for rule in rules:
        if not sub.model.startswith(rule["model"]):
            continue
        if "commit" in rule and not sub.commit.startswith(str(rule["commit"])):
            continue
        if "onnx" in rule and not sub.onnx_stem.startswith(str(rule["onnx"])):
            continue
        return {k: rule[k] for k in ("family", "pure", "verified", "method", "source")}
    return {
        "family": "unclassified",
        "pure": None,
        "verified": "no verificada",
        "method": "",
        "source": "",
    }
