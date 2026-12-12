"""Pinned dataset revisions (``configs/data.yaml``) and local paths.

Every loader in :mod:`coilgen.data` resolves files through :func:`snapshot_dir`, which downloads
(or finds in the Hugging Face cache) the exact revision pinned in ``configs/data.yaml``.
"""

from __future__ import annotations

import functools
import os
from dataclasses import dataclass
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
"""Repository root (``src/coilgen/data/config.py`` -> three levels up)."""

DATA_CONFIG_PATH = REPO_ROOT / "configs" / "data.yaml"
LOCAL_DATA_DIR = Path(os.environ.get("COILGEN_DATA_DIR", REPO_ROOT / "data"))
"""Local, git-ignored directory for derived artefacts (caches, master tables)."""


@dataclass(frozen=True)
class HfDataset:
    """A Hugging Face dataset repo pinned to one commit."""

    repo: str
    revision: str


@dataclass(frozen=True)
class ValidationSplitConfig:
    version: str
    fraction: float
    salt: str
    index_file: Path


@dataclass(frozen=True)
class DataConfig:
    coilstellaration: HfDataset
    constellaration: HfDataset
    bench_results: HfDataset
    validation_split: ValidationSplitConfig


@functools.cache
def load_data_config(path: Path = DATA_CONFIG_PATH) -> DataConfig:
    """Parse ``configs/data.yaml``."""
    raw = yaml.safe_load(Path(path).read_text())
    vs = raw["validation_split"]
    return DataConfig(
        coilstellaration=HfDataset(**_pick(raw["coilstellaration"])),
        constellaration=HfDataset(**_pick(raw["constellaration"])),
        bench_results=HfDataset(**_pick(raw["bench_results"])),
        validation_split=ValidationSplitConfig(
            version=str(vs["version"]),
            fraction=float(vs["fraction"]),
            salt=str(vs["salt"]),
            index_file=REPO_ROOT / vs["index_file"],
        ),
    )


def _pick(d: dict) -> dict:
    return {"repo": d["repo"], "revision": d["revision"]}


def snapshot_dir(dataset: HfDataset, allow_patterns: list[str] | None = None) -> Path:
    """Local directory of ``dataset`` at its pinned revision, downloading missing files.

    Uses the shared Hugging Face cache, so files already downloaded by upstream's loaders are
    reused. ``allow_patterns`` restricts what is fetched (e.g. ``["results/*"]``).
    """
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            dataset.repo,
            repo_type="dataset",
            revision=dataset.revision,
            allow_patterns=allow_patterns,
        )
    )


def local_path(*parts: str) -> Path:
    """Path under the local data directory, creating parent folders."""
    path = LOCAL_DATA_DIR.joinpath(*parts)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path
