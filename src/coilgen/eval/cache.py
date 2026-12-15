"""Cache of evaluated coilsets: one append-only JSONL file per evaluator version.

The key is a hash of everything the metrics depend on (evaluator, plasma, coilset), not of the
targets, so models that ignore the requirements and repeated runs are evaluated once. Each line is
``{"key": ..., <values>}``; floats survive the round trip exactly. An interrupted write leaves at
most one unreadable last line, which is skipped on reading and never merged with later lines.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from coilgen.data.config import REPO_ROOT

CACHE_DIR = Path(os.environ.get("COILGEN_CACHE_DIR", REPO_ROOT / "outputs" / "cache"))


def coilset_key(
    backend: str,
    version: str,
    boundary_id: str,
    nfp: int,
    coeffs: np.ndarray,
    currents: np.ndarray,
) -> str:
    """sha256 key of one evaluation; ``coeffs [K, 3, n_modes]`` and ``currents [K]`` unpadded."""
    c = np.ascontiguousarray(coeffs, dtype=np.float64)
    i = np.ascontiguousarray(currents, dtype=np.float64)
    digest = hashlib.sha256(repr((backend, version, boundary_id, int(nfp), c.shape)).encode())
    digest.update(c.tobytes())
    digest.update(i.tobytes())
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    """Records of a JSONL file, skipping unreadable (interrupted) lines."""
    records = []
    if path.exists():
        with path.open() as f:
            for line in f:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return records


def append_jsonl(path: Path, records: list[dict]) -> None:
    """Append ``records`` with one write, starting on a new line even after an interrupted one."""
    if not records:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("ab+") as f:
        if f.tell():
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b"\n":
                f.write(b"\n")
        f.write("".join(json.dumps(r) + "\n" for r in records).encode())
        f.flush()
        os.fsync(f.fileno())


def repair_jsonl(path: Path) -> None:
    """Drop unreadable lines in place (for readers that do not tolerate them)."""
    if not path.exists():
        return
    records = read_jsonl(path)
    text = "".join(json.dumps(r) + "\n" for r in records)
    if text != path.read_text():
        tmp = path.with_suffix(".tmp")
        tmp.write_text(text)
        tmp.replace(path)


class MetricsCache:
    """Dictionary ``key -> values`` backed by ``<root>/metrics_<backend>_<version>.jsonl``."""

    def __init__(self, backend: str, version: str, root: Path | None = None):
        self.backend, self.version = backend, version
        self.path = Path(root or CACHE_DIR) / f"metrics_{backend}_{version}.jsonl"
        self._data = {r.pop("key"): r for r in read_jsonl(self.path) if "key" in r}

    def __len__(self) -> int:
        return len(self._data)

    def __contains__(self, key: str) -> bool:
        return key in self._data

    def get(self, key: str) -> dict | None:
        return self._data.get(key)

    def key(self, boundary_id: str, nfp: int, coeffs: np.ndarray, currents: np.ndarray) -> str:
        return coilset_key(self.backend, self.version, boundary_id, nfp, coeffs, currents)

    def add(self, records: Mapping[str, Mapping]) -> None:
        """Store and persist new ``records``; keys already present are ignored."""
        new = {k: dict(v) for k, v in records.items() if k not in self._data}
        append_jsonl(self.path, [{"key": k, **v} for k, v in new.items()])
        self._data.update(new)
