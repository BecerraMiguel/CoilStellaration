"""Export a trained predictor to ONNX, validate the contract and check it against JAX.

    uv run python scripts/export_onnx.py outputs/runs/x/seed0.npz outputs/onnx/x.onnx --verify 300

Verification runs the exported graph (onnxruntime CPU, one instance per call, as the evaluator
does) and the JAX predictor on rows of our OWN validation split, never the official eval split.
Exit code 1 if the contract is invalid, the file exceeds 50 MiB or the outputs disagree.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from coilgen.export import (
    MAX_BYTES,
    export_predictor,
    save_model,
    supported_counts,
    supported_tracks,
    validate_contract,
    verify_export,
)
from coilgen.models import networks
from coilgen.models.predictor import Predictor
from coilgen.training.config import DataConfig
from coilgen.training.data import load_rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--verify", type=int, default=300, help="validation rows (0 = skip)")
    parser.add_argument("--track", choices=["fixed_shape", "variable_shape"], default=None)
    args = parser.parse_args()

    predictor = Predictor.load(args.checkpoint)
    proto = export_predictor(predictor)
    path = save_model(proto, args.out)
    tracks = supported_tracks(predictor)
    print(f"model      {predictor.config.kind}, hidden {predictor.config.hidden}")
    print(f"tracks     {','.join(tracks)}; {len(supported_counts(predictor))} (N_FP, N_C) pairs")
    n_onnx = _onnx_parameters(proto)
    print(f"size       {path.stat().st_size / 2**20:.2f} MiB (limit {MAX_BYTES >> 20})")
    print(
        f"parameters {n_onnx:,} in the graph; {networks.n_parameters(predictor.params):,} network"
    )
    errors = validate_contract(path)
    print("contract   " + ("valid" if not errors else "INVALID: " + "; ".join(errors)))
    failed = bool(errors)

    if args.verify > 0:
        track = args.track or tracks[-1]
        rows = load_rows(
            DataConfig(track=track, rows="benchmark"), "val", predictor.config.max_coils
        )
        idx = np.random.default_rng(0).permutation(len(rows))[: args.verify]
        sub = rows.take(idx)
        result = verify_export(
            predictor,
            proto,
            sub.r_cos[sub.boundary],
            sub.z_sin[sub.boundary],
            sub.target,
            sub.nfp,
            sub.n_coils,
        )
        print(f"verify     {track}: {result['n_supported']}/{len(idx)} supported val rows")
        for name, err in result["rel_error"].items():
            print(f"  {name:10s} max rel error {err:.2e}")
        print(f"  unsupported counts give NaN: {result['nan_ok']}")
        print(f"  mean ONNX inference time {1e3 * result['mean_time_s']:.2f} ms")
        failed |= not result["ok"]
    print("FAILED" if failed else "OK")
    return 1 if failed else 0


def _onnx_parameters(proto) -> int:
    graph = proto.graph
    return sum(int(np.prod(t.dims)) for t in graph.initializer)


if __name__ == "__main__":
    sys.exit(main())
