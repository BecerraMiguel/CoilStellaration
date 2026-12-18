"""Evaluate a model (or saved predictions) on one of our evaluation sets.

    uv run python scripts/evaluate.py --checkpoint outputs/runs/x/seed0.npz --set val-full
    uv run python scripts/evaluate.py --onnx model.onnx --track fixed_shape --set dev-300
    uv run python scripts/evaluate.py --predictions preds.npz --track fixed_shape --set val-full
    uv run python scripts/evaluate.py --public "direct@083eae4:model" --set test --n 12
    bash scripts/fase2/run_desc_eval.sh --onnx model.onnx --set dev-300      # DESC, in chunks

Writes ``instances.parquet``, ``summary.json`` and ``predictions.npz`` to
``outputs/eval/<name>/<track>_<set>_<backend>/``. A ``--predictions`` file has the arrays
``requirements_id``, ``coeffs [n, K, 3, 2N + 1]``, ``currents [n, K]`` and ``n_coils [n]``, in any
order. ``--public`` runs a leaderboard submission again and, on the test set, compares with its
published scores (analysis only: never train or tune on these instances).

Exit code 3: the DESC backend stopped after ``--max-jobs`` and work remains.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from coilgen.data import SHORT_METRIC_NAMES, TRACKS, load_data_config
from coilgen.data.config import REPO_ROOT
from coilgen.eval.harness import BACKENDS, PendingJobs, evaluate_coilsets
from coilgen.eval.sets import SETS, EvalSet, load_eval_set


def log(message: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {message}", flush=True)


def git_commit() -> str:
    def git(*args: str) -> str:
        cmd = ["git", "-C", str(REPO_ROOT), *args]
        return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()

    return git("rev-parse", "HEAD") + ("-dirty" if git("status", "--porcelain") else "")


def find_public(label: str):
    """The only submission whose label is, or contains, ``label``."""
    from coilgen.analysis.public_results import list_submissions, results_root

    subs = list_submissions(results_root(download_onnx=True))
    found = [s for s in subs if s.label == label] or [s for s in subs if label in s.label]
    if len(found) != 1:
        names = "\n  ".join(s.label for s in found or subs)
        raise SystemExit(f"{len(found)} submissions match {label!r}; choose one of:\n  {names}")
    return found[0]


def load_predictions(path: Path, es: EvalSet) -> dict[str, np.ndarray]:
    """Arrays of a predictions file, reordered to the evaluation set."""
    with np.load(path) as f:
        data = {k: f[k] for k in ("requirements_id", "coeffs", "currents", "n_coils")}
    position = {r: i for i, r in enumerate(data.pop("requirements_id").astype(str))}
    missing = [r for r in es.requirements_id if r not in position]
    if missing:
        raise SystemExit(f"{path} lacks {len(missing)} of {len(es)} instances, e.g. {missing[0]}")
    index = np.array([position[r] for r in es.requirements_id])
    return {k: v[index] for k, v in data.items()}


def onnx_predictions(path: Path, es: EvalSet, out: Path) -> tuple[dict[str, np.ndarray], dict]:
    """Predictions of an ONNX model, kept in ``out/predictions.npz``.

    They are reused if the file has not changed, so the chunks of a DESC run all score exactly the
    same coilsets (multi-threaded inference need not be bit-reproducible).
    """
    from coilgen.eval.onnx_model import predict, validate_onnx_contract

    errors, tracks = validate_onnx_contract(path)
    for e in errors:
        log(f"ONNX CONTRACT ERROR: {e}")
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    saved = out / "predictions.npz"
    info_file = out / "predictions.json"
    info = json.loads(info_file.read_text()) if info_file.exists() and saved.exists() else {}
    ids = hashlib.sha256("".join(es.requirements_id).encode()).hexdigest()
    if (info.get("onnx_sha256"), info.get("ids_sha256")) != (sha, ids):
        info_file.unlink(missing_ok=True)
        log(f"predicting {len(es)} instances with {path.name}")
        p = predict(path, es, log)
        np.savez(
            saved,
            requirements_id=es.requirements_id.astype(str),
            coeffs=p.coeffs,
            currents=p.currents,
            n_coils=p.n_coils,
        )
        info = {
            "onnx_sha256": sha,
            "ids_sha256": ids,
            "contract_errors": errors,
            "supported_tracks": tracks,
            "mean_inference_time_s": p.mean_time_s,
            "n_model_errors": len(p.errors),
            "first_model_errors": list(p.errors.values())[:3],
        }
        info_file.write_text(json.dumps(info, indent=2) + "\n")
    return load_predictions(saved, es), info


def checkpoint_predictions(path: Path, es: EvalSet) -> tuple[dict[str, np.ndarray], dict]:
    """Predictions of one of our checkpoints (``coilgen.models.predictor``)."""
    from coilgen.models.predictor import Predictor

    model = Predictor.load(path)
    coeffs, currents = model.predict(es.r_cos, es.z_sin, es.targets, es.nfp, es.n_coils)
    return {"coeffs": coeffs, "currents": currents, "n_coils": es.n_coils}, {
        "checkpoint_meta": model.meta
    }


def official_comparison(sub, es: EvalSet, df: pd.DataFrame) -> dict:
    """Our scores against the published ones, instance by instance (test set only)."""
    from coilgen.analysis.public_results import aligned_instances

    pub = aligned_instances(sub, es.track).set_index("instance").loc[es.rows["instance"]]
    if list(pub["boundary_id"]) != list(es.boundary_id):
        raise RuntimeError("published rows are not aligned with the evaluation set")
    ours, theirs = df["score"].to_numpy(), pub["score"].to_numpy()
    strict = pub["strictly_feasible"].to_numpy(bool)
    return {
        "n": len(df),
        "max_abs_score_difference": float(np.abs(ours - theirs).max()),
        "strict_agreement": float((df["strict"].to_numpy() == strict).mean()),
        "mean_official": float(theirs.mean()),
        "mean_difference": float(ours.mean() - theirs.mean()),
        "strict_official": float(strict.mean()),
        "strict_difference": float(df["strict"].mean() - strict.mean()),
    }


def jsonable(x):
    """Non-finite floats as ``None`` (strict JSON)."""
    if isinstance(x, dict):
        return {k: jsonable(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [jsonable(v) for v in x]
    return None if isinstance(x, float) and not math.isfinite(x) else x


def print_table(summary: dict) -> None:
    def ci(g: dict, k: str) -> str:
        return f"{g[k]:.3f} [{g['ci95'][k][0]:.3f}, {g['ci95'][k][1]:.3f}]"

    head = "".join(f"  {m + ' viol.':>11}" for m in SHORT_METRIC_NAMES)
    print(f"{'group':<10}{'n':>6}  {'mean S [95% CI]':<21}  {'strict [95% CI]':<21}", end="")
    print(f"  {'median':>6}  {'p10':>6}  {'S>=0.9':>6}{head}")
    for name, g in summary["groups"].items():
        print(f"{name:<10}{g['n']:>6}  {ci(g, 'mean')}  {ci(g, 'strict_feasibility')}", end="")
        print(f"  {g['median']:6.3f}  {g['p10']:6.3f}  {g['feasibility_rate_0p9']:6.3f}", end="")
        for m in SHORT_METRIC_NAMES:
            v = g["violations"][m]
            size = "-" if v["median_violation"] is None else f"{v['median_violation']:.2g}"
            print(f"  {100 * v['violated_share']:4.0f}%{size:>6}", end="")
        print()
    print("violation columns: share violated (v > 1e-3) and median v among the violated")
    print(
        f"cross the plasma: {summary['crosses_plasma_share']:.1%}; strict and not crossing: "
        f"{summary['strict_not_crossing']:.1%}; wrong coil count: {summary['n_wrong_coil_count']}; "
        f"invalid: {summary['n_invalid']}; evaluator errors: {summary['n_evaluator_errors']}"
    )


def main() -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--onnx", type=Path, help="ONNX file with the submission contract")
    source.add_argument("--public", metavar="LABEL", help="leaderboard submission (label or part)")
    source.add_argument("--checkpoint", type=Path, help="npz checkpoint of scripts/train.py")
    source.add_argument("--predictions", type=Path, help="npz with predicted coilsets")
    p.add_argument("--track", choices=TRACKS, default="fixed_shape")
    p.add_argument("--set", choices=SETS, default="dev-300")
    p.add_argument("--backend", choices=BACKENDS, default="physics")
    p.add_argument("--n", type=int, help="only this many instances (chosen by hash)")
    p.add_argument("--max-jobs", type=int, help="DESC evaluations per call (exit code 3 = more)")
    p.add_argument("--name", help="name of the output folder (default: from the source)")
    p.add_argument("--out", type=Path, help="output folder")
    a = p.parse_args()
    if a.n is not None and a.n < 1:
        p.error("--n must be positive")

    es = load_eval_set(a.set, a.track)
    if a.n:
        es = es.subset(a.n)
    sub = find_public(a.public) if a.public else None
    path = sub.onnx_path if sub else a.onnx or a.checkpoint or a.predictions
    name = a.name or (
        sub.label.replace(":", "_")
        if sub
        else f"{path.parent.name}_{path.stem}"
        if a.checkpoint
        else path.stem
    )
    folder = f"{a.track}_{a.set}_{a.backend}" + (f"_n{len(es)}" if a.n else "")
    out = a.out or REPO_ROOT / "outputs" / "eval" / name / folder
    out.mkdir(parents=True, exist_ok=True)
    log(f"{name}: {a.track}, {a.set} ({len(es)} instances), {a.backend} -> {out}")
    if a.set == "test" and not sub:
        log("NOTE: official test split; log this use in docs/BITACORA.md")

    if a.predictions:
        pred, info = load_predictions(path, es), {}
    elif a.checkpoint:
        pred, info = checkpoint_predictions(path, es)
    else:
        pred, info = onnx_predictions(path, es, out)
    try:
        df, summary = evaluate_coilsets(
            es,
            **pred,
            backend=a.backend,
            jsonl=out / "desc.jsonl",
            max_jobs=a.max_jobs,
            progress=log,
        )
    except PendingJobs as pending:
        log(f"{pending}; run the same command again")
        return 3
    data = load_data_config()
    summary = {
        "name": name,
        "source": sub.sub_id if sub else str(path),
        "git_commit": git_commit(),
        "dataset_revision": data.coilstellaration.revision,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        **summary,
        "model": info,
    }
    if sub and a.set == "test":
        summary["bench_results_revision"] = data.bench_results.revision
        summary["official"] = official_comparison(sub, es, df)
    df.to_parquet(out / "instances.parquet")
    (out / "summary.json").write_text(json.dumps(jsonable(summary), indent=2) + "\n")
    print_table(summary)
    if "mean_inference_time_s" in info:
        print(f"mean inference time: {1e3 * info['mean_inference_time_s']:.2f} ms/instance")
    if "official" in summary:
        print("against the published scores:", json.dumps(summary["official"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
