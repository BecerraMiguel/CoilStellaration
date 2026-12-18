"""Runs ON Kaggle (script kernel, GPU T4 x2, internet on): the final recipe trainings.

`launch.sh` fills in COMMIT and JOBS and pushes it. One job at a time per GPU; every finished
training is scored on our full validation split. Results go to /kaggle/working/out, the kernel's
output. Only the public repo and public data are used: no secrets.

Jobs: "<version>:<seed>" (a 100k-step recipe run), "upstream:<seed>" (the paper's MLP trained with
upstream's loop), "mlp:<seed>" (the same MLP with ours), "mlp55k:<seed>" (ours, stopped at step
55,000) or "test:<name>" (score <name>.npz of the attached dataset on the official TEST split; log
every use in docs/BITACORA.md), "desc:<name>" (DESC's own metrics of <name>.npz on dev-300, on the
CPU) or "descgpu:<name>" (25 of them on the GPU, to measure the cost).
The script stops by itself before Kaggle's session limit and always ends normally, so the output
(with the resume snapshots) is kept; `status.json` says what happened to each job.
"""

import json
import os
import queue
import shutil
import subprocess
import threading
import time
from pathlib import Path

COMMIT = "@COMMIT@"
JOBS = "@JOBS@".split()
USE_GPU = "@GPU@" == "true"
CPU_WORKERS = 2  # DESC needs up to ~5 GB per process
MAX_HOURS = 11.0

WORK = Path(os.environ.get("KERNEL_WORK", "/kaggle/working"))
INPUT = Path(os.environ.get("KERNEL_INPUT", "/kaggle/input"))
REPO = Path(os.environ.get("KERNEL_REPO", "/tmp/CoilStellaration"))
URL = "https://github.com/BecerraMiguel/CoilStellaration.git"
OUT = WORK / "out"
START = time.time()
ENV = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "MPLBACKEND")}
ENV |= {"DEST": str(REPO), "OUT": str(OUT), "WANDB_MODE": "offline", "PYTHONUNBUFFERED": "1"}
status: dict[str, str] = {}


def say(*words) -> None:
    print(time.strftime("%H:%M:%S"), *words, flush=True)


def setup() -> None:
    subprocess.run(["git", "clone", "--quiet", "--no-checkout", URL, str(REPO)], check=True)
    subprocess.run(["git", "checkout", "--quiet", COMMIT], cwd=REPO, check=True)
    subprocess.run(["bash", str(REPO / "scripts/colab/setup_gpu.sh"), COMMIT], env=ENV, check=True)


def restore() -> None:
    """Continue from the snapshots in the output of an earlier kernel, if one is attached."""
    for old in INPUT.glob("**/recipe_*_s*"):
        if old.is_dir() and not (OUT / "runs" / old.name).exists():
            shutil.copytree(old, OUT / "runs" / old.name)
            say("restored", old.name)


def commands(job: str) -> list[list[str]]:
    py, runs = str(REPO / ".venv/bin/python"), OUT / "runs"
    version, seed = job.split(":")
    if version in ("desc", "descgpu"):
        score = [py, "scripts/evaluate.py", "--checkpoint", str(next(INPUT.glob(f"**/{seed}.npz")))]
        score += ["--track", "fixed_shape", "--set", "dev-300", "--backend", "desc"]
        score += ["--max-jobs", "25"] if version == "desc" else ["--n", "25"]
        return [[*score, "--out", str(OUT / "eval" / seed / f"fixed_shape_dev-300_{version}")]]
    if version == "test":
        track = "variable_shape" if seed.startswith("per_coil") else "fixed_shape"
        score = [py, "scripts/evaluate.py", "--checkpoint", str(next(INPUT.glob(f"**/{seed}.npz")))]
        score += ["--track", track, "--set", "test", "--backend", "physics"]
        return [[*score, "--out", str(OUT / "eval" / seed / f"{track}_test")]]
    if version == "upstream":
        name = f"upstream_mlp_s{seed}"
        train = [py, "scripts/fase2/upstream_mlp.py", str(runs / name)]
        train += ["--seed", seed, "--max-hours", "0.5"]
    elif version in ("mlp", "mlp55k"):
        name = f"{version}_fixed_s{seed}"
        train = [py, "scripts/train.py", "configs/baselines/mlp_fixed.yaml", "--out", str(runs)]
        train += ["--name", name, "--set", f"seeds=[{seed}]"]
        train += ["supervised.stop_at=55000"] if version == "mlp55k" else []
    else:
        name = f"recipe_{version}_s{seed}"
        train = ["bash", "scripts/fase2/queue_recipe_final.sh"]
    score = [py, "scripts/evaluate.py", "--checkpoint", str(runs / name / f"seed{seed}.npz")]
    score += ["--track", "fixed_shape", "--set", "val-full", "--backend", "physics"]
    return [train, [*score, "--out", str(OUT / "eval" / name / f"seed{seed}_val-full")]]


def worker(gpu: int, jobs: queue.Queue) -> None:
    while True:
        try:
            job = jobs.get_nowait()
        except queue.Empty:
            return
        env = ENV | {"CUDA_VISIBLE_DEVICES": str(gpu), "RUNS": job}
        if not USE_GPU:
            env["JAX_PLATFORMS"] = "cpu"
        env["PY"] = str(REPO / ".venv/bin/python")
        status[job] = "done"
        for command in commands(job):
            say(f"gpu {gpu}: {job}: {Path(command[1]).name}")
            log = (OUT / f"{job.replace(':', '_s')}.log").open("a")
            try:
                code = 3
                while code == 3:  # DESC: work remains, go on in a fresh process (D-025)
                    left = MAX_HOURS * 3600 - (time.time() - START)
                    code = subprocess.run(
                        command, cwd=REPO, env=env, stdout=log, stderr=log, timeout=max(left, 1)
                    ).returncode
            except subprocess.TimeoutExpired:
                code = "stopped: session limit"
            if code:
                status[job] = f"{Path(command[1]).name}: {code}"
                break
        say(f"gpu {gpu}: {job}: {status[job]}")
        (OUT / "status.json").write_text(json.dumps(status, indent=2) + "\n")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    try:
        setup()
        restore()
        n_gpu = 0
        if USE_GPU:
            listed = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout
            n_gpu = listed.count("GPU ")
        say(f"{n_gpu} GPUs; jobs: {JOBS}")
        if USE_GPU and not n_gpu:
            raise RuntimeError("no GPU in this session")
        n_workers = n_gpu if USE_GPU else CPU_WORKERS
        jobs: queue.Queue = queue.Queue()
        for job in JOBS:
            jobs.put(job)
        threads = [threading.Thread(target=worker, args=(g, jobs)) for g in range(n_workers)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    except Exception as error:  # keep the output whatever happens
        status["kernel"] = repr(error)
        say("FAILED", repr(error))
    (OUT / "status.json").write_text(json.dumps(status, indent=2) + "\n")
    say("end", status)


if __name__ == "__main__":
    main()
