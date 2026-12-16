#!/usr/bin/env bash
# Drive queue_recipe_final.sh over as many free Colab T4 sessions as it takes: ask for a T4 every
# 10 minutes, set it up, upload the unfinished run's snapshot, follow the job and, if the runtime
# is lost, start again. Deletes its runtime at the end.
#
#   systemd-inhibit --what=sleep:idle:handle-lid-switch bash scripts/fase2/colab_recipe_final.sh
# RUNS="version:seed ..." restricts it to some runs (the rest may be training elsewhere).
# Exit code: 0 all runs finished, 1 a job failed, 4 no T4 within MAX_HOURS, 5-8 setup problems,
# 9 results not fully copied (runtime kept).
set -u
cd "$(dirname "$0")/../.."
H="python3 scripts/colab/colab_mcp.py"
LOCAL=outputs/colab/out/runs
COMMIT="$(git rev-parse '@{upstream}')"
ALL="${RUNS:-d026_d027:0 faithful:1 d026_d027:1 faithful:2 d026_d027:2}"
END=$(($(date +%s) + ${MAX_HOURS:-72} * 3600))
say() { echo "$(date '+%d %T') $*"; }

pending() {
  local run
  for run in $ALL; do
    grep -qs '"phase": "physics", "step": 100000,' "$LOCAL/recipe_${run%%:*}_s${run##*:}/log.jsonl" ||
      printf '%s ' "$run"
  done
}

# Keep only the log rows up to the snapshot, which is where training resumes.
trim_log() {
  uv run python - "$1" <<'PY'
import json, pickle, sys
from pathlib import Path
d = Path(sys.argv[1])
seed = d.name.rsplit("_s", 1)[1]
state = pickle.loads((d / f"seed{seed}_state.pkl").read_bytes())
here = (state["phase"], state["step"])
rows = (d / "log.jsonl").read_text().splitlines(keepends=True)
at = [(("fit", "physics").index(r["phase"]), r["step"]) for r in map(json.loads, rows)]
(d / "log.jsonl").write_text("".join(r for r, a in zip(rows, at) if a <= here))
print("resume", d.name, "at", here)
PY
}

get_t4() {
  local out
  while [ "$(date +%s)" -lt "$END" ]; do
    out="$($H --deadline 250 create --gpu T4 2>&1)"
    if ! echo "$out" | grep -q error; then say "T4 created"; return 0; fi
    say "$(echo "$out" | head -1)"
    sleep 590
  done
  return 1
}

while runs="$(pending)" && [ -n "$runs" ]; do
  say "pending: $runs"
  get_t4 || { say "NO T4"; exit 4; }
  sleep 20
  $H put scripts/colab/bootstrap.sh /content/bootstrap.sh > /dev/null &&
    $H put scripts/colab/setup_gpu.sh /content/setup_gpu.sh > /dev/null &&
    $H job start setup -- "bash /content/setup_gpu.sh $COMMIT" > /dev/null ||
    { say "SETUP NOT STARTED"; exit 5; }
  for _ in 1 2 3 4 5 6; do
    s="$($H --deadline 400 job wait setup --timeout 280 --tail 4 2>&1)"
    echo "$s" | grep -q '"finished"' && break
  done
  echo "$s" | grep -q '"exit_code": "0"' || { say "SETUP FAILED"; echo "$s" | tail -5; exit 6; }
  for run in $runs; do
    d="recipe_${run%%:*}_s${run##*:}"
    seed="${run##*:}"
    [ -f "$LOCAL/$d/seed${seed}_state.pkl" ] || continue
    trim_log "$LOCAL/$d" || exit 7
    $H exec -c "import os; os.makedirs('/content/out/runs/$d', exist_ok=True)" > /dev/null
    for f in "seed${seed}_state.pkl" "seed${seed}.npz" "seed${seed}_fit.npz" log.jsonl; do
      [ -f "$LOCAL/$d/$f" ] || continue
      $H --deadline 1200 put "$LOCAL/$d/$f" "/content/out/runs/$d/$f" > /dev/null ||
        { say "UPLOAD FAILED $d/$f"; exit 7; }
    done
  done
  $H job start final --cwd /content/CoilStellaration -- \
    "RUNS='$runs' bash scripts/fase2/queue_recipe_final.sh" > /dev/null || { say "JOB NOT STARTED"; exit 8; }
  say "training started"
  SNAPSHOTS=2 bash scripts/colab/watch_job.sh final 280
  rc=$?
  [ $rc = 0 ] && break
  [ $rc = 1 ] && exit 1
  sleep 590
done
[ -z "$(pending)" ] || { say "JOB ENDED BUT RESULTS ARE INCOMPLETE HERE: $(pending)"; exit 9; }
$H delete
say "ALL RUNS FINISHED"
