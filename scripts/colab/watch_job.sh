#!/usr/bin/env bash
# Follow a Colab job until it ends, copying /content/out (checkpoints, logs, evaluations; not the
# resume snapshots) to outputs/colab/ every few minutes. A lost runtime then costs minutes.
# With SNAPSHOTS=N the newest resume snapshot (~120 MB for the recipe) is copied every Nth time.
#
#   bash scripts/colab/watch_job.sh JOB [SECONDS_BETWEEN_COPIES]
# Exit code: 0 finished, 1 failed, 3 runtime lost.
set -u
cd "$(dirname "$0")/../.."
JOB="$1"
EVERY="${2:-240}"
H="python3 scripts/colab/colab_mcp.py"
mkdir -p outputs/colab
copy() {
  $H --deadline 60 exec -c "import subprocess as s; print(s.run('cd /content && tar czf /content/out.tgz --exclude=*.pkl --exclude=*.tmp* --exclude=timing out', shell=True).returncode)" > /dev/null 2>&1
  $H --deadline 400 get /content/out.tgz outputs/colab/out.tgz > /dev/null 2>&1 &&
    tar xzf outputs/colab/out.tgz -C outputs/colab && echo "$(date +%T) copied"
}
snapshot() {
  local path
  path="$($H --deadline 60 exec -c "import glob,os; print(max(glob.glob('/content/out/runs/*/*_state.pkl'), key=os.path.getmtime))" 2> /dev/null | grep -o '/content/out/runs/[^ ]*_state.pkl' | head -1)"
  [ -n "$path" ] || return 0
  local dest="outputs/colab/out/${path#/content/out/}"
  mkdir -p "$(dirname "$dest")"
  $H --deadline 900 get "$path" "$dest.tmp" > /dev/null 2>&1 && mv "$dest.tmp" "$dest" &&
    echo "$(date +%T) snapshot $dest"
}
round=0
while true; do
  status="$($H --deadline $((EVERY + 100)) job wait "$JOB" --timeout "$EVERY" --tail 1 2>&1)"
  if echo "$status" | grep -q "no longer exists"; then echo "RUNTIME LOST"; exit 3; fi
  copy
  round=$((round + 1))
  if [ "${SNAPSHOTS:-0}" -gt 0 ] && [ $((round % SNAPSHOTS)) = 0 ]; then snapshot; fi
  if echo "$status" | grep -q '"status": "finished"'; then
    code="$(echo "$status" | grep -o '"exit_code": "[0-9]*"' | grep -o '[0-9]*')"
    echo "$(date +%T) job $JOB finished, exit code $code"
    [ "$code" = 0 ] && exit 0 || exit 1
  fi
done
