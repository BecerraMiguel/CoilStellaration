#!/usr/bin/env bash
# Run scripts/evaluate.py with the DESC backend in chunks of fresh processes (D-025: the memory of
# one long DESC process grows by ~35 MB per evaluation). Each chunk evaluates at most CHUNK coilsets
# and exits (exit code 3 = work remains). Resumable: run the same command again at any time.
# Run only one DESC process at a time on the 5.7 GB PC.
#
# Usage: [CHUNK=25] bash scripts/fase2/run_desc_eval.sh <evaluate.py arguments>
#   bash scripts/fase2/run_desc_eval.sh --onnx model.onnx --track fixed_shape --set dev-300
set -u
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
CHUNK="${CHUNK:-25}"
export JAX_PLATFORMS=cpu
while true; do
  t0=$(date +%s)
  echo "$(date +%T) chunk start (CHUNK=$CHUNK) | mem avail $(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo) MB"
  uv run --project "$REPO" python "$REPO/scripts/evaluate.py" "$@" --backend desc --max-jobs "$CHUNK"
  rc=$?
  echo "$(date +%T) chunk end rc=$rc in $(( $(date +%s) - t0 ))s"
  if [ "$rc" -eq 0 ]; then echo "$(date +%T) ALL DONE"; exit 0; fi
  if [ "$rc" -ne 3 ]; then echo "$(date +%T) ERROR rc=$rc, stopping"; exit "$rc"; fi
done
