#!/usr/bin/env bash
# Train one config and evaluate every seed. Runs unchanged on a Colab runtime or locally; safe to
# restart (training resumes from its snapshot, finished evaluations are cached).
#
#   [PY=.venv/bin/python] [OUT=/content/out] [SETS="val-full"] [N=2000] \
#     bash scripts/fase2/train_and_eval.sh configs/baselines/mlp_fixed.yaml [train.py options]
set -euo pipefail
cd "$(dirname "$0")/../.."
PY="${PY:-.venv/bin/python}"
OUT="${OUT:-outputs}"
CONFIG="$1"
shift
$PY scripts/train.py "$CONFIG" --out "$OUT/runs" "$@" | tee /tmp/train_last.log
CHECKPOINTS=$(tail -1 /tmp/train_last.log | sed 's/^done: //')
for ckpt in $CHECKPOINTS; do
  run="$(basename "$(dirname "$ckpt")")"
  track="$($PY -c "import json,sys; print(json.load(open(sys.argv[1]))['config']['data']['track'])" \
    "$(dirname "$ckpt")/config.json")"
  for set in ${SETS:-val-full}; do
    dest="$OUT/eval/$run/$(basename "$ckpt" .npz)_${set}"
    $PY scripts/evaluate.py --checkpoint "$ckpt" --track "$track" --set "$set" \
      ${N:+--n "$N"} --out "$dest"
  done
done
echo "[train_and_eval] finished $CONFIG $*"
