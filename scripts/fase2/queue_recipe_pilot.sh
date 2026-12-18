#!/usr/bin/env bash
# Pilot of the physics recipe: one seed per share of blended boundaries, judged on validation only.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY="${PY:-.venv/bin/python}"
OUT="${OUT:-/content/out}"
for fresh in 0.0 0.25 0.5; do
  $PY scripts/train.py configs/recipes/direct_faithful.yaml --out "$OUT/runs" \
    --name "pilot_fresh${fresh}" --set "physics.fresh=$fresh" "seeds=[0]" \
    physics.steps=20000 physics.eval_every=1000
done
