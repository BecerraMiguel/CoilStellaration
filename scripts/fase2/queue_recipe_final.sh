#!/usr/bin/env bash
# Final runs of the physics recipe (100k steps, half of each batch blended): two versions, 3 seeds.
# `long_even_none` (queue_recipe_long.sh) is already seed 0 of the faithful version.
#
#   RUNS="d026_d027:0 faithful:1" bash scripts/fase2/queue_recipe_final.sh
# Resumable: a run continues from its snapshot in $OUT/runs/recipe_<version>_s<seed>/.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY="${PY:-.venv/bin/python}"
OUT="${OUT:-/content/out}"
for run in ${RUNS:-d026_d027:0 faithful:1 d026_d027:1 faithful:2 d026_d027:2}; do
  version="${run%%:*}" seed="${run##*:}"
  $PY scripts/train.py "configs/recipes/direct_${version}.yaml" --out "$OUT/runs" \
    --name "recipe_${version}_s${seed}" --set "seeds=[$seed]" physics.fresh=0.5 \
    physics.steps=100000 physics.eval_every=2000
done
