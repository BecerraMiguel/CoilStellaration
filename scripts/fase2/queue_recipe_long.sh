#!/usr/bin/env bash
# Longer training of the physics recipe (one seed, validation only): the 20k-step pilot stopped at
# ~0.33 strict, below the published 0.44-0.49. Without and with the original's `--even full`.
# Resumable: run the same command again after a lost runtime (copy the snapshots back first).
set -euo pipefail
cd "$(dirname "$0")/../.."
PY="${PY:-.venv/bin/python}"
OUT="${OUT:-/content/out}"
for even in ${EVEN:-none full}; do
  $PY scripts/train.py configs/recipes/direct_faithful.yaml --out "$OUT/runs" \
    --name "long_even_${even}" --set "seeds=[0]" physics.fresh=0.5 physics.steps=100000 \
    physics.eval_every=2000 "physics.even=$even"
done
