#!/usr/bin/env bash
# Stage 4: how to treat degenerate references (three variants; the fourth is the ResMLP baseline).
set -euo pipefail
cd "$(dirname "$0")/../.."
export SETS=val-full
for v in unfiltered thresholds downweighted; do
  bash scripts/fase2/train_and_eval.sh "configs/ablation_references/$v.yaml"
done
