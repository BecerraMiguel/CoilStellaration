#!/usr/bin/env bash
# Push recipe_kernel.py as a PRIVATE Kaggle script with two T4s and start it.
#
#   bash scripts/kaggle/launch.sh USERNAME "d026_d027:0 faithful:1 ..." [SLUG] [RESUME_FROM_SLUG]
# GPU=false asks for a machine without GPU (no quota used).
# DATASET=slug attaches one of the user's datasets (checkpoints for the "test:" jobs).
#
# Needs the Kaggle credentials on THIS computer only (~/.kaggle/access_token, mode 600); they are
# never sent to the kernel. Follow it and get the results with:
#   uvx --with six kaggle kernels status USERNAME/SLUG
#   uvx --with six kaggle kernels output USERNAME/SLUG -p outputs/kaggle/SLUG
set -euo pipefail
cd "$(dirname "$0")/../.."
NAME="${1:?username}" JOBS="${2:?jobs}" SLUG="${3:-coilgen-recipe-final}" RESUME="${4:-}"
GPU="${GPU:-true}"
COMMIT="$(git rev-parse '@{upstream}')"
DIR="outputs/kaggle/push/$SLUG"
mkdir -p "$DIR"
sed -e "s/@COMMIT@/$COMMIT/" -e "s/@JOBS@/$JOBS/" -e "s/@GPU@/$GPU/" scripts/kaggle/recipe_kernel.py > "$DIR/kernel.py"
cat > "$DIR/kernel-metadata.json" <<J
{
  "id": "$NAME/$SLUG",
  "title": "$SLUG",
  "code_file": "kernel.py",
  "language": "python",
  "kernel_type": "script",
  "is_private": "true",
  "enable_gpu": "$GPU",
  "enable_internet": "true",
  "machine_shape": "$([ "$GPU" = true ] && echo NvidiaTeslaT4)",
  "dataset_sources": [${DATASET:+"\"$NAME/$DATASET\""}],
  "competition_sources": [],
  "kernel_sources": [${RESUME:+"\"$NAME/$RESUME\""}],
  "model_sources": []
}
J
python3 -m json.tool "$DIR/kernel-metadata.json" > /dev/null
[ "${DRY_RUN:-0}" = 1 ] && { echo "dry run: $DIR"; exit 0; }
uvx --with six kaggle kernels push -p "$DIR" $([ "$GPU" = true ] && echo --accelerator NvidiaTeslaT4)
