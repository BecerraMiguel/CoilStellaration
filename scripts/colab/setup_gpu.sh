#!/usr/bin/env bash
# Repo + accelerated JAX + dataset caches on a fresh Colab GPU (or TPU) runtime.
#
#   bash setup_gpu.sh COMMIT [cuda12|tpu|cpu]        # next to bootstrap.sh, as a detached job
#
# On a TPU run with JAX_DEFAULT_MATMUL_PRECISION=highest (its float32 products are otherwise coarse).
# DEST and OUT change the folders of the repo and of the results (used on Kaggle).
# The plugin is installed only in the runtime's venv (the lock stays CPU-only): run Python as
# `.venv/bin/python` afterwards, never `uv sync`.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
DEST="${DEST:-/content/CoilStellaration}"
bash "${HERE}/bootstrap.sh" "$1" "${DEST}"
export PATH="$HOME/.local/bin:$PATH"
cd "${DEST}"
JAX_VERSION="$(.venv/bin/python -c 'import jax; print(jax.__version__)')"
[ "${2:-cuda12}" = cpu ] ||
  uv pip install --python .venv/bin/python "jax[${2:-cuda12}]==${JAX_VERSION}"
.venv/bin/python -c 'import jax; print(jax.devices())'
JAX_PLATFORMS=cpu .venv/bin/python scripts/fase1/build_caches.py
mkdir -p "${OUT:-/content/out}"
echo "[setup] ready"
