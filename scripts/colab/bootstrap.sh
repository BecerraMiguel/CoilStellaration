#!/usr/bin/env bash
# Bootstrap the coilgen repo on a fresh Colab runtime at a pinned commit.
#
# Runs ON the runtime (root there), normally as a detached job:
#   python3 scripts/colab/colab_mcp.py put scripts/colab/bootstrap.sh /content/bootstrap.sh
#   python3 scripts/colab/colab_mcp.py job start boot -- 'bash /content/bootstrap.sh COMMIT'
#   python3 scripts/colab/colab_mcp.py job wait boot
#
# Usage: bash bootstrap.sh COMMIT [DEST] [REPO_URL]
# Only public data and the public repo are used: no secrets are needed or read.
set -euo pipefail

COMMIT="${1:?usage: bootstrap.sh COMMIT [DEST] [REPO_URL]}"
DEST="${2:-/content/CoilStellaration}"
REPO="${3:-https://github.com/BecerraMiguel/CoilStellaration.git}"
say() { echo "[bootstrap $(date +%H:%M:%S)] $*"; }

say "system build dependencies (booz-xform is built from source)"
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq cmake ninja-build libnetcdf-dev pkg-config > /dev/null

say "uv"
if ! command -v uv > /dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH"
uv --version

say "repo at ${COMMIT}"
if [ ! -d "${DEST}/.git" ]; then
  git clone --quiet --no-checkout "${REPO}" "${DEST}"
fi
git -C "${DEST}" fetch --quiet origin "${COMMIT}"
git -C "${DEST}" checkout --quiet "${COMMIT}"
git -C "${DEST}" submodule update --init --recursive --quiet
git -C "${DEST}" log -1 --format='HEAD is %h %s'

say "uv sync --locked (the committed lock is never modified)"
cd "${DEST}"
uv sync --locked
say "bootstrap done"
