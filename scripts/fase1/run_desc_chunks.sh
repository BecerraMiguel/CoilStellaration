#!/usr/bin/env bash
# Run scripts/fase1/desc_experiments.py in chunks of fresh processes so memory never piles up.
#
# Why: one long DESC process grows by ~35 MB per evaluation (JAX/DESC caches per equilibrium) and
# reached ~4 GB after 50 evaluations on the 5.7 GB PC Ryzen (~1.8-3 GB free with the desktop open),
# i.e. GBs of swap (BITACORA Entrada 8, D-025). Each chunk runs at most CHUNK jobs and exits
# (exit code 3 = work remains), releasing its memory. If progress seems to stall for hours, check
# for laptop suspends first: journalctl | grep "PM: suspend" (that was the 2026-12-02 "stall").
# Results are appended to data/fase1/desc/<exp>.jsonl, so the loop is resumable at any time.
#
# Usage: bash scripts/fase1/run_desc_chunks.sh [CHUNK] [EXPERIMENTS...]
#        defaults: CHUNK=40, EXPERIMENTS="gauge ladder midpoint sensitivity"
set -u
cd "$(dirname "$0")/../.."
CHUNK="${1:-40}"
shift || true
EXPS="${*:-gauge ladder midpoint sensitivity}"
LOG=data/fase1/desc/chunks.log
mkdir -p data/fase1/desc
export JAX_PLATFORMS=cpu
while true; do
  t0=$(date +%s)
  echo "$(date +%T) chunk start (CHUNK=$CHUNK, exps: $EXPS) | $(free -m | awk '/Mem/{print "mem avail " $7 " MB"} /Inter|Swap/{print "swap used " $3 " MB"}' | tr '\n' ' ')" >> "$LOG"
  uv run python scripts/fase1/desc_experiments.py --max-jobs "$CHUNK" --exp $EXPS >> "$LOG" 2>&1
  rc=$?
  dt=$(( $(date +%s) - t0 ))
  echo "$(date +%T) chunk end rc=$rc in ${dt}s ($(( dt / CHUNK ))s/job incl. startup) | $(wc -l data/fase1/desc/*.jsonl | tail -1)" >> "$LOG"
  if [ "$rc" -eq 0 ]; then echo "$(date +%T) ALL DONE" >> "$LOG"; break; fi
  if [ "$rc" -ne 3 ]; then echo "$(date +%T) ERROR rc=$rc, stopping" >> "$LOG"; break; fi
done
