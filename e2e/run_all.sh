#!/usr/bin/env bash
# Experiment 1 of the end-to-end evaluation (thesis Chapter 6), run inside the NeurEngine container:
#   docker exec neurengine bash /workspace/e2e/run_all.sh [OUT]
# Writes OUT/prep.csv (data retrieval per step), OUT/digest.csv (both configurations build the same
# feature tables) and OUT/fm.csv (PREDICT with the user-specified TabPFN). Queries run one at a time.
set -euo pipefail
OUT=${1:-/workspace/results/run}
PY=/code/neurdb-dev/.venv-data/bin/python
R="$PY -u /workspace/e2e/run_thesis_e2e.py"
mkdir -p "$OUT"
echo "== start $(date -u)"
# Data retrieval (relational processing): rep 0 warms the caches and is discarded by the plots;
# the order of the two configurations alternates between reps.
for rep in 0 1 2; do
  if [ $((rep % 2)) -eq 0 ]; then order="base ne"; else order="ne base"; fi
  for cfg in $order; do $R prep --cfg "$cfg" --rep "$rep" --out "$OUT"; $R digest --cfg "$cfg" --rep "$rep" --out "$OUT"; done
done
echo "== data retrieval done $(date -u)"
# Model serving (ML processing) with the user-specified model, candidate rows only.
$R fm --query avito_1 --cfg ne --rep 0 --out "$OUT"   # warm-up (loads TabPFN), discarded
for rep in 1 2; do
  for q in avito_1 avito_3 avito_7 event hm; do
    if [ $((rep % 2)) -eq 1 ]; then order="base ne"; else order="ne base"; fi
    for cfg in $order; do $R fm --query "$q" --cfg "$cfg" --rep "$rep" --out "$OUT"; done
  done
done
echo "== experiment 1 done $(date -u)"
