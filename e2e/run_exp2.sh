#!/usr/bin/env bash
# Experiment 2 of the end-to-end evaluation (thesis Chapter 6): model selection when the query
# specifies no model. As in the NAS benchmarks, a pool of 35 architectures is trained once per query,
# and the three searches are simulated on the pool with 100 seeds.
#   docker exec neurengine bash /workspace/e2e/run_exp2.sh [OUT]                 use the pool in results/arch_pool
#   docker exec neurengine bash /workspace/e2e/run_exp2.sh [OUT] --rebuild-pool  retrain the pool first (GPU, hours;
#                                                                     needs the t_in_* tables of run_all.sh)
set -euo pipefail
OUT=${1:-/workspace/results/run}
POOL=/workspace/results/arch_pool
PY=/code/neurdb-dev/.venv/bin/python
mkdir -p "$OUT"
if [ "${2:-}" = "--rebuild-pool" ]; then
  POOL=$OUT/arch_pool
  $PY -u /workspace/e2e/arch_pool.py dump --out "$POOL"
  for q in avito_1 avito_3 avito_7 event hm; do
    $PY -u /workspace/e2e/arch_pool.py train --query "$q" --out "$POOL"
    $PY -u /workspace/e2e/arch_pool.py time --query "$q" --out "$POOL"   # clean sequential timings
  done
fi
cd /workspace/e2e
$PY -u exp2_curves.py --pool "$POOL" --out "$OUT/e2e_ms_val.json"
echo "== experiment 2 done: $OUT/e2e_ms_val.json"
