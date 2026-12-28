#!/usr/bin/env bash
# (Re)start one NeurQO action server for one database on its own port, so several
# databases can be probed in parallel. Runs inside the NeurEngine container.
# usage: nqo-server.sh <db> <port> [checkpoint]
set -euo pipefail
DB=$1; PORT=$2; CKPT=${3:-models/mixed_random_a_best-job.pt}
R=/code/neurdb-dev/build/neurqo_runtime
cd $R
. /code/neurdb-dev/.venv/bin/activate
python - "$DB" <<'PY'
import sys
from pathlib import Path
import psycopg2
sys.path.insert(0, "src")
from database.catalog import read_postgres_catalog, write_catalog_snapshot
db = sys.argv[1]
c = psycopg2.connect(host="127.0.0.1", port=5432, user="neurdb", dbname=db)
try:
    snap = read_postgres_catalog(c, schema="public")
finally:
    c.close()
write_catalog_snapshot(Path(f"run/catalog.{db}.json"), snap)
PY
for pid in $(ps -u "$(id -u)" -o pid=,args= | awk -v p="--port $PORT " '/[r]untime\.action_server/ && index($0, p) {print $1}'); do kill "$pid"; done
sleep 1
nohup env PYTHONPATH=$R/src python -m runtime.action_server --host 127.0.0.1 --port $PORT \
  --model-path $CKPT --model-method standardmdp_rl --model-hidden 128 \
  --workload job --catalog-path run/catalog.$DB.json --device cpu --neurqo-src $R/src \
  --trajectory-log run/ai_server_decisions.$DB.$PORT.jsonl --require-model \
  > run/ai_server.$DB.$PORT.stdout.log 2>&1 &
for _ in $(seq 1 90); do
  if python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:$PORT/', timeout=1)" 2>/dev/null; then
    echo "nqo server up for $DB on $PORT"; exit 0
  fi
  sleep 0.5
done
echo "nqo server did not come up; see run/ai_server.$DB.$PORT.stdout.log" >&2; exit 1
