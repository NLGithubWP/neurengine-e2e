#!/usr/bin/env bash
# Start NeurEngine inside the container: PostgreSQL (NeurDB), the AI engine on port 8090, and one
# NeurQO policy server per database (avito 8091, rel_event 8089, rel_hm 8088).
set -uo pipefail
R=/code/neurdb-dev
B=$R/build
stop() {
  echo "stopping NeurEngine"
  pkill -u "$(id -u)" -f 'runtime.action_server' 2>/dev/null
  pkill -u "$(id -u)" -f 'server.py' 2>/dev/null
  pg_ctl -D "$PGDATA" -m fast -w stop
  exit "${1:-0}"
}
trap stop TERM INT
rm -f "$PGDATA/postmaster.pid"
pg_ctl -D "$PGDATA" -l "$B/postgres.log" -w start || { tail -20 "$B/postgres.log"; exit 1; }
[ -f "$B/ptnas_strategy" ] || echo ptnas > "$B/ptnas_strategy"
cd "$R/aiengine/runtime"
nohup env NR_PORT=8090 NEURDB_STAGE_LOG="$B/stage_log.jsonl" NEURDB_TABPFN_OUTPUT=median \
  NEURDB_PTNAS_STRATEGY_FILE="$B/ptnas_strategy" "$R/.venv/bin/python" server.py > "$B/aiengine.log" 2>&1 &
AI_PID=$!
up=0
for _ in $(seq 1 600); do
  "$R/.venv/bin/python" -c "import socket; socket.create_connection(('127.0.0.1', 8090), 1)" 2>/dev/null && { up=1; break; }
  kill -0 "$AI_PID" 2>/dev/null || break
  sleep 1
done
if [ "$up" != 1 ]; then
  echo "AI engine failed to start; last lines of $B/aiengine.log:"; tail -20 "$B/aiengine.log"; stop 1
fi
for x in avito:8091 rel_event:8089 rel_hm:8088; do
  /usr/local/bin/nqo-server.sh "${x%%:*}" "${x##*:}" || stop 1
done
echo "NeurEngine ready: PostgreSQL 5432, AI engine 8090, NeurQO policy servers 8091 (avito), 8089 (rel_event), 8088 (rel_hm)"
tail -n 0 -F "$B/postgres.log" "$B/aiengine.log" &
wait
