"""End-to-end experiments of the thesis (NeurEngine = NeurQO + NeurMO + NeurRT).

Five AI x DB queries, each = a SELECT stage (build the feature table from the base tables)
followed by a PREDICT stage:
  avito_1 / avito_3 / avito_7   Avito ad CTR over the next 1 / 3 / 7 days (one shared PIT
                                feature pipeline, plus a multi-hop user-intent feature)
  event                         RelBench event: user attendance (friends' activity features)
  hm                            RelBench H&M: item sales

Two system configurations:
  base  PostgreSQL defaults: NeurQO off, no feature cache (every query rebuilds the shared
        Avito rollups / PIT cache), no PREDICT pushdown
  ne    NeurEngine: NeurQO on, feature cache on (shared artifacts built once and reused),
        PREDICT pushdown on

Subcommands (run inside the NeurEngine container with /code/neurdb-dev/.venv-data/bin/python;
the repository is mounted at /workspace):
  prep   --cfg base|ne --rep N        SELECT stage of all five queries; TIMING rows
  fm     --query Q --cfg base|ne      Exp 1: user names the foundation model,
                                      SELECT ... FROM (PREDICT ... TRAIN tabpfn ON ...) WHERE <candidates>
  sweep  --query Q --strategy eanas|ptnas --budget B
                                      Exp 2: no model named (TRAIN ON ...), so NeurEngine runs model
                                      selection; the baseline swaps in training-based NAS (EA-NAS)
All rows are appended to CSV files in --out.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import subprocess
import time
from pathlib import Path

import psycopg2

ROOT = Path(os.environ.get("NEURENGINE_HOME", "/code/neurdb-dev"))  # the engine, inside the image
REPO = Path(__file__).resolve().parents[1]                           # this repository
PSQL = str(ROOT / "build/psql/bin/psql")
W = REPO / "workloads/avito"
JA = REPO / "workloads/avito_joinheavy"
REL = REPO / "workloads/relbench"
STAGE_LOG = ROOT / "build/stage_log.jsonl"      # per-stage timings written by the AI engine
STRATEGY_FILE = ROOT / "build/ptnas_strategy"   # search strategy read by the AI engine
BATCH = 4096

NQO_PORT = {"avito": 8091, "rel_event": 8089, "rel_hm": 8088}

QUERIES = {
    "avito_1": dict(db="avito", feat="feat2_ctr_1", spec=JA / "spec_h1",
                    cand="categoryid IN (60, 26, 27)"),
    "avito_3": dict(db="avito", feat="feat2_ctr_3", spec=JA / "spec_h3",
                    cand="categoryid IN (60, 26, 27)"),
    "avito_7": dict(db="avito", feat="feat2_ctr_7", spec=JA / "spec_h7",
                    cand="categoryid IN (60, 26, 27)"),
    "event": dict(db="rel_event", feat="feat2_user_attendance", spec=REL / "rel_event_user_attendance_rf",
                  cand="e_timezone = -480"),
    "hm": dict(db="rel_hm", feat="feat_item_sales", spec=REL / "rel_hm_item_sales",
               cand="e_index_group_name = 'Menswear'"),
}


def append(out: Path, name: str, row: dict) -> None:
    path = out / name
    new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)
    print(name, json.dumps(row), flush=True)


def nqo_opts(db: str, nqo: str) -> str:
    return f"-c neurqo={nqo} -c neurqo.server_url=http://127.0.0.1:{NQO_PORT[db]}/action"


def psql_file(db: str, nqo: str, path: Path, **vars_) -> None:
    cmd = [PSQL, "-h", "127.0.0.1", "-U", "neurdb", "-d", db, "-v", "ON_ERROR_STOP=1", "-q", "-f", str(path)]
    for k, v in vars_.items():
        cmd[1:1] = ["-v", f"{k}={v}"]
    env = dict(os.environ, PGOPTIONS=nqo_opts(db, nqo))
    subprocess.run(cmd, check=True, env=env, stdout=subprocess.DEVNULL)


def psql_sql(db: str, nqo: str, sql: str, tag: str, out: Path) -> None:
    tmp = out / f".tmp_{tag}.sql"
    tmp.write_text(sql)
    psql_file(db, nqo, tmp)
    tmp.unlink()


def feat2_sql(h: int) -> str:
    """The statements of 05_feat2.sql that build feat2_ctr_<h>."""
    stmts = [s.strip() for s in (JA / "05_feat2.sql").read_text().split(";\n") if s.strip()]
    return ";\n".join(s for s in stmts if f"feat2_ctr_{h}" in s) + ";\n"


def t_in_sql(q: str) -> str:
    spec = json.loads((QUERIES[q]["spec"] / "features.json").read_text())
    cols = ", ".join(spec.get("selected") or spec["features"])
    feat = QUERIES[q]["feat"]
    return (f"DROP TABLE IF EXISTS t_in_{q};\n"
            f"CREATE TABLE t_in_{q} AS SELECT {cols}, "
            f"CASE WHEN split = 'test' THEN NULL ELSE target END AS target, rid FROM {feat};\n"
            f"ANALYZE t_in_{q};\n")


# ----------------------------------------------------------------- SELECT stage

def cmd_prep(args) -> None:
    out, cfg = Path(args.out), args.cfg
    nqo = "on" if cfg == "ne" else "off"
    cache = cfg == "ne"

    def step(q: str, name: str, fn) -> None:
        t0 = time.time()
        fn()
        append(out, "prep.csv", dict(rep=args.rep, cfg=cfg, query=q, step=name,
                                     ms=round((time.time() - t0) * 1000)))

    # Avito: three CTR queries over one shared PIT feature pipeline
    db = "avito"
    step("avito_1", "cutoffs", lambda: psql_file(db, nqo, W / "tool_cutoffs.sql"))
    if cache:  # shared rollups + PIT feature cache built once, reused by all three queries
        step("avito_1", "rollups", lambda: psql_file(db, nqo, W / "tool_rollups.sql"))
        step("avito_1", "cache_init", lambda: psql_file(db, nqo, W / "tool_feat_cache_init.sql"))
    for h in (1, 3, 7):
        q = f"avito_{h}"
        if not cache:  # every query prepares its data from the base tables
            step(q, "rollups", lambda: psql_file(db, nqo, W / "tool_rollups.sql"))
            step(q, "cache_init", lambda: psql_file(db, nqo, W / "tool_feat_cache_init.sql"))
        step(q, "label", lambda: psql_file(db, nqo, W / "01_label_adctr.sql", h=h))
        step(q, "features", lambda: psql_file(db, nqo, W / "02_features_adctr_pit.sql", h=h))
        step(q, "task", lambda: psql_file(db, nqo, W / "03_task_table.sql", h=h))
        step(q, "intent", lambda: psql_file(db, nqo, JA / f"04_rf_intent_h{h}.sql"))
        step(q, "feat2", lambda: psql_sql(db, nqo, feat2_sql(h), f"feat2_{h}", out))
        step(q, "t_in", lambda: psql_sql(db, nqo, t_in_sql(q), f"tin_{q}", out))

    # RelBench event / H&M: generated aggregate + join SQL, one query each
    for q in ("event", "hm"):
        d = QUERIES[q]
        for f in sorted(d["spec"].glob("0[2-9]_*.sql")):
            step(q, f.stem, lambda: psql_file(d["db"], nqo, f))
        step(q, "t_in", lambda: psql_sql(d["db"], nqo, t_in_sql(q), f"tin_{q}", out))


def cmd_digest(args) -> None:
    out = Path(args.out)
    for q, d in QUERIES.items():
        r = subprocess.run([str(ROOT / ".venv-data/bin/python"), str(REPO / "e2e/digest_tables.py"),
                            d["db"], d["feat"]], check=True, capture_output=True, text=True)
        _, db, t, n, dig = r.stdout.strip().split(",")
        append(out, "digest.csv", dict(rep=args.rep, cfg=args.cfg, query=q, table=t, rows=n, digest=dig))


# ---------------------------------------------------------------- PREDICT stage

def stage_records(offset: int) -> list:
    with STAGE_LOG.open() as f:
        f.seek(offset)
        return [json.loads(l) for l in f if l.strip()]


def run_predict(q: str, sql: str, n_fed: int, gucs: dict) -> tuple:
    d = QUERIES[q]
    conn = psycopg2.connect(host="127.0.0.1", port=5432, user="neurdb", dbname=d["db"])
    conn.autocommit = True
    cur = conn.cursor()
    for k, v in dict(nr_task_batch_size=BATCH, nr_task_num_batches=math.ceil(n_fed / BATCH),
                     nr_task_epoch=1, **gucs).items():
        cur.execute(f"SET {k} TO {v}")
    off = STAGE_LOG.stat().st_size if STAGE_LOG.exists() else 0
    cur.execute(f"DROP TABLE IF EXISTS pred_{q}")
    t0 = time.time()
    cur.execute(sql)
    ms = (time.time() - t0) * 1000
    cur.execute(f"SELECT count(*), avg(abs(p.nr_pred - f.target)) FROM pred_{q} p "
                f"JOIN {d['feat']} f USING (rid) WHERE f.split = 'test'")
    n_test, mae = cur.fetchone()
    conn.close()
    return ms, n_test, mae, stage_records(off)


def predict_sql(q: str, model: str, cand: str | None) -> tuple:
    spec = json.loads((QUERIES[q]["spec"] / "features.json").read_text())
    cols = ", ".join(spec.get("selected") or spec["features"])
    train = f"TRAIN {model} ON {cols}" if model else f"TRAIN ON {cols}"
    where = f" WHERE {cand}" if cand else ""
    return (f"CREATE TABLE pred_{q} AS SELECT rid, nr_pred FROM "
            f"(PREDICT VALUE OF target FROM (SELECT * FROM t_in_{q}) AS s {train}) AS p{where}")


def count(q: str, where: str = "") -> int:
    d = QUERIES[q]
    conn = psycopg2.connect(host="127.0.0.1", port=5432, user="neurdb", dbname=d["db"])
    cur = conn.cursor()
    cur.execute(f"SELECT count(*) FROM t_in_{q}" + (f" WHERE {where}" if where else ""))
    n = cur.fetchone()[0]
    conn.close()
    return n


def cmd_fm(args) -> None:
    q, cfg = args.query, args.cfg
    cand = QUERIES[q]["cand"]
    push = cfg == "ne"
    # The training (context) scan always reads every row; with pushdown the
    # inference scan reads only the candidate rows (the pushed qual is guarded
    # so it never filters the labelled rows the model is fitted on).
    n_all = count(q)
    gucs = {"nr_predict_pushdown": "on" if push else "off"}
    n_fed = n_all
    if push:
        n_fed = count(q, cand)
        gucs["nr_pipeline.infer_batches"] = math.ceil(n_fed / BATCH)
    ms, n_test, mae, recs = run_predict(q, predict_sql(q, "tabpfn", cand), n_all, gucs)
    tr = next((r for r in recs if r.get("stage") == "train"), {})
    inf = next((r for r in recs if r.get("stage") == "inference"), {})
    append(Path(args.out), "fm.csv", dict(
        rep=args.rep, cfg=cfg, query=q, n_fed=n_fed, n_test_cand=n_test, mae=round(float(mae), 6),
        predict_ms=round(ms), ai_train_s=round(tr.get("total_s", 0), 3),
        ai_infer_s=round(inf.get("total_s", 0), 3), n_context=tr.get("n_labelled")))


def cmd_sweep(args) -> None:
    q = args.query
    STRATEGY_FILE.write_text(args.strategy + "\n")
    ms, n_test, mae, recs = run_predict(q, predict_sql(q, "", None), count(q),
                                        {"nr_search_budget": args.budget, "nr_predict_pushdown": "on"})
    tr = next((r for r in recs if r.get("stage") == "train"), {})
    if tr.get("strategy") != args.strategy:
        raise RuntimeError(f"AI engine ran {tr.get('strategy')!r}, expected {args.strategy!r}")
    search_s = tr.get("filter_s", 0) + tr.get("refine_s", 0)  # EA-NAS reports its search as refine_s
    append(Path(args.out), "sweep.csv", dict(
        query=q, strategy=args.strategy, budget=args.budget, n_test=n_test, mae=round(float(mae), 6),
        predict_ms=round(ms), search_s=round(search_s, 3), final_s=round(tr.get("final_train_s", 0), 3),
        train_total_s=round(tr.get("total_s", 0), 3), arch="-".join(map(str, tr.get("arch", [])))))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prep", "digest", "fm", "sweep"])
    ap.add_argument("--out", default=str(REPO / "results/run"))
    ap.add_argument("--cfg", choices=["base", "ne"])
    ap.add_argument("--rep", type=int, default=0)
    ap.add_argument("--query", choices=sorted(QUERIES))
    ap.add_argument("--strategy", choices=["eanas", "ptnas"])
    ap.add_argument("--budget", type=float, default=10)
    args = ap.parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    {"prep": cmd_prep, "digest": cmd_digest, "fm": cmd_fm, "sweep": cmd_sweep}[args.cmd](args)


if __name__ == "__main__":
    main()
