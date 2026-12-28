"""RelBench multi-table workloads for the NeurEngine end-to-end experiments.

Two steps, both run inside the NeurEngine container with the data venv
(relbench==2.0.2, the version pTNAS uses):

  load   copy a RelBench database (all tables, keys and indexes) and one task's
         train/val/test rows into a NeurDB database. Setup, not timed.
  emit   write the data-access SQL for the task: one CREATE TABLE AS per child
         relationship (time-windowed aggregates) and one final CREATE TABLE AS
         joining the task rows, the entity table and the aggregates into the
         flat table feat_<task>. This SQL is the QO stage of the experiment.

The features follow the recipe pTNAS used to build its flattened tables
(featuretools DFS in NeurIDA cmds/generate_table_data.py): depth 1, training
window = 4 x task timedelta, aggregates count/sum/max/min/mean/num_unique/mode
(percent_true for booleans), default transforms on the entity's own columns
(day/year/month/weekday of dates, num_characters/num_words of text), and at
most 100k task rows per split (seed 2025). Data is used only up to each row's
cutoff time, so features never see the label window.

usage:
  python relbench_e2e.py load --dataset rel-event --task user-attendance --db rel_event
  python relbench_e2e.py emit --dataset rel-event --task user-attendance --db rel_event --out DIR
"""

from __future__ import annotations

import argparse
import io
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg2
from relbench.datasets import get_dataset
from relbench.tasks import get_task

SAMPLE_SIZE = 100_000  # per split, as in pTNAS's fit-medium tables
SAMPLE_SEED = 2025
WINDOW_STEPS = 4  # training window = 4 x task.timedelta
CATEGORICAL_MAX_RATIO = 0.2  # object columns above this unique ratio are free text
SKIP_COLS = {"index"}  # plus "unnamed*" row-id artifacts of the CSV exports
RESERVED = {"user", "order", "group", "table", "select", "where", "from", "limit", "offset"}


def ident(name: str) -> str:
    s = re.sub(r"[^a-z0-9_]", "_", str(name).strip().lower())
    if s[0].isdigit():
        s = "c_" + s
    return s + "_" if s in RESERVED else s


def pg_type(series: pd.Series) -> str:
    dt = series.dtype
    if pd.api.types.is_bool_dtype(dt):
        return "boolean"
    if pd.api.types.is_integer_dtype(dt):
        return "bigint"
    if pd.api.types.is_float_dtype(dt):
        return "double precision"
    if pd.api.types.is_datetime64_any_dtype(dt):
        return "timestamp"
    return "text"


def connect(db: str, create: bool = False):
    if create:
        c = psycopg2.connect(host="127.0.0.1", port=5432, user="neurdb", dbname="template1")
        c.autocommit = True
        with c.cursor() as cur:
            cur.execute("SELECT 1 FROM pg_database WHERE datname = %s", (db,))
            if cur.fetchone() is None:
                cur.execute(f'CREATE DATABASE "{db}"')
        c.close()
    c = psycopg2.connect(host="127.0.0.1", port=5432, user="neurdb", dbname=db)
    c.autocommit = True
    return c


def copy_df(cur, table: str, df: pd.DataFrame, chunk: int = 1_000_000) -> None:
    for start in range(0, len(df), chunk):
        buf = io.StringIO()
        df.iloc[start:start + chunk].to_csv(buf, index=False, header=False, date_format="%Y-%m-%d %H:%M:%S")
        buf.seek(0)
        cur.copy_expert(f"COPY {table} FROM STDIN WITH (FORMAT csv)", buf)


def load_relbench(dataset: str, task_name: str):
    ds = get_dataset(dataset, download=True)
    db = ds.get_db(upto_test_timestamp=False)
    task = get_task(dataset, task_name, download=True)
    return ds, db, task


def task_rows(task) -> pd.DataFrame:
    """train/val/test rows, each sampled to at most SAMPLE_SIZE rows."""
    np.random.seed(SAMPLE_SEED)
    parts = []
    for split in ("train", "val", "test"):
        df = task.get_table(split, mask_input_cols=False).df
        if len(df) > SAMPLE_SIZE:
            df = df.iloc[np.random.permutation(len(df))[:SAMPLE_SIZE]]
        df = pd.DataFrame({
            "entity_id": df[task.entity_col].to_numpy(),
            "ts": df[task.time_col].to_numpy(),
            "target": df[task.target_col].astype(float).to_numpy(),
            "split": split,
        })
        parts.append(df)
    out = pd.concat(parts, ignore_index=True)
    out.insert(0, "rid", np.arange(len(out), dtype=np.int64))
    return out


# --------------------------------------------------------------------- load

def cmd_load(args) -> None:
    ds, db, task = load_relbench(args.dataset, args.task)
    conn = connect(args.db, create=True)
    cur = conn.cursor()
    for name, t in db.table_dict.items():
        tname = ident(name)
        cur.execute(f"SELECT to_regclass(%s)", (tname,))
        if cur.fetchone()[0] is not None and not args.reload:
            print(f"skip {tname} (exists)")
            continue
        df = t.df.copy()
        df.columns = [ident(c) for c in df.columns]
        cols = ", ".join(f"{c} {pg_type(df[c])}" for c in df.columns)
        t0 = time.time()
        cur.execute(f"DROP TABLE IF EXISTS {tname} CASCADE")
        cur.execute(f"CREATE TABLE {tname} ({cols})")
        copy_df(cur, tname, df)
        if t.pkey_col:
            cur.execute(f"ALTER TABLE {tname} ADD PRIMARY KEY ({ident(t.pkey_col)})")
        tcol = ident(t.time_col) if t.time_col else None
        for fk in t.fkey_col_to_pkey_table:
            on = f"{ident(fk)}, {tcol}" if tcol else ident(fk)
            cur.execute(f"CREATE INDEX ON {tname} ({on})")
        print(f"loaded {tname}: {len(df)} rows in {time.time() - t0:.0f}s", flush=True)

    tt = f"task_{ident(args.task)}"
    rows = task_rows(task)
    cur.execute(f"DROP TABLE IF EXISTS {tt}")
    ent_type = pg_type(db.table_dict[task.entity_table].df[db.table_dict[task.entity_table].pkey_col])
    cur.execute(
        f"CREATE TABLE {tt} (rid bigint PRIMARY KEY, entity_id {ent_type}, ts timestamp, "
        f"target double precision, split text)"
    )
    copy_df(cur, tt, rows)
    cur.execute(f"CREATE INDEX ON {tt} (entity_id, ts)")
    cur.execute("ANALYZE")
    print(f"loaded {tt}: " + ", ".join(f"{s}={n}" for s, n in rows.split.value_counts().items()))
    meta = {
        "dataset": args.dataset, "task": args.task, "entity_table": ident(task.entity_table),
        "entity_pkey": ident(db.table_dict[task.entity_table].pkey_col),
        "timedelta_days": task.timedelta / pd.Timedelta(days=1),
        "task_type": str(task.task_type),
    }
    cur.execute("CREATE TABLE IF NOT EXISTS relbench_meta (task text PRIMARY KEY, meta jsonb)")
    cur.execute("INSERT INTO relbench_meta VALUES (%s, %s) ON CONFLICT (task) DO UPDATE SET meta = EXCLUDED.meta",
                (args.task, json.dumps(meta)))
    conn.close()


# --------------------------------------------------------------------- emit

def classify(df: pd.DataFrame, skip: set) -> dict:
    """column -> numeric | boolean | categorical | text | datetime (keys skipped)."""
    out = {}
    sample = df.sample(min(len(df), 1_000_000), random_state=0) if len(df) else df
    for c in df.columns:
        if c in skip or c in SKIP_COLS or c.startswith("unnamed"):
            continue
        dt = df[c].dtype
        if pd.api.types.is_bool_dtype(dt):
            out[c] = "boolean"
        elif pd.api.types.is_numeric_dtype(dt):
            out[c] = "numeric"
        elif pd.api.types.is_datetime64_any_dtype(dt):
            out[c] = "datetime"
        else:
            nn = sample[c].dropna()
            ratio = nn.nunique() / max(len(nn), 1)
            out[c] = "categorical" if ratio <= CATEGORICAL_MAX_RATIO else "text"
    return out


def cmd_emit(args) -> None:
    ds, db, task = load_relbench(args.dataset, args.task)
    tag = ident(args.task)
    tt = f"task_{tag}"
    ent_name = task.entity_table
    ent = db.table_dict[ent_name]
    ent_t, ent_pk = ident(ent_name), ident(ent.pkey_col)
    window_days = WINDOW_STEPS * (task.timedelta / pd.Timedelta(days=1))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    steps = []          # (file name, sql)
    final_cols = []     # select-list entries of the final table
    final_joins = []
    feature_names = []

    # entity's own columns (+ default transforms)
    ent_df = ent.df.rename(columns=ident)
    ent_types = classify(ent_df, {ent_pk} | {ident(c) for c in ent.fkey_col_to_pkey_table})
    for c, kind in ent_types.items():
        if kind in ("numeric", "boolean", "categorical"):
            final_cols.append(f"e.{c} AS e_{c}")
            feature_names.append(f"e_{c}")
        elif kind == "datetime":
            for part, expr in (("day", "day"), ("year", "year"), ("month", "month"), ("weekday", "isodow")):
                final_cols.append(f"extract({expr} FROM e.{c})::int AS e_{c}_{part}")
                feature_names.append(f"e_{c}_{part}")
        elif kind == "text":
            final_cols.append(f"length(e.{c}) AS e_{c}_nchar")
            final_cols.append(f"coalesce(array_length(regexp_split_to_array(btrim(e.{c}), '\\s+'), 1), 0) AS e_{c}_nword")
            feature_names += [f"e_{c}_nchar", f"e_{c}_nword"]

    # child relationships: aggregates over the window ending at the cutoff
    n = 0
    for child_name, child in db.table_dict.items():
        for fk, parent in child.fkey_col_to_pkey_table.items():
            if parent != ent_name:
                continue
            n += 1
            c_t, c_fk = ident(child_name), ident(fk)
            tcol = ident(child.time_col) if child.time_col else None
            c_df = child.df.rename(columns=ident)
            keys = {ident(k) for k in child.fkey_col_to_pkey_table} | ({ident(child.pkey_col)} if child.pkey_col else set())
            kinds = classify(c_df, keys | ({tcol} if tcol else set()))
            prefix = f"{c_t}_{c_fk}" if sum(1 for p in child.fkey_col_to_pkey_table.values() if p == ent_name) > 1 else c_t
            agg = f"agg_{tag}_{n}"
            aggs = ["count(*) AS n"]
            for c, kind in kinds.items():
                if kind == "numeric":
                    aggs += [f"sum(c.{c})::float8 AS sum_{c}", f"max(c.{c})::float8 AS max_{c}",
                             f"min(c.{c})::float8 AS min_{c}", f"avg(c.{c})::float8 AS mean_{c}"]
                elif kind == "boolean":
                    aggs.append(f"avg(c.{c}::int)::float8 AS pct_true_{c}")
                elif kind == "categorical":
                    aggs += [f"count(DISTINCT c.{c}) AS nuniq_{c}",
                             f"mode() WITHIN GROUP (ORDER BY c.{c}) AS mode_{c}"]
            if tcol:
                sql = (f"DROP TABLE IF EXISTS {agg};\n"
                       f"CREATE TABLE {agg} AS\n"
                       f"SELECT k.entity_id, k.ts,\n       " + ",\n       ".join(aggs) + "\n"
                       f"FROM {tt} k\n"
                       f"JOIN {c_t} c ON c.{c_fk} = k.entity_id\n"
                       f"            AND c.{tcol} <= k.ts\n"
                       f"            AND c.{tcol} >  k.ts - interval '{window_days:g} days'\n"
                       f"GROUP BY k.entity_id, k.ts;\n"
                       f"ANALYZE {agg};\n")
                on = f"a{n}.entity_id = t.entity_id AND a{n}.ts = t.ts"
            else:  # no time column: every row is usable at any cutoff
                sql = (f"DROP TABLE IF EXISTS {agg};\n"
                       f"CREATE TABLE {agg} AS\n"
                       f"SELECT c.{c_fk} AS entity_id,\n       " + ",\n       ".join(aggs) + "\n"
                       f"FROM {c_t} c\n"
                       f"GROUP BY c.{c_fk};\n"
                       f"ANALYZE {agg};\n")
                on = f"a{n}.entity_id = t.entity_id"
            steps.append((f"02_agg_{n}_{c_t}_{c_fk}.sql", sql))
            final_joins.append(f"LEFT JOIN {agg} a{n} ON {on}")
            for a in aggs:
                col = a.rsplit(" AS ", 1)[1]
                name = f"{prefix}_{col}"[:63]
                expr = f"coalesce(a{n}.{col}, 0)" if col == "n" else f"a{n}.{col}"
                final_cols.append(f"{expr} AS {name}")
                feature_names.append(name)

    final = (f"DROP TABLE IF EXISTS feat_{tag};\n"
             f"CREATE TABLE feat_{tag} AS\n"
             f"SELECT t.rid, t.entity_id, t.ts, t.split,\n       "
             + ",\n       ".join(final_cols) +
             f",\n       t.target\n"
             f"FROM {tt} t\n"
             f"JOIN {ent_t} e ON e.{ent_pk} = t.entity_id\n"
             + "\n".join(final_joins) + ";\n"
             f"ALTER TABLE feat_{tag} ADD PRIMARY KEY (rid);\n"
             f"ANALYZE feat_{tag};\n")
    steps.append(("03_feat.sql", final))

    for fname, sql in steps:
        (out / fname).write_text(f"-- {args.dataset} / {args.task}: generated by relbench_e2e.py\n" + sql)
    (out / "features.json").write_text(json.dumps({
        "dataset": args.dataset, "task": args.task, "db": args.db, "table": f"feat_{tag}",
        "window_days": window_days, "features": feature_names,
    }, indent=1))
    print(f"wrote {len(steps)} SQL files and {len(feature_names)} features to {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("load", "emit"):
        p = sub.add_parser(name)
        p.add_argument("--dataset", required=True)
        p.add_argument("--task", required=True)
        p.add_argument("--db", required=True)
        if name == "load":
            p.add_argument("--reload", action="store_true")
        else:
            p.add_argument("--out", required=True)
    args = ap.parse_args()
    {"load": cmd_load, "emit": cmd_emit}[args.cmd](args)


if __name__ == "__main__":
    main()
