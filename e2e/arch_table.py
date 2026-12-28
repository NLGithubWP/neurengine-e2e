#!/usr/bin/env python3
"""Architecture table for Experiment 2 of the thesis end-to-end evaluation.

Trains architectures of the NeurMO search space (ResNet, 2-4 blocks, widths 32/64/128/256:
336 architectures) on the PREDICT input of one query, with the final-training settings that
both searches use after selection (core.baselines.FINAL: 200 epochs, early stop 10, seed 42),
and records each architecture's validation MAE and test MAE. Searches can then be compared on
the same final training by looking up the architectures they select.

Data handling is that of StatefulPTNAS.fit: the labelled rows of t_in_<query> (in scan order,
as text, NULL = ""), the same preprocessor and stype hints, and the same 20% validation split
(rng 42). Test MAE is measured on the test rows against <feat>.target, as run_thesis_e2e does.

Usage (inside the experiment container):
    python arch_table.py --query avito_1 --archs sample10 --out /workspace/results/arch_table
  python arch_table.py --query avito_1 --archs all      --out ...   (resumes: skips rows present)
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import io
import itertools
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg2
import torch
import torch_frame.data
from torch_frame import stype

sys.path.insert(0, os.path.join(os.environ.get("NEURENGINE_HOME", "/code/neurdb-dev"), "aiengine/runtime"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import neurdbrt.app  # noqa: E402,F401  (import order of server.py; avoids a circular import)
from neurdbrt.model.ptnas.core import ptnas_full as pf  # noqa: E402
from neurdbrt.model.ptnas.core.baselines import FINAL, _build  # noqa: E402
from neurdbrt.model.ptnas.core.run import predict  # noqa: E402
from neurdbrt.model.ptnas.core.table_data import TableData, TaskType  # noqa: E402
from neurdbrt.model.ptnas.stateful import StatefulPTNAS  # noqa: E402
from neurdbrt.model.tabpfn import pg_types_to_hints  # noqa: E402
from neurdbrt.model.tabpfn.model import REGRESSION  # noqa: E402
from run_thesis_e2e import QUERIES  # noqa: E402

SEED = 42
BLOCKS, WIDTHS = (2, 3, 4), (32, 64, 128, 256)
ALL_ARCHS = [list(a) for n in BLOCKS for a in itertools.product(WIDTHS, repeat=n)]


def load(q: str):
    d = QUERIES[q]
    spec = json.loads((d["spec"] / "features.json").read_text())
    cols = spec.get("selected") or spec["features"]
    conn = psycopg2.connect(host="127.0.0.1", port=5432, user="neurdb", dbname=d["db"])
    cur = conn.cursor()
    cur.execute("SELECT a.attname, format_type(a.atttypid, a.atttypmod) FROM pg_attribute a "
                "WHERE a.attrelid = %s::regclass AND a.attnum > 0 AND NOT a.attisdropped", (f"t_in_{q}",))
    types = dict(cur.fetchall())
    sel = ", ".join(["target::text"] + [f"{c}::text" for c in cols] + ["rid"])
    cur.execute(f"SELECT {sel} FROM t_in_{q}")
    rows = cur.fetchall()
    cur.execute(f"SELECT rid, target FROM {d['feat']} WHERE split = 'test'")
    truth = dict(cur.fetchall())
    conn.close()
    hints = pg_types_to_hints(cols, [types[c] for c in cols])
    return cols, hints, rows, truth


def prepare(q: str):
    cols, hints, rows, truth = load(q)
    y = ["" if r[0] is None else r[0] for r in rows]
    X = [["" if v is None else v for v in r[1:-1]] for r in rows]
    rid = [r[-1] for r in rows]
    lab = [i for i, t in enumerate(y) if t.strip() != ""]
    test = [i for i, t in enumerate(y) if t.strip() == "" and rid[i] in truth]

    sp = StatefulPTNAS(target_col="target", task_type=REGRESSION, feature_names=cols, stype_hints=hints,
                       device="cuda:0", seed=SEED)
    # StatefulPTNAS.fit up to the search
    feat_df = pd.DataFrame([X[i] for i in lab], columns=cols)
    y_arr = sp._coerce_target(pd.Series([y[i] for i in lab])).to_numpy()
    context = feat_df.copy()
    context["target"] = y_arr
    sp._pre.fit(context, "target")
    df = sp._to_frame(feat_df)
    df["target"] = y_arr
    perm = np.random.default_rng(SEED).permutation(len(df))
    n_val = max(1, int(round(sp.val_ratio * len(df))))
    val_df = df.iloc[perm[:n_val]].reset_index(drop=True)
    train_df = df.iloc[perm[n_val:]].reset_index(drop=True)
    c2s = {c: stype.numerical for c in sp._cols}
    c2s.update({c: stype.categorical for c in sp._cat_cols})
    c2s["target"] = stype.numerical
    table = TableData(train_df=train_df, val_df=val_df, test_df=val_df, col_to_stype=c2s,
                      target_col="target", task_type=TaskType.REGRESSION)
    table.materilize()
    test_frame = sp._to_frame(pd.DataFrame([X[i] for i in test], columns=cols))
    test_y = np.array([float(truth[rid[i]]) for i in test])
    return table, test_frame, test_y, len(train_df), len(val_df)


def train_one(arch, table, test_frame, test_y):
    pf.set_seed(SEED)
    random.seed(SEED)
    t0 = time.time()
    model = _build(arch, table)
    pf.deactivate_dropout(model)
    tl = torch_frame.data.DataLoader(table.train_tf, batch_size=FINAL["batch"], shuffle=True)
    vl = torch_frame.data.DataLoader(table.val_tf, batch_size=FINAL["batch"], shuffle=False)
    with contextlib.redirect_stdout(io.StringIO()):  # train_model prints every epoch
        model, _ = pf.train_model(model, tl, vl, True, num_epochs=FINAL["epochs"], lr=FINAL["lr"],
                                  max_batches_per_epoch=FINAL["max_batches"],
                                  early_stop_patience=FINAL["early_stop"])
    val = pf.evaluate_model(model, vl, True)[0]
    pred = predict(model, table, test_frame, is_regression=True)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return float(val), float(np.mean(np.abs(pred - test_y))), time.time() - t0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--query", required=True, choices=list(QUERIES))
    ap.add_argument("--archs", default="sample10", help="sample10 | all")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    archs = ALL_ARCHS
    if args.archs == "sample10":
        archs = random.Random(SEED).sample(ALL_ARCHS, 10)
    elif args.archs != "all":  # explicit list, e.g. 32-32,256-256-128-256
        archs = [[int(c) for c in a.split("-")] for a in args.archs.split(",")]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "arch_table.csv"
    done = set()
    if path.exists():
        with path.open() as f:
            done = {(r["query"], r["arch"]) for r in csv.DictReader(f)}

    pf.device = torch.device("cuda:0")
    t0 = time.time()
    table, test_frame, test_y, n_train, n_val = prepare(args.query)
    print(f"{args.query}: prepared in {time.time() - t0:.1f}s, train={n_train} val={n_val} "
          f"test={len(test_y)}", flush=True)
    for arch in archs:
        key = "-".join(map(str, arch))
        if (args.query, key) in done:
            continue
        val, test, secs = train_one(arch, table, test_frame, test_y)
        new = not path.exists()
        with path.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["query", "arch", "val_mae", "test_mae", "train_s"])
            if new:
                w.writeheader()
            w.writerow(dict(query=args.query, arch=key, val_mae=round(val, 6), test_mae=round(test, 6),
                            train_s=round(secs, 2)))
        print(f"{args.query} {key}: val={val:.5f} test={test:.5f} ({secs:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
