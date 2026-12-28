#!/usr/bin/env python3
"""Curves of Experiment 2 (thesis, NeurRT chapter, end-to-end evaluation): the searches of
sim_search.py on the model-pool table of arch_pool.py, repeated with 100 seeds.

For each query, method, and budget B: the validation MAE (after final training) of the best model
selected with a budget <= B ("best so far"), median over the runs. A run that has not finished
any model by B counts as worse than every model, so a point is missing while more than half of
the runs have no model yet.

NeurMO uses the coordinator setting for tabular data of the NeurMO chapter: M/K = 30, U = 2, eta = 3.

usage: python3 exp2_curves.py --pool DIR --out FILE.json
"""

from __future__ import annotations

import argparse
import json
import statistics as st
from pathlib import Path

import sim_search as s

QUERIES = ["avito_1", "avito_3", "avito_7", "event", "hm"]
BUDGETS = [1, 2, 5, 10, 20, 40, 80]
SEEDS = range(42, 142)
INF = float("inf")


def best_so_far(recs, pick):
    inc, out = None, []
    for b in BUDGETS:
        a = pick(b)
        if a is not None and (inc is None or recs[a]["best_val"] < recs[inc]["best_val"]):
            inc = a
        out.append(inc)
    return out


def median_of(recs, runs, key):
    res = []
    for i in range(len(BUDGETS)):
        xs = sorted(INF if r[i] is None else recs[r[i]][key] for r in runs)
        m = xs[len(xs) // 2]
        res.append(None if m == INF else m)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    s.MK_RATIO, s.SH_MIN, s.ETA = 30.0, 2, 3
    out = dict(budgets=BUDGETS, seeds=[SEEDS.start, SEEDS.stop - 1],
               neurmo=dict(mk_ratio=s.MK_RATIO, u=s.SH_MIN, eta=s.ETA), queries={})
    for q in QUERIES:
        recs = s.load(Path(args.pool), q)
        med = lambda xs: sorted(xs)[len(xs) // 2]  # noqa: E731
        prof = (med([r["t_proxy"] for r in recs.values()]), med([r["t_epoch"] for r in recs.values()]))
        full = {a: len(r["curve"]) * r["t_epoch"] + r["t_eval"] for a, r in recs.items()}
        vals = sorted(r["best_val"] for r in recs.values())
        traces = {
            "b1": [s.trace("fulltrain", recs, sd) for sd in SEEDS],
            "b2": [s.trace("eanas", recs, sd, max(BUDGETS)) for sd in SEEDS],
        }
        runs = {m: [best_so_far(recs, lambda b, t=t: s.selected_at(t, b)) for t in traces[m]] for m in traces}
        runs["nm"] = [best_so_far(recs, lambda b, sd=sd: s.neurmo(recs, b, sd, prof)[0]) for sd in SEEDS]
        d = dict(pool=dict(n=len(recs), params=[min(r["params"] for r in recs.values()),
                                                max(r["params"] for r in recs.values())],
                           best_val=vals[0], median_val=vals[len(vals) // 2],
                           best_arch=min(recs.values(), key=lambda r: r["best_val"])["arch"],
                           full_train_s_median=st.median(full.values()), full_train_s_total=sum(full.values()),
                           proxy_s_median=prof[0], epoch_s_median=prof[1]))
        for m in runs:
            v = median_of(recs, runs[m], "best_val")
            d[m] = dict(val=v, test=median_of(recs, runs[m], "test_mae"),
                        rank=[None if x is None else 1 + sum(y < x - 1e-12 for y in vals) for x in v],
                        with_model=[sum(r[i] is not None for r in runs[m]) for i in range(len(BUDGETS))])
        for m in ("b1", "b2"):  # evaluations finished within each budget (median over runs)
            d[m]["evaluated"] = [st.median(sum(t <= b for t, _, _ in tr) for tr in traces[m]) for b in BUDGETS]
        d["nm"]["used_s"] = [st.median(s.neurmo(recs, b, sd, prof)[1]["used_s"] for sd in SEEDS) for b in BUDGETS]
        out["queries"][q] = d
        print(q, "nm", d["nm"]["val"], "b1", d["b1"]["val"], "b2", d["b2"]["val"], flush=True)
    Path(args.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
