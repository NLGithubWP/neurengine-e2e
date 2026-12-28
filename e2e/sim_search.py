#!/usr/bin/env python3
"""Simulate the two searches of Experiment 2 on the model-pool table (arch_pool.py).

Both searches run their own algorithm, but every evaluation is looked up instead of retrained,
and the simulated clock advances by the time the table records for that evaluation:

  training-based search (EA-NAS, core.baselines): regularized evolution (population 10, sample 3);
      each candidate is trained for 3 epochs and scored by its best validation MAE so far;
      costs 3 epochs + one validation pass.
  NeurMO (core.run.search_and_train): the coordinator plans (population, generations, top_k) from
      the profiled proxy and epoch costs (resolve_time_aware_search_hparams); pTProxy-scored
      evolutionary filtering (scores cached, each new model costs its proxy time); successive
      halving over the top_k with the same deadline as the real code; each round trains the
      survivors for more epochs (cost: those epochs + one validation pass).

The selected model is then scored by the table's final training (same for both searches).
"Best so far" at budget B keeps, among the models selected with budgets <= B, the one with the
best validation MAE after final training, and reports its test MAE.

On the pool, mutation changes the common width to another width, or the depth by one step.

usage: python3 sim_search.py --pool DIR --query Q [--budgets 1,2,5,10,20,40,80] [--seed 42]
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import deque
from pathlib import Path

WIDTHS = (8, 16, 32, 64, 128, 256, 512)
DEPTHS = (1, 2, 3, 4, 6)
EA_POP, EA_SAMPLE, EA_EPOCHS = 10, 3, 3
MK_RATIO, SH_MIN, SH_MAX, ETA = 60.0, 1, 50, 3


def load(pool: Path, q: str):
    d = pool / q
    recs = {}
    for f in d.glob("*.json"):
        if f.name.startswith("_"):
            continue
        r = json.loads(f.read_text())
        recs[(r["width"], r["depth"])] = r
    timing = json.loads((d / "_timing.json").read_text()) if (d / "_timing.json").exists() else {}
    for (w, dep), r in recs.items():
        t = timing.get(r["arch"])
        if t:  # clean sequential timings
            r["t_proxy"], r["t_epoch"], r["t_eval"] = t["proxy_s"], t["train_s"] + t["eval_s"], t["eval_s"]
        else:  # timings recorded during the parallel training run
            c = r["curve"]
            r["t_proxy"] = r["proxy_s"]
            r["t_epoch"] = sorted(x["train_s"] + x["eval_s"] for x in c)[len(c) // 2]
            r["t_eval"] = sorted(x["eval_s"] for x in c)[len(c) // 2]
    return recs


def val_after(r, epochs: int) -> float:
    """Best validation MAE within the first `epochs` epochs of training."""
    c = r["curve"][: max(1, epochs)]
    return min(x["val"] for x in c)


def mutate(a, rng):
    w, d = a
    ops = ["width"]
    i = DEPTHS.index(d)
    if i + 1 < len(DEPTHS):
        ops.append("insert")
    if i > 0:
        ops.append("delete")
    op = rng.choice(ops)
    if op == "width":
        return (rng.choice([x for x in WIDTHS if x != w]), d)
    return (w, DEPTHS[i + 1] if op == "insert" else DEPTHS[i - 1])


def random_arch(rng):
    return (rng.choice(WIDTHS), rng.choice(DEPTHS))


# ---------------------------------------------------------------- training-based search (EA-NAS)

def eanas(recs, budget, seed):
    rng = random.Random(seed)
    clock, pop, best, n = 0.0, deque(), None, 0
    while best is None or clock < budget:
        if len(pop) < EA_POP:
            a = random_arch(rng)
        else:
            parent = min(rng.sample(list(pop), EA_SAMPLE), key=lambda x: x[1])
            a = mutate(parent[0], rng)
        r = recs[a]
        clock += EA_EPOCHS * r["t_epoch"] + r["t_eval"]
        v = val_after(r, EA_EPOCHS)
        n += 1
        pop.append((a, v))
        if len(pop) > EA_POP:
            pop.popleft()
        if best is None or v < best[1]:
            best = (a, v)
    return best[0], dict(evaluated=n, used_s=clock)


# ---------------------------------------------------------------- training-based search (full training)

def fulltrain(recs, budget, seed):
    """Train models one after another in random order, each to the end of its final training
    (the table's curve: up to 200 epochs, early stop 10); keep the best validation MAE."""
    rng = random.Random(seed)
    order = list(recs)
    rng.shuffle(order)
    clock, best, n = 0.0, None, 0
    for a in order:
        if best is not None and clock >= budget:
            break
        r = recs[a]
        clock += len(r["curve"]) * r["t_epoch"] + r["t_eval"]
        n += 1
        if best is None or r["best_val"] < recs[best]["best_val"]:
            best = a
    return best, dict(evaluated=n, used_s=clock)


def trace(kind, recs, seed, horizon=1e9):
    """Completion time and selection score of every evaluation of a baseline, in order.
    At budget B a baseline has only the evaluations completed by B (none: no model yet)."""
    rng = random.Random(seed)
    out, clock = [], 0.0
    if kind == "fulltrain":
        order = list(recs)
        rng.shuffle(order)
        for a in order:
            r = recs[a]
            clock += len(r["curve"]) * r["t_epoch"] + r["t_eval"]
            out.append((clock, a, r["best_val"]))
        return out
    pop = deque()
    while clock < horizon:
        if len(pop) < EA_POP:
            a = random_arch(rng)
        else:
            a = mutate(min(rng.sample(list(pop), EA_SAMPLE), key=lambda x: x[1])[0], rng)
        r = recs[a]
        clock += EA_EPOCHS * r["t_epoch"] + r["t_eval"]
        v = val_after(r, EA_EPOCHS)
        out.append((clock, a, v))
        pop.append((a, v))
        if len(pop) > EA_POP:
            pop.popleft()
    return out


def selected_at(tr, budget):
    """The model a baseline returns at `budget`: best selection score among completed evaluations."""
    done = [(v, a) for t, a, v in tr if t <= budget]
    return min(done)[1] if done else None


# ---------------------------------------------------------------- NeurMO

def sh_workload(k, unit=SH_MIN, eta=ETA):
    c, e, w = max(1, k), max(1, unit), 0
    while c > 1:
        w += c * e
        c = math.ceil(c / eta)
        e *= eta
    return w


def plan(budget, t_proxy, t_epoch):
    best = None
    for g in range(1, 61):
        p = 4 * g
        k = max(1, round(p * g / MK_RATIO))
        if t_proxy * p * g + t_epoch * sh_workload(k) <= budget:
            best = (p, g, k)
    return best or (4, 1, max(1, round(4 / MK_RATIO)))


def crossover(a, b, rng):
    return (rng.choice([a[0], b[0]]), rng.choice([a[1], b[1]])), (rng.choice([a[0], b[0]]), rng.choice([a[1], b[1]]))


def neurmo(recs, budget, seed, prof):
    rng = random.Random(seed)
    p, g, k = plan(budget, *prof)
    clock, cache = 0.0, {}

    def score(a):
        nonlocal clock
        if a not in cache:
            clock += recs[a]["t_proxy"]
            cache[a] = recs[a]["proxy"]
        return cache[a]

    # filtering: core.search_algorithm.ea.evolutionary_algorithm (elite 10, mutation rate 0.3)
    popl = [random_arch(rng) for _ in range(p)]
    seen = {}
    for _ in range(g):
        cur = [(a, score(a)) for a in popl]
        seen.update(cur)
        cur.sort(key=lambda x: x[1], reverse=True)
        elite = [a for a, _ in cur[:10]]
        nxt = list(elite)
        while len(nxt) < p:
            c1, c2 = crossover(rng.choice(elite), rng.choice(elite), rng)
            c1 = mutate(c1, rng) if rng.random() < 0.3 else c1
            c2 = mutate(c2, rng) if rng.random() < 0.3 else c2
            nxt.append(c1)
            if len(nxt) < p:
                nxt.append(c2)
        popl = nxt[:p]
    top = sorted(seen.items(), key=lambda x: x[1], reverse=True)[:k]
    filtered = len(cache)

    # refinement: successive halving with the deadline of the real code
    cands = [dict(a=a, ep=0, val=None) for a, _ in top]
    cur_ep = SH_MIN
    while len(cands) > 1 and cur_ep <= SH_MAX:
        scored, out = [], False
        for i, c in enumerate(cands):
            r = recs[c["a"]]
            cost = cur_ep * r["t_epoch"] + r["t_eval"]
            # strict deadline, as for the baselines: a training step that would end after the
            # budget is not run (without any trained candidate, the top-scored one is kept)
            if clock + cost > budget:
                scored += [x for x in cands[i:] if x["ep"] > 0]
                out = True
                break
            clock += cost
            ep = c["ep"] + cur_ep
            scored.append(dict(a=c["a"], ep=ep, val=val_after(r, ep)))
        if not scored:
            break
        scored.sort(key=lambda x: x["val"])
        cands = scored[: max(1, math.ceil(len(cands) / ETA))]
        if out or clock >= budget:
            break
        cur_ep = min(SH_MAX, cur_ep * ETA) if cur_ep < SH_MAX else SH_MAX + 1
    return cands[0]["a"], dict(plan=(p, g, k), filtered=filtered, used_s=clock)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--query", required=True)
    ap.add_argument("--budgets", default="1,2,5,10,20,40,80")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    recs = load(Path(args.pool), args.query)
    budgets = [float(b) for b in args.budgets.split(",")]
    med = lambda xs: sorted(xs)[len(xs) // 2]  # noqa: E731
    prof = (med([r["t_proxy"] for r in recs.values()]), med([r["t_epoch"] for r in recs.values()]))
    out = []
    for name, fn in (("fulltrain", lambda b: fulltrain(recs, b, args.seed)),
                     ("eanas", lambda b: eanas(recs, b, args.seed)),
                     ("neurmo", lambda b: neurmo(recs, b, args.seed, prof))):
        inc = None
        for b in budgets:
            a, info = fn(b)
            r = recs[a]
            if inc is None or r["best_val"] < recs[inc]["best_val"]:
                inc = a
            out.append(dict(query=args.query, method=name, budget=b, arch=r["arch"], test=r["test_mae"],
                            inc_arch=recs[inc]["arch"], inc_test=recs[inc]["test_mae"], **info))
    if args.json:
        print(json.dumps(out))
        return
    best = min(recs.values(), key=lambda r: r["test_mae"])
    worst = max(recs.values(), key=lambda r: r["test_mae"])
    print(f"{args.query}: pool test MAE best {best['test_mae']:.5f} ({best['arch']}), "
          f"worst {worst['test_mae']:.5f} ({worst['arch']}); profile proxy={prof[0]:.4f}s epoch={prof[1]:.3f}s")
    for o in out:
        print(f"  {o['method']:7s} B={o['budget']:5.0f}  sel={o['arch']:>14s} test={o['test']:.5f}  "
              f"best-so-far={o['inc_test']:.5f}  {({k: o[k] for k in o if k in ('evaluated', 'plan', 'filtered')})}")


if __name__ == "__main__":
    main()
