#!/usr/bin/env python3
"""Model-pool table for Experiment 2: train every model of a fixed pool once, so that the searches
can be simulated by table lookup instead of retraining (as NAS benchmarks do).

Pool: ResNets of the NeurMO search space with one width for all blocks,
width in {8, 16, 32, 64, 128, 256, 512} x depth in {1, 2, 3, 4, 6} = 35 models.

For each (query, model) one JSON file records
  params                    number of trainable parameters
  proxy, proxy_s            pTProxy score and its time (the filtering signal of NeurMO)
  curve                     per epoch: validation MAE, training time, validation time
                            (the signal of training-based search and of successive halving)
  best_val, test_mae        after the final training used by both searches (core.baselines.FINAL:
                            up to 200 epochs, early stop 10, best-validation weights restored)
Seed 42 throughout. Data handling is that of StatefulPTNAS.fit (see arch_table.prepare).

Steps:
  dump   (experiment container, has the database): python arch_pool.py dump --out DIR
  train  (any GPU container):  python arch_pool.py train --query Q --shard I --nshards N --out DIR
  time   (one idle GPU, sequential): python arch_pool.py time --query Q --out DIR
         re-measures proxy and epoch times without parallel interference.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import io
import json
import pickle
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch_frame.data

sys.path.insert(0, str(Path(__file__).resolve().parent))
import arch_table as at  # noqa: E402  (also sets up the neurdbrt imports)
from neurdbrt.model.ptnas.core import ptnas_full as pf  # noqa: E402
from neurdbrt.model.ptnas.core.baselines import FINAL, _build  # noqa: E402
from neurdbrt.model.ptnas.core.encoders import (  # noqa: E402
    construct_stype_encoder_dict, default_stype_encoder_cls_kwargs)
from neurdbrt.model.ptnas.core.run import predict  # noqa: E402

SEED = at.SEED
WIDTHS = (8, 16, 32, 64, 128, 256, 512)
DEPTHS = (1, 2, 3, 4, 6)
POOL = [[w] * d for w in WIDTHS for d in DEPTHS]
QUERIES = ("avito_1", "avito_3", "avito_7", "event", "hm")


def key(arch) -> str:
    return "-".join(map(str, arch))


def dump(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for q in QUERIES:
        with (out / f"data_{q}.pkl").open("wb") as f:
            pickle.dump(at.load(q), f)
        print("dumped", q, flush=True)


def prepared(q: str, out: Path):
    with (out / f"data_{q}.pkl").open("rb") as f:
        data = pickle.load(f)
    at.load = lambda _q: data  # prepare() reads the dump instead of the database
    return at.prepare(q)


def proxy_fn(table):
    random.seed(SEED)
    pf.set_seed(SEED)
    x = pf.prepare_sample_batch_for_proxy(table, "resnet", sample_size=256)
    enc = construct_stype_encoder_dict(default_stype_encoder_cls_kwargs)
    return pf.create_evaluation_function(x, table, table.col_stats, table.col_names_dict, enc, 1, "resnet")


def sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def train(arch, table, test_frame, test_y, max_epochs=FINAL["epochs"], early_stop=FINAL["early_stop"]):
    """pf.train_model with per-epoch records (same loss, optimizer, batches, early stopping)."""
    pf.set_seed(SEED)
    random.seed(SEED)
    model = _build(arch, table)
    pf.deactivate_dropout(model)
    tl = torch_frame.data.DataLoader(table.train_tf, batch_size=FINAL["batch"], shuffle=True)
    vl = torch_frame.data.DataLoader(table.val_tf, batch_size=FINAL["batch"], shuffle=False)
    loss_fn = torch.nn.L1Loss()
    opt = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=FINAL["lr"])
    best, best_state, patience, curve = float("inf"), None, 0, []
    for epoch in range(max_epochs):
        sync()
        t0 = time.time()
        model.train()
        for idx, batch in enumerate(tl):
            if idx > FINAL["max_batches"]:
                break
            opt.zero_grad()
            batch = batch.to(pf.device)
            pred = model(batch)
            pred = pred.view(-1) if pred.size(1) == 1 else pred
            loss_fn(pred, batch.y.float()).backward()
            opt.step()
        sync()
        t1 = time.time()
        with contextlib.redirect_stdout(io.StringIO()):
            logits, _, yhat = pf.test(model, vl, is_regression=True)
        val = float(pf.mean_absolute_error(logits, yhat))
        sync()
        curve.append(dict(epoch=epoch + 1, val=round(val, 6), train_s=round(t1 - t0, 4),
                          eval_s=round(time.time() - t1, 4)))
        if val < best:
            best, best_state, patience = val, copy.deepcopy(model.state_dict()), 0
        else:
            patience += 1
            if patience > early_stop:
                break
    if best_state:
        model.load_state_dict(best_state)
    pred = predict(model, table, test_frame, is_regression=True)
    return model, curve, best, float(np.mean(np.abs(pred - test_y)))


def cmd_train(args) -> None:
    out = Path(args.out)
    pf.device = torch.device("cuda:0")
    table, test_frame, test_y, n_train, n_val = prepared(args.query, out)
    score = proxy_fn(table)
    d = out / args.query
    d.mkdir(parents=True, exist_ok=True)
    for i, arch in enumerate(POOL):
        if i % args.nshards != args.shard or (d / f"{key(arch)}.json").exists():
            continue
        sync()
        t0 = time.time()
        proxy = score(arch)
        sync()
        proxy_s = time.time() - t0
        t0 = time.time()
        model, curve, best, test = train(arch, table, test_frame, test_y)
        rec = dict(query=args.query, arch=key(arch), width=arch[0], depth=len(arch),
                   params=sum(p.numel() for p in model.parameters() if p.requires_grad),
                   proxy=proxy, proxy_s=round(proxy_s, 4), best_val=round(best, 6),
                   test_mae=round(test, 6), epochs=len(curve), train_total_s=round(time.time() - t0, 2),
                   n_train=n_train, n_val=n_val, n_test=len(test_y), curve=curve)
        (d / f"{key(arch)}.json").write_text(json.dumps(rec))
        print(f"{args.query} {key(arch)}: params={rec['params']} val={best:.5f} test={test:.5f} "
              f"epochs={len(curve)} ({rec['train_total_s']}s)", flush=True)


def cmd_time(args) -> None:
    """Clean timings: proxy time (median of 3) and epoch time (median over 3 epochs), sequential."""
    out = Path(args.out)
    pf.device = torch.device("cuda:0")
    table, test_frame, test_y, *_ = prepared(args.query, out)
    d = out / args.query
    rows = {}
    for arch in POOL:
        ps = []
        for _ in range(3):
            score = proxy_fn(table)  # fresh cache, so the proxy is recomputed
            sync()
            t0 = time.time()
            score(arch)
            sync()
            ps.append(time.time() - t0)
        _, curve, *_ = train(arch, table, test_frame, test_y, max_epochs=3, early_stop=10 ** 6)
        rows[key(arch)] = dict(proxy_s=float(np.median(ps)),
                               train_s=float(np.median([c["train_s"] for c in curve])),
                               eval_s=float(np.median([c["eval_s"] for c in curve])))
        print(args.query, key(arch), rows[key(arch)], flush=True)
    (d / "_timing.json").write_text(json.dumps(rows, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["dump", "train", "time"])
    ap.add_argument("--query", choices=list(QUERIES))
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.cmd == "dump":
        dump(Path(args.out))
    elif args.cmd == "train":
        cmd_train(args)
    else:
        cmd_time(args)


if __name__ == "__main__":
    main()
