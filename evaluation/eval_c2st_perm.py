#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Participant-level permutation test for the C2ST (raw values).

Same data, folds and classifier as eval_c2st.py (C2ST-NN of Lopez-Paz & Oquab:
one hidden layer of 20 ReLU units, Adam lr 1e-3, batch 128, 100 epochs;
subject-grouped, label-stratified 5-fold CV; statistic = out-of-fold accuracy).

Null distribution: for each permutation, every participant's labels are flipped
with probability 1/2, jointly for all of that participant's rows (reference and
completed). This keeps every within-participant dependence (repeated visits,
reference/completed pairs) and keeps each fold label-balanced. For every
permutation the classifiers of all five folds are retrained on the fixed folds,
so the dependence among cross-validated predictions is part of the null.

    p = (1 + #{b : acc_b >= acc_obs}) / (B + 1),   one-sided, B = 199 by default.

acc_obs is the accuracy of the unpermuted labels trained in the same batch
(permutation 0). Each table is tested separately: single-imputation methods
have one table; DDPM and MICE have five draws (score mean not tested). All
permutations of one mask (draws x (B + 1) x folds models) are trained together
as one batched network on the GPU; the same B label flips are used for every
draw of a mask.

Several GPUs (each task writes a cache file; reruns resume):
    python evaluation/eval_c2st_perm.py --shard 0/6 --device cuda:0 &   ...
    wait; python evaluation/eval_c2st_perm.py --aggregate-only

Outputs (evaluation_results/c2st_perm): c2st_perm_per_draw.csv,
c2st_perm_per_mask.csv, c2st_perm_per_seed.csv, c2st_perm_summary.csv,
c2st_perm_skipped.csv, c2st_perm_config.json, cache/
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.model_selection import StratifiedGroupKFold

import eval_common as ec
from eval_c2st import split_seed

CACHE_VERSION = "perm-v1"
METRICS = ["accuracy", "p_perm", "significant_perm", "p_normal", "significant_normal",
           "null_mean", "null_sd"]


def fit_predict_perm(x_all, labels, folds, cfg, seed, device):
    """x_all (T, N, p); labels (P, N) with labels[0] = observed.

    Returns out-of-fold accuracy (T, P). Model m: table t, permutation b, fold f,
    m = (t * P + b) * F + f.
    """
    import torch

    T, N, p = x_all.shape
    P = labels.shape[0]
    F, h = len(folds), cfg["hidden"]
    M = T * P * F
    m_idx = torch.arange(M, device=device)
    t_of = m_idx // (P * F)
    b_of = (m_idx // F) % P
    f_of = m_idx % F
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    def uniform(shape, fan_in):  # torch.nn.Linear default initialisation
        bound = 1.0 / math.sqrt(fan_in)
        return ((torch.rand(shape, generator=gen, device=device) * 2 - 1) * bound).requires_grad_()

    w1, b1 = uniform((M, p, h), p), uniform((M, h), p)
    w2, b2 = uniform((M, h), h), uniform((M,), h)
    opt = torch.optim.Adam([w1, b1, w2, b2], lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    x = torch.as_tensor(x_all, dtype=torch.float32, device=device)
    yl = torch.as_tensor(labels, dtype=torch.float32, device=device)          # (P, N)
    tr = [torch.as_tensor(f[0], device=device) for f in folds]
    te = [torch.as_tensor(f[1], device=device) for f in folds]
    models_of = [torch.nonzero(f_of == f).squeeze(1) for f in range(F)]
    longest = max(len(t) for t in tr)
    bs = cfg["batch_size"]

    for _ in range(cfg["epochs"]):
        order = torch.empty((M, longest), dtype=torch.long, device=device)
        for f in range(F):  # each model shuffles its own fold's training rows
            idx, rows = models_of[f], tr[f]
            keys = torch.rand((len(idx), len(rows)), generator=gen, device=device)
            perm = rows[keys.argsort(dim=1)]
            if len(rows) < longest:  # top up with the start of its own permutation
                perm = torch.cat([perm, perm[:, : longest - len(rows)]], dim=1)
            order[idx] = perm
        for start in range(0, longest, bs):
            bidx = order[:, start:start + bs]                               # (M, b)
            xb = x[t_of[:, None], bidx]                                     # (M, b, p)
            yb = yl[b_of[:, None], bidx]                                    # (M, b)
            hidden = torch.relu(torch.einsum("mbp,mph->mbh", xb, w1) + b1[:, None, :])
            logits = torch.einsum("mbh,mh->mb", hidden, w2) + b2[:, None]
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                logits, yb, reduction="none").mean(dim=1).sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

    correct = torch.zeros((T, P), dtype=torch.float64, device=device)
    with torch.no_grad():
        for f in range(F):
            idx, rows = models_of[f], te[f]
            xb = x[t_of[idx][:, None], rows[None, :]]                       # (Mf, n_te, p)
            hidden = torch.relu(torch.einsum("mbp,mph->mbh", xb, w1[idx]) + b1[idx][:, None, :])
            logits = torch.einsum("mbh,mh->mb", hidden, w2[idx]) + b2[idx][:, None]
            hit = ((logits >= 0) == (yl[b_of[idx][:, None], rows[None, :]] == 1)).sum(dim=1)
            correct.index_put_((t_of[idx], b_of[idx]), hit.double(), accumulate=True)
    return (correct / N).cpu().numpy()


def run_one(ctx, mask, samples, seed, rate, mech, idx, args, cfg):
    tables = np.stack([ec.apply_rounding(t, mask, ctx.name, ctx.features, "raw") for t in samples])
    rows = ctx.complete_rows & np.isfinite(tables).all(axis=(0, 2))
    p_rows = ctx.z(ctx.gt[rows])
    x_all = np.stack([np.concatenate([p_rows, ctx.z(t[rows])]) for t in tables]).astype(np.float32)
    n = int(rows.sum())
    y = np.concatenate([np.zeros(n), np.ones(n)])
    g = np.concatenate([ctx.subjects[rows], ctx.subjects[rows]])

    s = split_seed(args.base_seed, seed, rate, mech, idx)           # same folds as eval_c2st
    cv = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=s)
    folds = list(cv.split(np.zeros(len(y)), y, g))
    for tr, te in folds:
        if set(g[tr]) & set(g[te]):
            raise RuntimeError("subject leakage between folds")

    _, code = np.unique(g, return_inverse=True)
    rng = np.random.default_rng(s + 7_919)
    flips = rng.random((args.permutations + 1, code.max() + 1)) < 0.5
    flips[0] = False                                                  # observed labels
    labels = np.where(flips[:, code], 1 - y[None, :], y[None, :])     # (B + 1, 2n)

    acc = fit_predict_perm(x_all, labels, folds, cfg, s, args.device)  # (T, B + 1)
    out = []
    for t in range(len(tables)):
        obs, null = acc[t, 0], acc[t, 1:]
        p_perm = float((1 + np.sum(null >= obs)) / (len(null) + 1))
        p_norm = float(norm.sf((obs - 0.5) / np.sqrt(0.25 / len(y))))
        out.append({"draw": t, "n_rows": n, "n_subjects": int(len(np.unique(g))),
                    "accuracy": float(obs), "p_perm": p_perm,
                    "significant_perm": float(p_perm <= args.alpha),
                    "p_normal": p_norm, "significant_normal": float(p_norm < args.alpha),
                    "null_mean": float(null.mean()), "null_sd": float(null.std(ddof=1))})
    return out


def all_tasks(args):
    return [(ds, seed, rate, mech, idx, method)
            for ds in args.datasets for seed in args.seeds for rate in args.rates
            for mech in args.mechanisms for idx in range(args.n_masks) for method in args.methods]


def cache_path(out: Path, task) -> Path:
    ds, seed, rate, mech, idx, method = task
    return out / "cache" / f"seed{seed}" / ds / method / f"rate{rate}" / mech / f"mask{idx}.json"


def signature(files, cfg, args) -> str:
    parts = [CACHE_VERSION, json.dumps(cfg, sort_keys=True), str(args.folds), str(args.base_seed),
             str(args.permutations), str(args.alpha)]
    for f in files:
        st = f.stat()
        parts.append(f"{f.resolve()}:{st.st_size}:{st.st_mtime_ns}")
    return hashlib.sha256("|".join(parts).encode()).hexdigest()


def compute_shard(args, cfg, out: Path) -> None:
    tasks = all_tasks(args)
    if args.shard:
        i, n = (int(v) for v in args.shard.split("/"))
        tasks = [t for k, t in enumerate(tasks) if k % n == i]
    print(f"tasks in this process: {len(tasks)} (device={args.device}, B={args.permutations})",
          flush=True)
    root = Path(args.root)
    contexts: dict[str, ec.DatasetContext] = {}
    done = cached = failed = 0
    t0 = time.time()
    for k, task in enumerate(tasks):
        ds, seed, rate, mech, idx, method = task
        if ds not in contexts:
            contexts[ds] = ec.load_dataset(ds, Path(args.datasets_root))
        ctx = contexts[ds]
        paths = ec.find_imputed(ec.setting_dir(root, seed, ds, method, rate, mech), idx)
        if not paths:
            continue
        mask_file = next((ec.setting_dir(root, seed, ds, m, rate, mech) / f"test_mask_{idx}.csv"
                          for m in [method] + args.methods
                          if (ec.setting_dir(root, seed, ds, m, rate, mech)
                              / f"test_mask_{idx}.csv").is_file()), None)
        sig = signature(list(paths.values()) + ([mask_file] if mask_file else []), cfg, args)
        cpath = cache_path(out, task)
        if cpath.is_file() and not args.force:
            try:
                if json.loads(cpath.read_text()).get("signature") == sig:
                    cached += 1
                    continue
            except json.JSONDecodeError:
                pass
        try:
            mask = ec.load_mask(ctx, root, seed, rate, mech, idx, args.methods, method)
            samples = ec.load_imputed(ctx, paths, mask)
            result = run_one(ctx, mask, samples, seed, rate, mech, idx, args, cfg)
            payload = {"signature": sig, "status": "ok", "result": result}
            done += 1
        except Exception as exc:
            payload = {"signature": sig, "status": "error", "reason": str(exc)}
            print(f"[SKIP] {task}: {exc}", flush=True)
            failed += 1
        cpath.parent.mkdir(parents=True, exist_ok=True)
        tmp = cpath.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload))
        tmp.replace(cpath)
        if (done + failed) % 10 == 0 or args.verbose:
            print(f"  {k + 1}/{len(tasks)}  new={done} cached={cached} failed={failed}  "
                  f"elapsed={time.time() - t0:.0f}s  last={task}", flush=True)
    print(f"finished: new={done} cached={cached} failed={failed} "
          f"elapsed={time.time() - t0:.0f}s", flush=True)


def aggregate_caches(args, out: Path) -> None:
    draws, skipped = [], []
    for task in all_tasks(args):
        ds, seed, rate, mech, idx, method = task
        cpath = cache_path(out, task)
        where = f"seed{seed}/{ds}/{method}/rate{rate}/{mech}/mask{idx}"
        if not cpath.is_file():
            skipped.append({"run": where, "reason": "not computed"})
            continue
        payload = json.loads(cpath.read_text())
        if payload.get("status") != "ok":
            skipped.append({"run": where, "reason": payload.get("reason", "error")})
            continue
        for r in payload["result"]:
            draws.append({"dataset": ds, "method": method, "method_label": ec.method_label(method),
                          "seed": seed, "rate": rate, "mechanism": mech, "mask": idx, **r})
    out.mkdir(parents=True, exist_ok=True)
    per_draw = pd.DataFrame(draws)
    if per_draw.empty:
        pd.DataFrame(skipped).to_csv(out / "c2st_perm_skipped.csv", index=False)
        print("nothing to aggregate", flush=True)
        return
    per_draw.to_csv(out / "c2st_perm_per_draw.csv", index=False)
    keys = ["dataset", "method", "method_label", "rate", "mechanism"]
    # per run (seed x mask): draws averaged (significant_* = share of draws significant)
    per_mask = (per_draw.groupby(keys + ["seed", "mask"])[METRICS + ["n_rows", "n_subjects"]]
                .mean().reset_index())
    per_mask["n_draws"] = per_draw.groupby(keys + ["seed", "mask"]).size().to_numpy()
    per_seed, summary = ec.aggregate(per_mask, keys, METRICS, args.n_masks, len(args.seeds))
    ec.save_tables(out, "c2st_perm", per_mask, per_seed, summary, skipped)
    print(f"[SAVE] {out}/c2st_perm_*.csv  (summary rows={len(summary)}, "
          f"skipped={len(skipped)})", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    ec.add_common_args(p, "c2st_perm")
    p.add_argument("--permutations", type=int, default=199)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--hidden", type=int, default=20)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--base-seed", type=int, default=20170424)   # same as eval_c2st
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--shard", default="", help="i/N: process every N-th task starting at i")
    p.add_argument("--aggregate-only", action="store_true")
    p.add_argument("--force", action="store_true")
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()
    ec.warn_once_setup()

    import torch
    torch.set_num_threads(args.threads)
    cfg = {"hidden": args.hidden, "epochs": args.epochs, "lr": args.lr,
           "batch_size": args.batch_size, "weight_decay": args.weight_decay}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "c2st_perm_config.json").write_text(json.dumps(
        {**cfg, "folds": args.folds, "alpha": args.alpha, "permutations": args.permutations,
         "rounding": "raw", "statistic": "out-of-fold accuracy",
         "null": "participant-level label flips (all rows of a participant together); "
                 "classifiers retrained on fixed subject-grouped folds",
         "p": "(1 + #{acc_perm >= acc_obs}) / (B + 1), one-sided"}, indent=2))
    if not args.aggregate_only:
        compute_shard(args, cfg, out)
    if args.aggregate_only or not args.shard:
        aggregate_caches(args, out)


if __name__ == "__main__":
    main()
