#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Classifier two-sample test (C2ST) with the classifier of Lopez-Paz & Oquab (ICLR 2017).

Original paper (C2ST-NN): one hidden layer of 20 ReLU units, Adam, 100 epochs;
statistic = held-out classification accuracy; null N(1/2, 1/(4 n)), one-sided,
alpha = 0.05. Not stated in the paper, set here: Adam lr 1e-3 (Adam's default
in PyTorch/Keras/sklearn), batch 128, no weight decay (all configurable).

Evaluation scheme (instead of the paper's single split): subject-grouped,
label-stratified 5-fold cross-validation. Every row is predicted once out of
fold; accuracy, AUC and the p-value use all out-of-fold predictions. Rows of
one subject (all visits, GT and imputed copy) are always in the same fold, so
a visit and its imputed copy are never split between train and test. Folds
depend only on (seed, rate, mechanism, mask): every method is tested on the
same folds.

Per mask: P = ground-truth test rows (complete rows), Q = the same rows after
imputation (observed = GT, masked = prediction), train z-score scale.
Modes: single (one imputation), draw_avg (C2ST of every draw, averaged),
score_mean (C2ST of the draw-mean table).

Because repeated visits are correlated, the binomial p-value is approximate
(somewhat anti-conservative); compare accuracies across methods.

All models of one mask (draws x folds, up to 30) are trained together as one
batched network on the GPU. Each model draws its own mini-batches; folds whose
training part is shorter than the longest one are topped up by re-using a few
rows of their own epoch permutation, so all models take the same number of
steps per epoch.

Several GPUs (each task writes a cache file; reruns resume):
    python evaluation/eval_c2st.py --shard 0/4 --device cuda:0 &   ... (one per GPU)
    wait; python evaluation/eval_c2st.py --aggregate-only

Outputs: c2st_per_mask.csv, c2st_per_seed.csv, c2st_summary.csv,
c2st_skipped.csv, c2st_config.json, cache/
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

import eval_common as ec

METRICS = ["C2ST_accuracy", "C2ST_auc", "C2ST_p_value", "C2ST_significant"]
MECH_INDEX = {"MCAR": 0, "MAR": 1, "MNAR": 2}
CACHE_VERSION = "kfold-v2"


# -----------------------------------------------------------------------------
# Classifiers: models[m] uses table t_of[m], fold f_of[m]
# -----------------------------------------------------------------------------


def fit_predict_torch(x_all, y, folds, cfg, seed, device):
    """x_all (T, N, p); returns oof probabilities (T, N)."""
    import torch

    T, N, p = x_all.shape
    F, h = len(folds), cfg["hidden"]
    M = T * F
    t_of = torch.arange(M, device=device) // F
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    def uniform(shape, fan_in):  # torch.nn.Linear default initialisation
        bound = 1.0 / math.sqrt(fan_in)
        return ((torch.rand(shape, generator=gen, device=device) * 2 - 1) * bound).requires_grad_()

    w1, b1 = uniform((M, p, h), p), uniform((M, h), p)
    w2, b2 = uniform((M, h), h), uniform((M,), h)
    params = [w1, b1, w2, b2]
    opt = torch.optim.Adam(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    x = torch.as_tensor(x_all, dtype=torch.float32, device=device)
    yt = torch.as_tensor(y, dtype=torch.float32, device=device)
    tr = [torch.as_tensor(f[0], device=device) for f in folds]
    longest = max(len(t) for t in tr)
    bs = cfg["batch_size"]

    def forward(xb):  # xb (M, b, p)
        hidden = torch.relu(torch.einsum("mbp,mph->mbh", xb, w1) + b1[:, None, :])
        return torch.einsum("mbh,mh->mb", hidden, w2) + b2[:, None]

    for _ in range(cfg["epochs"]):
        order = []
        for m in range(M):
            idx = tr[m % F]
            perm = idx[torch.randperm(len(idx), generator=gen, device=device)]
            if len(perm) < longest:
                perm = torch.cat([perm, perm[: longest - len(perm)]])
            order.append(perm)
        order = torch.stack(order)                              # (M, longest)
        for start in range(0, longest, bs):
            bidx = order[:, start:start + bs]                   # (M, b)
            xb = x[t_of[:, None], bidx]                         # (M, b, p)
            logits = forward(xb)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                logits, yt[bidx], reduction="none").mean(dim=1).sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

    oof = np.full((T, N), np.nan)
    with torch.no_grad():
        for m in range(M):
            t, f = m // F, m % F
            te = torch.as_tensor(folds[f][1], device=device)
            xb = x[t, te]
            hidden = torch.relu(xb @ w1[m] + b1[m])
            prob = torch.sigmoid(hidden @ w2[m] + b2[m])
            oof[t, folds[f][1]] = prob.cpu().numpy()
    return oof


def fit_predict_sklearn(x_all, y, folds, cfg, seed, device=None):
    from sklearn.neural_network import MLPClassifier

    T, N, _ = x_all.shape
    oof = np.full((T, N), np.nan)
    for t in range(T):
        for f, (tr, te) in enumerate(folds):
            model = MLPClassifier(
                hidden_layer_sizes=(cfg["hidden"],), activation="relu", solver="adam",
                learning_rate_init=cfg["lr"], alpha=cfg["weight_decay"],
                batch_size=cfg["batch_size"], max_iter=cfg["epochs"], shuffle=True,
                early_stopping=False, n_iter_no_change=cfg["epochs"] + 1, tol=0.0,
                random_state=seed + 31 * t + f,
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model.fit(x_all[t, tr], y[tr])
            oof[t, te] = model.predict_proba(x_all[t, te])[:, 1]
    return oof


# -----------------------------------------------------------------------------
# One mask x method x rounding
# -----------------------------------------------------------------------------


def split_seed(base: int, seed: int, rate: int, mech: str, idx: int) -> int:
    return base + seed * 100_000 + rate * 1_000 + MECH_INDEX.get(mech, 9) * 100 + idx


def stats(prob: np.ndarray, y: np.ndarray, alpha: float) -> dict:
    acc = float(np.mean((prob >= 0.5) == (y == 1)))
    p_value = float(norm.sf((acc - 0.5) / np.sqrt(0.25 / len(y))))
    return {"C2ST_accuracy": acc, "C2ST_auc": float(roc_auc_score(y, prob)),
            "C2ST_p_value": p_value, "C2ST_significant": float(p_value < alpha)}


def run_one(ctx, mask, samples, seed, rate, mech, idx, rounding, args, cfg):
    modes = ec.variants(samples)
    names, tables = [], []
    for mode, group in modes.items():
        for t in group:
            names.append(mode)
            tables.append(ec.apply_rounding(t, mask, ctx.name, ctx.features, rounding,
                                            not args.no_round_clip))
    tables = np.stack(tables)                                   # (T, n, p)
    rows = ctx.complete_rows & np.isfinite(tables).all(axis=(0, 2))
    p_rows = ctx.z(ctx.gt[rows])
    x_all = np.stack([np.concatenate([p_rows, ctx.z(t[rows])]) for t in tables]).astype(np.float32)
    y = np.concatenate([np.zeros(rows.sum()), np.ones(rows.sum())])
    g = np.concatenate([ctx.subjects[rows], ctx.subjects[rows]])

    s = split_seed(args.base_seed, seed, rate, mech, idx)
    cv = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=s)
    folds = list(cv.split(np.zeros(len(y)), y, g))
    for tr, te in folds:
        if set(g[tr]) & set(g[te]):
            raise RuntimeError("subject leakage between folds")

    trainer = fit_predict_torch if args.backend == "torch" else fit_predict_sklearn
    oof = trainer(x_all, y, folds, cfg, s, args.device)
    if not np.isfinite(oof).all():
        raise RuntimeError("missing out-of-fold predictions")

    base = {"rounding": rounding, "n_rows": int(rows.sum()),
            "n_subjects": int(len(np.unique(g))), "n_folds": args.folds}
    out = []
    for mode in modes:
        per_table = [stats(oof[t], y, args.alpha) for t, name in enumerate(names) if name == mode]
        avg = {k: float(np.mean([r[k] for r in per_table])) for k in METRICS}
        out.append({**base, "mode": mode, "n_draws": len(per_table), **avg})
    return out


# -----------------------------------------------------------------------------
# Task bookkeeping
# -----------------------------------------------------------------------------


def all_tasks(args):
    return [(ds, seed, rate, mech, idx, method, rounding)
            for ds in args.datasets for seed in args.seeds for rate in args.rates
            for mech in args.mechanisms for idx in range(args.n_masks)
            for method in args.methods for rounding in args.roundings]


def cache_path(out: Path, task) -> Path:
    ds, seed, rate, mech, idx, method, rounding = task
    return (out / "cache" / f"seed{seed}" / ds / method / f"rate{rate}" / mech
            / f"mask{idx}_{rounding}.json")


def signature(files, cfg, args) -> str:
    parts = [CACHE_VERSION, json.dumps(cfg, sort_keys=True), str(args.folds),
             str(args.base_seed), str(args.no_round_clip)]
    for f in files:
        st = f.stat()
        parts.append(f"{f.resolve()}:{st.st_size}:{st.st_mtime_ns}")
    return hashlib.sha256("|".join(parts).encode()).hexdigest()


def compute_shard(args, cfg, out: Path) -> None:
    tasks = all_tasks(args)
    if args.shard:
        i, n = (int(v) for v in args.shard.split("/"))
        tasks = [t for k, t in enumerate(tasks) if k % n == i]
    print(f"tasks in this process: {len(tasks)} (backend={args.backend}, "
          f"device={args.device})", flush=True)
    root = Path(args.root)
    contexts: dict[str, ec.DatasetContext] = {}
    done = cached = failed = 0
    for k, task in enumerate(tasks):
        ds, seed, rate, mech, idx, method, rounding = task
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
            result = run_one(ctx, mask, samples, seed, rate, mech, idx, rounding, args, cfg)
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
        if (done + failed) % 20 == 0:
            print(f"  {k + 1}/{len(tasks)}  new={done} cached={cached} failed={failed}",
                  flush=True)
    print(f"finished: new={done} cached={cached} failed={failed}", flush=True)


def aggregate_caches(args, out: Path) -> None:
    rows, skipped = [], []
    for task in all_tasks(args):
        ds, seed, rate, mech, idx, method, rounding = task
        cpath = cache_path(out, task)
        where = f"seed{seed}/{ds}/{method}/rate{rate}/{mech}/mask{idx}/{rounding}"
        has_file = bool(ec.find_imputed(ec.setting_dir(Path(args.root), seed, ds, method,
                                                       rate, mech), idx))
        if not cpath.is_file():
            skipped.append({"run": where,
                            "reason": "not computed yet" if has_file else "no imputed file"})
            continue
        payload = json.loads(cpath.read_text())
        if payload.get("status") != "ok":
            skipped.append({"run": where, "reason": payload.get("reason", "error")})
            continue
        for r in payload["result"]:
            rows.append({"dataset": ds, "method": method,
                         "method_label": ec.method_label(method), "seed": seed,
                         "rate": rate, "mechanism": mech, "mask": idx, **r})
    per_mask = pd.DataFrame(rows)
    keys = ["dataset", "method", "method_label", "mode", "rounding", "rate", "mechanism"]
    per_seed, summary = ec.aggregate(per_mask, keys, METRICS, args.n_masks, len(args.seeds))
    ec.save_tables(out, "c2st", per_mask, per_seed, summary, skipped)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    ec.add_common_args(p, "c2st")
    p.add_argument("--roundings", nargs="+", default=["raw", "rounded"], choices=["raw", "rounded"])
    p.add_argument("--no-round-clip", action="store_true")
    p.add_argument("--backend", choices=["auto", "torch", "sklearn"], default="auto")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--hidden", type=int, default=20)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--base-seed", type=int, default=20170424)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--shard", default="", help="i/N: process every N-th task starting at i")
    p.add_argument("--aggregate-only", action="store_true")
    p.add_argument("--force", action="store_true", help="recompute even if cached")
    args = p.parse_args()
    ec.warn_once_setup()

    if args.backend == "auto":
        try:
            import torch  # noqa: F401
            args.backend = "torch"
        except ImportError:
            args.backend = "sklearn"
    if args.backend == "torch":
        import torch
        torch.set_num_threads(args.threads)
        if args.device.startswith("cuda") and not torch.cuda.is_available():
            print("[WARN] CUDA not available; using CPU", flush=True)
            args.device = "cpu"

    cfg = {"hidden": args.hidden, "epochs": args.epochs, "lr": args.lr,
           "batch_size": args.batch_size, "weight_decay": args.weight_decay}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "c2st_config.json").write_text(json.dumps(
        {**cfg, "folds": args.folds, "alpha": args.alpha,
         "cv": "StratifiedGroupKFold by subject, out-of-fold predictions",
         "statistic": "out-of-fold accuracy",
         "null": "N(1/2, 1/(4 n)), one-sided"}, indent=2))

    if not args.aggregate_only:
        compute_shard(args, cfg, out)
    if args.aggregate_only or not args.shard:
        aggregate_caches(args, out)


if __name__ == "__main__":
    main()