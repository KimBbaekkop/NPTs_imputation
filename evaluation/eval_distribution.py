#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Wasserstein (per feature), sliced Wasserstein (SWD) and correlation error (CPE).

All on the train z-score scale.

  Wasserstein  per feature: 1-D W1 between ground-truth values and imputed
               values of the masked cells; then the mean over features that
               have masked cells.
  SWD          completed table vs ground-truth table (rows with a complete
               ground truth): mean 1-D W1 over random unit projections. The
               same projections are used for every method (fixed seed).
  CPE          || corr(GT) - corr(completed) ||_F / || corr(GT) ||_F on the
               same rows.
Modes for multi-sample methods (DDPM):
  draw_avg    each metric computed per draw, averaged over draws
  score_mean  draws averaged per cell first, metrics computed once
Single-imputation methods: mode "single".
Aggregation: mean over the masks of a seed, then mean +- SD over seeds.

Outputs: distribution_per_mask.csv, distribution_per_seed.csv,
distribution_summary.csv, distribution_skipped.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

import eval_common as ec

METRICS = ["Wasserstein", "SWD", "CPE"]


def projections(p: int, n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    d = rng.normal(size=(n, p))
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def sliced_w1(a: np.ndarray, b: np.ndarray, dirs: np.ndarray) -> float:
    pa, pb = a @ dirs.T, b @ dirs.T
    return float(np.mean([wasserstein_distance(pa[:, k], pb[:, k])
                          for k in range(dirs.shape[0])]))


def corr_error(a: np.ndarray, b: np.ndarray) -> float:
    ca = np.nan_to_num(np.corrcoef(a, rowvar=False))
    cb = np.nan_to_num(np.corrcoef(b, rowvar=False))
    return float(np.linalg.norm(ca - cb) / max(np.linalg.norm(ca), 1e-12))


def evaluate(tables: np.ndarray, mask: np.ndarray, ctx: ec.DatasetContext,
             rounding: str, clip: bool, dirs: np.ndarray) -> dict:
    cells = ec.eval_mask(ctx, mask)
    samples = np.stack([ec.apply_rounding(s, mask, ctx.name, ctx.features,
                                          rounding, clip) for s in tables])
    pz = ctx.z(samples)
    gz = ctx.z(ctx.gt)
    row = {"rounding": rounding, "n_cells": int(cells.sum()),
           "n_rows_complete": int(ctx.complete_rows.sum())}
    if not np.isfinite(pz[:, cells]).all():
        row.update({m: np.nan for m in METRICS})
        return row

    w1 = []
    for s in pz:  # per draw, then averaged
        per_feature = [wasserstein_distance(gz[cells[:, j], j], s[cells[:, j], j])
                       for j in range(len(ctx.features)) if cells[:, j].any()]
        if per_feature:
            w1.append(np.mean(per_feature))
    rows = ctx.complete_rows
    a = gz[rows]
    swd = [sliced_w1(a, s[rows], dirs) for s in pz]
    cpe = [corr_error(a, s[rows]) for s in pz]
    row.update({"Wasserstein": float(np.mean(w1)) if w1 else np.nan,
                "SWD": float(np.mean(swd)), "CPE": float(np.mean(cpe))})
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    ec.add_common_args(p, "distribution")
    p.add_argument("--roundings", nargs="+", default=["raw", "rounded"],
                   choices=["raw", "rounded"])
    p.add_argument("--no-round-clip", action="store_true")
    p.add_argument("--swd-projections", type=int, default=128)
    p.add_argument("--swd-seed", type=int, default=42)
    args = p.parse_args()
    ec.warn_once_setup()

    rows, skipped = [], []
    for ds in args.datasets:
        ctx = ec.load_dataset(ds, Path(args.datasets_root))
        dirs = projections(len(ctx.features), args.swd_projections, args.swd_seed)
        print(f"[{ds}] test rows={ctx.n}, complete GT rows={int(ctx.complete_rows.sum())}",
              flush=True)
        for run in ec.iter_runs(ctx, args, skipped):
            for mode, tables in ec.variants(run.samples).items():
                for rounding in args.roundings:
                    rows.append({**run.keys, "mode": mode,
                                 **evaluate(tables, run.mask, ctx, rounding,
                                            not args.no_round_clip, dirs)})
        print(f"[{ds}] done ({len(rows)} rows so far)", flush=True)

    per_mask = pd.DataFrame(rows)
    keys = ["dataset", "method", "method_label", "mode", "rounding", "rate", "mechanism"]
    per_seed, summary = ec.aggregate(per_mask, keys, METRICS, args.n_masks, len(args.seeds))
    ec.save_tables(Path(args.out), "distribution", per_mask, per_seed, summary, skipped)


if __name__ == "__main__":
    main()
