#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""MSE, MAE and CRPS on masked cells (train z-score scale).

Per mask:
  MSE / MAE  mean over masked cells (with ground truth).
  CRPS       energy form with the S draws of the mask:
               mean_s |x_s - y|  -  1/(2 S^2) sum_{s,t} |x_s - x_t|
             With one imputation CRPS equals MAE.
Modes for multi-sample methods (DDPM):
  draw_avg    MSE / MAE of each draw, averaged over draws; CRPS uses all draws
              (the ensemble CRPS)
  score_mean  draws averaged per cell, then MSE / MAE / CRPS of that single
              imputation (CRPS = MAE)
Single-imputation methods: mode "single".
Aggregation: mean over the masks of a seed, then mean +- SD over seeds.

Outputs (in --out): pointwise_per_mask.csv, pointwise_per_seed.csv,
pointwise_summary.csv, pointwise_skipped.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import eval_common as ec

METRICS = ["MSE", "MAE", "CRPS"]


def crps_ensemble(pred: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """pred (S, k), truth (k,) -> CRPS per cell (k,)."""
    s = pred.shape[0]
    first = np.abs(pred - truth[None]).mean(axis=0)
    spread = np.abs(pred[:, None, :] - pred[None, :, :]).sum(axis=(0, 1)) / (2 * s * s)
    return first - spread


def evaluate(tables: np.ndarray, mask: np.ndarray, ctx: ec.DatasetContext,
             rounding: str, clip: bool) -> dict:
    cells = ec.eval_mask(ctx, mask)
    samples = np.stack([ec.apply_rounding(s, mask, ctx.name, ctx.features,
                                          rounding, clip) for s in tables])
    pz = ctx.z(samples)[:, cells]          # (S, k)
    gz = ctx.z(ctx.gt)[cells]              # (k,)
    row = {"rounding": rounding, "n_cells": int(cells.sum())}
    if not np.isfinite(pz).all() or cells.sum() == 0:
        row.update({m: np.nan for m in METRICS})
        row["n_missing_predictions"] = int((~np.isfinite(pz)).sum())
        return row
    err = pz - gz[None]
    row.update({
        "MSE": float(np.mean(err ** 2)),
        "MAE": float(np.mean(np.abs(err))),
        "CRPS": float(np.mean(crps_ensemble(pz, gz))),
        "n_missing_predictions": 0,
    })
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    ec.add_common_args(p, "pointwise")
    p.add_argument("--roundings", nargs="+", default=["raw", "rounded"],
                   choices=["raw", "rounded"])
    p.add_argument("--no-round-clip", action="store_true",
                   help="'rounded': snap to the score unit without clipping to the range")
    args = p.parse_args()
    ec.warn_once_setup()

    rows, skipped = [], []
    for ds in args.datasets:
        ctx = ec.load_dataset(ds, Path(args.datasets_root))
        print(f"[{ds}] test rows={ctx.n}, features={len(ctx.features)}", flush=True)
        for run in ec.iter_runs(ctx, args, skipped):
            for mode, tables in ec.variants(run.samples).items():
                for rounding in args.roundings:
                    rows.append({**run.keys, "mode": mode,
                                 **evaluate(tables, run.mask, ctx, rounding,
                                            not args.no_round_clip)})
        print(f"[{ds}] done ({len(rows)} rows so far)", flush=True)

    per_mask = pd.DataFrame(rows)
    keys = ["dataset", "method", "method_label", "mode", "rounding", "rate", "mechanism"]
    per_seed, summary = ec.aggregate(per_mask, keys, METRICS, args.n_masks, len(args.seeds))
    ec.save_tables(Path(args.out), "pointwise", per_mask, per_seed, summary, skipped)


if __name__ == "__main__":
    main()
