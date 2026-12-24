#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Cognitive cutoff prevalence bias (MMSE / MoCA) after imputation.

For each score and cutoff c (positive = score < c; defaults MMSE 24,
MoCA 23/24/25/26), on the SAME test rows:
    actual_pct  = % of rows with ground-truth score < c
    imputed_pct = % of rows with completed score < c
                  (observed rows keep the GT score, masked rows use the prediction)
    bias_pp     = imputed_pct - actual_pct       (percentage points)

Only rows whose ground-truth score is in [0, 30] are used.
Scopes:  full_test   all such rows (observed + masked)
         masked_only rows where this score was masked
Rounding: raw (prediction as is) / rounded (masked predictions snapped to the
          clinical unit; clipping to [0, 30] does not change "< c").
Multi-sample methods (DDPM), evaluated two ways:
         draw_avg    % below cutoff for each draw, averaged over draws
         score_mean  draws averaged per cell first (rounding after averaging)
Single-imputation methods: mode "single".
Aggregation: mean over the masks of a seed, then mean +- SD over seeds.

Outputs: cutoff_per_mask.csv, cutoff_per_seed.csv, cutoff_summary.csv,
cutoff_ground_truth.csv, cutoff_skipped.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import eval_common as ec

SCORES = {
    "adni": {"MMSE": "MMSCORE", "MoCA": "MOCA"},
    "naccmmse": {"MMSE": "NACCMMSE"},
    "naccmoca": {"MoCA": "MOCATOTS"},
    "oasis": {"MMSE": "MMSE", "MoCA": "mocatots"},
}
METRICS = ["actual_pct", "imputed_pct", "bias_pp"]


def valid_scores(x: np.ndarray) -> np.ndarray:
    return np.isfinite(x) & (x >= 0) & (x <= 30)


def pct_below(values: np.ndarray, sel: np.ndarray, cutoff: float) -> float:
    n = int(sel.sum())
    return 100.0 * float(np.count_nonzero(values[sel] < cutoff)) / n if n else np.nan


def evaluate(run: ec.Run, ctx: ec.DatasetContext, cutoffs: dict, rounding: str,
             clip: bool) -> list[dict]:
    rows = []
    multi = len(run.samples) > 1
    for test_name, col in SCORES[ctx.name].items():
        j = ctx.features.index(col)
        g = ctx.gt[:, j]
        valid = valid_scores(g)
        masked = run.mask[:, j]
        raw = run.samples[:, :, j]                    # (S, n), completed
        variants = {}
        if multi:
            variants["draw_avg"] = raw
            variants["score_mean"] = raw.mean(axis=0, keepdims=True)
        else:
            variants["single"] = raw
        for mode, vals in variants.items():
            if rounding == "rounded":
                vals = vals.copy()
                for s in range(len(vals)):
                    vals[s, masked] = ec.round_clinical(vals[s, masked], ctx.name, col, clip)
            for scope, sel in (("full_test", valid), ("masked_only", valid & masked)):
                bad = int((~np.isfinite(vals[:, sel & masked])).sum())
                for c in cutoffs[test_name]:
                    actual = pct_below(g, sel, c)
                    imputed = (np.nan if bad else
                               float(np.mean([pct_below(v, sel, c) for v in vals])))
                    rows.append({
                        "test": test_name, "score_column": col, "cutoff": c,
                        "scope": scope, "rounding": rounding, "mode": mode,
                        "n_rows": int(sel.sum()), "n_masked": int((sel & masked).sum()),
                        "n_missing_predictions": bad,
                        "actual_pct": actual, "imputed_pct": imputed,
                        "bias_pp": imputed - actual,
                    })
    return rows


def ground_truth_table(ctx: ec.DatasetContext, cutoffs: dict) -> list[dict]:
    rows = []
    for test_name, col in SCORES[ctx.name].items():
        g = ctx.gt[:, ctx.features.index(col)]
        valid = valid_scores(g)
        for c in cutoffs[test_name]:
            rows.append({"dataset": ctx.name, "test": test_name, "score_column": col,
                         "cutoff": c, "n_test_rows": ctx.n, "n_valid": int(valid.sum()),
                         "n_below": int(np.count_nonzero(valid & (g < c))),
                         "actual_pct": pct_below(g, valid, c)})
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    ec.add_common_args(p, "cutoff")
    p.add_argument("--mmse-cutoffs", nargs="+", type=float, default=[24])
    p.add_argument("--moca-cutoffs", nargs="+", type=float, default=[23, 24, 25, 26])
    p.add_argument("--roundings", nargs="+", default=["raw", "rounded"],
                   choices=["raw", "rounded"])
    p.add_argument("--no-round-clip", action="store_true")
    args = p.parse_args()
    ec.warn_once_setup()
    cutoffs = {"MMSE": args.mmse_cutoffs, "MoCA": args.moca_cutoffs}

    rows, skipped, gt_rows = [], [], []
    for ds in args.datasets:
        ctx = ec.load_dataset(ds, Path(args.datasets_root))
        missing = [c for c in SCORES[ds].values() if c not in ctx.features]
        if missing:
            raise KeyError(f"{ds}: cutoff scores not among features: {missing}")
        gt_rows.extend(ground_truth_table(ctx, cutoffs))
        print(f"[{ds}] scores={SCORES[ds]}", flush=True)
        for run in ec.iter_runs(ctx, args, skipped):
            for rounding in args.roundings:
                for r in evaluate(run, ctx, cutoffs, rounding, not args.no_round_clip):
                    rows.append({**run.keys, **r})
        print(f"[{ds}] done ({len(rows)} rows so far)", flush=True)

    per_mask = pd.DataFrame(rows)
    keys = ["dataset", "method", "method_label", "test", "score_column", "cutoff",
            "scope", "rounding", "mode", "rate", "mechanism"]
    per_seed, summary = ec.aggregate(per_mask, keys, METRICS, args.n_masks, len(args.seeds))
    out = Path(args.out)
    ec.save_tables(out, "cutoff", per_mask, per_seed, summary, skipped)
    pd.DataFrame(gt_rows).to_csv(out / "cutoff_ground_truth.csv", index=False)


if __name__ == "__main__":
    main()
