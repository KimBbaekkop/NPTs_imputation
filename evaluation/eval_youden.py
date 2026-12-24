#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Training-set Youden cutoffs for MMSE / MoCA, and the prevalence bias at those cutoffs.

Step 1 (train.csv of each dataset, visits with a valid score, 0-30):
    positive = score < c, for integer c in 1..30;
    sensitivity = share of Dementia visits below c, specificity = share of CN visits at or above c;
    J(c) = sensitivity + specificity - 1.  The Youden cutoff is the c with the largest J
    (ties: the smallest such c, i.e. the most conservative threshold).
    Groups are the same CN / Dementia groups as eval_cohen_d.py (all-cause dementia).
Step 2: prevalence bias at each dataset's Youden cutoff, on the test set, with the same
    definitions as eval_cutoff.py (scopes, rounding, draw_avg / score_mean / single).

Outputs (<out>, default evaluation_results/cutoff_youden):
    youden_j_curve.csv        J, sensitivity, specificity for every dataset, test and cutoff
    youden_cutoffs.csv        the chosen cutoff per dataset and test (+ J at the standard cutoff)
    cutoff_youden_per_mask.csv / _per_seed.csv / _summary.csv / _skipped.csv
    cutoff_youden_ground_truth.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import eval_common as ec
from eval_cohen_d import DX_MAP, dx_groups
from eval_cutoff import METRICS, SCORES, evaluate, ground_truth_table, valid_scores

STANDARD = {"MMSE": 24, "MoCA": 23}


def youden_curve(ds: str, datasets_root: Path) -> pd.DataFrame:
    train = pd.read_csv(datasets_root / ds / "train.csv", low_memory=False).reset_index(drop=True)
    groups = dx_groups(ds, train[ec.DX_COLUMN[ds]], DX_MAP)
    cn, dem = groups["CN"], groups["Dementia"]
    rows = []
    for test_name, col in SCORES[ds].items():
        x = pd.to_numeric(train[col], errors="coerce").to_numpy(dtype=float)
        ok = valid_scores(x)
        a, b = x[ok & cn], x[ok & dem]
        for c in range(1, 31):
            sens = float(np.mean(b < c)) if len(b) else np.nan
            spec = float(np.mean(a >= c)) if len(a) else np.nan
            rows.append({"dataset": ds, "test": test_name, "score_column": col, "cutoff": c,
                         "n_cn": len(a), "n_dementia": len(b), "sensitivity": sens,
                         "specificity": spec, "J": sens + spec - 1})
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    ec.add_common_args(p, "cutoff_youden")
    p.add_argument("--roundings", nargs="+", default=["raw", "rounded"], choices=["raw", "rounded"])
    p.add_argument("--no-round-clip", action="store_true")
    p.add_argument("--cutoffs-only", action="store_true", help="step 1 only")
    args = p.parse_args()
    ec.warn_once_setup()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    root = Path(args.datasets_root)

    curve = pd.concat([youden_curve(ds, root) for ds in args.datasets])
    curve.to_csv(out / "youden_j_curve.csv", index=False)
    best = []
    for (ds, test), g in curve.groupby(["dataset", "test"], sort=False):
        top = g[np.isclose(g.J, g.J.max())]
        std = g[g.cutoff == STANDARD[test]].iloc[0]
        best.append({"dataset": ds, "test": test, "score_column": g.score_column.iloc[0],
                     "youden_cutoff": int(top.cutoff.min()),
                     "tied_cutoffs": " ".join(str(c) for c in top.cutoff),
                     "J": top.J.iloc[0], "sensitivity": top.sensitivity.iloc[0],
                     "specificity": top.specificity.iloc[0],
                     "standard_cutoff": STANDARD[test], "J_standard": std.J,
                     "n_cn_train": int(g.n_cn.iloc[0]), "n_dementia_train": int(g.n_dementia.iloc[0])})
    best = pd.DataFrame(best)
    best.to_csv(out / "youden_cutoffs.csv", index=False)
    print(best.to_string(index=False), flush=True)
    if args.cutoffs_only:
        return

    rows, skipped, gt_rows = [], [], []
    for ds in args.datasets:
        ctx = ec.load_dataset(ds, root)
        b = best[best.dataset == ds]
        cutoffs = {t: [float(c)] for t, c in zip(b.test, b.youden_cutoff)}
        gt_rows.extend(ground_truth_table(ctx, cutoffs))
        for run in ec.iter_runs(ctx, args, skipped):
            for rounding in args.roundings:
                for r in evaluate(run, ctx, cutoffs, rounding, not args.no_round_clip):
                    rows.append({**run.keys, **r})
        print(f"[{ds}] done ({len(rows)} rows so far)", flush=True)

    per_mask = pd.DataFrame(rows)
    keys = ["dataset", "method", "method_label", "test", "score_column", "cutoff",
            "scope", "rounding", "mode", "rate", "mechanism"]
    per_seed, summary = ec.aggregate(per_mask, keys, METRICS, args.n_masks, len(args.seeds))
    ec.save_tables(out, "cutoff_youden", per_mask, per_seed, summary, skipped)
    pd.DataFrame(gt_rows).to_csv(out / "cutoff_youden_ground_truth.csv", index=False)


if __name__ == "__main__":
    main()
