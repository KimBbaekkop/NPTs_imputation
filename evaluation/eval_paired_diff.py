#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Paired differences between imputation methods with crossed-bootstrap 95% intervals.

For every metric and setting (dataset x rate x mechanism), on raw values with the
DDPM / MICE draw average (same values as Table 1 / Figure 2):
  best_vs_runner_up   the method with the lowest 30-run mean vs the second lowest
  ddpm_vs_best_other  the DDPM vs the best of the other six methods
diff = metric(A) - metric(B) for each run (seed x mask), A = first-named method.
Lower is better for every metric, so diff < 0 means A is better.

Interval: the runs form a crossed seed x mask design (the same ten test masks are
used with every seed and method), so the mean difference is bootstrapped by
resampling seeds and masks independently with replacement and keeping every
resampled seed x mask combination (pigeonhole bootstrap; Owen 2007). With only
three seeds the seed part is coarse; the interval describes run-to-run
variability of the difference, not a test.

Output: evaluation_results/method_comparisons/paired_differences.csv,
paired_differences_summary.csv
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

RES = Path("evaluation_results")
OUT = RES / "method_comparisons"
DSN = {"adni": "ADNI", "naccmmse": "NACC-MMSE", "naccmoca": "NACC-MoCA", "oasis": "OASIS-3"}
LABEL = {"ddpm": "DDPM", "remasker": "ReMasker", "missforest": "MissForest", "mice": "MICE",
         "knn": "kNN", "mean": "Mean", "median": "Median"}
SETTINGS = [(d, r, m) for d in DSN for r in (25, 50, 75) for m in ("MCAR", "MAR", "MNAR")]
METRICS = [("MSE", "pointwise"), ("MAE", "pointwise"), ("CRPS", "pointwise"),
           ("Wasserstein", "distribution"), ("SWD", "distribution"), ("CPE", "distribution"),
           ("C2ST_accuracy", "c2st")]
MNAME = {"MSE": "MSE", "MAE": "MAE", "CRPS": "CRPS", "Wasserstein": "Feature-wise W1",
         "SWD": "SWD", "CPE": "CPE", "C2ST_accuracy": "C2ST accuracy"}
N_BOOT = 4000
SEED = 20261217


def main_values(rounding="raw") -> pd.DataFrame:
    """One row per dataset, setting, method (DDPM/MICE: draw average) with every metric."""
    frames = []
    for metric, src in METRICS:
        s = pd.read_csv(RES / f"{src}/{src}_summary.csv")
        s = s[(s.rounding == rounding) & s["mode"].isin(["single", "draw_avg"])]
        frames.append(s[["dataset", "method", "rate", "mechanism", metric, f"{metric}_sd",
                         f"{metric}_sd_seed", f"{metric}_sd_mask"]]
                      .set_index(["dataset", "method", "rate", "mechanism"]))
    return pd.concat(frames, axis=1).reset_index()


def per_mask_values() -> pd.DataFrame:
    """One row per dataset, setting, method, seed and mask (DDPM/MICE: draw average)."""
    frames = []
    for src, cols in (("pointwise", ["MSE", "MAE", "CRPS"]),
                      ("distribution", ["Wasserstein", "SWD", "CPE"]), ("c2st", ["C2ST_accuracy"])):
        p = pd.read_csv(RES / f"{src}/{src}_per_mask.csv")
        p = p[(p.rounding == "raw") & p["mode"].isin(["single", "draw_avg"])]
        frames.append(p.groupby(["dataset", "method", "rate", "mechanism", "seed", "mask"])[cols].mean())
    return pd.concat(frames, axis=1).reset_index()


def crossed_boot(diff: pd.DataFrame, rng) -> np.ndarray:
    """diff: seed x mask matrix -> bootstrap means of the pigeonhole bootstrap."""
    m = diff.to_numpy()
    S, K = m.shape
    si = rng.integers(0, S, size=(N_BOOT, S))
    ki = rng.integers(0, K, size=(N_BOOT, K))
    return np.array([m[np.ix_(si[b], ki[b])].mean() for b in range(N_BOOT)])


def main():
    pm = per_mask_values()
    v = main_values()
    rng = np.random.default_rng(SEED)
    rows = []
    for metric, _ in METRICS:
        for dname, rate, mech in SETTINGS:
            s = v[(v.dataset == dname) & (v.rate == rate) & (v.mechanism == mech)].sort_values(metric)
            best, second = s.method.iloc[0], s.method.iloc[1]
            other = s[s.method != "ddpm"].method.iloc[0]
            p = pm[(pm.dataset == dname) & (pm.rate == rate) & (pm.mechanism == mech)]
            mat = p.pivot_table(index=["seed", "mask"], columns="method", values=metric)
            for comp, a, b in (("best_vs_runner_up", best, second),
                               ("ddpm_vs_best_other", "ddpm", other)):
                d = (mat[a] - mat[b]).unstack("mask")                      # seed x mask
                if d.isna().any().any():
                    raise RuntimeError(f"missing runs: {metric} {dname} {rate} {mech} {a}-{b}")
                boot = crossed_boot(d, rng)
                mean_b = float(mat[b].mean())
                lo, hi = np.percentile(boot, [2.5, 97.5])
                rows.append({
                    "metric": MNAME[metric], "dataset": DSN[dname], "rate": rate,
                    "mechanism": mech, "comparison": comp, "method_a": LABEL[a],
                    "method_b": LABEL[b], "mean_a": float(mat[a].mean()), "mean_b": mean_b,
                    "diff": float(d.values.mean()), "ci_low": lo, "ci_high": hi,
                    "rel_diff_pct": 100 * float(d.values.mean()) / mean_b if mean_b else np.nan,
                    "rel_ci_low_pct": 100 * lo / mean_b if mean_b else np.nan,
                    "rel_ci_high_pct": 100 * hi / mean_b if mean_b else np.nan,
                    "a_wins_of_30": int((d.values < 0).sum()), "n_runs": int(d.size),
                    "clear_26of30": bool((d.values < 0).sum() >= 26),
                    "ci_excludes_0": bool(hi < 0 or lo > 0)})
    r = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    r.to_csv(OUT / "paired_differences.csv", index=False)
    summ = (r.groupby(["comparison", "metric"], sort=False)
            .apply(lambda g: pd.Series({
                "settings": len(g),
                "ci_excludes_0": int(g.ci_excludes_0.sum()),
                "clear_26of30": int(g.clear_26of30.sum()),
                "clear_and_ci_excl0": int((g.clear_26of30 & g.ci_excludes_0).sum()),
                "clear_but_ci_incl0": int((g.clear_26of30 & ~g.ci_excludes_0).sum()),
                "not_clear_but_ci_excl0": int((~g.clear_26of30 & g.ci_excludes_0).sum())}))
            .reset_index())
    summ.to_csv(OUT / "paired_differences_summary.csv", index=False)
    print(summ.to_string(index=False))


if __name__ == "__main__":
    main()
