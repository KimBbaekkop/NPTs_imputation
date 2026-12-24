#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Rubin / naive 95% CIs of Cohen's d with a participant-level (cluster) bootstrap
variance in place of the large-sample formula (raw values).

Same groups, pairs and d as eval_cohen_d.py / eval_cohen_d_extra.py. The only
change is the within-imputation variance U of each completed table:

    U_formula = (nA + nB)/(nA nB) + d^2 / (2 (nA + nB))      (visits independent)
    U_boot    = variance of d over B participant-level bootstrap resamples of the
                same completed table (participants drawn with replacement, all
                of a participant's visits kept together)

The bootstrap resamples participants of the test set; the same B resamples
(fixed seed per dataset) are used for every table of that dataset.

Rubin (DDPM / MICE, 5 draws): T = mean(U) + (1 + 1/m) B_between,
df = (m - 1)(1 + 1/r)^2, r = (1 + 1/m) B_between / mean(U); CI = d_bar +- t * sqrt(T).
Naive (single tables, and the DDPM / MICE score mean): CI = d +- 1.96 sqrt(U).
covered = d_ref inside the CI. Both variances are reported ("variance" column).

Output: <out>/cohen_d_cluster_<dataset>.csv.gz, then a summary:
cluster_ci_coverage.csv (cohort x method x mode x variance x rate),
cluster_ci_coverage_by_dataset.csv, cluster_design_effect.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse, stats

import eval_common as ec
from eval_cohen_d import DX_MAP, PAIRS, dx_groups, family

Z = stats.norm.ppf(0.975)


class GroupStats:
    """Cohen's d of one table for the original sample and every bootstrap resample."""

    def __init__(self, ctx, groups, pairs, n_boot, seed):
        _, code = np.unique(ctx.subjects, return_inverse=True)
        G, n = code.max() + 1, len(code)
        self.P = sparse.csr_matrix((np.ones(n), (code, np.arange(n))), shape=(G, n))
        rng = np.random.default_rng(seed)
        # multinomial weights: how often each participant is drawn (row 0 = original)
        draws = rng.integers(0, G, size=(n_boot, G))
        W = np.zeros((n_boot + 1, G))
        W[0] = 1.0
        for b in range(n_boot):
            W[b + 1] = np.bincount(draws[b], minlength=G)
        self.W = W
        self.groups, self.pairs = groups, pairs
        self.valid = np.isfinite(ctx.gt)
        self.n = {k: self.W @ (self.P @ (self.valid & sel[:, None]).astype(float))
                  for k, sel in groups.items()}                          # (B+1, F)

    def d(self, x: np.ndarray) -> dict:
        """x (n, F) completed values -> {(a, b): d (B+1, F)}."""
        xv = np.where(self.valid, x, 0.0)
        mean, var = {}, {}
        for k, sel in self.groups.items():
            m = (self.valid & sel[:, None]).astype(float)
            s1 = self.W @ (self.P @ (xv * m))
            s2 = self.W @ (self.P @ (xv ** 2 * m))
            nk = self.n[k]
            with np.errstate(invalid="ignore", divide="ignore"):
                mean[k] = s1 / nk
                var[k] = (s2 - nk * mean[k] ** 2) / (nk - 1)
        out = {}
        for a, b in self.pairs:
            na, nb = self.n[a], self.n[b]
            with np.errstate(invalid="ignore", divide="ignore"):
                sp = np.sqrt(((na - 1) * var[a] + (nb - 1) * var[b]) / (na + nb - 2))
                out[a, b] = (mean[b] - mean[a]) / sp
        return out


def var_formula(d, na, nb):
    return (na + nb) / (na * nb) + d ** 2 / (2 * (na + nb))


def rubin(ds, us):
    m = len(ds)
    q, w, b = ds.mean(), us.mean(), ds.var(ddof=1)
    t = w + (1 + 1 / m) * b
    r = (1 + 1 / m) * b / w if w > 0 else np.inf
    df = (m - 1) * (1 + 1 / r) ** 2 if r > 0 else np.inf
    half = stats.t.ppf(0.975, df) * np.sqrt(t)
    return q, np.sqrt(t), q - half, q + half, df


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    ec.add_common_args(p, "cohen_d_cluster")
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--boot-seed", type=int, default=20261217)
    p.add_argument("--summarize-only", action="store_true")
    args = p.parse_args()
    ec.warn_once_setup()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if not args.summarize_only:
        for di, ds in enumerate(args.datasets):
            run_dataset(ds, args, out, args.boot_seed + di)
    summarize(out)


def run_dataset(ds, args, out, seed):
    ctx = ec.load_dataset(ds, Path(args.datasets_root))
    groups = dx_groups(ds, ctx.dx, DX_MAP)
    pairs = [(a, b) for a, b in PAIRS[family(ds)] if groups[a].sum() >= 2 and groups[b].sum() >= 2]
    gs = GroupStats(ctx, groups, pairs, args.n_boot, seed)
    ref = gs.d(ctx.gt)
    nA = {pr: gs.n[pr[0]][0] for pr in pairs}
    nB = {pr: gs.n[pr[1]][0] for pr in pairs}
    d_ref = {pr: ref[pr][0] for pr in pairs}
    deff = {pr: ref[pr][1:].var(axis=0, ddof=1) / var_formula(d_ref[pr], nA[pr], nB[pr])
            for pr in pairs}                       # design effect on the reference table
    rows, skipped = [], []
    for run in ec.iter_runs(ctx, args, skipped):
        tables = run.samples
        multi = len(tables) > 1
        per = [gs.d(t) for t in tables]
        sm = gs.d(tables.mean(axis=0)) if multi else None
        key = {"dataset": ds, "seed": run.seed, "rate": run.rate, "mechanism": run.mechanism,
               "mask": run.mask_index, "method": run.method}
        for pr in pairs:
            for j, f in enumerate(ctx.features):
                na, nb, dr = nA[pr][j], nB[pr][j], d_ref[pr][j]
                base = {**key, "feature": f, "pair": f"{pr[0]}-{pr[1]}", "n_a": na, "n_b": nb,
                        "d_ref": dr, "deff_ref": deff[pr][j]}
                ds_ = np.array([x[pr][0, j] for x in per])
                ub = np.array([x[pr][1:, j].var(ddof=1) for x in per])
                uf = var_formula(ds_, na, nb)
                singles = []
                if multi:
                    for vname, us in (("formula", uf), ("cluster", ub)):
                        q, se, lo, hi, df = rubin(ds_, us)
                        rows.append({**base, "mode": "rubin", "variance": vname, "d": q, "se": se,
                                     "lo": lo, "hi": hi, "df": df, "covered": lo <= dr <= hi})
                    d1 = sm[pr][0, j]
                    singles.append(("score_mean_naive", d1, var_formula(d1, na, nb),
                                    sm[pr][1:, j].var(ddof=1)))
                else:
                    singles.append(("single_naive", ds_[0], uf[0], ub[0]))
                for mode, d1, u_f, u_b in singles:
                    for vname, u in (("formula", u_f), ("cluster", u_b)):
                        se = np.sqrt(u)
                        rows.append({**base, "mode": mode, "variance": vname, "d": d1, "se": se,
                                     "lo": d1 - Z * se, "hi": d1 + Z * se, "df": np.inf,
                                     "covered": d1 - Z * se <= dr <= d1 + Z * se})
    pd.DataFrame(rows).to_csv(out / f"cohen_d_cluster_{ds}.csv.gz", index=False,
                              compression="gzip")
    pd.DataFrame(skipped).to_csv(out / f"cohen_d_cluster_skipped_{ds}.csv", index=False)
    print(f"[{ds}] done: {len(rows)} rows, {len(skipped)} skipped runs", flush=True)


def summarize(out: Path):
    files = sorted(out.glob("cohen_d_cluster_*.csv.gz"))
    if not files:
        return
    r = pd.concat([pd.read_csv(f) for f in files])
    r = r[np.isfinite(r.d_ref) & np.isfinite(r.lo)]
    r["cohort"] = np.where(r.dataset == "oasis", "OASIS-3", "ADNI+NACC")
    keys = ["method", "mode", "variance", "rate"]
    (r.groupby(["cohort"] + keys).agg(coverage=("covered", "mean"), se_median=("se", "median"),
                                      n=("covered", "size")).reset_index()
     .to_csv(out / "cluster_ci_coverage.csv", index=False))
    by_ds = r.groupby(["dataset"] + keys)["covered"].mean().rename("coverage").reset_index()
    by_ds.to_csv(out / "cluster_ci_coverage_by_dataset.csv", index=False)
    # every dataset weighted equally (mean of the per-dataset coverages)
    eq = []
    for label, sets in (("ADNI+NACC", ["adni", "naccmmse", "naccmoca"]),
                        ("all four", ["adni", "naccmmse", "naccmoca", "oasis"])):
        sub = by_ds[by_ds.dataset.isin(sets)]
        g = sub.groupby(keys)["coverage"].agg(coverage="mean", n_datasets="size").reset_index()
        eq.append(g.assign(datasets=label))
    pd.concat(eq).to_csv(out / "cluster_ci_coverage_equal_weight.csv", index=False)
    # wide table: one row per method/mode/variance, columns rate x dataset (+ equal-weight means)
    wide = by_ds.assign(col=by_ds.rate.astype(str) + "%_" + by_ds.dataset)
    w = wide.pivot_table(index=["method", "mode", "variance"], columns="col", values="coverage")
    for e in eq:
        lab = e.datasets.iloc[0]
        ew = e.assign(col=e.rate.astype(str) + "%_equal_" + lab.replace(" ", "_"))
        w = w.join(ew.pivot_table(index=["method", "mode", "variance"], columns="col",
                                  values="coverage"))
    order = [f"{rt}%_{c}" for rt in (25, 50, 75)
             for c in ("adni", "naccmmse", "naccmoca", "oasis", "equal_ADNI+NACC", "equal_all_four")]
    (w.reindex(columns=[c for c in order if c in w.columns]) * 100).round(1).reset_index() \
        .to_csv(out / "cluster_ci_coverage_wide.csv", index=False)
    (r.drop_duplicates(["dataset", "pair", "feature"])
     .groupby("dataset")["deff_ref"].describe(percentiles=[.1, .5, .9]).reset_index()
     .to_csv(out / "cluster_design_effect.csv", index=False))
    print(f"[SAVE] {out}/cluster_ci_coverage*.csv", flush=True)


if __name__ == "__main__":
    main()
