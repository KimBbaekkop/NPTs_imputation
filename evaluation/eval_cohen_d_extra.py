#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Supplementary Cohen's d analyses (item numbers name the output files). Raw values only.

Same diagnosis groups, pairs and pooled-SD d as eval_cohen_d.py.

imputed_cells   (item 3)  per mask, feature and group: visits, and visits whose value
                          of that feature was masked (and therefore imputed).
rubin           (item 9)  per run, feature and pair: 95% CI of d.
                          DDPM / MICE (5 draws): Rubin's rules, T = W + (1 + 1/m) B,
                          with W from the large-sample variance of d,
                          var(d) = (na + nb)/(na nb) + d^2 / (2 (na + nb)),
                          and the classic Rubin (1987) df (m - 1)(1 + 1/r)^2, r = (1 + 1/m) B / W.
                          Single tables (deterministic methods, DDPM/MICE score mean):
                          the naive complete-data CI that treats imputed values as observed.
                          covered = d_ref inside the CI.
imputed_only    (item 11) d on the visits whose value of the feature was masked only,
                          reference vs completed (draw average / score mean / single),
                          next to the all-visit d of the same run.

Output: <out>/cohen_d_extra_<table>_<dataset>.csv.gz
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import eval_common as ec
from eval_cohen_d import DX_MAP, PAIRS, _pooled, _stats, dx_groups, family

Z = stats.norm.ppf(0.975)


def cohen_d(x: np.ndarray, sel_a: np.ndarray, sel_b: np.ndarray):
    na, ma, sa = _stats(x[sel_a])
    nb, mb, sb = _stats(x[sel_b])
    sp = _pooled(na, sa, nb, sb)
    d = (mb - ma) / sp if np.isfinite(sp) and sp > 1e-12 else np.nan
    return d, na, nb


def var_d(d, na, nb):
    return (na + nb) / (na * nb) + d ** 2 / (2 * (na + nb))


def rubin(ds: np.ndarray, na: int, nb: int):
    """Rubin's rules for m completed-data estimates of d."""
    m = len(ds)
    q = float(ds.mean())
    w = float(np.mean(var_d(ds, na, nb)))
    b = float(ds.var(ddof=1))
    t = w + (1 + 1 / m) * b
    r = (1 + 1 / m) * b / w if w > 0 else np.inf
    df = (m - 1) * (1 + 1 / r) ** 2 if r > 0 else np.inf
    half = stats.t.ppf(0.975, df) * np.sqrt(t)
    return q, np.sqrt(t), q - half, q + half, r, df


def naive(d: float, na: int, nb: int):
    se = float(np.sqrt(var_d(d, na, nb)))
    return d, se, d - Z * se, d + Z * se


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    ec.add_common_args(p, "cohen_d_extra")
    args = p.parse_args()
    ec.warn_once_setup()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    for ds in args.datasets:
        ctx = ec.load_dataset(ds, Path(args.datasets_root))
        groups = dx_groups(ds, ctx.dx, DX_MAP)
        pairs = [(a, b) for a, b in PAIRS[family(ds)]
                 if groups[a].sum() >= 2 and groups[b].sum() >= 2]
        valid = np.isfinite(ctx.gt)
        ref = {}  # all-visit reference d per (feature, pair)
        for j, f in enumerate(ctx.features):
            for a, b in pairs:
                ref[f, a, b] = cohen_d(ctx.gt[:, j], groups[a] & valid[:, j], groups[b] & valid[:, j])

        cells, rub, sub, skipped, seen = [], [], [], [], set()
        for run in ec.iter_runs(ctx, args, skipped):
            key = {"dataset": ds, "seed": run.seed, "rate": run.rate,
                   "mechanism": run.mechanism, "mask": run.mask_index}
            mkey = tuple(key.values())
            if mkey not in seen:  # item 3: once per mask
                seen.add(mkey)
                for j, f in enumerate(ctx.features):
                    imp = run.mask[:, j] & valid[:, j]
                    for g, sel in groups.items():
                        cells.append({**key, "feature": f, "dx_group": g,
                                      "n": int((sel & valid[:, j]).sum()),
                                      "n_imputed": int((sel & imp).sum())})
            meta = {**key, "method": run.method}
            tables = run.samples                      # (S, n, p)
            multi = len(tables) > 1
            mean_table = tables.mean(axis=0)
            for j, f in enumerate(ctx.features):
                imp_rows = run.mask[:, j] & valid[:, j]
                for a, b in pairs:
                    sa, sb = groups[a] & valid[:, j], groups[b] & valid[:, j]
                    d_ref, na, nb = ref[f, a, b]
                    row = {**meta, "feature": f, "pair": f"{a}-{b}", "n_a": na, "n_b": nb,
                           "d_ref": d_ref}
                    # item 9
                    if multi:
                        dd = np.array([cohen_d(t[:, j], sa, sb)[0] for t in tables])
                        q, se, lo, hi, r, df = rubin(dd, na, nb)
                        rub.append({**row, "mode": "rubin", "d": q, "se": se, "lo": lo, "hi": hi,
                                    "r": r, "df": df, "covered": lo <= d_ref <= hi})
                        d1 = cohen_d(mean_table[:, j], sa, sb)[0]
                        q, se, lo, hi = naive(d1, na, nb)
                        rub.append({**row, "mode": "score_mean_naive", "d": q, "se": se, "lo": lo,
                                    "hi": hi, "covered": lo <= d_ref <= hi})
                    else:
                        d1 = cohen_d(tables[0][:, j], sa, sb)[0]
                        q, se, lo, hi = naive(d1, na, nb)
                        rub.append({**row, "mode": "single_naive", "d": q, "se": se, "lo": lo,
                                    "hi": hi, "covered": lo <= d_ref <= hi})
                    # item 11
                    if run.method in ("mean", "median"):
                        continue
                    ia, ib = sa & imp_rows, sb & imp_rows
                    d_ref_sub, na_s, nb_s = cohen_d(ctx.gt[:, j], ia, ib)
                    base = {**row, "n_a_imputed": na_s, "n_b_imputed": nb_s, "d_ref_sub": d_ref_sub}
                    if multi:
                        variants = {"draw_avg": tables, "score_mean": mean_table[None]}
                    else:
                        variants = {"single": tables}
                    for mode, tabs in variants.items():
                        d_all = np.mean([cohen_d(t[:, j], sa, sb)[0] for t in tabs])
                        d_sub = np.mean([cohen_d(t[:, j], ia, ib)[0] for t in tabs])
                        sub.append({**base, "mode": mode, "d_imp_all": d_all, "d_imp_sub": d_sub,
                                    "rel_bias_all": d_all / d_ref - 1 if abs(d_ref) > 1e-12 else np.nan,
                                    "rel_bias_sub": (d_sub / d_ref_sub - 1
                                                     if np.isfinite(d_ref_sub) and abs(d_ref_sub) > 1e-12
                                                     else np.nan)})
        for name, rows in (("imputed_cells", cells), ("rubin", rub), ("imputed_only", sub),
                           ("skipped", skipped)):
            pd.DataFrame(rows).to_csv(out / f"cohen_d_extra_{name}_{ds}.csv.gz", index=False,
                                      compression="gzip")
        print(f"[{ds}] done: {len(rub)} rubin rows, {len(sub)} imputed-only rows, "
              f"{len(skipped)} skipped runs", flush=True)


if __name__ == "__main__":
    main()
