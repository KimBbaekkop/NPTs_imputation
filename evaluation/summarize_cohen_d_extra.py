#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Summaries of the supplementary Cohen's d analyses (raw values; item numbers name the outputs).

item 3   share of each diagnostic group's visits that were imputed     (eval_cohen_d_extra)
item 4   run-to-run uncertainty of the median relative bias            (cohen_d_per_mask)
item 9   coverage of d_ref by Rubin / naive 95% CIs                     (eval_cohen_d_extra)
item 10  within-group SD ratio of CDR-SB and FAQ                       (cohen_d_group_sd_summary)
item 11  imputed-only vs all-visit relative bias                       (eval_cohen_d_extra)
item 12  NACC IMP (codes 2+3) vs MCI only (code 3)                     (cohen_d_summary)

DDPM and MICE use the draw average (item 9: Rubin's rules) unless a column says otherwise.
Output: evaluation_results/cohen_d_extra/item*.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

RES = Path("evaluation_results")
OUT = RES / "cohen_d_extra"
DATASETS = ["adni", "naccmmse", "naccmoca", "oasis"]


def cohort(ds):
    return np.where(ds == "oasis", "OASIS-3", "ADNI+NACC")


def read_extra(name):
    return pd.concat([pd.read_csv(OUT / f"cohen_d_extra_{name}_{d}.csv.gz") for d in DATASETS])


def item3():
    c = read_extra("imputed_cells")
    c["share"] = c.n_imputed / c.n
    by = (c.groupby(["dataset", "rate", "mechanism", "dx_group"])
          .agg(share=("share", "mean"), n=("n", "first"), n_imputed_min=("n_imputed", "min"),
               n_imputed_median=("n_imputed", "median"), n_imputed_max=("n_imputed", "max"))
          .reset_index())
    by.to_csv(OUT / "item3_imputed_share_by_group.csv", index=False)
    return by


def item4():
    pm = pd.read_csv(RES / "cohen_d/cohen_d_per_mask.csv.gz",
                     usecols=["dataset", "method", "seed", "rate", "mechanism", "mask", "rounding",
                              "mode", "feature", "pair", "rel_bias"])
    pm = pm[pm.rounding == "raw"]
    run = (pm.groupby(["dataset", "method", "mode", "rate", "pair", "seed", "mask"])["rel_bias"]
           .median().rename("median_rel_bias").reset_index())
    s = (run.groupby(["dataset", "method", "mode", "rate", "pair"])["median_rel_bias"]
         .agg(mean="mean", sd="std", q025=lambda x: x.quantile(.025),
              q975=lambda x: x.quantile(.975), n_runs="size").reset_index())
    s["excludes_zero"] = (s.q025 > 0) | (s.q975 < 0)
    s.to_csv(OUT / "item4_median_rel_bias_uncertainty.csv", index=False)
    return s


def item9():
    r = read_extra("rubin")
    r = r[np.isfinite(r.d_ref) & np.isfinite(r.lo)]
    r["width_ratio"] = r.se / np.sqrt((r.n_a + r.n_b) / (r.n_a * r.n_b)
                                      + r.d_ref ** 2 / (2 * (r.n_a + r.n_b)))
    s = (r.assign(cohort=cohort(r.dataset))
         .groupby(["cohort", "method", "mode", "rate"])
         .agg(coverage=("covered", "mean"), r_median=("r", "median"),
              se_vs_complete=("width_ratio", "median"), n=("covered", "size")).reset_index())
    s.to_csv(OUT / "item9_ci_coverage.csv", index=False)
    by_ds = (r.groupby(["dataset", "method", "mode", "rate"])["covered"].mean()
             .rename("coverage").reset_index())
    by_ds.to_csv(OUT / "item9_ci_coverage_by_dataset.csv", index=False)
    return s


def item10():
    g = pd.read_csv(RES / "cohen_d/cohen_d_group_sd_summary.csv")
    g = g[(g.rounding == "raw") & g["mode"].isin(["draw_avg", "single"])]
    feat = {"adni": {"CDRSB": "CDR-SB", "FAQTOTAL": "FAQ"}}
    for d in ("naccmmse", "naccmoca", "oasis"):
        feat[d] = {"CDRSUM": "CDR-SB", "FAQ": "FAQ"}
    g = g[[f in feat[d] for d, f in zip(g.dataset, g.feature)]].copy()
    g["feat"] = [feat[d][f] for d, f in zip(g.dataset, g.feature)]
    agg = (g.groupby(["dataset", "feat", "rate", "method", "dx_group"])
           .agg(ratio=("sd_ratio", "mean"),
                sd=("sd_ratio_sd", lambda x: np.sqrt((x ** 2).mean()))).reset_index())
    agg.to_csv(OUT / "item10_group_sd_ratio_floor_features.csv", index=False)
    return agg


def item11():
    s = read_extra("imputed_only")
    cell = (s.groupby(["dataset", "method", "mode", "rate", "mechanism", "pair", "feature"])
            [["rel_bias_all", "rel_bias_sub"]].mean().reset_index())
    pair = (cell.groupby(["dataset", "method", "mode", "rate", "pair"])
            [["rel_bias_all", "rel_bias_sub"]].median().reset_index())
    pair.to_csv(OUT / "item11_imputed_only_vs_all.csv", index=False)
    return pair


def item12():
    s = pd.read_csv(RES / "cohen_d/cohen_d_summary.csv",
                    usecols=["dataset", "method", "mode", "rounding", "rate", "pair", "rel_bias"])
    s = s[(s.rounding == "raw") & s.dataset.str.startswith("nacc") & (s["mode"] != "score_mean")]
    m = (s.groupby(["dataset", "method", "rate", "pair"])["rel_bias"].median() * 100).unstack("pair")
    rows = []
    for imp, mci in {"CN-IMP": "CN-MCI", "IMP-Dementia": "MCI-Dementia"}.items():
        d = pd.DataFrame({"IMP": m[imp], "MCI_only": m[mci]})
        d["diff_pp"] = d.IMP - d.MCI_only
        rows.append(d.reset_index().assign(pair=f"{imp} vs {mci}"))
    out = pd.concat(rows)
    out.to_csv(OUT / "item12_nacc_imp_vs_mci.csv", index=False)
    return out


if __name__ == "__main__":
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 200)
    for f in (item3, item4, item9, item10, item11, item12):
        f()
        print(f"[done] {f.__name__}")
