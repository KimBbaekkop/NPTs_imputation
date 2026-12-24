#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Is the between-diagnosis effect size (Cohen's d) preserved after imputation?

For every feature and diagnosis pair A-B, on the same test rows (GT present):
    d_ref = (mean_B - mean_A) / pooled SD     on the ground-truth test set
    d_imp = same on the completed test set    (observed = GT, masked = prediction)
    bias  = d_imp - d_ref,  rel_bias = d_imp / d_ref - 1
    sd_ratio_a / sd_ratio_b = SD_imp / SD_ref within group A / B
    mean_diff_ratio = (mean_B - mean_A)_imp / (mean_B - mean_A)_ref
    pooled_sd_ratio = pooled SD_imp / pooled SD_ref
        (decomposition: 1 + rel_bias = mean_diff_ratio / pooled_sd_ratio for each
        table; computed per draw and aggregated like rel_bias)
pooled SD = sqrt(((n_A-1) SD_A^2 + (n_B-1) SD_B^2) / (n_A + n_B - 2)), computed
within each table (GT and imputed values are never pooled together).

Diagnosis groups (from the test-set diagnosis column). The dementia group is
clinical dementia of any cause in every dataset, so it is called Dementia everywhere:
    ADNI  DX:        CN, MCI, Dementia               pairs CN-MCI, MCI-Dementia, CN-Dementia
    NACC  NACCUDSD:  1=CN, 3=MCI, 4=Dementia, IMP=2+3
                     pairs CN-MCI, MCI-Dementia, CN-Dementia, CN-IMP, IMP-Dementia
    OASIS dx1:       CN="cognitively normal",
                     Dementia=every dementia label, whatever the cause ("uncertain" excluded;
                         same rule as the earlier cutoff script's classify_dementia),
                     ABN=every labelled visit that is not CN (Dementia included)
                                                     pairs CN-Dementia, CN-ABN
Results are per feature; nothing is averaged across features.
Multi-sample methods: draw_avg (metrics per draw, then averaged) and
score_mean (draws averaged per cell, then d). Rounding: raw / rounded.
Aggregation: mean over the masks of a seed, then mean +- SD over seeds.

Outputs: cohen_d_per_mask.csv.gz, cohen_d_per_seed.csv, cohen_d_summary.csv,
cohen_d_group_sd_summary.csv, cohen_d_draw_summary.csv (each DDPM draw),
cohen_d_reference.csv, cohen_d_dx_mapping.csv, cohen_d_skipped.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import eval_common as ec

DX_MAP = {
    # raw ADNI label: the prepared ADNI files still write dementia as "AD"
    "adni": {"CN": ["cn", "nl", "normal", "1"], "MCI": ["mci", "emci", "lmci", "2"],
             "Dementia": ["dementia", "ad", "3"]},
    "nacc": {"CN": ["1"], "MCI": ["3"], "Dementia": ["4"], "IMP": ["2", "3"]},
    "oasis": {"CN": ["cognitively normal"]},
}
# OASIS dementia (all causes), from the earlier cutoff script: negations first.
OASIS_DEM_NEGATIVE = r"uncertain|w/o\s*dem|without\s*dem|no\s*dement|non-?demented"
OASIS_DEM_POSITIVE = r"dement|demt|\bdem\b|\bdat\b|^ad$|alzheimer|dlbd"
BASE_GROUPS = {"adni": ("CN", "MCI", "Dementia"), "nacc": ("CN", "MCI", "Dementia"),
               "oasis": ("CN",)}
DERIVED_GROUPS = {"adni": (), "nacc": ("IMP",), "oasis": ()}
PAIRS = {
    "adni": [("CN", "MCI"), ("MCI", "Dementia"), ("CN", "Dementia")],
    "nacc": [("CN", "MCI"), ("MCI", "Dementia"), ("CN", "Dementia"), ("CN", "IMP"),
             ("IMP", "Dementia")],
    "oasis": [("CN", "Dementia"), ("CN", "ABN")],
}
PAIR_METRICS = ["d_ref", "d_imp", "bias", "rel_bias", "sd_ratio_a", "sd_ratio_b",
                "mean_diff_ratio", "pooled_sd_ratio"]
GROUP_METRICS = ["sd_ref", "sd_imp", "sd_ratio", "mean_ref", "mean_imp", "n"]


def family(ds: str) -> str:
    return "nacc" if ds.startswith("nacc") else ds


def norm_label(series: pd.Series) -> pd.Series:
    s = series.astype("string").str.strip().str.replace(r"\s+", " ", regex=True)
    s = s.str.replace(r"\.0+$", "", regex=True).str.lower()
    bad = s.isna() | s.isin(("", "nan", "none", "null", "unknown", "na", "n/a", "<na>"))
    return s.mask(bad, pd.NA)


def _match(labels: pd.Series, patterns: list[str]) -> np.ndarray:
    out = np.zeros(len(labels), dtype=bool)
    for p in patterns:
        hit = labels.str.contains(p[3:], regex=True) if p.startswith("re:") else labels.eq(p)
        out |= hit.fillna(False).to_numpy(dtype=bool)
    return out


def dx_groups(ds: str, raw: pd.Series, dx_map: dict) -> dict[str, np.ndarray]:
    labels = norm_label(raw.reset_index(drop=True))
    fam = family(ds)
    rules = dx_map[fam]
    groups = {g: _match(labels, rules.get(g, [])) for g in BASE_GROUPS[fam]}
    hits = np.vstack(list(groups.values())).sum(axis=0)
    if (hits > 1).any():
        bad = sorted(labels[hits > 1].dropna().unique().tolist())
        raise ValueError(f"{ds}: labels assigned to several groups: {bad}")
    for g in DERIVED_GROUPS[fam]:
        groups[g] = _match(labels, rules.get(g, []))
    if fam == "oasis":
        if rules.get("Dementia"):                  # --dx-map override
            dem = _match(labels, rules["Dementia"])
        else:
            neg = labels.str.contains(OASIS_DEM_NEGATIVE, regex=True).fillna(False)
            pos = labels.str.contains(OASIS_DEM_POSITIVE, regex=True).fillna(False)
            dem = (pos & ~neg).to_numpy(dtype=bool)
        if (dem & groups["CN"]).any():
            bad = sorted(labels[dem & groups["CN"]].dropna().unique().tolist())
            raise ValueError(f"{ds}: labels both CN and dementia: {bad}")
        groups["Dementia"] = dem
        groups["ABN"] = labels.notna().to_numpy() & ~groups["CN"]
    return groups


def mapping_table(ds: str, raw: pd.Series, groups: dict) -> pd.DataFrame:
    labels = norm_label(raw.reset_index(drop=True)).fillna("[missing]")
    rows = []
    for lab, idx in labels.groupby(labels, sort=True).groups.items():
        pos = np.asarray(idx)
        assigned = [g for g, m in groups.items() if m[pos].all()]
        rows.append({"dataset": ds, "label": lab, "n_rows": len(pos),
                     "groups": ",".join(assigned) or "(excluded)"})
    return pd.DataFrame(rows)


def _stats(x):
    n = len(x)
    return n, (float(x.mean()) if n else np.nan), (float(x.std(ddof=1)) if n >= 2 else np.nan)


def _pooled(na, sa, nb, sb):
    if na < 2 or nb < 2:
        return np.nan
    return float(np.sqrt(((na - 1) * sa ** 2 + (nb - 1) * sb ** 2) / (na + nb - 2)))


def _ratio(a, b):
    return float(a / b) if np.isfinite(a) and np.isfinite(b) and abs(b) > 1e-12 else np.nan


def effect_sizes(gt: np.ndarray, imp: np.ndarray, groups: dict, pairs, features):
    """Pair rows and group rows for ONE completed table."""
    pair_rows, group_rows = [], []
    for j, feat in enumerate(features):
        g = gt[:, j]
        valid = np.isfinite(g)
        x = imp[:, j]
        st = {}
        for name, sel in groups.items():
            s = sel & valid
            n, mr, sr = _stats(g[s])
            _, mi, si = _stats(x[s])
            st[name] = (n, mr, sr, mi, si)
            group_rows.append({"feature": feat, "dx_group": name, "n": n,
                               "mean_ref": mr, "sd_ref": sr, "mean_imp": mi, "sd_imp": si,
                               "sd_ratio": _ratio(si, sr)})
        for a, b in pairs:
            na, mra, sra, mia, sia = st[a]
            nb, mrb, srb, mib, sib = st[b]
            sp_ref, sp_imp = _pooled(na, sra, nb, srb), _pooled(na, sia, nb, sib)
            d_ref = (mrb - mra) / sp_ref if sp_ref and sp_ref > 1e-12 else np.nan
            d_imp = (mib - mia) / sp_imp if sp_imp and sp_imp > 1e-12 else np.nan
            pair_rows.append({"feature": feat, "pair": f"{a}-{b}", "n_a": na, "n_b": nb,
                              "d_ref": d_ref, "d_imp": d_imp, "bias": d_imp - d_ref,
                              "rel_bias": _ratio(d_imp, d_ref) - 1,
                              "sd_ratio_a": _ratio(sia, sra), "sd_ratio_b": _ratio(sib, srb),
                              "mean_diff_ratio": _ratio(mib - mia, mrb - mra),
                              "pooled_sd_ratio": _ratio(sp_imp, sp_ref)})
    return pair_rows, group_rows


def evaluate(run: ec.Run, ctx: ec.DatasetContext, groups, pairs, rounding, clip):
    multi = len(run.samples) > 1
    variants = ({"draw_avg": run.samples, "score_mean": run.samples.mean(axis=0, keepdims=True)}
                if multi else {"single": run.samples})
    cells = ec.eval_mask(ctx, run.mask)
    pair_out, group_out, draw_out = [], [], []
    for mode, tables in variants.items():
        per_draw_pairs, per_draw_groups = [], []
        for t in tables:
            t = ec.apply_rounding(t, run.mask, ctx.name, ctx.features, rounding, clip)
            if not np.isfinite(t[cells]).all():
                per_draw_pairs = per_draw_groups = None
                break
            pr, gr = effect_sizes(ctx.gt, t, groups, pairs, ctx.features)
            per_draw_pairs.append(pd.DataFrame(pr))
            per_draw_groups.append(pd.DataFrame(gr))
        if per_draw_pairs is None:
            continue  # missing predictions: run is skipped for this mode
        if mode == "draw_avg":  # keep every draw for the DDPM draw tables
            for d, frame in enumerate(per_draw_pairs):
                meta_d = {**run.keys, "rounding": rounding, "draw": d}
                draw_out.extend({**meta_d, **r} for r in frame.to_dict("records"))
        pr = pd.concat(per_draw_pairs).groupby(["feature", "pair"], sort=False).mean().reset_index()
        gr = pd.concat(per_draw_groups).groupby(["feature", "dx_group"], sort=False).mean().reset_index()
        meta = {**run.keys, "rounding": rounding, "mode": mode}
        pair_out.extend({**meta, **r} for r in pr.to_dict("records"))
        group_out.extend({**meta, **r} for r in gr.to_dict("records"))
    return pair_out, group_out, draw_out


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    ec.add_common_args(p, "cohen_d")
    p.add_argument("--roundings", nargs="+", default=["raw", "rounded"],
                   choices=["raw", "rounded"])
    p.add_argument("--no-round-clip", action="store_true")
    p.add_argument("--dx-map", type=Path,
                   help='JSON overriding DX_MAP, e.g. {"oasis": {"Dementia": ["re:dement", "dat"]}}')
    args = p.parse_args()
    ec.warn_once_setup()

    dx_map = {k: {g: list(v) for g, v in r.items()} for k, r in DX_MAP.items()}
    if args.dx_map:
        for fam, rules in json.loads(args.dx_map.read_text()).items():
            dx_map.setdefault(fam, {}).update({g: [str(x).lower() for x in v]
                                               for g, v in rules.items()})

    pair_rows, group_rows, draw_rows, skipped, refs, maps, counts = [], [], [], [], [], [], []
    ref_groups = []
    for ds in args.datasets:
        ctx = ec.load_dataset(ds, Path(args.datasets_root))
        if ctx.dx is None:
            print(f"[SKIP] {ds}: diagnosis column {ec.DX_COLUMN[ds]} missing", flush=True)
            continue
        groups = dx_groups(ds, ctx.dx, dx_map)
        maps.append(mapping_table(ds, ctx.dx, groups))
        pairs = [(a, b) for a, b in PAIRS[family(ds)]
                 if groups[a].sum() >= 2 and groups[b].sum() >= 2]
        counts.append({"dataset": ds, **{g: int(m.sum()) for g, m in groups.items()},
                       "pairs": ", ".join(f"{a}-{b}" for a, b in pairs)})
        ref_p, ref_g = effect_sizes(ctx.gt, ctx.gt, groups, pairs, ctx.features)
        ref = pd.DataFrame(ref_p)[["feature", "pair", "n_a", "n_b", "d_ref"]]
        refs.append(ref.assign(dataset=ds))
        ref_groups.append(pd.DataFrame(ref_g)[["feature", "dx_group", "n", "mean_ref", "sd_ref"]]
                          .assign(dataset=ds))
        print(f"[{ds}] groups={counts[-1]}", flush=True)
        for run in ec.iter_runs(ctx, args, skipped):
            for rounding in args.roundings:
                pr, gr, dr = evaluate(run, ctx, groups, pairs, rounding, not args.no_round_clip)
                pair_rows.extend(pr)
                group_rows.extend(gr)
                draw_rows.extend(dr)
        print(f"[{ds}] done ({len(pair_rows)} pair rows so far)", flush=True)

    out = Path(args.out)
    keys = ["dataset", "method", "method_label", "rounding", "mode", "rate", "mechanism"]
    per_mask = pd.DataFrame(pair_rows)
    per_seed, summary = ec.aggregate(per_mask, keys + ["pair", "feature"], PAIR_METRICS,
                                     args.n_masks, len(args.seeds))
    ec.save_tables(out, "cohen_d", per_mask, per_seed, summary, skipped,
                   compress_per_mask=True)
    groups_df = pd.DataFrame(group_rows)
    group_per_seed, group_summary = ec.aggregate(groups_df, keys + ["dx_group", "feature"],
                                    GROUP_METRICS, args.n_masks, len(args.seeds))
    group_summary.to_csv(out / "cohen_d_group_sd_summary.csv", index=False)
    group_per_seed.to_csv(out / "cohen_d_group_sd_per_seed.csv", index=False)
    if draw_rows:
        draw_per_seed, draw_summary = ec.aggregate(pd.DataFrame(draw_rows),
                                       keys[:3] + ["rounding", "rate", "mechanism", "draw",
                                                   "pair", "feature"],
                                       PAIR_METRICS, args.n_masks, len(args.seeds))
        draw_summary.to_csv(out / "cohen_d_draw_summary.csv", index=False)
        draw_per_seed.to_csv(out / "cohen_d_draw_per_seed.csv", index=False)
    if refs:
        pd.concat(refs).to_csv(out / "cohen_d_reference.csv", index=False)
        pd.concat(ref_groups).to_csv(out / "cohen_d_reference_groups.csv", index=False)
    if maps:
        pd.concat(maps).to_csv(out / "cohen_d_dx_mapping.csv", index=False)
    pd.DataFrame(counts).to_csv(out / "cohen_d_group_counts.csv", index=False)


if __name__ == "__main__":
    main()