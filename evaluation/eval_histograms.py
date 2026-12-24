#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Bin counts of MASKED cells for the distribution figures.

For every dataset, setting (rate x mechanism) and feature, counts are
accumulated per seed over its masks (column `seed`; the report pools the
seeds) and per rounding (raw / rounded):
    source  GT (ground truth of the masked cells) or a method
            multi-sample methods (DDPM) give two sources, like the other metrics:
              "<label> · draw avg"   all draws pooled (the draw distribution)
              "<label> · score mean" the per-cell mean of the draws
    group   ALL, or a diagnosis group (disjoint groups, see DX_GROUPS)
Values outside the plotted range are counted in `total` but not in a bin, so
the plotted density shows how much mass falls inside the valid range. Nothing
is clipped in raw; rounded clips + snaps the masked imputations (GT unchanged).

Output: histograms/hist_counts.csv (long format) and hist_edges.json
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

import eval_common as ec

MODE_SUFFIX = {"single": "", "draw_avg": " · draw avg", "score_mean": " · score mean"}
DEFAULT_HIST_METHODS = ["ddpm", "remasker", "missforest", "mice", "knn"]  # table order


def dx_groups(ds: str, dx: pd.Series | None) -> dict[str, np.ndarray]:
    """Disjoint diagnosis groups used for the DX overlay figures."""
    if dx is None:
        return {}
    s = dx.astype("string").str.strip().str.replace(r"\.0+$", "", regex=True)
    low = s.str.lower()
    if ds.startswith("nacc"):
        names = {"1": "CN (1)", "2": "Impaired-not-MCI (2)", "3": "MCI (3)", "4": "Dementia (4)"}
        return {lab: s.eq(code).fillna(False).to_numpy() for code, lab in names.items()}
    if ds == "oasis":
        # same dementia rule as eval_cohen_d (all-cause dementia, negations first)
        from eval_cohen_d import OASIS_DEM_NEGATIVE, OASIS_DEM_POSITIVE
        cn = low.eq("cognitively normal").fillna(False).to_numpy()
        labelled = s.notna().to_numpy()
        dem = (low.str.contains(OASIS_DEM_POSITIVE, regex=True).fillna(False)
               & ~low.str.contains(OASIS_DEM_NEGATIVE, regex=True).fillna(False)).to_numpy()
        # same groups as eval_cohen_d: ABN = every labelled non-CN visit (Dementia included)
        return {"CN": cn, "Dementia": labelled & dem & ~cn, "ABN": labelled & ~cn}
    # ADNI: same CN / MCI / Dementia groups as eval_cohen_d
    from eval_cohen_d import DX_MAP, dx_groups as cohen_groups
    g = cohen_groups(ds, dx, DX_MAP)
    return {k: g[k] for k in ("CN", "MCI", "Dementia") if g[k].any()}


def bin_edges(ds: str, feature: str, fallback_hi: float) -> np.ndarray:
    lo, hi = ec.feature_range(ds, feature)
    lo = 0.0 if lo is None else lo
    hi = fallback_hi if hi is None else hi
    if feature in ("CDRSB", "CDRSUM"):
        step = 0.5
    elif hi - lo <= 35:
        step = 1
    elif hi - lo <= 100:
        step = 2
    elif hi - lo <= 150:
        step = 5
    else:
        step = 10
    return np.arange(lo - step / 2, hi + step * 1.5, step)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    ec.add_common_args(p, "histograms")
    p.add_argument("--hist-methods", nargs="+", default=DEFAULT_HIST_METHODS,
                   help="Methods drawn in the distribution figures (Mean/Median excluded by default)")
    p.add_argument("--roundings", nargs="+", default=["raw", "rounded"],
                   choices=["raw", "rounded"])
    p.add_argument("--no-round-clip", action="store_true",
                   help="rounded: snap to the clinical unit without clipping to the valid range")
    args = p.parse_args()
    ec.warn_once_setup()
    args.methods = [m for m in args.methods if m in args.hist_methods] or args.hist_methods

    counts = defaultdict(lambda: None)
    totals = defaultdict(int)
    edges_all, group_names, skipped = {}, {}, []
    source_labels: dict[str, list[str]] = {}
    for ds in args.datasets:
        ctx = ec.load_dataset(ds, Path(args.datasets_root))
        groups = dx_groups(ds, ctx.dx)
        group_names[ds] = list(groups)
        upper = {f: float(np.nanmax(ctx.gt[:, j])) if np.isfinite(ctx.gt[:, j]).any() else 1.0
                 for j, f in enumerate(ctx.features)}
        edges = {f: bin_edges(ds, f, math.ceil(upper[f])) for f in ctx.features}
        edges_all[ds] = {f: e.tolist() for f, e in edges.items()}

        def add(rounding, seed, rate, mech, source, group, feature, values):
            values = values[np.isfinite(values)]
            if not len(values):
                return
            key = (ds, rounding, seed, rate, mech, source, group, feature)
            c, _ = np.histogram(values, bins=edges[feature])
            counts[key] = c if counts[key] is None else counts[key] + c
            totals[key] += len(values)

        seen_gt = set()
        for run in ec.iter_runs(ctx, args, skipped):
            gt_key = (run.seed, run.rate, run.mechanism, run.mask_index)
            for rounding in args.roundings:
                # Same modes as the other metrics; rounding after the draw mean.
                modes = {}
                for mode, tables in ec.variants(run.samples).items():
                    label = ec.method_label(run.method) + MODE_SUFFIX[mode]
                    modes[label] = np.stack([ec.apply_rounding(t, run.mask, ds, ctx.features,
                                                               rounding, not args.no_round_clip)
                                             for t in tables])
                    source_labels.setdefault(run.method, [])
                    if label not in source_labels[run.method]:
                        source_labels[run.method].append(label)
                for j, f in enumerate(ctx.features):
                    cells = run.mask[:, j] & np.isfinite(ctx.gt[:, j])
                    sources = [(label, tabs[:, cells, j]) for label, tabs in modes.items()]
                    if gt_key not in seen_gt:  # GT is never rounded; counted once per mask
                        sources.append(("GT", ctx.gt[cells, j][None]))
                    for source, vals in sources:
                        add(rounding, run.seed, run.rate, run.mechanism, source, "ALL", f,
                            vals.ravel())
                        for gname, gmask in groups.items():
                            sel = gmask[cells]
                            add(rounding, run.seed, run.rate, run.mechanism, source, gname, f,
                                vals[:, sel].ravel())
            seen_gt.add(gt_key)
        print(f"[{ds}] done", flush=True)

    rows = []
    for key, c in counts.items():
        ds, rounding, seed, rate, mech, source, group, feature = key
        e = edges_all[ds][feature]
        for k, n in enumerate(c):
            rows.append((ds, rounding, seed, rate, mech, source, group, feature, e[k], e[k + 1], int(n),
                         totals[key]))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["dataset", "rounding", "seed", "rate", "mechanism", "source", "group", "feature",
                                "bin_left", "bin_right", "count", "total"]).to_csv(
        out / "hist_counts.csv.gz", index=False, compression="gzip")
    (out / "hist_meta.json").write_text(json.dumps(
        {"groups": group_names,
         "sources": ["GT"] + [x for m in args.methods for x in source_labels.get(m, [])]},
        indent=2))
    pd.DataFrame(skipped, columns=["run", "reason"]).to_csv(out / "histograms_skipped.csv",
                                                           index=False)
    print(f"[SAVE] {out}/hist_counts.csv.gz ({len(rows)} rows)")


if __name__ == "__main__":
    main()