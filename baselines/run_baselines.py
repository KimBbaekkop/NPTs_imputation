#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Classical imputation baselines on the fixed test masks, written in the same
layout as the DDPM inference output.

Methods (all fitted on train.csv only, once per dataset)
--------------------------------------------------------
  mean       : train mean of each feature
  median     : train median of each feature
  knn        : k nearest TRAIN rows by RMS Euclidean distance over the test
               row's observed features (train-standardized); masked cells get
               the mean of the neighbours' raw values. Ties: every train row
               whose distance equals the k-th smallest distance is included
               (--knn_ties all, default), so the result does not depend on the
               row order of train.csv; --knn_ties first keeps exactly k rows,
               breaking ties by train row order (previous behaviour). Rows with
               no observed feature get the train mean.
  mice       : chained equations with one BayesianRidge regressor per feature
               (feature ~ all other features, fitted on train, standardized
               space); test cells start at the train mean and are updated
               feature by feature for --mice_max_iter rounds. With
               --mice_samples N > 0 (default 5) each update DRAWS from the
               BayesianRidge predictive distribution (= IterativeImputer(
               sample_posterior=True)) and N independent chains give N
               imputations per mask, like the DDPM samples. --mice_samples 0
               gives the deterministic posterior-mean version.
  missforest : same chained scheme with one RandomForestRegressor per feature,
               fitted on train; test cells start at the train median.

Inputs
------
  <datasets_root>/Info/<dataname>.json                 num_col_idx / cat_col_idx
  <datasets_root>/<dataname>/{data,train,test}.csv
  <datasets_root>/<dataname>/masks/rate<R>/<MCAR|MAR|MNAR>/test_mask_<k>.npy
  (mask: True / 1 = missing cell to impute; columns = num_col_idx + cat_col_idx)

Seeds
-----
  Every seed in --seeds gets its own tree, as in infer_ddpm_seeds.sh:
  <output_root>/seed<S>/<dataname>/<method>/...
  MissForest is refitted per seed (random_state); MICE sampling uses the seed;
  kNN, mean and median are deterministic, so they are computed once and the
  same files are written into every seed folder.

Outputs (same layout and file names as the DDPM inference script)
------------------------------------------------------------------
  <output_root>/seed<S>/<dataname>/<method>/rate<R>/<MASK>/
      test_mask_<k>.csv            compact mask, uint8, feature names
      test_imputed_<k>.csv         full test.csv with imputed masked cells
      test_imputed_<k>_sample_<j>.csv   (MICE with --mice_samples > 0)
      metrics_per_sample.csv       one row per mask and sample
      metrics_per_feature_sample.csv
      metrics_per_mask.csv
      metrics_feature_summary.csv
      metrics_summary.csv / metrics_summary.json

Metrics: masked numeric cells only; "Train Z-Score" uses train mean and
population SD; "Model Scale" equals the train z-score here (the DDPM standard
scaler is the same transform) and is kept so the files have the same columns.
"""

from __future__ import annotations

import os
import warnings

# Silence sklearn/joblib noise (e.g. "sklearn.utils.parallel.delayed should be used
# with sklearn.utils.parallel.Parallel", convergence notices). The environment
# variable is set BEFORE sklearn is imported so joblib worker processes, which do
# not run this file's filterwarnings, inherit it too.
os.environ["PYTHONWARNINGS"] = "ignore::UserWarning,ignore::FutureWarning"
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

import argparse
import shutil
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import BayesianRidge
from sklearn.exceptions import ConvergenceWarning

warnings.filterwarnings("ignore", category=ConvergenceWarning)


def _silence_sklearn_delayed_warning() -> None:
    """Drop sklearn's "`sklearn.utils.parallel.delayed` should be used with ..." warning.

    It is raised inside joblib worker threads (MissForest's RandomForest with
    n_jobs), where sklearn itself resets the warning filters, so ordinary
    filterwarnings calls do not reliably catch it. Replacing the `warnings`
    name used by sklearn.utils.parallel removes it at the source; every other
    warning and every warnings function is passed through unchanged.
    """
    import sklearn.utils.parallel as sk_parallel

    class _Warnings:
        def __getattr__(self, name):
            return getattr(warnings, name)

        def __setattr__(self, name, value):
            setattr(warnings, name, value)

        @staticmethod
        def warn(message, *args, **kwargs):
            if "sklearn.utils.parallel.delayed" in str(message):
                return
            warnings.warn(message, *args, **kwargs)

    sk_parallel.warnings = _Warnings()


_silence_sklearn_delayed_warning()

DEFAULT_ROOT = Path(__file__).resolve().parent.parent   # repository root
DATASETS = ["adni", "naccmmse", "naccmoca", "oasis"]
METHODS = ["knn", "missforest", "mice", "mean", "median"]
MASK_TYPES = ["MCAR", "MAR", "MNAR"]
RATES = [25, 50, 75]
MASK_TYPE_ORDER = {"MCAR": 0, "MAR": 1, "MNAR": 2}
DETERMINISTIC = {"knn", "mean", "median"}

# Valid score ranges, used only with --clip_imputed (upper bound None = open).
RANGES = {
    "adni": {
        "MMSCORE": (0, 30), "LIMMTOTAL": (0, 25), "AVTOT1": (0, 15), "AVTOT2": (0, 15),
        "AVTOT3": (0, 15), "AVTOT4": (0, 15), "AVTOT5": (0, 15), "TRABSCOR": (0, 300),
        "LDELTOTAL": (0, 25), "AVDEL30MIN": (0, 15), "FAQTOTAL": (0, 30), "MOCA": (0, 30),
        "CDRSB": (0, 18), "TOTSCORE": (0, 70), "ADASQ4SCORE": (0, 10), "ADASQ13SCORE": (0, 5),
    },
    "naccmmse": {
        "CDRSUM": (0, 18), "FAQ": (0, 30), "NACCMMSE": (0, 30), "LOGIMEM": (0, 25),
        "MEMUNITS": (0, 25), "DIGIF": (0, 12), "DIGIFLEN": (0, 8), "DIGIB": (0, 12),
        "DIGIBLEN": (0, 8), "ANIMALS": (0, None), "VEG": (0, None), "TRAILA": (0, 150),
        "TRAILB": (0, 300), "WAIS": (0, 93), "BOSTON": (0, 30),
    },
    "naccmoca": {
        "CDRSUM": (0, 18), "FAQ": (0, 30), "UDSBENTC": (0, 17), "UDSBENTD": (0, 17),
        "ANIMALS": (0, None), "VEG": (0, None), "TRAILA": (0, 150), "TRAILB": (0, 300),
        "UDSVERTN": (0, 80), "MOCATOTS": (0, 30), "CRAFTVRS": (0, 44), "DIGFORCT": (0, 14),
        "DIGFORSL": (0, 9), "DIGBACCT": (0, 14), "DIGBACLS": (0, 8), "CRAFTDVR": (0, 44),
        "MINTTOTW": (0, 32),
    },
    "oasis": {
        "MMSE": (0, 30), "CDRSUM": (0, 18), "PSY019": (0, 29), "PSY021": (0, 48),
        "ANIMALS": (0, None), "VEG": (0, None), "mentcont": (0, 9), "digsym": (0, 93),
        "tma": (0, 180), "tmb": (0, 180), "lettnum": (0, 21), "simon": (0, 100),
        "udsbentc": (0, 17), "udsbentd": (0, 17), "udsverfc": (0, 40), "udsverlc": (0, 40),
        "craftvrs": (0, 44), "crafturs": (0, 25), "craftdvr": (0, 44), "craftdre": (0, 25),
        "mocatots": (0, 30), "FAQ": (0, 30),
    },
}


def parse_args():
    p = argparse.ArgumentParser(description="Classical imputation baselines on fixed test masks.")
    p.add_argument("--datasets_root", type=Path, default=DEFAULT_ROOT / "datasets")
    p.add_argument("--output_root", type=Path, default=DEFAULT_ROOT / "experiments" / "imputed")
    p.add_argument("--datanames", nargs="+", default=DATASETS)
    p.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS)
    p.add_argument("--mask_types", nargs="+", default=MASK_TYPES, choices=MASK_TYPES)
    p.add_argument("--rates", nargs="+", type=float, default=RATES)
    p.add_argument("--mask_count", type=int, default=10)
    p.add_argument("--skip_existing", action="store_true",
                   help="Skip a setting whose metrics_summary.json already exists.")
    p.add_argument("--clip_imputed", action="store_true",
                   help="Clip imputed values to the valid score ranges (off by default).")
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44],
                   help="One output tree per seed (MissForest random_state, MICE sampling).")
    # kNN
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--knn_batch", type=int, default=256)
    p.add_argument("--knn_ties", choices=["all", "first"], default="all",
                   help="all: include every train row tied with the k-th distance; "
                        "first: exactly k rows, ties broken by train row order.")
    # MICE
    p.add_argument("--mice_max_iter", type=int, default=10)
    p.add_argument("--mice_tol", type=float, default=1e-3,
                   help="Early-stopping tolerance (deterministic MICE only).")
    p.add_argument("--mice_samples", type=int, default=5,
                   help="Imputations per mask drawn from the posterior; 0 = posterior mean.")
    # MissForest
    p.add_argument("--rf_estimators", type=int, default=100)
    p.add_argument("--rf_max_depth", type=int, default=None)
    p.add_argument("--rf_min_samples_leaf", type=int, default=1)
    p.add_argument("--missforest_max_iter", type=int, default=10)
    p.add_argument("--missforest_tol", type=float, default=1e-4)
    p.add_argument("--n_jobs", type=int, default=-1)
    return p.parse_args()


# -----------------------------------------------------------------------------
# Data and masks
# -----------------------------------------------------------------------------
def load_dataset(root: Path, dataname: str):
    info_path = root / "Info" / f"{dataname}.json"
    info = json.loads(info_path.read_text(encoding="utf-8"))
    num_idx = [int(i) for i in info.get("num_col_idx", [])]
    cat_idx = [int(i) for i in info.get("cat_col_idx", [])]
    if cat_idx:
        raise ValueError(f"{dataname}: categorical features are not supported by these baselines")
    ds_dir = root / dataname
    columns = pd.read_csv(ds_dir / "data.csv", nrows=0).columns
    features = [str(columns[i]) for i in num_idx]
    train = pd.read_csv(ds_dir / "train.csv", low_memory=False)
    test = pd.read_csv(ds_dir / "test.csv", low_memory=False)
    for name, df in (("train", train), ("test", test)):
        if list(df.columns) != list(columns):
            raise ValueError(f"{dataname}: {name}.csv columns differ from data.csv")
    x_train = train[features].to_numpy(dtype=float)
    x_test = test[features].to_numpy(dtype=float)
    for name, x in (("train", x_train), ("test", x_test)):
        if not np.isfinite(x).all():
            raise ValueError(f"{dataname}: {name}.csv has NaN/Inf in the selected features")
    return train, test, features, x_train, x_test


def mask_dir_for(root: Path, dataname: str, rate: int, mask_type: str) -> Path:
    base = root / dataname / "masks" / f"rate{rate}"
    d = base / mask_type
    if not d.is_dir() and mask_type == "MNAR" and (base / "MNAR_logistic_T2").is_dir():
        d = base / "MNAR_logistic_T2"
    return d


def load_mask(path: Path, n_rows: int, n_features: int) -> np.ndarray:
    arr = np.asarray(np.load(path, allow_pickle=False))
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(f"Mask must be 2D: {path}, got {arr.shape}")
    if arr.shape[0] != n_rows and arr.shape[1] == n_rows:
        arr = arr.T
    if arr.shape != (n_rows, n_features):
        raise ValueError(f"Mask shape {arr.shape} != ({n_rows}, {n_features}): {path}")
    return arr.astype(float) != 0


# -----------------------------------------------------------------------------
# Imputers (fit on train only; transform takes the test matrix with NaN at masked cells)
# -----------------------------------------------------------------------------
class MeanMedianImputer:
    def __init__(self, strategy: str):
        self.strategy = strategy

    def fit(self, x):
        self.fill_ = np.mean(x, axis=0) if self.strategy == "mean" else np.median(x, axis=0)
        return self

    def transform(self, x):
        out = x.copy()
        rr, cc = np.where(~np.isfinite(out))
        out[rr, cc] = self.fill_[cc]
        return out


class KNNImputer:
    """Vectorized version of the earlier kNN script (same distance and fill rule)."""

    def __init__(self, k=5, batch=256, ties="all"):
        if ties not in ("all", "first"):
            raise ValueError(f"ties must be 'all' or 'first', got {ties!r}")
        self.k, self.batch, self.ties = k, batch, ties

    def fit(self, x):
        self.raw_ = x
        self.mean_ = x.mean(axis=0)
        sd = x.std(axis=0, ddof=0)
        self.sd_ = np.where(sd > 0, sd, 1.0)
        self.z_ = (x - self.mean_) / self.sd_
        self.z_sq_ = self.z_ ** 2
        return self

    def transform(self, x):
        missing = ~np.isfinite(x)
        out = x.copy()
        k = min(self.k, len(self.raw_))
        for start in range(0, len(x), self.batch):
            sl = slice(start, start + self.batch)
            miss = missing[sl]
            rows = np.flatnonzero(miss.any(axis=1))
            if rows.size == 0:
                continue
            obs = (~miss[rows]).astype(float)
            t = np.where(miss[rows], 0.0, (x[sl][rows] - self.mean_) / self.sd_)
            n_obs = obs.sum(axis=1)
            # sum over observed j of (t_j - z_j)^2, for every train row
            d2 = ((obs * t * t).sum(axis=1)[:, None]
                  - 2.0 * (obs * t) @ self.z_.T
                  + obs @ self.z_sq_.T)
            d2 = np.maximum(d2, 0.0) / np.maximum(n_obs, 1.0)[:, None]
            if self.ties == "all":
                # every train row within the k-th smallest distance (ties included);
                # the small tolerance absorbs floating-point noise of the expansion above
                kth = np.partition(d2, k - 1, axis=1)[:, k - 1:k]
                near = (d2 <= kth + 1e-9 * (1.0 + kth)).astype(float)
                fill = (near @ self.raw_) / near.sum(axis=1, keepdims=True)
            else:
                # stable sort: ties go to the earlier train row (reproducible)
                nbr = np.argsort(d2, axis=1, kind="stable")[:, :k]
                fill = self.raw_[nbr].mean(axis=1)
            fill[n_obs == 0] = self.mean_
            block = out[sl]
            sub = block[rows]
            sub[miss[rows]] = fill[miss[rows]]
            block[rows] = sub
            out[sl] = block
        return out


class ChainedImputer:
    """Train-only chained-equation imputer (MICE with BayesianRidge, or MissForest)."""

    def __init__(self, make_model, init="mean", standardize=False, max_iter=10, tol=1e-3,
                 stop="sklearn"):
        self.make_model, self.init, self.standardize = make_model, init, standardize
        self.max_iter, self.tol, self.stop = max_iter, tol, stop
        self.sampling = False

    def fit(self, x):
        d = x.shape[1]
        if self.standardize:
            self.mu_ = x.mean(axis=0)
            sd = x.std(axis=0, ddof=0)
            self.sd_ = np.where(sd > 0, sd, 1.0)
        else:
            self.mu_, self.sd_ = np.zeros(d), np.ones(d)
        z = (x - self.mu_) / self.sd_
        self.fill_ = z.mean(axis=0) if self.init == "mean" else np.median(z, axis=0)
        self.models_ = []
        for j in range(d):
            others = [c for c in range(d) if c != j]
            self.models_.append(self.make_model(j).fit(z[:, others], z[:, j]))
        return self

    def transform(self, x, rng=None):
        """rng given and self.sampling: draw each update from the predictive normal
        and run all max_iter rounds (IterativeImputer(sample_posterior=True))."""
        sample = self.sampling and rng is not None
        z = (x - self.mu_) / self.sd_
        missing = ~np.isfinite(z)
        work = z.copy()
        rr, cc = np.where(missing)
        work[rr, cc] = self.fill_[cc]
        if not missing.any():
            return work * self.sd_ + self.mu_
        d = x.shape[1]
        # fewest missing first; MissForest keeps the earlier script's (default) sort
        order = (np.argsort(missing.sum(axis=0), kind="stable") if self.stop == "sklearn"
                 else np.argsort(missing.sum(axis=0)))
        observed_max = np.abs(z[~missing]).max() if (~missing).any() else 1.0
        for _ in range(self.max_iter):
            old = work.copy()
            for j in order:
                rows = missing[:, j]
                if rows.any():
                    others = [c for c in range(d) if c != j]
                    if sample:
                        mu, sd = self.models_[j].predict(work[rows][:, others], return_std=True)
                        work[rows, j] = mu + np.maximum(sd, 0.0) * rng.standard_normal(mu.shape)
                    else:
                        work[rows, j] = self.models_[j].predict(work[rows][:, others])
            if sample:                      # no early stopping when sampling (as in sklearn)
                continue
            if self.stop == "sklearn":      # IterativeImputer's criterion
                if np.abs(work - old).max() < self.tol * observed_max:
                    break
            else:                           # MissForest-style relative change on missing cells
                a, b = old[missing], work[missing]
                den = float(np.mean(a * a))
                change = float(np.mean((b - a) ** 2)) / (den if den > 1e-12 else 1.0)
                if change < self.tol:
                    break
        return work * self.sd_ + self.mu_


def build_imputer(method, args, seed):
    if method in ("mean", "median"):
        return MeanMedianImputer(method)
    if method == "knn":
        return KNNImputer(k=args.k, batch=args.knn_batch, ties=args.knn_ties)
    if method == "mice":
        imp = ChainedImputer(lambda j: BayesianRidge(), init="mean", standardize=True,
                             max_iter=args.mice_max_iter, tol=args.mice_tol, stop="sklearn")
        imp.sampling = args.mice_samples > 0
        return imp
    if method == "missforest":
        return ChainedImputer(
            lambda j: RandomForestRegressor(
                n_estimators=args.rf_estimators, max_depth=args.rf_max_depth,
                min_samples_leaf=args.rf_min_samples_leaf,
                random_state=seed + int(j), n_jobs=args.n_jobs),
            init="median", standardize=False,
            max_iter=args.missforest_max_iter, tol=args.missforest_tol, stop="missforest")
    raise ValueError(method)


# -----------------------------------------------------------------------------
# Metrics (same definitions and column names as the DDPM inference script)
# -----------------------------------------------------------------------------
def masked_metrics(pred, true, mask):
    mask = np.asarray(mask, dtype=bool)
    if mask.sum() == 0:
        return math.nan, math.nan, 0, 0.0, 0.0
    v = (np.asarray(pred, float) - np.asarray(true, float))[mask]
    sse, sae = float(np.square(v).sum()), float(np.abs(v).sum())
    return sse / v.size, sae / v.size, int(v.size), sse, sae


def clip_values(x, dataname, features):
    out = x.copy()
    for j, f in enumerate(features):
        lo, hi = RANGES.get(dataname, {}).get(f, (None, None))
        out[:, j] = np.clip(out[:, j], -np.inf if lo is None else lo, np.inf if hi is None else hi)
    return out



def out_dir_for(args, seed, dataname, method, rate, mask_type):
    return args.output_root / f"seed{seed}" / dataname / method / f"rate{rate}" / mask_type


def run_setting(dataname, method, imputer, fit_seconds, rate, mask_type, mdir, test_df,
                features, x_train, x_test, args, seed):
    out_dir = out_dir_for(args, seed, dataname, method, rate, mask_type)
    if args.skip_existing and (out_dir / "metrics_summary.json").exists():
        print(f"  [SKIP] {out_dir}")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    n_samples = args.mice_samples if (method == "mice" and args.mice_samples > 0) else 0

    eval_mean = x_train.mean(axis=0)
    eval_std = x_train.std(axis=0, ddof=0)
    eval_std = np.where(eval_std < 1e-12, 1.0, eval_std)
    true_z = (x_test - eval_mean) / eval_std

    sample_rows, feature_rows = [], []
    pooled = dict(z_sse=0.0, z_sae=0.0, raw_sse=0.0, raw_sae=0.0, n=0)
    for idx in range(args.mask_count):
        mpath = mdir / f"test_mask_{idx}.npy"
        if not mpath.exists():
            raise FileNotFoundError(f"Test mask not found: {mpath}")
        mask = load_mask(mpath, len(x_test), len(features))
        pd.DataFrame(mask.astype(np.uint8), columns=features).to_csv(
            out_dir / f"test_mask_{idx}.csv", index=False)
        x_masked = x_test.copy()
        x_masked[mask] = np.nan

        for sample_idx in range(max(n_samples, 1)):
            # same per-sample seed layout as the DDPM inference script
            sample_seed = (int(seed) + rate * 1_000_000 + MASK_TYPE_ORDER[mask_type] * 100_000
                           + idx * 1_000 + sample_idx)
            t0 = time.perf_counter()
            if n_samples:
                pred = imputer.transform(x_masked, rng=np.random.default_rng(sample_seed))
            else:
                pred = imputer.transform(x_masked)
            seconds = time.perf_counter() - t0
            if args.clip_imputed:
                pred = clip_values(pred, dataname, features)
            pred = np.where(mask, pred, x_test)          # observed cells stay exactly GT
            if not np.isfinite(pred).all():
                raise RuntimeError(f"{method} produced NaN/Inf: {dataname} rate{rate}/{mask_type} "
                                   f"mask {idx} sample {sample_idx}")

            imputed_df = test_df.copy()
            for j, col in enumerate(features):
                imputed_df[col] = pred[:, j]
            name = (f"test_imputed_{idx}_sample_{sample_idx}.csv" if n_samples
                    else f"test_imputed_{idx}.csv")
            imputed_path = out_dir / name
            imputed_df.to_csv(imputed_path, index=False)

            pred_z = (pred - eval_mean) / eval_std
            z_mse, z_mae, count, z_sse, z_sae = masked_metrics(pred_z, true_z, mask)
            raw_mse, raw_mae, _, raw_sse, raw_sae = masked_metrics(pred, x_test, mask)
            pooled["z_sse"] += z_sse; pooled["z_sae"] += z_sae
            pooled["raw_sse"] += raw_sse; pooled["raw_sae"] += raw_sae; pooled["n"] += count
            row_seed = sample_seed if n_samples else seed
            sample_rows.append({
                "Mask Index": idx, "Sample Index": sample_idx, "Seed": row_seed,
                "Masked Numeric Cells": count, "Realized Missing Ratio": float(mask.mean()),
                "MSE (Train Z-Score)": z_mse, "MAE (Train Z-Score)": z_mae,
                "MSE (Raw Units)": raw_mse, "MAE (Raw Units)": raw_mae,
                "MSE (Model Scale)": z_mse, "MAE (Model Scale)": z_mae,
                "Transform Runtime": seconds, "Imputed File": str(imputed_path),
            })
            for j, f in enumerate(features):
                m = mask[:, [j]]
                fz = masked_metrics(pred_z[:, [j]], true_z[:, [j]], m)
                fr = masked_metrics(pred[:, [j]], x_test[:, [j]], m)
                feature_rows.append({
                    "Mask Index": idx, "Sample Index": sample_idx, "Seed": row_seed, "Feature": f,
                    "Masked Cells": fz[2], "MSE (Train Z-Score)": fz[0], "MAE (Train Z-Score)": fz[1],
                    "MSE (Raw Units)": fr[0], "MAE (Raw Units)": fr[1],
                })
            tag = f" sample {sample_idx}" if n_samples else ""
            print(f"  [seed{seed} {method} {mask_type} rate{rate} mask {idx:02d}{tag}] "
                  f"ratio={mask.mean():.4f} MSE(z)={z_mse:.6f} MAE(z)={z_mae:.6f} ({seconds:.2f}s)")

    sample_df = pd.DataFrame(sample_rows)
    sample_df.to_csv(out_dir / "metrics_per_sample.csv", index=False)
    feat_df = pd.DataFrame(feature_rows)
    feat_df.to_csv(out_dir / "metrics_per_feature_sample.csv", index=False)

    metric_cols = ["MSE (Train Z-Score)", "MAE (Train Z-Score)", "MSE (Raw Units)",
                   "MAE (Raw Units)", "MSE (Model Scale)", "MAE (Model Scale)"]
    agg = {"Samples": ("Sample Index", "count"),
           "Masked Numeric Cells": ("Masked Numeric Cells", "first"),
           "Realized Missing Ratio": ("Realized Missing Ratio", "first")}
    for c in metric_cols:
        agg[f"Mean {c}"] = (c, "mean")
        agg[f"STD {c}"] = (c, lambda v: v.std(ddof=0))
    per_mask = sample_df.groupby("Mask Index", as_index=False).agg(**agg)
    per_mask.to_csv(out_dir / "metrics_per_mask.csv", index=False)

    fagg = {"Number of Runs": ("MSE (Train Z-Score)", "count")}
    for c in ["MSE (Train Z-Score)", "MAE (Train Z-Score)", "MSE (Raw Units)", "MAE (Raw Units)"]:
        fagg[f"Mean {c}"] = (c, "mean")
        fagg[f"STD {c}"] = (c, lambda v: v.std(ddof=0))
    fagg["Total Masked Cells Across Runs"] = ("Masked Cells", "sum")
    feat_df.groupby("Feature", as_index=False).agg(**fagg).to_csv(
        out_dir / "metrics_feature_summary.csv", index=False)

    n = max(pooled["n"], 1)
    summary = {
        "Dataset": dataname, "Mask Type": mask_type, "Rate": rate, "Scaler": "standard",
        "Sampler": method, "Seed": seed, "Number of Masks": args.mask_count,
        "Samples per Mask": max(n_samples, 1), "Total Sampling Runs": len(sample_df),
        "Clip Imputed": bool(args.clip_imputed), "Fit Runtime": fit_seconds,
    }
    for c in metric_cols:
        summary[f"Mean {c}"] = float(sample_df[c].mean())
        summary[f"STD {c}"] = float(sample_df[c].std(ddof=0))
    summary["Mean Within-Mask Sampling STD MSE (Train Z-Score)"] = float(
        per_mask["STD MSE (Train Z-Score)"].mean())
    summary["Mean Within-Mask Sampling STD MAE (Train Z-Score)"] = float(
        per_mask["STD MAE (Train Z-Score)"].mean())
    summary.update({
        "Pooled MSE (Train Z-Score)": pooled["z_sse"] / n, "Pooled MAE (Train Z-Score)": pooled["z_sae"] / n,
        "Pooled MSE (Raw Units)": pooled["raw_sse"] / n, "Pooled MAE (Raw Units)": pooled["raw_sae"] / n,
        "Pooled MSE (Model Scale)": pooled["z_sse"] / n, "Pooled MAE (Model Scale)": pooled["z_sae"] / n,
        "Total Masked Numeric Cell Evaluations": pooled["n"],
    })
    pd.DataFrame([summary]).to_csv(out_dir / "metrics_summary.csv", index=False)
    (out_dir / "metrics_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def main():
    args = parse_args()
    rates = [int(round(r * 100)) if r <= 1 else int(round(r)) for r in args.rates]
    seeds = list(dict.fromkeys(args.seeds))
    for dataname in args.datanames:
        train_df, test_df, features, x_train, x_test = load_dataset(args.datasets_root, dataname)
        print("=" * 72)
        print(f"Dataset : {dataname} | train={len(x_train)} test={len(x_test)} features={len(features)}")
        print(f"Methods : {args.methods} | seeds: {seeds} | settings: {args.mask_types} x {rates}")
        print("=" * 72)
        for method in args.methods:
            # deterministic methods: compute for the first seed, copy to the others
            run_seeds = seeds[:1] if method in DETERMINISTIC else seeds
            imputer, fit_seconds = None, 0.0
            for seed in run_seeds:
                if imputer is None or method == "missforest":      # MissForest: refit per seed
                    t0 = time.perf_counter()
                    imputer = build_imputer(method, args, seed).fit(x_train)
                    fit_seconds = time.perf_counter() - t0
                    print(f"[FIT] {dataname} {method} seed{seed}: {fit_seconds:.2f}s")
                for mask_type in args.mask_types:
                    for rate in rates:
                        mdir = mask_dir_for(args.datasets_root, dataname, rate, mask_type)
                        run_setting(dataname, method, imputer, fit_seconds, rate, mask_type, mdir,
                                    test_df, features, x_train, x_test, args, seed)
            if method in DETERMINISTIC:
                src = args.output_root / f"seed{seeds[0]}" / dataname / method
                for seed in seeds[1:]:
                    dst = args.output_root / f"seed{seed}" / dataname / method
                    shutil.copytree(src, dst, dirs_exist_ok=True)
                    print(f"[COPY] {method} is deterministic: {src} -> {dst}")
    print("\nAll requested baseline runs completed.")


if __name__ == "__main__":
    main()