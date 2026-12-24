#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Shared configuration and helpers for the imputation evaluation scripts.

Result layout read by every script (same for all methods):

    <root>/seed<S>/<dataset>/<method>/rate<R>/<MASK>/
        test_mask_<i>.csv                       1 = artificially masked cell
        test_imputed_<i>.csv                    single-imputation methods
        test_imputed_<i>_sample_<j>.csv         multi-sample methods (DDPM, ...)

Ground truth is datasets/<dataset>/test.csv; train-set statistics come from
datasets/<dataset>/train.csv. Observed cells (mask = 0) always use the ground
truth; only masked cells use a method's prediction.

Aggregation used by every metric:
    mask level  ->  seed level (mean over the masks of one training seed)
                ->  final      (mean and SD over the training seeds)
"""

from __future__ import annotations

import argparse
import math
import re
import warnings
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

# -----------------------------------------------------------------------------
# Dataset configuration
# -----------------------------------------------------------------------------

# Valid score ranges. A 1-tuple (lo,) means "no upper bound" (ANIMALS, VEG).
RANGES = {
    "adni": {
        "MMSCORE": (0, 30), "LIMMTOTAL": (0, 25),
        "AVTOT1": (0, 15), "AVTOT2": (0, 15),
        "AVTOT3": (0, 15), "AVTOT4": (0, 15),
        "AVTOT5": (0, 15), "TRABSCOR": (0, 300),
        "LDELTOTAL": (0, 25), "AVDEL30MIN": (0, 15),
        "FAQTOTAL": (0, 30), "MOCA": (0, 30),
        "CDRSB": (0, 18), "TOTSCORE": (0, 70),
        "ADASQ4SCORE": (0, 10), "ADASQ13SCORE": (0, 5),
    },
    "naccmmse": {
        "CDRSUM": (0, 18), "FAQ": (0, 30), "NACCMMSE": (0, 30),
        "LOGIMEM": (0, 25), "MEMUNITS": (0, 25), "DIGIF": (0, 12),
        "DIGIFLEN": (0, 8), "DIGIB": (0, 12), "DIGIBLEN": (0, 8),
        "ANIMALS": (0,), "VEG": (0,), "TRAILA": (0, 150),
        "TRAILB": (0, 300), "WAIS": (0, 93), "BOSTON": (0, 30),
    },
    "naccmoca": {
        "CDRSUM": (0, 18), "FAQ": (0, 30), "UDSBENTC": (0, 17),
        "UDSBENTD": (0, 17), "ANIMALS": (0,), "VEG": (0,),
        "TRAILA": (0, 150), "TRAILB": (0, 300), "UDSVERTN": (0, 80),
        "MOCATOTS": (0, 30), "CRAFTVRS": (0, 44), "DIGFORCT": (0, 14),
        "DIGFORSL": (0, 9), "DIGBACCT": (0, 14), "DIGBACLS": (0, 8),
        "CRAFTDVR": (0, 44), "MINTTOTW": (0, 32),
    },
    "oasis": {
        "MMSE": (0, 30), "CDRSUM": (0, 18), "PSY019": (0, 29),
        "PSY021": (0, 48), "ANIMALS": (0,), "VEG": (0,),
        "mentcont": (0, 9), "digsym": (0, 93), "tma": (0, 180),
        "tmb": (0, 180), "lettnum": (0, 21), "simon": (0, 100),
        "udsbentc": (0, 17), "udsbentd": (0, 17), "udsverfc": (0, 40),
        "udsverlc": (0, 40), "craftvrs": (0, 44), "crafturs": (0, 25),
        "craftdvr": (0, 44), "craftdre": (0, 25), "mocatots": (0, 30),
        "FAQ": (0, 30),
    },
}
FEATURES = {ds: list(r) for ds, r in RANGES.items()}
DATASETS = list(RANGES)

# Score resolution; every feature not listed is an integer score.
ROUND_STEP = {"CDRSB": 0.5, "CDRSUM": 0.5, "TOTSCORE": 1 / 3, "TOTAL13": 1 / 3,
              "simon": 1 / 6}
# Explicit valid values take precedence over the step.
SPECIAL_VALID_VALUES = {
    "DIGFORSL": {0, *range(3, 10)},
    "DIGBACLS": {0, *range(2, 9)},
    "CDRSUM": {x / 2 for x in range(37)} - {16.5, 17.5},
    "CDRSB": {x / 2 for x in range(37)} - {16.5, 17.5},
}

SUBJECT_COLUMNS = {
    "adni": ["PTID", "RID"],
    "naccmmse": ["NACCID"],
    "naccmoca": ["NACCID"],
    "oasis": ["OASISID", "subject_id", "Subject", "participant_id"],
}
DX_COLUMN = {"adni": "DX", "naccmmse": "NACCUDSD", "naccmoca": "NACCUDSD",
             "oasis": "dx1"}

# Default method directories and display labels (order = table order).
DEFAULT_METHODS = ["ddpm", "remasker", "missforest", "mice", "knn",
                   "mean", "median"]
METHOD_LABELS = {
    "ddpm": "DDPM", "ddpm_full": "DDPM (1000)", "ddpm_ddim100": "DDPM", "remasker": "ReMasker",
    "knn": "kNN", "mice": "MICE", "missforest": "MissForest",
    "mean": "Mean", "median": "Median",
}
RATES = [25, 50, 75]
MECHANISMS = ["MCAR", "MAR", "MNAR"]
SEEDS = [42, 43, 44]
N_MASKS = 10

IMPUTED_RE = re.compile(r"^test_imputed_(\d+)(?:_sample_(\d+))?\.csv$")


def method_label(method: str) -> str:
    return METHOD_LABELS.get(method, method)


def feature_range(dataset: str, feature: str) -> tuple[float | None, float | None]:
    r = RANGES[dataset].get(feature)
    if r is None:
        return None, None
    if isinstance(r, (int, float)):
        return float(r), None
    r = tuple(r)
    lo = float(r[0]) if len(r) > 0 else None
    hi = float(r[1]) if len(r) > 1 else None
    return lo, hi


# -----------------------------------------------------------------------------
# Clinical rounding (used by the "rounded" evaluation variant)
# -----------------------------------------------------------------------------


def _snap_to_set(x: np.ndarray, valid: set) -> np.ndarray:
    """Nearest valid value; an exact tie goes to the larger value."""
    vals = np.array(sorted(valid), dtype=float)
    out = x.copy()
    ok = np.isfinite(x)
    pos = np.clip(np.searchsorted(vals, x[ok]), 1, len(vals) - 1)
    lo, hi = vals[pos - 1], vals[pos]
    out[ok] = np.where(np.abs(hi - x[ok]) <= np.abs(x[ok] - lo), hi, lo)
    out[ok] = np.clip(out[ok], vals[0], vals[-1])
    return out


def round_clinical(x: np.ndarray, dataset: str, feature: str,
                   clip: bool = True) -> np.ndarray:
    """Clip to the valid range (optional), then snap to the score resolution.

    Grid rounding: nearest multiple of the step, exact half-steps away from 0.
    """
    x = np.asarray(x, dtype=float).copy()
    lo, hi = feature_range(dataset, feature)
    if clip and (lo is not None or hi is not None):
        x = np.clip(x, -np.inf if lo is None else lo, np.inf if hi is None else hi)
    if feature in SPECIAL_VALID_VALUES:
        return _snap_to_set(x, SPECIAL_VALID_VALUES[feature])
    step = ROUND_STEP.get(feature, 1.0)
    q = np.round(x / step, 9)  # guard against 1/3 floating error
    return np.sign(q) * np.floor(np.abs(q) + 0.5) * step


def apply_rounding(values: np.ndarray, mask: np.ndarray, dataset: str,
                   features: list[str], rounding: str, clip: bool = True) -> np.ndarray:
    """Return a copy where MASKED cells are clinically rounded ("rounded")."""
    if rounding == "raw":
        return values
    if rounding != "rounded":
        raise ValueError(f"Unknown rounding: {rounding}")
    out = values.copy()
    for j, feature in enumerate(features):
        rows = mask[:, j]
        if rows.any():
            out[rows, j] = round_clinical(values[rows, j], dataset, feature, clip)
    return out


# -----------------------------------------------------------------------------
# Data loading
# -----------------------------------------------------------------------------


def numeric_matrix(frame: pd.DataFrame, columns: list[str]) -> np.ndarray:
    return (frame.reindex(columns=columns)
            .apply(pd.to_numeric, errors="coerce")
            .to_numpy(dtype=float))


@dataclass
class DatasetContext:
    name: str
    features: list[str]
    test: pd.DataFrame
    gt: np.ndarray              # (n, p) raw ground truth, NaN = originally missing
    mu: np.ndarray              # train mean per feature
    sd: np.ndarray              # train SD per feature (ddof=0)
    subjects: np.ndarray        # subject id per test row
    subject_column: str
    dx: pd.Series | None
    complete_rows: np.ndarray   # rows whose GT has no missing feature
    mask_cache: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return self.gt.shape[0]

    def z(self, x: np.ndarray) -> np.ndarray:
        """Train z-score (the scale used for all distance metrics)."""
        return (x - self.mu) / self.sd


def load_dataset(name: str, datasets_root: Path) -> DatasetContext:
    features = FEATURES[name]
    test_path = datasets_root / name / "test.csv"
    train_path = datasets_root / name / "train.csv"
    test = pd.read_csv(test_path, low_memory=False).reset_index(drop=True)
    train = pd.read_csv(train_path, low_memory=False)
    missing = [f for f in features if f not in test.columns or f not in train.columns]
    if missing:
        raise KeyError(f"{name}: features missing in test/train.csv: {missing}")

    gt = numeric_matrix(test, features)
    tr = numeric_matrix(train, features)
    mu = np.nanmean(tr, axis=0)
    sd = np.nanstd(tr, axis=0, ddof=0)
    sd = np.where(np.isfinite(sd) & (sd > 0), sd, 1.0)

    subject_column = next((c for c in SUBJECT_COLUMNS[name] if c in test.columns), None)
    if subject_column is None:
        warnings.warn(f"{name}: no subject id column found; using row index "
                      "(C2ST grouping will then be per row)")
        subjects = np.arange(len(test)).astype(str)
        subject_column = "[row]"
    else:
        subjects = (test[subject_column].astype("string").str.strip()
                    .str.replace(r"\.0+$", "", regex=True).fillna("[NA]").to_numpy())

    dx_col = DX_COLUMN[name]
    dx = test[dx_col] if dx_col in test.columns else None

    return DatasetContext(
        name=name, features=features, test=test, gt=gt, mu=mu, sd=sd,
        subjects=subjects, subject_column=subject_column, dx=dx,
        complete_rows=np.isfinite(gt).all(axis=1),
    )


def setting_dir(root: Path, seed: int, dataset: str, method: str,
                rate: int, mech: str) -> Path:
    return root / f"seed{seed}" / dataset / method / f"rate{rate}" / mech


@lru_cache(maxsize=4096)
def _read_mask_csv(path: str, columns: tuple[str, ...]) -> np.ndarray:
    frame = pd.read_csv(path)
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise KeyError(f"{path}: mask lacks columns {missing}")
    values = frame[list(columns)].to_numpy(dtype=float)
    if not np.isin(values[np.isfinite(values)], [0.0, 1.0]).all():
        raise ValueError(f"{path}: mask must be 0/1")
    return values == 1.0


def load_mask(ctx: DatasetContext, root: Path, seed: int, rate: int, mech: str,
              idx: int, methods: list[str], method: str | None = None) -> np.ndarray:
    """Masked cells (True) for one mask.

    The mask stored next to `method` is used if present; otherwise the first
    method directory that has it. All copies must agree (checked once each).
    """
    key = (seed, rate, mech, idx)
    candidates = ([method] if method else []) + [m for m in methods if m != method]
    found = None
    for m in candidates:
        p = setting_dir(root, seed, ctx.name, m, rate, mech) / f"test_mask_{idx}.csv"
        if p.is_file():
            found = p
            break
    if found is None:
        raise FileNotFoundError(f"No test_mask_{idx}.csv for seed{seed}/{ctx.name}/"
                                f"rate{rate}/{mech} in any of {candidates}")
    mask = _read_mask_csv(str(found), tuple(ctx.features))
    if mask.shape[0] != ctx.n:
        raise ValueError(f"{found}: {mask.shape[0]} rows, test.csv has {ctx.n}")
    ref = ctx.mask_cache.get(key)
    if ref is None:
        ctx.mask_cache[key] = mask
    elif not np.array_equal(ref, mask):
        raise ValueError(f"{found} differs from the mask of another method "
                         f"for seed{seed}/rate{rate}/{mech}/mask {idx}")
    return mask


def find_imputed(dir_: Path, idx: int) -> dict[int, Path]:
    """sample index -> file for one mask (single-imputation files get index 0)."""
    out: dict[int, Path] = {}
    if not dir_.is_dir():
        return out
    for path in dir_.glob(f"test_imputed_{idx}*.csv"):
        m = IMPUTED_RE.fullmatch(path.name)
        if not m or int(m.group(1)) != idx:
            continue
        sample = int(m.group(2)) if m.group(2) is not None else 0
        if sample in out:
            raise ValueError(f"Duplicate result for mask {idx}, sample {sample} in {dir_}")
        out[sample] = path
    return dict(sorted(out.items()))


@lru_cache(maxsize=256)
def _read_imputed(path: str, columns: tuple[str, ...]) -> np.ndarray:
    frame = pd.read_csv(path, low_memory=False)
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise KeyError(f"{path}: imputed file lacks columns {missing}")
    return numeric_matrix(frame, list(columns))


def load_imputed(ctx: DatasetContext, paths: dict[int, Path], mask: np.ndarray,
                 max_observed_mismatch: float = 0.01) -> np.ndarray:
    """(samples, n, p) completed tables: GT where observed, prediction where masked.

    Row alignment is checked on observed cells: they must equal test.csv.
    """
    out = []
    for sample, path in paths.items():
        pred = _read_imputed(str(path), tuple(ctx.features))
        if pred.shape != ctx.gt.shape:
            raise ValueError(f"{path}: shape {pred.shape} != test.csv {ctx.gt.shape}")
        observed = ~mask & np.isfinite(ctx.gt)
        same = np.isclose(pred[observed], ctx.gt[observed], atol=1e-3, rtol=1e-5)
        bad = float((~same).mean()) if same.size else 0.0
        if bad > max_observed_mismatch:
            raise ValueError(f"{path}: {bad:.1%} of observed cells differ from test.csv "
                             "(row order or mask mismatch?)")
        if bad > 0:
            warnings.warn(f"{path}: {bad:.3%} observed cells differ from test.csv; "
                          "GT is used for observed cells")
        completed = ctx.gt.copy()
        completed[mask] = pred[mask]
        out.append(completed)
    return np.stack(out)


def variants(samples: np.ndarray) -> dict[str, np.ndarray]:
    """Evaluation modes for one run.

    single      one imputation (single-imputation methods)
    draw_avg    every draw evaluated separately, metric averaged over draws
    score_mean  draws averaged per cell first, then evaluated once
    Rounding (if any) is applied after this step, so score_mean is rounded
    after averaging.
    """
    if len(samples) == 1:
        return {"single": samples}
    return {"draw_avg": samples, "score_mean": samples.mean(axis=0, keepdims=True)}


def eval_mask(ctx: DatasetContext, mask: np.ndarray) -> np.ndarray:
    """Masked cells that have a ground truth (the cells every metric scores)."""
    return mask & np.isfinite(ctx.gt)


def missing_predictions(ctx: DatasetContext, samples: np.ndarray, mask: np.ndarray) -> int:
    m = eval_mask(ctx, mask)
    return int((~np.isfinite(samples[:, m])).sum())


# -----------------------------------------------------------------------------
# Iteration over all runs
# -----------------------------------------------------------------------------


@dataclass
class Run:
    seed: int
    dataset: str
    method: str
    rate: int
    mechanism: str
    mask_index: int
    mask: np.ndarray
    samples: np.ndarray         # (S, n, p) completed, raw units
    files: list[str]

    @property
    def keys(self) -> dict:
        return {"dataset": self.dataset, "method": self.method,
                "method_label": method_label(self.method), "seed": self.seed,
                "rate": self.rate, "mechanism": self.mechanism,
                "mask": self.mask_index, "n_samples": len(self.samples)}


def iter_runs(ctx: DatasetContext, args, skipped: list[dict]):
    """Yield every (seed, setting, mask, method) run that exists on disk."""
    root = Path(args.root)
    for seed in args.seeds:
        for rate in args.rates:
            for mech in args.mechanisms:
                for idx in range(args.n_masks):
                    for method in args.methods:
                        dir_ = setting_dir(root, seed, ctx.name, method, rate, mech)
                        where = f"seed{seed}/{ctx.name}/{method}/rate{rate}/{mech}/mask{idx}"
                        paths = find_imputed(dir_, idx)
                        if not paths:
                            skipped.append({"run": where, "reason": "no imputed file"})
                            continue
                        try:
                            mask = load_mask(ctx, root, seed, rate, mech, idx,
                                             args.methods, method)
                            samples = load_imputed(ctx, paths, mask)
                        except Exception as exc:  # report and keep going
                            skipped.append({"run": where, "reason": str(exc)})
                            print(f"[SKIP] {where}: {exc}", flush=True)
                            continue
                        yield Run(seed, ctx.name, method, rate, mech, idx, mask,
                                  samples, [str(p) for p in paths.values()])


# -----------------------------------------------------------------------------
# Aggregation: mask -> seed -> final
# -----------------------------------------------------------------------------


def aggregate(per_mask: pd.DataFrame, group_keys: list[str], metrics: list[str],
              n_masks: int, n_seeds: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aggregate per-mask values (one row per seed x mask).

    per_seed: for each seed, mean and SD (ddof=1) over its masks
              (``complete`` = all masks present).
    summary : ``<m>``         = mean over all seed x mask runs (= mean of the
                                seed means when every seed has all masks);
              ``<m>_sd``      = SD (ddof=1) over all seed x mask runs. This is
                                the SD shown in the report: it keeps both the
                                mask-to-mask and the seed-to-seed variation;
              ``<m>_sd_seed`` = SD (ddof=1) of the per-seed means (seed robustness);
              ``<m>_sd_mask`` = pooled within-seed SD over masks,
                                sqrt(mean of the per-seed variances).
              ``complete``    = all seeds present and each seed has all masks.
    """
    if per_mask.empty:
        return pd.DataFrame(), pd.DataFrame()
    seed_keys = group_keys + ["seed"]
    g = per_mask.groupby(seed_keys, dropna=False, sort=True)
    seed_parts = []
    for m in metrics:
        seed_parts.append(g[m].mean().rename(m))
        seed_parts.append(g[m].std(ddof=1).rename(f"{m}_sd"))
    per_seed = pd.concat(seed_parts, axis=1)
    per_seed["n_masks"] = g["mask"].nunique()
    per_seed["n_valid_masks"] = g[metrics[0]].count()
    per_seed["complete"] = per_seed["n_valid_masks"] == n_masks
    per_seed = per_seed.reset_index()

    g_all = per_mask.groupby(group_keys, dropna=False, sort=True)
    g_seed = per_seed.groupby(group_keys, dropna=False, sort=True)
    parts = []
    for m in metrics:
        parts.append(g_all[m].mean().rename(m))
        parts.append(g_all[m].std(ddof=1).rename(f"{m}_sd"))
        parts.append(g_seed[m].std(ddof=1).rename(f"{m}_sd_seed"))
        var_within = per_seed[f"{m}_sd"] ** 2
        parts.append(np.sqrt(var_within.groupby(
            [per_seed[k] for k in group_keys], dropna=False, sort=True).mean())
            .rename(f"{m}_sd_mask"))
    summary = pd.concat(parts, axis=1)
    summary["n_seeds"] = g_seed["seed"].nunique()
    summary["n_runs"] = g_all[metrics[0]].count()
    summary["min_masks_per_seed"] = g_seed["n_valid_masks"].min()
    summary["complete"] = (summary["n_seeds"] == n_seeds) & \
        (summary["min_masks_per_seed"] == n_masks)
    return per_seed, summary.reset_index()


def save_tables(out_dir: Path, name: str, per_mask: pd.DataFrame,
                per_seed: pd.DataFrame, summary: pd.DataFrame,
                skipped: list[dict], compress_per_mask: bool = False) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    if compress_per_mask:
        per_mask.to_csv(out_dir / f"{name}_per_mask.csv.gz", index=False,
                        compression="gzip")
    else:
        per_mask.to_csv(out_dir / f"{name}_per_mask.csv", index=False)
    per_seed.to_csv(out_dir / f"{name}_per_seed.csv", index=False)
    summary.to_csv(out_dir / f"{name}_summary.csv", index=False)
    pd.DataFrame(skipped, columns=["run", "reason"]).to_csv(
        out_dir / f"{name}_skipped.csv", index=False)
    n_incomplete = int((~summary["complete"]).sum()) if "complete" in summary else 0
    print(f"[SAVE] {out_dir}/{name}_*.csv  (summary rows={len(summary)}, "
          f"incomplete={n_incomplete}, skipped runs={len(skipped)})")


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------


def add_common_args(p: argparse.ArgumentParser, out_name: str) -> None:
    p.add_argument("--root", default="experiments/imputed",
                   help="Directory that contains seed<S>/<dataset>/<method>/...")
    p.add_argument("--datasets-root", default=str(Path(__file__).resolve().parent.parent / "datasets"))
    p.add_argument("--datasets", nargs="+", default=DATASETS, choices=DATASETS)
    p.add_argument("--methods", nargs="+", default=DEFAULT_METHODS)
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--rates", nargs="+", type=int, default=RATES)
    p.add_argument("--mechanisms", nargs="+", default=MECHANISMS)
    p.add_argument("--n-masks", type=int, default=N_MASKS)
    p.add_argument("--out", default=f"evaluation_results/{out_name}")


def warn_once_setup() -> None:
    warnings.simplefilter("once")
    np.seterr(invalid="ignore", divide="ignore")


def nan_if_empty(fn, *a, **k):
    try:
        return fn(*a, **k)
    except (ValueError, ZeroDivisionError):
        return math.nan