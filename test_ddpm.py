#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Impute fixed test masks with a trained conditional DDPM.

Outputs use the same layout and file formats as the other imputation methods:

    <output_root>/seed<S>/<dataname>/<method>/rate<R>/<MASK>/
        test_mask_<i>.csv
        test_imputed_<i>_sample_<j>.csv
        metrics_per_sample.csv
        metrics_per_mask.csv
        metrics_per_feature_sample.csv
        metrics_feature_summary.csv
        metrics_summary.csv / metrics_summary.json

<S> is the training seed of the checkpoint (from its metadata). The noise
schedule (linear / cosine) is read from the metadata as well, and built with
the same function the trainer uses.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from dataset import DATA_DIR, Preprocessor
from model import TransformerDiffusion
from scaling import NumericScaler
# Single source of truth for the noise schedule: must match training exactly.
from train_ddpm import build_diffusion_config, make_sampling_indices

MASK_TYPE_ORDER = {"MCAR": 0, "MAR": 1, "MNAR": 2}


def parse_args():
    p = argparse.ArgumentParser(
        description="Impute fixed test masks with a trained conditional DDPM."
    )
    p.add_argument("--dataname", type=str, default="adni")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument(
        "--mask_type",
        type=str,
        required=True,
        choices=["MCAR", "MAR", "MNAR", "MNAR_logistic_T2"],
    )
    p.add_argument("--ratio", type=float, required=True)
    p.add_argument(
        "--scaler",
        type=str,
        default="standard",
        choices=["standard"],
    )

    # Which checkpoint
    p.add_argument("--checkpoint", type=str, default="")
    p.add_argument(
        "--train_seed",
        type=int,
        default=None,
        help="Training seed in the checkpoint name (..._seed42.pt). "
        "Used only when --checkpoint is not given.",
    )
    p.add_argument(
        "--run_tag",
        type=str,
        default="",
        help="RUN_TAG used at training time (..._seed42_<tag>.pt). "
        "Used only when --checkpoint is not given.",
    )
    p.add_argument("--metadata", type=str, default="")
    p.add_argument("--preprocessor", type=str, default="")

    # Inputs / outputs
    p.add_argument("--mask_root", type=str, default="")
    p.add_argument("--output_root", type=str, default="experiments/imputed")
    p.add_argument(
        "--method_name",
        type=str,
        default="",
        help="Method directory name, next to median/mice/knn. Empty = "
        "'ddpm' for DDIM 100 steps eta 0 (default), 'ddpm_full' for --sampler ddpm, "
        "'ddpm_ddim<steps>[_eta<eta>]' for other DDIM settings.",
    )
    p.add_argument(
        "--sampler",
        type=str,
        default="ddim",
        choices=["ddpm", "ddim"],
        help="ddpm: ancestral sampling over all timesteps. "
        "ddim: DDIM over --sampling_steps timesteps.",
    )
    p.add_argument(
        "--sampling_steps",
        type=int,
        default=100,
        help="Number of DDIM steps (ignored for --sampler ddpm).",
    )
    p.add_argument(
        "--ddim_eta",
        type=float,
        default=0.0,
        help="DDIM stochasticity: 0 = deterministic, 1 = DDPM-like noise.",
    )
    p.add_argument("--mask_count", type=int, default=10)
    p.add_argument("--num_samples", type=int, default=5)
    p.add_argument("--seed", type=int, default=42, help="Sampling seed.")
    p.add_argument("--batch_size", type=int, default=4096)
    p.add_argument(
        "--x0_clip_margin",
        type=float,
        default=0.1,
        help="Clip the predicted x0 at every sampling step to the training "
        "min/max of each feature (model scale), widened by this fraction of "
        "the feature's range. Negative disables x0 clipping.",
    )
    return p.parse_args()


def normalize_mask_type(mask_type: str) -> str:
    x = mask_type.strip().upper()
    if x == "MNAR_LOGISTIC_T2":
        return "MNAR"
    if x not in MASK_TYPE_ORDER:
        raise ValueError(f"Unsupported mask type: {mask_type}")
    return x


def normalize_ratio(value: float) -> tuple[float, int]:
    ratio = float(value)
    if ratio > 1.0:
        ratio /= 100.0
    if not 0.0 < ratio < 1.0:
        raise ValueError(f"Invalid ratio: {value}")
    return ratio, int(round(ratio * 100))


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_device_generator(device: str, seed: int) -> torch.Generator:
    g = torch.Generator(device=torch.device(device))
    g.manual_seed(int(seed))
    return g


def load_state_dict(model, checkpoint_path: Path, device: str) -> None:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    if not isinstance(checkpoint, dict):
        raise TypeError(f"Unsupported checkpoint type: {type(checkpoint).__name__}")
    if "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    elif "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    elif "model" in checkpoint and isinstance(checkpoint["model"], dict):
        state_dict = checkpoint["model"]
    else:
        state_dict = checkpoint

    if state_dict and all(k.startswith("module.") for k in state_dict):
        state_dict = {k[len("module."):]: v for k, v in state_dict.items()}
    model.load_state_dict(state_dict, strict=True)


def resolve_artifacts(args, mask_type: str, ratio_percent: int):
    models_dir = Path(f"saved_models/{args.dataname}")

    if args.checkpoint:
        ckpt = Path(args.checkpoint)
    else:
        name = f"ddpm_{args.dataname}_{args.scaler}_{mask_type}_rate{ratio_percent}"
        if args.train_seed is not None:
            name += f"_seed{args.train_seed}"
        if args.run_tag:
            name += f"_{args.run_tag}"
        ckpt = models_dir / f"{name}.pt"

    if not ckpt.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt}")

    # <stem>_epoch100.pt and <stem>_raw.pt share <stem>'s metadata/preprocessor.
    suffix_pattern = r"(_epoch\d+|_raw)$"
    base_stem = re.sub(suffix_pattern, "", ckpt.stem)

    if args.metadata:
        metadata_path = Path(args.metadata)
    else:
        candidates = [
            ckpt.with_name(f"{ckpt.stem}_metadata.json"),
            ckpt.with_name(f"{base_stem}_metadata.json"),
        ]
        metadata_path = next((x for x in candidates if x.exists()), candidates[-1])

    if not metadata_path.exists():
        raise FileNotFoundError(
            f"Metadata not found: {metadata_path}. "
            "Use --metadata if evaluating a nonstandard checkpoint name."
        )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    if args.preprocessor:
        preprocessor_path = Path(args.preprocessor)
    else:
        candidates = []
        if metadata.get("preprocessor"):
            candidates.append(Path(metadata["preprocessor"]))
        candidates.append(ckpt.with_name(f"{base_stem}_preprocessor.joblib"))
        preprocessor_path = next((x for x in candidates if x.exists()), candidates[-1])

    if not preprocessor_path.exists() and args.preprocessor:
        raise FileNotFoundError(
            f"Explicit preprocessor bundle not found: {preprocessor_path}."
        )

    return ckpt, metadata_path, preprocessor_path, metadata


# -----------------------------------------------------------------------------
# Sampling
# -----------------------------------------------------------------------------


@torch.no_grad()
def conditional_eps(model, x_state, x_observed, mask_float, t_index: int):
    t_batch = torch.full(
        (x_state.shape[0],),
        int(t_index),
        dtype=torch.long,
        device=x_state.device,
    )
    x_cond = mask_float * x_state + (1.0 - mask_float) * x_observed
    return model(x_cond, t_batch, missing_mask=mask_float)


@torch.no_grad()
def sample_conditional_ddpm(
    model,
    x_observed: torch.Tensor,
    mask_float: torch.Tensor,
    diffusion_config,
    timesteps_count: int,
    generator: torch.Generator,
    x0_min: torch.Tensor | None = None,
    x0_max: torch.Tensor | None = None,
):
    """Canonical full-step DDPM sampler with posterior-std noise.

    The posterior mean is written in terms of the predicted x0,
        mean = c0 * x0_hat + ct * x_t,
    which equals the usual epsilon form exactly when x0_hat is not clipped.
    If x0_min/x0_max are given, x0_hat is clipped to them at every step (the
    standard "clip_denoised" of DDPM implementations). Without it, the large
    final betas of the cosine schedule (up to 0.999) amplify small epsilon
    errors ~30x per step and a few cells can diverge.
    """
    x_t = torch.randn(
        x_observed.shape,
        dtype=x_observed.dtype,
        device=x_observed.device,
        generator=generator,
    )
    for t in range(timesteps_count - 1, -1, -1):
        alpha_t = diffusion_config["Alpha"][t].to(x_t.device, x_t.dtype)
        alpha_bar_t = diffusion_config["Alpha_bar"][t].to(x_t.device, x_t.dtype)
        alpha_bar_prev = (
            diffusion_config["Alpha_bar"][t - 1].to(x_t.device, x_t.dtype)
            if t >= 1
            else torch.tensor(1.0, device=x_t.device, dtype=x_t.dtype)
        )

        eps_pred = conditional_eps(model, x_t, x_observed, mask_float, t)

        beta_t = 1.0 - alpha_t
        x0_hat = (
            x_t - torch.sqrt(1.0 - alpha_bar_t) * eps_pred
        ) / torch.sqrt(alpha_bar_t)
        if x0_min is not None and x0_max is not None:
            x0_hat = torch.maximum(torch.minimum(x0_hat, x0_max), x0_min)
        coef_x0 = torch.sqrt(alpha_bar_prev) * beta_t / (1.0 - alpha_bar_t)
        coef_xt = torch.sqrt(alpha_t) * (1.0 - alpha_bar_prev) / (1.0 - alpha_bar_t)
        mean = coef_x0 * x0_hat + coef_xt * x_t
        if t > 0:
            posterior_variance = (
                beta_t * (1.0 - alpha_bar_prev) / (1.0 - alpha_bar_t)
            ).clamp_min(0.0)
            noise = torch.randn(
                x_t.shape,
                dtype=x_t.dtype,
                device=x_t.device,
                generator=generator,
            )
            x_t = mean + torch.sqrt(posterior_variance) * noise
        else:
            x_t = mean

    return x_t * mask_float + (1.0 - mask_float) * x_observed


@torch.no_grad()
def sample_conditional_ddim(
    model,
    x_observed: torch.Tensor,
    mask_float: torch.Tensor,
    diffusion_config,
    timesteps_count: int,
    generator: torch.Generator,
    sampling_steps: int,
    eta: float = 0.0,
    x0_min: torch.Tensor | None = None,
    x0_max: torch.Tensor | None = None,
):
    """DDIM sampler (Song et al., 2021) over a subset of the trained timesteps.

    x0_hat is clipped like in the DDPM sampler, and epsilon is re-derived from
    the clipped x0_hat so the update stays consistent (as in guided-diffusion).
    eta=0 is deterministic given the initial noise; with eta=1 and all
    timesteps the update has the same mean and variance as the DDPM sampler.
    """
    indices = make_sampling_indices(timesteps_count, sampling_steps)
    alpha_bars = diffusion_config["Alpha_bar"].to(x_observed.device, x_observed.dtype)

    x_t = torch.randn(
        x_observed.shape,
        dtype=x_observed.dtype,
        device=x_observed.device,
        generator=generator,
    )
    one = torch.tensor(1.0, device=x_t.device, dtype=x_t.dtype)

    for i, t in enumerate(indices):
        ab_t = alpha_bars[t]
        ab_prev = alpha_bars[indices[i + 1]] if i + 1 < len(indices) else one

        eps_pred = conditional_eps(model, x_t, x_observed, mask_float, t)
        x0_hat = (x_t - torch.sqrt(1.0 - ab_t) * eps_pred) / torch.sqrt(ab_t)
        if x0_min is not None and x0_max is not None:
            x0_hat = torch.maximum(torch.minimum(x0_hat, x0_max), x0_min)
        eps_hat = (x_t - torch.sqrt(ab_t) * x0_hat) / torch.sqrt(1.0 - ab_t)

        if i + 1 == len(indices):
            x_t = x0_hat
            break

        sigma = (
            eta
            * torch.sqrt((1.0 - ab_prev) / (1.0 - ab_t))
            * torch.sqrt((1.0 - ab_t / ab_prev).clamp_min(0.0))
        )
        direction = torch.sqrt((1.0 - ab_prev - sigma**2).clamp_min(0.0)) * eps_hat
        x_t = torch.sqrt(ab_prev) * x0_hat + direction
        if eta > 0.0:
            noise = torch.randn(
                x_t.shape,
                dtype=x_t.dtype,
                device=x_t.device,
                generator=generator,
            )
            x_t = x_t + sigma * noise

    return x_t * mask_float + (1.0 - mask_float) * x_observed


def impute_in_batches(
    model,
    x_observed_np: np.ndarray,
    mask_np: np.ndarray,
    diffusion_config,
    timesteps_count: int,
    device: str,
    seed: int,
    batch_size: int,
    x0_bounds: tuple[np.ndarray, np.ndarray] | None = None,
    sampler: str = "ddpm",
    sampling_steps: int = 100,
    ddim_eta: float = 0.0,
) -> np.ndarray:
    generator = make_device_generator(device, seed)
    if x0_bounds is not None:
        x0_min = torch.tensor(x0_bounds[0][None, :], dtype=torch.float32, device=device)
        x0_max = torch.tensor(x0_bounds[1][None, :], dtype=torch.float32, device=device)
    else:
        x0_min = x0_max = None
    outputs = []
    n = x_observed_np.shape[0]

    for start in tqdm(range(0, n, batch_size), desc="DDPM batches", leave=False):
        end = min(start + batch_size, n)
        x_batch = torch.tensor(
            x_observed_np[start:end], dtype=torch.float32, device=device
        )
        m_batch = torch.tensor(mask_np[start:end], dtype=torch.float32, device=device)
        if sampler == "ddim":
            pred = sample_conditional_ddim(
                model=model,
                x_observed=x_batch,
                mask_float=m_batch,
                diffusion_config=diffusion_config,
                timesteps_count=timesteps_count,
                generator=generator,
                sampling_steps=sampling_steps,
                eta=ddim_eta,
                x0_min=x0_min,
                x0_max=x0_max,
            )
        else:
            pred = sample_conditional_ddpm(
                model=model,
                x_observed=x_batch,
                mask_float=m_batch,
                diffusion_config=diffusion_config,
                timesteps_count=timesteps_count,
                generator=generator,
                x0_min=x0_min,
                x0_max=x0_max,
            )
        outputs.append(pred.detach().cpu().numpy())

    return np.concatenate(outputs, axis=0)


# -----------------------------------------------------------------------------
# Masks / metrics
# -----------------------------------------------------------------------------


def load_test_mask(
    path: Path,
    n_rows: int,
    feature_count: int,
    df_column_count: int,
    num_col_idx,
    cat_col_idx,
) -> np.ndarray:
    arr = np.asarray(np.load(path, allow_pickle=False))
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(f"Test mask must be 2D: {path}, got {arr.shape}")
    if arr.shape[0] != n_rows and arr.shape[1] == n_rows:
        arr = arr.T
    if arr.shape[0] != n_rows:
        raise ValueError(
            f"Test mask row mismatch: {path}, got {arr.shape[0]}, expected {n_rows}"
        )

    if arr.shape[1] == feature_count:
        compact = arr
    elif arr.shape[1] == df_column_count:
        compact = np.concatenate([arr[:, num_col_idx], arr[:, cat_col_idx]], axis=1)
    else:
        raise ValueError(
            f"Test mask width mismatch: {path}, got {arr.shape[1]}; "
            f"expected compact feature_count={feature_count} or "
            f"CSV column count={df_column_count}."
        )
    return compact.astype(bool)


def masked_metrics(y_pred: np.ndarray, y_true: np.ndarray, mask: np.ndarray):
    mask = np.asarray(mask, dtype=bool)
    if mask.sum() == 0:
        return math.nan, math.nan, 0, 0.0, 0.0
    diff = np.asarray(y_pred, dtype=np.float64) - np.asarray(y_true, dtype=np.float64)
    values = diff[mask]
    sse = float(np.square(values).sum())
    sae = float(np.abs(values).sum())
    count = int(values.size)
    return sse / count, sae / count, count, sse, sae


def std0(x):
    return x.std(ddof=0)


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------


def main():
    args = parse_args()
    if args.mask_count < 1:
        raise ValueError("--mask_count must be >= 1")
    if args.num_samples < 1:
        raise ValueError("--num_samples must be >= 1")
    if args.batch_size < 1:
        raise ValueError("--batch_size must be >= 1")
    if args.sampler == "ddim" and args.sampling_steps < 2:
        raise ValueError("--sampling_steps must be >= 2 for DDIM")
    if not 0.0 <= args.ddim_eta <= 1.0:
        raise ValueError("--ddim_eta must be in [0, 1]")
    if not args.method_name:
        # Main setting (DDIM, 100 steps, eta 0) is saved as "ddpm".
        if args.sampler == "ddpm":
            args.method_name = "ddpm_full"
        elif args.sampling_steps == 100 and args.ddim_eta == 0.0:
            args.method_name = "ddpm"
        else:
            args.method_name = f"ddpm_ddim{args.sampling_steps}"
            if args.ddim_eta > 0.0:
                args.method_name += "_eta" + f"{args.ddim_eta:g}".replace(".", "p")

    mask_type = normalize_mask_type(args.mask_type)
    _, ratio_percent = normalize_ratio(args.ratio)
    rate_name = f"rate{ratio_percent}"

    device = (
        f"cuda:{args.gpu}"
        if args.gpu != -1 and torch.cuda.is_available()
        else "cpu"
    )
    seed_everything(args.seed)

    ckpt, metadata_path, preprocessor_path, metadata = resolve_artifacts(
        args, mask_type, ratio_percent
    )

    metadata_mask = normalize_mask_type(str(metadata.get("mask_type", mask_type)))
    metadata_ratio = int(round(float(metadata.get("ratio", ratio_percent / 100.0)) * 100))
    if metadata_mask != mask_type or metadata_ratio != ratio_percent:
        raise ValueError(
            "Checkpoint metadata does not match requested test setting: "
            f"requested={mask_type}/rate{ratio_percent}, "
            f"metadata={metadata_mask}/rate{metadata_ratio}"
        )

    # Training seed decides the seed<S> directory, like the other methods.
    if "seed" in metadata:
        train_seed = int(metadata["seed"])
    elif args.train_seed is not None:
        train_seed = int(args.train_seed)
    else:
        raise ValueError(
            "Training seed unknown: metadata has no 'seed'; pass --train_seed."
        )

    scaler_type = str(metadata.get("scaler", args.scaler))
    if scaler_type != "standard":
        raise ValueError(f"Only the standard scaler is supported; metadata has {scaler_type!r}")
    if preprocessor_path.exists():
        bundle = joblib.load(preprocessor_path)
        numeric_scaler = bundle.get("numeric_scaler", bundle.get("standard_scaler"))
        if numeric_scaler is None:
            raise KeyError(f"No numeric scaler found in {preprocessor_path}")
        bundle_scaler_type = str(bundle.get("scaler_type", scaler_type))
        if bundle_scaler_type != scaler_type:
            raise ValueError(
                f"Scaler metadata mismatch: metadata={scaler_type}, bundle={bundle_scaler_type}"
            )
    else:
        bundle = {}
        numeric_scaler = None
        print(
            f"[WARN] Preprocessor bundle not found: {preprocessor_path}. "
            "Reconstructing the numeric scaler from train.csv + metadata."
        )

    prepper = Preprocessor(
        args.dataname,
        load_val=False,
        load_test=True,
        fit_encoders_on_train=True,
        load_full=False,
    )
    if prepper.df_test is None:
        raise RuntimeError("Test dataframe was not loaded.")

    train_X_raw = prepper.encodeDf("OHE", prepper.df_train)
    test_X_raw = prepper.encodeDf("OHE", prepper.df_test)
    test_mask_basis = prepper.encodeDf("Ordinal", prepper.df_test)

    num_numeric = prepper.numerical_indices_np_end
    in_dim = test_X_raw.shape[1]
    feature_count = test_mask_basis.shape[1]

    num_idx = list(prepper.info["num_col_idx"])
    cat_idx = list(prepper.info["cat_col_idx"])
    numeric_feature_names = [str(prepper.df_test.columns[i]) for i in num_idx]
    categorical_feature_names = [str(prepper.df_test.columns[i]) for i in cat_idx]
    compact_feature_names = numeric_feature_names + categorical_feature_names

    saved_names = list(
        bundle.get(
            "numeric_feature_names",
            metadata.get("numeric_feature_names", numeric_feature_names),
        )
    )
    if saved_names != numeric_feature_names:
        raise ValueError(
            "Numerical feature order differs from training artifact/metadata.\n"
            f"saved={saved_names}\ncurrent={numeric_feature_names}"
        )
    if bundle and int(bundle.get("num_numeric", num_numeric)) != num_numeric:
        raise ValueError("num_numeric differs from the training preprocessor bundle.")

    train_numeric_raw = train_X_raw[:, :num_numeric].astype(np.float64)
    test_numeric_raw = test_X_raw[:, :num_numeric].astype(np.float64)

    if numeric_scaler is None:
        numeric_scaler = NumericScaler(
            mode="standard",
            feature_names=numeric_feature_names,
        )
        numeric_scaler.fit(train_numeric_raw)
    else:
        # The model must have been trained on the same train.csv that is read
        # now (dataset.DATA_DIR). The saved z-score parameters are exactly the
        # train mean/SD, so any difference means a different train.csv.
        cur_mean = train_numeric_raw.mean(axis=0)
        cur_sd = train_numeric_raw.std(axis=0, ddof=0)
        cur_sd = np.where(cur_sd < 1e-12, 1.0, cur_sd)
        saved_mean = np.asarray(getattr(numeric_scaler, "mean_", None), dtype=np.float64)
        saved_sd = np.asarray(getattr(numeric_scaler, "scale_", None), dtype=np.float64)
        if (saved_mean.shape != cur_mean.shape
                or not np.allclose(saved_mean, cur_mean, rtol=1e-6, atol=1e-8)
                or not np.allclose(saved_sd, cur_sd, rtol=1e-6, atol=1e-8)):
            raise ValueError(
                "The checkpoint's scaler was fitted on a different train.csv than "
                f"{DATA_DIR}/{args.dataname}/train.csv. Retrain this model."
            )

    eval_mean = train_numeric_raw.mean(axis=0)
    eval_std = train_numeric_raw.std(axis=0, ddof=0)
    eval_std = np.where(eval_std < 1e-12, 1.0, eval_std)

    # Per-feature bounds for clipping the predicted x0 during sampling, from
    # TRAIN data only (model scale). One-hot columns are bounded to [0, 1].
    if args.x0_clip_margin >= 0.0:
        train_numeric_scaled = numeric_scaler.transform(train_numeric_raw)
        num_lo = np.nanmin(train_numeric_scaled, axis=0)
        num_hi = np.nanmax(train_numeric_scaled, axis=0)
        span = np.maximum(num_hi - num_lo, 1e-6)
        num_lo = num_lo - args.x0_clip_margin * span
        num_hi = num_hi + args.x0_clip_margin * span
        n_cat_cols = in_dim - num_numeric
        x0_bounds = (
            np.concatenate([num_lo, np.zeros(n_cat_cols)]).astype(np.float32),
            np.concatenate([num_hi, np.ones(n_cat_cols)]).astype(np.float32),
        )
    else:
        x0_bounds = None

    test_numeric_scaled = numeric_scaler.transform(test_numeric_raw)
    X_test_model = np.concatenate(
        [test_numeric_scaled, test_X_raw[:, num_numeric:]],
        axis=1,
    ).astype(np.float32)

    timesteps = int(metadata["timesteps"])
    # Checkpoints trained before the cosine option have no key -> linear.
    noise_schedule = str(metadata.get("noise_schedule", "linear"))
    diffusion_config = build_diffusion_config(
        noise_schedule,
        timesteps,
        float(metadata["beta_0"]),
        float(metadata["beta_T"]),
        cosine_s=float(metadata.get("cosine_s", 0.008)),
    )
    checkpoint_weights = str(metadata.get("checkpoint_weights", "raw"))
    if ckpt.stem.endswith("_raw"):
        checkpoint_weights = "raw"

    model = TransformerDiffusion(
        in_dim=in_dim,
        embedding_dim=int(metadata["embedding_dim"]),
        encoder_depth=int(metadata["encoder_depth"]),
        decoder_depth=int(metadata["decoder_depth"]),
        num_heads=int(metadata["num_heads"]),
        decoder_num_heads=int(metadata["decoder_num_heads"]),
        mlp_ratio=float(metadata["mlp_ratio"]),
        dropout=float(metadata.get("dropout", 0.0)),
    ).to(device)
    load_state_dict(model, ckpt, device)
    model.eval()

    mask_root = Path(
        args.mask_root
        if args.mask_root
        else f"{DATA_DIR}/{args.dataname}/masks"
    )
    mask_dir = mask_root / rate_name / mask_type
    if not mask_dir.exists() and mask_type == "MNAR":
        legacy = mask_root / rate_name / "MNAR_logistic_T2"
        if legacy.exists():
            mask_dir = legacy

    out_dir = (
        Path(args.output_root)
        / f"seed{train_seed}"
        / args.dataname
        / args.method_name
        / rate_name
        / mask_type
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    # No post-hoc clipping to valid feature ranges, same as the other methods.
    clip_imputed = False

    print("\n" + "=" * 78)
    print(f"Dataset              : {args.dataname}")
    print(f"Setting              : {mask_type} / {rate_name}")
    print(f"Mask directory       : {mask_dir}")
    print(f"Checkpoint           : {ckpt}")
    print(f"Checkpoint weights   : {checkpoint_weights}")
    print(f"Metadata             : {metadata_path}")
    print(
        f"Preprocessor         : "
        f"{preprocessor_path if preprocessor_path.exists() else 'reconstructed from train.csv'}"
    )
    print(f"Training seed        : {train_seed}")
    print(f"Scaler               : {scaler_type}")
    print(f"Noise schedule       : {noise_schedule}")
    if args.sampler == "ddim":
        n_steps = len(make_sampling_indices(timesteps, args.sampling_steps))
        print(f"Sampler              : DDIM ({n_steps} of {timesteps} steps, eta={args.ddim_eta:g})")
    else:
        print(f"Sampler              : canonical DDPM ({timesteps} reverse steps)")
    print(
        "x0 clipping          : "
        + (
            f"train min/max +/- {args.x0_clip_margin:g} x range"
            if x0_bounds is not None
            else "disabled"
        )
    )
    print(f"Samples per mask    : {args.num_samples}")
    print(f"Total sampling runs  : {args.mask_count * args.num_samples}")
    print(f"Device               : {device}")
    print(f"Rows / model dim     : {len(prepper.df_test)} / {in_dim}")
    print(f"Clip imputed ranges  : {clip_imputed}")
    print(f"Output               : {out_dir}")
    print("=" * 78)

    per_sample_rows = []
    per_feature_sample_rows = []
    pooled_z_sse = pooled_z_sae = 0.0
    pooled_raw_sse = pooled_raw_sae = 0.0
    pooled_model_sse = pooled_model_sae = 0.0
    pooled_count = 0

    for idx in range(args.mask_count):
        mask_path = mask_dir / f"test_mask_{idx}.npy"
        if not mask_path.exists():
            raise FileNotFoundError(f"Test mask not found: {mask_path}")

        compact_mask = load_test_mask(
            path=mask_path,
            n_rows=len(prepper.df_test),
            feature_count=feature_count,
            df_column_count=prepper.df_test.shape[1],
            num_col_idx=num_idx,
            cat_col_idx=cat_idx,
        )
        extended_mask = prepper.extend_mask(
            compact_mask[None, ...],
            encoding="OHE",
        )[0].astype(np.float32)
        if extended_mask.shape != X_test_model.shape:
            raise ValueError(
                f"Extended mask shape {extended_mask.shape} != model input {X_test_model.shape}"
            )

        numeric_mask = compact_mask[:, :num_numeric]
        cat_mask = compact_mask[:, num_numeric:]
        realized_ratio = float(compact_mask.mean())

        pd.DataFrame(
            compact_mask.astype(np.uint8),
            columns=compact_feature_names,
        ).to_csv(out_dir / f"test_mask_{idx}.csv", index=False)

        for sample_idx in range(args.num_samples):
            sample_seed = (
                int(args.seed)
                + ratio_percent * 1_000_000
                + MASK_TYPE_ORDER[mask_type] * 100_000
                + idx * 1_000
                + sample_idx
            )

            transform_start = time.perf_counter()
            pred_model = impute_in_batches(
                model=model,
                x_observed_np=X_test_model,
                mask_np=extended_mask,
                diffusion_config=diffusion_config,
                timesteps_count=timesteps,
                device=device,
                seed=sample_seed,
                batch_size=args.batch_size,
                x0_bounds=x0_bounds,
                sampler=args.sampler,
                sampling_steps=args.sampling_steps,
                ddim_eta=args.ddim_eta,
            )
            transform_runtime = time.perf_counter() - transform_start

            pred_raw_encoded = pred_model.copy()
            pred_numeric_raw = numeric_scaler.inverse_transform(
                pred_model[:, :num_numeric]
            )
            pred_raw_encoded[:, :num_numeric] = pred_numeric_raw
            decoded = prepper.decodeNp("OHE", pred_raw_encoded)

            imputed_df = prepper.df_test.copy()
            for j, col_idx in enumerate(num_idx):
                rows = numeric_mask[:, j]
                if np.any(rows):
                    col = imputed_df.columns[col_idx]
                    imputed_df[col] = pd.to_numeric(
                        imputed_df[col], errors="coerce"
                    ).astype(float)
                    imputed_df.loc[rows, col] = decoded[rows, j].astype(float)
            for j, col_idx in enumerate(cat_idx):
                rows = cat_mask[:, j]
                if np.any(rows):
                    col = imputed_df.columns[col_idx]
                    imputed_df.loc[rows, col] = decoded[rows, num_numeric + j]

            imputed_path = out_dir / f"test_imputed_{idx}_sample_{sample_idx}.csv"
            imputed_df.to_csv(imputed_path, index=False)

            true_raw = test_numeric_raw
            pred_raw = pred_numeric_raw
            true_z = (true_raw - eval_mean[None, :]) / eval_std[None, :]
            pred_z = (pred_raw - eval_mean[None, :]) / eval_std[None, :]
            pred_model_final = numeric_scaler.transform(pred_raw)
            true_model = numeric_scaler.transform(true_raw)

            z_mse, z_mae, count, z_sse, z_sae = masked_metrics(
                pred_z, true_z, numeric_mask
            )
            raw_mse, raw_mae, _, raw_sse, raw_sae = masked_metrics(
                pred_raw, true_raw, numeric_mask
            )
            model_mse, model_mae, _, model_sse, model_sae = masked_metrics(
                pred_model_final, true_model, numeric_mask
            )

            pooled_z_sse += z_sse
            pooled_z_sae += z_sae
            pooled_raw_sse += raw_sse
            pooled_raw_sae += raw_sae
            pooled_model_sse += model_sse
            pooled_model_sae += model_sae
            pooled_count += count

            # Same columns, in the same order, as the other methods.
            per_sample_rows.append(
                {
                    "Mask Index": idx,
                    "Sample Index": sample_idx,
                    "Seed": train_seed,
                    "Masked Numeric Cells": count,
                    "Realized Missing Ratio": realized_ratio,
                    "MSE (Train Z-Score)": z_mse,
                    "MAE (Train Z-Score)": z_mae,
                    "MSE (Raw Units)": raw_mse,
                    "MAE (Raw Units)": raw_mae,
                    "MSE (Model Scale)": model_mse,
                    "MAE (Model Scale)": model_mae,
                    "Transform Runtime": transform_runtime,
                    "Imputed File": str(imputed_path.resolve()),
                }
            )

            for j, feature in enumerate(numeric_feature_names):
                m = numeric_mask[:, j]
                fmse_z, fmae_z, fcount, _, _ = masked_metrics(
                    pred_z[:, [j]], true_z[:, [j]], m[:, None]
                )
                fmse_raw, fmae_raw, _, _, _ = masked_metrics(
                    pred_raw[:, [j]], true_raw[:, [j]], m[:, None]
                )
                per_feature_sample_rows.append(
                    {
                        "Mask Index": idx,
                        "Sample Index": sample_idx,
                        "Seed": train_seed,
                        "Feature": feature,
                        "Masked Cells": fcount,
                        "MSE (Train Z-Score)": fmse_z,
                        "MAE (Train Z-Score)": fmae_z,
                        "MSE (Raw Units)": fmse_raw,
                        "MAE (Raw Units)": fmae_raw,
                    }
                )

            print(
                f"[MASK {idx:02d} SAMPLE {sample_idx:02d}] "
                f"ratio={realized_ratio:.4f} "
                f"MSE(z)={z_mse:.6f} MAE(z)={z_mae:.6f} "
                f"MSE(raw)={raw_mse:.6f} MAE(raw)={raw_mae:.6f} "
                f"time={transform_runtime:.1f}s"
            )

    sample_df = pd.DataFrame(per_sample_rows)
    sample_df.to_csv(out_dir / "metrics_per_sample.csv", index=False)

    feature_sample_df = pd.DataFrame(per_feature_sample_rows)
    feature_sample_df.to_csv(out_dir / "metrics_per_feature_sample.csv", index=False)

    per_mask_df = sample_df.groupby("Mask Index", as_index=False).agg(
        **{
            "Samples": ("Sample Index", "count"),
            "Masked Numeric Cells": ("Masked Numeric Cells", "first"),
            "Realized Missing Ratio": ("Realized Missing Ratio", "first"),
            "Mean MSE (Train Z-Score)": ("MSE (Train Z-Score)", "mean"),
            "STD MSE (Train Z-Score)": ("MSE (Train Z-Score)", std0),
            "Mean MAE (Train Z-Score)": ("MAE (Train Z-Score)", "mean"),
            "STD MAE (Train Z-Score)": ("MAE (Train Z-Score)", std0),
            "Mean MSE (Raw Units)": ("MSE (Raw Units)", "mean"),
            "STD MSE (Raw Units)": ("MSE (Raw Units)", std0),
            "Mean MAE (Raw Units)": ("MAE (Raw Units)", "mean"),
            "STD MAE (Raw Units)": ("MAE (Raw Units)", std0),
            "Mean MSE (Model Scale)": ("MSE (Model Scale)", "mean"),
            "STD MSE (Model Scale)": ("MSE (Model Scale)", std0),
            "Mean MAE (Model Scale)": ("MAE (Model Scale)", "mean"),
            "STD MAE (Model Scale)": ("MAE (Model Scale)", std0),
        }
    )
    per_mask_df.to_csv(out_dir / "metrics_per_mask.csv", index=False)

    feature_summary = feature_sample_df.groupby("Feature", as_index=False).agg(
        **{
            "Number of Runs": ("MSE (Train Z-Score)", "count"),
            "Mean MSE (Train Z-Score)": ("MSE (Train Z-Score)", "mean"),
            "STD MSE (Train Z-Score)": ("MSE (Train Z-Score)", std0),
            "Mean MAE (Train Z-Score)": ("MAE (Train Z-Score)", "mean"),
            "STD MAE (Train Z-Score)": ("MAE (Train Z-Score)", std0),
            "Mean MSE (Raw Units)": ("MSE (Raw Units)", "mean"),
            "STD MSE (Raw Units)": ("MSE (Raw Units)", std0),
            "Mean MAE (Raw Units)": ("MAE (Raw Units)", "mean"),
            "STD MAE (Raw Units)": ("MAE (Raw Units)", std0),
            "Total Masked Cells Across Runs": ("Masked Cells", "sum"),
        }
    )
    feature_summary.to_csv(out_dir / "metrics_feature_summary.csv", index=False)

    # Training wall time is the DDPM analogue of the other methods' fit time.
    fit_runtime = metadata.get("train_runtime_seconds")
    fit_runtime = float(fit_runtime) if fit_runtime is not None else None

    # Same keys, in the same order, as the other methods; DDPM-only keys last.
    summary = {
        "Dataset": args.dataname,
        "Mask Type": mask_type,
        "Rate": ratio_percent,
        "Scaler": scaler_type,
        "Sampler": args.sampler,
        "Seed": train_seed,
        "Number of Masks": args.mask_count,
        "Samples per Mask": args.num_samples,
        "Total Sampling Runs": len(sample_df),
        "Clip Imputed": clip_imputed,
        "Fit Runtime": fit_runtime,
        "Mean MSE (Train Z-Score)": float(sample_df["MSE (Train Z-Score)"].mean()),
        "STD MSE (Train Z-Score)": float(sample_df["MSE (Train Z-Score)"].std(ddof=0)),
        "Mean MAE (Train Z-Score)": float(sample_df["MAE (Train Z-Score)"].mean()),
        "STD MAE (Train Z-Score)": float(sample_df["MAE (Train Z-Score)"].std(ddof=0)),
        "Mean MSE (Raw Units)": float(sample_df["MSE (Raw Units)"].mean()),
        "STD MSE (Raw Units)": float(sample_df["MSE (Raw Units)"].std(ddof=0)),
        "Mean MAE (Raw Units)": float(sample_df["MAE (Raw Units)"].mean()),
        "STD MAE (Raw Units)": float(sample_df["MAE (Raw Units)"].std(ddof=0)),
        "Mean MSE (Model Scale)": float(sample_df["MSE (Model Scale)"].mean()),
        "STD MSE (Model Scale)": float(sample_df["MSE (Model Scale)"].std(ddof=0)),
        "Mean MAE (Model Scale)": float(sample_df["MAE (Model Scale)"].mean()),
        "STD MAE (Model Scale)": float(sample_df["MAE (Model Scale)"].std(ddof=0)),
        "Mean Within-Mask Sampling STD MSE (Train Z-Score)": float(
            per_mask_df["STD MSE (Train Z-Score)"].mean()
        ),
        "Mean Within-Mask Sampling STD MAE (Train Z-Score)": float(
            per_mask_df["STD MAE (Train Z-Score)"].mean()
        ),
        "Pooled MSE (Train Z-Score)": pooled_z_sse / max(pooled_count, 1),
        "Pooled MAE (Train Z-Score)": pooled_z_sae / max(pooled_count, 1),
        "Pooled MSE (Raw Units)": pooled_raw_sse / max(pooled_count, 1),
        "Pooled MAE (Raw Units)": pooled_raw_sae / max(pooled_count, 1),
        "Pooled MSE (Model Scale)": pooled_model_sse / max(pooled_count, 1),
        "Pooled MAE (Model Scale)": pooled_model_sae / max(pooled_count, 1),
        "Total Masked Numeric Cell Evaluations": pooled_count,
        # DDPM-only
        "Noise Schedule": noise_schedule,
        "Timesteps": timesteps,
        "Sampling Steps": (
            len(make_sampling_indices(timesteps, args.sampling_steps))
            if args.sampler == "ddim"
            else timesteps
        ),
        "DDIM Eta": float(args.ddim_eta) if args.sampler == "ddim" else None,
        "Checkpoint Weights": checkpoint_weights,
        "Sampling Seed": int(args.seed),
        "X0 Clip Margin": (
            float(args.x0_clip_margin) if x0_bounds is not None else None
        ),
        "Mean Transform Runtime": float(sample_df["Transform Runtime"].mean()),
        "Checkpoint": str(ckpt),
    }
    pd.DataFrame([summary]).to_csv(out_dir / "metrics_summary.csv", index=False)
    (out_dir / "metrics_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n[DONE]")
    print(f"Sampling runs = {len(sample_df)} ({args.mask_count} masks x {args.num_samples} samples)")
    print(
        f"Train-z MSE = {summary['Mean MSE (Train Z-Score)']:.6f} "
        f"± {summary['STD MSE (Train Z-Score)']:.6f}"
    )
    print(
        f"Train-z MAE = {summary['Mean MAE (Train Z-Score)']:.6f} "
        f"± {summary['STD MAE (Train Z-Score)']:.6f}"
    )
    print(f"Saved to: {out_dir}")


if __name__ == "__main__":
    main()