#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Train one setting-specific conditional DDPM imputer.

Key properties
--------------
* One model per missingness setting: MCAR/MAR/MNAR x target ratio.
* Fresh training mask every epoch, generated from TRAIN only.
* Epsilon-prediction loss on missing cells only. No x0 auxiliary loss.
* Explicit missing-mask conditioning in TransformerDiffusion.
* No validation split, validation masks or best-checkpoint selection.
* Numerical scaling: train-only StandardScaler-equivalent z-score only.
  No clinical value ranges are used in training.
* Data (CSV, Info) are read from dataset.DATA_DIR
  (<repository>/datasets).
* Includes canonical DDPM and deterministic ODE samplers for later inference.
  The RK4 midpoint evaluates the denoiser at the discrete timestep whose sigma
  is closest to the actual sigma midpoint.

Mask convention
---------------
True / 1  = missing cell to impute
False / 0 = observed conditioning cell
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import time
from pathlib import Path

import joblib
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from dataset import DATA_DIR, Preprocessor
from model import TransformerDiffusion
from scaling import NumericScaler
from utils import calc_diffusion_hyperparams


MASK_TYPE_ORDER = {"MCAR": 0, "MAR": 1, "MNAR": 2}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train one setting-specific conditional DDPM imputer."
    )

    parser.add_argument("--dataname", type=str, default="adni")
    parser.add_argument("--gpu", type=int, default=0)

    parser.add_argument(
        "--mask_type",
        type=str,
        required=True,
        choices=["MCAR", "MAR", "MNAR", "MNAR_logistic_T2"],
    )
    parser.add_argument(
        "--ratio",
        type=float,
        required=True,
        help="Target missing ratio: 0.25/0.5/0.75 or 25/50/75.",
    )

    # Training
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=600)
    parser.add_argument("--accum_iter", type=int, default=1)
    parser.add_argument(
        "--blr",
        type=float,
        default=1e-4,
        help="Base LR; actual LR = blr * effective_batch_size / 256.",
    )
    parser.add_argument("--min_lr", type=float, default=1e-4)
    parser.add_argument("--warmup_epochs", type=int, default=40)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.95)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)

    # Scaling
    parser.add_argument(
        "--scaler",
        type=str,
        default="standard",
        choices=["standard"],
        help="Train-only z-score (the only supported scaler).",
    )

    # Diffusion
    parser.add_argument("--timesteps", type=int, default=1000)
    parser.add_argument("--beta_0", type=float, default=0.0001)
    parser.add_argument("--beta_T", type=float, default=0.02)
    parser.add_argument(
        "--noise_schedule",
        type=str,
        default="linear",
        choices=["linear", "cosine"],
        help=(
            "linear: beta_0 -> beta_T (DDPM). "
            "cosine: Nichol & Dhariwal (2021); beta_0/beta_T are ignored."
        ),
    )
    parser.add_argument("--cosine_s", type=float, default=0.008)

    # EMA
    parser.add_argument(
        "--ema_decay",
        type=float,
        default=0.9999,
        help="EMA decay of model weights. 0 disables EMA.",
    )

    # Architecture
    parser.add_argument("--embedding_dim", type=int, default=64)
    parser.add_argument("--encoder_depth", type=int, default=4)
    parser.add_argument("--decoder_depth", type=int, default=4)
    parser.add_argument("--num_heads", type=int, default=4)
    parser.add_argument("--decoder_num_heads", type=int, default=4)
    parser.add_argument("--mlp_ratio", type=float, default=4.0)
    parser.add_argument("--dropout", type=float, default=0.1)

    # Save / optional warm start
    parser.add_argument("--save_name", type=str, default="")
    parser.add_argument("--load_ckpt", type=str, default="")
    parser.add_argument("--start_epoch", type=int, default=0)
    parser.add_argument(
        "--save_interval",
        type=int,
        default=0,
        help="Optional periodic checkpoint interval. 0 disables it.",
    )

    return parser.parse_args()


def normalize_mask_type(mask_type: str) -> str:
    mask_type = mask_type.strip().upper()
    if mask_type == "MNAR_LOGISTIC_T2":
        return "MNAR"
    if mask_type not in MASK_TYPE_ORDER:
        raise ValueError(f"Unsupported mask type: {mask_type}")
    return mask_type


def normalize_ratio(value: float) -> tuple[float, int]:
    ratio = float(value)
    if ratio > 1.0:
        ratio /= 100.0
    if not 0.0 < ratio < 1.0:
        raise ValueError(f"--ratio must be in (0,1) or (0,100), got {value}")
    percent = int(round(ratio * 100))
    return ratio, percent


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_device_generator(device: str, seed: int) -> torch.Generator:
    generator = torch.Generator(device=torch.device(device))
    generator.manual_seed(seed)
    return generator


# -----------------------------------------------------------------------------
# Noise schedules
# -----------------------------------------------------------------------------


def cosine_betas(
    timesteps: int,
    s: float = 0.008,
    max_beta: float = 0.999,
) -> torch.Tensor:
    """Cosine beta schedule (Nichol & Dhariwal, 2021), float64."""
    steps = torch.arange(timesteps + 1, dtype=torch.float64) / timesteps
    f = torch.cos((steps + s) / (1.0 + s) * math.pi / 2.0) ** 2
    alpha_bar = f / f[0]
    betas = 1.0 - alpha_bar[1:] / alpha_bar[:-1]
    return betas.clamp(min=0.0, max=max_beta)


def _posterior_variance(betas: torch.Tensor, alpha_bar: torch.Tensor) -> torch.Tensor:
    alpha_bar_prev = torch.cat(
        (torch.ones(1, dtype=alpha_bar.dtype, device=alpha_bar.device), alpha_bar[:-1])
    )
    return betas * (1.0 - alpha_bar_prev) / (1.0 - alpha_bar)


def build_diffusion_config(
    schedule: str,
    timesteps: int,
    beta_0: float,
    beta_T: float,
    cosine_s: float = 0.008,
):
    """Return a dict with the same keys as utils.calc_diffusion_hyperparams.

    Inference scripts MUST build the schedule with this function (and the
    `noise_schedule` / `cosine_s` stored in metadata), otherwise a model
    trained with the cosine schedule is sampled with the linear one.
    """
    base = calc_diffusion_hyperparams(timesteps, beta_0, beta_T)
    if schedule == "linear":
        return base
    if schedule != "cosine":
        raise ValueError(f"Unknown noise schedule: {schedule}")

    for key in ("Alpha", "Alpha_bar"):
        if key not in base:
            raise KeyError(f"calc_diffusion_hyperparams() has no '{key}' key")

    betas = cosine_betas(timesteps, s=cosine_s)
    alphas = 1.0 - betas
    alpha_bar = torch.cumprod(alphas, dim=0)
    beta_tilde = _posterior_variance(betas, alpha_bar)

    def like(key, value):
        ref = base.get(key)
        if torch.is_tensor(ref):
            return value.to(dtype=ref.dtype, device=ref.device)
        return value.to(torch.float32)

    config = dict(base)
    config["Alpha"] = like("Alpha", alphas)
    config["Alpha_bar"] = like("Alpha_bar", alpha_bar)
    if "Beta" in base:
        config["Beta"] = like("Beta", betas)
    if "Beta_tilde" in base:
        config["Beta_tilde"] = like("Beta_tilde", beta_tilde)

    if "Sigma" in base:
        # Keep whatever convention utils uses for Sigma (std or variance).
        lin_alpha = base["Alpha"].double().cpu()
        lin_bar = base["Alpha_bar"].double().cpu()
        lin_tilde = _posterior_variance(1.0 - lin_alpha, lin_bar)
        lin_sigma = base["Sigma"].double().cpu()
        if torch.allclose(lin_sigma, lin_tilde.sqrt(), rtol=1e-4, atol=1e-7):
            config["Sigma"] = like("Sigma", beta_tilde.sqrt())
        elif torch.allclose(lin_sigma, lin_tilde, rtol=1e-4, atol=1e-9):
            config["Sigma"] = like("Sigma", beta_tilde)
        else:
            raise ValueError(
                "Could not infer the 'Sigma' convention of "
                "calc_diffusion_hyperparams(); update build_diffusion_config()."
            )

    replaced = {"T", "Alpha", "Alpha_bar", "Beta", "Beta_tilde", "Sigma"}
    for key, value in base.items():
        if key not in replaced and torch.is_tensor(value) and value.numel() > 1:
            print(f"[WARN] diffusion config key '{key}' kept from linear schedule")
    return config


# -----------------------------------------------------------------------------
# EMA of model weights
# -----------------------------------------------------------------------------


class ModelEMA:
    """Exponential moving average of weights, updated once per optimizer step.

    Uses the usual warm-up decay min(decay, (1+n)/(10+n)) so early, random
    weights do not dominate the average on short runs.
    """

    def __init__(self, model: torch.nn.Module, decay: float):
        self.decay = float(decay)
        self.num_updates = 0
        self.module = copy.deepcopy(model).eval()
        for param in self.module.parameters():
            param.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        self.num_updates += 1
        decay = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        model_state = model.state_dict()
        for key, ema_value in self.module.state_dict().items():
            value = model_state[key].detach()
            if ema_value.dtype.is_floating_point:
                ema_value.mul_(decay).add_(value, alpha=1.0 - decay)
            else:
                ema_value.copy_(value)

    def state_dict(self):
        return self.module.state_dict()


def make_noised_batch(
    batch: torch.Tensor,
    diffusion_config,
    timesteps_count: int,
    device: str,
    generator: torch.Generator,
):
    batch = batch.to(device, non_blocking=True)
    timesteps = torch.randint(
        timesteps_count,
        size=(batch.shape[0],),
        device=device,
        generator=generator,
    )
    epsilon = torch.randn(
        batch.shape,
        dtype=batch.dtype,
        device=device,
        generator=generator,
    )

    alpha_bars = diffusion_config["Alpha_bar"].to(device)
    coeff_clean = torch.sqrt(alpha_bars[timesteps]).reshape(-1, 1)
    coeff_noise = torch.sqrt(1.0 - alpha_bars[timesteps]).reshape(-1, 1)
    batch_noised = coeff_clean * batch + coeff_noise * epsilon
    return batch_noised, timesteps, epsilon


# -----------------------------------------------------------------------------
# MCAR / MAR / MNAR training-mask generation
# -----------------------------------------------------------------------------


def pick_coeffs(
    X: torch.Tensor,
    idxs_obs,
    idxs_nas,
    generator: torch.Generator,
) -> torch.Tensor:
    d_obs = len(idxs_obs)
    d_na = len(idxs_nas)
    coeffs = torch.randn(
        d_obs,
        d_na,
        dtype=X.dtype,
        device=X.device,
        generator=generator,
    )
    projected = X[:, idxs_obs].mm(coeffs)
    scale = torch.std(projected, dim=0, keepdim=True, unbiased=False)
    scale = torch.where(scale < 1e-8, torch.ones_like(scale), scale)
    return coeffs / scale


def fit_intercepts(
    X: torch.Tensor,
    coeffs: torch.Tensor,
    p: float,
    iterations: int = 100,
) -> torch.Tensor:
    """Solve mean(sigmoid(X @ coeffs[:, j] + b_j)) = p for every column j.

    Vectorized bisection over all columns at once on [-500, 500]. Replaces the
    former per-column scipy.optimize.bisect loop (one Python call and one
    .item() per iteration per column). Roots agree with the old version to
    ~1e-6; the old one evaluated the mean in float32, this one in float64.
    """
    if not 0.0 < p < 1.0:
        raise ValueError(f"p must be in (0,1), got {p}")

    logits = X.mm(coeffs).to(torch.float64)  # (n, d_na)
    d_na = coeffs.shape[1]
    low = torch.full((d_na,), -500.0, dtype=torch.float64, device=X.device)
    high = torch.full((d_na,), 500.0, dtype=torch.float64, device=X.device)

    for _ in range(iterations):
        mid = 0.5 * (low + high)
        too_high = torch.sigmoid(logits + mid).mean(dim=0) > p
        high = torch.where(too_high, mid, high)
        low = torch.where(too_high, low, mid)

    return (0.5 * (low + high)).to(X.dtype)

def ensure_at_least_one_observed(
    mask: torch.Tensor,
    generator: torch.Generator,
) -> torch.Tensor:
    """Every row keeps at least one observed (conditioning) feature."""
    rows = torch.nonzero(mask.all(dim=1), as_tuple=False).flatten()
    if rows.numel() == 0:
        return mask
    cols = torch.randint(
        mask.shape[1],
        size=(rows.numel(),),
        device=mask.device,
        generator=generator,
    )
    mask[rows, cols] = False
    return mask

def ensure_at_least_one_missing(
    mask: torch.Tensor,
    candidate_columns,
    generator: torch.Generator,
) -> torch.Tensor:
    """Make every row contribute to the masked-cell loss.

    `candidate_columns` controls which feature is allowed to be force-masked.
    This is important for MAR: always-observed `idxs_obs` must stay observed,
    so zero-missing rows are repaired using only `idxs_nas`.
    """
    rows_no_missing = torch.nonzero(mask.sum(dim=1) == 0, as_tuple=False).flatten()
    if rows_no_missing.numel() == 0:
        return mask

    candidates = torch.as_tensor(
        candidate_columns,
        dtype=torch.long,
        device=mask.device,
    )
    if candidates.numel() == 0:
        raise ValueError("No candidate columns available for forced masking.")

    choice = torch.randint(
        candidates.numel(),
        size=(rows_no_missing.numel(),),
        device=mask.device,
        generator=generator,
    )
    mask[rows_no_missing, candidates[choice]] = True
    return mask


def make_mcar_mask(
    X: torch.Tensor,
    p: float,
    generator: torch.Generator,
) -> torch.Tensor:
    mask = torch.rand(X.shape, device=X.device, generator=generator) < p
    mask = ensure_at_least_one_observed(mask, generator)
    return ensure_at_least_one_missing(
        mask,
        candidate_columns=np.arange(X.shape[1], dtype=np.int64),
        generator=generator,
    )


def make_mar_mask(
    X: torch.Tensor,
    target_p: float,
    np_rng: np.random.RandomState,
    generator: torch.Generator,
) -> torch.Tensor:
    """Logistic MAR with a globally adjusted target missing ratio.

    A subset `idxs_obs` is always observed. Missingness in `idxs_nas` depends
    on `idxs_obs`. If a row happens to have zero missing values, exactly one
    extra missing cell is selected from `idxs_nas` only, never from `idxs_obs`.
    """
    n, d = X.shape
    if d < 2:
        raise ValueError("MAR requires at least two features.")

    q = 0.3 if target_p < 0.7 else 0.1
    d_obs = min(max(int(q * d), 1), d - 1)
    observed_ratio = d_obs / d
    conditional_p = target_p / (1.0 - observed_ratio)

    if not 0.0 < conditional_p < 1.0:
        raise ValueError(
            "Invalid adjusted MAR probability: "
            f"target={target_p}, conditional={conditional_p}, d={d}, d_obs={d_obs}"
        )

    idxs_obs = np_rng.choice(d, d_obs, replace=False)
    idxs_nas = np.asarray(
        [idx for idx in range(d) if idx not in idxs_obs],
        dtype=np.int64,
    )

    coeffs = pick_coeffs(X, idxs_obs, idxs_nas, generator)
    intercepts = fit_intercepts(X[:, idxs_obs], coeffs, conditional_p)
    probabilities = torch.sigmoid(X[:, idxs_obs].mm(coeffs) + intercepts)

    mask = torch.zeros(n, d, dtype=torch.bool, device=X.device)
    mask[:, idxs_nas] = (
        torch.rand(
            n,
            len(idxs_nas),
            device=X.device,
            generator=generator,
        )
        < probabilities
    )

    # Important change: preserve MAR's always-observed input columns.
    return ensure_at_least_one_missing(mask, idxs_nas, generator)


def make_mnar_logistic_t2_mask(
    X: torch.Tensor,
    p: float,
    np_rng: np.random.RandomState,
    generator: torch.Generator,
) -> torch.Tensor:
    n, d = X.shape
    if d < 2:
        raise ValueError("MNAR requires at least two features.")

    q = 0.3 if p < 0.7 else 0.1
    d_params = min(max(int(q * d), 1), d - 1)
    idxs_params = np_rng.choice(d, d_params, replace=False)
    idxs_nas = np.asarray(
        [idx for idx in range(d) if idx not in idxs_params],
        dtype=np.int64,
    )

    coeffs = pick_coeffs(X, idxs_params, idxs_nas, generator)
    intercepts = fit_intercepts(X[:, idxs_params], coeffs, p)
    probabilities = torch.sigmoid(X[:, idxs_params].mm(coeffs) + intercepts)

    mask = torch.zeros(n, d, dtype=torch.bool, device=X.device)
    mask[:, idxs_nas] = (
        torch.rand(
            n,
            len(idxs_nas),
            device=X.device,
            generator=generator,
        )
        < probabilities
    )

    # exclude_inputs=True behavior from MNAR_logistic_T2.
    mask[:, idxs_params] = (
        torch.rand(
            n,
            d_params,
            device=X.device,
            generator=generator,
        )
        < p
    )

    mask = ensure_at_least_one_observed(mask, generator)
    return ensure_at_least_one_missing(
        mask,
        candidate_columns=np.arange(X.shape[1], dtype=np.int64),
        generator=generator,
    )


def make_training_mask(
    mask_basis: torch.Tensor,
    mask_type: str,
    ratio: float,
    np_rng: np.random.RandomState,
    generator: torch.Generator,
) -> torch.Tensor:
    if mask_type == "MCAR":
        return make_mcar_mask(mask_basis, ratio, generator)
    if mask_type == "MAR":
        return make_mar_mask(mask_basis, ratio, np_rng, generator)
    if mask_type == "MNAR":
        return make_mnar_logistic_t2_mask(mask_basis, ratio, np_rng, generator)
    raise ValueError(f"Unsupported mask type: {mask_type}")


def extend_feature_mask_to_model_input(
    feature_mask: torch.Tensor,
    prepper,
    model_input_dim: int,
) -> torch.Tensor:
    if feature_mask.shape[1] == model_input_dim:
        return feature_mask.to(dtype=torch.float32)

    mask_np = feature_mask.detach().cpu().numpy()[None, ...]
    extended = prepper.extend_mask(mask_np, encoding="OHE")[0]
    if extended.shape[1] != model_input_dim:
        raise ValueError(
            "Extended training mask width mismatch: "
            f"{extended.shape[1]} != {model_input_dim}"
        )
    return torch.tensor(extended, dtype=torch.float32)


# -----------------------------------------------------------------------------
# Conditional epsilon-only training
# -----------------------------------------------------------------------------


def make_conditional_training_input(
    batch_clean: torch.Tensor,
    batch_noised: torch.Tensor,
    missing_mask: torch.Tensor,
):
    missing_mask = missing_mask.to(
        device=batch_clean.device,
        dtype=batch_clean.dtype,
    )
    if missing_mask.shape != batch_clean.shape:
        raise ValueError(
            f"Mask/input shape mismatch: {missing_mask.shape} != {batch_clean.shape}"
        )

    model_input = (
        missing_mask * batch_noised
        + (1.0 - missing_mask) * batch_clean
    )
    return model_input, missing_mask


def masked_epsilon_mse(
    predicted_epsilon: torch.Tensor,
    target_epsilon: torch.Tensor,
    missing_mask: torch.Tensor,
) -> torch.Tensor:
    """Global masked-cell MSE, not row-wise reweighted MSE."""
    mask = missing_mask.to(dtype=predicted_epsilon.dtype)
    squared_error = (predicted_epsilon - target_epsilon) ** 2
    denominator = mask.sum().clamp_min(1.0)
    return (squared_error * mask).sum() / denominator


def compute_learning_rate(
    epoch_progress: float,
    base_lr: float,
    min_lr: float,
    warmup_epochs: int,
    total_epochs: int,
) -> float:
    if warmup_epochs > 0 and epoch_progress < warmup_epochs:
        return base_lr * epoch_progress / warmup_epochs

    cosine_epochs = max(total_epochs - warmup_epochs, 1)
    cosine_progress = (epoch_progress - warmup_epochs) / cosine_epochs
    cosine_progress = min(max(cosine_progress, 0.0), 1.0)
    return min_lr + 0.5 * (base_lr - min_lr) * (
        1.0 + math.cos(math.pi * cosine_progress)
    )


def set_optimizer_lr(optimizer, lr: float) -> None:
    for param_group in optimizer.param_groups:
        param_group["lr"] = lr


def load_model_checkpoint(model, checkpoint_path: str, device: str) -> None:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    if isinstance(checkpoint, dict):
        if "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        elif "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        elif "model" in checkpoint and isinstance(checkpoint["model"], dict):
            state_dict = checkpoint["model"]
        else:
            state_dict = checkpoint
    else:
        raise TypeError(f"Unsupported checkpoint type: {type(checkpoint).__name__}")

    if state_dict and all(key.startswith("module.") for key in state_dict):
        state_dict = {
            key[len("module."):]: value
            for key, value in state_dict.items()
        }
    model.load_state_dict(state_dict, strict=True)


def run_train_epoch(
    model,
    X_train: torch.Tensor,
    train_mask_basis: torch.Tensor,
    prepper,
    model_input_dim: int,
    mask_type: str,
    ratio: float,
    diffusion_config,
    timesteps_count: int,
    device: str,
    optimizer,
    epoch: int,
    total_epochs: int,
    batch_size: int,
    num_workers: int,
    accum_iter: int,
    base_lr: float,
    min_lr: float,
    warmup_epochs: int,
    base_seed: int,
    ema: ModelEMA | None = None,
):
    model.train()
    optimizer.zero_grad(set_to_none=True)

    case_offset = (
        MASK_TYPE_ORDER[mask_type] * 1_000_000
        + int(round(ratio * 100)) * 10_000
    )
    epoch_seed = int(base_seed + case_offset + epoch * 100)

    mask_start = time.perf_counter()
    np_rng = np.random.RandomState(epoch_seed)
    mask_generator = torch.Generator(device="cpu")
    mask_generator.manual_seed(epoch_seed + 1)

    feature_mask = make_training_mask(
        mask_basis=train_mask_basis,
        mask_type=mask_type,
        ratio=ratio,
        np_rng=np_rng,
        generator=mask_generator,
    )
    realized_ratio = float(feature_mask.float().mean().item())

    model_mask = extend_feature_mask_to_model_input(
        feature_mask,
        prepper,
        model_input_dim,
    ).cpu()
    mask_seconds = time.perf_counter() - mask_start

    shuffle_generator = torch.Generator(device="cpu")
    shuffle_generator.manual_seed(epoch_seed + 2)
    loader = DataLoader(
        TensorDataset(X_train, model_mask),
        batch_size=batch_size,
        shuffle=True,
        generator=shuffle_generator,
        num_workers=num_workers,
        pin_memory=device.startswith("cuda"),
    )

    diffusion_generator = make_device_generator(device, epoch_seed + 3)

    total_loss = 0.0
    total_count = 0
    num_batches = len(loader)
    last_lr = optimizer.param_groups[0]["lr"]
    train_start = time.perf_counter()

    for batch_index, (batch, missing_mask) in enumerate(loader):
        if batch_index % accum_iter == 0:
            epoch_progress = epoch + batch_index / max(num_batches, 1)
            last_lr = compute_learning_rate(
                epoch_progress,
                base_lr,
                min_lr,
                warmup_epochs,
                total_epochs,
            )
            set_optimizer_lr(optimizer, last_lr)

        batch_clean = batch.to(device, non_blocking=True)
        missing_mask = missing_mask.to(device, non_blocking=True)

        batch_noised, timesteps, epsilon = make_noised_batch(
            batch,
            diffusion_config,
            timesteps_count,
            device,
            diffusion_generator,
        )
        model_input, loss_mask = make_conditional_training_input(
            batch_clean,
            batch_noised,
            missing_mask,
        )

        epsilon_pred = model(
            model_input,
            timesteps,
            missing_mask=loss_mask,
        )
        raw_loss = masked_epsilon_mse(
            epsilon_pred,
            epsilon,
            loss_mask,
        )
        (raw_loss / accum_iter).backward()

        is_accumulation_end = (batch_index + 1) % accum_iter == 0
        is_last_batch = batch_index + 1 == num_batches
        if is_accumulation_end or is_last_batch:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if ema is not None:
                ema.update(model)

        current_batch_size = batch.shape[0]
        total_loss += raw_loss.item() * current_batch_size
        total_count += current_batch_size

    if device.startswith("cuda"):
        torch.cuda.synchronize(device)
    train_seconds = time.perf_counter() - train_start

    return (
        total_loss / max(total_count, 1),
        last_lr,
        realized_ratio,
        mask_seconds,
        train_seconds,
    )


# -----------------------------------------------------------------------------
# Inference samplers (not used for checkpoint selection during training)
# -----------------------------------------------------------------------------


@torch.no_grad()
def conditional_eps(
    model,
    x_state: torch.Tensor,
    X_observed: torch.Tensor,
    mask_float: torch.Tensor,
    t_index: int,
):
    t_batch = torch.full(
        (x_state.shape[0],),
        int(t_index),
        dtype=torch.long,
        device=x_state.device,
    )
    x_cond = mask_float * x_state + (1.0 - mask_float) * X_observed
    return model(x_cond, t_batch, missing_mask=mask_float)


@torch.no_grad()
def sample_conditional_ddpm(
    model,
    X_observed: torch.Tensor,
    mask_float: torch.Tensor,
    diffusion_config,
    timesteps_count: int,
    generator: torch.Generator,
):
    """Canonical full-step DDPM sampler.

    Uses sqrt(posterior_variance) * z, i.e. posterior standard deviation,
    rather than the legacy variance * z update.
    """
    x_t = torch.randn(
        X_observed.shape,
        dtype=X_observed.dtype,
        device=X_observed.device,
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

        eps_pred = conditional_eps(
            model,
            x_t,
            X_observed,
            mask_float,
            t,
        )

        beta_t = 1.0 - alpha_t
        x_prev_mean = (
            x_t / torch.sqrt(alpha_t)
            - beta_t
            / (torch.sqrt(alpha_t) * torch.sqrt(1.0 - alpha_bar_t))
            * eps_pred
        )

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
            x_t = x_prev_mean + torch.sqrt(posterior_variance) * noise
        else:
            x_t = x_prev_mean

    return (
        x_t * mask_float
        + (1.0 - mask_float) * X_observed
    )


def make_sampling_indices(timesteps_count: int, sampling_steps: int):
    if sampling_steps <= 0 or sampling_steps >= timesteps_count:
        return list(range(timesteps_count - 1, -1, -1))

    idx = np.rint(
        np.linspace(timesteps_count - 1, 0, sampling_steps)
    ).astype(np.int64)
    idx = np.unique(idx)[::-1]

    if idx[0] != timesteps_count - 1:
        idx = np.concatenate(([timesteps_count - 1], idx))
    if idx[-1] != 0:
        idx = np.concatenate((idx, [0]))
    return [int(v) for v in idx]


def sigma_from_alpha_bar(alpha_bar: torch.Tensor) -> torch.Tensor:
    alpha_bar = alpha_bar.clamp(min=1e-12, max=1.0 - 1e-12)
    return torch.sqrt((1.0 - alpha_bar) / alpha_bar)


def alpha_from_sigma(sigma: torch.Tensor) -> torch.Tensor:
    return torch.rsqrt(1.0 + sigma * sigma)


def nearest_timestep_for_sigma(
    sigma_value: torch.Tensor,
    sigma_schedule: torch.Tensor,
) -> int:
    """Return the discrete model timestep whose sigma is nearest sigma_value."""
    target = sigma_value.to(
        device=sigma_schedule.device,
        dtype=sigma_schedule.dtype,
    )
    index = torch.argmin(torch.abs(sigma_schedule - target))
    return int(index.item())


@torch.no_grad()
def ode_eps_from_y(
    model,
    y_state: torch.Tensor,
    sigma_value: torch.Tensor,
    t_index: int,
    X_observed: torch.Tensor,
    mask_float: torch.Tensor,
):
    alpha_value = alpha_from_sigma(sigma_value).to(
        device=y_state.device,
        dtype=y_state.dtype,
    )
    x_state = alpha_value * y_state
    return conditional_eps(
        model,
        x_state,
        X_observed,
        mask_float,
        t_index,
    )


@torch.no_grad()
def sample_conditional_ode(
    model,
    X_observed: torch.Tensor,
    mask_float: torch.Tensor,
    diffusion_config,
    timesteps_count: int,
    generator: torch.Generator,
    solver: str = "ode_rk4",
    sampling_steps: int = 100,
):
    """Deterministic VP ODE sampler in sigma coordinates.

    For RK4, sigma_mid = (sigma_cur + sigma_next)/2 is generally NOT the
    sigma associated with (t_cur+t_next)/2 because sigma(t) is nonlinear.
    Therefore k2/k3 use the discrete timestep with sigma nearest sigma_mid.
    """
    if solver not in {"ode_euler", "ode_heun", "ode_rk4"}:
        raise ValueError(f"Invalid ODE solver: {solver}")

    indices = make_sampling_indices(timesteps_count, sampling_steps)
    device = X_observed.device
    dtype = X_observed.dtype

    alpha_bars = diffusion_config["Alpha_bar"].to(device=device, dtype=dtype)
    sigma_schedule = sigma_from_alpha_bar(alpha_bars)

    t_start = indices[0]
    alpha_start = torch.sqrt(alpha_bars[t_start]).clamp_min(1e-8)
    x_start = torch.randn(
        X_observed.shape,
        dtype=dtype,
        device=device,
        generator=generator,
    )
    y = x_start / alpha_start

    for i in range(len(indices) - 1):
        t_cur = indices[i]
        t_next = indices[i + 1]
        sigma_cur = sigma_schedule[t_cur]
        sigma_next = sigma_schedule[t_next]
        h = sigma_next - sigma_cur

        k1 = ode_eps_from_y(
            model,
            y,
            sigma_cur,
            t_cur,
            X_observed,
            mask_float,
        )

        if solver == "ode_euler":
            y_next = y + h * k1 * mask_float

        elif solver == "ode_heun":
            y_euler = y + h * k1 * mask_float
            k2 = ode_eps_from_y(
                model,
                y_euler,
                sigma_next,
                t_next,
                X_observed,
                mask_float,
            )
            y_next = y + h * 0.5 * (k1 + k2) * mask_float

        else:  # ode_rk4
            sigma_mid = 0.5 * (sigma_cur + sigma_next)
            t_mid = nearest_timestep_for_sigma(
                sigma_mid,
                sigma_schedule,
            )

            k2 = ode_eps_from_y(
                model,
                y + 0.5 * h * k1 * mask_float,
                sigma_mid,
                t_mid,
                X_observed,
                mask_float,
            )
            k3 = ode_eps_from_y(
                model,
                y + 0.5 * h * k2 * mask_float,
                sigma_mid,
                t_mid,
                X_observed,
                mask_float,
            )
            k4 = ode_eps_from_y(
                model,
                y + h * k3 * mask_float,
                sigma_next,
                t_next,
                X_observed,
                mask_float,
            )
            y_next = y + (h / 6.0) * (
                k1 + 2.0 * k2 + 2.0 * k3 + k4
            ) * mask_float

        y = y_next

    # Denoise from the smallest trained sigma (t=0) to x0.
    t_final = indices[-1]
    sigma_final = sigma_schedule[t_final]
    eps_final = ode_eps_from_y(
        model,
        y,
        sigma_final,
        t_final,
        X_observed,
        mask_float,
    )
    x0_pred = y - sigma_final * eps_final

    return (
        x0_pred * mask_float
        + (1.0 - mask_float) * X_observed
    )


# -----------------------------------------------------------------------------
# Main training entry point
# -----------------------------------------------------------------------------


def main():
    args = parse_args()

    if args.epochs < 1:
        raise ValueError("--epochs must be >= 1")
    if args.accum_iter < 1:
        raise ValueError("--accum_iter must be >= 1")
    if args.start_epoch < 0:
        raise ValueError("--start_epoch must be >= 0")
    if args.save_interval < 0:
        raise ValueError("--save_interval must be >= 0")
    if args.timesteps < 2:
        raise ValueError("--timesteps must be >= 2")
    if not 0.0 <= args.ema_decay < 1.0:
        raise ValueError("--ema_decay must be in [0, 1)")

    mask_type = normalize_mask_type(args.mask_type)
    ratio, ratio_percent = normalize_ratio(args.ratio)
    case_name = f"{mask_type}_rate{ratio_percent}"

    if not args.save_name:
        args.save_name = f"ddpm_{args.dataname}_{args.scaler}_{case_name}.pt"
    if Path(args.save_name).suffix == "":
        args.save_name += ".pt"

    if args.gpu != -1 and torch.cuda.is_available():
        device = f"cuda:{args.gpu}"
    else:
        device = "cpu"

    seed_everything(args.seed)

    # Explicitly do not load validation/test/full-data split for this trainer.
    prepper = Preprocessor(
        args.dataname,
        load_val=False,
        load_test=False,
        fit_encoders_on_train=True,
        load_full=False,
    )

    train_X_raw = prepper.encodeDf("OHE", prepper.df_train)
    train_mask_basis_np = prepper.encodeDf("Ordinal", prepper.df_train)

    num_numeric = prepper.numerical_indices_np_end
    in_dim = train_X_raw.shape[1]

    numeric_indices = prepper.info["num_col_idx"]
    numeric_feature_names = [
        str(prepper.df_train.columns[idx])
        for idx in numeric_indices
    ]

    train_numeric_raw = train_X_raw[:, :num_numeric].astype(np.float64)
    numeric_scaler = NumericScaler(
        mode="standard",
        feature_names=numeric_feature_names,
    ).fit(train_numeric_raw)
    train_numeric_scaled = numeric_scaler.transform(train_numeric_raw)

    X_train_np = np.concatenate(
        (train_numeric_scaled, train_X_raw[:, num_numeric:]),
        axis=1,
    ).astype(np.float32)

    X_train = torch.tensor(X_train_np, dtype=torch.float32)
    train_mask_basis = torch.tensor(
        train_mask_basis_np,
        dtype=torch.float32,
    )

    diffusion_config = build_diffusion_config(
        args.noise_schedule,
        args.timesteps,
        args.beta_0,
        args.beta_T,
        cosine_s=args.cosine_s,
    )

    model = TransformerDiffusion(
        in_dim=in_dim,
        embedding_dim=args.embedding_dim,
        encoder_depth=args.encoder_depth,
        decoder_depth=args.decoder_depth,
        num_heads=args.num_heads,
        decoder_num_heads=args.decoder_num_heads,
        mlp_ratio=args.mlp_ratio,
        dropout=args.dropout,
    ).to(device)

    if args.load_ckpt:
        if not os.path.isfile(args.load_ckpt):
            raise FileNotFoundError(f"Checkpoint not found: {args.load_ckpt}")
        load_model_checkpoint(model, args.load_ckpt, device)
        print(f"[INFO] loaded model weights: {args.load_ckpt}")
    else:
        print("[INFO] training from scratch")

    # Created after an optional warm start so the average starts from it.
    ema = ModelEMA(model, args.ema_decay) if args.ema_decay > 0 else None

    # Do not pretend the nominal batch is larger than the whole dataset when
    # applying linear LR scaling.
    effective_batch_size = min(
        args.batch_size * args.accum_iter,
        len(X_train),
    )
    actual_lr = args.blr * effective_batch_size / 256.0
    if args.min_lr > actual_lr:
        raise ValueError(
            f"--min_lr ({args.min_lr:g}) must be <= scaled base LR "
            f"({actual_lr:g}). Lower --min_lr or increase --blr."
        )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=actual_lr,
        betas=(args.beta1, args.beta2),
        weight_decay=args.weight_decay,
    )

    models_dir = Path(f"saved_models/{args.dataname}")
    models_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = models_dir / args.save_name
    stem = Path(args.save_name).stem
    raw_checkpoint_path = models_dir / f"{stem}_raw.pt"
    preprocessor_path = models_dir / f"{stem}_preprocessor.joblib"
    metadata_path = models_dir / f"{stem}_metadata.json"
    train_log_path = models_dir / f"{stem}_train.csv"

    # Keep a legacy `standard_scaler` key because older inference scripts may
    # already read that key. NumericScaler has the same transform/inverse API.
    preprocessor_bundle = {
        "numeric_scaler": numeric_scaler,
        "standard_scaler": numeric_scaler,
        "scaler_type": args.scaler,
        "numeric_feature_names": numeric_feature_names,
        "num_numeric": num_numeric,
        "pipeline": "train_only_zscore",
        "feature_ranges": None,
        "training_mask_type": mask_type,
        "training_ratio": ratio,
        "training_objective": "masked_epsilon_mse",
        "mask_conditioning": True,
        "noise_schedule": args.noise_schedule,
        "cosine_s": args.cosine_s,
    }
    joblib.dump(preprocessor_bundle, preprocessor_path)

    metadata = {
        "case": case_name,
        "dataname": args.dataname,
        "mask_type": mask_type,
        "ratio": ratio,
        "scaler": args.scaler,
        "numeric_feature_names": numeric_feature_names,
        "training_objective": "masked_epsilon_mse",
        "conditioning": "value+feature+timestep+missing_mask",
        "timesteps": args.timesteps,
        "beta_0": args.beta_0,
        "beta_T": args.beta_T,
        "noise_schedule": args.noise_schedule,
        "cosine_s": args.cosine_s,
        "ema_decay": args.ema_decay,
        "checkpoint_weights": "ema" if ema is not None else "raw",
        "raw_checkpoint": str(raw_checkpoint_path) if ema is not None else None,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "blr": args.blr,
        "actual_lr": actual_lr,
        "min_lr": args.min_lr,
        "warmup_epochs": args.warmup_epochs,
        "weight_decay": args.weight_decay,
        "embedding_dim": args.embedding_dim,
        "encoder_depth": args.encoder_depth,
        "decoder_depth": args.decoder_depth,
        "num_heads": args.num_heads,
        "decoder_num_heads": args.decoder_num_heads,
        "mlp_ratio": args.mlp_ratio,
        "dropout": args.dropout,
        "seed": args.seed,
        "data_dir": DATA_DIR,
        "checkpoint": str(checkpoint_path),
        "preprocessor": str(preprocessor_path),
        "ddpm_sampler": "canonical_posterior_std",
        "rk4_midpoint_timestep": "nearest_sigma",
    }

    print("\n" + "=" * 72)
    print(f"CASE                 : {case_name}")
    print(f"Dataset              : {args.dataname}")
    print(f"Device               : {device}")
    print(f"Rows                 : {len(X_train)}")
    print(f"Model input dim      : {in_dim}")
    print(f"Numerical features   : {numeric_feature_names}")
    print(f"Scaler               : {args.scaler}")
    print(f"Train mechanism      : {mask_type}")
    print(f"Train target ratio   : {ratio:.2f}")
    print("Train mask           : freshly generated every epoch")
    print("Objective            : masked epsilon MSE only")
    print("Mask embedding       : enabled")
    print(f"Diffusion timesteps  : {args.timesteps}")
    print(f"Noise schedule       : {args.noise_schedule}")
    print(
        "EMA                  : "
        + (f"decay={args.ema_decay}" if ema is not None else "disabled")
    )
    steps_per_epoch = math.ceil(len(X_train) / args.batch_size)
    print(
        "Optimizer steps      : "
        f"~{math.ceil(steps_per_epoch / args.accum_iter) * args.epochs}"
    )
    print(f"Effective batch size : {effective_batch_size}")
    print(f"Scaled base LR       : {actual_lr:.6g}")
    print(f"Minimum LR           : {args.min_lr:.6g}")
    print(f"Data dir             : {DATA_DIR}")
    print(f"Final checkpoint     : {checkpoint_path}")
    print("=" * 72)

    end_epoch = args.start_epoch + args.epochs
    records = []

    pbar = tqdm(
        range(args.start_epoch, end_epoch),
        total=args.epochs,
        desc=case_name,
    )

    for epoch in pbar:
        (
            train_loss,
            current_lr,
            realized_ratio,
            mask_seconds,
            train_seconds,
        ) = run_train_epoch(
            model=model,
            X_train=X_train,
            train_mask_basis=train_mask_basis,
            prepper=prepper,
            model_input_dim=in_dim,
            mask_type=mask_type,
            ratio=ratio,
            diffusion_config=diffusion_config,
            timesteps_count=args.timesteps,
            device=device,
            optimizer=optimizer,
            epoch=epoch,
            total_epochs=end_epoch,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            accum_iter=args.accum_iter,
            base_lr=actual_lr,
            min_lr=args.min_lr,
            warmup_epochs=args.warmup_epochs,
            base_seed=args.seed,
            ema=ema,
        )

        epoch_number = epoch + 1
        records.append(
            {
                "Epoch": epoch_number,
                "Train Masked Epsilon MSE": train_loss,
                "Train Realized Missing Ratio": realized_ratio,
                "LR": current_lr,
                "Mask Seconds": mask_seconds,
                "Train Seconds": train_seconds,
            }
        )

        # Write a tiny CSV without requiring pandas in this trainer.
        if epoch_number == 1:
            train_log_path.write_text(
                "Epoch,Train Masked Epsilon MSE,Train Realized Missing Ratio,LR,"
                "Mask Seconds,Train Seconds\n",
                encoding="utf-8",
            )
        with train_log_path.open("a", encoding="utf-8") as f:
            f.write(
                f"{epoch_number},{train_loss:.12g},"
                f"{realized_ratio:.12g},{current_lr:.12g},"
                f"{mask_seconds:.4f},{train_seconds:.4f}\n"
            )

        if args.save_interval > 0 and epoch_number % args.save_interval == 0:
            periodic_path = models_dir / f"{stem}_epoch{epoch_number}.pt"
            torch.save(
                (ema if ema is not None else model).state_dict(),
                periodic_path,
            )

        pbar.set_postfix(
            loss=f"{train_loss:.6f}",
            mask=f"{realized_ratio:.3f}",
            lr=f"{current_lr:.2e}",
            t_mask=f"{mask_seconds:.1f}s",
            t_train=f"{train_seconds:.1f}s",
        )

    # No validation set is used: save the final trained state.
    # With EMA, the main checkpoint holds the EMA weights (use these for
    # inference); the raw optimizer weights go to <stem>_raw.pt.
    if ema is not None:
        torch.save(ema.state_dict(), checkpoint_path)
        torch.save(model.state_dict(), raw_checkpoint_path)
    else:
        torch.save(model.state_dict(), checkpoint_path)
    metadata["final_epoch"] = end_epoch
    metadata["final_train_loss"] = records[-1]["Train Masked Epsilon MSE"]
    metadata["final_realized_missing_ratio"] = records[-1][
        "Train Realized Missing Ratio"
    ]
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("\n[DONE]")
    print(f"Case          : {case_name}")
    print(f"Final epoch   : {end_epoch}")
    print(f"Final loss    : {records[-1]['Train Masked Epsilon MSE']:.6f}")
    print(
        f"Checkpoint    : {checkpoint_path}"
        + (" (EMA weights)" if ema is not None else "")
    )
    if ema is not None:
        print(f"Raw weights   : {raw_checkpoint_path}")
    print(f"Preprocessor  : {preprocessor_path}")
    print(f"Train log     : {train_log_path}")
    print(f"Metadata      : {metadata_path}")


if __name__ == "__main__":
    main()