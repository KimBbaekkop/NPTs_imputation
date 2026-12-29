import argparse
import glob
import os
import re
import shutil
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

import model_mae

EPS = 1e-8
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CKPT_RE = re.compile(r"(?:adni_)?(0\d+)_(mcar|mar|mnar)\.pt$")
MODE_DIR_MAP = {"mcar": "MCAR", "mar": "MAR", "mnar": "MNAR"}


def get_args(argv=None):
    parser = argparse.ArgumentParser(description="Run ReMasker inference on test.csv with the saved test masks.")
    parser.add_argument("--input", required=True, help="Input test CSV path.")
    parser.add_argument("--train-input", required=True, help="Train CSV used to fit z-score and min-max scaling statistics.")
    parser.add_argument("--checkpoint-dir", default=None, help="Directory with <ratio>_<mode>.pt checkpoints (not needed when checkpoint paths are passed in).")
    parser.add_argument("--checkpoint-glob", default="adni_0*_m*.pt")
    parser.add_argument("--mask-root", required=True, help="Root containing rate*/MODE/test_mask_*.npy files.")
    parser.add_argument("--mnar-mask-dir", default="MNAR", help="MNAR mask subdirectory name (e.g. MNAR_logistic_T2).")
    parser.add_argument("--trials", default="0,1,2,3,4,5,6,7,8,9", help="Comma-separated trial ids.")
    parser.add_argument("--output-dir", required=True, help="Root output directory.")
    parser.add_argument("--output-prefix", default="adni_test", help="Output CSV prefix.")
    parser.add_argument("--summary-prefix", default=None, help="Summary CSV prefix. Defaults to --output-prefix.")
    parser.add_argument("--infer-batch-size", default=512, type=int)
    parser.add_argument("--save-masked-input", action="store_true", help="Also save CSVs with masks applied as NaN before inference.")
    parser.add_argument("--seed-layout", action="store_true", help="Under output-dir, write remasker/rate*/MODE/test_imputed_*.csv and save the source masks as NPY and CSV.")
    return parser.parse_args(argv)


def parse_trials(raw):
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def checkpoint_key(path):
    match = CKPT_RE.search(os.path.basename(path))
    if not match:
        return None
    ratio_key, train_mode = match.groups()
    return ratio_key, train_mode



def output_folder(output_dir, train_mode, rate, mask_mode_dir=None):
    return Path(output_dir) / train_mode / f"rate{rate}" / (mask_mode_dir or MODE_DIR_MAP[train_mode])

def find_checkpoints(checkpoint_dir, checkpoint_glob):
    paths = sorted(glob.glob(os.path.join(checkpoint_dir, checkpoint_glob)))
    return [p for p in paths if checkpoint_key(p) is not None]


def build_model(config):
    model = model_mae.MaskedAutoencoder(
        rec_len=config["rec_len"],
        embed_dim=config["embed_dim"],
        depth=config["depth"],
        num_heads=config["num_heads"],
        decoder_embed_dim=config["embed_dim"],
        decoder_depth=config["decoder_depth"],
        decoder_num_heads=config["num_heads"],
        mlp_ratio=config["mlp_ratio"],
        norm_layer=partial(nn.LayerNorm, eps=EPS),
        norm_field_loss=config.get("norm_field_loss", False),
        encode_func=config.get("encode_func", "linear"),
        masking_mode=config.get("masking_mode", "mcar"),
        masking_strength=config.get("masking_strength", 0.5),
    )
    return model


def load_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu")
    model = build_model(checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE)
    model.eval()
    return checkpoint, model


def impute_features(X_raw_df, checkpoint, model, infer_batch_size):
    feature_cols = checkpoint["feature_cols"]
    X_np = X_raw_df[feature_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)

    min_val = checkpoint["norm_parameters"]["min"].astype(np.float32)
    max_val = checkpoint["norm_parameters"]["max"].astype(np.float32)

    X_norm = (X_np - min_val) / (max_val - min_val + EPS)
    M_np = (~np.isnan(X_norm)).astype(np.float32)
    X_norm = np.nan_to_num(X_norm, nan=0.0)

    X = torch.from_numpy(X_norm).to(DEVICE)
    M = torch.from_numpy(M_np).to(DEVICE)

    imputed_norm = np.zeros_like(X_norm, dtype=np.float32)
    observed_counts = M.sum(dim=1).detach().cpu().numpy().astype(np.int64)

    with torch.no_grad():
        for observed_count in sorted(np.unique(observed_counts)):
            group_indices = np.where(observed_counts == observed_count)[0]
            for start in range(0, len(group_indices), infer_batch_size):
                batch_indices = group_indices[start:start + infer_batch_size]
                idx = torch.as_tensor(batch_indices, device=DEVICE, dtype=torch.long)
                samples = X.index_select(0, idx).unsqueeze(dim=1)
                masks = M.index_select(0, idx)
                _, pred, _, _ = model(samples, masks)
                imputed_norm[batch_indices] = pred.squeeze(dim=2).detach().cpu().numpy()

    imputed = imputed_norm * (max_val - min_val + EPS) + min_val
    observed = np.nan_to_num(X_np, nan=0.0)
    combined = M_np * observed + (1.0 - M_np) * imputed
    return pd.DataFrame(combined, columns=feature_cols, index=X_raw_df.index)


def apply_trial_mask(df, mask_array, feature_cols):
    missing_cols = [col for col in feature_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Input CSV missing checkpoint feature columns: {missing_cols}")
    expected_shape = (len(df), len(feature_cols))
    if mask_array.shape != expected_shape:
        raise ValueError(f"Mask shape {mask_array.shape} != expected {expected_shape}")

    masked_df = df.copy()
    feature_mask = pd.DataFrame(mask_array.astype(bool), columns=feature_cols, index=df.index)
    for col in feature_cols:
        masked_df.loc[feature_mask[col].to_numpy(), col] = np.nan
    return masked_df, feature_mask


def load_scaling_stats(path, feature_cols):
    train_df = pd.read_csv(path)
    missing_cols = [col for col in feature_cols if col not in train_df.columns]
    if missing_cols:
        raise ValueError(f"Train CSV missing feature columns: {missing_cols}")
    features = train_df[feature_cols].apply(pd.to_numeric, errors="coerce")
    return {
        "mean": features.mean(axis=0),
        "std": features.std(axis=0, ddof=0).replace(0, np.nan),
        "min": features.min(axis=0),
        "range": (features.max(axis=0) - features.min(axis=0)).replace(0, np.nan),
    }


def safe_metric(diff):
    valid = np.isfinite(diff)
    if not valid.any():
        return np.nan, np.nan, 0
    mse = float(np.mean(diff[valid] ** 2))
    return mse, float(np.sqrt(mse)), int(valid.sum())


def masked_cell_metrics(original_df, imputed_df, feature_mask, feature_cols, scaling_stats):
    rows = []
    total_diffs = {"raw": [], "z": [], "minmax": []}
    for col in feature_cols:
        mask = feature_mask[col].to_numpy(dtype=bool)
        true = pd.to_numeric(original_df.loc[mask, col], errors="coerce").to_numpy(dtype=float)
        pred = pd.to_numeric(imputed_df.loc[mask, col], errors="coerce").to_numpy(dtype=float)
        raw_diff = pred - true
        z_diff = ((pred - scaling_stats["mean"][col]) / scaling_stats["std"][col]
                  - (true - scaling_stats["mean"][col]) / scaling_stats["std"][col])
        minmax_diff = ((pred - scaling_stats["min"][col]) / scaling_stats["range"][col]
                       - (true - scaling_stats["min"][col]) / scaling_stats["range"][col])

        metrics = {}
        for name, diff in (("raw", raw_diff), ("z", z_diff), ("minmax", minmax_diff)):
            mse, rmse, n_eval = safe_metric(diff)
            metrics[f"{name}_mse"] = mse
            metrics[f"{name}_rmse"] = rmse
            if name == "raw":
                metrics["n_eval"] = n_eval
            total_diffs[name].extend(diff[np.isfinite(diff)].tolist())

        rows.append({"feature": col, "n_masked": int(mask.sum()), **metrics})

    overall = {}
    for name, values in total_diffs.items():
        mse, rmse, n_eval = safe_metric(np.asarray(values, dtype=float))
        overall[f"{name}_mse"] = mse
        overall[f"{name}_rmse"] = rmse
        if name == "raw":
            overall["n_eval"] = n_eval
    return rows, overall


def main(argv=None, *, checkpoint_paths=None, checkpoint_loader=load_checkpoint, mask_columns=None):
    args = get_args(argv)
    input_path = Path(args.input)
    if not input_path.exists():
        raise FileNotFoundError(f"Input CSV not found: {input_path}")

    trials = parse_trials(args.trials)
    checkpoints = checkpoint_paths if checkpoint_paths is not None else find_checkpoints(args.checkpoint_dir, args.checkpoint_glob)
    if not checkpoints:
        raise FileNotFoundError(f"No checkpoints found in {args.checkpoint_dir} matching {args.checkpoint_glob}")

    df = pd.read_csv(input_path)
    train_input_path = Path(args.train_input)
    if not train_input_path.exists():
        raise FileNotFoundError(f"Train CSV not found: {train_input_path}")
    os.makedirs(args.output_dir, exist_ok=True)

    print(f"Using device: {DEVICE}")
    print(f"Input: {input_path} ({len(df)} rows)")
    print(f"Scaling statistics: {train_input_path}")
    print(f"Checkpoints: {len(checkpoints)}")
    print(f"Trials: {trials}")
    print("Mask matching: checkpoint rate/mode -> identical test-mask rate/mode")
    print(f"Output root: {args.output_dir}")

    summary_rows = []
    feature_mse_rows = []
    saved = []
    scaling_stats_cache = {}

    for checkpoint_path in checkpoints:
        checkpoint, model = checkpoint_loader(checkpoint_path)
        config = checkpoint["model_config"]
        rate = round(config["mask_ratio"] * 100)
        if checkpoint_paths is None:
            ratio_key, train_mode = checkpoint_key(checkpoint_path)
        else:
            ratio_key, train_mode = f"{rate:03d}", config["masking_mode"]
        feature_cols = checkpoint["feature_cols"]
        feature_key = tuple(feature_cols)
        if feature_key not in scaling_stats_cache:
            scaling_stats_cache[feature_key] = load_scaling_stats(train_input_path, feature_cols)
        scaling_stats = scaling_stats_cache[feature_key]
        ratio_value = float(checkpoint["model_config"]["mask_ratio"])
        rate = int(round(ratio_value * 100))
        mask_mode_dir = args.mnar_mask_dir if train_mode == "mnar" else MODE_DIR_MAP[train_mode]
        if args.seed_layout:
            out_dir = Path(args.output_dir) / "remasker" / f"rate{rate}" / MODE_DIR_MAP[train_mode]
        else:
            out_dir = output_folder(args.output_dir, train_mode, rate, mask_mode_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n===== {os.path.basename(checkpoint_path)} =====")
        print(f"Mask folder: rate{rate}/{mask_mode_dir} -> {out_dir}")

        for trial in trials:
                mask_path = Path(args.mask_root) / f"rate{rate}" / mask_mode_dir / f"test_mask_{trial}.npy"
                if not mask_path.exists():
                    raise FileNotFoundError(f"Mask not found: {mask_path}")

                source_mask = np.load(mask_path, allow_pickle=False)
                mask_array = source_mask
                if mask_columns is not None:
                    if len(feature_cols) != len(mask_columns) or set(feature_cols) != set(mask_columns):
                        raise ValueError(f"Mask columns do not match checkpoint features: {checkpoint_path}")
                    if mask_array.shape != (len(df), len(mask_columns)):
                        raise ValueError(f"Unexpected mask shape {mask_array.shape}: {mask_path}")
                    mask_array = mask_array[:, [mask_columns.index(col) for col in feature_cols]]
                masked_df, feature_mask = apply_trial_mask(df, mask_array, feature_cols)
                imputed_features = impute_features(masked_df, checkpoint, model, args.infer_batch_size)

                output_df = df.copy()
                output_df[feature_cols] = output_df[feature_cols].astype(float)
                for col in feature_cols:
                    missing = masked_df[col].isna()
                    if missing.any():
                        output_df.loc[missing, col] = imputed_features.loc[missing, col].to_numpy()

                out_name = f"{args.output_prefix}_trial{trial}.csv"
                if args.seed_layout:
                    out_name = f"test_imputed_{trial}.csv"
                    shutil.copyfile(mask_path, out_dir / mask_path.name)
                    mask_csv_path = out_dir / mask_path.with_suffix(".csv").name
                    mask_header = feature_cols if mask_columns is None else mask_columns
                    pd.DataFrame(source_mask.astype(np.uint8), columns=mask_header).to_csv(
                        mask_csv_path, index=False
                    )
                out_path = out_dir / out_name
                output_df.to_csv(out_path, index=False)
                saved.append(str(out_path))

                if args.save_masked_input:
                    masked_name = f"{args.output_prefix}_trial{trial}_masked_input.csv"
                    masked_df.to_csv(out_dir / masked_name, index=False)

                feature_rows, metrics = masked_cell_metrics(
                    df, output_df, feature_mask, feature_cols, scaling_stats
                )
                for row in feature_rows:
                    row.update({
                        "ratio": ratio_key,
                        "ratio_value": ratio_value,
                        "rate": rate,
                        "train_mode": train_mode,
                        "mask_mode": train_mode,
                        "trial": trial,
                        "checkpoint": checkpoint_path,
                        "scaling_stats_path": str(train_input_path),
                    })
                    feature_mse_rows.append(row)

                summary_rows.append({
                    "ratio": ratio_key,
                    "ratio_value": ratio_value,
                    "rate": rate,
                    "train_mode": train_mode,
                    "mask_mode": train_mode,
                    "trial": trial,
                    "checkpoint": checkpoint_path,
                    "mask_path": str(mask_path),
                    "output_path": str(out_path),
                    "n_rows": len(df),
                    "n_masked_feature_cells": int(feature_mask.to_numpy().sum()),
                    "mse": metrics["raw_mse"],
                    "rmse": metrics["raw_rmse"],
                    "raw_mse": metrics["raw_mse"],
                    "raw_rmse": metrics["raw_rmse"],
                    "z_mse": metrics["z_mse"],
                    "z_rmse": metrics["z_rmse"],
                    "minmax_mse": metrics["minmax_mse"],
                    "minmax_rmse": metrics["minmax_rmse"],
                    "n_eval": metrics["n_eval"],
                    "best_epoch": checkpoint.get("best_epoch"),
                    "best_loss": checkpoint.get("best_loss"),
                    "scaling_stats_path": str(train_input_path),
                })
                rel_path = out_path.relative_to(Path(args.output_dir))
                print(
                    f"trial{trial}: saved {rel_path}, masked={int(feature_mask.to_numpy().sum())}, "
                    f"raw_rmse={metrics['raw_rmse']:.6f}, z_rmse={metrics['z_rmse']:.6f}, "
                    f"minmax_rmse={metrics['minmax_rmse']:.6f}"
                )

    summary_df = pd.DataFrame(summary_rows)
    feature_df = pd.DataFrame(feature_mse_rows)
    summary_prefix = args.summary_prefix or args.output_prefix
    summary_path = Path(args.output_dir) / f"{summary_prefix}_masked_inference_summary.csv"
    aggregate_path = Path(args.output_dir) / f"{summary_prefix}_masked_inference_aggregate_summary.csv"
    feature_path = Path(args.output_dir) / f"{summary_prefix}_masked_inference_feature_mse.csv"

    setting_cols = ["ratio", "ratio_value", "rate", "train_mode", "mask_mode", "checkpoint"]
    metric_cols = [
        "raw_mse", "raw_rmse", "z_mse", "z_rmse", "minmax_mse", "minmax_rmse"
    ]
    setting_groups = summary_df.groupby(setting_cols, dropna=False)
    aggregate_df = setting_groups[metric_cols].agg(["mean", "std"]).reset_index()
    aggregate_df.columns = [
        col if isinstance(col, str) else "_".join(part for part in col if part)
        for col in aggregate_df.columns
    ]
    aggregate_df["n_trials"] = setting_groups["trial"].nunique().to_numpy()

    for metric in metric_cols:
        summary_df[f"{metric}_mean"] = setting_groups[metric].transform("mean")
        summary_df[f"{metric}_std"] = setting_groups[metric].transform("std")

    summary_df.to_csv(summary_path, index=False)
    aggregate_df.to_csv(aggregate_path, index=False)
    feature_df.to_csv(feature_path, index=False)

    print("\nDone.")
    print(f"Saved summary: {summary_path}")
    print(f"Saved aggregate summary: {aggregate_path}")
    print(f"Saved feature MSE: {feature_path}")
    print(f"Saved imputed CSVs: {len(saved)}")


if __name__ == "__main__":
    main()
