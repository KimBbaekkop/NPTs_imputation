import argparse
import os
import sys

import pandas as pd
import numpy as np
import torch

from remasker_impute import ReMasker

def parse_feature_cols(raw, path=None):
    if path:
        with open(path, "r", encoding="utf-8") as f:
            raw = f.read().replace("\n", ",")
    if raw is None or raw.strip() == "":
        raise ValueError("Give the feature columns with --feature-cols or --feature-cols-file.")
    return [col.strip() for col in raw.split(",") if col.strip()]


def parse_masking_modes(raw):
    modes = [mode.strip().lower() for mode in raw.split(",") if mode.strip()]
    invalid = [mode for mode in modes if mode not in {"mcar", "mar", "mnar"}]
    if invalid:
        raise ValueError(f"Invalid masking modes: {invalid}. Use mcar, mar, or mnar.")
    if not modes:
        raise ValueError("At least one masking mode is required.")
    return modes


def add_mode_suffix(path, mode, default_ext):
    root, ext = os.path.splitext(path)
    return f"{root}_{mode}{ext or default_ext}"


def build_remasker_argv(args, masking_mode):
    argv = ["train_custom.py"]
    for name in [
        "batch_size",
        "max_epochs",
        "accum_iter",
        "mask_ratio",
        "embed_dim",
        "depth",
        "decoder_depth",
        "num_heads",
        "mlp_ratio",
        "encode_func",
        "masking_strength",
        "lr",
        "blr",
        "min_lr",
        "warmup_epochs",
    ]:
        value = getattr(args, name)
        if value is not None:
            argv.extend([f"--{name}", str(value)])
    argv.extend(["--masking_mode", masking_mode])
    if args.norm_field_loss:
        argv.extend(["--norm_field_loss", "True"])
    return argv


def get_args():
    parser = argparse.ArgumentParser(description="Train ReMasker on a custom CSV and save imputed output.")
    parser.add_argument("--input", required=True, help="Training CSV path.")
    parser.add_argument("--output", default=None, help="Output CSV path. Defaults to <input>_remasker_imputed.csv.")
    parser.add_argument("--feature-cols", default=None, help="Comma-separated feature columns.")
    parser.add_argument("--feature-cols-file", default=None, help="Optional text file containing feature columns, comma- or newline-separated.")
    parser.add_argument("--label-col", default="", help="Optional label column to preserve in the output. It is never used for training.")
    parser.add_argument("--keep-all-columns", action=argparse.BooleanOptionalAction, default=True, help="Save original columns too, replacing feature columns with imputed values. Use --no-keep-all-columns to save features + label only.")
    parser.add_argument("--checkpoint-output", default=None, help="Optional path to save a trained ReMasker checkpoint (.pt).")
    parser.add_argument("--final-checkpoint-output", default=None, help="Optional path to save epoch-max_epochs weights separately (.pt).")
    parser.add_argument("--seed", default=None, type=int, help="Optional reproducible seed for each training mode.")
    parser.add_argument("--validation-input", required=True, help="Validation CSV used to select the best epoch.")
    parser.add_argument("--validation-mask", default=None, help="Fallback boolean .npy mask used for every mode.")
    parser.add_argument("--validation-mask-mcar", default=None, help="Boolean .npy validation mask for MCAR training.")
    parser.add_argument("--validation-mask-mar", default=None, help="Boolean .npy validation mask for MAR training.")
    parser.add_argument("--validation-mask-mnar", default=None, help="Boolean .npy validation mask for MNAR training.")

    parser.add_argument("--batch_size", default=64, type=int)
    parser.add_argument("--max_epochs", default=600, type=int)
    parser.add_argument("--accum_iter", default=1, type=int)
    parser.add_argument("--mask_ratio", default=0.5, type=float)
    parser.add_argument("--embed_dim", default=32, type=int)
    parser.add_argument("--depth", default=4, type=int)
    parser.add_argument("--decoder_depth", default=4, type=int)
    parser.add_argument("--num_heads", default=4, type=int)
    parser.add_argument("--mlp_ratio", default=4.0, type=float)
    parser.add_argument("--encode_func", default="linear", choices=["linear", "active"])
    parser.add_argument("--masking_modes", default="mcar,mar,mnar", help="Comma-separated masking modes to run: mcar,mar,mnar.")
    parser.add_argument("--masking_strength", default=0.5, type=float)
    parser.add_argument("--norm_field_loss", action="store_true")
    parser.add_argument("--lr", default=None, type=float)
    parser.add_argument("--blr", default=1e-3, type=float)
    parser.add_argument("--min_lr", default=1e-5, type=float)
    parser.add_argument("--warmup_epochs", default=40, type=int)
    return parser.parse_args()


def main():
    args = get_args()
    feature_cols = parse_feature_cols(args.feature_cols, args.feature_cols_file)
    label_col = args.label_col.strip() if args.label_col else None

    df = pd.read_csv(args.input)
    missing_cols = [col for col in feature_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing feature columns in input CSV: {missing_cols}")
    if label_col and label_col not in df.columns:
        print(f"Warning: label column '{label_col}' not found. Output will contain features only.")
        label_col = None

    X = df[feature_cols].apply(pd.to_numeric, errors="coerce").astype("float32")

    validation_df = pd.read_csv(args.validation_input)
    missing_validation_cols = [col for col in feature_cols if col not in validation_df.columns]
    if missing_validation_cols:
        raise ValueError(f"Missing feature columns in validation CSV: {missing_validation_cols}")
    X_validation = validation_df[feature_cols].apply(pd.to_numeric, errors="coerce").astype("float32")
    if len(X_validation) == 0:
        raise ValueError("Validation CSV contains no rows.")

    print(f"Loaded: {args.input}")
    ignored_cols = [col for col in df.columns if col not in feature_cols]
    print(f"Rows: {len(X)}, features used for training: {len(feature_cols)}")
    print(f"Validation: {args.validation_input} ({len(X_validation)} rows)")
    print(f"Input columns preserved but not used for training: {len(ignored_cols)}")
    print("Missing values per feature:")
    print(X.isna().sum().to_string())
    print()

    masking_modes = parse_masking_modes(args.masking_modes)
    print(f"Masking modes: {', '.join(masking_modes)}")

    validation_mask_paths = {}
    for mode in masking_modes:
        mode_mask_path = getattr(args, f"validation_mask_{mode}") or args.validation_mask
        if not mode_mask_path:
            raise ValueError(
                f"No validation mask specified for {mode}. Use --validation-mask-{mode} "
                "or the common --validation-mask fallback."
            )
        validation_mask_paths[mode] = mode_mask_path

    base_output_path = args.output
    if base_output_path is None:
        root, ext = os.path.splitext(args.input)
        base_output_path = f"{root}_remasker_imputed{ext or '.csv'}"

    saved_outputs = []
    saved_checkpoints = []

    for masking_mode in masking_modes:
        print()
        print(f"===== Training ReMasker masking_mode={masking_mode} =====")

        if args.seed is not None:
            torch.manual_seed(args.seed)
            np.random.seed(args.seed)

        validation_mask_path = validation_mask_paths[masking_mode]
        validation_mask = np.load(validation_mask_path, allow_pickle=False)
        expected_validation_mask_shape = (len(X_validation), len(feature_cols))
        if validation_mask.shape != expected_validation_mask_shape:
            raise ValueError(
                f"Validation mask shape {validation_mask.shape} != expected "
                f"{expected_validation_mask_shape}: {validation_mask_path}"
            )
        validation_mask = validation_mask.astype(bool)
        print(
            f"Validation mask: {validation_mask_path} "
            f"({int(validation_mask.sum())} masked cells)"
        )

        old_argv = sys.argv[:]
        sys.argv = build_remasker_argv(args, masking_mode)
        try:
            imputer = ReMasker()
        finally:
            sys.argv = old_argv

        X_imputed = imputer.fit_transform(X, X_validation, validation_mask)
        X_imputed_df = pd.DataFrame(X_imputed, columns=feature_cols, index=df.index)

        if args.keep_all_columns:
            output_df = df.copy()
            output_df[feature_cols] = X_imputed_df
        else:
            output_df = X_imputed_df.copy()
            if label_col:
                output_df[label_col] = df[label_col].values

        output_path = add_mode_suffix(base_output_path, masking_mode, ".csv")
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        output_df.to_csv(output_path, index=False)
        saved_outputs.append(output_path)

        if args.checkpoint_output or args.final_checkpoint_output:
            checkpoint_data = {
                    "model_state_dict": imputer.model.state_dict(),
                    "norm_parameters": imputer.norm_parameters,
                    "feature_cols": feature_cols,
                    "best_epoch": imputer.best_epoch,
                    "best_loss": imputer.best_loss,
                    "best_validation_loss": imputer.best_loss,
                    "best_training_loss": imputer.best_training_loss,
                    "validation_input": os.path.abspath(args.validation_input),
                    "validation_mask": os.path.abspath(validation_mask_path),
                    "model_config": {
                        "rec_len": len(feature_cols),
                        "embed_dim": imputer.embed_dim,
                        "depth": imputer.depth,
                        "decoder_depth": imputer.decoder_depth,
                        "num_heads": imputer.num_heads,
                        "mlp_ratio": imputer.mlp_ratio,
                        "mask_ratio": imputer.mask_ratio,
                        "encode_func": imputer.encode_func,
                        "masking_mode": imputer.masking_mode,
                        "masking_strength": imputer.masking_strength,
                        "norm_field_loss": imputer.norm_field_loss,
                    },
                }
        if args.checkpoint_output:
            checkpoint_path = add_mode_suffix(args.checkpoint_output, masking_mode, ".pt")
            os.makedirs(os.path.dirname(os.path.abspath(checkpoint_path)), exist_ok=True)
            torch.save(checkpoint_data, checkpoint_path)
            saved_checkpoints.append(checkpoint_path)

        if args.final_checkpoint_output:
            final_path = add_mode_suffix(args.final_checkpoint_output, masking_mode, ".pt")
            os.makedirs(os.path.dirname(os.path.abspath(final_path)), exist_ok=True)
            final_data = {
                **checkpoint_data,
                "model_state_dict": imputer.final_model_state_dict,
                "checkpoint_epoch": imputer.max_epochs,
                "checkpoint_selection": "final_epoch",
                "final_validation_loss": imputer.final_validation_loss,
                "final_training_loss": imputer.final_training_loss,
                "training_seed": args.seed,
            }
            torch.save(final_data, final_path)
            saved_checkpoints.append(final_path)
            print(f"Saved final-epoch checkpoint: {final_path}")
            print(f"Final epoch: {imputer.max_epochs}, val loss: {imputer.final_validation_loss:.6f}")

        print(f"Saved imputed CSV: {output_path}")
        if args.checkpoint_output:
            print(f"Saved checkpoint: {checkpoint_path}")
            print(f"Best epoch: {imputer.best_epoch}, best loss: {imputer.best_loss:.6f}")
        print(f"Remaining NaNs in feature columns: {int(output_df[feature_cols].isna().sum().sum())}")

    print()
    print("Done. Saved imputed CSVs:")
    for output_path in saved_outputs:
        print(f"- {output_path}")
    if saved_checkpoints:
        print("Saved checkpoints:")
        for checkpoint_path in saved_checkpoints:
            print(f"- {checkpoint_path}")


if __name__ == "__main__":
    main()
