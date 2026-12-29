"""Train ReMasker and impute the test masks for one or more datasets and seeds.

For every (dataset, seed) the script
  1. trains one model per (mechanism, rate) with ``train_custom.py``. Each model
     uses the training mechanism of its setting (MCAR, MAR or MNAR), a training
     mask ratio equal to the test missing rate, and selects the epoch with the
     lowest RMSE on validation mask 0 of the same setting;
  2. imputes the 10 test masks of each setting with the best-epoch checkpoint
     (``infer_masked_test.py``).

Outputs (all ignored by git):
  saved_models/remasker/<dataset>/seed<S>/rate<R>/<mode>/{best,last}_<mode>.pt
  saved_models/remasker/<dataset>/seed<S>/rate<R>/<mode>/train_imputed_<mode>.csv
  experiments/imputed/seed<S>/<dataset>/remasker/rate<R>/<MECH>/test_imputed_<i>.csv

Run ``bash remasker/setup_remasker.sh`` once before using this script.
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
UPSTREAM = HERE / "upstream"
DATASETS = ("adni", "naccmmse", "naccmoca", "oasis")
MECHANISMS = ("MCAR", "MAR", "MNAR")
RATES = (25, 50, 75)

# Settings of the reported models (read from the saved checkpoints).
TRAIN_SETTINGS = {
    "batch_size": 64,
    "max_epochs": 600,
    "embed_dim": 32,
    "depth": 4,
    "decoder_depth": 4,
    "num_heads": 4,
    "mlp_ratio": 4.0,
    "encode_func": "linear",
    "masking_strength": 0.5,
    "blr": 1e-3,
    "min_lr": 1e-5,
    "warmup_epochs": 40,
}
VALIDATION_MASK_INDEX = 0
INFERENCE_SEED = 666


def feature_columns(dataset_root, dataset):
    info = json.loads((dataset_root / "Info" / f"{dataset}.json").read_text())
    header = pd.read_csv(dataset_root / dataset / "train.csv", nrows=0).columns
    return header[info["num_col_idx"] + info["cat_col_idx"]].tolist()


def train_one(dataset_root, model_root, dataset, seed, mech, rate, cols, skip_existing):
    mode = mech.lower()
    out = model_root / dataset / f"seed{seed}" / f"rate{rate}" / mode
    best = out / f"best_{mode}.pt"
    if skip_existing and best.is_file() and (out / f"last_{mode}.pt").is_file():
        print(f"[skip] {dataset} seed{seed} rate{rate} {mech}: checkpoints exist")
        return best
    data = dataset_root / dataset
    cmd = [
        sys.executable, str(HERE / "train_custom.py"),
        "--input", str(data / "train.csv"),
        "--validation-input", str(data / "val.csv"),
        f"--validation-mask-{mode}",
        str(data / "masks" / f"rate{rate}" / mech / f"val_mask_{VALIDATION_MASK_INDEX}.npy"),
        "--feature-cols", ",".join(cols),
        "--masking_modes", mode,
        "--mask_ratio", str(rate / 100),
        "--seed", str(seed),
        "--output", str(out / "train_imputed.csv"),
        "--checkpoint-output", str(out / "best.pt"),
        "--final-checkpoint-output", str(out / "last.pt"),
    ]
    for name, value in TRAIN_SETTINGS.items():
        cmd += [f"--{name}", str(value)]
    env = {**os.environ, "PYTHONPATH": f"{UPSTREAM}{os.pathsep}{HERE}"}
    print(f"[train] {dataset} seed{seed} rate{rate} {mech}", flush=True)
    subprocess.run(cmd, check=True, env=env)
    return best


def impute(dataset_root, out_root, dataset, seed, checkpoints, cols, trials):
    sys.path[:0] = [str(UPSTREAM), str(HERE)]
    import infer_masked_test

    data = dataset_root / dataset
    torch.manual_seed(INFERENCE_SEED)
    infer_masked_test.main(
        [
            "--input", str(data / "test.csv"),
            "--train-input", str(data / "train.csv"),
            "--mask-root", str(data / "masks"),
            "--output-dir", str(out_root / f"seed{seed}" / dataset),
            "--output-prefix", f"{dataset}_test",
            "--trials", trials,
            "--seed-layout",
        ],
        checkpoint_paths=[str(p) for p in checkpoints],
        mask_columns=cols,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=DATASETS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--mechanisms", nargs="+", default=list(MECHANISMS), choices=MECHANISMS)
    parser.add_argument("--rates", nargs="+", type=int, default=list(RATES), choices=RATES)
    parser.add_argument("--trials", default="0,1,2,3,4,5,6,7,8,9")
    parser.add_argument("--dataset-root", type=Path, default=ROOT / "datasets")
    parser.add_argument("--model-root", type=Path, default=ROOT / "saved_models" / "remasker")
    parser.add_argument("--output-root", type=Path, default=ROOT / "experiments" / "imputed")
    parser.add_argument("--no-skip-existing", action="store_true", help="Retrain even if checkpoints exist.")
    parser.add_argument("--impute-only", action="store_true", help="Use existing checkpoints; do not train.")
    args = parser.parse_args()

    if not (UPSTREAM / "model_mae.py").is_file():
        parser.error("remasker/upstream is missing. Run: bash remasker/setup_remasker.sh")

    for dataset in args.datasets:
        cols = feature_columns(args.dataset_root, dataset)
        for seed in args.seeds:
            checkpoints = []
            for rate in args.rates:
                for mech in args.mechanisms:
                    if args.impute_only:
                        mode = mech.lower()
                        best = (args.model_root / dataset / f"seed{seed}" / f"rate{rate}"
                                / mode / f"best_{mode}.pt")
                        if not best.is_file():
                            raise FileNotFoundError(best)
                    else:
                        best = train_one(args.dataset_root, args.model_root, dataset, seed,
                                         mech, rate, cols, not args.no_skip_existing)
                    checkpoints.append(best)
            impute(args.dataset_root, args.output_root, dataset, seed, checkpoints, cols, args.trials)


if __name__ == "__main__":
    main()
