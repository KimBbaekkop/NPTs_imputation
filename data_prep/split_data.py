"""Grouped, stratified train/val/test split (8:1:1) for every dataset.

    python data_prep/split_data.py                       # all four datasets
    python data_prep/split_data.py --datanames oasis     # one dataset

Masks are made separately with generate_mask.py.

Rows of the same subject always land in the same split (StratifiedGroupKFold
over the subject column, stratified by the diagnosis column). Existing
train/val/test.csv are NOT overwritten unless --overwrite is given.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


# Same data location as dataset.py / generate_mask.py.
DATA_ROOT = Path(__file__).resolve().parent.parent / "datasets"

# Per dataset: subject column candidates (first one present is used) and the
# diagnosis column used for stratification.
DATASET_CONFIG = {
    "adni": {"group": ["RID", "PTID"], "label": "DX"},
    "naccmmse": {"group": ["NACCID"], "label": "NACCUDSD"},
    "naccmoca": {"group": ["NACCID"], "label": "NACCUDSD"},
    "oasis": {"group": ["OASISID"], "label": "DX"},
}
DATASETS = list(DATASET_CONFIG)

SPLIT_RANDOM_STATE = 42
SPLIT_SEARCH_COUNT = 100


def make_group_values(
    df: pd.DataFrame,
    group_col: str,
) -> np.ndarray:
    """
    Build group values so that all rows of one subject land in the same split.

    Rows with a missing subject ID cannot be assumed to belong to the same
    participant, so each of them gets its own temporary group.
    """
    groups = df[group_col].astype("string").copy()
    missing_mask = groups.isna()

    if missing_mask.any():
        missing_indices = np.flatnonzero(
            missing_mask.to_numpy()
        )

        print(
            f"[WARNING] rows with missing {group_col}: "
            f"{len(missing_indices):,}"
        )
        print(
            "[WARNING] each row with a missing subject ID gets its own temporary group."
        )

        for row_index in missing_indices:
            groups.iloc[row_index] = (
                f"__MISSING_RID_ROW_{row_index}__"
            )

    return groups.astype(str).to_numpy()


def make_stratification_labels(
    df: pd.DataFrame,
    label_col: str,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Convert the diagnosis labels to integer codes for StratifiedGroupKFold.
    """
    labels = (
        df[label_col]
        .astype("string")
        .fillna("__MISSING_DX__")
        .astype(str)
    )

    label_codes, label_names = pd.factorize(
        labels,
        sort=True,
    )

    return (
        label_codes.astype(np.int64),
        np.asarray(label_names),
    )


def calculate_split_score(
    fold_sizes: np.ndarray,
    fold_class_counts: np.ndarray,
    test_fold: int,
    val_fold: int,
    total_size: int,
    total_class_counts: np.ndarray,
) -> float:
    """
    Score of a candidate split (lower is better):

    1. how close the row counts are to train:val:test = 8:1:1
    2. how close each split's diagnosis proportions are to the overall proportions
    """
    test_size = int(fold_sizes[test_fold])
    val_size = int(fold_sizes[val_fold])
    train_size = total_size - test_size - val_size

    test_counts = fold_class_counts[test_fold]
    val_counts = fold_class_counts[val_fold]
    train_counts = (
        total_class_counts - test_counts - val_counts
    )

    target_split_ratios = np.array(
        [0.8, 0.1, 0.1],
        dtype=np.float64,
    )
    actual_split_ratios = np.array(
        [
            train_size / total_size,
            val_size / total_size,
            test_size / total_size,
        ],
        dtype=np.float64,
    )

    size_error = np.abs(
        actual_split_ratios - target_split_ratios
    ).sum()

    overall_class_ratio = (
        total_class_counts / total_size
    )
    train_class_ratio = train_counts / max(train_size, 1)
    val_class_ratio = val_counts / max(val_size, 1)
    test_class_ratio = test_counts / max(test_size, 1)

    class_error = (
        np.abs(
            train_class_ratio - overall_class_ratio
        ).mean()
        + np.abs(
            val_class_ratio - overall_class_ratio
        ).mean()
        + np.abs(
            test_class_ratio - overall_class_ratio
        ).mean()
    )

    # The 8:1:1 row ratio is weighted more strongly.
    return float(3.0 * size_error + class_error)


def find_best_split(
    df: pd.DataFrame,
    label_codes: np.ndarray,
    groups: np.ndarray,
    n_splits: int = 10,
    base_seed: int = 42,
    n_search: int = 100,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """
    Of 10 grouped, stratified folds:
    - 8 folds are used for training
    - 1 fold for validation
    - 1 fold for testing.

    Several seeds are searched and the best-balanced combination is kept.
    """
    total_size = len(df)

    if total_size == 0:
        raise ValueError("No data to split.")

    unique_group_count = len(np.unique(groups))
    if unique_group_count < n_splits:
        raise ValueError(
            f"Number of unique groups ({unique_group_count}) is "
            f"smaller than n_splits ({n_splits})."
        )

    num_classes = int(label_codes.max()) + 1
    total_class_counts = np.bincount(
        label_codes,
        minlength=num_classes,
    ).astype(np.float64)

    best_score = np.inf
    best_result = None

    dummy_x = np.zeros(
        (total_size, 1),
        dtype=np.float32,
    )

    for seed in range(base_seed, base_seed + n_search):
        splitter = StratifiedGroupKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=seed,
        )

        try:
            fold_indices = [
                np.asarray(fold_idx, dtype=np.int64)
                for _, fold_idx in splitter.split(
                    dummy_x,
                    label_codes,
                    groups=groups,
                )
            ]
        except ValueError as error:
            raise ValueError(
                "StratifiedGroupKFold failed. "
                "Check the number of subject groups per diagnosis."
            ) from error

        if len(fold_indices) != n_splits:
            raise RuntimeError(
                f"Wrong number of folds: "
                f"{len(fold_indices)} != {n_splits}"
            )

        fold_sizes = np.array(
            [len(indices) for indices in fold_indices],
            dtype=np.int64,
        )

        fold_class_counts = np.zeros(
            (n_splits, num_classes),
            dtype=np.float64,
        )

        for fold_index, row_indices in enumerate(
            fold_indices
        ):
            fold_class_counts[fold_index] = np.bincount(
                label_codes[row_indices],
                minlength=num_classes,
            )

        for test_fold in range(n_splits):
            for val_fold in range(n_splits):
                if test_fold == val_fold:
                    continue

                score = calculate_split_score(
                    fold_sizes=fold_sizes,
                    fold_class_counts=fold_class_counts,
                    test_fold=test_fold,
                    val_fold=val_fold,
                    total_size=total_size,
                    total_class_counts=total_class_counts,
                )

                if score >= best_score:
                    continue

                train_folds = [
                    fold_indices[fold_index]
                    for fold_index in range(n_splits)
                    if fold_index not in {
                        test_fold,
                        val_fold,
                    }
                ]

                best_score = score
                best_result = {
                    "train_idx": np.concatenate(
                        train_folds
                    ),
                    "val_idx": fold_indices[val_fold],
                    "test_idx": fold_indices[test_fold],
                    "seed": seed,
                    "val_fold": val_fold,
                    "test_fold": test_fold,
                    "score": score,
                }

    if best_result is None:
        raise RuntimeError("No valid split was found.")

    return (
        best_result["train_idx"],
        best_result["val_idx"],
        best_result["test_idx"],
        best_result,
    )


def validate_row_partition(
    total_rows: int,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
) -> None:
    """
    Check that every source row is in exactly one split.
    """
    combined = np.concatenate(
        [train_idx, val_idx, test_idx]
    )

    if len(combined) != total_rows:
        raise RuntimeError(
            "Total row count after splitting differs from the source."
        )

    if len(np.unique(combined)) != total_rows:
        raise RuntimeError(
            "Some rows appear in more than one split."
        )

    expected = np.arange(total_rows)
    if not np.array_equal(
        np.sort(combined),
        expected,
    ):
        raise RuntimeError(
            "Some source rows are missing after splitting."
        )

    print("[PASS] every row is in exactly one split.")


def validate_group_split(
    train_groups: np.ndarray,
    val_groups: np.ndarray,
    test_groups: np.ndarray,
) -> None:
    """
    Check that no subject appears in more than one split.
    """
    train_set = set(train_groups)
    val_set = set(val_groups)
    test_set = set(test_groups)

    overlaps = {
        "train-val": train_set & val_set,
        "train-test": train_set & test_set,
        "val-test": val_set & test_set,
    }

    invalid = {
        name: values
        for name, values in overlaps.items()
        if values
    }

    if invalid:
        details = {
            name: list(values)[:10]
            for name, values in invalid.items()
        }
        raise RuntimeError(
            f"Subjects shared between splits: {details}"
        )

    print(
        "[PASS] no subject is shared between train, val and test."
    )


def get_label_summary(
    df: pd.DataFrame,
    split_name: str,
    label_col: str,
) -> pd.DataFrame:
    labels = (
        df[label_col]
        .astype("string")
        .fillna("__MISSING_DX__")
        .astype(str)
    )

    counts = labels.value_counts(
        dropna=False
    ).sort_index()
    ratios = counts / len(df)

    return pd.DataFrame(
        {
            "split": split_name,
            "DX": counts.index,
            "count": counts.values,
            "ratio": ratios.values,
            "percentage": ratios.values * 100.0,
            "total_rows": len(df),
        }
    )


def split_dataset(
    dataname: str,
    data_path: Path,
    save_dir: Path,
    group_col: str,
    label_col: str,
    random_state: int = SPLIT_RANDOM_STATE,
    n_search: int = SPLIT_SEARCH_COUNT,
    overwrite: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split by subject (group) into train:val:test of about 8:1:1.
    """
    data_path = Path(data_path)
    save_dir = Path(save_dir)

    if not data_path.exists():
        raise FileNotFoundError(
            f"{dataname}: data file not found: {data_path}"
        )
    existing = [save_dir / f"{s}.csv" for s in ("train", "val", "test")
                if (save_dir / f"{s}.csv").exists()]
    if existing and not overwrite:
        raise FileExistsError(
            f"{dataname}: split files already exist ({', '.join(p.name for p in existing)}). "
            "Re-splitting changes train/test and invalidates every result; "
            "pass --overwrite only if that is intended."
        )

    save_dir.mkdir(parents=True, exist_ok=True)
    data_df = pd.read_csv(data_path)

    required_columns = {group_col, label_col}
    missing_columns = (
        required_columns - set(data_df.columns)
    )

    if missing_columns:
        raise ValueError(
            f"Required columns missing: {sorted(missing_columns)}"
        )

    if data_df.empty:
        raise ValueError("data.csv has no rows.")

    print("=" * 70)
    print(f"{dataname} grouped stratified split")
    print("=" * 70)
    print(f"Input path : {data_path}")
    print(f"Total shape: {data_df.shape}")
    print(
        f"Unique {group_col}: "
        f"{data_df[group_col].nunique(dropna=True):,}"
    )

    groups = make_group_values(
        data_df,
        group_col,
    )
    label_codes, label_names = (
        make_stratification_labels(
            data_df,
            label_col,
        )
    )

    print(f"DX labels  : {label_names.tolist()}")

    (
        train_idx,
        val_idx,
        test_idx,
        split_info,
    ) = find_best_split(
        df=data_df,
        label_codes=label_codes,
        groups=groups,
        n_splits=10,
        base_seed=random_state,
        n_search=n_search,
    )

    validate_row_partition(
        total_rows=len(data_df),
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
    )
    validate_group_split(
        train_groups=groups[train_idx],
        val_groups=groups[val_idx],
        test_groups=groups[test_idx],
    )

    train_df = (
        data_df.iloc[train_idx]
        .sample(
            frac=1,
            random_state=split_info["seed"],
        )
        .reset_index(drop=True)
    )
    val_df = (
        data_df.iloc[val_idx]
        .sample(
            frac=1,
            random_state=split_info["seed"] + 1,
        )
        .reset_index(drop=True)
    )
    test_df = (
        data_df.iloc[test_idx]
        .sample(
            frac=1,
            random_state=split_info["seed"] + 2,
        )
        .reset_index(drop=True)
    )

    output_paths = {
        "train": save_dir / "train.csv",
        "val": save_dir / "val.csv",
        "test": save_dir / "test.csv",
    }

    train_df.to_csv(output_paths["train"], index=False)
    val_df.to_csv(output_paths["val"], index=False)
    test_df.to_csv(output_paths["test"], index=False)

    summary_df = pd.concat(
        [
            get_label_summary(
                train_df,
                "train",
                label_col,
            ),
            get_label_summary(
                val_df,
                "val",
                label_col,
            ),
            get_label_summary(
                test_df,
                "test",
                label_col,
            ),
        ],
        ignore_index=True,
    )

    summary_path = save_dir / "split_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    manifest_parts = []

    for split_name, indices in [
        ("train", train_idx),
        ("val", val_idx),
        ("test", test_idx),
    ]:
        split_manifest = pd.DataFrame(
            {
                group_col: (
                    data_df.iloc[indices][group_col]
                    .to_numpy()
                ),
                "group_value_used": groups[indices],
                "split": split_name,
            }
        ).drop_duplicates(
            subset=["group_value_used"]
        )

        manifest_parts.append(split_manifest)

    manifest_df = pd.concat(
        manifest_parts,
        ignore_index=True,
    )
    manifest_path = save_dir / "split_manifest.csv"
    manifest_df.to_csv(manifest_path, index=False)

    split_config = {
        "input_path": str(data_path),
        "group_column": group_col,
        "label_column": label_col,
        "target_ratio": {
            "train": 0.8,
            "val": 0.1,
            "test": 0.1,
        },
        "selected_seed": int(split_info["seed"]),
        "selected_val_fold": int(
            split_info["val_fold"]
        ),
        "selected_test_fold": int(
            split_info["test_fold"]
        ),
        "split_score": float(split_info["score"]),
        "n_search": int(n_search),
        "num_rows": {
            "total": int(len(data_df)),
            "train": int(len(train_df)),
            "val": int(len(val_df)),
            "test": int(len(test_df)),
        },
        "actual_ratio": {
            "train": float(
                len(train_df) / len(data_df)
            ),
            "val": float(
                len(val_df) / len(data_df)
            ),
            "test": float(
                len(test_df) / len(data_df)
            ),
        },
        "unique_groups": {
            "total": int(len(set(groups))),
            "train": int(
                len(set(groups[train_idx]))
            ),
            "val": int(
                len(set(groups[val_idx]))
            ),
            "test": int(
                len(set(groups[test_idx]))
            ),
        },
    }

    config_path = save_dir / "split_config.json"
    with config_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            split_config,
            file,
            indent=4,
            ensure_ascii=False,
        )

    print("\n" + "=" * 70)
    print("Split result")
    print("=" * 70)

    for split_name, split_df in [
        ("Train", train_df),
        ("Val", val_df),
        ("Test", test_df),
    ]:
        print(
            f"{split_name:5s}: {split_df.shape} "
            f"({len(split_df) / len(data_df) * 100:.2f}%)"
        )

    print(f"\nSelected seed: {split_info['seed']}")
    print(f"Split score  : {split_info['score']:.8f}")

    print("\nDX distribution")
    print(
        summary_df[
            ["split", "DX", "count", "percentage"]
        ].to_string(
            index=False,
            formatters={
                "percentage": (
                    lambda value: f"{value:.2f}%"
                )
            },
        )
    )

    print("\nSaved split files")
    for path in output_paths.values():
        print(f"- {path}")
    print(f"- {summary_path}")
    print(f"- {manifest_path}")
    print(f"- {config_path}")

    return train_df, val_df, test_df


def resolve_group_column(dataname: str, data_path: Path) -> str:
    columns = pd.read_csv(data_path, nrows=0).columns
    for col in DATASET_CONFIG[dataname]["group"]:
        if col in columns:
            return col
    raise ValueError(f"{dataname}: none of the subject columns "
                     f"{DATASET_CONFIG[dataname]['group']} is in {data_path}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datanames", nargs="+", default=DATASETS, choices=DATASETS)
    p.add_argument("--data_root", type=Path, default=DATA_ROOT)
    p.add_argument("--overwrite", action="store_true",
                   help="Overwrite existing train/val/test.csv (changes every downstream result).")
    args = p.parse_args()

    for dataname in args.datanames:
        data_path = args.data_root / dataname / "data.csv"
        split_dataset(
            dataname=dataname,
            data_path=data_path,
            save_dir=args.data_root / dataname,
            group_col=resolve_group_column(dataname, data_path),
            label_col=DATASET_CONFIG[dataname]["label"],
            random_state=SPLIT_RANDOM_STATE,
            n_search=SPLIT_SEARCH_COUNT,
            overwrite=args.overwrite,
        )


if __name__ == "__main__":
    main()