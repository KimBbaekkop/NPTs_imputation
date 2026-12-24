from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Optional, Union

import numpy as np
import pandas as pd
import torch
from scipy import optimize


torch.set_default_dtype(torch.float32)

PROJECT_DIR = Path(__file__).resolve().parent.parent

SOURCE_DATA_ROOT = (PROJECT_DIR / "datasets").resolve()

LOCAL_DATA_ROOT = PROJECT_DIR / "datasets"

DATASETS = ["adni", "naccmmse", "naccmoca", "oasis"]
MASK_TYPES = ["MCAR", "MAR", "MNAR"]
RATES = [0.25, 0.50, 0.75]
SPLIT_ORDER = {"train": 0, "val": 1, "test": 2}


def _as_index_list(values, field_name: str) -> list[int]:
    if values is None:
        return []

    if not isinstance(values, list):
        raise TypeError(
            f"{field_name} must be a list. Got: {values!r}"
        )

    try:
        return [int(value) for value in values]
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"{field_name} must contain integers only: {values!r}"
        ) from error


def _read_declared_feature_count(info: dict) -> Optional[int]:
    """
    In this project, target_col_idx is NOT a column index of the source CSV.

    Example:
        16 entries in num_col_idx + 0 entries in cat_col_idx
        target_col_idx = [16]

    That is, [16] is metadata recording the number of selected input
    features. It is never used for column selection or array indexing.
    """
    value = info.get("target_col_idx")

    if value is None or value == []:
        return None

    if isinstance(value, int):
        return int(value)

    if isinstance(value, list) and len(value) == 1:
        return int(value[0])

    raise ValueError(
        "target_col_idx must be the number of input features, given as an "
        f"integer or a one-element list. Got: {value!r}"
    )


def _validate_info(
    info: dict,
    columns: pd.Index,
    info_path: Path,
) -> tuple[list[int], list[int], int]:
    num_col_idx = _as_index_list(
        info.get("num_col_idx", []),
        "num_col_idx",
    )
    cat_col_idx = _as_index_list(
        info.get("cat_col_idx", []),
        "cat_col_idx",
    )

    feature_indices = num_col_idx + cat_col_idx

    if not feature_indices:
        raise ValueError(
            f"No input features are selected in {info_path}."
        )

    duplicated = sorted(
        {
            index
            for index in feature_indices
            if feature_indices.count(index) > 1
        }
    )
    if duplicated:
        raise ValueError(
            "Duplicate indices in num_col_idx and cat_col_idx: "
            f"{duplicated}"
        )

    invalid = [
        index
        for index in feature_indices
        if index < 0 or index >= len(columns)
    ]
    if invalid:
        raise IndexError(
            f"{info_path} has feature indices outside the source CSV: "
            f"{invalid}. Number of CSV columns={len(columns)}"
        )

    feature_count = len(feature_indices)
    declared_feature_count = _read_declared_feature_count(info)

    if (
        declared_feature_count is not None
        and declared_feature_count != feature_count
    ):
        raise ValueError(
            "The feature count in target_col_idx differs from the actual "
            "number of num/cat columns.\n"
            f"- target_col_idx: {declared_feature_count}\n"
            f"- len(num_col_idx): {len(num_col_idx)}\n"
            f"- len(cat_col_idx): {len(cat_col_idx)}\n"
            f"- actual feature count: {feature_count}"
        )

    return num_col_idx, cat_col_idx, feature_count


def _normalize_category_values(series: pd.Series) -> pd.Series:
    return (
        series.astype("string")
        .fillna("__MISSING__")
        .astype(str)
    )


def _load_or_create_category_map(
    data_df: pd.DataFrame,
    column: str,
    dataset_dir: Path,
) -> dict[str, int]:
    """
    Category mapping for datasets with categorical features.
    Not used when cat_col_idx is empty (e.g. ADNI).
    """
    map_path = dataset_dir / f"{column}_map_idx.json"
    values = _normalize_category_values(data_df[column])

    if map_path.exists():
        with map_path.open("r", encoding="utf-8") as file:
            mapping = json.load(file)
        return {str(key): int(value) for key, value in mapping.items()}

    categories = list(pd.unique(values))
    mapping = {
        str(category): int(index)
        for index, category in enumerate(categories)
    }

    dataset_dir.mkdir(parents=True, exist_ok=True)
    with map_path.open("w", encoding="utf-8") as file:
        json.dump(mapping, file, ensure_ascii=False, indent=2)

    print(f"Created category map: {map_path}")
    return mapping


def _dataframe_to_feature_array(
    df: pd.DataFrame,
    num_columns: list[str],
    cat_columns: list[str],
    category_maps: dict[str, dict[str, int]],
    split_name: str,
) -> np.ndarray:
    parts: list[np.ndarray] = []

    if num_columns:
        numeric = df[num_columns].to_numpy(dtype=np.float32)
        parts.append(numeric)

    if cat_columns:
        encoded_columns = []

        for column in cat_columns:
            normalized = _normalize_category_values(df[column])
            encoded = normalized.map(category_maps[column])

            if encoded.isna().any():
                unknown = sorted(
                    normalized.loc[encoded.isna()].unique().tolist()
                )
                raise ValueError(
                    f"Unmapped categories found in {column} "
                    f"of {split_name}: {unknown}"
                )

            encoded_columns.append(
                encoded.to_numpy(dtype=np.float32)
            )

        parts.append(np.stack(encoded_columns, axis=1))

    if not parts:
        raise ValueError("No input features.")

    feature_array = np.concatenate(parts, axis=1).astype(
        np.float32,
        copy=False,
    )

    nan_count = int(np.isnan(feature_array).sum())
    inf_count = int(np.isinf(feature_array).sum())

    if nan_count or inf_count:
        raise ValueError(
            f"Invalid values in the selected features of {split_name}: "
            f"NaN={nan_count}, Inf={inf_count}. "
            "Data must be complete before artificial masks are generated."
        )

    return feature_array


def load_dataset(
    dataname: str,
    idx: int = 0,
    include_val: bool = False,
    return_metadata: bool = False,
):
    """
    Return only the input features selected by num_col_idx and cat_col_idx.

    Notes:
    - target_col_idx is the number of input features, not a column index.
    - Targets such as DX are not read and are not included in the output.
    - For ADNI, the output arrays must have 16 columns.

    include_val=False (backward compatible):
        train_X, test_X

    include_val=True:
        train_X, val_X, test_X
    """
    del idx  # kept for compatibility with the previous function signature

    source_dataset_dir = SOURCE_DATA_ROOT / dataname
    local_dataset_dir = LOCAL_DATA_ROOT / dataname
    info_path = LOCAL_DATA_ROOT / "Info" / f"{dataname}.json"

    if not info_path.exists():
        raise FileNotFoundError(
            f"Dataset info file not found: {info_path}"
        )

    with info_path.open("r", encoding="utf-8") as file:
        info = json.load(file)

    required_paths = {
        "data": source_dataset_dir / "data.csv",
        "train": source_dataset_dir / "train.csv",
        "test": source_dataset_dir / "test.csv",
    }
    if include_val:
        required_paths["val"] = source_dataset_dir / "val.csv"

    for split_name, path in required_paths.items():
        if not path.exists():
            raise FileNotFoundError(
                f"{split_name} file not found: {path}"
            )

    dataframes = {
        split_name: pd.read_csv(path)
        for split_name, path in required_paths.items()
    }

    data_df = dataframes["data"]
    reference_columns = data_df.columns

    for split_name, df in dataframes.items():
        if list(df.columns) != list(reference_columns):
            raise ValueError(
                f"Columns of {split_name}.csv differ from data.csv."
            )

    num_col_idx, cat_col_idx, feature_count = _validate_info(
        info=info,
        columns=reference_columns,
        info_path=info_path,
    )

    num_columns = [
        str(reference_columns[index])
        for index in num_col_idx
    ]
    cat_columns = [
        str(reference_columns[index])
        for index in cat_col_idx
    ]

    category_maps = {
        column: _load_or_create_category_map(
            data_df=data_df,
            column=column,
            dataset_dir=local_dataset_dir,
        )
        for column in cat_columns
    }

    arrays = {
        split_name: _dataframe_to_feature_array(
            df=df,
            num_columns=num_columns,
            cat_columns=cat_columns,
            category_maps=category_maps,
            split_name=split_name,
        )
        for split_name, df in dataframes.items()
        if split_name != "data"
    }

    for split_name, array in arrays.items():
        if array.shape[1] != feature_count:
            raise RuntimeError(
                f"Unexpected feature count in {split_name}: "
                f"{array.shape[1]} != {feature_count}"
            )

    metadata = {
        "num_col_idx": num_col_idx,
        "cat_col_idx": cat_col_idx,
        "num_columns": num_columns,
        "cat_columns": cat_columns,
        "feature_columns": num_columns + cat_columns,
        "feature_count": feature_count,
        "target_col_idx_metadata": info.get("target_col_idx"),
    }

    outputs = [arrays["train"]]

    if include_val:
        outputs.append(arrays["val"])

    outputs.append(arrays["test"])

    if return_metadata:
        outputs.append(metadata)

    return tuple(outputs)


def _to_torch_float(
    X: Union[np.ndarray, torch.Tensor],
) -> tuple[torch.Tensor, bool]:
    was_tensor = torch.is_tensor(X)

    if was_tensor:
        tensor = X.to(dtype=torch.float32)
    else:
        tensor = torch.as_tensor(X, dtype=torch.float32)

    return tensor, was_tensor


def _return_mask_type(
    mask: torch.Tensor,
    return_tensor: bool,
):
    if return_tensor:
        return mask

    return mask.cpu().numpy()


def quantile(
    X: Union[np.ndarray, torch.Tensor],
    q: float,
    dim: Optional[int] = None,
):
    tensor, was_tensor = _to_torch_float(X)
    result = torch.quantile(tensor, q=q, dim=dim)

    if was_tensor:
        return result

    return result.cpu().numpy()


def pick_coeffs(
    X: torch.Tensor,
    idxs_obs: Optional[np.ndarray] = None,
    idxs_nas: Optional[np.ndarray] = None,
    self_mask: bool = False,
) -> torch.Tensor:
    _, d = X.shape

    if self_mask:
        coeffs = torch.randn(d, dtype=X.dtype, device=X.device)
        projected = X * coeffs
        scale = torch.std(projected, dim=0, unbiased=False)
        scale = torch.where(scale < 1e-8, torch.ones_like(scale), scale)
        return coeffs / scale

    if idxs_obs is None or idxs_nas is None:
        raise ValueError(
            "idxs_obs and idxs_nas are required when self_mask=False."
        )

    d_obs = len(idxs_obs)
    d_na = len(idxs_nas)

    coeffs = torch.randn(
        d_obs,
        d_na,
        dtype=X.dtype,
        device=X.device,
    )
    projected = X[:, idxs_obs].mm(coeffs)
    scale = torch.std(projected, dim=0, keepdim=True, unbiased=False)
    scale = torch.where(scale < 1e-8, torch.ones_like(scale), scale)

    return coeffs / scale


def fit_intercepts(
    X: torch.Tensor,
    coeffs: torch.Tensor,
    p: float,
    self_mask: bool = False,
) -> torch.Tensor:
    if not 0 < p < 1:
        raise ValueError(f"p must be in (0, 1). Got p={p}")

    if self_mask:
        d = len(coeffs)
        intercepts = torch.zeros(d, dtype=X.dtype, device=X.device)

        for column_idx in range(d):
            def objective(value):
                probability = torch.sigmoid(
                    X[:, column_idx] * coeffs[column_idx] + value
                )
                return probability.mean().item() - p

            intercepts[column_idx] = optimize.bisect(
                objective,
                -50,
                50,
            )

        return intercepts

    _, d_na = coeffs.shape
    intercepts = torch.zeros(
        d_na,
        dtype=X.dtype,
        device=X.device,
    )

    for column_idx in range(d_na):
        def objective(value):
            probability = torch.sigmoid(
                X.mv(coeffs[:, column_idx]) + value
            )
            return probability.mean().item() - p

        intercepts[column_idx] = optimize.bisect(
            objective,
            -500,
            500,
        )

    return intercepts


def MAR_mask(
    X: Union[np.ndarray, torch.Tensor],
    p: float,
    p_obs: float,
    return_nas: bool = False,
):
    """
    A fraction p_obs of the features is always observed; the missingness
    probability of the remaining features follows a logistic model of the
    always-observed features.
    """
    tensor, was_tensor = _to_torch_float(X)
    n, d = tensor.shape

    if d < 2:
        raise ValueError("MAR masks require at least two features.")

    d_obs = min(max(int(p_obs * d), 1), d - 1)
    d_na = d - d_obs

    idxs_obs = np.random.choice(d, d_obs, replace=False)
    idxs_nas = np.array(
        [index for index in range(d) if index not in idxs_obs],
        dtype=np.int64,
    )

    coeffs = pick_coeffs(
        tensor,
        idxs_obs=idxs_obs,
        idxs_nas=idxs_nas,
    )
    intercepts = fit_intercepts(
        tensor[:, idxs_obs],
        coeffs,
        p,
    )

    probabilities = torch.sigmoid(
        tensor[:, idxs_obs].mm(coeffs) + intercepts
    )

    mask = torch.zeros(
        n,
        d,
        dtype=torch.bool,
        device=tensor.device,
    )
    mask[:, idxs_nas] = (
        torch.rand(n, d_na, device=tensor.device)
        < probabilities
    )

    if return_nas:
        return _return_mask_type(mask, was_tensor), idxs_nas
    return _return_mask_type(mask, was_tensor)


def MNAR_mask_logistic(
    X: Union[np.ndarray, torch.Tensor],
    p: float,
    p_params: float = 0.3,
    exclude_inputs: bool = True,
):
    tensor, was_tensor = _to_torch_float(X)
    n, d = tensor.shape

    if exclude_inputs and d < 2:
        raise ValueError(
            "MNAR masks with exclude_inputs=True "
            "require at least two features."
        )

    if exclude_inputs:
        d_params = min(max(int(p_params * d), 1), d - 1)
        idxs_params = np.random.choice(
            d,
            d_params,
            replace=False,
        )
        idxs_nas = np.array(
            [
                index
                for index in range(d)
                if index not in idxs_params
            ],
            dtype=np.int64,
        )
    else:
        d_params = d
        idxs_params = np.arange(d)
        idxs_nas = np.arange(d)

    d_na = len(idxs_nas)

    coeffs = pick_coeffs(
        tensor,
        idxs_obs=idxs_params,
        idxs_nas=idxs_nas,
    )
    intercepts = fit_intercepts(
        tensor[:, idxs_params],
        coeffs,
        p,
    )

    probabilities = torch.sigmoid(
        tensor[:, idxs_params].mm(coeffs) + intercepts
    )

    mask = torch.zeros(
        n,
        d,
        dtype=torch.bool,
        device=tensor.device,
    )
    mask[:, idxs_nas] = (
        torch.rand(n, d_na, device=tensor.device)
        < probabilities
    )

    if exclude_inputs:
        mask[:, idxs_params] = (
            torch.rand(n, d_params, device=tensor.device) < p
        )

    return _return_mask_type(mask, was_tensor)


def MNAR_self_mask_logistic(
    X: Union[np.ndarray, torch.Tensor],
    p: float,
):
    tensor, was_tensor = _to_torch_float(X)
    n, d = tensor.shape

    coeffs = pick_coeffs(tensor, self_mask=True)
    intercepts = fit_intercepts(
        tensor,
        coeffs,
        p,
        self_mask=True,
    )

    probabilities = torch.sigmoid(
        tensor * coeffs + intercepts
    )
    mask = (
        torch.rand(n, d, device=tensor.device)
        < probabilities
    )

    return _return_mask_type(mask, was_tensor)


def MNAR_mask_quantiles(
    X: Union[np.ndarray, torch.Tensor],
    p: float,
    q: float,
    p_params: float,
    cut: str = "both",
    MCAR: bool = False,
):
    tensor, was_tensor = _to_torch_float(X)
    n, d = tensor.shape

    d_na = min(max(int(p_params * d), 1), d)
    idxs_na = np.random.choice(d, d_na, replace=False)

    selected = tensor[:, idxs_na]

    if cut == "upper":
        upper = torch.quantile(selected, 1 - q, dim=0)
        extreme_mask = selected >= upper
    elif cut == "lower":
        lower = torch.quantile(selected, q, dim=0)
        extreme_mask = selected <= lower
    elif cut == "both":
        upper = torch.quantile(selected, 1 - q, dim=0)
        lower = torch.quantile(selected, q, dim=0)
        extreme_mask = (selected <= lower) | (selected >= upper)
    else:
        raise ValueError(
            "cut must be one of 'upper', 'lower', 'both'."
        )

    mask = torch.zeros(
        n,
        d,
        dtype=torch.bool,
        device=tensor.device,
    )
    mask[:, idxs_na] = (
        torch.rand(n, d_na, device=tensor.device) < p
    ) & extreme_mask

    if MCAR:
        mask |= torch.rand(n, d, device=tensor.device) < p

    return _return_mask_type(mask, was_tensor)

def ensure_at_least_one_missing(
    mask: np.ndarray,
    candidate_columns: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Mask one random candidate feature in every row that has no missing cell.

    Same rule as the training masks (train_ddpm.ensure_at_least_one_missing):
    for MAR only the columns that may be missing (idxs_nas) are candidates, so
    MAR's always-observed columns stay observed. A separate RNG is used so the
    rest of the mask (and every other split) is identical to the previous
    version; only rows without a missing cell change.
    """
    mask = np.asarray(mask, dtype=bool).copy()
    rows = np.flatnonzero(~mask.any(axis=1))
    candidates = np.asarray(candidate_columns, dtype=np.int64)
    if rows.size:
        if candidates.size == 0:
            raise ValueError("No candidate columns available for forced masking.")
        mask[rows, candidates[rng.integers(candidates.size, size=rows.size)]] = True
    return mask


def ensure_at_least_one_observed(mask: np.ndarray) -> np.ndarray:
    """Unmask one random feature in every fully masked row."""
    mask = np.asarray(mask, dtype=bool).copy()
    rows = np.flatnonzero(mask.all(axis=1))
    if rows.size:
        cols = np.random.randint(mask.shape[1], size=rows.size)
        mask[rows, cols] = False
    return mask

def generate_mask(
    dataname: str,
    mask_type: str,
    p: float,
    mask_num: int,
    reproduce: bool = True,
    seed: int = 42,
    include_val: bool = True,
) -> None:
    """
    Generate masks for the input features of train/val/test only.

    For ADNI:
        train_X.shape == (4180, 16)
        val_X.shape   == (523, 16)
        test_X.shape  == (522, 16)

    target_col_idx and DX are not used for mask generation.
    """
    if not 0 < p < 1:
        raise ValueError(f"p must be in (0, 1). Got p={p}")

    if mask_type == "MNAR_logistic_T2":  # legacy name of the same mechanism
        mask_type = "MNAR"
    if mask_type not in MASK_TYPES:
        raise ValueError(
            f"Unsupported mask_type {mask_type!r}. Choose one of {MASK_TYPES}."
        )

    if mask_num <= 0:
        raise ValueError(
            f"mask_num must be positive. Got mask_num={mask_num}"
        )

    loaded = load_dataset(
        dataname=dataname,
        include_val=include_val,
        return_metadata=True,
    )

    if include_val:
        train_X, val_X, test_X, metadata = loaded
        split_arrays = {
            "train": train_X,
            "val": val_X,
            "test": test_X,
        }
    else:
        train_X, test_X, metadata = loaded
        split_arrays = {
            "train": train_X,
            "test": test_X,
        }

    print("=" * 70)
    print(f"Generating {mask_type} masks for {dataname}")
    print("=" * 70)
    print(f"Feature count   : {metadata['feature_count']}")
    print(f"Feature columns : {metadata['feature_columns']}")
    print(f"Missing p       : {p}")
    print(f"Base seed       : {seed}")

    q = 0.3 if p <= 0.7 else 0.1
    feature_count = int(metadata["feature_count"])
    mar_observed_count = min(
        max(int(q * feature_count), 1),
        feature_count - 1,
    )
    mar_observed_ratio = mar_observed_count / feature_count
    mar_conditional_p = p / (1 - mar_observed_ratio)

    if mask_type == "MAR" and not 0 < mar_conditional_p < 1:
        raise ValueError(
            "Invalid adjusted MAR missing probability: "
            f"{mar_conditional_p}. "
            f"feature_count={feature_count}, "
            f"observed_count={mar_observed_count}"
        )

    if mask_type == "MAR":
        print(
            f"MAR observed    : {mar_observed_count}/{feature_count} "
            f"({mar_observed_ratio:.4f})"
        )
        print(
            f"MAR conditional p: {mar_conditional_p:.6f}"
        )

    folder_name = f"rate{int(round(p * 100))}"
    mask_dir = (
        LOCAL_DATA_ROOT
        / dataname
        / "masks"
        / folder_name
        / mask_type
    )
    mask_dir.mkdir(parents=True, exist_ok=True)

    for mask_idx in range(mask_num):
        save_paths = {
            split_name: (
                mask_dir / f"{split_name}_mask_{mask_idx}.npy"
            )
            for split_name in split_arrays
        }

        if (
            not reproduce
            and all(path.exists() for path in save_paths.values())
        ):
            print(
                f"[SKIP] mask_idx={mask_idx}: all files already exist."
            )
            continue

        current_seed = seed + mask_idx
        np.random.seed(current_seed)
        torch.manual_seed(current_seed)

        for split_name, X in split_arrays.items():
            candidates = np.arange(X.shape[1], dtype=np.int64)
            if mask_type == "MCAR":
                mask = np.random.rand(*X.shape) < p

            elif mask_type == "MAR":
                mask, candidates = MAR_mask(
                    X,
                    p=mar_conditional_p,
                    p_obs=q,
                    return_nas=True,
                )

            elif mask_type == "MNAR":
                mask = MNAR_mask_logistic(
                    X,
                    p=p,
                    p_params=q,
                    exclude_inputs=True,
                )

            else:
                raise ValueError(
                    "Unsupported mask_type. "
                    f"Choose one of {MASK_TYPES}."
                )

            if torch.is_tensor(mask):
                mask = mask.cpu().numpy()

            mask = np.asarray(mask, dtype=bool)
            n_full = int(mask.all(axis=1).sum())
            mask = ensure_at_least_one_observed(mask)
            n_none = int((~mask.any(axis=1)).sum())
            repair_rng = np.random.default_rng(
                [current_seed, SPLIT_ORDER[split_name], 7_777])
            mask = ensure_at_least_one_missing(mask, candidates, repair_rng)
            if mask.all(axis=1).any():
                raise RuntimeError(f"{split_name}: fully masked rows remain")
            if (~mask.any(axis=1)).any():
                raise RuntimeError(f"{split_name}: rows without a missing cell remain")
            if n_full:
                print(f"  repaired {n_full} fully masked rows")
            if n_none:
                print(f"  repaired {n_none} rows without a missing cell")

            if mask.shape != X.shape:
                raise RuntimeError(
                    f"{split_name} mask shape error: "
                    f"{mask.shape} != {X.shape}"
                )

            np.save(save_paths[split_name], mask)

            print(
                f"mask={mask_idx:02d} | split={split_name:5s} | "
                f"seed={current_seed} | shape={mask.shape} | "
                f"missing={mask.mean():.6f}"
            )
            print(f"  saved: {save_paths[split_name]}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Generate MCAR/MAR/MNAR masks at 25/50/75% for every dataset. "
            "Masks are saved to datasets/<dataname>/masks/rate<p>/<MCAR|MAR|MNAR>/."
        )
    )
    parser.add_argument(
        "--datanames",
        nargs="+",
        default=DATASETS,
        help="Datasets to process (default: all four).",
    )
    parser.add_argument(
        "--mask_types",
        nargs="+",
        default=MASK_TYPES,
        choices=MASK_TYPES,
        help="Mechanisms to generate (default: MCAR MAR MNAR).",
    )
    parser.add_argument(
        "--rates",
        nargs="+",
        type=float,
        default=RATES,
        help="Target missing proportions (default: 0.25 0.50 0.75).",
    )
    parser.add_argument(
        "--mask_num",
        type=int,
        default=10,
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )
    parser.add_argument(
        "-reproduce",
        "--reproduce",
        action="store_true",
        help="Overwrite existing mask files.",
    )
    parser.add_argument(
        "--no_val",
        action="store_true",
        help="Do not generate val masks.",
    )

    args = parser.parse_args()
    rates = [r / 100.0 if r > 1 else r for r in args.rates]

    for dataname in args.datanames:
        for mask_type in args.mask_types:
            for p in rates:
                # Always pass keyword arguments: an earlier version swapped p and mask_num.
                generate_mask(
                    dataname=dataname,
                    mask_type=mask_type,
                    p=p,
                    mask_num=args.mask_num,
                    reproduce=args.reproduce,
                    seed=args.seed,
                    include_val=not args.no_val,
                )

    print("\nAll requested masks generated.")


if __name__ == "__main__":
    main()