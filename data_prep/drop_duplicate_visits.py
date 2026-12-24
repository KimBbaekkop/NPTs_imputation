"""Remove exact duplicate visits from the split files.

NACC-MoCA's data.csv contained one visit twice (54,882 rows, 54,881 distinct visits). Both
copies belong to the same participant, so split_data.py places them in the same split
(train). The analysed training set keeps the first copy (43,905 rows). The partition itself
is unchanged. Run this after split_data.py and before generate_mask.py:

    python data_prep/drop_duplicate_visits.py                  # all four datasets
    python data_prep/drop_duplicate_visits.py --datanames naccmoca

A file is rewritten only when it contains a row identical in every column to an earlier one.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

DATA_ROOT = Path(__file__).resolve().parent.parent / "datasets"
DATASETS = ["adni", "naccmmse", "naccmoca", "oasis"]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data_root", type=Path, default=DATA_ROOT)
    p.add_argument("--datanames", nargs="+", default=DATASETS)
    args = p.parse_args()

    for dataname in args.datanames:
        for split in ("train", "val", "test"):
            path = args.data_root / dataname / f"{split}.csv"
            df = pd.read_csv(path)
            duplicated = df.duplicated(keep="first")
            n = int(duplicated.sum())
            if n:
                df[~duplicated].to_csv(path, index=False)
            print(f"{dataname:9s} {split:5s} rows {len(df):6d} -> {len(df) - n:6d} "
                  f"({n} duplicate{'s' if n != 1 else ''} removed)")


if __name__ == "__main__":
    main()
