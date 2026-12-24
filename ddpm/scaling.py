#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Train-only z-score scaler for the numerical features (standard only).

The class name and attributes are kept so preprocessor bundles saved by
earlier runs still unpickle. Only mode='standard' is supported: no clinical
value ranges are used anywhere in training or scaling.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np


@dataclass
class NumericScaler:
    mode: str = "standard"
    feature_names: Sequence[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.mode = str(self.mode).lower().strip()
        self.feature_names = [str(x) for x in self.feature_names]
        if self.mode != "standard":
            raise ValueError(f"Only the standard scaler is supported, got mode={self.mode!r}")
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "NumericScaler":
        X = np.asarray(X, dtype=np.float64)
        self._check_shape(X)
        self.mean_ = np.mean(X, axis=0)
        scale = np.std(X, axis=0, ddof=0)
        self.scale_ = np.where(scale < 1e-12, 1.0, scale)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        self._check(X)
        return (X - self.mean_[None, :]) / self.scale_[None, :]

    def inverse_transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        self._check(X)
        return X * self.scale_[None, :] + self.mean_[None, :]

    def _check(self, X: np.ndarray) -> None:
        if getattr(self, "mode", "standard") != "standard":
            raise ValueError(f"Loaded scaler uses mode={self.mode!r}; only 'standard' is supported")
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("Scaler has not been fitted yet.")
        self._check_shape(X)

    def _check_shape(self, X: np.ndarray) -> None:
        if X.ndim != 2:
            raise ValueError(f"Expected a 2D array, got shape={X.shape}")
        if X.shape[1] != len(self.feature_names):
            raise ValueError(
                f"Feature count mismatch: X has {X.shape[1]}, "
                f"scaler expects {len(self.feature_names)}"
            )