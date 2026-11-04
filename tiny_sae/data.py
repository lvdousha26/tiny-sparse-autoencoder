"""Synthetic data with a *known* sparse dictionary.

This is the cleanest way to prove an SAE actually learned something: generate
``X = A @ D.T + noise`` with only ``active_k`` non-zero coefficients per row,
then check whether the trained decoder columns line up with the columns of D.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np

__all__ = ["make_sparse_coding_data", "train_val_split"]


def make_sparse_coding_data(
    n_samples: int = 20000,
    d_in: int = 64,
    n_true_features: int = 128,
    active_k: int = 4,
    noise_std: float = 0.01,
    amplitude: Tuple[float, float] = (0.5, 2.0),
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(X, D_true, A)``.

    X       (n_samples, d_in)           observations
    D_true  (d_in, n_true_features)    unit-norm ground-truth dictionary
    A       (n_samples, n_true_features) non-negative sparse codes
    """
    rng = np.random.default_rng(seed)
    if not (1 <= active_k <= n_true_features):
        raise ValueError("active_k must be in [1, n_true_features]")

    D = rng.normal(0.0, 1.0, size=(d_in, n_true_features))
    D /= np.linalg.norm(D, axis=0, keepdims=True)

    A = np.zeros((n_samples, n_true_features), dtype=np.float64)
    lo, hi = amplitude
    for b in range(n_samples):
        cols = rng.choice(n_true_features, size=active_k, replace=False)
        A[b, cols] = rng.uniform(lo, hi, size=active_k)

    X = A @ D.T
    if noise_std > 0:
        X = X + rng.normal(0.0, noise_std, size=X.shape)
    return X, D, A


def train_val_split(
    X: np.ndarray, val_frac: float = 0.2, seed: int = 0
) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    order = rng.permutation(X.shape[0])
    n_val = int(X.shape[0] * val_frac)
    return X[order[n_val:]], X[order[:n_val]]
