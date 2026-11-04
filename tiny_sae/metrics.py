"""Diagnostics for a trained SAE."""

from __future__ import annotations

from typing import Dict

import numpy as np

from .sae import SparseAutoencoder

__all__ = [
    "reconstruction_error",
    "explained_variance",
    "activation_stats",
    "feature_recovery",
]


def reconstruction_error(sae: SparseAutoencoder, X: np.ndarray) -> float:
    """Mean per-sample squared L2 reconstruction error."""
    X = np.asarray(X, dtype=np.float64)
    r = sae.reconstruct(X) - X
    return float(np.mean(np.sum(r * r, axis=1)))


def explained_variance(sae: SparseAutoencoder, X: np.ndarray) -> float:
    """1 - Var(residual) / Var(X), i.e. fraction of variance accounted for."""
    X = np.asarray(X, dtype=np.float64)
    r = X - sae.reconstruct(X)
    return float(1.0 - np.var(r) / (np.var(X) + 1e-12))


def activation_stats(sae: SparseAutoencoder, X: np.ndarray) -> Dict[str, float]:
    """L0, mean L1, and fraction of features that never fire on X."""
    X = np.asarray(X, dtype=np.float64)
    z = sae.encode(X)
    live_counts = np.sum(z > 0, axis=1)
    fired = np.sum(z > 0, axis=0) > 0
    return {
        "l0": float(np.mean(live_counts)),
        "l1": float(np.mean(np.sum(z, axis=1))),
        "dead_fraction": float(1.0 - np.mean(fired)),
        "n_dead": int(np.sum(~fired)),
    }


def _cosine_matrix(W: np.ndarray, D: np.ndarray) -> np.ndarray:
    """Absolute cosine similarity between columns of W (d,F) and D (d,M)."""
    wn = W / np.maximum(np.linalg.norm(W, axis=0, keepdims=True), 1e-8)
    dn = D / np.maximum(np.linalg.norm(D, axis=0, keepdims=True), 1e-8)
    return np.abs(wn.T @ dn)  # (F, M)


def feature_recovery(
    sae: SparseAutoencoder,
    D_true: np.ndarray,
    threshold: float = 0.9,
) -> Dict[str, float]:
    """Compare learned decoder directions with the true dictionary.

    A feature is "recovered" if some *distinct* learned column has absolute
    cosine similarity >= threshold with it. We do a greedy one-to-one match so
    that one learned column cannot claim several ground-truth features.
    """
    sim = _cosine_matrix(sae.W_dec, D_true)  # (F, M)
    best = sim.max(axis=0)
    f, m = sim.shape

    pairs = np.argsort(-sim.ravel())
    used_f = np.zeros(f, dtype=bool)
    used_m = np.zeros(m, dtype=bool)
    matched = 0
    for flat in pairs:
        i, j = divmod(int(flat), m)
        if used_f[i] or used_m[j]:
            continue
        if sim[i, j] < threshold:
            break
        used_f[i] = True
        used_m[j] = True
        matched += 1
        if matched == min(f, m):
            break

    return {
        "mean_best_cos": float(np.mean(best)),
        "median_best_cos": float(np.median(best)),
        "matched_fraction": float(matched / m),
        "matched": int(matched),
        "n_true": int(m),
        "threshold": float(threshold),
    }
