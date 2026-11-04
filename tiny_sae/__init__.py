"""tiny-sae: a sparse autoencoder you can read in one sitting.

    from tiny_sae import SparseAutoencoder, make_sparse_coding_data

    X, _, _ = make_sparse_coding_data()
    sae = SparseAutoencoder(d_in=X.shape[1], n_features=128, sparsity="topk", top_k=4)
    sae.fit(X, epochs=20, verbose=True)
    z = sae.encode(X[:5])       # sparse features
"""

from .data import make_sparse_coding_data, train_val_split
from .metrics import (
    activation_stats,
    explained_variance,
    feature_recovery,
    reconstruction_error,
)
from .optim import Adam
from .sae import SparseAutoencoder

__version__ = "0.1.0"

__all__ = [
    "SparseAutoencoder",
    "Adam",
    "make_sparse_coding_data",
    "train_val_split",
    "reconstruction_error",
    "explained_variance",
    "activation_stats",
    "feature_recovery",
]
