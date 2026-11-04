"""tiny-sae: a sparse autoencoder you can read in one sitting.

Two backends that share the same metrics:

* ``TinyAutogradSAE`` -- forward/backward executed by the C++ engine in the
  sibling repo `tiny-autograd <https://github.com/lvdousha26/tiny-autograd>`_
  (this is the one to use).
* ``SparseAutoencoder`` -- a standalone NumPy reference with hand-derived
  gradients, kept for independent gradient cross-checks.

    from tiny_sae import TinyAutogradSAE, make_sparse_coding_data

    X, _, _ = make_sparse_coding_data()
    sae = TinyAutogradSAE(d_in=X.shape[1], n_features=128, top_k=4)
    sae.fit(X, epochs=20, verbose=True)
    z = sae.encode(X[:5])       # sparse features
"""

from .autograd_backend import TinyAutogradSAE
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
    "TinyAutogradSAE",
    "SparseAutoencoder",
    "Adam",
    "make_sparse_coding_data",
    "train_val_split",
    "reconstruction_error",
    "explained_variance",
    "activation_stats",
    "feature_recovery",
]
