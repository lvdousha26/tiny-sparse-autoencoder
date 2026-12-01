"""A tiny sparse autoencoder, written from scratch with NumPy only.

Architecture (the standard "pre-bias" SAE used for language-model activations)::

    u     = x - b_dec                       # centre the input
    pre   = u @ W_enc.T + b_enc
    z     = ReLU(pre)                       # (optionally) keep only the top-k
    x_hat = z @ W_dec.T + b_dec

    L = mean_b ||x - x_hat||^2  +  l1 * mean_b sum_f z[b, f]

There is no autograd here: `loss_and_grad` derives the Jacobian by hand. That is
the whole point of the repo -- every gradient is inspectable and is verified
against central differences in tests/test_all.py.
"""

from __future__ import annotations

import json
from typing import Dict, Optional

import numpy as np

__all__ = ["SparseAutoencoder"]


class SparseAutoencoder:
    """Sparse autoencoder with L1 or TopK sparsity.

    Parameters
    ----------
    d_in : int
        Dimension of one input vector (one activation site).
    n_features : int
        Width of the hidden (feature) layer. Usually > d_in.
    sparsity : {"l1", "topk"}
        ``"l1"`` adds an L1 penalty on the hidden code; ``"topk"`` keeps only
        the k largest activations per sample and needs no penalty at all.
    l1_coeff : float
        Weight of the L1 penalty (ignored for ``"topk"``).
    top_k : int
        Number of live features per sample when ``sparsity="topk"``.
    tied : bool
        Tie the encoder to the transpose of the decoder, halving parameters.
    unit_decoder : bool
        Renormalise decoder columns to unit norm after every update. This is a
        common SAE trick: it stops the optimiser from shrinking a feature's
        weight vector instead of making its code sparse.
    seed : int
        Seed for reproducible initialisation.
    """

    def __init__(
        self,
        d_in: int,
        n_features: int,
        sparsity: str = "l1",
        l1_coeff: float = 0.05,
        top_k: int = 8,
        tied: bool = False,
        unit_decoder: bool = False,
        seed: int = 0,
    ) -> None:
        if d_in <= 0 or n_features <= 0:
            raise ValueError("d_in and n_features must be positive")
        if sparsity not in ("l1", "topk"):
            raise ValueError("sparsity must be 'l1' or 'topk'")
        if sparsity == "topk" and not (1 <= top_k <= n_features):
            raise ValueError("top_k must be in [1, n_features]")

        rng = np.random.default_rng(seed)
        self.d_in = int(d_in)
        self.n_features = int(n_features)
        self.sparsity = sparsity
        self.l1_coeff = float(l1_coeff)
        self.top_k = int(top_k)
        self.tied = bool(tied)
        self.unit_decoder = bool(unit_decoder)

        # Random unit-norm decoder columns. Starting from W_enc = W_dec.T makes
        # the first update behave like a sparse dictionary pursuit.
        w = rng.normal(0.0, 1.0, size=(d_in, n_features))
        w /= np.maximum(np.linalg.norm(w, axis=0, keepdims=True), 1e-8)
        self.W_dec = w.astype(np.float64)
        self._W_enc = self.W_dec.T.copy()
        if not tied:
            self._W_enc += rng.normal(0.0, 0.01, size=self._W_enc.shape)

        self.b_enc = np.zeros(n_features, dtype=np.float64)
        self.b_dec = np.zeros(d_in, dtype=np.float64)
        self._steps = 0

    @property
    def W_enc(self) -> np.ndarray:
        """Encoder matrix (n_features, d_in). A view of W_dec.T when tied."""
        return self.W_dec.T if self.tied else self._W_enc

    @property
    def steps(self) -> int:
        return self._steps

    def set_pre_bias(self, X: np.ndarray) -> "SparseAutoencoder":
        """Initialise b_dec to the dataset mean (important for real activations)."""
        self.b_dec[:] = np.asarray(X, dtype=np.float64).mean(axis=0)
        return self

    # ------------------------------------------------------------------
    # forward / backward
    # ------------------------------------------------------------------
    def _topk_mask(self, z: np.ndarray) -> np.ndarray:
        k = self.top_k
        # argpartition is O(B*F) instead of a full sort
        idx = np.argpartition(-z, kth=k - 1, axis=1)[:, :k]
        mask = np.zeros_like(z)
        np.put_along_axis(mask, idx, 1.0, axis=1)
        return mask * (z > 0)

    def _forward(self, X: np.ndarray):
        u = X - self.b_dec
        pre = u @ self.W_enc.T + self.b_enc
        z = np.maximum(pre, 0.0)
        if self.sparsity == "topk":
            z = z * self._topk_mask(z)
        x_hat = z @ self.W_dec.T + self.b_dec
        return u, pre, z, x_hat

    def encode(self, X: np.ndarray) -> np.ndarray:
        """Return the sparse code z (B, n_features)."""
        X = np.asarray(X, dtype=np.float64)
        return self._forward(X)[2]

    def decode(self, z: np.ndarray) -> np.ndarray:
        """Map hidden codes back to input space."""
        z = np.asarray(z, dtype=np.float64)
        return z @ self.W_dec.T + self.b_dec

    def reconstruct(self, X: np.ndarray) -> np.ndarray:
        return self.decode(self.encode(X))

    def loss(self, X: np.ndarray) -> Dict[str, float]:
        """Loss breakdown without computing gradients."""
        X = np.asarray(X, dtype=np.float64)
        _, _, z, x_hat = self._forward(X)
        recon = float(np.mean(np.sum((x_hat - X) ** 2, axis=1)))
        sparse = 0.0 if self.sparsity == "topk" else float(
            self.l1_coeff * np.mean(np.sum(z, axis=1))
        )
        l0 = float(np.mean(np.sum(z > 0, axis=1)))
        return {"loss": recon + sparse, "recon": recon, "sparse": sparse, "l0": l0}

    def loss_and_grad(self, X: np.ndarray):
        """Return ``(loss_dict, grad_dict)``. All gradients are hand-derived.

        Shapes: W_dec (d, F), W_enc (F, d), b_enc (F,), b_dec (d,).
        With tied weights the two matrix gradients are summed into W_dec.
        """
        X = np.asarray(X, dtype=np.float64)
        B = X.shape[0]
        u, pre, z, x_hat = self._forward(X)

        recon = float(np.mean(np.sum((x_hat - X) ** 2, axis=1)))
        sparse = 0.0 if self.sparsity == "topk" else float(
            self.l1_coeff * np.mean(np.sum(z, axis=1))
        )
        l0 = float(np.mean(np.sum(z > 0, axis=1)))
        info = {"loss": recon + sparse, "recon": recon, "sparse": sparse, "l0": l0}

        live = (z > 0).astype(np.float64)  # ReLU gate (and TopK gate)
        dx_hat = 2.0 * (x_hat - X) / B

        g_w_dec = dx_hat.T @ z                       # (d, F)
        g_b_dec = dx_hat.sum(axis=0)                # (d,)
        dz = dx_hat @ self.W_dec                     # (B, F)
        if self.sparsity == "l1":
            dz = dz + (self.l1_coeff / B) * live
        d_pre = dz * live                            # (B, F)

        g_w_enc = d_pre.T @ u                        # (F, d)
        g_b_enc = d_pre.sum(axis=0)                  # (F,)
        d_u = d_pre @ self.W_enc                     # (B, d)
        g_b_dec = g_b_dec - d_u.sum(axis=0)          # b_dec also enters u = x - b_dec

        grads = {"b_enc": g_b_enc, "b_dec": g_b_dec}
        if self.tied:
            grads["W_dec"] = g_w_dec + g_w_enc.T
        else:
            grads["W_dec"] = g_w_dec
            grads["W_enc"] = g_w_enc
        return info, grads

    def params(self) -> Dict[str, np.ndarray]:
        p = {"W_dec": self.W_dec, "b_enc": self.b_enc, "b_dec": self.b_dec}
        if not self.tied:
            p["W_enc"] = self._W_enc
        return p

    def _apply_unit_decoder(self) -> None:
        n = np.linalg.norm(self.W_dec, axis=0, keepdims=True)
        self.W_dec /= np.maximum(n, 1e-8)

    # ------------------------------------------------------------------
    # training
    # ------------------------------------------------------------------
    def fit(
        self,
        X: np.ndarray,
        epochs: int = 20,
        batch_size: int = 256,
        lr: float = 3e-3,
        betas=(0.9, 0.999),
        grad_clip: Optional[float] = 10.0,
        log_every: int = 0,
        seed: int = 0,
        center: bool = True,
        verbose: bool = False,
    ):
        """Mini-batch Adam training. Returns a list of per-epoch metrics.

        ``X`` can be any NumPy array of shape (n_samples, d_in) -- e.g. LLM
        activations dumped with ``acts.detach().cpu().numpy()``.
        """
        from .optim import Adam

        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != self.d_in:
            raise ValueError(f"X must have shape (n, {self.d_in})")
        if center and self._steps == 0 and np.allclose(self.b_dec, 0.0):
            self.set_pre_bias(X)

        opt = Adam(self.params(), lr=lr, betas=betas)
        rng = np.random.default_rng(seed)
        n = X.shape[0]
        history = []

        for ep in range(epochs):
            order = rng.permutation(n)
            # Same batching as the autograd backend: cover the whole epoch and
            # keep the short final batch. The old bound (n - batch_size + 1)
            # silently ran zero steps whenever n < batch_size.
            for off in range(0, n, batch_size):
                xb = X[order[off : off + batch_size]]
                _, grads = self.loss_and_grad(xb)
                if grad_clip is not None:
                    total = np.sqrt(sum(float(np.sum(g * g)) for g in grads.values()))
                    if total > grad_clip:
                        s = grad_clip / (total + 1e-12)
                        grads = {k: g * s for k, g in grads.items()}
                opt.step(grads)
                self._steps += 1
                if self.unit_decoder:
                    self._apply_unit_decoder()

            metrics = self.loss(X)
            metrics["epoch"] = ep + 1
            history.append(metrics)
            if verbose and log_every and ((ep + 1) % log_every == 0 or ep == 0):
                print(
                    f"epoch {ep + 1:3d}  loss {metrics['loss']:.6f}  "
                    f"recon {metrics['recon']:.6f}  L0 {metrics['l0']:.2f}"
                )
        return history

    # ------------------------------------------------------------------
    # persistence
    # ------------------------------------------------------------------
    def save(self, path: str) -> None:
        meta = {
            "d_in": self.d_in,
            "n_features": self.n_features,
            "sparsity": self.sparsity,
            "l1_coeff": self.l1_coeff,
            "top_k": self.top_k,
            "tied": self.tied,
            "unit_decoder": self.unit_decoder,
            "steps": self._steps,
        }
        arrays = {k: v for k, v in self.params().items()}
        arrays["b_dec"] = self.b_dec
        np.savez(path, meta=json.dumps(meta), **arrays)

    @classmethod
    def load(cls, path: str) -> "SparseAutoencoder":
        with np.load(path, allow_pickle=False) as f:
            meta = json.loads(str(f["meta"]))
            steps = meta.pop("steps")
            obj = cls(**meta)
            obj.W_dec[:] = f["W_dec"]
            obj.b_enc[:] = f["b_enc"]
            obj.b_dec[:] = f["b_dec"]
            if not obj.tied:
                obj._W_enc[:] = f["W_enc"]
            obj._steps = steps
        return obj

    def __repr__(self) -> str:
        return (
            f"SparseAutoencoder(d_in={self.d_in}, n_features={self.n_features}, "
            f"sparsity={self.sparsity!r}, l1_coeff={self.l1_coeff:g}, "
            f"top_k={self.top_k}, tied={self.tied})"
        )
