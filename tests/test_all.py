"""Unit tests. Run with:  python -m unittest discover -s tests -v"""

from __future__ import annotations

import os
import tempfile
import unittest

import numpy as np

from tiny_sae import (
    SparseAutoencoder,
    activation_stats,
    feature_recovery,
    make_sparse_coding_data,
    reconstruction_error,
)


def _smooth_setup(d_in, n_features, tied, seed=1):
    """Make a network whose ReLUs are all comfortably on, so finite
    differences are not evaluated across a kink."""
    sae = SparseAutoencoder(d_in, n_features, tied=tied, seed=seed)
    rng = np.random.default_rng(seed)
    sae.W_dec[:] = rng.normal(0, 0.2, size=sae.W_dec.shape)
    if not tied:
        sae._W_enc[:] = rng.normal(0, 0.2, size=sae._W_enc.shape)
    sae.b_enc[:] = 2.0 + np.linspace(0.0, 1.0, n_features)
    sae.b_dec[:] = rng.normal(0, 0.05, size=d_in)
    X = rng.normal(0, 0.1, size=(6, d_in))
    return sae, X


def check_gradients(sae, X, h=1e-6):
    info, grads = sae.loss_and_grad(X)
    assert abs(info["loss"] - sae.loss(X)["loss"]) < 1e-12
    worst_abs, worst_rel = 0.0, 0.0
    for name, p in sae.params().items():
        g = grads[name]
        assert g.shape == p.shape, (name, g.shape, p.shape)
        for idx in np.ndindex(p.shape):
            orig = p[idx]
            p[idx] = orig + h
            lp = sae.loss(X)["loss"]
            p[idx] = orig - h
            lm = sae.loss(X)["loss"]
            p[idx] = orig
            numeric = (lp - lm) / (2 * h)
            err = abs(numeric - g[idx])
            worst_abs = max(worst_abs, err)
            worst_rel = max(worst_rel, err / max(1e-6, abs(numeric)))
    return worst_abs, worst_rel


class TestGradients(unittest.TestCase):
    def test_l1_untied(self):
        sae, X = _smooth_setup(5, 7, tied=False)
        sae.l1_coeff = 0.05
        a, r = check_gradients(sae, X)
        self.assertLess(a, 1e-6, f"max abs err {a:.3e}, rel {r:.3e}")

    def test_l1_tied(self):
        sae, X = _smooth_setup(5, 7, tied=True)
        sae.l1_coeff = 0.05
        a, r = check_gradients(sae, X)
        self.assertLess(a, 1e-6, f"max abs err {a:.3e}, rel {r:.3e}")

    def test_topk_untied(self):
        sae, X = _smooth_setup(5, 7, tied=False)
        sae.sparsity = "topk"
        sae.top_k = 3
        a, r = check_gradients(sae, X)
        self.assertLess(a, 1e-6, f"max abs err {a:.3e}, rel {r:.3e}")

    def test_topk_tied(self):
        sae, X = _smooth_setup(5, 7, tied=True)
        sae.sparsity = "topk"
        sae.top_k = 3
        a, r = check_gradients(sae, X)
        self.assertLess(a, 1e-6, f"max abs err {a:.3e}, rel {r:.3e}")

    def test_b_dec_appears_twice(self):
        # b_dec is both the output bias and (negated) the encoder pre-bias.
        # A bug that forgets the second term is caught here specifically.
        sae, X = _smooth_setup(4, 6, tied=False)
        _, grads = sae.loss_and_grad(X)
        h = 1e-6
        _, bgrads = sae.loss_and_grad(X)
        p = sae.b_dec
        for j in range(p.size):
            orig = p[j]
            p[j] = orig + h
            lp = sae.loss(X)["loss"]
            p[j] = orig - h
            lm = sae.loss(X)["loss"]
            p[j] = orig
            num = (lp - lm) / (2 * h)
            self.assertLess(abs(num - bgrads["b_dec"][j]), 1e-6)


class TestBehaviour(unittest.TestCase):
    def test_shapes(self):
        sae = SparseAutoencoder(8, 20, seed=0)
        X = np.random.default_rng(0).normal(size=(13, 8))
        self.assertEqual(sae.encode(X).shape, (13, 20))
        self.assertEqual(sae.decode(sae.encode(X)).shape, (13, 8))
        self.assertEqual(sae.reconstruct(X).shape, (13, 8))
        self.assertEqual(set(sae.loss(X)), {"loss", "recon", "sparse", "l0"})

    def test_topk_exactly_k_live(self):
        sae, X = _smooth_setup(8, 12, tied=False)
        sae.sparsity = "topk"
        sae.top_k = 3
        z = sae.encode(X)
        self.assertTrue(np.all((z > 0).sum(axis=1) == 3))

    def test_invalid_args(self):
        with self.assertRaises(ValueError):
            SparseAutoencoder(8, 4, sparsity="nope")
        with self.assertRaises(ValueError):
            SparseAutoencoder(8, 4, sparsity="topk", top_k=9)
        sae = SparseAutoencoder(8, 4)
        with self.assertRaises(ValueError):
            sae.fit(np.zeros((5, 7)))

    def test_feature_recovery_on_identical_dictionary(self):
        rng = np.random.default_rng(3)
        D = rng.normal(size=(8, 6))
        D /= np.linalg.norm(D, axis=0, keepdims=True)
        sae = SparseAutoencoder(8, 6, seed=0)
        sae.W_dec[:] = D
        sae._W_enc[:] = D.T
        rec = feature_recovery(sae, D, threshold=0.99)
        self.assertAlmostEqual(rec["mean_best_cos"], 1.0, places=6)
        self.assertAlmostEqual(rec["matched_fraction"], 1.0, places=6)

    def test_fit_reduces_reconstruction_error(self):
        X, _, _ = make_sparse_coding_data(
            n_samples=2000, d_in=16, n_true_features=24, active_k=3,
            noise_std=0.0, seed=5,
        )
        sae = SparseAutoencoder(16, 24, sparsity="topk", top_k=3, seed=5)
        before = reconstruction_error(sae, X)
        sae.fit(X, epochs=12, batch_size=128, lr=5e-3)
        after = reconstruction_error(sae, X)
        self.assertLess(after, 0.2 * before, f"{before:.5f} -> {after:.5f}")

    def test_save_load_roundtrip(self):
        sae = SparseAutoencoder(6, 10, sparsity="topk", top_k=2, unit_decoder=True, seed=2)
        X = np.random.default_rng(2).normal(size=(20, 6))
        sae.fit(X, epochs=2, batch_size=8)
        expected = sae.reconstruct(X)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "sae.npz")
            sae.save(path)
            other = SparseAutoencoder.load(path)
        self.assertTrue(np.allclose(expected, other.reconstruct(X)))
        self.assertEqual(other.steps, sae.steps)

    def test_activation_stats_keys(self):
        sae = SparseAutoencoder(5, 9, seed=0)
        X = np.random.default_rng(0).normal(size=(7, 5))
        s = activation_stats(sae, X)
        self.assertEqual(set(s), {"l0", "l1", "dead_fraction", "n_dead"})
        self.assertGreaterEqual(s["dead_fraction"], 0.0)

    def test_fit_trains_when_sample_count_below_batch_size(self):
        # The batching bound used to be range(0, n - batch + 1, batch), which
        # is empty for n < batch: fit() returned "successfully" without a
        # single optimiser step, and the two backends then disagree on how
        # many samples an epoch covers.
        sae = SparseAutoencoder(8, 16, seed=0)
        X = np.random.default_rng(0).normal(size=(100, 8))
        before = sae.W_enc.copy()
        sae.fit(X, epochs=1, batch_size=256)
        self.assertEqual(sae.steps, 1)
        self.assertFalse(np.allclose(before, sae.W_enc))

    def test_fit_covers_every_sample_in_last_batch(self):
        # n = 10 with batch 4 used to run 2 steps (8 samples); the remaining
        # 2 must be trained too, matching the autograd backend.
        sae = SparseAutoencoder(6, 10, seed=1)
        X = np.random.default_rng(1).normal(size=(10, 6))
        sae.fit(X, epochs=1, batch_size=4)
        self.assertEqual(sae.steps, 3)


if __name__ == "__main__":
    unittest.main()
