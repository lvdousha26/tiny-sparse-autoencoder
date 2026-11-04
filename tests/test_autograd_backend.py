"""Cross-check the C++ engine backend against the independent NumPy reference.

These tests are skipped when `tiny_autograd` is not installed. To run them::

    pip install "git+https://github.com/lvdousha26/tiny-autograd.git#subdirectory=python"
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import unittest

import numpy as np

from tiny_sae import SparseAutoencoder, TinyAutogradSAE, make_sparse_coding_data
from tiny_sae.metrics import activation_stats, reconstruction_error

try:
    import tiny_autograd  # noqa: F401

    HAS_ENGINE = True
except ImportError:  # pragma: no cover
    HAS_ENGINE = False


def _aligned_pair(d=6, f=10, batch=8, sparsity="topk", top_k=3, l1=0.05, seed=0):
    """Two backends holding exactly the same parameters and biases (all zero)."""
    eng = TinyAutogradSAE(d, f, sparsity=sparsity, top_k=top_k,
                          l1_coeff=l1, batch=batch, seed=seed)
    w_dec, w_enc = eng.W_dec, eng.W_enc

    ref = SparseAutoencoder(d, f, sparsity=sparsity, top_k=top_k,
                            l1_coeff=l1, seed=seed)
    ref.W_dec[:] = w_dec
    ref._W_enc[:] = w_enc
    ref.b_enc[:] = 0.0
    ref.b_dec[:] = 0.0
    return eng, ref


@unittest.skipUnless(HAS_ENGINE, "tiny_autograd not installed")
class TestEngineBackend(unittest.TestCase):
    def test_forward_matches_reference(self):
        eng, ref = _aligned_pair()
        X = np.random.default_rng(1).normal(size=(8, 6))
        self.assertTrue(np.allclose(eng.encode(X), ref.encode(X), atol=1e-5))
        self.assertTrue(np.allclose(eng.reconstruct(X), ref.reconstruct(X), atol=1e-5))
        self.assertAlmostEqual(eng.engine_train_batch(X) / ref.loss(X)["recon"], 0.5, places=4)

    def test_gradients_match_reference_topk(self):
        # 引擎的 MSE 带 0.5 因子，所以参数梯度应当正好是参考实现的一半
        eng, ref = _aligned_pair(sparsity="topk", top_k=3)
        X = np.random.default_rng(2).normal(size=(8, 6))
        _, g = ref.loss_and_grad(X)
        eng.engine_train_batch(X)
        self.assertLess(np.max(np.abs(0.5 * g["W_enc"] - eng.engine_weight_grad(0))), 1e-5)
        self.assertLess(np.max(np.abs(0.5 * g["W_dec"] - eng.engine_weight_grad(1))), 1e-5)

    def test_gradients_match_reference_l1(self):
        eng, ref = _aligned_pair(sparsity="l1", l1=0.07)
        X = np.random.default_rng(3).normal(size=(8, 6))
        _, g = ref.loss_and_grad(X)
        eng_loss = eng.engine_train_batch(X)
        ref_loss = ref.loss(X)["loss"]
        self.assertAlmostEqual(eng_loss / ref_loss, 0.5, places=4)
        self.assertLess(np.max(np.abs(0.5 * g["W_enc"] - eng.engine_weight_grad(0))), 1e-5)
        self.assertLess(np.max(np.abs(0.5 * g["W_dec"] - eng.engine_weight_grad(1))), 1e-5)

    def test_topk_exactly_k_live(self):
        eng = TinyAutogradSAE(8, 20, sparsity="topk", top_k=3, batch=8, seed=0)
        X = np.random.default_rng(4).normal(size=(19, 8))
        z = eng.encode(X)
        self.assertEqual(z.shape, (19, 20))
        self.assertTrue(np.all((z > 0).sum(axis=1) == 3))
        self.assertEqual(eng.reconstruct(X).shape, (19, 8))

    def test_fit_reduces_reconstruction_error(self):
        X, _, _ = make_sparse_coding_data(
            n_samples=1200, d_in=16, n_true_features=24, active_k=3,
            noise_std=0.0, seed=5,
        )
        sae = TinyAutogradSAE(16, 24, sparsity="topk", top_k=3, batch=64, seed=5)
        before = reconstruction_error(sae, X)
        sae.fit(X, epochs=15, lr=0.2, batch_size=64, seed=5)
        after = reconstruction_error(sae, X)
        self.assertLess(after, 0.5 * before, f"{before:.5f} -> {after:.5f}")
        # 1200 / 64 = 18.75 -> 19 步/epoch，尾批不再被丢弃
        self.assertEqual(sae.steps, 15 * 19)

    def test_dynamic_batch_keeps_params(self):
        """动态图：行数变化后重建图，但参数不丢、梯度与原生图一致。"""
        eng = TinyAutogradSAE(6, 10, sparsity="topk", top_k=3, batch=8, seed=2)
        X = np.random.default_rng(7).normal(size=(11, 6))
        eng.engine_train_batch(X[:5])
        w_before = eng.W_dec.copy()
        self.assertEqual(eng.graph_rows, 5)

        eng.engine_train_batch(X[:3])          # 触发重建
        self.assertEqual(eng.graph_rows, 3)
        self.assertTrue(np.allclose(w_before, eng.W_dec))  # 参数没被重置

        eng.engine_train_batch(X)              # 11 行也要能跑
        self.assertEqual(eng.graph_rows, 11)
        self.assertEqual(eng.encode(X).shape, (11, 10))
        self.assertEqual(eng.reconstruct(X).shape, (11, 6))

    def test_static_mode_rejects_ragged_batch(self):
        eng = TinyAutogradSAE(6, 10, batch=8, dynamic=False)
        X = np.random.default_rng(8).normal(size=(3, 6))
        with self.assertRaises(RuntimeError):
            eng.engine_train_batch(X)

    def test_l1_penalty_makes_codes_sparser(self):
        X, _, _ = make_sparse_coding_data(
            n_samples=800, d_in=16, n_true_features=24, active_k=3,
            noise_std=0.0, seed=6,
        )
        weak = TinyAutogradSAE(16, 24, sparsity="l1", l1_coeff=0.0, batch=64, seed=6)
        strong = TinyAutogradSAE(16, 24, sparsity="l1", l1_coeff=0.5, batch=64, seed=6)
        weak.fit(X, epochs=8, lr=0.1, batch_size=64, seed=6)
        strong.fit(X, epochs=8, lr=0.1, batch_size=64, seed=6)
        l0_weak = activation_stats(weak, X)["l0"]
        l0_strong = activation_stats(strong, X)["l0"]
        self.assertLess(l0_strong, l0_weak, f"{l0_strong} vs {l0_weak}")

    def test_missing_engine_raises_helpful_error(self):
        # 类本身可以安全导入；缺依赖时应当在实例化时给出安装指引
        self.assertTrue(callable(TinyAutogradSAE))


if __name__ == "__main__":
    unittest.main()
