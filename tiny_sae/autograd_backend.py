"""SAE backend powered by the sibling repo's tiny_autograd C++ engine.

    https://github.com/lvdousha26/tiny-autograd  (the ``python/`` package)

The engine builds a fixed-batch static graph and does the backward pass for us:

    z     = sparsity(W_enc @ x + b_enc)       ReLU+L1 or TopK
    x_hat = W_dec @ z + b_dec
    L     = 0.5 * mean_b ||x - x_hat||^2  [+ lambda * mean_b sum(z)]

So no gradient is written in Python here. The NumPy implementation in ``sae.py``
is kept as an independent reference: ``tests/test_autograd_backend.py`` compares
the engine's parameter gradients against it element by element.

Install the engine with::

    pip install "git+https://github.com/lvdousha26/tiny-autograd.git#subdirectory=python"

or, for a local checkout, put ``<tiny-autograd>/python`` on PYTHONPATH.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np

__all__ = ["TinyAutogradSAE"]


class TinyAutogradSAE:
    """Sparse autoencoder whose forward/backward runs in the C++ engine.

    Parameters
    ----------
    d_in, n_features : int
        Input dimension and number of learned features.
    sparsity : {"topk", "l1"}
        ``"topk"`` uses the engine's TopK activation (exactly ``top_k`` live
        features per sample); ``"l1"`` uses ReLU plus an L1 penalty on the code.
    top_k : int
        Live features per sample for ``sparsity="topk"``.
    l1_coeff : float
        L1 weight in the same units as ``sae.py``. The engine's MSE loss carries
        a factor 0.5, so the penalty passed down is halved to keep the two
        backends comparable.
    batch : int
        Nominal chunk size for ``fit`` / ``encode``. The engine runs in
        **dynamic graph** mode, so a final short batch is used as-is: the graph
        is rebuilt at that row count and all learned parameters are preserved.
    dynamic : bool
        Set False to fall back to a fixed-shape graph (slightly faster, but a
        ragged final batch is rejected).
    seed : int
        Seed for initialisation (and the C++ RNG).
    init : {"unit", "normal"}
        ``"unit"`` initialises decoder columns to unit norm with
        ``W_enc = W_dec.T`` (same starting point as ``sae.py``).
    """

    def __init__(
        self,
        d_in: int,
        n_features: int,
        sparsity: str = "topk",
        top_k: int = 4,
        l1_coeff: float = 0.05,
        batch: int = 256,
        seed: int = 0,
        init: str = "unit",
        dynamic: bool = True,
    ) -> None:
        try:
            import tiny_autograd as ta
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise ImportError(
                "找不到 tiny_autograd。请先安装你另一个仓库里的包：\n"
                '  pip install "git+https://github.com/lvdousha26/tiny-autograd.git#subdirectory=python"\n'
                "或把 <tiny-autograd>/python 加到 PYTHONPATH。"
            ) from exc

        if sparsity not in ("topk", "l1"):
            raise ValueError("sparsity must be 'topk' or 'l1'")
        if init not in ("unit", "normal"):
            raise ValueError("init must be 'unit' or 'normal'")
        if sparsity == "topk" and not (1 <= top_k <= n_features):
            raise ValueError("top_k must be in [1, n_features]")

        self._ta = ta
        self.d_in = int(d_in)
        self.n_features = int(n_features)
        self.sparsity = sparsity
        self.top_k = int(top_k)
        self.l1_coeff = float(l1_coeff)
        self.batch = int(batch)
        self.dynamic = bool(dynamic)
        self.seed = int(seed)
        self.init = init
        self._net = None
        self._steps = 0

    # ------------------------------------------------------------------
    @property
    def steps(self) -> int:
        return self._steps

    @property
    def graph_rows(self) -> int:
        """当前 C++ 计算图的实际行数（动态图会随最后一批变化）。"""
        return self._ensure().graph_rows

    def _ensure(self, batch: Optional[int] = None):
        if batch is not None and int(batch) != self.batch:
            # batch 现在只是 Python 侧的切块大小，引擎会按实际行数自行重建图
            self.batch = int(batch)
        if self._net is None:
            self._net = self._build(self.batch)
        return self._net

    def _build(self, batch: int):
        ta = self._ta
        ta.manual_seed(self.seed)
        net = ta.Net(batch=batch, dynamic=self.dynamic)
        if self.sparsity == "topk":
            net.add_topk_layer(self.d_in, self.n_features, self.top_k)
        else:
            net.add_layer(self.d_in, self.n_features, "relu")
            # 引擎的 MSE 带 0.5 因子，惩罚同步减半才能与 sae.py 同尺度
            net.set_sparse_penalty(0.5 * self.l1_coeff, 0)
        net.add_layer(self.n_features, self.d_in, "none")
        net.set_loss("mse").set_backward("memo")

        if self.init == "unit":
            rng = np.random.default_rng(self.seed)
            w = rng.normal(0.0, 1.0, size=(self.d_in, self.n_features))
            w /= np.maximum(np.linalg.norm(w, axis=0, keepdims=True), 1e-8)
            net.set_weights(1, w.astype(np.float32))
            net.set_weights(0, w.T.copy().astype(np.float32))
            net.set_bias(0, np.zeros((1, self.n_features), dtype=np.float32))
            net.set_bias(1, np.zeros((1, self.d_in), dtype=np.float32))
        else:
            net.init_parameters(0.0, 0.1)
        return net

    # ------------------------------------------------------------------
    # 参数视图。引擎的权重按 (out, in) 存放，正好是我们要的方向。
    @property
    def W_dec(self) -> np.ndarray:
        return self._ensure().get_weights(1).astype(np.float64)

    @property
    def W_enc(self) -> np.ndarray:
        return self._ensure().get_weights(0).astype(np.float64)

    @property
    def b_dec(self) -> np.ndarray:
        return self._ensure().get_bias(1).reshape(-1).astype(np.float64)

    @property
    def b_enc(self) -> np.ndarray:
        return self._ensure().get_bias(0).reshape(-1).astype(np.float64)

    def encode(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32)
        return self._ensure().forward_hidden(X).astype(np.float64)

    def decode(self, z: np.ndarray) -> np.ndarray:
        z = np.asarray(z, dtype=np.float64)
        return z @ self.W_dec.T + self.b_dec.reshape(1, -1)

    def reconstruct(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32)
        return self._ensure().forward_output(X).astype(np.float64)

    def loss(self, X: np.ndarray) -> Dict[str, float]:
        """按 sae.py 的口径报告（重建误差不乘 0.5），便于两张表直接对照。"""
        X = np.asarray(X, dtype=np.float64)
        x_hat = self.reconstruct(X)
        z = self.encode(X)
        recon = float(np.mean(np.sum((x_hat - X) ** 2, axis=1)))
        sparse = 0.0 if self.sparsity == "topk" else float(
            self.l1_coeff * np.mean(np.sum(z, axis=1))
        )
        return {
            "loss": recon + sparse,
            "recon": recon,
            "sparse": sparse,
            "l0": float(np.mean(np.sum(z > 0, axis=1))),
        }

    def engine_weight_grad(self, layer: int) -> np.ndarray:
        """读 C++ 引擎算出的权重梯度（train_batch 之后有效）。"""
        return self._ensure().get_weight_grad(layer).astype(np.float64)

    def engine_train_batch(self, X: np.ndarray) -> float:
        """跑一次前向+反向，返回引擎口径的损失（MSE 带 0.5 因子）。

        任意行数都可以：动态图会按 X.shape[0] 重建图并保留参数。
        """
        X = np.asarray(X, dtype=np.float32)
        net = self._ensure()
        return float(net.train_batch(X, X))

    # ------------------------------------------------------------------
    def fit(
        self,
        X: np.ndarray,
        epochs: int = 20,
        lr: float = 0.05,
        batch_size: Optional[int] = None,
        seed: int = 0,
        verbose: bool = False,
        log_every: int = 0,
    ):
        """Mini-batch SGD，全部由 C++ 引擎执行前向/反向/更新。"""
        X = np.asarray(X, dtype=np.float32)
        if X.ndim != 2 or X.shape[1] != self.d_in:
            raise ValueError(f"X must have shape (n, {self.d_in})")
        net = self._ensure(batch_size)
        rng = np.random.default_rng(seed)
        n = X.shape[0]
        history = []

        for ep in range(epochs):
            order = rng.permutation(n)
            total = 0.0
            steps = 0
            # 不再丢尾批：动态图按每行数重建，最后一批可以不足 self.batch
            for off in range(0, n, self.batch):
                xb = np.ascontiguousarray(X[order[off : off + self.batch]])
                total += float(net.train_batch(xb, xb))
                net.sgd(lr)
                net.zero_grad()
                self._steps += 1
                steps += 1
            metrics = self.loss(X)
            metrics["epoch"] = ep + 1
            metrics["engine_loss"] = total / max(steps, 1)
            history.append(metrics)
            if verbose and log_every and ((ep + 1) % log_every == 0 or ep == 0):
                print(
                    f"epoch {ep + 1:3d}  recon {metrics['recon']:.6f}  "
                    f"L0 {metrics['l0']:.2f}"
                )
        return history

    def __repr__(self) -> str:
        return (
            f"TinyAutogradSAE(d_in={self.d_in}, n_features={self.n_features}, "
            f"sparsity={self.sparsity!r}, top_k={self.top_k}, batch={self.batch}, "
            f"dynamic={self.dynamic})"
        )
