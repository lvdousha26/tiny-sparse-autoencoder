# tiny-sae

**A sparse autoencoder trained by [tiny-autograd](https://github.com/lvdousha26/tiny-autograd)** — the C++ compute-graph engine from my other repo, exposed to Python through a C ABI. No PyTorch, no autograd framework: the forward and backward passes run inside that engine, and this repo wires them into an SAE and measures whether the learned features are real.

Sparse autoencoders are the workhorse of mechanistic interpretability: take a dense activation vector, push it through an overcomplete bottleneck, force only a handful of hidden units to fire, and hope those units become interpretable features. The benchmark here uses a **known ground-truth dictionary**, so "did it learn real features?" is a number, not a vibe.

## Two backends

| class | what it is |
| --- | --- |
| **`TinyAutogradSAE`** | the one to use. Builds a 2-layer `Net` in the C++ engine (`TOPK` or `RELU+L1`, linear decoder, MSE), then calls `train_batch` / `sgd` / `zero_grad` — all gradients come from the engine. |
| `SparseAutoencoder` | an independent pure-NumPy reference with hand-derived gradients + Adam. Kept so the engine's gradients can be cross-checked line by line. |

They share the same `encode` / `decode` / `reconstruct` / `loss` / `fit` API and the same metrics, so `feature_recovery` etc. work on either. Both are NumPy-friendly: `fit()` takes any `(n_samples, d_in)` float array, e.g. LLM activations dumped with `.detach().cpu().numpy()`.

## Install

```bash
git clone https://github.com/lvdousha26/tiny-sparse-autoencoder.git
cd tiny-sparse-autoencoder
pip install -e .
pip install "git+https://github.com/lvdousha26/tiny-autograd.git#subdirectory=python"
```

The second command builds the sibling engine's DLL with `g++` (MinGW on Windows). If you have a local checkout instead, put its `python/` directory on `PYTHONPATH`.

## Quickstart

```python
from tiny_sae import TinyAutogradSAE, make_sparse_coding_data

X, D_true, A_true = make_sparse_coding_data(n_samples=20000, d_in=64,
                                            n_true_features=128, active_k=4)
sae = TinyAutogradSAE(d_in=64, n_features=128, top_k=4, batch=512)
sae.fit(X, epochs=30, lr=1.2, verbose=True, log_every=5)

z = sae.encode(X[:5])        # (5, 128), exactly 4 nonzeros per row
x_hat = sae.reconstruct(X)   # reconstruction
W_dec = sae.W_dec            # (64, 128): columns are the learned directions
```

```bash
PYTHONPATH=. python examples/demo.py                 # engine backend (default)
PYTHONPATH=. python examples/demo.py --backend numpy  # independent reference
PYTHONPATH=. python -m unittest discover -s tests -v
```

## What was added to the engine

`tiny-autograd` previously exposed only a fully-connected chain with MSE / cross-entropy — no sparse activation, no way to read a hidden layer. Three small extensions make the SAE possible:

1. **`TOPK` operator** in `Tensor`: row-wise `ReLU` then keep only the largest `k` values. Its backward is a gate on the output `(z > 0)`.
2. **`Net::set_sparse_penalty(lambda, layer)`**: injects `lambda/B * (z > 0)` into a hidden layer's gradient *before* backprop. Since every backward rule uses `+=`, this is exactly equivalent to adding `lambda * mean_b sum(z)` to the loss, without needing a third input on the loss node.
3. **C ABI / Python API**: `add_topk_layer`, `set_sparse_penalty`, `forward_layer` / `forward_hidden` / `forward_output` (raw activations, no softmax), `get_weights` / `set_weights`, `get_bias`, `get_weight_grad`, `layer_dims`.

`sparse_demo.cpp` in that repo verifies both new gradients against central differences.

## Architecture

```
z     = sparsity(W_enc @ x + b_enc)      # TopK, or ReLU + L1 penalty
x_hat = W_dec @ z + b_dec               # linear decoder
L     = 0.5 * mean_b ||x - x_hat||^2  [+ lambda * mean_b sum(z)]
```

`W_dec (d_in, F)`, `W_enc (F, d_in)`. The engine's MSE carries a `0.5` factor, so its parameter gradients are exactly half of the NumPy reference's (which uses plain `mean_b ||x-x_hat||²`); the backend halves the L1 coefficient too, so the two are on the same scale.

Everything downstream — reconstruction error, L0, dead features, explained variance, greedy one-to-one cosine matching against `D_true` — is computed in Python by `tiny_sae/metrics.py`.

## Does it agree with the reference?

The demo prints this before training. Both networks are seeded with **identical weights** and zero biases:

```
max |0.5*dW_enc_ref - dW_enc_engine| = 4.634e-08
max |0.5*dW_dec_ref - dW_dec_engine| = 6.079e-08
```

That is float32-vs-float64 noise, and it covers TopK and L1 separately (`tests/test_autograd_backend.py`). The reference itself is validated by finite differences on all four `L1/TopK × tied/untied` configurations.

## Results

`X = A D_true.T + noise`, 20k samples, `d_in=64`, 128 true unit-norm features, exactly 4 active per sample, Gaussian noise `std=0.01`, held-out 4k samples, 30 epochs. `matched` = fraction of true features with a *distinct* learned decoder column at `|cos| >= 0.9`.

**C++ engine backend (plain SGD):**

| model | recon ↓ | explained var ↑ | L0 | dead | matched | mean cos | time |
| --- | --- | --- | --- | --- | --- | --- | --- |
| L1, λ=0.05 | 0.3580 | 0.9486 | 21.81 | 0.00 | 1.00 | 0.989 | 4.6 s |
| L1, λ=0.10 | 0.3983 | 0.9428 | 13.78 | 0.00 | 1.00 | 0.994 | 4.6 s |
| **TopK, k=4** | **0.3052** | **0.9562** | **4.00** | 0.00 | **1.00** | **0.999** | 5.6 s |

**NumPy reference (Adam, `--backend numpy`):**

| model | recon ↓ | explained var ↑ | L0 | matched | mean cos | time |
| --- | --- | --- | --- | --- | --- | --- |
| L1, λ=0.01 | **0.0446** | **0.9936** | 77.32 | 0.25 | 0.863 | 2.1 s |
| L1, λ=0.10 | 0.3567 | 0.9488 | 12.80 | 1.00 | 0.994 | 2.4 s |
| TopK, k=4 | 0.2953 | 0.9576 | 4.00 | 1.00 | 0.999 | 4.1 s |

The two backends land in the same place (TopK recon 0.305 vs 0.295) despite different loss scaling and different optimisers. Takeaways:

- **Small λ reconstructs beautifully but isn't sparse** — 77 of 128 features fire; it's a dense autoencoder with a rotated basis and only 25% of the true dictionary recovered.
- **Larger λ recovers all 128 directions**, but L1 shrinkage biases code amplitudes and L0 stays well above the true `k`.
- **TopK needs no penalty tuning**: L0 is pinned at exactly 4, all 128 directions recovered at mean cosine 0.999, zero dead features. This is why modern SAEs prefer TopK.

The noise floor is `d_in * noise_std² = 0.0064`; no sparse model reaches it. We traced the residual: the decoder directions are right and the codes correlate 0.978 with the truth, but hard top-k picks a wrong feature in ~6% of slots (the dictionary is 2× overcomplete, so its columns are coherent). Each miss costs a whole feature's worth of error. Longer training (60–100 epochs) barely moves it — that's a property of hard k-sparse pursuit, not a convergence failure.

## Using real activations

```python
acts = hook_output.detach().float().cpu().numpy()   # (n_tokens, d_model)
sae = TinyAutogradSAE(acts.shape[1], 8 * acts.shape[1],
                      top_k=32, batch=4096)
sae.fit(acts, epochs=20, lr=0.5)
features = sae.encode(acts)
```

The graph is **dynamic**: `batch` is only the chunk size `fit` asks for, and the engine rebuilds its graph whenever the row count changes (`ta.Net(..., dynamic=True)`), keeping every learned parameter. A ragged final batch is therefore trained instead of dropped, and `fit` runs `ceil(n / batch_size)` steps per epoch. `encode` / `reconstruct` chunk arbitrary sample counts automatically.

## API

| | |
| --- | --- |
| `TinyAutogradSAE(d_in, n_features, sparsity, top_k, l1_coeff, batch, seed, init, dynamic)` | engine-backed model (`dynamic=False` pins the graph shape) |
| `.fit(X, epochs, lr, batch_size, verbose)` | engine `train_batch` + `sgd` + `zero_grad` |
| `.encode(X)` / `.decode(z)` / `.reconstruct(X)` | inference |
| `.W_dec` / `.W_enc` / `.b_dec` / `.b_enc` | parameter views |
| `.engine_train_batch(X)` / `.engine_weight_grad(layer)` | raw engine loss / gradients, for cross-checks |
| `.graph_rows` / `.steps` | current C++ graph row count (follows the last batch) / training steps |
| `SparseAutoencoder(...)` | independent NumPy reference (`.loss_and_grad`, `.save/load`, Adam) |
| `feature_recovery(sae, D_true)` | greedy one-to-one cosine matching |
| `activation_stats`, `explained_variance`, `reconstruction_error` | diagnostics |
| `make_sparse_coding_data`, `train_val_split` | synthetic benchmark |

## Layout

```
tiny_sae/
  autograd_backend.py  TinyAutogradSAE -- wires the C++ engine into an SAE
  sae.py               SparseAutoencoder -- independent NumPy reference
  optim.py             Adam (reference only)
  data.py              synthetic sparse-dictionary generator
  metrics.py           L0 / dead features / dictionary recovery
examples/demo.py      end-to-end benchmark + engine/reference gradient cross-check
tests/test_all.py              12 tests, incl. 4 finite-difference gradient checks
tests/test_autograd_backend.py 7 tests (skipped if the engine isn't installed)
```

## Limitations (deliberate)

A teaching implementation, not a production SAE library: no ghost grads / AuxK to revive dead features, no LR schedule, no tied weights in the engine backend, no multi-GPU, no streaming activation buffer. The engine is float32 CPU; the NumPy reference is float64. Those omissions keep the whole thing readable.
