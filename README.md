# tiny-sae

**A sparse autoencoder you can read in one sitting.** Pure NumPy, no autograd, no PyTorch — every gradient is derived by hand and checked against central differences.

Sparse autoencoders are the workhorse of mechanistic interpretability: take a dense activation vector from a neural network, push it through an overcomplete bottleneck, and force only a handful of hidden units to fire. If it works, those hidden units become interpretable features. This repo is a self-contained toy implementation of that idea, plus a synthetic benchmark with a **known ground-truth dictionary** so you can measure whether the features it learns are real.

## Why another SAE?

Most SAE repos are thin wrappers around PyTorch autograd. Here the point is the opposite: you can open `tiny_sae/sae.py` and read the entire forward and backward pass, including the slightly sneaky part where `b_dec` appears twice. That makes it a good companion to a tiny autograd engine — and it means the gradients are verified, not assumed.

- **NumPy only** (`numpy>=1.21`), ~350 lines of actual logic
- **L1 and TopK sparsity**, tied or untied weights, optional unit-norm decoder
- **Hand-written Adam**, mini-batch training, gradient clipping, save/load
- **Gradient checks** on all four sparsity/weight-tying combinations
- **Feature recovery metrics** against a known dictionary

## Install

```bash
git clone https://github.com/lvdousha26/tiny-sparse-autoencoder.git
cd tiny-sparse-autoencoder
pip install -e .          # or just: pip install numpy
```

## Quickstart

```python
from tiny_sae import SparseAutoencoder, make_sparse_coding_data

X, D_true, A_true = make_sparse_coding_data(n_samples=20000, d_in=64,
                                           n_true_features=128, active_k=4)
sae = SparseAutoencoder(d_in=64, n_features=128, sparsity="topk", top_k=4)
sae.fit(X, epochs=30, verbose=True, log_every=5)

z = sae.encode(X[:5])              # (5, 128) but only 4 nonzeros per row
x_hat = sae.decode(z)              # reconstruction
```

Full demo (prints a comparison table and the learned directions):

```bash
PYTHONPATH=. python examples/demo.py
PYTHONPATH=. python -m unittest discover -s tests -v
```

## Architecture

```
u     = x - b_dec                       centre the input (b_dec init = mean(X))
pre   = u @ W_enc.T + b_enc
z     = ReLU(pre)                       [TopK: keep only the k largest per row]
x_hat = z @ W_dec.T + b_dec

L = mean_b ||x - x_hat||^2 + lambda * mean_b sum_f z[b,f]     (L1 mode)
L = mean_b ||x - x_hat||^2                                   (TopK mode)
```

Shapes: `W_dec (d_in, F)`, `W_enc (F, d_in)`, `b_enc (F,)`, `b_dec (d_in,)`.
With `tied=True`, `W_enc` is just a view of `W_dec.T`, halving the parameters.

The backward pass in `loss_and_grad`:

```
dx_hat = 2 (x_hat - x) / B
gW_dec = dx_hat.T @ z ;               gz = dx_hat @ W_dec
gz    += (lambda / B) * (z > 0)        # L1 subgradient, absent for TopK
dpre   = gz * (z > 0)                  # ReLU gate (+ TopK gate)
gW_enc = dpre.T @ u ;                  gb_enc = dpre.sum(0)
gb_dec = dx_hat.sum(0) - (dpre @ W_enc).sum(0)
```

The last line is the easy-to-miss bit: `b_dec` is both the output bias (`+`) and the encoder pre-bias (`-`). There is a dedicated test for exactly this term.

## Demo results

`X = A D_true.T + noise`, 20k samples, `d_in=64`, 128 true unit-norm features, exactly 4 active per sample, Gaussian noise `std=0.01`. Evaluated on a held-out 4k samples after 30 epochs. `matched` is the fraction of true features with a *distinct* learned decoder column at `|cos| >= 0.9` (greedy one-to-one matching).

| model | recon ↓ | explained var ↑ | L0 | dead | matched | mean cos | time |
| --- | --- | --- | --- | --- | --- | --- | --- |
| L1, λ=0.01 | **0.0446** | **0.9936** | 77.32 | 0.00 | 0.25 | 0.863 | 2.1 s |
| L1, λ=0.10 | 0.3567 | 0.9488 | 12.80 | 0.00 | 1.00 | 0.994 | 2.4 s |
| TopK, k=4 | 0.2953 | 0.9576 | **4.00** | 0.00 | **1.00** | **0.999** | 4.1 s |

Reading this:

- **Small λ reconstructs beautifully but isn't sparse** — 77 of 128 features fire, so it is just a (near-)dense autoencoder with a rotated basis. Only 25% of the true dictionary is recovered.
- **Larger λ recovers all 128 directions** but L1 shrinkage biases the code amplitudes; L0 stays at 12.8, three times the true sparsity.
- **TopK needs no penalty tuning**: L0 is exactly the true `k=4`, all 128 directions are recovered with mean cosine 0.999, and no feature dies. This is why modern SAEs (e.g. OpenAI's TopK SAE) prefer it.

The noise floor for this dataset is `d_in * noise_std² = 0.0064`, so none of the sparse models reaches it. We checked where the residual comes from: the TopK decoder directions are right and the codes correlate 0.978 with the true ones, but hard top-k selection picks a wrong feature in ~6% of slots (the dictionary is 2× overcomplete, so its columns are not orthogonal). Each miss costs a full feature's worth of error. That is a property of hard k-sparse pursuit on a coherent dictionary, not a training failure — longer training (60–100 epochs) does not move the number.

## Using real activations

`fit()` takes any `(n_samples, d_in)` float array, so it can sit downstream of a PyTorch/TensorFlow model without any extra glue:

```python
acts = hook_output.detach().float().cpu().numpy()   # (n_tokens, d_model)
sae = SparseAutoencoder(acts.shape[1], n_features=8 * acts.shape[1],
                        sparsity="topk", top_k=32, unit_decoder=True)
sae.fit(acts, epochs=20, batch_size=4096, lr=3e-4, center=True)
features = sae.encode(acts)
```

For real activations, `center=True` (the default) initialises `b_dec` to the activation mean — skipping this is a classic reason SAEs train poorly.

## API

| | |
| --- | --- |
| `SparseAutoencoder(d_in, n_features, sparsity, l1_coeff, top_k, tied, unit_decoder, seed)` | model |
| `.fit(X, epochs, batch_size, lr, grad_clip, verbose, center)` | train, returns per-epoch metrics |
| `.encode(X)` / `.decode(z)` / `.reconstruct(X)` | inference |
| `.loss(X)` / `.loss_and_grad(X)` | loss breakdown / analytic gradients |
| `.save(path)` / `SparseAutoencoder.load(path)` | `.npz` round-trip |
| `feature_recovery(sae, D_true)` | greedy one-to-one cosine matching |
| `activation_stats`, `explained_variance`, `reconstruction_error` | diagnostics |
| `make_sparse_coding_data`, `train_val_split` | synthetic benchmark |

## Layout

```
tiny_sae/
  sae.py       forward, hand-derived backward, fit, save/load
  optim.py     Adam
  data.py      synthetic sparse-dictionary generator
  metrics.py   L0 / dead features / dictionary recovery
examples/demo.py        end-to-end benchmark
tests/test_all.py       12 tests, incl. 4 finite-difference gradient checks
```

## Limitations (deliberate)

It is a teaching implementation, not a production SAE library: no ghost grads / AuxK for dead features, no learning-rate schedule, no tied-weight resampling, no multi-GPU, no streaming activation buffer. Float64 CPU only. Those omissions keep the whole thing readable — and the ones that matter for real LLM activations are called out above.
