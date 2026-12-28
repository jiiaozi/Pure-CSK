# Pure-CSK

Minimal PyTorch implementation of **Pure Calibrated Subspace Kernel (Pure-CSK)** for:

> *The Seen-Only Validation Paradox in Training-Free Vision-Language Adaptation: Decoupling Regression and Gating*

## Overview

Under partial class coverage, labeled support and validation images cover only a subset $\mathcal{S}$ of the known target vocabulary $\mathcal{C} = \mathcal{S} \cup \mathcal{U}$. Selecting residual weights on seen-only validation encourages unseen queries to be misclassified into seen classes (*hijacking*). **Pure-CSK** addresses this with three closed-form steps on frozen CLIP embeddings:

1. **Seen-only zero-sum residual**: fits kernel ridge regression to $R = Y - P$ where $P$ is a softmax prior strictly over $\mathcal{S}$, leaving unseen-class target bias identically zero.
2. **Decoupled quantile-calibrated gating**: sets the positive-residual gate bandwidth $\beta_g$ from the $q=0.75$ cross-class cosine similarity quantile of the seen support set (independent of the regression bandwidth $\beta$). Gating turns off automatically when $\mathcal{S} = \mathcal{C}$.
3. **Conservative selection with optional zero-shot fallback**: prepends zero-shot CLIP-CuPL logits to an ascending residual weight grid and breaks seen-validation ties toward the earliest (most conservative) candidate.

## Files

- `pure_csk.py`: Core self-contained implementation (IGT prototype aggregation, subspace projection, zero-sum KRR, adaptive decoupled gate, conservative selector, and metrics).
- `run_demo.py`: Runnable script supporting both a zero-download synthetic episode and precomputed `.safetensors` CLIP feature caches.
- `requirements.txt`: Minimal Python dependencies.

## Quickstart

```bash
pip install -r requirements.txt

# 1. Zero-download API smoke test (synthetic embeddings; CPU or GPU)
python run_demo.py

# 2. Run on a precomputed CLIP feature cache (.safetensors)
python run_demo.py --mode cache --cache /path/to/dataset.safetensors --seen-ratio 0.25 --shots 4 --seed 0
```

Expected keys in a `.safetensors` cache for `--mode cache`:
`prompts` `[C, M, D]`, `prompt_mask` `[C, M]`, `pool_10views` `[N_pool, 10, D]`, `pool_labels` `[N_pool]`, `val_tune_features` `[N_val, D]`, `val_tune_labels` `[N_val]`, `test_features` `[N_test, D]`, `test_labels` `[N_test]`, and `seed_pool_indices` `[S, C, 16]`.

## Locked Default Hyperparameters

| Parameter | Value | Description |
|---|---:|---|
| `reg_krr` ($\lambda$) | `0.05` | Ridge regularization on support Gram matrix |
| `tau_prior` ($\tau$) | `25.0` | Seen-only softmax prior temperature |
| `base_blend` ($\lambda_b$) | `0.5` | Blend between raw and projected IGT base logits |
| `beta_floor` | `2.0` | Lower guard for regression kernel bandwidth $\beta$ |
| `gate_power` ($p$) | `2.0` | Gate exponent |
| `c_val` ($c$) | `4.0` | Target attenuation exponent ($e^{-c}\approx 0.0183$) |
| `q_other` ($q$) | `0.75` | Support cross-class similarity quantile |
| `[beta_g_min, beta_g_max]` | `[10.0, 100.0]` | Adaptive gate bandwidth clip range |
| `WEIGHT_GRID` | `(0, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6)` | Ascending candidate residual weights |

## License

Released under the MIT License (see `LICENSE`).
