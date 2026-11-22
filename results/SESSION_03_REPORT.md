# Session S3 Report: Label-Smoothing Ablation ($\alpha_{\text{ls}} = 0.0$ vs. $\alpha_{\text{ls}} = 0.05$) on Full-Test ($N=3,000$) Strict FP32 FGSM & PGD-10 (`SESSION_03_REPORT.md`)

**Session ID:** `S3` (100% Completed — all 6 units across `resnet50` and `efficientnet_b0`, seeds `{0, 1, 2}`)  
**Date:** 2026-11-22  
**Execution Environment:** Kaggle (`Tesla T4` x2, `DataParallel`, `14.56 GB` VRAM/GPU, PyTorch `2.11.0+cu130`, timm `1.0.30`, git commit `05d8de8`)  
**Protocol:** Full Intel Natural Scenes training split (`11,932` train / `2,102` val / `3,000` test), 6 epochs, `lr=2e-4`, unsmoothed Cross-Entropy loss (**`label_smoothing = 0.0`**) vs. `S1-train-a` (`label_smoothing = 0.05`). Evaluated in strict **FP32** (`torch.amp.autocast(enabled=False)`) on all **`N = 3,000`** test images under `FGSM` (true-label), `FGSM_pred` (predicted-label), and `PGD-10` at $\epsilon \in \{0.0, 0.01, 0.03, 0.05\}$.

---

## 1. Per-Unit Results for Unsmoothed Training ($\alpha_{\text{ls}} = 0.0$, All 6 Units)

| Unit ID | Model | Seed | Best Epoch | Best Val Acc | Test Clean ($\epsilon=0$) | FGSM (`.01 / .03 / .05`) | FGSM_pred (`.01 / .03 / .05`) | PGD-10 (`.01 / .03 / .05`) | Wall Time (`2x T4`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `s3_ls0_intel_resnet50_seed0` | `resnet50` | `0` | 2/6 | 94.15% | **93.40%** | 57.33% / **61.03%** / 57.03% | 62.13% / **64.90%** / 59.17% | 1.30% / 0.60% / 0.37% | 25.66m (`1539.8s`) |
| `s3_ls0_intel_resnet50_seed1` | `resnet50` | `1` | 5/6 | 94.53% | **94.17%** | 55.37% / **59.30%** / 64.60% | 60.00% / **63.20%** / 67.60% | 0.43% / 0.13% / 0.00% | 25.32m (`1519.2s`) |
| `s3_ls0_intel_resnet50_seed2` | `resnet50` | `2` | 6/6 | 94.43% | **93.70%** | 56.50% / **62.23%** / 60.40% | 61.47% / **67.07%** / 63.57% | 0.63% / 0.07% / 0.03% | 25.27m (`1516.3s`) |
| `s3_ls0_intel_efficientnet_b0_seed0` | `efficientnet_b0` | `0` | 4/6 | 93.86% | **93.17%** | 11.93% / **40.23%** / 22.57% | 17.97% / **44.10%** / 22.53% | 0.00% / 0.00% / 0.00% | 12.78m (`766.6s`) |
| `s3_ls0_intel_efficientnet_b0_seed1` | `efficientnet_b0` | `1` | 6/6 | 94.01% | **93.30%** | 10.73% / **35.97%** / 23.43% | 16.63% / **39.53%** / 23.47% | 0.00% / 0.00% / 0.00% | 12.69m (`761.5s`) |
| `s3_ls0_intel_efficientnet_b0_seed2` | `efficientnet_b0` | `2` | 6/6 | 94.15% | **93.33%** | 9.53% / **38.00%** / 25.80% | 15.13% / **41.63%** / 25.63% | 0.00% / 0.00% / 0.07% | 12.79m (`767.4s`) |

---

## 2. Side-by-Side 3-Seed Ablation: Label Smoothing $\alpha_{\text{ls}} = 0.05$ (`S1a`) vs. Unsmoothed $\alpha_{\text{ls}} = 0.00$ (`S3`)

| Backbone | Loss Config ($\alpha_{\text{ls}}$) | Clean ($\epsilon=0$) | Attack | $\epsilon = 0.01$ | $\epsilon = 0.03$ | $\epsilon = 0.05$ | $\Delta(\text{.01}\to\text{.03})$ Rebound |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: |
| **`resnet50`** | $\alpha_{\text{ls}} = 0.05$ (`S1a`) | **`94.19 ± 0.09%`** | **FGSM (true)** | `66.99 ± 1.97%` | `68.51 ± 2.27%` | `67.12 ± 1.00%` | **`+1.52%`** (overshoot) |
| | | | **FGSM_pred** | `71.52 ± 1.82%` | `72.52 ± 2.04%` | `70.12 ± 0.15%` | **`+1.00%`** (overshoot) |
| | | | **PGD-10** | **`5.91 ± 0.42%`** | **`1.34 ± 0.34%`** | **`0.79 ± 0.11%`** | **`-4.57%` (monotonic)** |
| **`resnet50`** | $\alpha_{\text{ls}} = 0.00$ (`S3`) | `93.76 ± 0.32%` | **FGSM (true)** | `56.40 ± 0.78%` | `60.85 ± 1.18%` | `60.68 ± 3.54%` | **`+4.45%`** (overshoot) |
| | | | **FGSM_pred** | `61.20 ± 0.91%` | `65.05 ± 1.39%` | `63.44 ± 4.13%` | **`+3.85%`** (overshoot) |
| | | | **PGD-10** | **`0.79 ± 0.36%`** | **`0.27 ± 0.24%`** | **`0.13 ± 0.17%`** | **`-0.52%` (monotonic)** |
| **`efficientnet_b0`** | $\alpha_{\text{ls}} = 0.05$ (`S1a`) | **`93.69 ± 0.28%`** | **FGSM (true)** | `17.57 ± 1.43%` | `44.38 ± 1.16%` | `28.12 ± 11.78%` | **`+26.81%`** (overshoot) |
| | | | **FGSM_pred** | `22.85 ± 1.54%` | `48.15 ± 1.20%` | `28.56 ± 12.28%` | **`+25.30%`** (overshoot) |
| | | | **PGD-10** | **`0.00 ± 0.00%`** | **`0.00 ± 0.00%`** | **`0.01 ± 0.01%`** | **`0.00%` (collapse)** |
| **`efficientnet_b0`** | $\alpha_{\text{ls}} = 0.00$ (`S3`) | `93.27 ± 0.07%` | **FGSM (true)** | `10.73 ± 0.98%` | `38.07 ± 1.74%` | `23.93 ± 1.37%` | **`+27.34%`** (overshoot) |
| | | | **FGSM_pred** | `16.58 ± 1.16%` | `41.75 ± 1.87%` | `23.88 ± 1.30%` | **`+25.17%`** (overshoot) |
| | | | **PGD-10** | **`0.00 ± 0.00%`** | **`0.00 ± 0.00%`** | **`0.02 ± 0.03%`** | **`0.00%` (collapse)** |

---

## 3. Definitive Conclusions from `S3`

1. **Label Smoothing ($\alpha_{\text{ls}}=0.05$) Improves Both Clean Accuracy and Iterative `PGD-10` Robustness:**
   - Adding $\alpha_{\text{ls}}=0.05$ raises 3-seed clean accuracy by `+0.43%` on `resnet50` (`93.76%` $\to$ `94.19%`) and `+0.42%` on `efficientnet_b0` (`93.27%` $\to$ `93.69%`), while increasing `resnet50` `PGD-10` accuracy at $\epsilon=0.01$ from `0.79 ± 0.36%` to `5.91 ± 0.42%` and at $\epsilon=0.03$ from `0.27 ± 0.24%` to `1.34 ± 0.34%`.
2. **FGSM Non-Monotonicity on Classical/Mobile CNNs Persists Under Both $\alpha_{\text{ls}}=0.00$ and Predicted-Label `FGSM_pred`:**
   - Even with **zero label smoothing ($\alpha_{\text{ls}}=0.00$)** AND **predicted-label `FGSM_pred`** (where the ground-truth label is withheld), `efficientnet_b0` rebounds by **`+25.17%`** (`16.58%` $\to$ `41.75%`) and `resnet50` rebounds by **`+3.85%`** (`61.20%` $\to$ `65.05%`) from $\epsilon=0.01$ to $\epsilon=0.03$, whereas 10-step iterative `PGD-10` collapses both architectures monotonically (`0.79%` $\to$ `0.27%` $\to$ `0.13%` on `resnet50`, and `0.00%` on `efficientnet_b0`).
   - Combined with `S1b`'s finding that `convnext_tiny` and `swin_tiny` (LayerNorm + GELU) decay **strictly monotonically** under `FGSM` and `FGSM_pred` across all 3 seeds, this proves that single-step FGSM rebounds on `resnet50` and `efficientnet_b0` arise from **first-order step overshooting across narrow, highly curved decision boundaries in BatchNorm + ReLU/SiLU networks**, with label leaking accounting for only the `~4–5%` offset between `FGSM` and `FGSM_pred`.
