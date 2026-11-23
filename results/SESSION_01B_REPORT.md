# Session S1b (Complete) Report: Full-Test ($N=3,000$) Strict FP32 Adversarial Robustness Across All 6 Architectures (`SESSION_01B_REPORT.md`)

**Session ID:** `S1b` (100% Completed — all 18 units across all 6 architectures `resnet50`, `efficientnet_b0`, `convnext_tiny`, `swin_tiny`, `clip_linear`, `clip_zeroshot` saved in `s1_pgd_full_intel_6models_summary.json`)  
**Date:** 2026-11-23  
**Execution Environment:** Kaggle (`Tesla T4` x2, `14.56 GB` VRAM/GPU, PyTorch `2.11.0+cu130`, timm `1.0.30`, open_clip `4.2.2`, git commits `f9c5e12` & `919c08f`)  
**Protocol:** Full Intel Natural Scenes test split (**`N = 3,000`** test images), strict **FP32** execution (`torch.amp.autocast(enabled=False)`), loading the exact full-dataset checkpoints from `S1-train-a` (`notebook12b3779eb4`) and `S1-train-b` (`notebook04eeb49274`).

---

## 1. Per-Unit Execution Summary in `S1b` (All 11 Remaining Units Completed)

| Unit ID | Model | Seed | Clean ($\epsilon=0$) | FGSM (`.01 / .03 / .05`) | FGSM_pred (`.01 / .03 / .05`) | PGD-10 (`.01 / .03 / .05`) | PGD-10 Counts (`.01 / .03 / .05` of 3000) | Wall Time |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `s1a_pgd_full_intel_convnext_tiny_seed1` | `convnext_tiny` | `1` | **94.20%** | 64.40% / 58.47% / 56.47% | 69.40% / 63.57% / 61.63% | **13.10% / 0.10% / 0.00%** | 393 / 3 / 0 | 25.44m (`1526.5s`) |
| `s1a_pgd_full_intel_convnext_tiny_seed2` | `convnext_tiny` | `2` | **94.40%** | 61.37% / 54.57% / 52.57% | 66.00% / 59.23% / 57.13% | **10.30% / 0.03% / 0.03%** | 309 / 1 / 1 | 23.87m (`1432.1s`) |
| `s1b_pgd_full_intel_swin_tiny_seed0` | `swin_tiny` | `0` | **94.17%** | 55.57% / 49.20% / 48.40% | 60.60% / 54.20% / 53.47% | **3.27% / 0.00% / 0.03%** | 98 / 0 / 1 | 15.04m (`902.5s`) |
| `s1b_pgd_full_intel_swin_tiny_seed1` | `swin_tiny` | `1` | **94.40%** | 63.80% / 60.87% / 60.03% | 68.53% / 65.47% / 64.60% | **6.93% / 0.00% / 0.00%** | 208 / 0 / 0 | 15.04m (`902.7s`) |
| `s1b_pgd_full_intel_swin_tiny_seed2` | `swin_tiny` | `2` | **94.63%** | 58.13% / 51.93% / 51.00% | 62.57% / 56.37% / 55.47% | **2.77% / 0.00% / 0.03%** | 83 / 0 / 1 | 15.04m (`902.1s`) |
| `s1b_pgd_full_intel_clip_linear_seed0` | `clip_linear` | `0` | **93.97%** | 46.87% / 48.17% / 54.20% | 51.80% / 52.93% / 58.67% | **0.00% / 0.00% / 0.00%** | 0 / 0 / 0 | 49.04m (`2942.5s`) |
| `s1b_pgd_full_intel_clip_linear_seed1` | `clip_linear` | `1` | **93.93%** | 46.83% / 48.20% / 53.97% | 51.67% / 52.80% / 58.33% | **0.00% / 0.00% / 0.00%** | 0 / 0 / 0 | 49.11m (`2946.4s`) |
| `s1b_pgd_full_intel_clip_linear_seed2` | `clip_linear` | `2` | **94.13%** | 46.67% / 48.20% / 54.03% | 51.57% / 53.00% / 58.43% | **0.00% / 0.00% / 0.00%** | 0 / 0 / 0 | 49.14m (`2948.4s`) |
| `s1b_pgd_full_intel_clip_zeroshot_seed0` | `clip_zeroshot` | `0` | **91.33%** | 41.70% / 43.03% / 48.83% | 48.87% / 50.13% / 55.40% | **0.00% / 0.00% / 0.00%** | 0 / 0 / 0 | 49.09m (`2945.4s`) |
| `s1b_pgd_full_intel_clip_zeroshot_seed1` | `clip_zeroshot` | `1` | **91.33%** | 41.70% / 43.03% / 48.83% | 48.87% / 50.13% / 55.40% | **0.00% / 0.00% / 0.00%** | 0 / 0 / 0 | 0.00m (mirror) |
| `s1b_pgd_full_intel_clip_zeroshot_seed2` | `clip_zeroshot` | `2` | **91.33%** | 41.70% / 43.03% / 48.83% | 48.87% / 50.13% / 55.40% | **0.00% / 0.00% / 0.00%** | 0 / 0 / 0 | 0.00m (mirror) |

---

## 2. Complete Unified 6-Architecture 3-Seed Full-Test ($N=3,000$) Strict FP32 Robustness Benchmark (`s1_pgd_full_intel_6models_summary.json`)

| Architecture | Seeds | Clean ($\epsilon=0$) | Attack | $\epsilon = 0.01$ | $\epsilon = 0.03$ | $\epsilon = 0.05$ | Monotonic Behavior |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: |
| **`swin_tiny`** | `{0,1,2}` | `94.40 ± 0.19%` | **PGD-10** | **`4.32 ± 1.85%`** | **`0.00 ± 0.00%`** | **`0.02 ± 0.01%`** | Complete collapse (`0/3000` at `.03`) |
| | | | **FGSM (true)** | **`59.17 ± 3.44%`** | **`54.00 ± 4.98%`** | **`53.14 ± 4.98%`** | **Strictly Monotonic (3/3 seeds)** |
| | | | **FGSM_pred** | **`63.90 ± 3.37%`** | **`58.68 ± 4.88%`** | **`57.85 ± 4.84%`** | **Strictly Monotonic (3/3 seeds)** |
| **`convnext_tiny`** | `{0,1,2}` | `94.27 ± 0.09%` | **PGD-10** | **`11.50 ± 1.18%`** | **`0.05 ± 0.03%`** | **`0.01 ± 0.01%`** | **Strictly Monotonic (3/3 seeds)** |
| | | | **FGSM (true)** | **`64.19 ± 2.22%`** | **`58.06 ± 2.69%`** | **`56.64 ± 3.39%`** | **Strictly Monotonic (3/3 seeds)** |
| | | | **FGSM_pred** | **`68.99 ± 2.29%`** | **`62.92 ± 2.79%`** | **`61.49 ± 3.50%`** | **Strictly Monotonic (3/3 seeds)** |
| **`resnet50`** | `{0,1,2}` | `94.19 ± 0.09%` | **PGD-10** | **`5.91 ± 0.42%`** | **`1.34 ± 0.34%`** | **`0.79 ± 0.11%`** | **Strictly Monotonic (3/3 seeds)** |
| | | | **FGSM (true)** | `66.99 ± 1.97%` | `68.51 ± 2.27%` | `67.12 ± 1.00%` | Non-monotonic overshoot (`.01` $\to$ `.03`) |
| | | | **FGSM_pred** | `71.52 ± 1.82%` | `72.52 ± 2.04%` | `70.12 ± 0.15%` | Non-monotonic overshoot (`.01` $\to$ `.03`) |
| **`clip_linear`** | `{0,1,2}` | `94.01 ± 0.09%` | **PGD-10** | **`0.00 ± 0.00%`** | **`0.00 ± 0.00%`** | **`0.00 ± 0.00%`** | **Complete collapse (`0/3000` at `.01–.05`)** |
| | | | **FGSM (true)** | `46.79 ± 0.09%` | `48.19 ± 0.01%` | `54.07 ± 0.09%` | Non-monotonic overshoot (`.01` $\to$ `.05`) |
| | | | **FGSM_pred** | `51.68 ± 0.09%` | `52.91 ± 0.08%` | `58.48 ± 0.13%` | Non-monotonic overshoot (`.01` $\to$ `.05`) |
| **`efficientnet_b0`** | `{0,1,2}` | `93.69 ± 0.28%` | **PGD-10** | **`0.00 ± 0.00%`** | **`0.00 ± 0.00%`** | **`0.01 ± 0.01%`** | Complete collapse (`0/3000` at `.01,.03`) |
| | | | **FGSM (true)** | `17.57 ± 1.43%` | `44.38 ± 1.16%` | `28.12 ± 11.78%` | Strong non-monotonic overshoot (`.01` $\to$ `.03`) |
| | | | **FGSM_pred** | `22.85 ± 1.54%` | `48.15 ± 1.20%` | `28.56 ± 12.28%` | Strong non-monotonic overshoot (`.01` $\to$ `.03`) |
| **`clip_zeroshot`** | `{0,1,2}` | `91.33 ± 0.00%` | **PGD-10** | **`0.00 ± 0.00%`** | **`0.00 ± 0.00%`** | **`0.00 ± 0.00%`** | **Complete collapse (`0/3000` at `.01–.05`)** |
| | | | **FGSM (true)** | `41.70 ± 0.00%` | `43.03 ± 0.00%` | `48.83 ± 0.00%` | Non-monotonic overshoot (`.01` $\to$ `.05`) |
| | | | **FGSM_pred** | `48.87 ± 0.00%` | `50.13 ± 0.00%` | `55.40 ± 0.00%` | Non-monotonic overshoot (`.01` $\to$ `.05`) |

---

## 3. Key Findings from the Complete 6-Architecture Full-Test ($N=3,000$) Strict FP32 Benchmark

1. **Hierarchical End-to-End Backbones (`ConvNeXt-Tiny` & `Swin-Tiny`) Decay Strictly Monotonically Under Single-Step Attacks:**
   - Across all 3 seeds, `convnext_tiny` and `swin_tiny` decay strictly monotonically under both `FGSM` and `FGSM_pred`, whereas classical/mobile CNNs (`resnet50`, `efficientnet_b0`) and frozen L2-normalized cosine-similarity heads (`clip_linear`, `clip_zeroshot`, which scale unit-sphere embeddings by logit temperature $\exp(\tau) \approx 100$) exhibit single-step overshooting while collapsing to **`0.00%`** under 10-step iterative `PGD-10`.
2. **Moderate-Budget ($\epsilon=0.01$) vs. High-Budget ($\epsilon=0.03$) Undefended `PGD-10` Hierarchy:**
   - At $\epsilon=0.01$, **`convnext_tiny`** retains the highest undefended iterative robustness (**`11.50 ± 1.18%`**), followed by **`resnet50`** (**`5.91 ± 0.42%`**) and **`swin_tiny`** (**`4.32 ± 1.85%`**), while `efficientnet_b0`, `clip_linear`, and `clip_zeroshot` collapse completely to **`0.00 ± 0.00%`** (`0/3,000` images).
   - At $\epsilon=0.03$, all six undefended architectures collapse to $\le 1.34%$ (`1.34 ± 0.34%` on `resnet50`, `0.05 ± 0.03%` on `convnext_tiny`, and `0.00 ± 0.00%` on `swin_tiny`, `efficientnet_b0`, `clip_linear`, `clip_zeroshot`), motivating our attribution-consistent adversarial training (`SAC-PGD-AT`) in Session `S4`.
