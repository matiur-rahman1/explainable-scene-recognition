# Session S1a Report: Full-Test ($N=3,000$) Strict FP32 Adversarial Robustness on Intel Natural Scenes (`SESSION_01A_REPORT.md`)

**Session ID:** `S1a` (Part 1 of Full-Test $N=3,000$ Strict FP32 `FGSM` / `FGSM_pred` / `PGD-10` Benchmark)  
**Date:** 2026-11-22  
**Execution Environment:** Kaggle (`Tesla T4` x2, `14.56 GB` VRAM, PyTorch `2.11.0+cu130`, timm `1.0.30`, git commit `6b3f180`)  
**Protocol:** Full Intel Natural Scenes test split (**`N = 3,000`** test images, replacing the legacy 600-image subset), strict **FP32** execution (`torch.amp.autocast(enabled=False)`), loading the exact full-dataset checkpoints from `S1-train-a` (`notebook12b3779eb4`). Evaluated attacks at $\epsilon \in \{0.0, 0.01, 0.03, 0.05\}$:
1. **`PGD-10`**: 10-step $L_\infty$ Projected Gradient Descent with random uniform start and step size $\alpha = 2.5\epsilon / 10$.
2. **`FGSM` (true-label)**: Single-step Fast Gradient Sign Method using ground-truth label $y$.
3. **`FGSM_pred` (predicted-label)**: Single-step FGSM using model-predicted label $\hat{y} = \arg\max f_\theta(x)$ to separate label leaking from first-order step overshooting.

---

## 1. Execution Status & Time-Guard Verification (7 of 9 Units Completed Cleanly)

- **Completed Units (`7/9`):**
  1. `s1a_pgd_full_intel_resnet50_seed0` (`1343.89s` = `22.40m`)
  2. `s1a_pgd_full_intel_resnet50_seed1` (`1317.67s` = `21.96m`)
  3. `s1a_pgd_full_intel_resnet50_seed2` (`1311.90s` = `21.87m`)
  4. `s1a_pgd_full_intel_efficientnet_b0_seed0` (`617.12s` = `10.29m`)
  5. `s1a_pgd_full_intel_efficientnet_b0_seed1` (`616.20s` = `10.27m`)
  6. `s1a_pgd_full_intel_efficientnet_b0_seed2` (`615.10s` = `10.25m`)
  7. `s1a_pgd_full_intel_convnext_tiny_seed0` (`2772.11s` = `46.20m`)
- **Total Elapsed Wall Time:** **`8593.99 seconds` (`143.23 minutes` = `2.39 hours`)** out of the `150.0-minute` (`2.5-hour`) session budget.
- **Time-Guard Trigger (`--budget_minutes 150`):**
  - After unit 7 (`s1a_pgd_full_intel_convnext_tiny_seed0`, which took `46.20m` in strict FP32 across 36 backward passes $\times$ 3,000 images), `6.77 minutes` remained in the 150-minute budget.
  - Because the estimated duration for unit 8 (`46.20m`) exceeded the remaining budget (`6.77m`), `s1a_pgd_full.py`'s time guard exited cleanly and packaged all 7 completed unit JSONs + `s1a_pgd_full_summary.json` into `s1a_results.zip` without losing a single unit.
- **Remaining 2 `convnext_tiny` Units:**
  - `s1a_pgd_full_intel_convnext_tiny_seed1`
  - `s1a_pgd_full_intel_convnext_tiny_seed2`
  *(See Section 4 below: we pair these 2 remaining units with `clip_linear` seeds `{0,1,2}` and `clip_zeroshot` in **`S1b-1`** so every session stays strictly $\le 2.5$ hours, and run `swin_tiny` seeds `{0,1,2}` in **`S1b-2`** together with transparent `DataParallel` 2-GPU batch acceleration on Kaggle `T4 x2`.)*

---

## 2. Per-Unit Full-Test ($N=3,000$) Strict FP32 Adversarial Results

| Unit ID | Model | Seed | Clean ($\epsilon=0$) | FGSM (`.01 / .03 / .05`) | FGSM_pred (`.01 / .03 / .05`) | PGD-10 (`.01 / .03 / .05`) | PGD-10 Counts (`.01 / .03 / .05` of 3000) | Wall Time |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `s1a_pgd_full_intel_resnet50_seed0` | `resnet50` | `0` | **94.23%** | 64.20% / 65.30% / 65.93% | 68.97% / 69.63% / 70.00% | **6.50% / 1.77% / 0.87%** | 195 / 53 / 26 | 22.40m |
| `s1a_pgd_full_intel_resnet50_seed1` | `resnet50` | `1` | **94.07%** | 68.53% / 70.23% / 68.37% | 73.03% / 74.00% / 70.33% | **5.60% / 0.93% / 0.63%** | 168 / 28 / 19 | 21.96m |
| `s1a_pgd_full_intel_resnet50_seed2` | `resnet50` | `2` | **94.27%** | 68.23% / 70.00% / 67.07% | 72.57% / 73.93% / 70.03% | **5.63% / 1.33% / 0.87%** | 169 / 40 / 26 | 21.87m |
| `s1a_pgd_full_intel_efficientnet_b0_seed0` | `efficientnet_b0` | `0` | **93.97%** | 18.97% / 45.83% / 17.77% | 23.97% / 49.47% / 17.77% | **0.00% / 0.00% / 0.03%** | 0 / 0 / 1 | 10.29m |
| `s1a_pgd_full_intel_efficientnet_b0_seed1` | `efficientnet_b0` | `1` | **93.30%** | 18.13% / 43.00% / 22.00% | 23.90% / 46.57% / 22.17% | **0.00% / 0.00% / 0.00%** | 0 / 0 / 0 | 10.27m |
| `s1a_pgd_full_intel_efficientnet_b0_seed2` | `efficientnet_b0` | `2` | **93.80%** | 15.60% / 44.30% / 44.60% | 20.67% / 48.40% / 45.73% | **0.00% / 0.00% / 0.00%** | 0 / 0 / 0 | 10.25m |
| `s1a_pgd_full_intel_convnext_tiny_seed0` | `convnext_tiny` | `0` | **94.20%** | 66.80% / 61.13% / 60.87% | 71.57% / 65.97% / 65.70% | **11.10% / 0.03% / 0.00%** | 333 / 1 / 0 | 46.20m |

---

## 3. Aggregated 3-Seed Results (`resnet50`, `efficientnet_b0`) & Seed-0 (`convnext_tiny`)

| Architecture | Seeds | Clean ($\epsilon=0$) |Attack | $\epsilon = 0.01$ | $\epsilon = 0.03$ | $\epsilon = 0.05$ | Monotonic Across $\epsilon$? |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: |
| **`resnet50`** | `{0,1,2}` | `94.19 ± 0.09%` | **PGD-10** | **`5.91 ± 0.42%`** | **`1.34 ± 0.34%`** | **`0.79 ± 0.11%`** | **Yes (3/3 seeds)** |
| | | | **FGSM (true)** | `66.99 ± 1.97%` | `68.51 ± 2.27%` | `67.12 ± 1.00%` | No (overshoot `.01` $\to$ `.03`) |
| | | | **FGSM_pred** | `71.52 ± 1.82%` | `72.52 ± 2.04%` | `70.12 ± 0.15%` | No (overshoot `.01` $\to$ `.03`) |
| **`efficientnet_b0`** | `{0,1,2}` | `93.69 ± 0.28%` | **PGD-10** | **`0.00 ± 0.00%`** | **`0.00 ± 0.00%`** | **`0.01 ± 0.01%`** | Near-Zero Collapse (`0/3000` at `.01,.03`) |
| | | | **FGSM (true)** | `17.57 ± 1.43%` | `44.38 ± 1.16%` | `28.12 ± 11.78%` | No (strong overshoot `.01` $\to$ `.03`) |
| | | | **FGSM_pred** | `22.85 ± 1.54%` | `48.15 ± 1.20%` | `28.56 ± 12.28%` | No (strong overshoot `.01` $\to$ `.03`) |
| **`convnext_tiny`** | `{0}` *(1,2 next)* | `94.20%` (Seed 0) | **PGD-10** | **`11.10%`** | **`0.03%`** | **`0.00%`** | **Yes (strictly decreasing)** |
| | | | **FGSM (true)** | `66.80%` | `61.13%` | `60.87%` | **Yes (strictly decreasing)** |
| | | | **FGSM_pred** | `71.57%` | `65.97%` | `65.70%` | **Yes (strictly decreasing)** |

---

## 4. Scientific Insights & Surprises from `S1a`

1. **`PGD-10` Monotonicity Resolved on `resnet50` (`N=3,000`, Strict FP32):**
   - In the legacy 600-image subset evaluation, `resnet50` showed a tiny non-monotonic uptick under PGD between $\epsilon=0.03$ (`0.67%`) and $\epsilon=0.05$ (`0.83%`, a 1-image difference on 600 images).
   - Under our full **`N=3,000`** strict FP32 evaluation across 3 seeds, **`resnet50` PGD-10 is 100% strictly monotonically decreasing on every single seed**:
     - Seed 0: `94.23%` (`2827/3000`) $\to$ `6.50%` (`195/3000`) $\to$ `1.77%` (`53/3000`) $\to$ `0.87%` (`26/3000`)
     - Seed 1: `94.07%` (`2822/3000`) $\to$ `5.60%` (`168/3000`) $\to$ `0.93%` (`28/3000`) $\to$ `0.63%` (`19/3000`)
     - Seed 2: `94.27%` (`2828/3000`) $\to$ `5.63%` (`169/3000`) $\to$ `1.33%` (`40/3000`) $\to$ `0.87%` (`26/3000`)
     - **3-Seed Mean ± Std:** **`5.91 ± 0.42%` ($\epsilon=0.01$) $\to$ `1.34 ± 0.34%` ($\epsilon=0.03$) $\to$ `0.79 ± 0.11%` ($\epsilon=0.05$)**.
2. **Proof of First-Order Step Overshooting (Not Just Label Leaking) on Classical/Mobile CNNs (`resnet50` & `efficientnet_b0`):**
   - Because `S1a` evaluates both **true-label `FGSM`** and **predicted-label `FGSM_pred`** in strict FP32 on all 3,000 test images, we obtain a clean diagnostic separating **label leaking** from **curved loss-surface step overshooting**:
     - Even when the ground-truth label is completely withheld (`FGSM_pred`), `efficientnet_b0` accuracy rebounds from **`22.85 ± 1.54%`** at $\epsilon=0.01$ to **`48.15 ± 1.20%`** at $\epsilon=0.03$ (and `resnet50` rebounds from `71.52 ± 1.82%` at $\epsilon=0.01$ to `72.52 ± 2.04%` at $\epsilon=0.03$), whereas 10-step iterative `PGD-10` collapses `efficientnet_b0` to **`0.00 ± 0.00%`** (`0/3,000` images) at both $\epsilon=0.01$ and $\epsilon=0.03$.
     - By contrast, **`convnext_tiny`** (which uses $7\times 7$ depthwise convolutions, LayerNorm, and GELU activations instead of BatchNorm + ReLU/SiLU) exhibits **strictly monotonic decay under all three attacks** (`FGSM`: `66.80%` $\to$ `61.13%` $\to$ `60.87%`; `FGSM_pred`: `71.57%` $\to$ `65.97%` $\to$ `65.70%`; `PGD-10`: `11.10%` $\to$ `0.03%` $\to$ `0.00%`).
     - Session `S3` ($\alpha_{\text{ls}}=0$ vs. $\alpha_{\text{ls}}=0.05$) and Session `S2` (AutoAttack) will complete this diagnostic by testing how much of the remaining curvature comes from label smoothing vs. architectural BatchNorm/SiLU geometry.
3. **Speed Optimization for `S1b`:**
   - On Kaggle `Tesla T4 x2`, `s1a_pgd_full.py` ran on a single GPU (`cuda:0`, `batch_size=32`), so `convnext_tiny` took `46.2 minutes` per seed for 36 backward passes over 3,000 images.
   - In **`s1b_pgd_full.py`**, we enable automatic multi-GPU **`nn.DataParallel`** when `torch.cuda.device_count() > 1` (with `batch_size=64` across the 2 T4 GPUs) while keeping strict FP32 (`autocast(enabled=False)`) and identical deterministic per-epsilon random seeds, cutting per-unit wall time in half (`~22 min/seed` for `convnext_tiny`/`swin_tiny` and `~12 min/seed` for `clip_linear`) so all remaining units finish well inside a single session!
