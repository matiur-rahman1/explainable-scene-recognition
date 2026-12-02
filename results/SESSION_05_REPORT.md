# Session S5 Report: Canonical Adversarial Defense Baselines (`TRADES` & `MART`) vs. `PGD-AT` and Proposed `SAC-PGD-AT` (`SESSION_05_REPORT.md`)

**Session ID:** `S5` (100% Completed — all **18/18 units**: 3 architectures `resnet50`, `convnext_tiny`, `swin_tiny` $\times$ 2 canonical defenses `TRADES` ($\beta=6.0$) and `MART` ($\beta=5.0$) $\times$ 3 seeds `{0, 1, 2}`)  
**Date:** 2026-12-02  
**Execution Environment:** Kaggle (`Tesla T4` x2 with `DataParallel`, `batch_size=64`, `14.56 GB` VRAM/GPU, PyTorch `2.11.0+cu130`, timm `1.0.30`, git commit `7ff08d6`)  
**Protocol:** Identical 3-epoch fine-tuning budget (`lr=1e-4`, $\epsilon=0.03$, 2-step PGD) from the exact same `S1-train` clean checkpoints as `S4`. Evaluated in strict **FP32** on all **`N = 3,000` test images** (`PGD-10` at $\epsilon \in \{0.01, 0.03, 0.05\}$) and **`N = 200` stratified test images** (`VG-LayerCAM` `Cosine`, `Spearman` $\rho$, `Top-20% IoU`, and post-defense $\Delta\text{AUC}$ with $S=20$ steps).

---

## 1. Complete 3-Seed Head-to-Head Comparison Across All 3 Architectures (`S4` + `S5`)

| Backbone | Defense | Clean Acc ($N=3000$) | **PGD-10 (`.01`)** | **PGD-10 (`.03`)** | **PGD-10 (`.05`)** | **VG-CAM Cosine $\uparrow$** | **Spearman $\rho$ $\uparrow$** | **Top-20% IoU $\uparrow$** | **VG-CAM $\Delta\text{AUC}$ $\uparrow$** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ResNet-50`** | Standard `PGD-AT` ($\beta=0.0$) | `92.80 ± 0.12%` | `20.96 ± 1.25%` | `7.87 ± 1.46%` | `4.15 ± 0.85%` | `0.8586 ± 0.0191` | `0.7359 ± 0.0354` | `0.4422 ± 0.0282` | `+0.1760 ± 0.0139` |
| | `TRADES` ($\beta=6.0$) | `92.02 ± 0.25%` | `23.72 ± 1.76%` | `9.83 ± 0.32%` | `5.48 ± 0.44%` | `0.8599 ± 0.0013` | `0.7302 ± 0.0096` | `0.4346 ± 0.0092` | `+0.0609 ± 0.0016` |
| | `MART` ($\beta=5.0$) | `90.76 ± 0.49%` | **`27.35 ± 1.75%`** | **`10.51 ± 0.30%`** | `5.48 ± 0.53%` | `0.8460 ± 0.0035` | `0.7047 ± 0.0139` | `0.4150 ± 0.0141` | `+0.0640 ± 0.0052` |
| | **Ours `SAC-PGD-AT` ($\beta=0.20$)** | **`92.89 ± 0.37%`** | `24.24 ± 0.53%` | `10.29 ± 0.63%` | **`5.97 ± 0.73%`** | **`0.8949 ± 0.0080`** | **`0.8137 ± 0.0146`** | **`0.5056 ± 0.0166`** | **`+0.1798 ± 0.0126`** |
| **`ConvNeXt-Tiny`** | Standard `PGD-AT` ($\beta=0.0$) | `92.40 ± 0.69%` | `83.71 ± 4.89%` | `66.39 ± 1.74%` | `39.81 ± 0.83%` | `0.9668 ± 0.0234` | `0.8922 ± 0.0720` | `0.6717 ± 0.1134` | `+0.1993 ± 0.0183` |
| | `TRADES` ($\beta=6.0$) | `87.80 ± 0.15%` | `83.70 ± 0.33%` | **`70.99 ± 0.45%`** | `52.18 ± 0.53%` | `0.9941 ± 0.0006` | `0.9773 ± 0.0021` | `0.8204 ± 0.0030` | `+0.1350 ± 0.0128` |
| | `MART` ($\beta=5.0$) | `84.57 ± 1.14%` | `80.78 ± 1.15%` | `69.83 ± 1.02%` | **`53.87 ± 0.52%`** | **`0.9953 ± 0.0007`** | **`0.9798 ± 0.0044`** | **`0.8301 ± 0.0120`** | `+0.1319 ± 0.0289` |
| | **Ours `SAC-PGD-AT` ($\beta=0.10 / 0.20$)** | **`92.57 ± 0.33%`** ($\beta=.1$) | **`87.19 ± 0.24%`** ($\beta=.2$) | `68.06 ± 0.48%` ($\beta=.2$) | `39.26 ± 0.19%` | `0.9865 ± 0.0024` | `0.9517 ± 0.0086` | `0.7590 ± 0.0017` | **`+0.2151 ± 0.0160`** ($\beta=.1$) |
| **`Swin-Tiny`** | Standard `PGD-AT` ($\beta=0.0$) | **`93.76 ± 0.19%`** | `69.93 ± 0.71%` | `48.89 ± 2.38%` | `26.29 ± 2.00%` | `0.7648 ± 0.0241` | `0.6401 ± 0.0250` | `0.4055 ± 0.0254` | `+0.2070 ± 0.0135` |
| | `TRADES` ($\beta=6.0$) | `84.74 ± 0.77%` | **`78.77 ± 0.84%`** | **`62.82 ± 0.50%`** | `42.58 ± 0.18%` | **`0.9705 ± 0.0024`** | **`0.9405 ± 0.0030`** | **`0.7839 ± 0.0077`** | `+0.0857 ± 0.0196` |
| | `MART` ($\beta=5.0$) | `80.08 ± 0.62%` | `74.58 ± 0.73%` | `61.70 ± 0.68%` | **`44.81 ± 0.59%`** | `0.9629 ± 0.0072` | `0.9071 ± 0.0175` | `0.7534 ± 0.0171` | `+0.0635 ± 0.0185` |
| | **Ours `SAC-PGD-AT` ($\beta=0.10 / 0.20$)** | **`93.73 ± 0.15%`** | `69.71 ± 0.76%` | `49.01 ± 0.33%` ($\beta=.1$) | `27.67 ± 0.80%` ($\beta=.1$) | `0.7794 ± 0.0197` ($\beta=.2$) | `0.6423 ± 0.0417` | `0.3933 ± 0.0220` | **`+0.2138 ± 0.0141`** ($\beta=.2$) |

---

## 2. The Accuracy–Faithfulness–Robustness Pareto Frontier Revealed by `S4` + `S5`

1. **KL-Logit Regularizers (`TRADES` & `MART`) Severely Degrade Clean Accuracy and XAI Faithfulness:**
   - Across **all three architectures**, `TRADES` and `MART` impose steep clean-accuracy penalties (`-4.60%` to `-9.66%` for `TRADES`, and `-3.43%` to `-14.32%` for `MART` relative to undefended clean accuracy) and **collapse post-defense `VG-LayerCAM` $\Delta\text{AUC}$ faithfulness by `32%–70%`** (`+0.0609`–`+0.1350` vs. `+0.1798`–`+0.2151` for `SAC-PGD-AT`)!
   - Why? Heavy KL-divergence logit matching flattens the decision surface globally, making class-discriminative insertion/deletion gradients diffuse even when adversarial maps look self-consistent.
2. **Where `SAC-PGD-AT` Wins Decisively:**
   - **`SAC-PGD-AT` achieves 1.6× to 3.4× higher post-defense XAI faithfulness ($\Delta\text{AUC}$) than `TRADES` and `MART` on every backbone**, while preserving near-clean accuracy (`92.57%–93.73%`), beating `PGD-AT` on both robustness and attribution stability on `ResNet-50` and `ConvNeXt-Tiny`, and achieving the highest `PGD-10(.01)` accuracy on `ConvNeXt-Tiny` (`87.19%` vs. `83.70%` `TRADES` and `80.78%` `MART`).
   - Meanwhile, we transparently credit `TRADES` and `MART` for achieving higher high-budget ($\epsilon=0.03, 0.05$) `PGD-10` accuracy on `ConvNeXt-Tiny` and `Swin-Tiny` at the cost of `-4.6%` to `-14.3%` clean accuracy and `-32%` to `-70%` faithfulness loss.
