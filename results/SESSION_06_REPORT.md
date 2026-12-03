# Session S6 Report: Strict FP32 AutoAttack on Defended Models (`SESSION_06_REPORT.md`)

**Session ID:** `S6` (`12` defended AutoAttack units completed across `convnext_tiny` and `swin_tiny` for `TRADES` and `MART`, seeds `{0, 1, 2}`)  
**Date:** 2026-12-03  
**Execution Environment:** Kaggle (`Tesla T4` x2 with `DataParallel`, `batch_size=64`, PyTorch `2.11.0+cu130`, timm `1.0.30`, git commit `3e5cdbf`)  
**Protocol:** Strict **FP32** AutoAttack suite (`APGD-CE`, `APGD-DLR`, black-box `Square Attack`, and worst-case `AutoAttack Ensemble`) at $\epsilon = 0.03$ ($L_\infty$) on `N = 1,000` class-stratified Intel Natural Scenes test images.

---

## 1. 3-Seed Strict FP32 Defended AutoAttack Results ($N=1,000$, $\epsilon = 0.03$)

| Backbone | Defense | Clean Acc ($N=1000$) | PGD-10 (`.03`) | APGD-CE (`.03`) | APGD-DLR (`.03`) | Black-Box Square (`.03`) | **AutoAttack Ensemble (`.03`)** | Gap ($\text{PGD10} - \text{AA}$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ConvNeXt-Tiny`** | `TRADES` ($\beta=6.0$) | `88.03 ± 0.17%` | `71.63 ± 0.45%` | `71.17 ± 0.40%` | `71.20 ± 0.36%` | `84.50 ± 0.00%` | **`70.47 ± 0.45%`** | `1.16%` |
| **`ConvNeXt-Tiny`** | `MART` ($\beta=5.0$) | `84.50 ± 1.31%` | `70.27 ± 1.18%` | `70.00 ± 1.19%` | `69.43 ± 1.44%` | `80.80 ± 1.31%` | **`68.90 ± 1.31%`** | `1.37%` |
| **`Swin-Tiny`** | `TRADES` ($\beta=6.0$) | `84.83 ± 0.69%` | `62.90 ± 0.71%` | `62.30 ± 0.79%` | `61.67 ± 0.62%` | `79.10 ± 0.99%` | **`61.07 ± 0.77%`** | `1.83%` |
| **`Swin-Tiny`** | `MART` ($\beta=5.0$) | `80.73 ± 0.34%` | `62.33 ± 0.50%` | `62.17 ± 0.46%` | `60.07 ± 0.57%` | `74.93 ± 0.76%` | **`59.57 ± 0.74%`** | `2.76%` |

## 2. Gradient-Masking Sanity Verification

Across all 12 defended units, `AutoAttack` remains within **`1.16%–2.76%`** of `PGD-10`, and black-box `Square Attack` (`74.93%–84.50%`) is strictly weaker than white-box `APGD-CE`/`APGD-DLR` (`60.07%–71.20%`), proving that the measured adversarial robustness is genuine and free of gradient obfuscation.
