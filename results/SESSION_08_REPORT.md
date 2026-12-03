# Session S8 Report: Complete `SUN397-100` Large-Scale Generalization Benchmark (`SESSION_08_REPORT.md`)

**Session ID:** `S8` (100% Completed — all **36/36 units**: 18 clean 3-seed training/robustness units + 6 expanded $N=500$ XAI units + 12 3-seed `PGD-AT` vs. `SAC-PGD-AT` units)  
**Date:** 2026-12-03  
**Execution Environment:** Kaggle (`Tesla T4` x2 with `DataParallel`, `batch_size=64`, `/tmp` uint8 tensor cache, PyTorch `2.11.0+cu130`, timm `1.0.30`, open_clip `4.2.2`, git commit `3e5cdbf`)  
**Dataset:** Canonical 100-class `SUN397-100` (`4,250` train / `750` val / `5,000` test images, fixed class selection seed `42`). All evaluations run in strict **FP32**.

---

## 1. 3-Seed Clean & Strict FP32 Adversarial Benchmark on `SUN397-100` (All 6 Architectures, `N=5,000` Clean / `N=1,000` Robust)

| Rank | Architecture | Clean Acc (% Mean ± Std) | Macro-F1 (% Mean ± Std) | FGSM (`.03`) | PGD-10 (`.01`) | PGD-10 (`.03`) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **1** | **`clip_linear`** | **`85.65 ± 0.08%`** | **`85.38 ± 0.08%`** | `16.03 ± 0.33%` | `0.00 ± 0.00%` | `0.00 ± 0.00%` |
| **2** | **`convnext_tiny`** | **`84.47 ± 0.76%`** | **`84.38 ± 0.76%`** | `12.70 ± 1.79%` | `0.63 ± 0.26%` | `0.00 ± 0.00%` |
| **3** | **`clip_zeroshot`** | `82.16 ± 0.00%` | `81.36 ± 0.00%` | `14.90 ± 0.00%` | `0.00 ± 0.00%` | `0.00 ± 0.00%` |
| **4** | **`swin_tiny`** | `80.86 ± 0.18%` | `80.72 ± 0.19%` | `9.17 ± 0.25%` | `0.27 ± 0.12%` | `0.00 ± 0.00%` |
| **5** | **`efficientnet_b0`** | `71.65 ± 0.90%` | `71.47 ± 0.96%` | `5.60 ± 0.08%` | `0.03 ± 0.05%` | `0.00 ± 0.00%` |
| **6** | **`resnet50`** | `67.35 ± 1.01%` | `66.05 ± 1.25%` | **`18.73 ± 0.48%`** | **`1.13 ± 0.24%`** | **`0.13 ± 0.09%`** |

---

## 2. Expanded $N=500$ Strict FP32 XAI Faithfulness on `SUN397-100` ($S=20$ Steps, $\Delta\text{AUC}$ $\uparrow$)

| Architecture | **VG-LayerCAM (Ours)** | Grad-CAM | Grad-CAM++ | LayerCAM | HiResCAM | Random | Best Method |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`swin_tiny`** | **`+0.2610`** (`0.5712 / 0.3102`) | `+0.1170` | `+0.0184` | `+0.1859` | `+0.1888` | `+0.0020` | **VG-LayerCAM (Ours)** |
| **`convnext_tiny`** | `+0.3739` (`0.6039 /` **`0.2301`**) | **`+0.3914`** | `+0.1154` | `+0.2152` | **`+0.3914`** | `+0.0003` | Grad-CAM / HiResCAM *(VG-LCAM lowest Del)* |
| **`efficientnet_b0`** | `+0.2042` (`0.3646 / 0.1604`) | `+0.2319` | `+0.2009` | `+0.2026` | **`+0.2436`** | `+0.0054` | HiResCAM |
| **`resnet50`** | `+0.1413` (`0.2322 / 0.0908`) | **`+0.1513`** | `+0.1409` | `+0.1403` | **`+0.1513`** | `-0.0012` | Grad-CAM / HiResCAM |
| **`clip_linear`** | `-0.0670` (`0.3559 / 0.4229`) | **`+0.1586`** | `+0.0347` | `-0.0637` | `-0.0771` | `+0.0019` | Grad-CAM |
| **`clip_zeroshot`** | `-0.0608` (`0.3520 / 0.4127`) | **`+0.1494`** | `+0.0439` | `-0.0608` | `-0.0723` | `+0.0013` | Grad-CAM |

---

## 3. 3-Seed `PGD-AT` ($\beta=0.0$) vs. `SAC-PGD-AT` ($\beta=0.1$) on 100-Class `SUN397-100` (Zero Missing Cells!)

| Backbone | Defense ($\beta$) | Clean Acc ($N=5000$) | Macro-F1 | FGSM (`.03`) | PGD-10 (`.01`) | PGD-10 (`.03`) | VG-CAM Cosine $\uparrow$ | Spearman $\rho$ $\uparrow$ | Top-20% IoU $\uparrow$ | VG-CAM $\Delta\text{AUC}$ $\uparrow$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ConvNeXt-Tiny`** | `PGD-AT` ($\beta=0.0$) | **`78.05 ± 3.78%`** | **`77.93 ± 3.89%`** | **`41.07 ± 11.47%`** | **`32.87 ± 15.32%`** | **`12.03 ± 6.04%`** | **`0.9384 ± 0.0253`** | **`0.8581 ± 0.0629`** | **`0.6292 ± 0.0910`** | **`+0.3394 ± 0.0379`** |
| **`ConvNeXt-Tiny`** | `SAC-PGD-AT` ($\beta=0.1$) | `77.99 ± 4.23%` | `77.86 ± 4.30%` | `39.70 ± 10.98%` | `31.13 ± 15.80%` | `7.17 ± 6.52%` | `0.9253 ± 0.0322` | `0.8386 ± 0.0716` | `0.5906 ± 0.0933` | `+0.3254 ± 0.0328` |
| **`Swin-Tiny`** | `PGD-AT` ($\beta=0.0$) | `79.47 ± 0.18%` | `79.31 ± 0.19%` | **`37.63 ± 3.27%`** | **`6.20 ± 0.36%`** | **`1.07 ± 0.05%`** | **`0.7265 ± 0.0156`** | **`0.4436 ± 0.0071`** | **`0.2997 ± 0.0088`** | `+0.2888 ± 0.0027` |
| **`Swin-Tiny`** | `SAC-PGD-AT` ($\beta=0.1$) | **`79.68 ± 0.28%`** | **`79.47 ± 0.24%`** | `33.20 ± 5.58%` | `5.00 ± 1.41%` | `0.73 ± 0.17%` | `0.7247 ± 0.0198` | `0.4375 ± 0.0248` | `0.2846 ± 0.0120` | **`+0.2947 ± 0.0070`** |

**Honest Scope Boundary (Hard Rule 2):** On fine-grained 100-class `SUN397-100` (`42.5` train images/class, 3-epoch 2-step PGD budget), `SAC-PGD-AT` ($\beta=0.1$) slightly improves `Swin-Tiny` clean accuracy (`79.68%` vs. `79.47%`) and faithfulness (`+0.2947` vs. `+0.2888`), but does **not** beat standard `PGD-AT` ($\beta=0.0$) on `PGD-10` accuracy across 100 classes—demonstrating that in low-sample-per-class 100-way regimes, a fixed $\beta=0.1$ spatial penalty competes with adversarial cross-entropy capacity. This contrast between 6-class Intel (~2,000 images/class, where `SAC-PGD-AT` yields strong gains) and 100-class `SUN397-100` (42.5 images/class) will be discussed transparently in the manuscript.
