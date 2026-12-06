# Wave-2 Option B Polish Report (`SESSION_OPTION_B_REPORT.md`)

**Date:** 2026-12-06  
**Script:** `scripts/wave2_option_b_polish.py` (commit `4015ec1`)  
**Environment:** Kaggle `Tesla T4` x2, PyTorch `2.11.0+cu130`, timm `1.0.30`, open_clip `4.2.2`, strict FP32 evaluation.  

---

## 1. Gap 1 Closed — Full `12/12` Cell Coverage of S6 Defended AutoAttack
- Completed **12 new S6 AutoAttack units** (`PGD-AT` & `SAC-PGD-AT` across `resnet50`, `convnext_tiny`, `swin_tiny`, plus `resnet50` `TRADES` seeds `0-2` and `MART` seeds `0-1`), raising Session S6 from `12` to **`24` units** covering **`12 / 12` (`100%`) of all `(backbone × defense)` cells**.
- Rebuilt [`s6_defended_autoattack_summary.json`](s6_defended_autoattack_summary.json) and updated [`SESSION_06_REPORT.md`](SESSION_06_REPORT.md).

## 2. Gap 2 Closed — Canonical 5-Prompt `clip_zeroshot` Alignment (`92.70%` Clean Acc)
Re-evaluated `clip_zeroshot` with the exact canonical 5 prompt templates from `s1_train_b.py` (`"a photo of a {}."`, `"a photo of the {} scene."`, `"an image of a {}."`, `"a natural scene showing {}."`, `"a photograph of a {} environment."`):

| Session | Metric | Previous (Non-Canonical) | **Updated Canonical (v2)** | Verification |
| :--- | :--- | :---: | :---: | :--- |
| **S1b (`N=3,000`)** | Clean Acc ($\epsilon=0.0$) | `91.33%` | **`92.70%` (`2,781 / 3,000`)** | Exact match to `S1-train-b` (`92.70%`) |
| **S1b (`N=3,000`)** | `FGSM` (`.01 / .03 / .05`) | `41.70% / 43.03% / 48.83%` | **`43.47% / 45.00% / 50.90%`** | Non-monotonic rebound confirmed |
| **S1b (`N=3,000`)** | `FGSM_pred` (`.01 / .03 / .05`) | `48.87% / 50.13% / 55.40%` | **`49.53% / 50.97% / 56.37%`** | Rebound confirmed without label leakage |
| **S1b (`N=3,000`)** | `PGD-10` (`.01 / .03 / .05`) | `0.00% / 0.00% / 0.00%` | **`0.00% / 0.00% / 0.00%`** | Strictly monotonic collapse |
| **S2 (`N=1,000`)** | Clean / FGSM / Square / **AA-Ens** | `91.20% / 42.10% / 51.90% / 0.00%` | **`92.50% / 43.90% / 56.70% / 0.00%`** | Zero gradient masking |
| **S7 (`N=1,000`)** | Top Method (`Grad-CAM` $\Delta\text{AUC}$) | `+0.1072` | **`+0.1080`** | `VG-LayerCAM` `-0.0618` (LayerNorm ReLU mechanism confirmed) |

Rebuilt [`s1_pgd_full_intel_6models_summary.json`](s1_pgd_full_intel_6models_summary.json), [`s2_autoattack_summary.json`](s2_autoattack_summary.json), and [`s7_xai_summary.json`](s7_xai_summary.json).

## 3. Gap 4 Closed — `ResNet-50` `beta=0.0` Per-Image CAM Array Backfill
Saved `N=200` per-image `vg_layercam_per_image` and `gradcam_per_image` arrays for `ResNet-50` `PGD-AT` ($\beta=0.0$):
- `s4_per_image_backfill_resnet50_beta0p0_seed0.json`: `Cos=0.8532`, `Spearman=0.7301`, `Top-20% IoU=0.4429`, `ΔAUC=+0.1672`
- `s4_per_image_backfill_resnet50_beta0p0_seed1.json`: `Cos=0.8650`, `Spearman=0.7449`, `Top-20% IoU=0.4570`, `ΔAUC=+0.1787`

All **GPU experiments (`S1`–`S8` + Option B) are now 100% COMPLETE**. Ready to execute Local CPU Sessions **`S9`–`S12`**.
