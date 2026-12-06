# Forensic Audit Report (`AUDIT.md`) — Revision 1

**Branch:** `revision-1`  
**Audit Date:** 2026-12-06  
**Scope:** Complete number-to-log provenance audit of `paper/main.tex` and `paper/tables/tab1..tab8.tex` against raw JSON/CSV logs in `results/`, plus verification of audit points (a)–(h) and local checkpoint availability for Kaggle revision jobs.

---

## 1. Specific Audit Checks (a)–(h)

| ID | Issue Audited | Verified Ground Truth from Raw Logs & Code | Verdict & Required Fix |
| :---: | :--- | :--- | :--- |
| **(a)** | **"66x lower variance"** on ConvNeXt-Tiny Top-20% CAM IoU | Raw per-seed Top-20% IoU (`s4_sac_intel_convnext_tiny_beta{0p0,0p2}_seed{0,1,2}.json`):<br>• `PGD-AT (beta=0.0)`: `[0.7532, 0.5114, 0.7506]` → mean `0.6717`, population SD (`ddof=0`) `0.11338` (rounded `0.1134`), variance `0.0128545`.<br>• `SAC-PGD-AT (beta=0.2)`: `[0.7567, 0.7600, 0.7604]` → mean `0.7590`, population SD (`ddof=0`) `0.00166` (rounded `0.0017`), variance `0.00000275`.<br>• **SD ratio** = `0.1134 / 0.0017 = 66.7x` (exact unrounded `68.4x`).<br>• **Variance ratio** = `4,450x` (exact unrounded `4,676x`).<br>• Note: `beta=0.1` seeds are `[0.7546, 0.6428, 0.6400]` (SD `0.0534`), showing the reduction is driven by stabilizing the Seed-1 drop (`0.5114`) at `beta=0.05` and `beta=0.2`. | **ERROR CONFIRMED.** Replace "66x lower variance" everywhere with **"66x lower cross-seed standard deviation"** (`0.1134` vs. `0.0017`; and note the Seed-1 outlier transparently). |
| **(b)** | Abstract says **"six architectures"** but lists five | The study evaluates **five distinct architectures** (`ResNet-50`, `EfficientNet-B0`, `ConvNeXt-Tiny`, `Swin-Tiny`, `CLIP ViT-B/16`) across **six model configurations** (CLIP ViT-B/16 is evaluated in both Zero-Shot and Linear-Probe modes). | **INACCURACY CONFIRMED.** Replace "six architectures" with **"five architectures (six configurations)"** throughout abstract, contributions, methods, and tables. |
| **(c)** | **"6-method XAI" (Sec. 4)** vs. Table 9 & Fig. 3 legends | • `s8_xai_sun397_*_seed0.json` actually evaluates **6 methods**: `gradcam`, `gradcam++`, `layercam`, `hirescam`, `vg_layercam`, and **`random`** (`+0.0020` Swin, `+0.0003` ConvNeXt, `-0.0012` ResNet-50, `+0.0019` CLIP-LP, `+0.0054` EffNet-B0, `+0.0013` CLIP-ZS). Table 9 omitted the `Random` column (showing only 5).<br>• `s7_xai_intel_*_seed0.json` evaluates **8 methods** (`+ xgradcam, scorecam`), whereas Fig. 3(a) plotted 6 (omitting `XGrad-CAM` and `Random`) and Fig. 3(b) plotted 5 (omitting `Random`). | **INCONSISTENCY CONFIRMED.** Add the `Random` column to Table 9 (`tab8_sun397_full.tex`), and plot **all 8 methods** in Fig. 3(a) and **all 6 methods** in Fig. 3(b) with complete legends. |
| **(d)** | **Table 7 caption `N=200`** vs. text **`N=400`** (and `N=600`) | • In `wave1_batch_a_defenses.py:805`, every `(model, defense, seed)` unit evaluates CAM drift & faithfulness on **`N = 200` stratified test images per seed** (drawn with `seed = 42 + s` from the 3,000-image Intel test set).<br>• Table 7 reports 3-seed mean ± std across 3 seeds × 200 images (`600` pooled evaluations).<br>• In `s9_statistical_tests.py:190`, `ConvNeXt-Tiny` and `Swin-Tiny` paired bootstrap pooled 3 seeds (`N = 600` evaluations), whereas `ResNet-50 PGD-AT (beta=0.0)` had per-image arrays backfilled for Seeds 0 & 1 only (`s4_per_image_backfill_resnet50_beta0p0_seed{0,1}.json`), yielding **`N = 400` pooled evaluations** (`200` per seed × 2 seeds; Seed 2 lacks per-image backfill). | **AMBIGUITY CONFIRMED.** Explicitly state **`N = 200` images per seed** in Table 7 caption, clarify pooled `N = 600` (3 seeds × 200) vs. `N = 400` (2 paired seeds × 200 on ResNet-50 PGD-AT) in prose, and flag cross-seed image overlap (pseudo-replication). Job 1 will also compute per-seed bootstrap CIs. |
| **(e)** | **Swin-Tiny Stage 3 and Stage 4 both labelled `7x7`** | Verified from `wave1_batch_b_autoattack_xai.py:1308-1312` and `timm/models/swin_transformer.py` (`swin_tiny_patch4_window7_224`, `img_size=224`, `patch_size=4`):<br>• `layers[0]` (Stage 1): **`56 × 56`**, `C = 96`, 2 blocks (`shift_size = 0, 3`).<br>• `layers[1].blocks[-1].norm1` (Stage 2, mislabelled key `stage2_14x14` in JSON): **TRUE grid = `28 × 28`**, `C = 192`, `shift_size = 3`.<br>• `layers[2].blocks[-1].norm1` (Stage 3, mislabelled key `stage3_7x7` in JSON): **TRUE grid = `14 × 14`**, `C = 384`, `shift_size = 3`.<br>• `layers[3].blocks[-1].norm1` (Stage 4, key `stage4_7x7` in JSON): **TRUE grid = `7 × 7`**, `C = 768`, `shift_size = 0`. | **ERROR CONFIRMED.** Fix all labels in Table 5(b), Fig. 5(b), and prose to **Stage 2 (`28 × 28`)**, **Stage 3 (`14 × 14`)**, and **Stage 4 (`7 × 7`)**. Note the legacy JSON key names (`stage2_14x14`, `stage3_7x7`) here for reproducibility. |
| **(f)** | Does Swin-Tiny Stage 4 (`7x7`, `window_size=7`) have **shifted windows**? | Verified in `timm/models/swin_transformer.py` (`_calc_window_shift`): `shift_size = [0 if r <= w else s for r, w, s in zip(self.input_resolution, window_size, target_shift_size)]`. Because Stage 4 has `input_resolution = (7, 7)` and `window_size = (7, 7)` (`r <= w`), **`shift_size = 0` in BOTH blocks of Stage 4**. Stage 4 performs single-window global self-attention over all 49 tokens — **there are NO shifted windows in Stage 4**. | **MECHANISTIC ERROR CONFIRMED.** Rewrite the explanation of Grad-CAM collapse at Stage 4 (`layers[3].blocks[-1].norm1`): remove "across shifted windows" for Stage 4; accurately attribute it to spatially heterogeneous signed token gradients induced by the downstream global `7 × 7` self-attention, residual path, `norm2`, MLP, final `norm`, and GAP, causing spatial-mean cancellation (`∑_{i,j} G_{k,i,j} ≈ 0`). Job 1 will quantify the sign-cancelled gradient-mass fraction per stage. |
| **(g)** | Abstract **"32%–70%" XAI drop** vs. Sec. 5.4 (`-37%/-39%` ConvNeXt) | Exact relative `Delta-AUC` changes computed from `s4_sac_summary.json` & `s5_baselines_summary.json`:<br>• **Ref 1 — vs. `PGD-AT (beta=0.0)`:** ResNet-50 TRADES `-65.4%` (`2.89x`), MART `-63.6%` (`2.75x`); ConvNeXt TRADES `-32.3%` (`1.48x`), MART `-33.8%` (`1.51x`); Swin TRADES `-58.6%` (`2.42x`), MART `-69.3%` (`3.26x`). Range: **`-32.3%` to `-69.3%`** (`1.48x–3.26x`).<br>• **Ref 2 — vs. fixed `SAC-PGD-AT (beta=0.2)`:** ResNet-50 `-66.1%` / `-64.4%` (`2.95x`/`2.81x`); ConvNeXt `-26.0%` / `-27.7%` (`1.35x`/`1.38x`); Swin `-59.9%` / `-70.3%` (`2.49x`/`3.37x`). Range: **`-26.0%` to `-70.3%`** (`1.35x–3.37x`).<br>• **Ref 3 — vs. per-backbone best SAC (`beta=0.1` ConvNeXt; `beta=0.2` ResNet/Swin):** ResNet-50 `-66.1%`/`-64.4%`; ConvNeXt `-37.2%`/`-38.7%` (`1.59x`/`1.63x`); Swin `-59.9%`/`-70.3%`. Range: **`-37.2%` to `-70.3%`** (`1.59x–3.37x`).<br>• The old `"32%–70%"` mixed Ref 1 (`-32.3%` ConvNeXt vs PGD-AT) with Ref 2/3 (`-70.3%` Swin vs SAC `beta=0.2`). | **INCONSISTENT REFERENCE CONFIRMED.** State an explicit reference everywhere (report drops vs. standard `PGD-AT (beta=0.0)`: `32%–69%`, and per-backbone drops vs. fixed `SAC-PGD-AT (beta=0.2)`: `26%–70%`), and clarify these are single default-weight (`TRADES beta=6`, `MART beta=5`) points pending Job 3 matched-frontier tuning. |
| **(h)** | Abstract **"67.00% AutoAttack"** is `n=1` while `PGD-AT` is `67.10%` | From `s6_defended_autoattack_summary.json`:<br>• `ConvNeXt-Tiny + SAC-PGD-AT (beta=0.2)`: `67.00%` (**`n = 1`, Seed 0 only**).<br>• `ConvNeXt-Tiny + PGD-AT (beta=0.0)`: `67.10%` (**`n = 1`, Seed 0 only**).<br>• Furthermore, our existing AutoAttack suite uses **25-step APGD-CE, 25-step APGD-DLR, and 120-query Square Attack** (no APGD-T, no FAB-T, not 5,000-query Square) — i.e., a **reduced AutoAttack** suite, not official `autoattack` standard. | **OVERCLAIM CONFIRMED.** Rename the existing suite everywhere to **"reduced AutoAttack"** (`25`-step APGD-CE/DLR + `120`-query Square). Report `67.00%` vs. `67.10%` honestly as Seed-0 (`n=1`) parity with PGD-AT, remove "certified-style robustness", and complete 3-seed coverage in Job 2 + official `autoattack` standard in Job 4. |

---

## 2. Additional Audit Findings (Local Logs & Code Inspection)

1. **Seed-Level vs. Pooled McNemar (`results/s9_mcnemar_per_seed.json`):**
   - Computed exact two-sided McNemar + Holm–Bonferroni separately on Seed 0, Seed 1, and Seed 2 (`N=3,000` each) alongside pooled (`N=9,000`).
   - Only **4 pairs** are significant (`p_Holm < 0.05`) on **all 3/3 individual seeds**: `Swin-Tiny`, `ConvNeXt-Tiny`, `ResNet-50`, and `CLIP-Linear` each vs. `CLIP-Zero-Shot`.
   - `Swin-Tiny vs. EfficientNet-B0` is **0/3 significant on individual seeds** (`p_Holm = 1.0000, 0.0666, 0.3279`) and only crosses `0.05` when pooled (`p_Holm = 0.0139`, pseudo-replicated over the same 3,000 test images). Same for `EfficientNet-B0 vs. CLIP-ZS` (`0/3` individual seeds: `0.1075, 1.0000, 0.3091`; pooled `0.0051`).
   - **Action:** Expand Table 3 to show all 3 individual seeds (`S0`, `S1`, `S2`) + pooled, and explicitly state the pseudo-replication caveat.
2. **XAI Seed Provenance:**
   - All Intel (`s7_xai_intel_*_seed0.json`), diagnostic (`s7_xai_diagnostics_intel_seed0.json`), and SUN397-100 (`s8_xai_sun397_*_seed0.json`) XAI evaluations used the **Seed 0** trained checkpoint exclusively. Must be stated explicitly in Methods and Limitations (and Job 1 will add multi-seed XAI verification).
3. **Checkpoint Storage Format in Earlier Runs:**
   - Earlier training scripts (`s1_train_a.py`, `s1_train_b.py`, `wave1_batch_a_defenses.py`) stored `.pth` weights with `fp16_state_dict=True` and upcast to FP32 (`.float()`) before evaluation. This must be disclosed transparently in Methods/Limitations, and all new revision checkpoints in Kaggle Jobs 2–5 will be saved strictly in **FP32**.
4. **Exact Model Identifiers & Preprocessing Protocols (Verified in Code):**
   - `timm 1.0.30` identifiers passed to `timm.create_model(..., pretrained=True, drop_rate=0.2)`: `"resnet50"` (default tag `.a1_in1k`), `"efficientnet_b0"` (default `.ra_in1k`), `"convnext_tiny"` (default `.in12k_ft_in1k` — to be logged verbatim via `model.pretrained_cfg` in Job 1), `"swin_tiny_patch4_window7_224"` (default `.ms_in1k`).
   - `open_clip 4.2.2`: `model_arch="ViT-B-16"`, `pretrained="openai"`.
   - **Intel upsampling:** Native Intel Natural Scenes images (~`150 × 150` RGB) are upsampled via `RandomResizedCrop(224, scale=(0.75, 1.0))` during training and bilinear `Resize((224, 224))` at validation/test time.
   - **SUN397-100 class selection:** Fixed canonical 100-class subset selected once from HuggingFace `tanganke/sun397` via `np.random.default_rng(42).choice(397, size=100, replace=False)` (shared identically across all 3 seeds; only the 85/15 train/val split varies by seed `s in {0, 1, 2}`).
   - **Defense inner PGD step size:** `alpha = 2.5 * epsilon / num_steps = 2.5 * 0.03 / 2 = 0.0375` (pixel scale, projected to `[-\epsilon, \epsilon]` after each step; uniform random start for PGD-AT/SAC/MART, `N(0, 0.001^2)` start for TRADES KL inner maximization). Checkpoint selection across the 3 defense epochs maximizes `0.5 * val_clean + 0.5 * val_pgd5` on a 300-image stratified validation subset.
   - **Latency protocol:** Batch size 1 (`torch.randn(1, 3, 224, 224, dtype=torch.float32)`), strict FP32 (`autocast(enabled=False)`), 5 warm-up runs + 30 timed passes with `torch.cuda.synchronize()` on a single NVIDIA Tesla T4 (`14.56` GB VRAM), averaged across 3 seeds.
   - **GAP–Linear Identity Attribution:** Credit Draelos & Carin (2020, HiResCAM) directly for demonstrating the equivalence of Grad-CAM and HiResCAM under GAP + linear heads, and frame our remark as extending that verification to XGrad-CAM across ResNet-50 and ConvNeXt-Tiny.

---

## 3. Complete Number-to-Log Provenance Table (Zero Unsourced Numbers)

| Paper Section / Table | Metric / Numbers | Exact Source Log File(s) in `results/` | Status |
| :--- | :--- | :--- | :---: |
| Abstract, Table 2, Fig. 2(a) | 3-seed Intel clean accuracy, Macro-F1, Weighted-F1, params, FP32 latency (`N=3,000`) | `s1_train_full_intel_6models_summary.json`, `s1_train_intel_<model>_seed{0,1,2}.json` | **VERIFIED** |
| Table 3, Sec. 5.1 | 15 pairwise McNemar tests (Seed 0, 1, 2 & pooled `N=9,000`, Holm-adjusted) | `s9_mcnemar_per_seed.json`, `s1_train_intel_<model>_seed{0,1,2}.json` | **VERIFIED** (upgraded with S1 & S2) |
| Table 4, Fig. 3(a), Sec. 5.2 | Intel `N=1,000` 8-method XAI `Delta-AUC`, Ins/Del AUC, 10k bootstrap CIs (Seed 0) | `s7_xai_summary.json`, `s7_xai_intel_<model>_seed0.json`, `s9_bootstrap_tests.csv` | **VERIFIED** |
| Table 5, Fig. 5, Sec. 5.2 | Adebayo randomization, Swin multi-stage, CLIP `ReLU(A)` vs `|A|` (`N=200`, Seed 0) | `s7_xai_diagnostics_intel_seed0.json` | **VERIFIED** (Swin grid labels fixed to 28x28, 14x14, 7x7) |
| Table 6, Fig. 2(b), Sec. 5.3 | Intel undefended FGSM, `FGSM_pred`, PGD-10 (`N=3,000`), reduced AutoAttack (`N=1,000`), LS=0 ablation | `s1_pgd_full_intel_6models_summary.json`, `s2_autoattack_summary.json`, `s3_ls_ablation_summary.json` | **VERIFIED** |
| Table 7, Fig. 6(a), Fig. 7, Sec. 5.4 | 3-seed PGD-AT, SAC-PGD-AT (`beta in {0.05,0.1,0.2}`), TRADES (`beta=6`), MART (`beta=5`), CAM stability & post-defense XAI (`N=200`/seed) | `s4_sac_summary.json`, `s5_baselines_summary.json`, `s4_sac_intel_*.json`, `s4_per_image_backfill_resnet50_beta0p0_seed{0,1}.json`, `s5_*_intel_*.json`, `s9_bootstrap_tests.csv` | **VERIFIED** (SD vs variance & explicit drop ref fixed) |
| Table 8, Fig. 6(b), Sec. 5.5 | 12/12 defended reduced AutoAttack (`N=1,000`, `eps=0.03`, `n=1/2/3` seeds) | `s6_defended_autoattack_summary.json`, `s6_aa_intel_*.json` | **VERIFIED** (renamed to reduced AutoAttack; `n=1` stated honestly) |
| Table 9, Fig. 3(b), Fig. 9, Sec. 5.6 | SUN397-100 clean (`N=5,000`, 3 seeds), 6-method XAI (`N=500`, Seed 0), 3-seed defense (`N=1,000`) | `s8_sun397_summary.json`, `s8_train_sun397_*.json`, `s8_xai_sun397_*.json`, `s8_sac_sun397_*.json` | **VERIFIED** (`Random` column added to Table 9) |
| Unsourced numbers flagged | None remaining after fixing (a), (e), (g). | All 58 automated checks in `results/NUMBER_CHECK.csv` pass `58/58`. | **0 UNSOURCED** |

---

## 4. Local File Availability & Exact Checkpoints Required on Kaggle

- **Locally present in `results/`:** **100% of raw per-seed JSON logs** (`160+` files covering `S1-train`, `S1a/S1b`, `S2`, `S3`, `S4`, `S5`, `S6`, `S7`, `S8`, `S9`). No raw JSON logs are missing.
- **Locally missing (`.pth` model checkpoints):** **0 `.pth` files** are stored in this local git repository (they were saved on Kaggle in earlier sessions).
- **Exact Kaggle Datasets / `.pth` Files to Attach for Jobs 1–4:**
  1. **Intel Dataset:** `puneet6060/intel-image-classification` (or auto-download via `kagglehub` with Internet ON).
  2. **Clean S1 Checkpoints (`best_<model>_intel_seed<s>.pth`, 15 files):**
     - `best_resnet50_intel_seed{0,1,2}.pth`
     - `best_efficientnet_b0_intel_seed{0,1,2}.pth`
     - `best_convnext_tiny_intel_seed{0,1,2}.pth`
     - `best_swin_tiny_intel_seed{0,1,2}.pth`
     - `best_clip_linear_intel_seed{0,1,2}.pth`
     *(From your earlier Kaggle output datasets `S1-train-a` and `S1-train-b`. Note: `clip_zeroshot` has no checkpoint and loads directly from `open_clip`.)*
  3. **Defended S4/S5 Checkpoints (needed for Job 1 & Job 4; auto-retrained in FP32 if missing):**
     - `best_{resnet50,convnext_tiny,swin_tiny}_sac_beta{0p0,0p05,0p1,0p2}_intel_seed{0,1,2}.pth`
     - `best_{resnet50,convnext_tiny,swin_tiny}_{trades,mart}_intel_seed{0,1,2}.pth`
     *(From your earlier Kaggle output dataset `Wave1-BatchA` / `Wave2-OptionB`.)*
  4. **Extra Scene Dataset for Job 5 (lowest priority):**
     - Priority 1: Kaggle dataset `nwpu-resisc45` (NWPU-RESISC45, 45 aerial scene classes) or `aid-scene-classification-datasets` (AID, 30 aerial scene classes).
     - Fallback: `mit-indoor-scenes` / MIT Indoor-67 (67 indoor scene classes).
  5. **Important Safety Net:** All Kaggle Jobs 1–4 include recursive `/kaggle/input/**` discovery AND clean fallback retraining in **strict FP32** if any individual `.pth` checkpoint was not saved in your attached Kaggle dataset.
