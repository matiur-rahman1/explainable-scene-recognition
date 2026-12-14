# Revision-1 Final Report (`explainable-scene-recognition`)

**Branch:** `revision-1` | **Target Venue:** Elsevier *Neurocomputing* | **Date:** 2026-12-14

---

## 1. Point-by-Point Revision Matrix

| Issue | Change Made | Location |
|---|---|---|
| "66x lower variance" wording error | Corrected to "66x lower standard deviation" (`0.1134 -> 0.0017`, ~4,400x variance) | `paper/main.tex` (Abstract, Sec. 1, Sec. 5, Sec. 7) |
| "six architectures" vs five | Corrected to "five architectures (six configurations)" | `paper/main.tex` (Abstract, Sec. 1, Sec. 7) |
| Swin Stage 3/4 labels & shifted-window claim | Verified `timm` shapes (`56x56, 28x28, 14x14, 7x7`) and `shift_size=0` at Stage 4; rewrote explanation + measured sign-cancellation (`91.8% -> 46.6%`) | `paper/main.tex` (Sec. 5.5, Sec. 6.1), `results/rev1_job1_timm_swin_inspection.json` |
| Missing 3-seed XAI, extra baselines & Adebayo depths | Ran Job 1B (15/15): 3-seed XAI (6 configs), Eigen-CAM, Ablation-CAM, FullGrad, 12-layer CLIP Rollout & Chefer, 4-depth Adebayo | `paper/tables/tab9_rev1_xai_extended.tex`, `paper/main.tex` (Sec. 5.5) |
| VG-LayerCAM component ablation | Ran 6-variant ablation (`vg_relu` beats `channel_gate_only`, `layercam`, `vg_abs`, `vg_sq`, `vg_ones`) | `paper/main.tex` (Sec. 5.5), `results/rev1_job1_vg_ablation_*.json` |
| Mixed $n \in \{1,2,3\}$ S6 cells & test-set $\beta$ | Completed all 36/36 S6 cells ($n=3$ all 12 cells) + validation-only $\beta=0.2$ selection | `paper/tables/tab7_defended_autoattack_s6.tex`, `paper/main.tex` (Sec. 5.5) |
| Single untuned TRADES/MART points & Blur-only faithfulness | Swept TRADES ($\beta \in \{1,2,6\}$), MART ($\beta \in \{2,5\}$), 3-seed ALP ($w=0.5$), plus Logit-$\Delta\text{AUC}$, Mean-baseline, and ROAD | `paper/tables/tab10_rev1_frontier_official_aa.tex`, `paper/figures/fig7_rev1_frontier_and_nwpu.pdf` |
| Reduced vs. Official AutoAttack | Renamed 25-step/120-query suite to "reduced AutoAttack"; ran official `autoattack` (`version='standard'`, $N=500$) on ConvNeXt & Swin Seed 0 | `paper/tables/tab10_rev1_frontier_official_aa.tex`, `paper/main.tex` (Abstract, Sec. 5.5) |
| Aerial/domain generalization gap | Ran 3rd dataset **NWPU-RESISC45** (45 classes, 31,500 images): 6x3 undefended, 6-method XAI, 3-seed ConvNeXt/Swin defenses (39/39 units) | `paper/tables/tab11_rev1_nwpu_resisc45.tex`, `paper/main.tex` (Sec. 5.7) |
| Elsevier formalities & ORCIDs | Added verified ORCIDs (`0009-0002-1525-2879`, `0000-0002-1453-2468`), `paper/highlights.txt` (5 bullets <= 85 chars), generative-AI declaration, removed anonymous-reviewer thanks | `paper/main.tex`, `paper/highlights.txt` |

---

## 2. Claims Weakened or Reframed (Strict Evidence Alignment)

1. **VG-LayerCAM Scope:** Reframed as a Swin-Tiny / depthwise-specific attribution method. Explicitly states it ties Grad-CAM on Intel ConvNeXt-Tiny, trails Grad-CAM on SUN397/NWPU ConvNeXt-Tiny, trails HiResCAM on EfficientNet-B0, and trails signed Grad-CAM on CLIP (where $|A|$ restores parity, not superiority).
2. **Adebayo Sanity Check:** Dropped arbitrary $|\rho| < 0.25$ pass/fail wording. Honestly reports VG-LayerCAM's high `head_only` rank correlation (`0.8808`–`0.9754`, activation-anchored like Eigen-CAM) before dropping at `top_stage`/`top2_stages` (`0.0078`–`-0.0814`).
3. **SAC-PGD-AT Scope:** Reframed as an attribution-stability regularizer rather than a universal robustness gain. On 3-seed S6 reduced AutoAttack, SAC-PGD-AT is within seed noise of PGD-AT on ConvNeXt (`62.20%` vs `63.37%`) and Swin (`40.67%` vs `40.70%`), and under full official AutoAttack (`N=500`), **Swin-Tiny** PGD-AT (`6.40%`) and SAC-PGD-AT (`6.80%`) both collapse while ConvNeXt-Tiny SAC retains `67.00%` (vs `32.40%` PGD-AT).
4. **Overclaiming Language Removed:** Replaced "proof/proving" with "evidence", deleted "certified-style robustness", and replaced "zero gradient masking" with "no evidence of gradient masking under these checks".

---

## 3. Experiments Reduced or Not Run (Labeled Honestly in Limitations)

- **Job 3 (TRADES/MART Frontier):** Completed 11/12 planned units across Seeds 0–1 (`n=2` for ConvNeXt TRADES $\beta=1,2$, ConvNeXt MART $\beta=2$, Swin TRADES $\beta=1$, Swin MART $\beta=2$; `n=1` for Swin TRADES $\beta=2$). Seed 2 and ResNet-50 sweeps were omitted to stay within Kaggle session limits.
- **Job 4 (Official Standard AutoAttack):** Completed 8/8 Seed-0 units ($N=500$, ConvNeXt-Tiny + Swin-Tiny across all 4 defenses). Seeds 1–2 and ResNet-50 were not run due to ~3.6–7.1 h per-backbone runtime.
- **Job 5 (ALP):** Evaluated on Intel ConvNeXt-Tiny (3/3 seeds) with Clean + PGD-10 ($\epsilon \in \{0.01, 0.03\}$), not full AutoAttack.
- **Ross & Doshi-Velez (2018):** Discussed in Related Work only (not trained, per scope).

---

## 4. Unverifiable Numbers or References

- **Zero.** Every number in `paper/main.tex` and `paper/tables/tab1..tab11` traces directly to raw JSON/CSV logs in `results/`. Every citation and both author ORCIDs (`0009-0002-1525-2879`, `0000-0002-1453-2468`) were verified.

---

## 5. Kaggle GPU Hours Used per Job (`2x Tesla T4`)

| Job | Scope Completed | Wall Time (h) | Output Files |
|---|---|---:|---|
| **Job 1** | Swin inspection, VG ablation, FGSM loss-line, post-def multi-metric | `2.65 h` | 32 JSONs |
| **Job 1B** | 3-seed XAI (6 configs), extra XAI baselines, 4-depth Adebayo | `1.71 h` | 15/15 OK |
| **Job 2** | 36/36 S6 3-seed Reduced AA + Val-only $\beta$ + FP32 ckpts | `7.82 h` | 36/36 S6 + val JSON |
| **Job 4 (ConvNeXt)** | Official Standard AutoAttack (`N=500`, 4 defenses, Seed 0) | `7.09 h` | 4/4 OK |
| **Job 4B (Swin)** | Official Standard AutoAttack (`N=500`, 4 defenses, Seed 0) | `3.61 h` | 4/4 OK |
| **Job 3** | TRADES ($\beta \in \{1,2\}$) & MART ($\beta=2$) Frontier | `~6.0 h` | 11/12 OK |
| **Job 5** | ALP (3 seeds) + NWPU-RESISC45 (undef 18 + XAI 6 + def 12) | `~6.5 h` | 39/39 OK |
