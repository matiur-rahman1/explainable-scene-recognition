# Explainable Deep Learning for Scene Classification and Pattern Recognition

[![Python](https://img.shields.io/badge/Python-3.13-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.11%20%7C%20Strict%20FP32-ee4c2c)](https://pytorch.org/)
[![Datasets](https://img.shields.io/badge/Datasets-Intel%20%7C%20SUN397--100%20%7C%20NWPU--RESISC45-orange)](#)
[![Audit](https://img.shields.io/badge/Log--to--Paper%20Audit-209%2F209%20Exact%20Match-brightgreen)](scripts/audit_rev2_manuscript.py)
[![License](https://img.shields.io/badge/License-MIT-green)](#)

Official PyTorch implementation, raw per-seed JSON logs, statistical reanalysis scripts, and LaTeX manuscript sources for:

> **Explainable Deep Learning for Scene Classification and Pattern Recognition: A Controlled Cross-Paradigm Benchmark and Attribution-Consistent Adversarial Regularizer**  
> MD Matiur Rahman, Huanjie Tao* *(Prepared for Elsevier Neurocomputing)*

<p align="center">
  <img src="paper/figures/graphical_abstract.png" alt="Graphical Abstract" width="96%"/>
</p>

---

## Key Contributions & Verified Empirical Findings

We present a strict-FP32, multi-seed (`s ∈ {0, 1, 2}`) benchmark and mechanistic diagnostic study spanning **five architectures (six configurations)**—`ResNet-50`, `EfficientNet-B0`, `ConvNeXt-Tiny`, `Swin-Tiny`, and `CLIP ViT-B/16` (Zero-Shot & Linear Probe)—across three distinct scene domains: **Intel Natural Scenes** (6 classes, 3,000 test), **SUN397-100** (100 classes, 5,000 test), and aerial **NWPU-RESISC45** (45 classes, balanced 4,500-image 68/12/20 split, zero test leakage).

1. **Hook-Aware Multi-Metric XAI Diagnostics & `VG-LayerCAM`:**
   - Benchmarked **11 attribution baselines** (`Grad-CAM`, `Grad-CAM++`, `LayerCAM`, `HiResCAM`, `XGrad-CAM`, `Score-CAM`, `Eigen-CAM`, `Ablation-CAM`, `FullGrad`, `Attention Rollout`, `Chefer Grad-Attention`) plus `VG-LayerCAM` and a random control across **five faithfulness scores** (`Prob-Blur ΔAUC`, `Logit-Blur ΔAUC`, `Prob-Mean ΔAUC`, `ROAD-Prob`, `ROAD-Logit`) and **4-depth Adebayo randomization**.
   - **Swin-Tiny Hook Artifact Exposed:** Grad-CAM's negative score on Swin-Tiny (`-0.1324` 3-seed; `-0.1062` Seed 0) is specific to the default Stage-4 pre-attention LayerNorm hook and disappears at the Stage-4 block output (`+0.2135`) and final pre-GAP LayerNorm (`+0.2131`, matching Stage-4 Chefer Grad-Attention `+0.2132`). `VG-LayerCAM` acts specifically as a pre-norm hook stabilizer (`+0.2006` 3-seed Intel; `+0.2610` SUN397 and `+0.2217` NWPU-RESISC45, Seed 0) without displacing standard probes on ResNet-50, EfficientNet-B0, or CLIP.
   - **4-Stage Sign Cancellation Refutes Monotonic Global-Cancellation Story:** Formal sign-cancellation metrics ($C_{\text{ch}}$, $C_{\text{mass}}$) decrease monotonically from Stage 1 (`0.918`) to Stage 4 (`0.466` → `0.011`), while Grad-CAM turns negative only at Stage-4 pre-attention LayerNorm.

2. **`SAC-PGD-AT` Attribution Stabilizer & Multi-Probe Post-Defense Faithfulness:**
   - Single-pass spatial activation-energy regularization ($\beta \|\bar{E}(x) - \bar{E}(x_{\text{PGD}})\|_F^2$) significantly improves `ResNet-50` attribution stability across seeds (`Cosine p=0.0077`, `Spearman p=0.0051`, `Top-20% IoU p=0.0205`) and tightens `ConvNeXt-Tiny` cross-seed IoU dispersion on both Set A (`0.6717 ± 0.1134 → 0.7590 ± 0.0017`) and unified native-FP32 Set F (`VG 0.6856 ± 0.0891 → 0.7613 ± 0.0032`; `Grad-CAM/HiResCAM 0.6482 ± 0.0923 → 0.7255 ± 0.0029`) without claiming improved worst-case robustness over PGD-AT.
   - Multi-probe post-defense auditing (`VG-LayerCAM`, `Grad-CAM`, `HiResCAM`, plus Swin final LayerNorm) confirms that heavy default `TRADES (β=6)` and `MART (β=5)` degrade Prob-Blur, Logit-Blur, and ROAD faithfulness across every probe (`p ≤ 0.044` on all three backbones).

3. **3-Seed Official Standard AutoAttack Audit (`ε = 0.03, N = 500`, Native FP32):**
   - **ConvNeXt-Tiny:** `SAC (β=0.2)` `67.47 ± 0.93%` (`[66.20, 67.80, 68.40]`) vs. `PGD-AT` `52.40 ± 18.39%` (`[65.00, 26.40, 65.80]`; seed-level paired $t$-test `p = 0.371`, non-significant—reflecting 1-of-3 run-to-run stochastic weak-adversary collapse).
   - **Swin-Tiny:** All 6/6 `PGD-AT` (`6.53 ± 1.70%`) and `SAC` (`5.07 ± 1.32%`, `p = 0.546`) seeds collapse directly in 100-step APGD-CE (FGSM−PGD-10 gap `+30.0–37.2 pp`, classic catastrophic overfitting under 2-step PGD $\alpha=1.25\varepsilon$) even though 25-step reduced AutoAttack reported `~41%`. Wave-1 `TRADES` (`60.60%`) and `MART` (`60.80%`) avoid collapse at substantial post-defense faithfulness cost.

---

## Summary Tables (100% Log-Synchronized)

### 1. Intel Natural Scenes — Clean Accuracy, Latency & 3-Seed Multi-Metric XAI (`N=150/seed`)

| Configuration | 3-Seed Acc. (%) | FP32 Latency | Best Attribution Probe | Prob-Blur ΔAUC ↑ | ROAD (Prob) ↑ |
| :--- | :---: | :---: | :--- | :---: | :---: |
| **Swin-Tiny** | **94.40 ± 0.19** | 12.12 ms | VG-LayerCAM *(pre-attn)* / Grad-CAM *(final norm)* | +0.2006 / +0.2131* | +0.0885 / +0.0662* |
| **ConvNeXt-Tiny** | 94.27 ± 0.09 | 6.30 ms | VG-LayerCAM ≈ Grad-CAM / HiResCAM | **+0.3062 ± 0.0372** | **+0.1411 ± 0.0173** |
| **ResNet-50** | 94.19 ± 0.09 | **6.02 ms** | Grad-CAM / HiResCAM *(GAP–Linear identical)* | +0.1902 ± 0.0008 | +0.0865 ± 0.0082 |
| **CLIP ViT-B/16 (Linear)** | 94.01 ± 0.09 | 16.68 ms | Signed Grad-CAM *(or `\|A\|`-gated VG)* | +0.1035 ± 0.0007 | +0.0431 ± 0.0003 |
| **EfficientNet-B0 (4.0M)** | 93.69 ± 0.28 | 8.40 ms | HiResCAM *(downstream BN+SiLU)* | +0.2448 ± 0.0151 | +0.0970 ± 0.0075 |
| **CLIP ViT-B/16 (Zero-Shot)** | 92.70 ± 0.00 | 16.68 ms | Signed Grad-CAM | +0.1108 | +0.0490 |

*\*Swin-Tiny final pre-GAP LayerNorm evaluated on Seed 0 (`N=200`); matches Stage-4 Chefer Grad-Attention (`+0.2132`, ROAD `+0.0701`). Top 4 Intel configs are statistically tied by per-seed and pooled McNemar tests (`p_Holm ≥ 0.80`).*

### 2. Three-Seed Official Standard AutoAttack & Multi-Probe Post-Defense Faithfulness (Intel, `ε=0.03`)

| Backbone & Defense | Ckpt Set | Clean (%) | FGSM−PGD10 Gap | APGD-CE (25→100) | **Official AA (%)** | Post-Def. ROAD (VG / Grad-CAM) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **ConvNeXt-Tiny — PGD-AT (`β=0`)** | Set F (FP32, 3s) | 93.07 ± 0.47 | +9.87 pp | 62.73 → 54.87 | **52.40 ± 18.39** | +0.1266 / +0.1206 |
| **ConvNeXt-Tiny — SAC (`β=0.2`)** | Set F (FP32, 3s) | 92.93 ± 1.09 | +4.67 pp | 68.00 → 67.87 | **67.47 ± 0.93** *(p=0.371 n.s.)* | +0.1244 / +0.1138 |
| **ConvNeXt-Tiny — TRADES / MART** | Set A (S0) | 88.00 / 86.00 | +2.4 / +2.2 pp | 70.2 / 71.8 → 70.2 / 71.8 | **69.40 / 70.40** | +0.1053 / +0.1015 |
| **Swin-Tiny — PGD-AT (`β=0`)** | Set F (FP32, 3s) | 93.53 ± 0.09 | +32.47 pp | 42.27 → 10.87 | **6.53 ± 1.70** | +0.0959 / +0.1034 *(final)* |
| **Swin-Tiny — SAC (`β=0.2`)** | Set F (FP32, 3s) | 93.67 ± 0.34 | +33.87 pp | 41.33 → 10.27 | **5.07 ± 1.32** *(p=0.546 n.s.)* | +0.1023 / +0.1129 *(final)* |
| **Swin-Tiny — TRADES / MART** | Set A (S0) | 84.80 / 79.60 | +2.2 / +1.7 pp | 61.6 / 62.8 → 61.6 / 62.8 | **60.60 / 60.80** | +0.0674 / +0.0558 *(final)* |

### 3. Cross-Domain Generalization: SUN397-100 (100c) & NWPU-RESISC45 (45c, Aerial)

- **SUN397-100 (`N=5,000` test, 3 seeds):** `CLIP Linear` leads at **85.65 ± 0.08%**, ahead of `ConvNeXt-Tiny` (**84.47 ± 0.76%**), `CLIP Zero-Shot` (**82.16%**), and `Swin-Tiny` (**80.86 ± 0.18%**). Three-seed defenses (`β=0.1`) exhibit high cross-seed variance on ConvNeXt-Tiny (`±6.0–6.5%` PGD-10) with no gain from fixed `β=0.1`.
- **NWPU-RESISC45 (`4,500` balanced images, 68/12/20 split, zero leakage):** `Swin-Tiny` (**91.59 ± 0.21%**) and `ConvNeXt-Tiny` (**90.96 ± 0.81%**) lead; aerial 7-prompt `CLIP Zero-Shot` reaches **58.11%** (up from `52.67%` generic), while strict validation-selected 3-seed linear probes lift frozen `CLIP ViT-B/16` to **88.48 ± 1.26%** (PyTorch) and **89.04 ± 0.29%** (L2 LogReg), though Seed-0 PGD-10 still drops to `0.00%`. ConvNeXt-Tiny 3-seed aerial `SAC` (`19.13 ± 1.95%`) vs. `PGD-AT` (`15.93 ± 2.17%`) is non-significant (`p = 0.117`).

---

## Repository Structure & Reproducibility

```text
explainable-scene-recognition/
├── paper/                          # Neurocomputing LaTeX manuscript, 15 tables, 10 figures, cover letter, highlights
│   ├── main.tex                    # Primary two-author manuscript
│   ├── main_single_author.tex      # Single-author synced manuscript
│   ├── references.bib              # 69 verified BibTeX references
│   ├── tables/                     # Raw-log-generated LaTeX tables
│   └── figures/                    # Publication PDF/PNG/JPG figures & graphical abstract
├── results/                        # Complete raw per-seed JSON/CSV logs & rev2_master_summary.json
├── kaggle_revision/                # Resumable dual-T4 strict-FP32 Kaggle notebooks (Rev-1 & Rev-2 P1/P2)
├── scripts/
│   ├── generate_rev2_tables_and_figs.py   # Regenerates all Rev-2 tables, figures & master summary from logs
│   ├── run_rev2_p2_local_stats.py         # Seed-level paired t-tests, cluster bootstraps & provenance audit
│   ├── audit_rev2_manuscript.py           # Automated 209-check log-to-paper, LaTeX, citation & style audit
│   └── package_rev2_overleaf.py           # Builds clean Overleaf upload ZIP bundles
├── src/                            # Core PyTorch models, XAI probes, attack suites & dataset loaders
├── AUDIT_REV2_P1.md                # 7-axis Official AutoAttack audit & Sets A–F checkpoint provenance
├── REVISION_REPORT_2.md            # Complete Revision-2 change matrix, weakened claims & compute ledger
└── CHANGELOG.md                    # Full chronological file-level changelog
```

### Reproduce Tables, Figures, and Zero-Mismatch Audit Locally (CPU, `< 40 s`)

```bash
pip install -r requirements.txt
python scripts/run_rev2_p2_local_stats.py
python scripts/generate_rev2_tables_and_figs.py
python scripts/audit_rev2_manuscript.py
```

---

## Citation

```bibtex
@article{rahman2026explainable_neurocomputing,
  author  = {Rahman, MD Matiur and Tao, Huanjie},
  title   = {Explainable Deep Learning for Scene Classification and Pattern Recognition: A Controlled Cross-Paradigm Benchmark and Attribution-Consistent Adversarial Regularizer},
  journal = {Neurocomputing},
  year    = {2026},
  url     = {https://github.com/matiur-rahman1/explainable-scene-recognition}
}
```
