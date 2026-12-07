# Session S9 Report: Statistical Testing & Automated LaTeX Tables (`SESSION_09_REPORT.md`)

**Total Paired Bootstrap Tests Computed (10,000 resamples each):** `92`  
**Outputs:** `results/s9_statistical_tests.json`, `results/s9_bootstrap_tests.csv`, `paper/tables/tab1..tab8.tex`

## Key Paired Bootstrap Findings (Holm-Bonferroni Adjusted)

### 1. Intel N=1,000 XAI Faithfulness (`VG-LayerCAM` vs. Baselines)
- **Swin-Tiny:**
  - vs `gradcam`: diff = `+0.2977` (95% CI `[+0.2690, +0.3253]`, $p_{\text{Holm}} = 0.000700$, sig=`True`)
  - vs `layercam`: diff = `+0.0681` (95% CI `[+0.0553, +0.0813]`, $p_{\text{Holm}} = 0.000700$, sig=`True`)
  - vs `hirescam`: diff = `+0.0960` (95% CI `[+0.0802, +0.1120]`, $p_{\text{Holm}} = 0.000700$, sig=`True`)
  - vs `scorecam`: diff = `+0.0358` (95% CI `[+0.0276, +0.0440]`, $p_{\text{Holm}} = 0.000700$, sig=`True`)
  - vs `random`: diff = `+0.1965` (95% CI `[+0.1800, +0.2127]`, $p_{\text{Holm}} = 0.000700$, sig=`True`)
- **ConvNeXt-Tiny:**
  - vs `gradcam`: diff = `+0.0059` (95% CI `[-0.0008, +0.0125]`, $p_{\text{Holm}} = 0.232176$, sig=`False`)
  - vs `layercam`: diff = `+0.2110` (95% CI `[+0.1934, +0.2284]`, $p_{\text{Holm}} = 0.000700$, sig=`True`)
  - vs `hirescam`: diff = `+0.0059` (95% CI `[-0.0006, +0.0126]`, $p_{\text{Holm}} = 0.232176$, sig=`False`)
  - vs `scorecam`: diff = `+0.0458` (95% CI `[+0.0412, +0.0505]`, $p_{\text{Holm}} = 0.000700$, sig=`True`)
  - vs `random`: diff = `+0.3114` (95% CI `[+0.2943, +0.3287]`, $p_{\text{Holm}} = 0.000700$, sig=`True`)
- **ResNet-50:**
  - vs `gradcam`: diff = `-0.0221` (95% CI `[-0.0259, -0.0186]`, $p_{\text{Holm}} = 0.000700$, sig=`True`)
  - vs `layercam`: diff = `+0.0067` (95% CI `[+0.0050, +0.0085]`, $p_{\text{Holm}} = 0.000700$, sig=`True`)
  - vs `hirescam`: diff = `-0.0221` (95% CI `[-0.0259, -0.0186]`, $p_{\text{Holm}} = 0.000700$, sig=`True`)
  - vs `scorecam`: diff = `+0.0082` (95% CI `[+0.0055, +0.0110]`, $p_{\text{Holm}} = 0.000700$, sig=`True`)
  - vs `random`: diff = `+0.1789` (95% CI `[+0.1656, +0.1922]`, $p_{\text{Holm}} = 0.000700$, sig=`True`)
- **EfficientNet-B0:**
  - vs `gradcam`: diff = `-0.0543` (95% CI `[-0.0645, -0.0441]`, $p_{\text{Holm}} = 0.000700$, sig=`True`)
  - vs `layercam`: diff = `+0.0285` (95% CI `[+0.0255, +0.0315]`, $p_{\text{Holm}} = 0.000700$, sig=`True`)
  - vs `hirescam`: diff = `-0.1667` (95% CI `[-0.1769, -0.1566]`, $p_{\text{Holm}} = 0.000700$, sig=`True`)
  - vs `scorecam`: diff = `+0.0812` (95% CI `[+0.0709, +0.0917]`, $p_{\text{Holm}} = 0.000700$, sig=`True`)
  - vs `random`: diff = `+0.0745` (95% CI `[+0.0610, +0.0878]`, $p_{\text{Holm}} = 0.000700$, sig=`True`)
- **CLIP ViT-B/16 (Linear):**
  - vs `gradcam`: diff = `-0.1644` (95% CI `[-0.1795, -0.1496]`, $p_{\text{Holm}} = 0.000700$, sig=`True`)
  - vs `layercam`: diff = `+0.0080` (95% CI `[-0.0002, +0.0162]`, $p_{\text{Holm}} = 0.054695$, sig=`False`)
  - vs `hirescam`: diff = `+0.0192` (95% CI `[+0.0115, +0.0270]`, $p_{\text{Holm}} = 0.000700$, sig=`True`)
  - vs `scorecam`: diff = `-0.0320` (95% CI `[-0.0449, -0.0185]`, $p_{\text{Holm}} = 0.000700$, sig=`True`)
  - vs `random`: diff = `-0.0631` (95% CI `[-0.0732, -0.0530]`, $p_{\text{Holm}} = 0.000700$, sig=`True`)
- **CLIP ViT-B/16 (Zero-Shot):**
  - vs `gradcam`: diff = `-0.1698` (95% CI `[-0.1850, -0.1548]`, $p_{\text{Holm}} = 0.000700$, sig=`True`)
  - vs `layercam`: diff = `+0.0031` (95% CI `[-0.0047, +0.0111]`, $p_{\text{Holm}} = 0.436156$, sig=`False`)
  - vs `hirescam`: diff = `+0.0125` (95% CI `[+0.0049, +0.0202]`, $p_{\text{Holm}} = 0.002000$, sig=`True`)
  - vs `scorecam`: diff = `-0.0333` (95% CI `[-0.0469, -0.0201]`, $p_{\text{Holm}} = 0.000700$, sig=`True`)
  - vs `random`: diff = `-0.0597` (95% CI `[-0.0698, -0.0496]`, $p_{\text{Holm}} = 0.000700$, sig=`True`)

### 2. SUN397-100 N=500 XAI Faithfulness (`VG-LayerCAM` vs. Baselines)
- **Swin-Tiny:**
  - vs `gradcam`: diff = `+0.1440` (95% CI `[+0.1143, +0.1730]`, $p_{\text{Holm}} = 0.000500$, sig=`True`)
  - vs `gradcam++`: diff = `+0.2426` (95% CI `[+0.2126, +0.2735]`, $p_{\text{Holm}} = 0.000500$, sig=`True`)
  - vs `layercam`: diff = `+0.0751` (95% CI `[+0.0545, +0.0964]`, $p_{\text{Holm}} = 0.000500$, sig=`True`)
  - vs `hirescam`: diff = `+0.0723` (95% CI `[+0.0502, +0.0947]`, $p_{\text{Holm}} = 0.000500$, sig=`True`)
  - vs `random`: diff = `+0.2591` (95% CI `[+0.2346, +0.2836]`, $p_{\text{Holm}} = 0.000500$, sig=`True`)
- **ConvNeXt-Tiny:**
  - vs `gradcam`: diff = `-0.0175` (95% CI `[-0.0276, -0.0073]`, $p_{\text{Holm}} = 0.002600$, sig=`True`)
  - vs `gradcam++`: diff = `+0.2585` (95% CI `[+0.2315, +0.2857]`, $p_{\text{Holm}} = 0.000500$, sig=`True`)
  - vs `layercam`: diff = `+0.1587` (95% CI `[+0.1361, +0.1816]`, $p_{\text{Holm}} = 0.000500$, sig=`True`)
  - vs `hirescam`: diff = `-0.0175` (95% CI `[-0.0277, -0.0073]`, $p_{\text{Holm}} = 0.002600$, sig=`True`)
  - vs `random`: diff = `+0.3736` (95% CI `[+0.3518, +0.3963]`, $p_{\text{Holm}} = 0.000500$, sig=`True`)

### 3. Defended CAM Stability & Post-Defense XAI Faithfulness (`SAC-PGD-AT` vs. `PGD-AT`, `TRADES`, `MART`)
- **ResNet-50:**
  - `sac_b0p2` vs `pgd_at` (`cosine_sim`, N=600): diff = `+0.0435` (95% CI `[+0.0355, +0.0514]`, $p_{\text{Holm}} = 0.000600$, sig=`True`)
  - `sac_b0p2` vs `pgd_at` (`spearman_rho`, N=600): diff = `+0.0872` (95% CI `[+0.0745, +0.0997]`, $p_{\text{Holm}} = 0.000600$, sig=`True`)
  - `sac_b0p2` vs `pgd_at` (`top20_iou`, N=600): diff = `+0.0776` (95% CI `[+0.0643, +0.0906]`, $p_{\text{Holm}} = 0.000600$, sig=`True`)
  - `sac_b0p2` vs `pgd_at` (`delta_auc`, N=600): diff = `+0.0020` (95% CI `[-0.0032, +0.0070]`, $p_{\text{Holm}} = 0.448455$, sig=`False`)
  - `sac_b0p2` vs `trades` (`delta_auc`, N=600): diff = `+0.1188` (95% CI `[+0.1117, +0.1260]`, $p_{\text{Holm}} = 0.000600$, sig=`True`)
  - `sac_b0p2` vs `mart` (`delta_auc`, N=600): diff = `+0.1158` (95% CI `[+0.1074, +0.1242]`, $p_{\text{Holm}} = 0.000600$, sig=`True`)
- **ConvNeXt-Tiny:**
  - `sac_b0p2` vs `pgd_at` (`cosine_sim`, N=600): diff = `+0.0197` (95% CI `[+0.0163, +0.0234]`, $p_{\text{Holm}} = 0.000800$, sig=`True`)
  - `sac_b0p2` vs `pgd_at` (`spearman_rho`, N=600): diff = `+0.0596` (95% CI `[+0.0485, +0.0710]`, $p_{\text{Holm}} = 0.000800$, sig=`True`)
  - `sac_b0p2` vs `pgd_at` (`top20_iou`, N=600): diff = `+0.0873` (95% CI `[+0.0730, +0.1021]`, $p_{\text{Holm}} = 0.000800$, sig=`True`)
  - `sac_b0p2` vs `pgd_at` (`delta_auc`, N=600): diff = `-0.0169` (95% CI `[-0.0265, -0.0076]`, $p_{\text{Holm}} = 0.001300$, sig=`True`)
  - `sac_b0p1` vs `trades` (`delta_auc`, N=600): diff = `+0.0801` (95% CI `[+0.0650, +0.0961]`, $p_{\text{Holm}} = 0.000800$, sig=`True`)
  - `sac_b0p1` vs `mart` (`delta_auc`, N=600): diff = `+0.0832` (95% CI `[+0.0654, +0.1021]`, $p_{\text{Holm}} = 0.000800$, sig=`True`)
  - `sac_b0p2` vs `trades` (`delta_auc`, N=600): diff = `+0.0473` (95% CI `[+0.0362, +0.0585]`, $p_{\text{Holm}} = 0.000800$, sig=`True`)
  - `sac_b0p2` vs `mart` (`delta_auc`, N=600): diff = `+0.0505` (95% CI `[+0.0363, +0.0644]`, $p_{\text{Holm}} = 0.000800$, sig=`True`)
- **Swin-Tiny:**
  - `sac_b0p2` vs `pgd_at` (`cosine_sim`, N=600): diff = `+0.0146` (95% CI `[+0.0040, +0.0253]`, $p_{\text{Holm}} = 0.024796$, sig=`True`)
  - `sac_b0p2` vs `pgd_at` (`spearman_rho`, N=600): diff = `+0.0022` (95% CI `[-0.0151, +0.0196]`, $p_{\text{Holm}} = 0.800820$, sig=`False`)
  - `sac_b0p2` vs `pgd_at` (`top20_iou`, N=600): diff = `-0.0123` (95% CI `[-0.0251, +0.0006]`, $p_{\text{Holm}} = 0.186882$, sig=`False`)
  - `sac_b0p2` vs `pgd_at` (`delta_auc`, N=600): diff = `+0.0068` (95% CI `[-0.0058, +0.0194]`, $p_{\text{Holm}} = 0.587342$, sig=`False`)
  - `sac_b0p2` vs `trades` (`delta_auc`, N=600): diff = `+0.1282` (95% CI `[+0.1084, +0.1478]`, $p_{\text{Holm}} = 0.000600$, sig=`True`)
  - `sac_b0p2` vs `mart` (`delta_auc`, N=600): diff = `+0.1504` (95% CI `[+0.1300, +0.1705]`, $p_{\text{Holm}} = 0.000600$, sig=`True`)