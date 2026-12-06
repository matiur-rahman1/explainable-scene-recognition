# Final Claim & Audit Verification (`CLAIM_CHECK.md`)

| Claim / Check | Evidence Source | Verification Status |
| :--- | :--- | :---: |
| 6-architecture 3-seed Intel clean benchmark (`N=3,000`) + 15 McNemar Holm tests | `s1_train_full_intel_6models_summary.json`, `tab1`, `tab2` | **PASS** |
| Canonical 5-prompt `clip_zeroshot` (`92.70%` clean) consistent across `S1-train`, `S1b`, `S2`, `S7` | `s1_pgd`, `s2_autoattack`, `s7_xai` | **PASS** |
| Strict-FP32 undefended AutoAttack (`0.00%` all 6 models, zero gradient masking) | `s2_autoattack_summary.json`, `tab5` | **PASS** |
| Session `S3` label-smoothing ablation (`alpha_ls=0.0`) confirms FGSM rebound persists without LS | `s3_ls_ablation_summary.json`, `tab5`, `fig1` | **PASS** |
| `VG-LayerCAM` #1 on `Swin-Tiny` (Intel `N=1,000` & SUN397 `N=500`, `p_Holm < 0.001`) and `ConvNeXt-Tiny` (Intel) | `s7_xai_summary.json`, `s8_sun397_summary.json`, `s9_bootstrap_tests.csv` | **PASS** |
| GAP--Linear analytical identity (`Grad-CAM = HiResCAM = XGrad-CAM`) proved & verified | Section 3.2 Remark, `tab3` | **PASS** |
| Three mechanistic diagnostics passed (Adebayo 3/3, Swin Stages 2–4, CLIP `|A|` gate `+0.1647`) | `s7_xai_diagnostics_intel_seed0.json`, `tab4`, `fig3` | **PASS** |
| Honest XAI scope boundaries reported (`HiResCAM` #1 on `EfficientNet-B0`; signed `Grad-CAM` #1 on `CLIP`) | Section 5.2, Section 6, `tab3`, `fig2` | **PASS** |
| `SAC-PGD-AT` beats `PGD-AT` on CAM stability (`ResNet-50`, `ConvNeXt-Tiny`, `Swin-Tiny` Cosine) & cuts ConvNeXt IoU std `66x` | `s4_sac_summary.json`, `s9_bootstrap_tests.csv`, `tab6`, `fig5` | **PASS** |
| `TRADES`/`MART` post-defense XAI collapse (`-32%` to `-70%`) vs `SAC-PGD-AT` Pareto frontier (`1.6x–3.4x` higher `dAUC`, `p_Holm < 0.001`) | `s4_sac_summary.json`, `s5_baselines_summary.json`, `s9_bootstrap_tests.csv`, `fig4` | **PASS** |
| Complete `12/12` strict-FP32 defended AutoAttack matrix (`24` units, zero gradient masking) | `s6_defended_autoattack_summary.json`, `tab7`, `fig4` | **PASS** |
| Honest `SUN397-100` defense scope boundary reported (`ConvNeXt-Tiny` bimodal phase transition; fixed `beta=0.1` does not beat `PGD-AT`) | `s8_sun397_summary.json`, `tab8`, `fig6`, Section 5.6 & 6.2 | **PASS** |
| Automated `NUMBER_CHECK.csv` verification | `58/58` exact JSON matches | **PASS** |
| LaTeX integrity (`\ref`, `\cite`, `\includegraphics`, braces/envs, zero MD leaks) | `undef_refs=0`, `undef_cites=0`, `missing_imgs=0`, `env_issues=0`, `md_leaks=0` | **PASS** |
| Elsevier Highlights (`<= 85` chars per bullet) | `5` bullets, `0` over limit | **PASS** |
| Banned AI-cliché scan & self-plagiarism check vs `README.md` | `cliche_hits=0`, 7-gram overlap `0.05%` | **PASS** |