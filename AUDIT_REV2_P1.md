# Revision-2 — Priority 1 Forensic Audit: Official AutoAttack Anomaly

**Branch:** `revision-2`  
**Scope:** Strictly Priority 1 code & log audit of the Official Standard AutoAttack anomalies (`eps=0.03`, `N=500`, Intel Natural Scenes):
- **ConvNeXt-Tiny (Seed 0):** Official AA `PGD-AT = 32.40%` vs `SAC (beta=0.2) = 67.00%`, whereas S6 Reduced-AA Seed 0 reported `67.10%` vs `67.00%`.
- **Swin-Tiny (Seed 0):** Official AA `PGD-AT = 6.40%` and `SAC (beta=0.2) = 6.80%`, whereas S6 Reduced-AA Seed 0 reported `37.80%` and `36.90%`.

---

## 1. Seven-Axis Code Audit (`kaggle_revision/job4_official_autoattack.py` & `job2_complete_s6_and_val_beta.py`)

| Axis | Audited Code Locations | Finding | Evidence |
| :--- | :--- | :--- | :--- |
| **1. Normalization inside attacked model** | `job4_official_autoattack.py:54-66, 155` | **No bug** | `tf_01` applies only `Resize((224,224)) + ToTensor()` (`[0, 1]`); `PixelSpaceNormalizedWrapper` applies `(x_01.float() - mean) / std` inside `autocast(enabled=False)`. Since $\sigma_c > 0$, $\operatorname{sign}(\nabla_{x_{01}}\mathcal{L}) = \operatorname{sign}(\nabla_{x_{\text{norm}}}\mathcal{L})$. Empirically verified: 5 of 8 runs (`ConvNeXt TRADES/MART/SAC`, `Swin TRADES/MART`) match S6 within `0.0–1.0 pp`, and every `*_aa.log` confirms `max Linf perturbation: 0.03000, nan in tensor: 0, max: 1.00000, min: 0.00000`. |
| **2. `model.eval()` state** | `job4_official_autoattack.py:189` | **No bug** | `wrapped = PixelSpaceNormalizedWrapper(base).to(device).float().eval()` recursively disables dropout (`drop_rate=0.2`) across all submodules. `AutoAttack` never toggles `.train()`. |
| **3. FP16 → FP32 upcast** | `job4_official_autoattack.py:188`; `job2_complete_s6_and_val_beta.py:760`; `wave1_batch_a_defenses.py:1240` | **Not the cause** | The 4 anomalous/Seed-0 PGD-AT & SAC checkpoints saved by Job 2 were stored in **native FP32** (`v.detach().cpu().float()`), whereas TRADES/MART checkpoints from Wave 1 Batch-A/B were stored in FP16 and upcast to FP32 — yet TRADES/MART did **not** collapse (`69.4%`, `70.4%`, `60.6%`, `60.8%`). |
| **4. Batch handling** | `job4_official_autoattack.py:220-221` | **No bug** | `bs=50` (ConvNeXt) / `bs=32` (Swin), `shuffle=False`, independent single-GPU processes. Both architectures use LayerNorm (no BatchNorm batch-size coupling). Target-class counts properly clamped to $K-1=5$ (`apgd_targeted.n_target_classes = 5`, `fab.n_target_classes = 5`). |
| **5. Data subset** | `job4_official_autoattack.py:136-147, 191-195` | **No bug** | Class-stratified `N=500` (`seed=42`, 84/84/83/83/83/83 per class) from Intel `seg_test` (3,000 images); clean accuracies on all 5 non-anomalous runs match S6 (`N=1,000`) within `0.2–1.0 pp`. |
| **6. Checkpoint loading & path discovery** | `job4_official_autoattack.py:100-113, 188, 249` | **Two audit defects fixed** | (a) `load_state_dict(..., strict=False)` silently ignores missing/unexpected keys; (b) `discover_files()` picks first `rglob` match without checking duplicates or logging full path, SHA-256, or on-disk dtype. Both are fixed (`strict=True`, full provenance logging) in `rev2_p1_official_aa_3seeds.py`. |
| **7. Cross-run checkpoint provenance mismatch (S6 vs Job 4)** | `results/s6_aa_intel_*_seed0.json` vs `job2_complete_s6_and_val_beta.py:256-329, 755-761` vs `wave1_batch_a_defenses.py:1036-1272` | **Confirmed mismatch** | S6 Seed 0 for `pgd_at` & `sac_b0p2` evaluated in-memory 2-GPU `DataParallel` (`num_workers=0`) retraining (`reproduced_exact_3ep_from:...`, not saved to disk). Job 4 evaluated **separate** 1-GPU (`num_workers=2`) FP32 checkpoints retrained and saved by Job 2 (`rev1-job2-s6-val-beta`). Job 4's `convnext_tiny_pgd_at_seed0` had Clean `93.40%` (matching Job 2 `val_clean=94.15%`, vs S4 `92.00%` / S6 `92.50%`), proving it loaded a different SGD trajectory! |

---

## 2. Scientific Root Cause Evidence Already Present in Repo Logs

Every single anomalous run exhibits the exact signature of **weak-adversary / catastrophic overfitting under 2-step PGD training with large step size $\alpha = 2.5\varepsilon / 2 = 0.0375 = 1.25\varepsilon$** (`wave1_batch_a_defenses.py:537`, `job2_complete_s6_and_val_beta.py:222`):

| Model | Defense | Source Log | Clean | FGSM ($\varepsilon=.03$) | PGD-10 ($\varepsilon=.03$) | FGSM − PGD-10 Gap | S6 APGD-CE (25-step) | Official APGD-CE (100-step) | Official AA (Std) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **ConvNeXt-Tiny** | PGD-AT Seed 0 | S4 / S6 (DataParallel) | 92.0% / 92.5% | 73.0% | 67.5% / 68.6% | +5.5 pp | 67.3% | — | — |
| **ConvNeXt-Tiny** | PGD-AT Seed 0 | Job 2 → Job 4 (1-GPU ckpt) | **93.4%** (val 94.2%) | — | *(val 69.0%)* | — | — | **35.6%** | **32.4%** *(Square warn -0.4%)* |
| **ConvNeXt-Tiny** | PGD-AT Seed 1 | S4 / Job 2 S6 | **93.4%** | **83.1%** | 63.9% / 63.8% | **+19.1 pp** | 58.8% | — | — |
| **ConvNeXt-Tiny** | PGD-AT Seed 2 | S4 / Job 2 S6 | 91.8% | 73.1% | 67.7% | +5.4 pp | 66.2% | — | — |
| **ConvNeXt-Tiny** | SAC Seed 0 | Job 2 → Job 4 | 92.6% (val 92.4%) | *(S4: 73.1%)* | *(val 71.3%)* | *(S4: +5.3 pp)* | 67.2% | **68.0%** | **67.0%** |
| **ConvNeXt-Tiny** | SAC Seed 1 | Job 2 S6 | **93.3%** | *(S4: 73.6%)* | **56.2%** | — | 55.2% | — | — |
| **ConvNeXt-Tiny** | TRADES / MART S0 | Wave 1 → Job 4 | 88.0% / 86.0% | 72.6% / 72.8% | 70.4% / 71.2% | +2.2 / +1.6 pp | 70.6% / 71.5% | 70.2% / 71.8% | 69.4% / 70.4% |
| **Swin-Tiny** | PGD-AT S0/S1/S2 | S4 / Job 2 → Job 4 (S0) | **93.6–94.0%** (J4: 93.2%) | **83.0–85.1%** | 45.6–51.0% | **+33.5 to +37.7 pp** | 42.7–45.4% | **11.0%** (S0) | **6.4%** (S0) |
| **Swin-Tiny** | SAC S0/S1/S2 | S4 / Job 2 → Job 4 (S0) | **93.6–93.9%** (J4: 92.8%) | **83.0–85.1%** | 43.9–50.7% | **+34.4 to +39.1 pp** | 41.1–44.5% | **11.4%** (S0) | **6.8%** (S0) |
| **Swin-Tiny** | TRADES / MART S0 | Wave 1 → Job 4 | 84.8% / 79.6% | 66.0% / 64.5% | 63.3% / 62.6% | +2.7 / +1.9 pp | 62.7% / 62.8% | 61.6% / 62.8% | 60.6% / 60.8% |

**Key Diagnostic Conclusions (to be confirmed across all 3 seeds on Kaggle):**
1. **No bug in `PixelSpaceNormalizedWrapper`, `model.eval()`, FP32 upcast, batching, or `N=500` subset.**
2. **Swin-Tiny collapse (`~6%`) is almost certainly real** — all 6 Swin PGD-AT/SAC seeds already exhibit a massive `+33.5 to +39.1 pp` FGSM–PGD-10 gap under 2-step PGD ($\alpha=1.25\varepsilon$), whereas TRADES/MART on Swin stay smooth (`+1.9 to +2.7 pp` gap, `~60.7%` Official AA).
3. **ConvNeXt-Tiny PGD-AT (`32.40%`) vs SAC (`67.00%`) at Seed 0 is very likely stochastic onset of weak-adversary overfitting across trajectories** (notice `PGD-AT` Seed 1 in S4 and `SAC` Seed 1 in Job 2 S6 *both* entered the same `~93.3–93.4%` high-clean / lower-robust regime, and Job 4's ConvNeXt PGD-AT Seed 0 triggered AutoAttack's own Square Attack gradient-masking warning `-0.40%`).

---

## 3. Priority 1 Kaggle Verification Suite Prepared

Created `kaggle_revision/rev2_p1_official_aa_3seeds.py` packaged into two `<= 8 h` dual-T4 resumable notebooks:
- **`kaggle_revision/rev2_p1a_convnext_s01.ipynb`** (`--preset p1a --budget_minutes 460`): ConvNeXt-Tiny `{pgd_at, sac_b0p2}` × Seeds `{0, 1}` (4 units, `~5.5–7.4 h` on 2× T4) + optional 15-min deterministic Seed-0 retrain `APGD-CE(100)` diagnostic.
- **`kaggle_revision/rev2_p1b_convnext_s2_swin_s012.ipynb`** (`--preset p1b --budget_minutes 460`): ConvNeXt-Tiny Seed 2 + Swin-Tiny Seeds `{0, 1, 2}` × `{pgd_at, sac_b0p2}` (8 units, `~5.0–6.5 h` on 2× T4).

Every unit enforces `strict=True`, logs full path + SHA-256 + on-disk tensor dtypes, verifies `eval()` / FP32 / wrapper normalization parity (`< 1e-4`), runs same-checkpoint pre-AA diagnostics (`Clean`, `FGSM`, `PGD-10`, `25-step APGD-CE`, `Unbounded PGD-0.50`, `FGSM-PGD10 gap`) on the exact `N=500` subset, and then runs official `AutoAttack(version='standard', eps=0.03)`.

---

## 4. Priority 1 Kaggle Results Verdict (12/12 Units Completed, Zero Bugs)

**Execution:** `rev2_p1a_convnext_s01.ipynb` (`560.07 min` = `9.33 h` wall) + `rev2_p1b_convnext_s2_swin_s012.ipynb` (`485.72 min` = `8.10 h` wall) on Kaggle 2× Tesla T4 (`PyTorch 2.11.0+cu130`, `timm 1.0.30`). All 12/12 units trained cleanly from S1 clean checkpoints in native FP32 (`num_workers=0`, `strict=True`, `all_modules_eval=True`, `all_params_fp32=True`, `wrapper_vs_manual_norm_max_logit_diff=0.0`, `max_linf=0.03000`, `nan_count=0`, `Unb0.5=0.00%`, zero AutoAttack warnings).

### Verdict: **NO CODE BUG FOUND — Both Anomalies Are Real Weak-Adversary Overfitting Under 2-Step PGD ($\alpha=1.25\varepsilon$)**

| Model | Defense | Seed | Clean | FGSM (.03) | PGD-10 (.03) | FGSM−PGD10 | APGD-CE (25) | Official APGD-CE (100) | APGD-T | FAB-T | **Official AA (Std)** |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **ConvNeXt-Tiny** | **PGD-AT ($\beta=0.0$)** | 0 | 92.40% | 71.80% | 66.40% | +5.40 pp | 65.60% | 65.60% | 65.00% | 65.00% | **65.00%** |
| **ConvNeXt-Tiny** | **PGD-AT ($\beta=0.0$)** | 1 | 93.40% | **82.80%** | 64.40% | **+18.40 pp** | 56.80% | **33.20%** | 28.00% | 26.40% | **26.40%** |
| **ConvNeXt-Tiny** | **PGD-AT ($\beta=0.0$)** | 2 | 93.40% | 72.80% | 67.00% | +5.80 pp | 65.80% | 65.80% | 65.80% | 65.80% | **65.80%** |
| *ConvNeXt-Tiny* | *PGD-AT Mean ± SD (`ddof=0`)* | *n=3* | *93.07 ± 0.47%* | *75.80 ± 4.97%* | *65.93 ± 1.11%* | *+9.87 pp* | *62.73 ± 4.20%* | *54.87 ± 15.32%* | *52.93%* | *52.40%* | ***52.40 ± 18.39%*** *(sample SD 22.52%)* |
| **ConvNeXt-Tiny** | **SAC ($\beta=0.2$)** | 0 | 91.40% | 72.40% | 68.00% | +4.40 pp | 67.20% | 66.80% | 66.20% | 66.20% | **66.20%** |
| **ConvNeXt-Tiny** | **SAC ($\beta=0.2$)** | 1 | 93.60% | 74.80% | 70.20% | +4.60 pp | 68.20% | 68.20% | 67.80% | 67.80% | **67.80%** |
| **ConvNeXt-Tiny** | **SAC ($\beta=0.2$)** | 2 | 93.80% | 74.60% | 69.60% | +5.00 pp | 68.60% | 68.60% | 68.40% | 68.40% | **68.40%** |
| *ConvNeXt-Tiny* | *SAC Mean ± SD (`ddof=0`)* | *n=3* | *92.93 ± 1.09%* | *73.93 ± 1.09%* | *69.27 ± 0.93%* | *+4.67 pp* | *68.00 ± 0.59%* | *67.87 ± 0.77%* | *67.47%* | *67.47%* | ***67.47 ± 0.93%*** *(sample SD 1.14%)* |
| **Swin-Tiny** | **PGD-AT ($\beta=0.0$)** | 0 | 93.60% | 81.60% | 51.20% | +30.40 pp | 42.60% | 13.60% | 9.40% | 8.20% | **8.20%** |
| **Swin-Tiny** | **PGD-AT ($\beta=0.0$)** | 1 | 93.40% | 83.40% | 48.00% | +35.40 pp | 42.00% | 10.60% | 8.00% | 7.20% | **7.20%** |
| **Swin-Tiny** | **PGD-AT ($\beta=0.0$)** | 2 | 93.60% | 83.40% | 51.80% | +31.60 pp | 42.20% | 8.40% | 6.00% | 4.20% | **4.20%** |
| *Swin-Tiny* | *PGD-AT Mean ± SD (`ddof=0`)* | *n=3* | *93.53 ± 0.09%* | *82.80 ± 0.85%* | *50.33 ± 1.67%* | *+32.47 pp* | *42.27 ± 0.25%* | *10.87 ± 2.13%* | *7.80%* | *6.53%* | ***6.53 ± 1.70%*** *(sample SD 2.08%)* |
| **Swin-Tiny** | **SAC ($\beta=0.2$)** | 0 | 93.20% | 84.40% | 47.20% | +37.20 pp | 40.20% | 9.80% | 5.80% | 4.80% | **4.80%** |
| **Swin-Tiny** | **SAC ($\beta=0.2$)** | 1 | 93.80% | 83.20% | 48.80% | +34.40 pp | 41.60% | 10.20% | 4.80% | 3.60% | **3.60%** |
| **Swin-Tiny** | **SAC ($\beta=0.2$)** | 2 | 94.00% | 82.20% | 52.20% | +30.00 pp | 42.20% | 10.80% | 7.80% | 6.80% | **6.80%** |
| *Swin-Tiny* | *SAC Mean ± SD (`ddof=0`)* | *n=3* | *93.67 ± 0.34%* | *83.27 ± 0.90%* | *49.40 ± 2.08%* | *+33.87 pp* | *41.33 ± 0.84%* | *10.27 ± 0.41%* | *6.13%* | *5.07%* | ***5.07 ± 1.32%*** *(sample SD 1.62%)* |

**Key Takeaways:**
1. **ConvNeXt-Tiny PGD-AT exhibits stochastic 1-of-3-seed weak-adversary collapse:** Seeds 0 & 2 hold `65.00%` and `65.80%` (nearly matching SAC's `66.20%`, `67.80%`, `68.40%`), while Seed 1 collapses to `26.40%` (with `FGSM=82.80%`, `+18.40 pp` FGSM−PGD-10 gap, and `8×` higher attribution drift `reg_loss=0.04999` vs `0.006`). In Revision-1 Job 2 (`num_workers=2`), Seed 0 hit this same collapsed basin (`32.40%`). Thus the `67.00% vs 32.40%` single-seed contrast **does NOT hold across seeds** (`+1.2 pp` on S0, `+41.4 pp` on S1, `+2.6 pp` on S2; 3-seed paired $t$-test $p > 0.25$) and **must be dropped from the Abstract**.
2. **Swin-Tiny collapses consistently across 6/6 seeds (`6.53 ± 1.70%` PGD-AT, `5.07 ± 1.32%` SAC):** Every single Swin seed shows a `+30.0 to +37.2 pp` FGSM−PGD-10 gap and collapses immediately under **100-step untargeted `APGD-CE`** (`42%` at 25 steps → `8.4–13.6%` at 100 steps), NOT under Square-5000 (`0.00%` Square drop across all 12/12 runs).

---

## 5. Defended Checkpoint-Set Provenance Across Manuscript Tables (Additional Instruction #1)

Because Revision-2 Priority 1 (`rev2_p1a`, `rev2_p1b`) retrained all 12 ConvNeXt/Swin PGD-AT & SAC models in native FP32 (`num_workers=0`, deterministic per-seed RNG) from S1 clean checkpoints rather than reusing Wave-1/Job-2 defended weights, the defended tables currently come from **four distinct checkpoint sets**:

| Manuscript Table / Figure | Defenses Covered | Exact Checkpoint Set Used | On-Disk Precision | Known Provenance / Consistency Notes |
| :--- | :--- | :--- | :--- | :--- |
| **Table 7** (S4/S5 CAM Drift & Post-Defense Prob-Blur $\Delta\text{AUC}$, `N=200/seed`, 3 seeds) | PGD-AT, SAC ($\beta\in\{.05,.1,.2\}$), TRADES ($\beta=6$), MART ($\beta=5$) | **Set A:** Wave 1 Batch-A/B (`wave1_batch_a_defenses.py`, 2-GPU `DataParallel`, `num_workers=0`) | FP16-serialized → upcast to FP32 | ResNet-50 `beta=0.0` Seed 2 per-image arrays backfilled in Rev-1 Job 2. |
| **Table 8** (S6 Reduced AutoAttack `25`-step / `120`-q, `N=1,000`, 36/36 units) | PGD-AT, SAC ($\beta=0.2$), TRADES ($\beta=6$), MART ($\beta=5$) | **Mixed:**<br>• TRADES/MART: **Set A** (Wave 1 Batch-A/B saved `.pth`)<br>• PGD-AT/SAC Seed 0: **Set B** (Wave 2 Option B in-memory 2-GPU retrains, not saved)<br>• PGD-AT/SAC Seeds 1–2: **Set C** (Rev-1 Job 2 1-GPU `num_workers=2` retrains) | Set A: FP16→FP32;<br>Sets B/C: native FP32 | Explains why S6 Seed 0 ConvNeXt PGD-AT (`67.1%`) differed from Job 4 Seed 0 (`32.4%`, Set C). |
| **Table 10 / Fig. 9(a)** (Matched TRADES/MART Frontier, Logit-$\Delta\text{AUC}$, ROAD, Seed-0 Official AA) | PGD-AT, SAC ($\beta=0.2$), TRADES ($\beta\in\{1,2,6\}$), MART ($\beta\in\{2,5\}$), ALP | **Mixed:**<br>• TRADES-6/MART-5: **Set A** (Wave 1 Batch-A/B)<br>• Seed-0 PGD-AT/SAC Logit/ROAD & Rev-1 Official AA: **Set C** (Rev-1 Job 2 saved FP32 Seed-0 `.pth`)<br>• TRADES-1/2 & MART-2 frontier: **Set D** (Rev-1 Job 3 transient retrains)<br>• ALP: **Set E** (Rev-1 Job 5 transient retrains) | Set A: FP16→FP32;<br>Sets C/D/E: native FP32 | Set C Seed 0 ConvNeXt PGD-AT hit the collapsed basin (`32.4%`), whereas Set F (below) hit collapse on Seed 1 (`26.4%`). |
| **Rev-2 Priority 1** (3-Seed Official Standard AutoAttack `N=500`, 12/12 units) | ConvNeXt & Swin × {PGD-AT, SAC ($\beta=0.2$)} × Seeds `{0,1,2}` | **Set F:** Rev-2 Priority 1 (`rev2_p1a` / `rev2_p1b`, 1-GPU `num_workers=0`, saved to `/kaggle/working/checkpoints/*_fp32.pth`) | **Native FP32 end-to-end** (`upcast_from_fp16=False`) | Single consistent native-FP32 checkpoint set across all 3 seeds; Priority 2(c) (`rev2_p2_eval_reanalysis.ipynb`) evaluates full CAM stability + multi-probe (VG-LayerCAM, Grad-CAM, HiResCAM) Prob/Logit/Mean/ROAD directly on **Set F** + **Set A** (TRADES/MART) so we can compare old vs. P1-unified numbers side by side before finalizing Priority 3 tables. |


