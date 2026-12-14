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
