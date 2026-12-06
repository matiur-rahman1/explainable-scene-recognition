# Kaggle Revision-1 Execution Guide (`README_KAGGLE.md`)

All GPU work for **Revision 1** runs on **Kaggle (`GPU T4 x2`, 14.5 GB VRAM per GPU)** inside `<= 20 h` total weekly GPU quota, split into 5 independent, resumable notebooks of `<= 7.5 h` each. Every notebook is **100% self-contained** (no `git clone` required!) and runs two independent parallel processes on `cuda:0` and `cuda:1` in **strict FP32**.

---

## Execution Priority & Budget Overview

| Priority | Notebook (`kaggle_revision/`) | Goal | Expected Wall Time (2× T4) | Time-Box Guard | Output Archive to Download |
| :---: | :--- | :--- | :---: | :---: | :--- |
| **1 (Run First)** | `job1_eval_diagnostics.ipynb` | Eval-only: exact `timm` tags + Swin sign-cancellation across Stages 1–4, per-seed XAI (`S0,S1,S2`), post-defense **Logit Ins/Del + Mean-baseline + ROAD**, **Eigen-CAM / Ablation-CAM / FullGrad**, 4-depth **Adebayo for ALL baselines**, **VG-LayerCAM ablation**, **FGSM loss-line plot** | **2.0–3.0 h** | 4.5 h (`270m`) | `/kaggle/working/rev1_job1_results.zip` |
| **2** | `job2_complete_s6_and_val_beta.ipynb` | Strict **validation-only** SAC $\beta$ selection + complete ALL 12 defended Reduced-AutoAttack cells to **3/3 seeds (`36/36`)** + `ResNet-50 PGD-AT seed2` per-image backfill | **4.5–6.5 h** | 7.5 h (`450m`) | `/kaggle/working/rev1_job2_results.zip` |
| **3** | `job3_trades_mart_frontier.ipynb` | **TRADES $\beta \in \{1, 2, 6\}$** & **MART $\beta \in \{2, 5\}$** on ConvNeXt-Tiny & Swin-Tiny (3 seeds, matched clean-accuracy/robustness frontier + Logit/Mean/Prob faithfulness); ResNet-50 if time remains | **6.0–7.5 h** | 7.5 h (`450m`) | `/kaggle/working/rev1_job3_results.zip` |
| **4** | `job4_official_autoattack.ipynb` | **Official `autoattack` (`version='standard'`: APGD-CE, APGD-T, FAB-T, Square-5000)** on `N=500`, `eps=0.03`, ConvNeXt-Tiny & Swin-Tiny defended models (Seed 0 guaranteed first, then Seeds 1–2) | **2.5–4.0 h** | 4.5 h (`270m`) | `/kaggle/working/rev1_job4_results.zip` |
| **5 (Lowest Priority)** | `job5_extra_dataset_and_alp.ipynb` | **Adversarial Logit Pairing (ALP)** on Intel ConvNeXt-Tiny + **Extra Scene Dataset** (NWPU-RESISC45 / AID aerial or fallback MIT Indoor-67: 6 configs × 3 seeds + XAI + ConvNeXt/Swin defenses) | **6.0–7.5 h** | 7.5 h (`450m`) | `/kaggle/working/rev1_job5_results.zip` |

> **Total Core Budget (Jobs 1–4):** ~15–20 GPU hours (fits comfortably inside Kaggle's 30 h/week quota). Run **Job 1 → Job 2 → Job 3 → Job 4** first; run **Job 5** only if weekly GPU quota remains.

---

## Exact Click-by-Click Kaggle Steps (For Each Job)

### Step A — Upload & Configure Notebook
1. Go to **Kaggle → Code → New Notebook**.
2. Click **File → Import Notebook** and select `kaggle_revision/job1_eval_diagnostics.ipynb` (start with Job 1).
3. In the right-hand **Notebook Options** sidebar:
   - **Accelerator:** select **`GPU T4 x2`** (mandatory for 2-GPU parallel speed).
   - **Internet:** toggle **ON** (needed for pinned `pip install` and official `autoattack` / dataset download).
   - **Persistence:** select **Files only** (optional; zip is saved in `/kaggle/working`).

### Step B — Attach Required Input Datasets (`+ Add Input` in right sidebar)
- **For Job 1, Job 2, Job 3, Job 4:**
  1. `puneet6060/intel-image-classification` (Intel Natural Scenes; auto-downloaded via `kagglehub` if omitted).
  2. **Your earlier S1 clean checkpoints dataset(s)** containing `best_{resnet50,efficientnet_b0,convnext_tiny,swin_tiny,clip_linear}_intel_seed{0,1,2}.pth` *(from `S1-train-a` and `S1-train-b`)*.
  3. **Your earlier S4/S5 defended checkpoints dataset(s)** containing `best_{resnet50,convnext_tiny,swin_tiny}_{sac_beta*,trades,mart}_intel_seed{0,1,2}.pth` *(from `Wave1-BatchA` / `Wave2-OptionB`; Job 2 also accepts your existing `s6_aa_intel_*.json` dataset to auto-skip the 24 already-completed S6 units!)*.
- **For Job 5 (additional dataset):**
  4. Attach **ONE** extra scene dataset in priority order:
     - Priority 1 (Aerial — supports remote-sensing/aerial claims!): **NWPU-RESISC45** (search Kaggle Datasets for `nwpu-resisc45`, 45 class folders) OR **AID** (`aid-scene-classification-datasets`, 30 class folders).
     - Fallback: **MIT Indoor-67** (67 class folders).

### Step C — Run in Background (Never Lose Progress!)
1. Click **Save Version** (top right) → choose **Save & Run All (Commit)** → click **Save**.
2. You can close the browser tab — Kaggle runs up to 12 hours unattended, and our time-box guard stops cleanly before timeout and zips all completed JSONs!
3. If a job ever stops early at the time guard, simply attach its output version as an Input Dataset in a fresh run and click **Save & Run All** again — every finished unit is automatically skipped!

### Step D — Download & Ingest Back Into Local Repo
1. Open the finished Kaggle Version → **Output** tab → download `rev1_job<k>_results.zip`.
2. Copy `rev1_job<k>_results.zip` directly into `C:\Projects\explainable-scene-recognition\results\`.
3. Tell Antigravity **"Job <k> uploaded"** (or run `python scripts/ingest_revision_jobs.py` locally) — we will automatically extract, inspect, regenerate all tables/figures, show you the exact summary, and update the manuscript + `REVISION_REPORT.md`!
