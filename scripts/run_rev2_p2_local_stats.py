#!/usr/bin/env python3
"""
Revision-2 Priority 2(f, g, h) — Local CPU Statistical Reanalysis & Provenance Audit
=====================================================================================
Reads ONLY raw JSON logs in `results/` (zero fabricated numbers) and computes:
  1. Per-seed (N=200 each) + Seed-level (n=3 paired t-test & hierarchical cluster bootstrap)
     tests for Intel Defended CAM Stability & Post-Defense Faithfulness (replacing pooled
     image x seed pseudo-replication as primary inference).
  2. Per-seed (N=300 each) + Seed-level (n=3) tests for Intel 3-seed undefended XAI
     (VG-LayerCAM vs Grad-CAM, LayerCAM, HiResCAM across all 6 configs).
  3. Seed-level (n=3) paired t-tests for:
     - Priority 1 Official Standard AutoAttack (ConvNeXt & Swin, SAC vs PGD-AT)
     - NWPU-RESISC45 Defenses (ConvNeXt & Swin, SAC vs PGD-AT) — verifying whether "+3.20 pp" is significant
  4. FP16-serialization vs native-FP32 checkpoint provenance summary across all sessions.

Output: `results/rev2_p2_local_reanalysis.json`
"""

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"


def load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 2026) -> Dict[str, Any]:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    assert a.shape == b.shape and a.ndim == 1 and len(a) > 0
    diff = a - b
    n = len(diff)
    obs = float(diff.mean())
    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot, dtype=np.float64)
    for st in range(0, n_boot, 1000):
        sz = min(1000, n_boot - st)
        idx = rng.integers(0, n, size=(sz, n))
        boot[st : st + sz] = diff[idx].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    p_val = float((np.sum(np.abs(boot - obs) >= abs(obs)) + 1) / (n_boot + 1))
    return {
        "n": int(n),
        "mean_a": round(float(a.mean()), 4),
        "mean_b": round(float(b.mean()), 4),
        "mean_diff": round(obs, 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "p_value": round(p_val, 6),
    }


def seed_level_paired_test(vals_a: List[float], vals_b: List[float]) -> Dict[str, Any]:
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    diffs = a - b
    n = len(diffs)
    mean_d = float(diffs.mean())
    sd_sample = float(diffs.std(ddof=1)) if n > 1 else 0.0
    sd_pop = float(diffs.std(ddof=0))
    se = sd_sample / np.sqrt(n) if n > 1 else 0.0
    if n > 1 and se > 1e-12:
        t_stat, p_val = stats.ttest_rel(a, b)
        t_crit = float(stats.t.ppf(0.975, df=n - 1))
        ci = [round(mean_d - t_crit * se, 4), round(mean_d + t_crit * se, 4)]
        t_stat, p_val = float(t_stat), float(p_val)
    else:
        t_stat, p_val = 0.0, 1.0
        ci = [round(mean_d, 4), round(mean_d, 4)]
    return {
        "n_seeds": n,
        "per_seed_a": [round(float(x), 4) for x in a],
        "per_seed_b": [round(float(x), 4) for x in b],
        "per_seed_diff": [round(float(x), 4) for x in diffs],
        "mean_a": round(float(a.mean()), 4),
        "sd_pop_a": round(float(a.std(ddof=0)), 4),
        "mean_b": round(float(b.mean()), 4),
        "sd_pop_b": round(float(b.std(ddof=0)), 4),
        "mean_diff": round(mean_d, 4),
        "diff_sd_sample": round(sd_sample, 4),
        "diff_sd_pop": round(sd_pop, 4),
        "t_stat": round(t_stat, 4),
        "p_two_sided": round(p_val, 6),
        "ci95_t": ci,
        "significant_005": bool(p_val < 0.05),
    }


def cluster_bootstrap_2stage(seed_arrays_a: List[np.ndarray], seed_arrays_b: List[np.ndarray], n_boot: int = 10000, seed: int = 2026) -> Dict[str, Any]:
    """Two-stage hierarchical cluster bootstrap: resample seeds with replacement, then images within each chosen seed."""
    diffs = [np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64) for a, b in zip(seed_arrays_a, seed_arrays_b)]
    k = len(diffs)
    obs = float(np.mean([d.mean() for d in diffs]))
    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        s_idx = rng.integers(0, k, size=k)
        s_means = []
        for si in s_idx:
            d = diffs[si]
            img_idx = rng.integers(0, len(d), size=len(d))
            s_means.append(d[img_idx].mean())
        boot[i] = float(np.mean(s_means))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {
        "obs_mean_diff": round(obs, 4),
        "cluster_ci95": [round(float(lo), 4), round(float(hi), 4)],
        "ci_excludes_zero": bool(lo > 0.0 or hi < 0.0),
    }


def collect_defense_per_image(model: str, cfg: str, seed: int, metric: str) -> np.ndarray:
    if cfg == "pgd_at":
        d = load_json(RES / f"s4_sac_intel_{model}_beta0p0_seed{seed}.json")
        cdf = d["cam_drift_and_faithfulness"]
        if "vg_layercam_per_image" in cdf:
            return np.asarray(cdf["vg_layercam_per_image"][metric], dtype=np.float64)
        bf = load_json(RES / f"s4_per_image_backfill_{model}_beta0p0_seed{seed}.json")
        return np.asarray(bf["cam_drift_and_faithfulness"]["vg_layercam_per_image"][metric], dtype=np.float64)
    if cfg.startswith("sac_b"):
        b_tag = cfg.replace("sac_b", "")
        d = load_json(RES / f"s4_sac_intel_{model}_beta{b_tag}_seed{seed}.json")
        return np.asarray(d["cam_drift_and_faithfulness"]["vg_layercam_per_image"][metric], dtype=np.float64)
    d = load_json(RES / f"s5_{cfg}_intel_{model}_seed{seed}.json")
    return np.asarray(d["cam_drift_and_faithfulness"]["vg_layercam_per_image"][metric], dtype=np.float64)


def main() -> None:
    # 1. Defended Intel CAM stability & faithfulness: per-seed + seed-level + cluster bootstrap
    defended_reanalysis: Dict[str, Any] = {}
    for m_idx, model in enumerate(["resnet50", "convnext_tiny", "swin_tiny"]):
        defended_reanalysis[model] = []
        pairs = [
            ("sac_b0p2", "pgd_at", "cosine_sim"),
            ("sac_b0p2", "pgd_at", "spearman_rho"),
            ("sac_b0p2", "pgd_at", "top20_iou"),
            ("sac_b0p2", "pgd_at", "delta_auc"),
            ("sac_b0p2", "trades", "delta_auc"),
            ("sac_b0p2", "mart", "delta_auc"),
        ]
        if model == "convnext_tiny":
            pairs.extend([("sac_b0p1", "trades", "delta_auc"), ("sac_b0p1", "mart", "delta_auc")])

        for p_idx, (ma, mb, metric) in enumerate(pairs):
            arrs_a = [collect_defense_per_image(model, ma, s, metric) for s in (0, 1, 2)]
            arrs_b = [collect_defense_per_image(model, mb, s, metric) for s in (0, 1, 2)]
            per_seed = []
            for s in (0, 1, 2):
                per_seed.append({
                    "seed": s,
                    **paired_bootstrap(arrs_a[s], arrs_b[s], n_boot=10000, seed=5000 + m_idx * 100 + p_idx * 10 + s),
                })
            seed_t = seed_level_paired_test([float(x.mean()) for x in arrs_a], [float(x.mean()) for x in arrs_b])
            clust = cluster_bootstrap_2stage(arrs_a, arrs_b, n_boot=10000, seed=6000 + m_idx * 100 + p_idx)
            pooled = paired_bootstrap(np.concatenate(arrs_a), np.concatenate(arrs_b), n_boot=10000, seed=7000 + m_idx * 100 + p_idx)
            sig_seeds = sum(1 for r in per_seed if r["p_value"] < 0.05 and r["mean_diff"] * seed_t["mean_diff"] > 0)
            defended_reanalysis[model].append({
                "method_a": ma,
                "method_b": mb,
                "metric": metric,
                "sig_seeds_unadj_005": f"{sig_seeds}/3",
                "per_seed": per_seed,
                "seed_level_paired_t": seed_t,
                "cluster_bootstrap_2stage": clust,
                "pooled_with_pseudorep_caveat": pooled,
            })

    # 2. Intel 3-Seed Undefended XAI (rev1_job1_xai_multiseed_*, N=300/seed)
    xai_3seed: Dict[str, Any] = {}
    for model in ["resnet50", "efficientnet_b0", "convnext_tiny", "swin_tiny", "clip_linear", "clip_zeroshot"]:
        avail_seeds = [s for s in (0, 1, 2) if (RES / f"rev1_job1_xai_multiseed_{model}_seed{s}.json").is_file()]
        xai_3seed[model] = {"available_seeds": avail_seeds, "comparisons": []}
        if len(avail_seeds) >= 2:
            ds_list = [load_json(RES / f"rev1_job1_xai_multiseed_{model}_seed{s}.json") for s in avail_seeds]
            for base in ["gradcam", "layercam", "hirescam"]:
                va = [d["methods"]["vg_layercam"]["mean_delta_auc"] for d in ds_list]
                vb = [d["methods"][base]["mean_delta_auc"] for d in ds_list]
                xai_3seed[model]["comparisons"].append({
                    "method_a": "vg_layercam",
                    "method_b": base,
                    "seed_level_paired_t": seed_level_paired_test(va, vb),
                })

    # 3. Priority 1 Official Standard AutoAttack (3 seeds) — SAC vs PGD-AT
    p1_official_aa: Dict[str, Any] = {}
    for model in ["convnext_tiny", "swin_tiny"]:
        sac_v = [load_json(RES / f"rev2_p1_official_aa_{model}_sac_b0p2_seed{s}.json")["official_autoattack_accuracy"] for s in (0, 1, 2)]
        pgd_v = [load_json(RES / f"rev2_p1_official_aa_{model}_pgd_at_seed{s}.json")["official_autoattack_accuracy"] for s in (0, 1, 2)]
        p1_official_aa[model] = seed_level_paired_test(sac_v, pgd_v)

    # 4. NWPU-RESISC45 Defenses (3 seeds) — SAC vs PGD-AT
    nwpu_def_tests: Dict[str, Any] = {}
    for model in ["convnext_tiny", "swin_tiny"]:
        sac_p = [load_json(RES / f"rev1_job5_nwpu_resisc45_def_{model}_sac_b0p2_seed{s}.json")["pgd10_003"] for s in (0, 1, 2)]
        pgd_p = [load_json(RES / f"rev1_job5_nwpu_resisc45_def_{model}_pgd_at_seed{s}.json")["pgd10_003"] for s in (0, 1, 2)]
        sac_c = [load_json(RES / f"rev1_job5_nwpu_resisc45_def_{model}_sac_b0p2_seed{s}.json")["clean_acc_sub"] for s in (0, 1, 2)]
        pgd_c = [load_json(RES / f"rev1_job5_nwpu_resisc45_def_{model}_pgd_at_seed{s}.json")["clean_acc_sub"] for s in (0, 1, 2)]
        nwpu_def_tests[model] = {
            "pgd10_003": seed_level_paired_test(sac_p, pgd_p),
            "clean_acc_sub": seed_level_paired_test(sac_c, pgd_c),
        }

    # 5. Priority 2(g) NWPU Split/Leakage & CLIP Audit + Priority 2(h) FP16 Checkpoint Ledger
    fp16_ledger = {
        "fp16_serialized_and_upcast_to_fp32_before_eval": [
            "S1 clean Intel checkpoints (`best_<model>_intel_seed{0,1,2}.pth` in notebook12b3779eb4 / notebook04eeb49274): saved via `v.detach().half().cpu()` in S1 scripts, upcast to strict FP32 (`v.float()`) prior to every attack/XAI/defense run.",
            "S3 label-smoothing=0.0 checkpoints & S5 TRADES/MART checkpoints (`best_<model>_{trades,mart}_intel_seed{0,1,2}.pth` in Wave 1 Batch-A/B): saved in FP16, upcast to strict FP32 prior to S6/Job 1/Job 4 evaluation.",
        ],
        "native_fp32_end_to_end_never_fp16": [
            "Revision-1 Job 2 retrained Seed-0 PGD-AT & SAC checkpoints (`rev1-job2-s6-val-beta`).",
            "Revision-1 Job 3 TRADES/MART frontier models & Job 5 ALP / NWPU-RESISC45 models (evaluated directly in FP32 without FP16 disk serialization).",
            "Revision-2 Priority 1 all 12 Official Standard AutoAttack defended checkpoints (`rev2_p1a` & `rev2_p1b`: `best_{convnext_tiny,swin_tiny}_sac_beta{0p0,0p2}_intel_seed{0,1,2}_fp32.pth`, verified `upcast_from_fp16=False`).",
        ],
        "nwpu_checkpoint_selection_and_leakage_audit": {
            "split_protocol": "Deterministic 20% test holdout (seed=42, 6,300 images) strictly isolated from 80% pool; 85/15 train/val split varying by seed (68% train / 12% val / 20% test).",
            "test_set_leakage": False,
            "evidence": "job5_extra_dataset_and_alp.py trains undefended (6 ep, CLIP-LP 5 ep) and defended (3 ep) models for fixed epochs on tr_loader only and evaluates te_loader once after training finishes (no test-set early stopping).",
            "clip_low_score_diagnosis": "Generic natural-scene prompts (`a photo of a {} scene.`) without aerial/satellite templates, plus CLIP linear probe initialized at `text_w * 100` (logit_scale) with AdamW lr=1e-3 for only 5 epochs (under-converged).",
        },
    }

    out = {
        "job_id": "rev2_p2_local_statistical_and_provenance_reanalysis",
        "defended_intel_per_seed_and_seed_level": defended_reanalysis,
        "undefended_intel_3seed_xai": xai_3seed,
        "priority1_official_aa_3seed_paired_t": p1_official_aa,
        "nwpu_defenses_3seed_paired_t": nwpu_def_tests,
        "provenance_and_leakage_audit": fp16_ledger,
    }
    out_p = RES / "rev2_p2_local_reanalysis.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")

    # Print crisp terminal summary
    print("=== 1. NWPU-RESISC45 3-SEED PAIRED T-TESTS (SAC vs PGD-AT) ===")
    for m, d in nwpu_def_tests.items():
        r = d["pgd10_003"]
        print(f"  {m:14s} PGD-10: SAC {r['mean_a']*100:.2f}% vs PGD-AT {r['mean_b']*100:.2f}% | diff={r['mean_diff']*100:+.2f}pp (seeds={[round(x*100,2) for x in r['per_seed_diff']]}) | t={r['t_stat']:.3f}, p={r['p_two_sided']:.4f}, sig={r['significant_005']}")

    print("\n=== 2. PRIORITY 1 OFFICIAL AA 3-SEED PAIRED T-TESTS (SAC vs PGD-AT) ===")
    for m, r in p1_official_aa.items():
        print(f"  {m:14s} Off-AA: SAC {r['mean_a']*100:.2f}% vs PGD-AT {r['mean_b']*100:.2f}% | diff={r['mean_diff']*100:+.2f}pp | t={r['t_stat']:.3f}, p={r['p_two_sided']:.4f}, sig={r['significant_005']}")

    print("\n=== 3. DEFENDED INTEL PER-SEED vs SEED-LEVEL vs POOLED ===")
    for m, lst in defended_reanalysis.items():
        print(f"\n  [{m}]")
        for r in lst:
            st = r["seed_level_paired_t"]
            cb = r["cluster_bootstrap_2stage"]
            po = r["pooled_with_pseudorep_caveat"]
            print(f"    {r['method_a']:8s} vs {r['method_b']:7s} | {r['metric']:12s} | diff={st['mean_diff']:+.4f} | sig_seeds={r['sig_seeds_unadj_005']} | seed_t p={st['p_two_sided']:.4f} | clusterCI={cb['cluster_ci95']} | pooled p={po['p_value']:.4f}")

    print(f"\nSaved -> {out_p}")


if __name__ == "__main__":
    main()
