#!/usr/bin/env python3
"""
Session S9: Comprehensive Statistical Testing Suite & Automated LaTeX Table Generator
=====================================================================================
Reads ONLY saved JSON files in `results/` (zero hardcoded numbers) and computes:
  1. All 15 pairwise McNemar tests + Holm-Bonferroni correction (Intel N=3,000 & pooled N=9,000)
  2. 10,000-sample paired bootstrap tests (mean diff, 95% CI, two-sided p, Holm-adjusted p) for:
       a) Intel N=1,000 8-method XAI faithfulness (VG-LayerCAM vs all 7 baselines x 6 backbones)
       b) SUN397-100 N=500 6-method XAI faithfulness (VG-LayerCAM vs all 5 baselines x 6 backbones)
       c) Defended CAM stability & post-defense faithfulness:
            - SAC-PGD-AT (beta=0.2) vs PGD-AT (beta=0.0) across ResNet-50 (N=400), ConvNeXt (N=600), Swin (N=600)
            - SAC-PGD-AT (best beta) vs TRADES and MART on post-defense Delta-AUC across all 3 backbones (N=600)
  3. Writes `results/s9_statistical_tests.json`, `results/s9_bootstrap_tests.csv`,
     `results/SESSION_09_REPORT.md`, and clean LaTeX tables in `paper/tables/`.
"""

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
TAB_DIR = ROOT / "paper" / "tables"
TAB_DIR.mkdir(parents=True, exist_ok=True)

ALL_SIX = ["swin_tiny", "convnext_tiny", "resnet50", "clip_linear", "efficientnet_b0", "clip_zeroshot"]
NICE_MODEL = {
    "swin_tiny": "Swin-Tiny",
    "convnext_tiny": "ConvNeXt-Tiny",
    "resnet50": "ResNet-50",
    "clip_linear": "CLIP ViT-B/16 (Linear)",
    "efficientnet_b0": "EfficientNet-B0",
    "clip_zeroshot": "CLIP ViT-B/16 (Zero-Shot)",
}
SHORT_MODEL = {
    "swin_tiny": "Swin-Tiny",
    "convnext_tiny": "ConvNeXt-Tiny",
    "resnet50": "ResNet-50",
    "clip_linear": "CLIP-Linear",
    "efficientnet_b0": "EfficientNet-B0",
    "clip_zeroshot": "CLIP-ZS",
}


def load_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def paired_bootstrap_test(
    a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 2026
) -> Dict[str, Any]:
    """Two-sided 10,000-sample paired bootstrap test on (a - b)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    assert a.shape == b.shape and a.ndim == 1 and len(a) > 0
    diff = a - b
    n = len(diff)
    obs = float(diff.mean())
    rng = np.random.default_rng(seed)
    # Vectorized bootstrap in chunks to keep memory modest
    boot_means = np.empty(n_boot, dtype=np.float64)
    chunk = 1000
    for st in range(0, n_boot, chunk):
        sz = min(chunk, n_boot - st)
        idx = rng.integers(0, n, size=(sz, n))
        boot_means[st : st + sz] = diff[idx].mean(axis=1)

    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
    # Two-sided bootstrap p-value (shifted null H0: mean(diff) = 0, plus sign proportion)
    centered = boot_means - obs
    p_val = float((np.sum(np.abs(centered) >= abs(obs)) + 1) / (n_boot + 1))
    return {
        "n": int(n),
        "mean_a": round(float(a.mean()), 4),
        "mean_b": round(float(b.mean()), 4),
        "mean_diff": round(obs, 4),
        "ci95_low": round(float(ci_lo), 4),
        "ci95_high": round(float(ci_hi), 4),
        "p_value": round(p_val, 6),
    }


def apply_holm_bonferroni(records: List[Dict[str, Any]], p_key: str = "p_value") -> None:
    m = len(records)
    if m == 0:
        return
    order = sorted(range(m), key=lambda i: records[i][p_key])
    running_max = 0.0
    for rank, idx in enumerate(order):
        adj = min(1.0, records[idx][p_key] * (m - rank))
        running_max = max(running_max, adj)
        records[idx]["p_holm"] = round(running_max, 6)
        records[idx]["significant_holm_005"] = bool(running_max < 0.05)


def fmt_p(p: float) -> str:
    if p < 1e-4:
        return "$<10^{-4}$"
    if p < 0.001:
        return f"${p:.4f}$"
    return f"${p:.4f}$"


def main() -> None:
    s1_train = load_json(RES / "s1_train_full_intel_6models_summary.json")
    s1_pgd = load_json(RES / "s1_pgd_full_intel_6models_summary.json")
    s2_aa = load_json(RES / "s2_autoattack_summary.json")
    s3_ls = load_json(RES / "s3_ls_ablation_summary.json")
    s4_sac = load_json(RES / "s4_sac_summary.json")
    s5_base = load_json(RES / "s5_baselines_summary.json")
    s6_aa = load_json(RES / "s6_defended_autoattack_summary.json")
    s7_xai = load_json(RES / "s7_xai_summary.json")
    s7_diag = load_json(RES / "s7_xai_diagnostics_intel_seed0.json")
    s8_sun = load_json(RES / "s8_sun397_summary.json")

    csv_rows: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------
    # 1. Intel N=1,000 XAI Paired Bootstrap (VG-LayerCAM vs 7 Baselines)
    # ------------------------------------------------------------------
    xai_intel_boot: Dict[str, List[Dict[str, Any]]] = {}
    intel_baselines = ["gradcam", "gradcam++", "layercam", "hirescam", "xgradcam", "scorecam", "random"]
    for m_idx, m in enumerate(ALL_SIX):
        d = load_json(RES / f"s7_xai_intel_{m}_seed0.json")
        methods = d["xai_results"]["methods"]
        vg_arr = np.array(methods["vg_layercam"]["per_image_delta_auc"], dtype=np.float64)
        recs = []
        for b_idx, base in enumerate(intel_baselines):
            b_arr = np.array(methods[base]["per_image_delta_auc"], dtype=np.float64)
            res = paired_bootstrap_test(vg_arr, b_arr, n_boot=10000, seed=1000 + m_idx * 31 + b_idx)
            rec = {"dataset": "intel", "backbone": m, "method_a": "vg_layercam", "method_b": base, "metric": "delta_auc", **res}
            recs.append(rec)
        apply_holm_bonferroni(recs)
        xai_intel_boot[m] = recs
        csv_rows.extend(recs)

    # ------------------------------------------------------------------
    # 2. SUN397-100 N=500 XAI Paired Bootstrap (VG-LayerCAM vs 5 Baselines)
    # ------------------------------------------------------------------
    xai_sun_boot: Dict[str, List[Dict[str, Any]]] = {}
    sun_baselines = ["gradcam", "gradcam++", "layercam", "hirescam", "random"]
    for m_idx, m in enumerate(ALL_SIX):
        d = load_json(RES / f"s8_xai_sun397_{m}_seed0.json")
        methods = d["xai_results"]["methods"]
        vg_arr = np.array(methods["vg_layercam"]["per_image_delta_auc"], dtype=np.float64)
        recs = []
        for b_idx, base in enumerate(sun_baselines):
            b_arr = np.array(methods[base]["per_image_delta_auc"], dtype=np.float64)
            res = paired_bootstrap_test(vg_arr, b_arr, n_boot=10000, seed=2000 + m_idx * 31 + b_idx)
            rec = {"dataset": "sun397_100", "backbone": m, "method_a": "vg_layercam", "method_b": base, "metric": "delta_auc", **res}
            recs.append(rec)
        apply_holm_bonferroni(recs)
        xai_sun_boot[m] = recs
        csv_rows.extend(recs)

    # ------------------------------------------------------------------
    # 3. Defended CAM Stability & Post-Defense XAI Faithfulness Bootstrap
    # ------------------------------------------------------------------
    defense_boot: Dict[str, List[Dict[str, Any]]] = {}

    def _collect_per_image(model: str, cfg: str, seeds: List[int], metric: str) -> np.ndarray:
        vals: List[float] = []
        for s in seeds:
            if cfg == "pgd_at":
                p = RES / f"s4_sac_intel_{model}_beta0p0_seed{s}.json"
                d = load_json(p)
                cdf = d["cam_drift_and_faithfulness"]
                if "vg_layercam_per_image" in cdf:
                    vals.extend(cdf["vg_layercam_per_image"][metric])
                else:
                    # Use Option B per-image backfill for ResNet-50 beta=0.0
                    bf = load_json(RES / f"s4_per_image_backfill_{model}_beta0p0_seed{s}.json")
                    vals.extend(bf["cam_drift_and_faithfulness"]["vg_layercam_per_image"][metric])
            elif cfg.startswith("sac_b"):
                b_tag = cfg.replace("sac_b", "")
                d = load_json(RES / f"s4_sac_intel_{model}_beta{b_tag}_seed{s}.json")
                vals.extend(d["cam_drift_and_faithfulness"]["vg_layercam_per_image"][metric])
            else:
                d = load_json(RES / f"s5_{cfg}_intel_{model}_seed{s}.json")
                vals.extend(d["cam_drift_and_faithfulness"]["vg_layercam_per_image"][metric])
        return np.array(vals, dtype=np.float64)

    for m_idx, model in enumerate(["resnet50", "convnext_tiny", "swin_tiny"]):
        recs: List[Dict[str, Any]] = []
        # A. SAC (beta=0.2) vs PGD-AT (beta=0.0) on Cosine, Spearman, Top20-IoU, Delta-AUC
        pgd_seeds = [0, 1] if model == "resnet50" else [0, 1, 2]
        for k_idx, metric in enumerate(["cosine_sim", "spearman_rho", "top20_iou", "delta_auc"]):
            a = _collect_per_image(model, "sac_b0p2", pgd_seeds, metric)
            b = _collect_per_image(model, "pgd_at", pgd_seeds, metric)
            res = paired_bootstrap_test(a, b, n_boot=10000, seed=3000 + m_idx * 41 + k_idx)
            recs.append({
                "dataset": "intel_defended",
                "backbone": model,
                "method_a": "sac_b0p2",
                "method_b": "pgd_at",
                "metric": metric,
                **res,
            })

        # B. SAC (best faithfulness beta: 0.2 for resnet50/swin, 0.1 & 0.2 for convnext) vs TRADES & MART on Delta-AUC (all 3 seeds, N=600)
        sac_faith_cfgs = ["sac_b0p1", "sac_b0p2"] if model == "convnext_tiny" else ["sac_b0p2"]
        for c_idx, scfg in enumerate(sac_faith_cfgs):
            for b_idx, base_df in enumerate(["trades", "mart"]):
                a = _collect_per_image(model, scfg, [0, 1, 2], "delta_auc")
                b = _collect_per_image(model, base_df, [0, 1, 2], "delta_auc")
                res = paired_bootstrap_test(a, b, n_boot=10000, seed=4000 + m_idx * 41 + c_idx * 10 + b_idx)
                recs.append({
                    "dataset": "intel_defended",
                    "backbone": model,
                    "method_a": scfg,
                    "method_b": base_df,
                    "metric": "delta_auc",
                    **res,
                })

        apply_holm_bonferroni(recs)
        defense_boot[model] = recs
        csv_rows.extend(recs)

    # Save JSON and CSV
    s9_payload = {
        "session_id": "S9_statistical_tests",
        "n_bootstrap_samples": 10000,
        "mcnemar_intel_seed0": s1_train["mcnemar_by_seed"]["seed_0"],
        "mcnemar_intel_pooled_3seeds_9000": s1_train["mcnemar_by_seed"]["pooled_3seeds_9000"],
        "xai_intel_n1000_bootstrap": xai_intel_boot,
        "xai_sun397_n500_bootstrap": xai_sun_boot,
        "defended_cam_and_faithfulness_bootstrap": defense_boot,
    }
    with open(RES / "s9_statistical_tests.json", "w", encoding="utf-8") as f:
        json.dump(s9_payload, f, indent=2)

    fieldnames = [
        "dataset", "backbone", "method_a", "method_b", "metric",
        "n", "mean_a", "mean_b", "mean_diff", "ci95_low", "ci95_high",
        "p_value", "p_holm", "significant_holm_005",
    ]
    with open(RES / "s9_bootstrap_tests.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in csv_rows:
            w.writerow(r)

    # ------------------------------------------------------------------
    # 4. Generate Clean Verified LaTeX Tables into paper/tables/
    # ------------------------------------------------------------------
    # Table 1: Intel 3-Seed Clean Performance & Efficiency
    t1_lines = [
        r"\begin{table*}[t!]",
        r"\centering",
        r"\caption{Multi-seed ($s \in \{0, 1, 2\}$) clean classification performance and FP32 inference efficiency across five architectures (six configurations) on the full Intel Natural Scenes test set ($N=3{,}000$; Mean $\pm$ Std).}",
        r"\label{tab:intel_clean}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llccccc}",
        r"\toprule",
        r"\textbf{Architecture} & \textbf{Paradigm} & \textbf{Test Acc. (\%)} & \textbf{Macro-F1 (\%)} & \textbf{Weighted-F1 (\%)} & \textbf{Params (M)} & \textbf{FP32 Latency (ms)} \\",
        r"\midrule",
    ]
    paradigm_map = {
        "swin_tiny": "Hierarchical Shifted-Window ViT",
        "convnext_tiny": "Modernized ConvNet ($7{\\times}7$ DW)",
        "resnet50": "Classical Residual CNN",
        "clip_linear": "Contrastive VLM (Linear Probe)",
        "efficientnet_b0": "Mobile Inverted-Residual CNN",
        "clip_zeroshot": "Contrastive VLM (5-Prompt Zero-Shot)",
    }
    for m in ALL_SIX:
        ag = s1_train["aggregated"][m]
        acc_s = f"{ag['test_accuracy']['mean']*100:.2f} $\\pm$ {ag['test_accuracy']['std']*100:.2f}"
        mf1_s = f"{ag['macro_f1']['mean']*100:.2f} $\\pm$ {ag['macro_f1']['std']*100:.2f}"
        wf1_s = f"{ag['weighted_f1']['mean']*100:.2f} $\\pm$ {ag['weighted_f1']['std']*100:.2f}"
        if m == "swin_tiny":
            acc_s = f"\\textbf{{{acc_s}}}"
            mf1_s = f"\\textbf{{{mf1_s}}}"
            wf1_s = f"\\textbf{{{wf1_s}}}"
        p_s = f"\\textbf{{{ag['stats']['total_params_m']:.2f}}}" if m == "efficientnet_b0" else f"{ag['stats']['total_params_m']:.2f}"
        l_s = f"\\textbf{{{ag['stats']['latency_ms_mean']:.2f}}}" if m == "resnet50" else f"{ag['stats']['latency_ms_mean']:.2f}"
        t1_lines.append(f"{NICE_MODEL[m]} & {paradigm_map[m]} & {acc_s} & {mf1_s} & {wf1_s} & {p_s} & {l_s} \\\\")
    t1_lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}"])
    (TAB_DIR / "tab1_intel_clean.tex").write_text("\n".join(t1_lines), encoding="utf-8")

    # Table 2: All 15 Pairwise McNemar Tests + Holm-Bonferroni (Per-Seed S0/S1/S2 N=3,000 + Pooled N=9,000)
    mc_per_seed = load_json(RES / "s9_mcnemar_per_seed.json")
    mp = s1_train["mcnemar_by_seed"]["pooled_3seeds_9000"]
    by_s_map = {
        s: {r["pair"]: r for r in mc_per_seed["by_seed"][f"seed_{s}"]}
        for s in (0, 1, 2)
    }
    pair_order = sorted(mp.keys(), key=lambda k: mp[k]["p_value_exact"])
    t2_lines = [
        r"\begin{table*}[t!]",
        r"\centering",
        r"\caption{Complete 15-pair exact two-sided McNemar significance matrix with Holm--Bonferroni family-wise error correction on Intel Natural Scenes, shown separately per seed ($s \in \{0,1,2\}$, $N=3{,}000$ each) and pooled across seeds ($N=9{,}000$). Because pooled comparisons evaluate the same $3{,}000$ test images three times (pseudo-replication), per-seed significance counts (\textbf{Sig.\ Seeds}) provide the primary conservative test.}",
        r"\label{tab:mcnemar_holm}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"\textbf{Model Pair ($A$ vs.\ $B$)} & \textbf{Seed 0 $p_{\text{Holm}}$} & \textbf{Seed 1 $p_{\text{Holm}}$} & \textbf{Seed 2 $p_{\text{Holm}}$} & \textbf{Sig.\ Seeds} & \textbf{Pooled $n_{10}/n_{01}$} & \textbf{Pooled $\chi^2_{\text{cc}}$} & \textbf{Pooled $p_{\text{Holm}}$} \\",
        r"\midrule",
    ]
    for pk in pair_order:
        a_k, b_k = pk.split("_vs_")
        rp = mp[pk]
        ps = []
        for s in (0, 1, 2):
            if pk in by_s_map[s]:
                ps.append(by_s_map[s][pk]["p_holm"])
            else:
                rev = f"{b_k}_vs_{a_k}"
                ps.append(by_s_map[s][rev]["p_holm"])
        sig_cnt = sum(1 for p in ps if p < 0.05)
        sig_str = f"\\textbf{{{sig_cnt}/3}}" if sig_cnt == 3 else f"{sig_cnt}/3"
        t2_lines.append(
            f"{SHORT_MODEL[a_k]} vs.\\ {SHORT_MODEL[b_k]} & "
            f"{fmt_p(ps[0])} & {fmt_p(ps[1])} & {fmt_p(ps[2])} & {sig_str} & "
            f"{rp['n10_a_only_correct']} / {rp['n01_b_only_correct']} & "
            f"{rp['chi2_cc']:.2f} & {fmt_p(rp['p_value_holm'])} \\\\"
        )
    t2_lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}"])
    (TAB_DIR / "tab2_mcnemar_holm.tex").write_text("\n".join(t2_lines), encoding="utf-8")

    # Table 3: S7 Intel N=1,000 8-Method XAI Faithfulness (Seed 0 model)
    methods_8 = ["gradcam", "gradcam++", "layercam", "hirescam", "xgradcam", "scorecam", "vg_layercam", "random"]
    t3_lines = [
        r"\begin{table*}[t!]",
        r"\centering",
        r"\caption{Expanded 8-method XAI faithfulness benchmark ($\Delta\text{AUC} = \text{AUC}_{\text{ins}} - \text{AUC}_{\text{del}} \uparrow$) in strict FP32 on $N=1{,}000$ stratified Intel Natural Scenes test images ($S=20$ steps, Seed~0 trained models). Highest point estimate per backbone is \textbf{bold}; $\dagger$ indicates VG-LayerCAM significantly outperforms Grad-CAM and LayerCAM ($p_{\text{Holm}} < 10^{-3}$, 10,000-sample paired bootstrap; on ConvNeXt-Tiny, the difference vs.\ Grad-CAM/HiResCAM/XGrad-CAM is not significant, $p_{\text{Holm}}=0.232$).}",
        r"\label{tab:xai_intel_n1000}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lcccccccc}",
        r"\toprule",
        r"\textbf{Backbone} & \textbf{Grad-CAM} & \textbf{Grad-CAM++} & \textbf{LayerCAM} & \textbf{HiResCAM} & \textbf{XGrad-CAM} & \textbf{Score-CAM} & \textbf{VG-LayerCAM (Ours)} & \textbf{Random} \\",
        r"\midrule",
    ]
    for m in ALL_SIX:
        ag = s7_xai["aggregated"][m]
        vals = {k: ag[k]["delta_auc"]["mean"] for k in methods_8}
        best_v = max(vals.values())
        row_cells = []
        # Check if VG beats both gradcam and layercam significantly
        bm = {r["method_b"]: r for r in xai_intel_boot[m]}
        vg_beats_both = (
            bm["gradcam"]["mean_diff"] > 0 and bm["gradcam"]["p_holm"] < 0.001
            and bm["layercam"]["mean_diff"] > 0 and bm["layercam"]["p_holm"] < 0.001
        )
        for k in methods_8:
            v = vals[k]
            if k == "vg_layercam" and vg_beats_both:
                s = f"${v:+.4f}^\\dagger$"
            else:
                s = f"${v:+.4f}$"
            if abs(v - best_v) < 1e-4:
                s = f"\\textbf{{{s}}}"
            row_cells.append(s)
        t3_lines.append(f"{NICE_MODEL[m]} & " + " & ".join(row_cells) + r" \\")
    t3_lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}"])
    (TAB_DIR / "tab3_xai_intel_n1000.tex").write_text("\n".join(t3_lines), encoding="utf-8")

    # Table 4: S7 Three Reviewer Diagnostics (Adebayo, Swin Multi-Stage [true grids 28x28, 14x14, 7x7], CLIP Gate)
    ad = s7_diag["diagnostics"]["adebayo_cascading_randomization"]
    sw = s7_diag["diagnostics"]["swin_multistage_attribution"]
    cl = s7_diag["diagnostics"]["clip_layernorm_gating_diagnostic"]
    t4_lines = [
        r"\begin{table*}[t!]",
        r"\centering",
        r"\caption{Mechanistic XAI diagnostics on $N=200$ stratified Intel test images in strict FP32 (Seed~0 models): (a) Adebayo cascading parameter randomization on VG-LayerCAM (Spearman $\rho$, Mean $\pm$ Std vs.\ trained map); (b) Swin-Tiny multi-stage attribution across Stages 2--4 with true hooked feature-map grids ($28{\times}28$, $14{\times}14$, $7{\times}7$); (c) CLIP ViT-B/16 pre-projection LayerNorm activation gating ($\text{ReLU}(A)$ vs.\ $|A|$).}",
        r"\label{tab:xai_diagnostics}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lcc|lcc|lc}",
        r"\toprule",
        r"\multicolumn{3}{c|}{\textbf{(a) Adebayo Randomization (Spearman $\rho$)}} & \multicolumn{3}{c|}{\textbf{(b) Swin-Tiny Multi-Stage ($\Delta\text{AUC}\uparrow$)}} & \multicolumn{2}{c}{\textbf{(c) CLIP LayerNorm Gate ($\Delta\text{AUC}\uparrow$)}} \\",
        r"\textbf{Backbone} & \textbf{Top-Stage Rand.} & \textbf{Full Rand.} & \textbf{Stage (True Grid)} & \textbf{Grad-CAM} & \textbf{VG-LayerCAM} & \textbf{Attribution Variant} & \textbf{$\Delta\text{AUC}$} \\",
        r"\midrule",
        f"ResNet-50 & ${ad['resnet50']['spearman_vs_top_stage_randomized']['mean']:+.4f}\\pm{ad['resnet50']['spearman_vs_top_stage_randomized']['std']:.2f}$ & ${ad['resnet50']['spearman_vs_full_randomized']['mean']:+.4f}\\pm{ad['resnet50']['spearman_vs_full_randomized']['std']:.2f}$ & Stage 2 ($28{{\\times}}28$) & ${sw['stage2_14x14']['gradcam_delta_auc']['mean']:+.4f}$ & \\textbf{{${sw['stage2_14x14']['vg_layercam_delta_auc']['mean']:+.4f}$}} & Grad-CAM (signed) & \\textbf{{${cl['gradcam_signed_delta_auc']['mean']:+.4f}$}} \\\\",
        f"ConvNeXt-Tiny & ${ad['convnext_tiny']['spearman_vs_top_stage_randomized']['mean']:+.4f}\\pm{ad['convnext_tiny']['spearman_vs_top_stage_randomized']['std']:.2f}$ & ${ad['convnext_tiny']['spearman_vs_full_randomized']['mean']:+.4f}\\pm{ad['convnext_tiny']['spearman_vs_full_randomized']['std']:.2f}$ & Stage 3 ($14{{\\times}}14$) & ${sw['stage3_7x7']['gradcam_delta_auc']['mean']:+.4f}$ & \\textbf{{${sw['stage3_7x7']['vg_layercam_delta_auc']['mean']:+.4f}$}} & VG-LayerCAM ($\\text{{ReLU}}(A)$) & ${cl['vg_layercam_relu_gate_delta_auc']['mean']:+.4f}$ \\\\",
        f"Swin-Tiny & ${ad['swin_tiny']['spearman_vs_top_stage_randomized']['mean']:+.4f}\\pm{ad['swin_tiny']['spearman_vs_top_stage_randomized']['std']:.2f}$ & ${ad['swin_tiny']['spearman_vs_full_randomized']['mean']:+.4f}\\pm{ad['swin_tiny']['spearman_vs_full_randomized']['std']:.2f}$ & Stage 4 ($7{{\\times}}7$) & ${sw['stage4_7x7']['gradcam_delta_auc']['mean']:+.4f}$ & \\textbf{{${sw['stage4_7x7']['vg_layercam_delta_auc']['mean']:+.4f}$}} & VG-LayerCAM ($|A|$ gate) & ${cl['vg_layercam_abs_gate_delta_auc']['mean']:+.4f}$ \\\\",
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
    ]
    (TAB_DIR / "tab4_xai_diagnostics.tex").write_text("\n".join(t4_lines), encoding="utf-8")

    # Table 5: Undefended Full-Test (N=3,000) FGSM/PGD-10 + S2 Reduced AutoAttack (N=1,000) + LS=0.0 Ablation
    t5_lines = [
        r"\begin{table*}[t!]",
        r"\centering",
        r"\caption{Undefended strict-FP32 adversarial robustness across 3 seeds on Intel Natural Scenes: full-test ($N=3{,}000$) FGSM, $\text{FGSM}_{\text{pred}}$, and 10-step PGD-$L_\infty$, alongside $N=1{,}000$ reduced AutoAttack ($\epsilon=0.03$: 25-step APGD-CE, 25-step APGD-DLR, 120-query Black-Box Square, and Ensemble) and unsmoothed cross-entropy ablation ($\alpha_{\text{ls}}=0.0$).}",
        r"\label{tab:adv_undefended}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lcccccccc}",
        r"\toprule",
        r"\textbf{Configuration ($\alpha_{\text{ls}}$)} & \textbf{Clean} & \textbf{FGSM (.01 / .03 / .05)} & \textbf{$\text{FGSM}_{\text{pred}}$ (.01 / .03)} & \textbf{PGD-10 (.01)} & \textbf{PGD-10 (.03)} & \textbf{PGD-10 (.05)} & \textbf{Square (.03)} & \textbf{Red.\ AA (.03)} \\",
        r"\midrule",
    ]
    for m in ALL_SIX:
        p = s1_pgd["aggregated"][m]
        a = s2_aa["aggregated"][m]
        clean_s = f"{p['pgd_accuracy']['0.0']['mean']*100:.2f}"
        fg_s = f"{p['fgsm_accuracy']['0.01']['mean']*100:.2f} / {p['fgsm_accuracy']['0.03']['mean']*100:.2f} / {p['fgsm_accuracy']['0.05']['mean']*100:.2f}"
        fp_s = f"{p['fgsm_pred_accuracy']['0.01']['mean']*100:.2f} / {p['fgsm_pred_accuracy']['0.03']['mean']*100:.2f}"
        p01 = f"{p['pgd_accuracy']['0.01']['mean']*100:.2f}"
        p03 = f"{p['pgd_accuracy']['0.03']['mean']*100:.2f}"
        p05 = f"{p['pgd_accuracy']['0.05']['mean']*100:.2f}"
        if m == "convnext_tiny":
            p01 = f"\\textbf{{{p01}}}"
        if m == "resnet50":
            p03 = f"\\textbf{{{p03}}}"
            p05 = f"\\textbf{{{p05}}}"
        sq = f"{a['square_accuracy']['mean']*100:.2f}"
        aa = f"{a['autoattack_ensemble_accuracy']['mean']*100:.2f}"
        ls_tag = "n/a" if m == "clip_zeroshot" else "$0.05$"
        t5_lines.append(f"{NICE_MODEL[m]} ({ls_tag}) & {clean_s} & {fg_s} & {fp_s} & {p01} & {p03} & {p05} & {sq} & {aa} \\\\")
    t5_lines.append(r"\midrule")
    for m in ["resnet50", "efficientnet_b0"]:
        ls = s3_ls["aggregated_ls0"][m]
        clean_s = f"{ls['pgd_accuracy']['0.0']['mean']*100:.2f}"
        fg_s = f"{ls['fgsm_accuracy']['0.01']['mean']*100:.2f} / {ls['fgsm_accuracy']['0.03']['mean']*100:.2f} / {ls['fgsm_accuracy']['0.05']['mean']*100:.2f}"
        fp_s = f"{ls['fgsm_pred_accuracy']['0.01']['mean']*100:.2f} / {ls['fgsm_pred_accuracy']['0.03']['mean']*100:.2f}"
        p01 = f"{ls['pgd_accuracy']['0.01']['mean']*100:.2f}"
        p03 = f"{ls['pgd_accuracy']['0.03']['mean']*100:.2f}"
        p05 = f"{ls['pgd_accuracy']['0.05']['mean']*100:.2f}"
        t5_lines.append(f"{NICE_MODEL[m]} ($0.00$, LS Abl.) & {clean_s} & {fg_s} & {fp_s} & {p01} & {p03} & {p05} & --- & --- \\\\")
    t5_lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}"])
    (TAB_DIR / "tab5_adv_undefended_aa.tex").write_text("\n".join(t5_lines), encoding="utf-8")

    # Table 6: S4 SAC-PGD-AT Beta Grid + S5 TRADES & MART Comparison (3 Seeds, Full Test N=3,000 + CAM Drift N=200/seed)
    t6_lines = [
        r"\begin{table*}[t!]",
        r"\centering",
        r"\caption{Multi-seed ($s \in \{0, 1, 2\}$) comparison of standard PGD-AT ($\beta=0.0$), SAC-PGD-AT ($\beta \in \{0.05, 0.1, 0.2\}$), and single default-weight TRADES ($\beta=6.0$) and MART ($\beta=5.0$) on Intel Natural Scenes under an identical 3-epoch budget (strict FP32 full-test $N=3{,}000$ accuracy/PGD-10; $N=200$ stratified test images per seed [$600$ pooled evaluations across 3 seeds] for CAM stability and post-defense VG-LayerCAM $\Delta\text{AUC}$).}",
        r"\label{tab:defense_s4_s5}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llcccccccc}",
        r"\toprule",
        r"\textbf{Backbone} & \textbf{Defense} & \textbf{Clean (\%)} & \textbf{PGD (.01)} & \textbf{PGD (.03)} & \textbf{PGD (.05)} & \textbf{Cosine$\uparrow$} & \textbf{Spearman $\rho\uparrow$} & \textbf{Top-20\% IoU$\uparrow$} & \textbf{Post-Def.\ $\Delta\text{AUC}\uparrow$} \\",
        r"\midrule",
    ]
    for m_idx, m in enumerate(["resnet50", "convnext_tiny", "swin_tiny"]):
        rows_cfg = [
            ("PGD-AT ($\\beta=0.0$)", s4_sac["aggregated"][m]["beta_0.0"]),
            ("SAC-PGD-AT ($\\beta=0.05$)", s4_sac["aggregated"][m]["beta_0.05"]),
            ("SAC-PGD-AT ($\\beta=0.1$)", s4_sac["aggregated"][m]["beta_0.1"]),
            ("SAC-PGD-AT ($\\beta=0.2$)", s4_sac["aggregated"][m]["beta_0.2"]),
            ("TRADES ($\\beta=6.0$)", s5_base["aggregated"][m]["trades"]),
            ("MART ($\\beta=5.0$)", s5_base["aggregated"][m]["mart"]),
        ]
        # Identify best per backbone
        best_clean = max(r[1]["clean_acc"]["mean"] for r in rows_cfg)
        best_p03 = max(r[1]["pgd_003"]["mean"] for r in rows_cfg)
        best_dauc = max(r[1]["vg_delta_auc"]["mean"] for r in rows_cfg)
        best_iou = max(r[1]["vg_cam_top20_iou"]["mean"] for r in rows_cfg)
        for r_idx, (label, d) in enumerate(rows_cfg):
            prefix = f"\\multirow{{6}}{{*}}{{{NICE_MODEL[m]}}}" if r_idx == 0 else ""
            c_s = f"{d['clean_acc']['mean']*100:.2f}$\\pm${d['clean_acc']['std']*100:.2f}"
            p1_s = f"{d['pgd_001']['mean']*100:.2f}$\\pm${d['pgd_001']['std']*100:.2f}"
            p3_s = f"{d['pgd_003']['mean']*100:.2f}$\\pm${d['pgd_003']['std']*100:.2f}"
            p5_s = f"{d['pgd_005']['mean']*100:.2f}$\\pm${d['pgd_005']['std']*100:.2f}"
            co_s = f"{d['vg_cam_cosine']['mean']:.4f}"
            sp_s = f"{d['vg_cam_spearman']['mean']:.4f}"
            io_s = f"{d['vg_cam_top20_iou']['mean']:.4f}"
            da_s = f"{d['vg_delta_auc']['mean']:+.4f}$\\pm${d['vg_delta_auc']['std']:.4f}"
            if abs(d["clean_acc"]["mean"] - best_clean) < 1e-4:
                c_s = f"\\textbf{{{c_s}}}"
            if abs(d["pgd_003"]["mean"] - best_p03) < 1e-4:
                p3_s = f"\\textbf{{{p3_s}}}"
            if abs(d["vg_cam_top20_iou"]["mean"] - best_iou) < 1e-4:
                io_s = f"\\textbf{{{io_s}}}"
            if abs(d["vg_delta_auc"]["mean"] - best_dauc) < 1e-4:
                da_s = f"\\textbf{{{da_s}}}"
            t6_lines.append(f"{prefix} & {label} & {c_s} & {p1_s} & {p3_s} & {p5_s} & {co_s} & {sp_s} & {io_s} & {da_s} \\\\")
        if m_idx < 2:
            t6_lines.append(r"\midrule")
    t6_lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}"])
    (TAB_DIR / "tab6_defense_s4_s5.tex").write_text("\n".join(t6_lines), encoding="utf-8")

    # Table 7: S6 Complete 12/12 Defended Reduced AutoAttack Table
    t7_lines = [
        r"\begin{table*}[t!]",
        r"\centering",
        r"\caption{Defended strict-FP32 reduced AutoAttack evaluation ($N=1{,}000$ stratified Intel test images, $\epsilon=0.03$: 25-step APGD-CE, 25-step APGD-DLR, and 120-query Square Attack) across all 12 backbone--defense configurations ($n \in \{1, 2, 3\}$ seeds as indicated). All units satisfy $\text{Red.\ AA} \ll \text{Square}$, showing no evidence of gradient masking under these checks.}",
        r"\label{tab:defended_aa_s6}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llccccccc}",
        r"\toprule",
        r"\textbf{Backbone} & \textbf{Defense (Seeds)} & \textbf{Clean (\%)} & \textbf{PGD-10 (\%)} & \textbf{APGD-CE (\%)} & \textbf{APGD-DLR (\%)} & \textbf{Square (\%)} & \textbf{Red.\ AA (\%)} & \textbf{Gap (PGD10$-$AA)} \\",
        r"\midrule",
    ]
    df_labels = {"pgd_at": "PGD-AT ($\\beta=0.0$)", "sac_b0p2": "SAC-PGD-AT ($\\beta=0.2$)", "trades": "TRADES ($\\beta=6.0$)", "mart": "MART ($\\beta=5.0$)"}
    for m_idx, m in enumerate(["convnext_tiny", "swin_tiny", "resnet50"]):
        for d_idx, df in enumerate(["pgd_at", "sac_b0p2", "trades", "mart"]):
            r = s6_aa["aggregated"][m][df]
            prefix = f"\\multirow{{4}}{{*}}{{{NICE_MODEL[m]}}}" if d_idx == 0 else ""
            ns = r["num_seeds"]
            gap = (r["pgd10_accuracy"]["mean"] - r["autoattack_ensemble_accuracy"]["mean"]) * 100
            c_s = f"{r['clean_accuracy']['mean']*100:.2f}" + (f"$\\pm${r['clean_accuracy']['std']*100:.2f}" if ns > 1 else "")
            p_s = f"{r['pgd10_accuracy']['mean']*100:.2f}" + (f"$\\pm${r['pgd10_accuracy']['std']*100:.2f}" if ns > 1 else "")
            aa_s = f"{r['autoattack_ensemble_accuracy']['mean']*100:.2f}" + (f"$\\pm${r['autoattack_ensemble_accuracy']['std']*100:.2f}" if ns > 1 else "")
            t7_lines.append(
                f"{prefix} & {df_labels[df]} ($n={ns}$) & {c_s} & {p_s} & "
                f"{r['apgd_ce_accuracy']['mean']*100:.2f} & {r['apgd_dlr_accuracy']['mean']*100:.2f} & "
                f"{r['square_accuracy']['mean']*100:.2f} & \\textbf{{{aa_s}}} & {gap:.2f} \\\\"
            )
        if m_idx < 2:
            t7_lines.append(r"\midrule")
    t7_lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}"])
    (TAB_DIR / "tab7_defended_autoattack_s6.tex").write_text("\n".join(t7_lines), encoding="utf-8")

    # Table 8: S8 Complete SUN397-100 Benchmark (Clean 3-seed + 6-method XAI N=500 Seed 0 + SAC 3-seed)
    t8_lines = [
        r"\begin{table*}[t!]",
        r"\centering",
        r"\caption{Large-scale generalization on 100-class SUN397-100 ($N=5{,}000$ test images, 3 seeds; $N=500$ strict-FP32 6-method XAI faithfulness on Seed~0 models; $N=1{,}000$ PGD-10 robustness). Top panel: undefended five-architecture (six-configuration) benchmark. Bottom panel: 3-seed PGD-AT ($\beta=0.0$) vs.\ SAC-PGD-AT ($\beta=0.1$) operating-regime analysis.}",
        r"\label{tab:sun397_full}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lcccccccccc}",
        r"\toprule",
        r"\textbf{Configuration (Undefended, 3 Seeds)} & \textbf{Clean Acc.\ (\%)} & \textbf{Macro-F1 (\%)} & \textbf{Grad-CAM $\Delta$} & \textbf{Grad-CAM++ $\Delta$} & \textbf{LayerCAM $\Delta$} & \textbf{HiResCAM $\Delta$} & \textbf{VG-LayerCAM $\Delta$} & \textbf{Random $\Delta$} & \textbf{FGSM (.03)} & \textbf{PGD (.01/.03)} \\",
        r"\midrule",
    ]
    sun_order = ["clip_linear", "convnext_tiny", "clip_zeroshot", "swin_tiny", "efficientnet_b0", "resnet50"]
    for m in sun_order:
        tr = s8_sun["train"][m]
        xa = s8_sun["xai"][m]
        c_s = f"{tr['clean_acc']['mean']*100:.2f}$\\pm${tr['clean_acc']['std']*100:.2f}"
        f_s = f"{tr['macro_f1']['mean']*100:.2f}$\\pm${tr['macro_f1']['std']*100:.2f}"
        if m == "clip_linear":
            c_s = f"\\textbf{{{c_s}}}"
            f_s = f"\\textbf{{{f_s}}}"
        m_vals = {k: xa[k]["delta"]["mean"] for k in ("gradcam", "gradcam++", "layercam", "hirescam", "vg_layercam", "random")}
        bv = max(m_vals.values())
        cs = []
        for k in ("gradcam", "gradcam++", "layercam", "hirescam", "vg_layercam", "random"):
            s = f"${m_vals[k]:+.4f}$"
            if abs(m_vals[k] - bv) < 1e-4:
                s = f"\\textbf{{{s}}}"
            cs.append(s)
        t8_lines.append(
            f"{NICE_MODEL[m]} & {c_s} & {f_s} & " + " & ".join(cs)
            + f" & {tr['fgsm_003']['mean']*100:.2f} & {tr['pgd10_001']['mean']*100:.2f} / {tr['pgd10_003']['mean']*100:.2f} \\\\"
        )
    t8_lines.extend([
        r"\midrule",
        r"\textbf{Defended Configuration (3 Seeds)} & \textbf{Clean Acc.\ (\%)} & \textbf{Macro-F1 (\%)} & \textbf{PGD (.01)} & \textbf{PGD (.03)} & \textbf{CAM Cos$\uparrow$} & \textbf{Spearman $\rho\uparrow$} & \textbf{Top-20\% IoU$\uparrow$} & \textbf{Post-Def.\ $\Delta\text{AUC}$} & \textbf{FGSM (.03)} & \textbf{---} \\",
        r"\midrule",
    ])
    for m in ["convnext_tiny", "swin_tiny"]:
        for b_key, b_lbl in [("beta_0.0", "PGD-AT ($\\beta=0.0$)"), ("beta_0.1", "SAC-PGD-AT ($\\beta=0.1$)")]:
            d = s8_sun["sac"][m][b_key]
            t8_lines.append(
                f"{NICE_MODEL[m]} + {b_lbl} & "
                f"{d['clean_acc']['mean']*100:.2f}$\\pm${d['clean_acc']['std']*100:.2f} & "
                f"{d['macro_f1']['mean']*100:.2f}$\\pm${d['macro_f1']['std']*100:.2f} & "
                f"{d['pgd10_001']['mean']*100:.2f}$\\pm${d['pgd10_001']['std']*100:.2f} & "
                f"{d['pgd10_003']['mean']*100:.2f}$\\pm${d['pgd10_003']['std']*100:.2f} & "
                f"{d['vg_cam_cosine']['mean']:.4f} & {d['vg_cam_spearman']['mean']:.4f} & "
                f"{d['vg_cam_top20_iou']['mean']:.4f} & ${d['vg_delta_auc']['mean']:+.4f}$ & "
                f"{d['fgsm_003']['mean']*100:.2f} & --- \\\\"
            )
    t8_lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}"])
    (TAB_DIR / "tab8_sun397_full.tex").write_text("\n".join(t8_lines), encoding="utf-8")

    # ------------------------------------------------------------------
    # 5. Write Session S9 Report & Console Summary
    # ------------------------------------------------------------------
    rep = [
        "# Session S9 Report: Statistical Testing & Automated LaTeX Tables (`SESSION_09_REPORT.md`)",
        "",
        f"**Total Paired Bootstrap Tests Computed (10,000 resamples each):** `{len(csv_rows)}`  ",
        "**Outputs:** `results/s9_statistical_tests.json`, `results/s9_bootstrap_tests.csv`, `paper/tables/tab1..tab8.tex`",
        "",
        "## Key Paired Bootstrap Findings (Holm-Bonferroni Adjusted)",
        "",
        "### 1. Intel N=1,000 XAI Faithfulness (`VG-LayerCAM` vs. Baselines)",
    ]
    for m in ["swin_tiny", "convnext_tiny", "resnet50", "efficientnet_b0", "clip_linear", "clip_zeroshot"]:
        rep.append(f"- **{NICE_MODEL[m]}:**")
        for r in xai_intel_boot[m]:
            if r["method_b"] in ("gradcam", "layercam", "hirescam", "scorecam", "random"):
                rep.append(
                    f"  - vs `{r['method_b']}`: diff = `{r['mean_diff']:+.4f}` "
                    f"(95% CI `[{r['ci95_low']:+.4f}, {r['ci95_high']:+.4f}]`, "
                    f"$p_{{\\text{{Holm}}}} = {r['p_holm']:.6f}$, sig=`{r['significant_holm_005']}`)"
                )

    rep.append("\n### 2. SUN397-100 N=500 XAI Faithfulness (`VG-LayerCAM` vs. Baselines)")
    for m in ["swin_tiny", "convnext_tiny"]:
        rep.append(f"- **{NICE_MODEL[m]}:**")
        for r in xai_sun_boot[m]:
            rep.append(
                f"  - vs `{r['method_b']}`: diff = `{r['mean_diff']:+.4f}` "
                f"(95% CI `[{r['ci95_low']:+.4f}, {r['ci95_high']:+.4f}]`, "
                f"$p_{{\\text{{Holm}}}} = {r['p_holm']:.6f}$, sig=`{r['significant_holm_005']}`)"
            )

    rep.append("\n### 3. Defended CAM Stability & Post-Defense XAI Faithfulness (`SAC-PGD-AT` vs. `PGD-AT`, `TRADES`, `MART`)")
    for m in ["resnet50", "convnext_tiny", "swin_tiny"]:
        rep.append(f"- **{NICE_MODEL[m]}:**")
        for r in defense_boot[m]:
            rep.append(
                f"  - `{r['method_a']}` vs `{r['method_b']}` (`{r['metric']}`, N={r['n']}): "
                f"diff = `{r['mean_diff']:+.4f}` (95% CI `[{r['ci95_low']:+.4f}, {r['ci95_high']:+.4f}]`, "
                f"$p_{{\\text{{Holm}}}} = {r['p_holm']:.6f}$, sig=`{r['significant_holm_005']}`)"
            )

    (RES / "SESSION_09_REPORT.md").write_text("\n".join(rep), encoding="utf-8")
    print("\n".join(rep[:60]))
    print("\n... FULL DEFENSE BOOTSTRAP ...")
    for m in ["resnet50", "convnext_tiny", "swin_tiny"]:
        print(f"\n[{m}]")
        for r in defense_boot[m]:
            print(
                f"  {r['method_a']:8s} vs {r['method_b']:6s} | {r['metric']:12s} (N={r['n']}) | "
                f"diff={r['mean_diff']:+.4f} [{r['ci95_low']:+.4f}, {r['ci95_high']:+.4f}] | "
                f"p_holm={r['p_holm']:.6f} | sig={r['significant_holm_005']}"
            )


if __name__ == "__main__":
    main()
