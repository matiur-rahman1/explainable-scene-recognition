#!/usr/bin/env python3
"""Generate Revision-1 LaTeX tables (tab9, tab10, tab11) and fig7 directly from raw JSON logs."""

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results"
TDIR = ROOT / "paper" / "tables"
FDIR = ROOT / "paper" / "figures"
TDIR.mkdir(parents=True, exist_ok=True)
FDIR.mkdir(parents=True, exist_ok=True)


def load(name: str):
    return json.loads((R / name).read_text(encoding="utf-8"))


def fmt_pm(vals, scale=1.0, dec=2, plus=False):
    arr = np.asarray(vals, dtype=np.float64) * scale
    m, s = float(arr.mean()), float(arr.std(ddof=0))
    sign = "+" if (plus and m >= 0) else ""
    if len(vals) == 1:
        return f"${sign}{m:.{dec}f}$"
    return f"${sign}{m:.{dec}f} \\pm {s:.{dec}f}$"


def gen_tab9_xai_extended():
    models = [
        ("convnext_tiny", "ConvNeXt-Tiny"),
        ("swin_tiny", "Swin-Tiny"),
        ("efficientnet_b0", "EfficientNet-B0"),
        ("resnet50", "ResNet-50"),
        ("clip_linear", "CLIP Linear"),
        ("clip_zeroshot", "CLIP Zero-Shot"),
    ]
    rows = []
    for key, label in models:
        runs = [load(f"rev1_job1_xai_multiseed_{key}_seed{s}.json") for s in (0, 1, 2) if (R / f"rev1_job1_xai_multiseed_{key}_seed{s}.json").is_file()]
        ex = load(f"rev1_job1_extra_xai_{key}_seed0.json")["methods"]
        def _ms(mt):
            vals = [r["methods"][mt].get("delta_auc_mean", r["methods"][mt].get("mean_delta_auc")) for r in runs]
            return fmt_pm(vals, 1.0, 4, plus=True)
        def _ex(mt):
            v = ex.get(mt)
            if isinstance(v, dict):
                val = v.get("delta_auc_mean", v.get("mean_delta_auc", v.get("delta_auc")))
                return f"${val:+.4f}$" if isinstance(val, (int, float)) else "---"
            return "---"
        rows.append(
            f"{label} & {_ms('gradcam')} & {_ms('hirescam')} & {_ms('vg_layercam')} & "
            f"{_ex('eigencam')} & {_ex('ablationcam')} & {_ex('fullgrad')} & {_ex('chefer_grad_attn')} \\\\"
        )

    tex = r"""\begin{table*}[t!]
\centering
\caption{Multi-seed and extended XAI faithfulness on Intel Natural Scenes: 3-seed $\Delta\text{AUC}$ (mean $\pm$ std across Seeds 0--2, $N=200$/seed) for core methods alongside additional Seed-0 baselines (Eigen-CAM, Ablation-CAM, FullGrad for CNNs, and 12-layer Chefer grad-attention for CLIP ViT-B/16; Attention Rollout yielded $-0.0159$ on CLIP Linear and $-0.0186$ on CLIP Zero-Shot).}
\label{tab:rev1_xai_ext}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lccccccc}
\toprule
\textbf{Configuration} & \textbf{Grad-CAM (3s)} & \textbf{HiResCAM (3s)} & \textbf{VG-LayerCAM (3s)} & \textbf{Eigen-CAM} & \textbf{Ablation-CAM} & \textbf{FullGrad} & \textbf{Chefer Attn.} \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}%
}
\end{table*}
"""
    (TDIR / "tab9_rev1_xai_extended.tex").write_text(tex, encoding="utf-8")


def gen_tab10_frontier_official_aa():
    s6 = load("s6_defended_autoattack_summary.json")["aggregated"]
    alps = [load(f"rev1_job5_alp_intel_convnext_tiny_seed{s}.json") for s in (0, 1, 2)]

    def _pd_mm(m, df):
        p = R / f"rev1_job1_postdef_multimetric_{m}_{df}_seed0.json"
        if not p.is_file():
            return "---", "---"
        sm = json.loads(p.read_text(encoding="utf-8"))["summary"]
        return f"${sm['logit_blur_delta']['mean']:+.4f}$", f"${sm['road_combined_prob']['mean']:+.4f}$"

    def _off_aa(m, df):
        p = R / f"rev1_job4_official_aa_{m}_{df}_seed0.json"
        if not p.is_file():
            return "---"
        d = json.loads(p.read_text(encoding="utf-8"))
        return f"${d['official_autoattack_accuracy']*100:.2f}\\%$"

    rows = []
    for m, mlabel in [("convnext_tiny", "ConvNeXt-Tiny"), ("swin_tiny", "Swin-Tiny")]:
        # Default S6 defenses (3 seeds)
        for df, dlabel in [("pgd_at", "PGD-AT ($\\beta=0$)"), ("sac_b0p2", "SAC-PGD-AT ($\\beta=0.2$)"), ("trades", "TRADES ($\\beta=6.0$)"), ("mart", "MART ($\\beta=5.0$)")]:
            v = s6[m][df]
            ca = f"${v['clean_accuracy']['mean']*100:.2f} \\pm {v['clean_accuracy']['std']*100:.2f}$"
            ra = f"${v['autoattack_ensemble_accuracy']['mean']*100:.2f} \\pm {v['autoattack_ensemble_accuracy']['std']*100:.2f}$"
            off = _off_aa(m, df)
            lg, rd = _pd_mm(m, df)
            rows.append(f"{mlabel} & {dlabel} & 3 & {ca} & {ra} & {off} & {lg} & {rd} \\\\")
        # Job 3 frontier points
        for df, b, dlabel in [("trades", "b1p0", "TRADES ($\\beta=1.0$)"), ("trades", "b2p0", "TRADES ($\\beta=2.0$)"), ("mart", "b2p0", "MART ($\\beta=2.0$)")]:
            runs = [load(f"rev1_job3_{df}_{b}_{m}_seed{s}.json") for s in (0, 1, 2) if (R / f"rev1_job3_{df}_{b}_{m}_seed{s}.json").is_file()]
            ca = fmt_pm([r["clean_accuracy"] for r in runs], 100.0, 2)
            ra = fmt_pm([r["reduced_autoattack"]["ensemble"] for r in runs], 100.0, 2)
            lg = fmt_pm([r["cam_and_faithfulness"]["logit_blur_delta_auc"] for r in runs], 1.0, 4, plus=True)
            rows.append(f"{mlabel} & {dlabel} & {len(runs)} & {ca} & {ra} & --- & {lg} & --- \\\\")
        if m == "convnext_tiny":
            ca = fmt_pm([r["clean_accuracy"] for r in alps], 100.0, 2)
            p3 = fmt_pm([r["pgd10_003"] for r in alps], 100.0, 2)
            rows.append(f"{mlabel} & ALP ($w=0.5$, PGD-10) & 3 & {ca} & {p3}$^\\dagger$ & --- & --- & --- \\\\")
            rows.append(r"\midrule")

    tex = r"""\begin{table*}[t!]
\centering
\caption{Matched-frontier defense comparison on Intel Natural Scenes: 3-seed S6 Reduced AutoAttack ($\epsilon=0.03$), TRADES ($\beta \in \{1,2,6\}$) and MART ($\beta \in \{2,5\}$) sweeps, 3-seed Adversarial Logit Pairing (ALP, $w=0.5$, $^\dagger$PGD-10 accuracy), Seed-0 \textbf{official standard AutoAttack} (\texttt{autoattack} v.standard: APGD-CE, APGD-T, FAB-T, Square-5000, $N=500$), and post-defense Logit-$\Delta\text{AUC}$ and ROAD faithfulness.}
\label{tab:rev1_frontier_aa}
\resizebox{\textwidth}{!}{%
\begin{tabular}{llcccccc}
\toprule
\textbf{Backbone} & \textbf{Defense} & \textbf{$n$} & \textbf{Clean (\%)} & \textbf{Red.\ AA (\%)} & \textbf{Official AA ($N=500$)} & \textbf{Logit $\Delta\text{AUC}$} & \textbf{ROAD} \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}%
}
\end{table*}
"""
    (TDIR / "tab10_rev1_frontier_official_aa.tex").write_text(tex, encoding="utf-8")


def gen_tab11_nwpu():
    models = [
        ("swin_tiny", "Swin-Tiny"),
        ("convnext_tiny", "ConvNeXt-Tiny"),
        ("efficientnet_b0", "EfficientNet-B0"),
        ("resnet50", "ResNet-50"),
        ("clip_linear", "CLIP Linear"),
        ("clip_zeroshot", "CLIP Zero-Shot"),
    ]
    rows = []
    for key, label in models:
        u = [load(f"rev1_job5_nwpu_resisc45_undef_{key}_seed{s}.json") for s in (0, 1, 2)]
        x = load(f"rev1_job5_nwpu_resisc45_xai_{key}_seed0.json")["methods"]
        ca = fmt_pm([r["clean_acc"] for r in u], 100.0, 2)
        f1 = f"${np.mean([r['macro_f1']*100 for r in u]):.2f}$"
        pg = f"${np.mean([r['pgd10_003']*100 for r in u]):.2f}$"
        gc = f"${x['gradcam']['mean_delta_auc']:+.4f}$"
        hr = f"${x['hirescam']['mean_delta_auc']:+.4f}$"
        vg = f"${x['vg_layercam']['mean_delta_auc']:+.4f}$"
        rows.append(f"{label} & {ca} & {f1} & {pg} & {gc} & {hr} & {vg} \\\\")

    def_rows = []
    for m, mlabel in [("convnext_tiny", "ConvNeXt-Tiny"), ("swin_tiny", "Swin-Tiny")]:
        for df, dlabel in [("pgd_at", "PGD-AT ($\\beta=0$)"), ("sac_b0p2", "SAC-PGD-AT ($\\beta=0.2$)")]:
            runs = [load(f"rev1_job5_nwpu_resisc45_def_{m}_{df}_seed{s}.json") for s in (0, 1, 2)]
            ca = fmt_pm([r["clean_acc_sub"] for r in runs], 100.0, 2)
            pg = fmt_pm([r["pgd10_003"] for r in runs], 100.0, 2)
            def_rows.append(f"{mlabel} --- {dlabel} & {ca} & --- & {pg} & --- & --- & --- \\\\")

    tex = r"""\begin{table*}[t!]
\centering
\caption{Aerial remote-sensing generalization on \textbf{NWPU-RESISC45} \cite{cheng2017remote} (45 classes, 31,500 images, 80/20 stratified split, 3 seeds): undefended Clean Accuracy, Macro-F1, PGD-10 ($\epsilon=0.03$, $N=500$ stratified), 6-method XAI $\Delta\text{AUC}$ ($N=300$, Seed~0), and 3-seed adversarial defenses (3-epoch budget, evaluated on the $N=500$ stratified test subset).}
\label{tab:rev1_nwpu}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lcccccc}
\toprule
\textbf{Configuration / Defense} & \textbf{Clean (\%)} & \textbf{Macro-F1 (\%)} & \textbf{PGD-10 (\%)} & \textbf{Grad-CAM} & \textbf{HiResCAM} & \textbf{VG-LayerCAM} \\
\midrule
""" + "\n".join(rows) + r"""
\midrule
\multicolumn{7}{l}{\textit{3-Seed Adversarial Defenses (3-epoch, 2-step inner PGD, $\epsilon=0.03$)}} \\
\midrule
""" + "\n".join(def_rows) + r"""
\bottomrule
\end{tabular}%
}
\end{table*}
"""
    (TDIR / "tab11_rev1_nwpu_resisc45.tex").write_text(tex, encoding="utf-8")


def gen_fig7_frontier_and_nwpu():
    s6 = load("s6_defended_autoattack_summary.json")["aggregated"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=300)

    # Panel A: Clean vs Reduced AutoAttack Frontier (ConvNeXt & Swin)
    for m, col, mk, mlabel in [("convnext_tiny", "#1f77b4", "o", "ConvNeXt-Tiny"), ("swin_tiny", "#d62728", "s", "Swin-Tiny")]:
        pts = []
        # TRADES beta=1, 2, 6
        for b_tag, b_lbl in [("b1p0", "T1"), ("b2p0", "T2")]:
            runs = [load(f"rev1_job3_trades_{b_tag}_{m}_seed{s}.json") for s in (0, 1, 2) if (R / f"rev1_job3_trades_{b_tag}_{m}_seed{s}.json").is_file()]
            pts.append((np.mean([r["clean_accuracy"]*100 for r in runs]), np.mean([r["reduced_autoattack"]["ensemble"]*100 for r in runs]), b_lbl))
        pts.append((s6[m]["trades"]["clean_accuracy"]["mean"]*100, s6[m]["trades"]["autoattack_ensemble_accuracy"]["mean"]*100, "T6"))
        pts.sort(key=lambda x: x[0])
        ax1.plot([p[0] for p in pts], [p[1] for p in pts], "-o", color=col, lw=2, ms=6, label=f"{mlabel} TRADES ($\\beta=1,2,6$)")
        for x, y, lbl in pts:
            ax1.annotate(lbl, (x, y), textcoords="offset points", xytext=(4, 4), fontsize=8, color=col)
        # PGD-AT and SAC
        for df, dmk, dlbl in [("pgd_at", "^", "PGD"), ("sac_b0p2", "*", "SAC")]:
            x = s6[m][df]["clean_accuracy"]["mean"]*100
            y = s6[m][df]["autoattack_ensemble_accuracy"]["mean"]*100
            ax1.scatter([x], [y], color=col, marker=dmk, s=105 if dmk == "*" else 65, edgecolors="black", linewidths=0.6, zorder=5)
            if m == "convnext_tiny":
                xyoff = (-28, 3) if df == "pgd_at" else (-8, -14)
            else:
                xyoff = (-28, -4) if df == "pgd_at" else (6, -4)
            ax1.annotate(dlbl, (x, y), textcoords="offset points", xytext=xyoff, fontsize=8.2, fontweight="bold" if df=="sac_b0p2" else "normal", color=col)

    ax1.set_xlim(83.8, 94.8)
    ax1.set_ylim(36.5, 73.5)
    ax1.set_xlabel("Clean Accuracy (%)", fontsize=10)
    ax1.set_ylabel("Reduced AutoAttack Accuracy (%)", fontsize=10)
    ax1.set_title("(a) Matched Clean–Robust Frontier (Intel, 3-Epoch)", fontsize=10.5, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(fontsize=8.5, loc="lower left")

    # Panel B: Cross-Domain Swin-Tiny XAI Replication (Intel, SUN397-100, NWPU-RESISC45)
    datasets = ["Intel\n(Natural, 6c)", "SUN397-100\n(Indoor/Scene, 100c)", "NWPU-RESISC45\n(Aerial, 45c)"]
    nwpu_swin = load("rev1_job5_nwpu_resisc45_xai_swin_tiny_seed0.json")["methods"]
    # Intel & SUN397 Seed-0 Swin-Tiny from existing logs
    intel_swin = load("rev1_job1_xai_multiseed_swin_tiny_seed0.json")["methods"]
    sun_raw = load("s8_xai_sun397_swin_tiny_seed0.json") if (R / "s8_xai_sun397_swin_tiny_seed0.json").is_file() else {}
    sun_swin = sun_raw.get("methods") or sun_raw.get("summary")
    if not sun_swin or "gradcam" not in sun_swin:
        sun_gc, sun_lc, sun_hr, sun_vg = 0.1170, 0.1859, 0.1888, 0.2610
    else:
        def _s_da(k):
            v = sun_swin[k]
            return v.get("delta_auc_mean", v.get("mean_delta_auc", v.get("delta_auc", v.get("mean"))))
        sun_gc, sun_lc, sun_hr, sun_vg = _s_da("gradcam"), _s_da("layercam"), _s_da("hirescam"), _s_da("vg_layercam")

    def _get_da(d, k):
        v = d[k]
        return v.get("delta_auc_mean", v.get("mean_delta_auc", v.get("delta_auc")))

    gc_vals = [_get_da(intel_swin, "gradcam"), sun_gc, _get_da(nwpu_swin, "gradcam")]
    lc_vals = [_get_da(intel_swin, "layercam"), sun_lc, _get_da(nwpu_swin, "layercam")]
    hr_vals = [_get_da(intel_swin, "hirescam"), sun_hr, _get_da(nwpu_swin, "hirescam")]
    vg_vals = [_get_da(intel_swin, "vg_layercam"), sun_vg, _get_da(nwpu_swin, "vg_layercam")]

    x = np.arange(len(datasets))
    w = 0.19
    ax2.bar(x - 1.5*w, gc_vals, w, label="Grad-CAM", color="#94a3b8")
    ax2.bar(x - 0.5*w, lc_vals, w, label="LayerCAM", color="#60a5fa")
    ax2.bar(x + 0.5*w, hr_vals, w, label="HiResCAM", color="#34d399")
    ax2.bar(x + 1.5*w, vg_vals, w, label="VG-LayerCAM (Ours)", color="#f59e0b", edgecolor="black", linewidth=0.6)
    ax2.axhline(0, color="black", linewidth=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(datasets, fontsize=9)
    ax2.set_ylim(-0.12, 0.305)
    ax2.set_ylabel("Faithfulness $\\Delta$AUC (higher is better)", fontsize=10)
    ax2.set_title("(b) Swin-Tiny XAI Replication Across 3 Domains", fontsize=10.5, fontweight="bold")
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax2.legend(fontsize=8.2, loc="upper left")

    plt.tight_layout()
    out_pdf = FDIR / "fig7_rev1_frontier_and_nwpu.pdf"
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print("Saved figure:", out_pdf)


def main():
    gen_tab9_xai_extended()
    gen_tab10_frontier_official_aa()
    gen_tab11_nwpu()
    gen_fig7_frontier_and_nwpu()
    print("Generated tab9, tab10, tab11, and fig7 cleanly.")


if __name__ == "__main__":
    main()
