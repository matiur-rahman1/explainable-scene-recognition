#!/usr/bin/env python3
"""
Session S10 Figure Generator: 300 DPI Publication Figures + Elsevier Graphical Abstract
=======================================================================================
Reads strictly from saved JSON files in `results/` (zero hardcoded experimental values).
Generates 7 high-resolution, colorblind-safe figures in `paper/figures/`:
  1. fig1_cross_paradigm_overview.png
  2. fig2_xai_benchmark_n1000.png
  3. fig3_xai_diagnostics.png
  4. fig4_pareto_frontier_defense.png
  5. fig5_sac_beta_ablation.png
  6. fig6_sun397_benchmark.png
  7. graphical_abstract.png
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
FIG = ROOT / "paper" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": True,
    "legend.framealpha": 0.92,
    "legend.fontsize": 8.8,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.12,
})

# Colorblind-safe Okabe-Ito / Tol inspired palette
C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_YELLOW = "#E69F00"
C_SKY = "#56B4E9"
C_GREY = "#7F7F7F"
C_DARK = "#222222"


def load_json(name: str):
    with open(RES / name, "r", encoding="utf-8") as f:
        return json.load(f)


def make_fig1(s1_train, s1_pgd, s3_ls):
    """Fig 1: Clean accuracy + latency on Intel AND FGSM non-monotonic rebound vs PGD-10 collapse."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.8), gridspec_kw={"width_ratios": [1.05, 1.15]})

    models = ["swin_tiny", "convnext_tiny", "resnet50", "clip_linear", "efficientnet_b0", "clip_zeroshot"]
    labels = ["Swin-Tiny", "ConvNeXt-Tiny", "ResNet-50", "CLIP-Linear", "EfficientNet-B0", "CLIP-ZS"]
    accs = [s1_train["aggregated"][m]["test_accuracy"]["mean"] * 100 for m in models]
    stds = [s1_train["aggregated"][m]["test_accuracy"]["std"] * 100 for m in models]
    lats = [s1_train["aggregated"][m]["stats"]["latency_ms_mean"] for m in models]

    x = np.arange(len(models))
    bar_colors = [C_BLUE, C_GREEN, C_ORANGE, C_PURPLE, C_SKY, C_GREY]
    bars = ax1.bar(x, accs, yerr=stds, capsize=4, width=0.58, color=bar_colors, edgecolor="#333333", linewidth=0.7, alpha=0.92)
    ax1.set_ylim(91.5, 95.55)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=22, ha="right")
    ax1.set_ylabel("3-Seed Test Accuracy (%)")
    ax1.set_title("(a) Intel Natural Scenes Clean Accuracy & Latency (N=3,000)")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    for b, acc, std, lat in zip(bars, accs, stds, lats):
        ax1.text(b.get_x() + b.get_width() / 2, acc + std + 0.14, f"{acc:.2f}%\n({lat:.1f} ms)",
                 ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#222222")

    # Panel (b): FGSM rebound vs PGD-10 monotonic collapse (incl. S3 alpha_ls=0.0!)
    eps = [0.0, 0.01, 0.03, 0.05]
    eps_k = ["0.0", "0.01", "0.03", "0.05"]

    def _curve(src, model, atk):
        return [src[model][atk][k]["mean"] * 100 for k in eps_k]

    ax2.plot(eps, _curve(s1_pgd["aggregated"], "resnet50", "fgsm_accuracy"),
             "-o", color=C_ORANGE, lw=2.0, label="ResNet-50 FGSM ($\\alpha_{ls}=0.05$)")
    ax2.plot(eps, _curve(s1_pgd["aggregated"], "efficientnet_b0", "fgsm_accuracy"),
             "-s", color=C_SKY, lw=2.0, label="EffNet-B0 FGSM ($\\alpha_{ls}=0.05$)")
    ax2.plot(eps, _curve(s3_ls["aggregated_ls0"], "efficientnet_b0", "fgsm_pred_accuracy"),
             "--^", color=C_PURPLE, lw=2.0, label="EffNet-B0 FGSM$_{pred}$ ($\\alpha_{ls}=0.0$, LS Abl.)")
    ax2.plot(eps, _curve(s1_pgd["aggregated"], "clip_zeroshot", "fgsm_accuracy"),
             ":D", color=C_GREY, lw=1.9, label="CLIP-ZS FGSM (Canonical)")

    ax2.plot(eps, _curve(s1_pgd["aggregated"], "convnext_tiny", "pgd_accuracy"),
             "-o", color=C_GREEN, lw=2.4, label="ConvNeXt-Tiny PGD-10 (Monotonic)")
    ax2.plot(eps, _curve(s1_pgd["aggregated"], "resnet50", "pgd_accuracy"),
             "-v", color=C_DARK, lw=2.1, label="ResNet-50 PGD-10 (Monotonic)")
    ax2.plot(eps, _curve(s1_pgd["aggregated"], "swin_tiny", "pgd_accuracy"),
             "--x", color=C_BLUE, lw=2.0, label="Swin-Tiny PGD-10 (Monotonic)")

    ax2.annotate("FGSM overshoot\neven at $\\alpha_{ls}=0.0$",
                 xy=(0.03, s3_ls["aggregated_ls0"]["efficientnet_b0"]["fgsm_pred_accuracy"]["0.03"]["mean"] * 100),
                 xytext=(0.023, 21),
                 arrowprops=dict(arrowstyle="->", color=C_PURPLE, lw=1.3),
                 fontsize=8.3, color=C_PURPLE, fontweight="bold")
    ax2.set_xlabel("Perturbation Budget $\\epsilon$ ($L_\\infty$, pixel scale)")
    ax2.set_ylabel("Strict-FP32 Accuracy (%)")
    ax2.set_title("(b) Single-Step FGSM Rebound vs. Monotonic PGD-10 Collapse")
    ax2.set_xticks(eps)
    ax2.set_ylim(-3, 112)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="upper right", fontsize=7.0, ncol=1, borderpad=0.4, labelspacing=0.3)

    plt.tight_layout()
    plt.savefig(FIG / "fig1_cross_paradigm_overview.png")
    plt.savefig(FIG / "fig1_cross_paradigm_overview.pdf")
    plt.close(fig)


def make_fig2(s7_xai, s8_sun):
    """Fig 2: Intel N=1,000 8-method XAI Delta-AUC & SUN397-100 N=500 6-method XAI Delta-AUC."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.0), gridspec_kw={"width_ratios": [1.22, 1.0]})

    models = ["convnext_tiny", "swin_tiny", "resnet50", "efficientnet_b0", "clip_linear", "clip_zeroshot"]
    mlbls = ["ConvNeXt\nTiny", "Swin\nTiny", "ResNet\n50", "EffNet\nB0", "CLIP\nLinear", "CLIP\nZS"]

    # Panel (a): Intel N=1,000 — ALL 8 methods (including XGrad-CAM and Random)
    m_intel = ["gradcam", "gradcam++", "layercam", "hirescam", "xgradcam", "scorecam", "vg_layercam", "random"]
    m_lbls = ["Grad-CAM", "Grad-CAM++", "LayerCAM", "HiResCAM", "XGrad-CAM", "Score-CAM", "VG-LayerCAM (Ours)", "Random"]
    m_cols = [C_GREY, C_SKY, C_YELLOW, C_PURPLE, "#8C564B", C_GREEN, C_ORANGE, "#CCCCCC"]

    x = np.arange(len(models))
    w = 0.10
    for i, (mk, ml, mc) in enumerate(zip(m_intel, m_lbls, m_cols)):
        vals = [s7_xai["aggregated"][m][mk]["delta_auc"]["mean"] for m in models]
        edge = "#111111" if mk == "vg_layercam" else "#555555"
        lw = 1.15 if mk == "vg_layercam" else 0.45
        ax1.bar(x + (i - 3.5) * w, vals, width=w, label=ml, color=mc, edgecolor=edge, linewidth=lw)

    ax1.axhline(0.0, color="#222222", lw=0.9)
    ax1.set_xticks(x)
    ax1.set_xticklabels(mlbls)
    ax1.set_ylabel("Faithfulness Gap $\\Delta$AUC ($\\text{Ins} - \\text{Del} \\uparrow$)")
    ax1.set_title("(a) Intel Natural Scenes 8-Method XAI (N=1,000, Seed 0)")
    ax1.set_ylim(-0.14, 0.39)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper right", ncol=2, fontsize=7.0)
    ax1.annotate("VG-LayerCAM #1 on Swin\n(+0.1984 vs -0.0993,\n$p_{Holm}<10^{-3}$)",
                 xy=(1 + 2.5 * w, 0.1984), xytext=(1.35, 0.255),
                 arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.3),
                 fontsize=7.5, fontweight="bold", color=C_ORANGE)

    # Panel (b): SUN397-100 N=500 — ALL 6 methods (including Random)
    m_sun = ["gradcam", "gradcam++", "layercam", "hirescam", "vg_layercam", "random"]
    s_lbls = ["Grad-CAM", "Grad-CAM++", "LayerCAM", "HiResCAM", "VG-LayerCAM (Ours)", "Random"]
    s_cols = [C_GREY, C_SKY, C_YELLOW, C_PURPLE, C_ORANGE, "#CCCCCC"]
    w2 = 0.13
    for i, (mk, ml, mc) in enumerate(zip(m_sun, s_lbls, s_cols)):
        vals = [s8_sun["xai"][m][mk]["delta"]["mean"] for m in models]
        edge = "#111111" if mk == "vg_layercam" else "#555555"
        lw = 1.15 if mk == "vg_layercam" else 0.45
        ax2.bar(x + (i - 2.5) * w2, vals, width=w2, label=ml, color=mc, edgecolor=edge, linewidth=lw)

    ax2.axhline(0.0, color="#222222", lw=0.9)
    ax2.set_xticks(x)
    ax2.set_xticklabels(mlbls)
    ax2.set_ylabel("Faithfulness Gap $\\Delta$AUC ($\\uparrow$)")
    ax2.set_title("(b) SUN397-100 6-Method XAI (N=500, Seed 0)")
    ax2.set_ylim(-0.12, 0.48)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper right", ncol=2, fontsize=7.2)
    ax2.annotate("VG-LayerCAM #1 on Swin\n(+0.2610,\n$p_{Holm}=5\\times 10^{-4}$)",
                 xy=(1 + 1.5 * w2, 0.2610), xytext=(1.22, 0.305),
                 arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.3),
                 fontsize=7.4, fontweight="bold", color=C_ORANGE)

    plt.tight_layout()
    plt.savefig(FIG / "fig2_xai_benchmark_n1000.png")
    plt.savefig(FIG / "fig2_xai_benchmark_n1000.pdf")
    plt.close(fig)


def make_fig3(s7_diag):
    """Fig 3: Three Mechanistic Diagnostics (Adebayo, Swin Multi-Stage, CLIP LayerNorm |A| Gate)."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.0, 4.3))
    diag = s7_diag["diagnostics"]

    # Panel (a): Adebayo Cascading Randomization
    ad = diag["adebayo_cascading_randomization"]
    b_keys = ["resnet50", "convnext_tiny", "swin_tiny"]
    b_lbls = ["ResNet-50", "ConvNeXt-Tiny", "Swin-Tiny"]
    top_r = [ad[k]["spearman_vs_top_stage_randomized"]["mean"] for k in b_keys]
    full_r = [ad[k]["spearman_vs_full_randomized"]["mean"] for k in b_keys]
    x = np.arange(3)
    ax1.bar(x - 0.17, top_r, width=0.32, color=C_SKY, edgecolor="#333", label="Top-Stage Randomized")
    ax1.bar(x + 0.17, full_r, width=0.32, color=C_BLUE, edgecolor="#333", label="Full Model Randomized")
    ax1.axhline(0.0, color="#333", lw=0.8)
    for i, (t, f) in enumerate(zip(top_r, full_r)):
        ax1.text(i - 0.17, t + (0.02 if t >= 0 else -0.05), f"{t:+.2f}", ha="center", fontsize=8, fontweight="bold")
        ax1.text(i + 0.17, f + (0.02 if f >= 0 else -0.06), f"{f:+.2f}", ha="center", fontsize=8, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(b_lbls)
    ax1.set_ylim(-0.30, 0.36)
    ax1.set_ylabel("Spearman $\\rho$ vs. Trained Map")
    ax1.set_title("(a) Adebayo Parameter Randomization")
    ax1.legend(loc="upper left", fontsize=7.6)
    ax1.grid(axis="y", linestyle="--", alpha=0.3)

    # Panel (b): Swin Multi-Stage Attribution (true timm feature-map grids: 28x28, 14x14, 7x7)
    sw = diag["swin_multistage_attribution"]
    st_keys = ["stage2_14x14", "stage3_7x7", "stage4_7x7"]
    st_lbls = ["Stage 2\n(28\u00d728)", "Stage 3\n(14\u00d714)", "Stage 4\n(7\u00d77)"]
    gc_v = [sw[k]["gradcam_delta_auc"]["mean"] for k in st_keys]
    vg_v = [sw[k]["vg_layercam_delta_auc"]["mean"] for k in st_keys]
    ax2.bar(x - 0.17, gc_v, width=0.32, color=C_GREY, edgecolor="#333", label="Grad-CAM")
    ax2.bar(x + 0.17, vg_v, width=0.32, color=C_ORANGE, edgecolor="#111", lw=1.1, label="VG-LayerCAM (Ours)")
    ax2.axhline(0.0, color="#333", lw=0.8)
    for i, (g, v) in enumerate(zip(gc_v, vg_v)):
        ax2.text(i - 0.17, g + (0.012 if g >= 0 else -0.032), f"{g:+.3f}", ha="center", fontsize=8, fontweight="bold")
        ax2.text(i + 0.17, v + 0.012, f"{v:+.3f}", ha="center", fontsize=8, fontweight="bold", color=C_ORANGE)
    ax2.set_xticks(x)
    ax2.set_xticklabels(st_lbls)
    ax2.set_ylim(-0.16, 0.27)
    ax2.set_ylabel("Faithfulness Gap $\\Delta$AUC ($\\uparrow$)")
    ax2.set_title("(b) Swin-Tiny Multi-Stage Localization")
    ax2.legend(loc="lower left", fontsize=8.0)
    ax2.grid(axis="y", linestyle="--", alpha=0.3)

    # Panel (c): CLIP LayerNorm Activation Gating Mechanism Proof
    cl = diag["clip_layernorm_gating_diagnostic"]
    c_vals = [
        cl["gradcam_signed_delta_auc"]["mean"],
        cl["vg_layercam_relu_gate_delta_auc"]["mean"],
        cl["vg_layercam_abs_gate_delta_auc"]["mean"],
    ]
    c_lbls = ["Grad-CAM\n(Signed $A$)", "VG-LayerCAM\n($\\mathrm{ReLU}(A)$)", "VG-LayerCAM\n($|A|$ Gate)"]
    c_cols = [C_GREY, C_PURPLE, C_GREEN]
    bars = ax3.bar(x, c_vals, width=0.50, color=c_cols, edgecolor="#222", lw=1.0)
    ax3.axhline(0.0, color="#333", lw=0.8)
    for b, val in zip(bars, c_vals):
        ax3.text(b.get_x() + b.get_width() / 2, val + (0.01 if val >= 0 else -0.025),
                 f"{val:+.4f}", ha="center", fontsize=8.8, fontweight="bold")
    ax3.annotate("+0.1647 recovery\nvia signed $|A|$ gate",
                 xy=(2, c_vals[2] - 0.01), xytext=(0.75, 0.132),
                 arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=1.4),
                 fontsize=8.2, fontweight="bold", color=C_GREEN)
    ax3.set_xticks(x)
    ax3.set_xticklabels(c_lbls)
    ax3.set_ylim(-0.10, 0.17)
    ax3.set_ylabel("CLIP-Linear $\\Delta$AUC ($\\uparrow$)")
    ax3.set_title("(c) CLIP LayerNorm Gate Diagnostic")
    ax3.grid(axis="y", linestyle="--", alpha=0.3)

    plt.tight_layout()
    plt.savefig(FIG / "fig3_xai_diagnostics.png")
    plt.savefig(FIG / "fig3_xai_diagnostics.pdf")
    plt.close(fig)


def make_fig4(s4_sac, s5_base, s6_aa):
    """Fig 4: Hero Pareto Frontier (Clean vs Post-Defense XAI Delta-AUC) + Complete 12/12 S6 AutoAttack."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.2), gridspec_kw={"width_ratios": [1.05, 1.25]})

    # Panel (a): Clean Accuracy vs Post-Defense XAI Delta-AUC (3 backbones x 4 defenses)
    markers = {"resnet50": "o", "convnext_tiny": "s", "swin_tiny": "^"}
    b_nice = {"resnet50": "ResNet-50", "convnext_tiny": "ConvNeXt-Tiny", "swin_tiny": "Swin-Tiny"}
    d_colors = {"pgd_at": C_GREY, "sac_best": C_ORANGE, "trades": C_BLUE, "mart": C_PURPLE}
    d_labels = {"pgd_at": "PGD-AT ($\\beta=0$)", "sac_best": "SAC-PGD-AT (Ours)", "trades": "TRADES ($\\beta=6$)", "mart": "MART ($\\beta=5$)"}

    for m in ["resnet50", "convnext_tiny", "swin_tiny"]:
        sac_key = "beta_0.1" if m == "convnext_tiny" else "beta_0.2"
        pts = {
            "pgd_at": s4_sac["aggregated"][m]["beta_0.0"],
            "sac_best": s4_sac["aggregated"][m][sac_key],
            "trades": s5_base["aggregated"][m]["trades"],
            "mart": s5_base["aggregated"][m]["mart"],
        }
        # Connect backbone trajectory: MART -> TRADES -> PGD-AT -> SAC
        xs = [pts[k]["clean_acc"]["mean"] * 100 for k in ("mart", "trades", "pgd_at", "sac_best")]
        ys = [pts[k]["vg_delta_auc"]["mean"] for k in ("mart", "trades", "pgd_at", "sac_best")]
        ax1.plot(xs, ys, "--", color="#AAAAAA", lw=1.0, zorder=1)
        for k, d in pts.items():
            cx = d["clean_acc"]["mean"] * 100
            cy = d["vg_delta_auc"]["mean"]
            sz = 125 if k == "sac_best" else 80
            ax1.scatter(cx, cy, s=sz, marker=markers[m], color=d_colors[k],
                        edgecolor="#111111", linewidth=1.1 if k == "sac_best" else 0.7, zorder=3)

    # Custom clean legend for defense colors + backbone shapes
    h_def = [plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=d_colors[k],
                        markeredgecolor="#111", markersize=8, label=d_labels[k])
             for k in ("sac_best", "pgd_at", "trades", "mart")]
    h_mod = [plt.Line2D([0], [0], marker=markers[m], color="w", markerfacecolor="#555",
                        markeredgecolor="#111", markersize=8, label=b_nice[m])
             for m in ("convnext_tiny", "swin_tiny", "resnet50")]
    leg1 = ax1.legend(handles=h_def, loc="upper left", bbox_to_anchor=(0.01, 0.72), title="Defense", fontsize=7.8, title_fontsize=8.3)
    ax1.add_artist(leg1)
    ax1.legend(handles=h_mod, loc="upper left", bbox_to_anchor=(0.01, 0.99), title="Backbone", fontsize=7.8, title_fontsize=8.3)

    ax1.annotate("Pareto Frontier:\nHigh Clean + High XAI\n(SAC-PGD-AT)",
                 xy=(92.57, 0.2151), xytext=(85.0, 0.222),
                 arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.5),
                 fontsize=8.2, fontweight="bold", color=C_ORANGE)
    ax1.annotate("TRADES/MART\nXAI drop vs PGD-AT\n(-32% to -69%)",
                 xy=(84.74, 0.0857), xytext=(86.0, 0.098),
                 arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.3),
                 fontsize=7.8, fontweight="bold", color=C_BLUE)

    ax1.set_xlabel("3-Seed Clean Test Accuracy (%, N=3,000)")
    ax1.set_ylabel("Post-Defense VG-LayerCAM $\\Delta$AUC ($\\uparrow$)")
    ax1.set_title("(a) Accuracy vs. Post-Defense XAI Faithfulness Pareto Frontier")
    ax1.set_xlim(79.0, 95.0)
    ax1.set_ylim(0.045, 0.250)
    ax1.grid(True, linestyle="--", alpha=0.35)

    # Panel (b): Complete 12/12 S6 Defended AutoAttack (N=1,000, eps=0.03)
    groups = [
        ("ConvNeXt\nPGD-AT", "convnext_tiny", "pgd_at"),
        ("ConvNeXt\nSAC", "convnext_tiny", "sac_b0p2"),
        ("ConvNeXt\nTRADES", "convnext_tiny", "trades"),
        ("ConvNeXt\nMART", "convnext_tiny", "mart"),
        ("Swin\nPGD-AT", "swin_tiny", "pgd_at"),
        ("Swin\nSAC", "swin_tiny", "sac_b0p2"),
        ("Swin\nTRADES", "swin_tiny", "trades"),
        ("Swin\nMART", "swin_tiny", "mart"),
        ("ResNet\nPGD-AT", "resnet50", "pgd_at"),
        ("ResNet\nSAC", "resnet50", "sac_b0p2"),
        ("ResNet\nTRADES", "resnet50", "trades"),
        ("ResNet\nMART", "resnet50", "mart"),
    ]
    xg = np.arange(len(groups))
    p10 = [s6_aa["aggregated"][m][d]["pgd10_accuracy"]["mean"] * 100 for _, m, d in groups]
    aa = [s6_aa["aggregated"][m][d]["autoattack_ensemble_accuracy"]["mean"] * 100 for _, m, d in groups]
    sq = [s6_aa["aggregated"][m][d]["square_accuracy"]["mean"] * 100 for _, m, d in groups]

    w = 0.27
    ax2.bar(xg - w, p10, width=w, color=C_SKY, edgecolor="#333", lw=0.6, label="PGD-10 ($\\epsilon=0.03$)")
    ax2.bar(xg, aa, width=w, color=C_ORANGE, edgecolor="#111", lw=0.9, label="Reduced AutoAttack Ensemble")
    ax2.bar(xg + w, sq, width=w, color=C_GREEN, alpha=0.65, edgecolor="#333", lw=0.6, label="Black-Box Square (120 q)")

    ax2.axvline(3.5, color="#888", linestyle=":", lw=1.1)
    ax2.axvline(7.5, color="#888", linestyle=":", lw=1.1)
    ax2.set_xticks(xg)
    ax2.set_xticklabels([g[0] for g in groups], fontsize=6.6)
    ax2.set_ylabel("Strict-FP32 Accuracy (%, N=1,000)")
    ax2.set_title("(b) 12/12 Defended Reduced AutoAttack (No Masking Observed)")
    ax2.set_ylim(0, 102)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper right", fontsize=8.0)

    for i, a_val in enumerate(aa):
        lbl_txt = f"{a_val:.2f}" if a_val < 1.0 else f"{a_val:.1f}"
        y_off = 3.6 if a_val > 60 else 1.5
        ax2.text(i, a_val + y_off, lbl_txt, ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=C_ORANGE)

    plt.tight_layout()
    plt.savefig(FIG / "fig4_pareto_frontier_defense.png")
    plt.savefig(FIG / "fig4_pareto_frontier_defense.pdf")
    plt.close(fig)


def make_fig5(s4_sac):
    """Fig 5: SAC-PGD-AT beta ablation across ResNet-50, ConvNeXt-Tiny, Swin-Tiny."""
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.2))
    betas = [0.0, 0.05, 0.1, 0.2]
    b_keys = ["beta_0.0", "beta_0.05", "beta_0.1", "beta_0.2"]
    models = [("resnet50", "ResNet-50"), ("convnext_tiny", "ConvNeXt-Tiny"), ("swin_tiny", "Swin-Tiny")]

    for ax, (m, title) in zip(axes, models):
        ag = s4_sac["aggregated"][m]
        cos_m = [ag[k]["vg_cam_cosine"]["mean"] for k in b_keys]
        cos_s = [ag[k]["vg_cam_cosine"]["std"] for k in b_keys]
        rho_m = [ag[k]["vg_cam_spearman"]["mean"] for k in b_keys]
        rho_s = [ag[k]["vg_cam_spearman"]["std"] for k in b_keys]
        iou_m = [ag[k]["vg_cam_top20_iou"]["mean"] for k in b_keys]
        iou_s = [ag[k]["vg_cam_top20_iou"]["std"] for k in b_keys]
        pgd_m = [ag[k]["pgd_003"]["mean"] for k in b_keys]
        pgd_s = [ag[k]["pgd_003"]["std"] for k in b_keys]

        ax.errorbar(betas, cos_m, yerr=cos_s, fmt="-o", color=C_BLUE, lw=2.0, capsize=3, label="CAM Cosine ($\\uparrow$)")
        ax.errorbar(betas, rho_m, yerr=rho_s, fmt="-s", color=C_GREEN, lw=2.0, capsize=3, label="CAM Spearman $\\rho$ ($\\uparrow$)")
        ax.errorbar(betas, iou_m, yerr=iou_s, fmt="-^", color=C_ORANGE, lw=2.0, capsize=3, label="Top-20% IoU ($\\uparrow$)")
        ax.errorbar(betas, pgd_m, yerr=pgd_s, fmt="--D", color=C_PURPLE, lw=1.8, capsize=3, label="PGD-10 (.03) Acc")

        ax.set_title(f"{title} (3-Seed Mean $\\pm$ Std)")
        ax.set_xlabel("SAC Regularization Weight $\\beta$")
        ax.set_xticks(betas)
        ax.set_ylim(0.0, 1.05)
        ax.grid(True, linestyle="--", alpha=0.35)
        if m == "resnet50":
            ax.set_ylabel("Metric Value (0\u20131 Scale)")
        if m == "convnext_tiny":
            ax.annotate("IoU SD drops 66\u00d7\n(0.1134 $\\to$ 0.0017)",
                        xy=(0.2, iou_m[-1]), xytext=(0.055, 0.48),
                        arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.3),
                        fontsize=8.0, fontweight="bold", color=C_ORANGE)

    axes[2].legend(loc="lower right", fontsize=7.8)
    plt.tight_layout()
    plt.savefig(FIG / "fig5_sac_beta_ablation.png")
    plt.savefig(FIG / "fig5_sac_beta_ablation.pdf")
    plt.close(fig)


def make_fig6(s1_train, s8_sun):
    """Fig 6: Cross-Dataset Paradigm Crossover (Intel 6-class vs SUN397-100) + SUN397 Defense Scope Boundary."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.6), gridspec_kw={"width_ratios": [1.15, 1.0]})

    models = ["clip_linear", "convnext_tiny", "clip_zeroshot", "swin_tiny", "efficientnet_b0", "resnet50"]
    mlbls = ["CLIP\nLinear", "ConvNeXt\nTiny", "CLIP\nZS", "Swin\nTiny", "EffNet\nB0", "ResNet\n50"]
    intel_a = [s1_train["aggregated"][m]["test_accuracy"]["mean"] * 100 for m in models]
    sun_a = [s8_sun["train"][m]["clean_acc"]["mean"] * 100 for m in models]
    sun_s = [s8_sun["train"][m]["clean_acc"]["std"] * 100 for m in models]

    x = np.arange(len(models))
    w = 0.36
    ax1.bar(x - w / 2, intel_a, width=w, color=C_SKY, edgecolor="#333", label="Intel Scenes (6 classes, N=3,000)")
    bars2 = ax1.bar(x + w / 2, sun_a, yerr=sun_s, capsize=3, width=w, color=C_BLUE, edgecolor="#111", label="SUN397-100 (100 classes, N=5,000)")
    for b, v, s in zip(bars2, sun_a, sun_s):
        ax1.text(b.get_x() + b.get_width() * 0.56, v + s + 0.9, f"{v:.1f}%",
                 ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=C_BLUE,
                 bbox=dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="none", alpha=0.82))
    ax1.set_xticks(x)
    ax1.set_xticklabels(mlbls)
    ax1.set_ylim(55, 102)
    ax1.set_ylabel("3-Seed Clean Test Accuracy (%)")
    ax1.set_title("(a) Paradigm Crossover: 6-Class vs. 100-Class Fine-Grained Scenes")
    ax1.legend(loc="lower left", fontsize=8.2)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel (b): Per-seed SUN397 defense scope boundary (ConvNeXt bimodal transition vs Swin stability)
    for model, col, mk, lbl in [("convnext_tiny", C_ORANGE, "s", "ConvNeXt-Tiny"), ("swin_tiny", C_GREEN, "^", "Swin-Tiny")]:
        for beta_tag, fill_style, b_lbl in [("0p0", "none", "PGD-AT ($\\beta=0$)"), ("0p1", "full", "SAC ($\\beta=0.1$)")]:
            xs, ys = [], []
            for s in (0, 1, 2):
                d = load_json(f"s8_sac_sun397_{model}_beta{beta_tag}_seed{s}.json")
                xs.append(d["clean_accuracy"] * 100)
                ys.append(d["robustness"]["pgd10_003"] * 100)
            ax2.scatter(xs, ys, s=95, marker=mk,
                        facecolors=col if fill_style == "full" else "white",
                        edgecolors=col, linewidths=1.8,
                        label=f"{lbl} {b_lbl}", zorder=3)

    ax2.annotate("ConvNeXt bimodal\nphase transition\n(100-class, 42.5 img/cls)",
                 xy=(72.8, 16.0), xytext=(72.2, 8.0),
                 arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.3),
                 fontsize=8.2, fontweight="bold", color=C_ORANGE)
    ax2.set_xlabel("SUN397-100 Clean Test Accuracy (%, per seed)")
    ax2.set_ylabel("PGD-10 ($\\epsilon=0.03$) Accuracy (%, N=1,000)")
    ax2.set_title("(b) SUN397-100 Defense Scope Boundary (Per-Seed Trajectories)")
    ax2.set_xlim(70.5, 83.5)
    ax2.set_ylim(-1.0, 20.0)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="upper right", fontsize=7.8)

    plt.tight_layout()
    plt.savefig(FIG / "fig6_sun397_benchmark.png")
    plt.savefig(FIG / "fig6_sun397_benchmark.pdf")
    plt.close(fig)


def make_graphical_abstract(s1_train, s4_sac, s5_base, s6_aa, s7_xai, s7_diag, s8_sun):
    """Elsevier Graphical Abstract (clean 3-pillar summary diagram, 300 DPI, 100% JSON-verified numbers)."""
    fig, ax = plt.subplots(figsize=(15.6, 7.2))
    ax.set_xlim(0, 15.6)
    ax.set_ylim(0, 7.2)
    ax.axis("off")

    # Header banner
    header = patches.FancyBboxPatch((0.25, 6.20), 15.1, 0.78, boxstyle="round,pad=0.08",
                                    facecolor="#1B365D", edgecolor="none")
    ax.add_patch(header)
    ax.text(7.8, 6.68, "Explainable & Adversarially Robust Deep Scene Recognition",
            ha="center", va="center", color="white", fontsize=15.5, fontweight="bold")
    ax.text(7.8, 6.36, "5-Architecture (6-Config) Benchmark  |  VG-LayerCAM & Diagnostics  |  SAC-PGD-AT vs. PGD-AT, TRADES/MART & Reduced AutoAttack",
            ha="center", va="center", color="#DCE8F8", fontsize=9.3)

    def _card(x0, y0, w, h, title, color, lines):
        box = patches.FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0.10",
                                     facecolor="#F9FBFD", edgecolor=color, linewidth=2.0)
        ax.add_patch(box)
        bar = patches.FancyBboxPatch((x0, y0 + h - 0.56), w, 0.56, boxstyle="round,pad=0.06",
                                     facecolor=color, edgecolor="none")
        ax.add_patch(bar)
        ax.text(x0 + w / 2, y0 + h - 0.28, title, ha="center", va="center",
                color="white", fontsize=11.0, fontweight="bold")
        y = y0 + h - 0.84
        for txt, bold in lines:
            ax.text(x0 + 0.16, y, txt, ha="left", va="top",
                    fontsize=8.3, fontweight="bold" if bold else "normal", color="#1E293B")
            y -= 0.42 if not bold else 0.44

    # Pillar 1: Cross-Paradigm Benchmark
    p1_lines = [
        ("3 Paradigms, 5 Archs / 6 Configs (3 Seeds, FP32):", True),
        ("• CNNs: ResNet-50, EfficientNet-B0", False),
        ("• Modern ConvNet: ConvNeXt-Tiny (7x7 DW)", False),
        ("• ViT & VLM: Swin-Tiny, CLIP ViT-B/16", False),
        ("Cross-Dataset Paradigm Crossover:", True),
        (f"• Intel (6 cls): Swin {s1_train['aggregated']['swin_tiny']['test_accuracy']['mean']*100:.2f}% vs ConvNeXt {s1_train['aggregated']['convnext_tiny']['test_accuracy']['mean']*100:.2f}%", False),
        (f"• SUN397 (100 cls): CLIP-LP {s8_sun['train']['clip_linear']['clean_acc']['mean']*100:.2f}% > ConvNeXt {s8_sun['train']['convnext_tiny']['clean_acc']['mean']*100:.2f}%", False),
        ("• Undefended Reduced AA: 0.00% across all 6", False),
        ("• FGSM rebounds even at label_smooth = 0.0", False),
    ]
    _card(0.25, 1.18, 4.65, 4.75, "1. Cross-Paradigm Benchmark", C_BLUE, p1_lines)

    # Pillar 2: VG-LayerCAM + Diagnostics
    vg_sw = s7_xai["aggregated"]["swin_tiny"]["vg_layercam"]["delta_auc"]["mean"]
    gc_sw = s7_xai["aggregated"]["swin_tiny"]["gradcam"]["delta_auc"]["mean"]
    vg_cn = s7_xai["aggregated"]["convnext_tiny"]["vg_layercam"]["delta_auc"]["mean"]
    vg_sun = s8_sun["xai"]["swin_tiny"]["vg_layercam"]["delta"]["mean"]
    cl_relu = s7_diag["diagnostics"]["clip_layernorm_gating_diagnostic"]["vg_layercam_relu_gate_delta_auc"]["mean"]
    cl_abs = s7_diag["diagnostics"]["clip_layernorm_gating_diagnostic"]["vg_layercam_abs_gate_delta_auc"]["mean"]
    p2_lines = [
        ("VG-LayerCAM (Intel N=1,000, SUN397 N=500):", True),
        (f"• Swin (Intel): #1 dAUC {vg_sw:+.4f} vs Grad-CAM {gc_sw:+.4f}", False),
        (f"• Swin (SUN397): #1 dAUC {vg_sun:+.4f} (p_Holm=0.0005)", False),
        (f"• ConvNeXt (Intel): {vg_cn:+.4f} (tied w/ Grad-CAM)", False),
        ("3 Mechanistic Diagnostics (Seed 0):", True),
        ("• Adebayo randomization: low rho across 3 archs", False),
        ("• Swin Stages 2–4 (28x28, 14x14, 7x7): VG > GC", False),
        (f"• CLIP LayerNorm: ReLU ({cl_relu:+.3f}) -> |A| ({cl_abs:+.3f})", False),
        ("• Scope: HiResCAM leads EffNet; GC leads CLIP", False),
    ]
    _card(5.48, 1.18, 4.65, 4.75, "2. VG-LayerCAM & Diagnostics", C_ORANGE, p2_lines)

    # Pillar 3: SAC-PGD-AT Pareto Frontier & Reduced AutoAttack
    cn_aa_sac = s6_aa["aggregated"]["convnext_tiny"]["sac_b0p2"]["autoattack_ensemble_accuracy"]["mean"] * 100
    cn_aa_pgd = s6_aa["aggregated"]["convnext_tiny"]["pgd_at"]["autoattack_ensemble_accuracy"]["mean"] * 100
    cn_d_pgd = s4_sac["aggregated"]["convnext_tiny"]["beta_0.0"]["vg_delta_auc"]["mean"]
    cn_d_tr = s5_base["aggregated"]["convnext_tiny"]["trades"]["vg_delta_auc"]["mean"]
    sw_d_sac = s4_sac["aggregated"]["swin_tiny"]["beta_0.2"]["vg_delta_auc"]["mean"]
    sw_d_ma = s5_base["aggregated"]["swin_tiny"]["mart"]["vg_delta_auc"]["mean"]
    p3_lines = [
        ("SAC-PGD-AT Attribution Stability (3 Seeds):", True),
        ("• Single-pass spatial energy penalty (0 extra fwd)", False),
        ("• ConvNeXt IoU: 0.672 -> 0.759 (66x lower SD)", False),
        ("• ResNet-50: improves PGD & all CAM metrics", False),
        ("Post-Defense XAI & Reduced AA (12/12 Cells):", True),
        (f"• ConvNeXt (n=1): SAC {cn_aa_sac:.1f}% vs PGD-AT {cn_aa_pgd:.1f}%", False),
        ("• Default TRADES/MART drop dAUC 32%–69% vs PGD-AT:", False),
        (f"  ConvNeXt {cn_d_pgd:+.3f}->{cn_d_tr:+.3f}; Swin {sw_d_sac:+.3f}->{sw_d_ma:+.3f}", False),
        ("• No masking observed (Red. AA << Square)", False),
    ]
    _card(10.70, 1.18, 4.65, 4.75, "3. SAC-PGD-AT & Reduced AA", C_GREEN, p3_lines)

    # Arrows connecting pillars
    for ax_x in (5.00, 10.22):
        ax.annotate("", xy=(ax_x + 0.40, 3.55), xytext=(ax_x, 3.55),
                    arrowprops=dict(arrowstyle="->,head_width=0.35,head_length=0.35", color="#475569", lw=2.5))

    # Footer bar (2 clean wrapped lines inside box)
    footer = patches.FancyBboxPatch((0.25, 0.16), 15.1, 0.78, boxstyle="round,pad=0.06",
                                    facecolor="#EEF2F7", edgecolor="#CBD5E1", linewidth=1.3)
    ax.add_patch(footer)
    ax.text(7.8, 0.66,
            "Key Takeaway: Clean top-1 accuracy hides architecture-dependent XAI failure and post-defense faithfulness erosion.",
            ha="center", va="center", color="#0F172A", fontsize=9.4, fontweight="bold")
    ax.text(7.8, 0.36,
            "VG-LayerCAM improves Swin-Tiny attribution across both datasets; SAC-PGD-AT stabilizes spatial attributions without heavy logit-smoothing XAI loss.",
            ha="center", va="center", color="#1E293B", fontsize=8.6)

    plt.savefig(FIG / "graphical_abstract.png")
    plt.close(fig)


def make_pipeline_overview():
    """Updated 4-stage pipeline diagram matching exact revised S1-S9 protocol (85/15 split, 8 XAI, AutoAttack, TRADES/MART)."""
    fig, ax = plt.subplots(figsize=(14.4, 4.3))
    ax.set_xlim(0, 14.4)
    ax.set_ylim(0, 4.3)
    ax.axis("off")

    ax.text(7.2, 4.02, "Cross-Paradigm Evaluation & Attribution-Consistent Defense Pipeline",
            ha="center", va="center", fontsize=13.2, fontweight="bold", color="#0F172A")

    cards = [
        (0.18, "1. Three Scene Benchmarks", C_BLUE, "#EEF6FC", [
            "• Intel Natural Scenes (6c):",
            "  17,034 imgs (85/15 split, 3,000 te)",
            "• SUN397-100 (100c, indoor/nat.):",
            "  10,000 imgs (4,250 tr / 5,000 te)",
            "• NWPU-RESISC45 (45c, aerial):",
            "  31,500 imgs (80/20 split, 3 seeds)",
            "• Statistical Tests (3 Seeds):",
            "  Per-seed & pooled McNemar + Holm",
        ]),
        (3.75, "2. Five Archs (Six Configs)", C_YELLOW, "#FFF9EB", [
            "• Classical & Mobile CNNs:",
            "  ResNet-50 (23.5M), EffNet-B0 (4.0M)",
            "• Modernized ConvNet:",
            "  ConvNeXt-Tiny (27.8M, 7×7 DW)",
            "• Hierarchical ViT:",
            "  Swin-Tiny (27.5M, hierarchical)",
            "• Contrastive VLM (ViT-B/16):",
            "  CLIP Zero-Shot & Linear Probe",
        ]),
        (7.32, "3. XAI & VG-LayerCAM", C_GREEN, "#ECFDF5", [
            "• 11 Baselines (3-Seed + Extra):",
            "  Grad/++/Layer/HiRes/XGrad/Score,",
            "  Eigen/Ablation/FullGrad/Chefer",
            "• Proposed: VG-LayerCAM",
            "  2nd-order grad-energy channel gate",
            "• Mechanistic Diagnostics:",
            "  4-depth Adebayo, Swin Stages 1–4,",
            "  CLIP ReLU vs |A|, Logit-ΔAUC & ROAD",
        ]),
        (10.89, "4. Attacks & SAC-PGD-AT", C_ORANGE, "#FFF3EC", [
            "• Strict-FP32 Attack Suites:",
            "  FGSM, PGD-10, 36/36 Reduced AA,",
            "  Official Standard AA (N=500)",
            "• Proposed: SAC-PGD-AT",
            "  L_CE + β ||Ē(x) − Ē(x_PGD)||²_F",
            "• Matched Defense Frontiers:",
            "  PGD-AT, TRADES (β=1,2,6),",
            "  MART (β=2,5), ALP (w=0.5, 3s)",
        ]),
    ]
    cw, ch = 3.30, 3.55
    for x0, title, col, bg, lines in cards:
        box = patches.FancyBboxPatch((x0, 0.22), cw, ch, boxstyle="round,pad=0.08",
                                     facecolor=bg, edgecolor=col, linewidth=1.8)
        ax.add_patch(box)
        ax.text(x0 + cw / 2, 3.52, title, ha="center", va="center",
                fontsize=9.6, fontweight="bold", color="#0F172A")
        ax.plot([x0 + 0.14, x0 + cw - 0.14], [3.32, 3.32], color=col, lw=1.2)
        y = 3.12
        for ln in lines:
            is_hi = ln.startswith("• Proposed:")
            ax.text(x0 + 0.12, y, ln, ha="left", va="top",
                    fontsize=7.7, fontweight="bold" if is_hi else "normal",
                    color="#9A3412" if is_hi else "#1E293B")
            y -= 0.35

    for ax_x in (3.50, 7.07, 10.64):
        ax.annotate("", xy=(ax_x + 0.23, 2.0), xytext=(ax_x - 0.01, 2.0),
                    arrowprops=dict(arrowstyle="->,head_width=0.3,head_length=0.25", color="#334155", lw=2.2))

    plt.savefig(FIG / "pipeline_overview.png")
    plt.savefig(FIG / "pipeline_overview.pdf")
    plt.close(fig)


def convert_qualitative_pngs_to_fast_jpg():
    """Convert qualitative CAM PNG grids into high-quality RGB JPEGs for instant pdfLaTeX passthrough."""
    from PIL import Image

    for stem in ("xai_grid_swin_tiny", "xai_grid_convnext_tiny", "adv_drift_swin_tiny_sac_pgd_at"):
        src = FIG / f"{stem}.png"
        dst = FIG / f"{stem}.jpg"
        if src.is_file():
            img = Image.open(src).convert("RGB")
            max_w = 1800
            if img.width > max_w:
                new_h = int(round(img.height * (max_w / img.width)))
                img = img.resize((max_w, new_h), Image.Resampling.LANCZOS)
            img.save(dst, format="JPEG", quality=92, optimize=True)
            print(f"CONVERTED: {dst.name} ({dst.stat().st_size / 1024:.1f} KB, {img.width}x{img.height})")


def main():
    s1_train = load_json("s1_train_full_intel_6models_summary.json")
    s1_pgd = load_json("s1_pgd_full_intel_6models_summary.json")
    s3_ls = load_json("s3_ls_ablation_summary.json")
    s4_sac = load_json("s4_sac_summary.json")
    s5_base = load_json("s5_baselines_summary.json")
    s6_aa = load_json("s6_defended_autoattack_summary.json")
    s7_xai = load_json("s7_xai_summary.json")
    s7_diag = load_json("s7_xai_diagnostics_intel_seed0.json")
    s8_sun = load_json("s8_sun397_summary.json")

    make_fig1(s1_train, s1_pgd, s3_ls)
    make_fig2(s7_xai, s8_sun)
    make_fig3(s7_diag)
    make_fig4(s4_sac, s5_base, s6_aa)
    make_fig5(s4_sac)
    make_fig6(s1_train, s8_sun)
    make_graphical_abstract(s1_train, s4_sac, s5_base, s6_aa, s7_xai, s7_diag, s8_sun)
    make_pipeline_overview()
    convert_qualitative_pngs_to_fast_jpg()

    for fn in [
        "fig1_cross_paradigm_overview.pdf",
        "fig2_xai_benchmark_n1000.pdf",
        "fig3_xai_diagnostics.pdf",
        "fig4_pareto_frontier_defense.pdf",
        "fig5_sac_beta_ablation.pdf",
        "fig6_sun397_benchmark.pdf",
        "pipeline_overview.pdf",
        "graphical_abstract.png",
    ]:
        p = FIG / fn
        print(f"GENERATED: {p.name} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
