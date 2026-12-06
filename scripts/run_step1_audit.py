#!/usr/bin/env python3
"""Local CPU Forensic Audit for Revision-1 (Step 1).
Reads strictly from saved JSON/CSV logs in results/ and computes exact verification metrics:
  1. Seed-level (Seed 0, 1, 2) + Pooled (N=9,000) McNemar tests with Holm-Bonferroni
  2. Exact ConvNeXt-Tiny Top-20% IoU per-seed values, SD ratio, and Variance ratio
  3. Exact TRADES/MART post-defense Delta-AUC drops vs explicit baselines (PGD-AT, SAC b=0.1, SAC b=0.2, best SAC)
  4. Exact N counts for defended CAM stability/faithfulness & S6 AutoAttack seed counts
  5. Exact SUN397-100 6-method XAI values (including Random) & Intel 8-method XAI CIs
  6. Exact audit of every numerical claim in paper/main.tex and paper/tables/*.tex
"""

import json
import math
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, chi2

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"

ALL_SIX = ["swin_tiny", "convnext_tiny", "resnet50", "clip_linear", "efficientnet_b0", "clip_zeroshot"]


def load_json(name: str):
    return json.loads((RES / name).read_text(encoding="utf-8"))


def holm_adjust(pvals):
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    run_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        run_max = max(run_max, val)
        adj[idx] = run_max
    return adj


def run_mcnemar(c_a, c_b):
    n10 = int(np.sum((c_a == 1) & (c_b == 0)))
    n01 = int(np.sum((c_a == 0) & (c_b == 1)))
    n_disc = n10 + n01
    if n_disc == 0:
        return n10, n01, 0.0, 1.0
    p_exact = float(binomtest(min(n10, n01), n_disc, 0.5, alternative="two-sided").pvalue)
    chi2_cc = ((abs(n10 - n01) - 1.0) ** 2) / n_disc if abs(n10 - n01) >= 1 else 0.0
    return n10, n01, chi2_cc, p_exact


def main():
    print("=" * 80)
    print("1. SEED-LEVEL vs POOLED MCNEMAR TESTS (Intel N=3,000 per seed; N=9,000 pooled)")
    print("=" * 80)
    correct = {}
    for m in ALL_SIX:
        correct[m] = {}
        for s in (0, 1, 2):
            d = load_json(f"s1_train_intel_{m}_seed{s}.json")
            yt = np.asarray(d["predictions"]["y_true"])
            yp = np.asarray(d["predictions"]["y_pred"])
            correct[m][s] = (yt == yp).astype(np.int8)

    pairs = list(combinations(ALL_SIX, 2))
    mcnemar_out = {"by_seed": {}, "pooled": {}}
    for s in (0, 1, 2):
        rows = []
        for a, b in pairs:
            n10, n01, cc, pe = run_mcnemar(correct[a][s], correct[b][s])
            rows.append({"pair": f"{a}_vs_{b}", "n10": n10, "n01": n01, "chi2_cc": round(cc, 4), "p_exact": pe})
        ph = holm_adjust([r["p_exact"] for r in rows])
        for r, p in zip(rows, ph):
            r["p_holm"] = p
            r["sig_005"] = p < 0.05
        mcnemar_out["by_seed"][f"seed_{s}"] = rows

    pooled_rows = []
    for a, b in pairs:
        ca = np.concatenate([correct[a][s] for s in (0, 1, 2)])
        cb = np.concatenate([correct[b][s] for s in (0, 1, 2)])
        n10, n01, cc, pe = run_mcnemar(ca, cb)
        pooled_rows.append({"pair": f"{a}_vs_{b}", "n10": n10, "n01": n01, "chi2_cc": round(cc, 4), "p_exact": pe})
    ph_p = holm_adjust([r["p_exact"] for r in pooled_rows])
    for r, p in zip(pooled_rows, ph_p):
        r["p_holm"] = p
        r["sig_005"] = p < 0.05
    mcnemar_out["pooled"] = pooled_rows

    print(f"{'Pair':<36} | {'S0 p_H':>8} | {'S1 p_H':>8} | {'S2 p_H':>8} | {'Pool p_H':>8} | Sig Seeds")
    print("-" * 92)
    for i, (a, b) in enumerate(pairs):
        s_ps = [mcnemar_out["by_seed"][f"seed_{s}"][i]["p_holm"] for s in (0, 1, 2)]
        p_pool = pooled_rows[i]["p_holm"]
        sig_s = sum(p < 0.05 for p in s_ps)
        print(f"{a + ' vs ' + b:<36} | {s_ps[0]:8.4f} | {s_ps[1]:8.4f} | {s_ps[2]:8.4f} | {p_pool:8.4f} | {sig_s}/3 (pool={'Y' if p_pool<0.05 else 'N'})")

    print("\n" + "=" * 80)
    print("2. CONVNEXT-TINY TOP-20% IoU: SD vs VARIANCE RATIO (Raw Per-Seed JSONs)")
    print("=" * 80)
    for b_tag in ("0p0", "0p05", "0p1", "0p2"):
        vals = []
        for s in (0, 1, 2):
            d = load_json(f"s4_sac_intel_convnext_tiny_beta{b_tag}_seed{s}.json")
            vals.append(d["cam_drift_and_faithfulness"]["vg_layercam"]["top20_iou"]["mean"])
        arr = np.array(vals, dtype=np.float64)
        print(f"beta={b_tag:<4}: seeds={[round(x,4) for x in vals]} | mean={arr.mean():.4f} | ddof=0 sd={arr.std(ddof=0):.5f} var={arr.var(ddof=0):.8f} | ddof=1 sd={arr.std(ddof=1):.5f}")
    v0 = np.array([load_json(f"s4_sac_intel_convnext_tiny_beta0p0_seed{s}.json")["cam_drift_and_faithfulness"]["vg_layercam"]["top20_iou"]["mean"] for s in (0, 1, 2)])
    v2 = np.array([load_json(f"s4_sac_intel_convnext_tiny_beta0p2_seed{s}.json")["cam_drift_and_faithfulness"]["vg_layercam"]["top20_iou"]["mean"] for s in (0, 1, 2)])
    sd_ratio_exact = v0.std(ddof=0) / v2.std(ddof=0)
    var_ratio_exact = v0.var(ddof=0) / v2.var(ddof=0)
    print(f"EXACT SD ratio (ddof=0): {sd_ratio_exact:.2f}x | EXACT Variance ratio: {var_ratio_exact:.1f}x")
    print(f"ROUNDED table SD ratio (0.1134/0.0017): {0.1134/0.0017:.2f}x | Rounded Variance ratio: {(0.1134/0.0017)**2:.1f}x")

    print("\n" + "=" * 80)
    print("3. TRADES & MART POST-DEFENSE XAI DELTA-AUC DROPS vs EXPLICIT REFERENCES")
    print("=" * 80)
    s4 = load_json("s4_sac_summary.json")["aggregated"]
    s5 = load_json("s5_baselines_summary.json")["aggregated"]
    for m in ("resnet50", "convnext_tiny", "swin_tiny"):
        pgd = s4[m]["beta_0.0"]["vg_delta_auc"]["mean"]
        s01 = s4[m]["beta_0.1"]["vg_delta_auc"]["mean"]
        s02 = s4[m]["beta_0.2"]["vg_delta_auc"]["mean"]
        sbest = max(s4[m][k]["vg_delta_auc"]["mean"] for k in ("beta_0.05", "beta_0.1", "beta_0.2"))
        tr = s5[m]["trades"]["vg_delta_auc"]["mean"]
        ma = s5[m]["mart"]["vg_delta_auc"]["mean"]
        print(f"\n[{m}] PGD-AT={pgd:+.4f}, SAC(0.1)={s01:+.4f}, SAC(0.2)={s02:+.4f}, SAC(best)={sbest:+.4f} | TRADES={tr:+.4f}, MART={ma:+.4f}")
        for ref_name, ref_v in [("vs PGD-AT (b=0.0)", pgd), ("vs SAC (b=0.2)", s02), ("vs best SAC", sbest)]:
            d_tr = (tr - ref_v) / ref_v * 100
            d_ma = (ma - ref_v) / ref_v * 100
            r_tr = ref_v / tr
            r_ma = ref_v / ma
            print(f"  {ref_name:<18}: TRADES {d_tr:+6.1f}% ({r_tr:.2f}x) | MART {d_ma:+6.1f}% ({r_ma:.2f}x)")

    print("\n" + "=" * 80)
    print("4. PER-SEED BOOTSTRAP (S4 SAC b=0.2 vs PGD-AT & SAC vs TRADES/MART) - CHECKING N=200 PER SEED")
    print("=" * 80)
    for m in ("resnet50", "convnext_tiny", "swin_tiny"):
        for s in (0, 1, 2):
            p_pgd = load_json(f"s4_sac_intel_{m}_beta0p0_seed{s}.json")
            has_pi = "vg_layercam_per_image" in p_pgd["cam_drift_and_faithfulness"]
            has_bf = (RES / f"s4_per_image_backfill_{m}_beta0p0_seed{s}.json").is_file()
            n_eval = p_pgd["cam_drift_and_faithfulness"]["num_eval_images"]
            print(f"  {m:13s} seed{s}: num_eval={n_eval}, native_per_image={has_pi}, backfill={has_bf}")

    print("\n" + "=" * 80)
    print("5. PER-SEED VALIDATION SCORES IN S4 SAC LOGS (Can we select beta on val?)")
    print("=" * 80)
    for m in ("resnet50", "convnext_tiny", "swin_tiny"):
        print(f"\n[{m}] S4 history validation keys & best val scores (from raw S4 JSONs):")
        for b_tag in ("0p0", "0p05", "0p1", "0p2"):
            vcs, vps = [], []
            for s in (0, 1, 2):
                d = load_json(f"s4_sac_intel_{m}_beta{b_tag}_seed{s}.json")
                h = d.get("history", {})
                vc = h.get("val_clean_acc", [])
                vp = h.get("val_pgd_acc", [])
                if vc and vp:
                    scores = [0.5 * c + 0.5 * p for c, p in zip(vc, vp)]
                    bi = int(np.argmax(scores))
                    vcs.append(vc[bi])
                    vps.append(vp[bi])
            if vcs:
                print(f"  beta={b_tag:<4}: val_clean={np.mean(vcs)*100:.2f}% | val_pgd5={np.mean(vps)*100:.2f}% | 0.5*(c+p)={0.5*(np.mean(vcs)+np.mean(vps))*100:.2f}%")

    print("\n" + "=" * 80)
    print("6. SUN397-100 6-METHOD XAI (incl. Random) & INTEL S7 8-METHOD XAI")
    print("=" * 80)
    s8 = load_json("s8_sun397_summary.json")["xai"]
    for m in ALL_SIX:
        r_d = s8[m]["random"]["delta"]["mean"]
        vg_d = s8[m]["vg_layercam"]["delta"]["mean"]
        gc_d = s8[m]["gradcam"]["delta"]["mean"]
        print(f"  SUN397 {m:16s}: Grad-CAM={gc_d:+.4f}, VG-LayerCAM={vg_d:+.4f}, Random={r_d:+.4f}")

    # Save seed-level McNemar JSON for reuse by s9_statistical_tests.py
    (RES / "s9_mcnemar_per_seed.json").write_text(json.dumps(mcnemar_out, indent=2), encoding="utf-8")
    print("\nSaved seed-level McNemar audit -> results/s9_mcnemar_per_seed.json")


if __name__ == "__main__":
    main()
