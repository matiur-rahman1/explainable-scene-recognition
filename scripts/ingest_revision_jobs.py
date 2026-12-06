#!/usr/bin/env python3
"""
Local Auto-Ingest & Summary Script for Revision-1 Kaggle Jobs (Jobs 1–5)
========================================================================
Usage:
  1. Download `rev1_job<k>_results.zip` from Kaggle and place it in `results/` (or unzip its JSONs into `results/`).
  2. Run: `python scripts/ingest_revision_jobs.py`
Automatically extracts any `rev1_job*.zip` into `results/`, validates completed units, updates unified
`s6_defended_autoattack_summary.json` if new Job 2 S6 units arrived, and prints a concise summary table
for every completed Revision-1 job BEFORE editing the manuscript!
"""

import json
import zipfile
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"


def load_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def extract_zips():
    extracted = 0
    for zp in sorted(RES.glob("rev1_job*_results.zip")):
        print(f"[EXTRACT] {zp.name} -> results/")
        with zipfile.ZipFile(zp, "r") as zf:
            for member in zf.namelist():
                if member.endswith(".json") or member.endswith(".log"):
                    name = Path(member).name
                    dst = RES / name
                    dst.write_bytes(zf.read(member))
                    extracted += 1
    if extracted:
        print(f"[EXTRACT] Unpacked {extracted} files into results/.")


def refresh_s6_summary():
    models = ["resnet50", "convnext_tiny", "swin_tiny"]
    defs = ["pgd_at", "sac_b0p2", "trades", "mart"]
    comp, agg = [], {}
    cells_done = 0
    for m in models:
        agg[m] = {}
        for d in defs:
            runs = []
            for s in (0, 1, 2):
                p = RES / f"s6_aa_intel_{m}_{d}_seed{s}.json"
                if p.is_file():
                    j = load_json(p)
                    if "autoattack_ensemble_accuracy" in j:
                        runs.append(j)
                        comp.append(j["unit_id"])
            if runs:
                cells_done += 1
                def _ms(k):
                    vals = np.array([r[k] for r in runs], dtype=np.float64)
                    return {"mean": round(float(vals.mean()), 4), "std": round(float(vals.std(ddof=0)), 4)}
                agg[m][d] = {
                    "num_seeds": len(runs),
                    "seeds": [r["seed"] for r in runs],
                    "clean_accuracy": _ms("clean_accuracy"),
                    "pgd10_accuracy": _ms("pgd10_accuracy"),
                    "apgd_ce_accuracy": _ms("apgd_ce_accuracy"),
                    "apgd_dlr_accuracy": _ms("apgd_dlr_accuracy"),
                    "square_accuracy": _ms("square_accuracy"),
                    "autoattack_ensemble_accuracy": _ms("autoattack_ensemble_accuracy"),
                }
    if comp:
        out = {"session_id": "S6", "total_cells_covered": cells_done, "total_cells_target": 12, "completed_units": comp, "aggregated": agg}
        (RES / "s6_defended_autoattack_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"[S6 SUMMARY] Updated s6_defended_autoattack_summary.json ({len(comp)}/36 units across {cells_done}/12 cells).")


def summarize_jobs():
    print("\n" + "=" * 78)
    print("REVISION-1 INGESTED RESULTS SUMMARY")
    print("=" * 78)

    # Job 1
    j1_files = sorted(RES.glob("rev1_job1_*.json"))
    print(f"\n[JOB 1] {len(j1_files)} JSON files present.")
    p_swin = RES / "rev1_job1_timm_swin_inspection.json"
    if p_swin.is_file():
        d = load_json(p_swin)
        print("  Swin Stage Gradient Sign Cancellation:")
        for st, v in d.get("swin_gradcam_sign_cancellation", {}).items():
            print(f"    {st}: shape={v['observed_act_shape_CHW']} | cancel_frac={v['mean_channel_cancel_frac']:.4f} (weighted={v['weighted_grad_mass_cancel_frac']:.4f})")
    pd_files = sorted(RES.glob("rev1_job1_postdef_multimetric_*.json"))
    if pd_files:
        print(f"  Post-Defense Multi-Metric (Prob/Logit/Mean/ROAD): {len(pd_files)} units")
        for fp in pd_files:
            d = load_json(fp)
            if d.get("status") == "ok":
                sm = d["summary"]
                print(f"    {d['model']:13s} {d['defense']:8s} s{d['seed']}: ProbBlur={sm['prob_blur_delta']['mean']:+.4f} | LogitBlur={sm['logit_blur_delta']['mean']:+.4f} | MeanBase={sm['prob_mean_delta']['mean']:+.4f} | ROAD={sm['road_combined_prob']['mean']:+.4f}")

    # Job 2
    p_vb = RES / "rev1_job2_val_beta_selection.json"
    if p_vb.is_file():
        d = load_json(p_vb)
        print("\n[JOB 2] Validation-Only SAC Beta Selection:")
        for m, v in d.get("selection", {}).items():
            print(f"    {m:13s}: selected_beta = {v.get('selected_sac_beta_on_val')}")

    # Job 3
    j3_files = sorted(f for f in RES.glob("rev1_job3_*.json") if "manifest" not in f.name)
    print(f"\n[JOB 3] TRADES/MART Frontier: {len(j3_files)} completed units.")
    for fp in j3_files[:15]:
        d = load_json(fp)
        if d.get("status") == "ok":
            print(f"    {d['unit_id']}: Clean={d['clean_accuracy']*100:.2f}% | RedAA={d['reduced_autoattack']['ensemble']*100:.2f}% | ProbD={d['cam_and_faithfulness']['prob_blur_delta_auc']:+.4f} | LogitD={d['cam_and_faithfulness']['logit_blur_delta_auc']:+.4f}")

    # Job 4
    j4_files = sorted(f for f in RES.glob("rev1_job4_official_aa_*.json"))
    print(f"\n[JOB 4] Official Standard AutoAttack (N=500): {len(j4_files)} completed units.")
    for fp in j4_files:
        d = load_json(fp)
        if d.get("status") == "ok":
            print(f"    {d['model']:13s} {d['defense']:8s} s{d['seed']}: Clean={d['clean_accuracy']*100:.2f}% | Official AA={d['official_autoattack_accuracy']*100:.2f}% (MaxLinf={d['max_linf_verified']})")

    # Job 5
    j5_files = sorted(f for f in RES.glob("rev1_job5_*.json") if "manifest" not in f.name)
    print(f"\n[JOB 5] Extra Dataset & ALP: {len(j5_files)} completed units.")
    for fp in j5_files[:12]:
        d = load_json(fp)
        print(f"    {fp.stem}: { {k: v for k, v in d.items() if k in ('clean_accuracy','clean_acc','pgd10_003','dataset','model','defense','seed')} }")


if __name__ == "__main__":
    extract_zips()
    refresh_s6_summary()
    summarize_jobs()
