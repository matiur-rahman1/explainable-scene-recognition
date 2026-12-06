#!/usr/bin/env python3
"""Complete forensic inspection of all Revision-1 Job 1 outputs."""

import json
from pathlib import Path
import numpy as np

RES_DIR = Path(__file__).resolve().parents[1] / "results"


def main():
    all_files = sorted(RES_DIR.rglob("rev1_job1*.json"))
    print(f"Found {len(all_files)} rev1_job1 JSON files under {RES_DIR}:")
    nested = [p for p in all_files if p.parent != RES_DIR]
    if nested:
        print(f"  NOTE: {len(nested)} files are in subfolders, e.g. {nested[0].relative_to(RES_DIR)}")

    # Check summary / status counts
    statuses = {}
    total_sec = 0.0
    errors = []
    missing = []
    for p in all_files:
        d = json.loads(p.read_text(encoding="utf-8"))
        st = d.get("status", "ok_implicit")
        statuses[st] = statuses.get(st, 0) + 1
        if "elapsed_seconds" in d and p.name != "rev1_job1_summary.json":
            total_sec += float(d["elapsed_seconds"])
        if st == "error":
            errors.append((p.name, d.get("error", "")))
        elif st == "missing_checkpoint":
            missing.append((p.name, d.get("expected", d.get("model", ""))))

    print("\n--- STATUS BREAKDOWN ---")
    for k, v in sorted(statuses.items()):
        print(f"  {k}: {v}")
    print(f"  Sum of unit elapsed_seconds (2 GPUs parallel): {total_sec:.1f}s ({total_sec/3600:.2f} GPU-unit-h)")
    if errors:
        print("\n--- ERRORS ---")
        for n, e in errors:
            print(f"  [ERR] {n}: {e}")
    if missing:
        print("\n--- MISSING CHECKPOINTS ---")
        for n, ex in missing:
            print(f"  [MISS] {n}: {ex}")

    # Summary file
    sp = RES_DIR / "rev1_job1_summary.json"
    if sp.is_file():
        sd = json.loads(sp.read_text(encoding="utf-8"))
        print("\n--- SUMMARY META ---")
        print("  wall_elapsed_s:", sd.get("elapsed_seconds"), f"({sd.get('elapsed_seconds', 0)/3600:.2f} h)")
        print("  environment:", json.dumps(sd.get("environment", {}), indent=2))

    # 1. timm tags & Swin gradient cancellation
    p1 = RES_DIR / "rev1_job1_timm_swin_inspection.json"
    if p1.is_file():
        d = json.loads(p1.read_text(encoding="utf-8"))
        print("\n--- 1. TIMM TAGS & SWIN STAGE INSPECTION ---")
        for m, info in d.get("timm_resolved_tags", {}).items():
            print(f"  {m}: {info['hf_hub_id']} (tag={info['tag']})")
        print("  Swin stages:")
        for st in d.get("swin_stage_architecture", []):
            print(f"    {st}")
        print("  Swin sign-cancellation (N=", d.get("num_eval_images"), "):")
        for k, v in d.get("swin_gradcam_sign_cancellation", {}).items():
            print(f"    {k}: {v}")

    # 2. Multi-seed XAI
    print("\n--- 2. PER-SEED XAI (S0, S1, S2) ---")
    ms_files = sorted(RES_DIR.glob("rev1_job1_xai_multiseed_*.json"))
    by_model = {}
    for p in ms_files:
        d = json.loads(p.read_text(encoding="utf-8"))
        if d.get("status") != "ok":
            continue
        m = d["model"]
        by_model.setdefault(m, {})[d["seed"]] = d["methods"]
    for m, seeds in sorted(by_model.items()):
        print(f"  {m} (seeds={sorted(seeds.keys())}):")
        methods = list(next(iter(seeds.values())).keys())
        for meth in methods:
            vals = [seeds[s][meth]["mean_delta_auc"] for s in sorted(seeds.keys())]
            print(f"    {meth:12s}: seeds={vals} -> mean={np.mean(vals):+.4f} +/- {np.std(vals):.4f}")

    # Print all filenames + elapsed
    print("\n--- ALL 32 FILES ---")
    for p in all_files:
        d = json.loads(p.read_text(encoding="utf-8"))
        print(f"  {p.name:65s} | status={str(d.get('status','ok_imp')):18s} | t={d.get('elapsed_seconds', '-')}")

    # 3. Post-defense multi-metric
    print("\n--- 3. POST-DEFENSE MULTI-METRIC (PROB/LOGIT/MEAN/ROAD) ---")
    for p in sorted(RES_DIR.glob("rev1_job1_postdef_multimetric_*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        if d.get("status") != "ok":
            print(f"  {p.name}: {d.get('status')} ({d.get('expected', d.get('error', ''))})")
            continue
        s = d["summary"]
        vals = " | ".join(f"{k}={v['mean']:+.4f}" for k, v in s.items())
        print(f"  {d['model']:13s} {d['defense']:8s} s{d['seed']}: {vals}")

    # 4. Extra XAI baselines
    print("\n--- 4. EXTRA XAI BASELINES ---")
    for p in sorted(RES_DIR.glob("rev1_job1_extra_xai_*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        print(f"  {d.get('model', p.name)} (status={d.get('status')}, N={d.get('num_eval_images')}):")
        for k, v in d.get("methods", {}).items():
            if isinstance(v, dict) and "mean_delta_auc" in v:
                print(f"    {k:22s}: dAUC={v['mean_delta_auc']:+.4f} +/- {v.get('std', 0):.4f}")
            else:
                print(f"    {k:22s}: {v}")
        if d.get("applicability_notes"):
            print(f"    notes: {d['applicability_notes']}")

    # 5. Adebayo 4-depth ALL baselines
    print("\n--- 5. ADEBAYO 4-DEPTH ALL BASELINES ---")
    for p in sorted(RES_DIR.glob("rev1_job1_adebayo_all_*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        print(f"  {d.get('model', p.name)} (status={d.get('status')}, N={d.get('num_eval_images')}):")
        for dp, meths in d.get("depths", {}).items():
            parts = [f"{m}={st['mean_spearman']:+.3f}" for m, st in meths.items()]
            print(f"    {dp:12s}: " + " | ".join(parts))

    # 6. VG-LayerCAM ablation
    print("\n--- 6. VG-LAYERCAM COMPONENT ABLATION ---")
    for p in sorted(RES_DIR.glob("rev1_job1_vg_ablation_*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        print(f"  {d.get('model', p.name)} (status={d.get('status')}, N={d.get('num_eval_images')}):")
        for k, v in d.get("variants", {}).items():
            print(f"    {k:20s}: dAUC={v['mean_delta_auc']:+.4f} +/- {v['std']:.4f}")

    # 7. FGSM loss line
    p7 = RES_DIR / "rev1_job1_fgsm_loss_line.json"
    if p7.is_file():
        d = json.loads(p7.read_text(encoding="utf-8"))
        print("\n--- 7. FGSM LOSS LINE PLOT (N=", d.get("num_eval_images"), ") ---")
        for m, c in d.get("curves", {}).items():
            if c.get("status") != "ok":
                continue
            ts = c["t_grid"]
            losses = c["mean_ce_loss"]
            accs = c["accuracy"]
            print(f"  {m}:")
            for idx in [0, 1, 2, 4, 7, 10, 14, 20]:
                if idx < len(ts):
                    print(f"    t={ts[idx]:.4f} | mean_CE={losses[idx]:.4f} | acc={accs[idx]*100:.1f}%")


if __name__ == "__main__":
    main()
