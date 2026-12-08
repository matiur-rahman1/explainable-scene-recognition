#!/usr/bin/env python3
"""
Revision-1 — KAGGLE JOB 4: Official `autoattack` Standard Suite (APGD-CE, APGD-T, FAB-T, Square-5000)
======================================================================================================
Target Hardware : Kaggle 2x Tesla T4 (14.5 GB VRAM each), strict FP32, dual-GPU independent processes.
Expected Runtime: ~3.0–4.0 hours (time-box guard: 4.5 hours / 270 min).
Requires        : Official `autoattack` installed from GitHub (`pip install git+https://github.com/fra31/auto-attack.git`).
Inputs to Attach:
  - Intel dataset (`puneet6060/intel-image-classification`) or Internet ON
  - S4/S5 defended checkpoints (`best_{convnext_tiny,swin_tiny}_{sac_beta0p0,sac_beta0p2,trades,mart}_intel_seed{0,1,2}.pth`)
  - (Optional fallback) S1 clean checkpoints (`best_{convnext_tiny,swin_tiny}_intel_seed0.pth`)
Outputs to Download:
  - `/kaggle/working/rev1_job4_results.zip` containing `results/rev1_job4_official_aa_*.json`

Protocol:
  - Official `AutoAttack(wrapped_model, norm='Linf', eps=0.03, version='standard')`
  - Input wrapper accepts [0, 1] RGB images and applies ImageNet normalization internally in strict FP32
    so `eps=0.03` is exact pixel-space L_inf!
  - N=500 class-stratified Intel test images (seed=42)
  - Models: ConvNeXt-Tiny & Swin-Tiny x {PGD-AT (b=0), SAC-PGD-AT (b=0.2), TRADES (b=6), MART (b=5)}
  - Runs Seed 0 first (all 8 core units guaranteed within ~2.5-3.5 h on 2x T4), then Seeds 1 & 2 if time remains!
"""

import argparse
import gc
import json
import multiprocessing as mp
import os
import random
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

import timm

JOB_ID = "rev1_job4_official_autoattack"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
TIMM_REGISTRY = {
    "convnext_tiny": "convnext_tiny",
    "swin_tiny": "swin_tiny_patch4_window7_224",
}


class PixelSpaceNormalizedWrapper(nn.Module):
    """Wraps an ImageNet-normalized classifier to accept [0, 1] pixel tensors in strict FP32 for official AutoAttack."""

    def __init__(self, base_model: nn.Module):
        super().__init__()
        self.base_model = base_model
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1))

    def forward(self, x_01: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=x_01.device.type, enabled=False):
            x_norm = (x_01.float() - self.mean) / self.std
            return self.base_model(x_norm).float()


def print_system_header(time_box_min: float) -> Dict[str, Any]:
    print("=" * 80)
    print(f"JOB: {JOB_ID} | Time Box: {time_box_min:.0f} min")
    print("=" * 80)
    try:
        print(subprocess.check_output(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.free", "--format=csv"], text=True))
    except Exception:
        pass
    import autoattack  # verify official package installed
    print(f"Official AutoAttack located at: {autoattack.__file__}")
    work = Path("/kaggle/working") if Path("/kaggle/working").is_dir() else Path.cwd()
    print(f"Disk Free: {shutil.disk_usage(work).free/(1024**3):.2f} GB | PyTorch: {torch.__version__} | timm: {timm.__version__}")
    return {
        "job_id": JOB_ID,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "torch_version": torch.__version__,
        "timm_version": timm.__version__,
        "autoattack_module": str(autoattack.__file__),
        "gpu_count": torch.cuda.device_count(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }


def get_dirs(out_root: Optional[str] = None) -> Tuple[Path, Path, Path]:
    root = Path(out_root) if out_root else (Path("/kaggle/working") if Path("/kaggle/working").is_dir() else Path.cwd())
    res_dir, ckpt_dir = root / "results", root / "checkpoints"
    res_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    return root, res_dir, ckpt_dir


def discover_files(res_dir: Path, ckpt_dir: Path) -> Dict[str, Path]:
    found: Dict[str, Path] = {}
    for cf in ckpt_dir.glob("*.pth"):
        found[cf.name] = cf
    k_in = Path("/kaggle/input")
    if k_in.is_dir():
        for cf in k_in.rglob("*.pth"):
            found.setdefault(cf.name, cf)
        for jf in k_in.rglob("rev1_job4_*.json"):
            dst = res_dir / jf.name
            if not dst.is_file():
                shutil.copy2(jf, dst)
    print(f"[DISCOVERY] Found {len(found)} .pth checkpoints.")
    return found


def find_intel_test_dir(data_dir: Optional[str] = None) -> Path:
    roots = [Path(data_dir)] if data_dir else []
    k_in = Path("/kaggle/input")
    if k_in.is_dir():
        for seg_te in k_in.rglob("seg_test"):
            if seg_te.is_dir():
                roots.append(seg_te.parent)
    roots.extend([Path("./data/intel"), Path("./data")])
    for r in roots:
        for te in (r / "seg_test" / "seg_test", r / "seg_test"):
            if te.is_dir() and len([d for d in te.iterdir() if d.is_dir() and d.name != "seg_test"]) == 6:
                return te
    import kagglehub  # type: ignore
    dl = Path(kagglehub.dataset_download("puneet6060/intel-image-classification"))
    for te in (dl / "seg_test" / "seg_test", dl / "seg_test"):
        if te.is_dir():
            return te
    raise FileNotFoundError("Intel seg_test not found.")


def get_stratified_indices(targets: Sequence[int], max_samples: int, seed: int = 42) -> List[int]:
    rng = np.random.default_rng(seed)
    arr = np.asarray(targets)
    classes = np.unique(arr)
    per_cls = max(1, max_samples // len(classes))
    rem = max_samples - per_cls * len(classes)
    sel: List[int] = []
    for i, c in enumerate(classes):
        idx = np.where(arr == c)[0]
        rng.shuffle(idx)
        sel.extend(idx[: per_cls + (1 if i < rem else 0)].tolist())
    return sel


def worker_loop(gpu_id: int, units: List[Dict[str, Any]], found: Dict[str, Path], test_dir: Path, res_dir: Path, budget_sec: float, job_t0: float):
    from autoattack import AutoAttack  # type: ignore

    device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
    # IMPORTANT: ToTensor() only (pixel range [0, 1]) because PixelSpaceNormalizedWrapper normalizes internally!
    tf_01 = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor()])
    test_ds = datasets.ImageFolder(root=str(test_dir), transform=tf_01)

    for u in units:
        uid = u["unit_id"]
        out_p = res_dir / f"{uid}.json"
        if out_p.is_file():
            print(f"[GPU{gpu_id}] SKIP {uid}")
            continue
        if (time.perf_counter() - job_t0) > budget_sec:
            print(f"[GPU{gpu_id}] TIME GUARD reached before {uid}")
            break

        m_name, df, s = u["model"], u["defense"], u["seed"]
        ckpt_map = {
            "pgd_at": f"best_{m_name}_sac_beta0p0_intel_seed{s}.pth",
            "sac_b0p2": f"best_{m_name}_sac_beta0p2_intel_seed{s}.pth",
            "trades": f"best_{m_name}_trades_intel_seed{s}.pth",
            "mart": f"best_{m_name}_mart_intel_seed{s}.pth",
        }
        ck = ckpt_map[df]
        if ck not in found:
            out_p.write_text(json.dumps({"unit_id": uid, "status": "missing_checkpoint", "expected": ck}, indent=2), encoding="utf-8")
            print(f"[GPU{gpu_id}] MISSING checkpoint {ck} for {uid}")
            continue

        t0 = time.perf_counter()
        print(f"[GPU{gpu_id}] START Official AutoAttack (standard, N={u['n_img']}) -> {uid}")
        try:
            base = timm.create_model(TIMM_REGISTRY[m_name], pretrained=False, num_classes=6, drop_rate=0.2).float()
            sd = torch.load(found[ck], map_location="cpu", weights_only=False)
            if isinstance(sd, dict) and "model_state_dict" in sd:
                sd = sd["model_state_dict"]
            base.load_state_dict({k.replace("module.", ""): (v.float() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in sd.items()}, strict=False)
            wrapped = PixelSpaceNormalizedWrapper(base).to(device).float().eval()

            idx = get_stratified_indices(test_ds.targets, u["n_img"], seed=42)
            loader = DataLoader(Subset(test_ds, idx), batch_size=len(idx), shuffle=False)
            x_all, y_all = next(iter(loader))
            x_all = x_all.float()
            y_all = y_all.long()

            # Clean accuracy check in strict FP32
            clean_preds = []
            with torch.no_grad():
                for st in range(0, len(x_all), 64):
                    clean_preds.append(wrapped(x_all[st : st + 64].to(device)).argmax(dim=1).cpu())
            clean_preds = torch.cat(clean_preds, dim=0)
            clean_acc = float((clean_preds == y_all).float().mean().item())

            log_file = res_dir / f"{uid}_aa.log"
            adversary = AutoAttack(
                wrapped,
                norm="Linf",
                eps=0.03,
                version="standard",
                device=device,
                verbose=True,
                log_path=str(log_file),
            )
            adversary.seed = 42 + s
            # Intel Natural Scenes has K=6 classes -> at most K-1=5 non-true target classes!
            adversary.apgd_targeted.n_target_classes = 5
            adversary.fab.n_target_classes = 5
            # Run official standard evaluation (APGD-CE, APGD-T [5 targets], FAB-T [5 targets], Square 5000 queries)
            bs = 32 if m_name == "swin_tiny" else 50
            x_adv = adversary.run_standard_evaluation(x_all, y_all, bs=bs)

            # Parse per-attack progressive robust accuracies from official AutoAttack log
            stage_accs: Dict[str, float] = {}
            if log_file.is_file():
                import re as _re
                log_txt = log_file.read_text(encoding="utf-8", errors="ignore")
                for st_name in ("APGD-CE", "APGD-T", "FAB-T", "SQUARE"):
                    mm = _re.search(rf"robust accuracy after {st_name}:\s*([0-9.]+)%", log_txt, flags=_re.IGNORECASE)
                    if mm:
                        stage_accs[st_name.lower()] = round(float(mm.group(1)) / 100.0, 4)

            adv_preds = []
            with torch.no_grad():
                for st in range(0, len(x_adv), 64):
                    adv_preds.append(wrapped(x_adv[st : st + 64].to(device)).argmax(dim=1).cpu())
            adv_preds = torch.cat(adv_preds, dim=0)
            robust_acc = float((adv_preds == y_all).float().mean().item())
            max_linf = float((x_adv - x_all).abs().max().item())

            payload = {
                "unit_id": uid,
                "status": "ok",
                "attack_suite": "official_autoattack_standard",
                "attacks": ["apgd-ce", "apgd-t", "fab-t", "square-5000"],
                "model": m_name,
                "defense": df,
                "seed": s,
                "checkpoint": ck,
                "num_eval_images": len(x_all),
                "epsilon": 0.03,
                "max_linf_verified": round(max_linf, 5),
                "clean_accuracy": round(clean_acc, 4),
                "stage_accuracies": stage_accs,
                "official_autoattack_accuracy": round(robust_acc, 4),
                "elapsed_seconds": round(time.perf_counter() - t0, 2),
            }
            out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            print(f"[GPU{gpu_id}] DONE {uid} | Clean={clean_acc*100:.2f}% | Official AA={robust_acc*100:.2f}% | MaxLinf={max_linf:.4f} ({payload['elapsed_seconds']/60:.1f}m)")
            del wrapped, base, x_adv
        except Exception as e:
            import traceback
            traceback.print_exc()
            out_p.write_text(json.dumps({"unit_id": uid, "status": "error", "error": str(e)}, indent=2), encoding="utf-8")
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", type=str, default=None)
    p.add_argument("--out_root", type=str, default=None)
    p.add_argument("--budget_minutes", type=float, default=270.0)
    p.add_argument("--models", type=str, default="convnext_tiny,swin_tiny")
    p.add_argument("--dry_run", action="store_true")
    args = p.parse_args()

    job_t0 = time.perf_counter()
    env_meta = print_system_header(args.budget_minutes)
    root, res_dir, ckpt_dir = get_dirs(args.out_root)
    found = discover_files(res_dir, ckpt_dir)
    test_dir = find_intel_test_dir(args.data_dir)

    n_img = 16 if args.dry_run else 500
    queue: List[Dict[str, Any]] = []
    # Core 8 Seed-0 ConvNeXt & Swin cells (4 defenses x 2 backbones) -> finishes cleanly in ~1.2-1.7 h on 2x T4!
    sel_models = [m.strip() for m in args.models.split(",") if m.strip()]
    for m in sel_models:
        for df in ("pgd_at", "sac_b0p2", "trades", "mart"):
            queue.append({"unit_id": f"rev1_job4_official_aa_{m}_{df}_seed0", "model": m, "defense": df, "seed": 0, "n_img": n_img})

    pending = [u for u in queue if not (res_dir / f"{u['unit_id']}.json").is_file()]
    print(f"[ESTIMATE] Pending units: {len(pending)}/{len(queue)} | Seed-0 core = 8 units (~18-25 min each -> ~1.3-1.7 h on 2x T4)")

    n_gpus = min(2, torch.cuda.device_count()) if torch.cuda.is_available() else 0
    budget_sec = args.budget_minutes * 60.0
    if n_gpus == 2 and len(pending) > 1:
        mp.set_start_method("spawn", force=True)
        p0 = mp.Process(target=worker_loop, args=(0, pending[0::2], found, test_dir, res_dir, budget_sec, job_t0))
        p1 = mp.Process(target=worker_loop, args=(1, pending[1::2], found, test_dir, res_dir, budget_sec, job_t0))
        p0.start(); p1.start(); p0.join(); p1.join()
    else:
        worker_loop(0, pending, found, test_dir, res_dir, budget_sec, job_t0)

    done = sorted(f.name for f in res_dir.glob("rev1_job4_*.json"))
    wall_min = round((time.perf_counter() - job_t0) / 60.0, 2)
    (res_dir / "rev1_job4_manifest.json").write_text(json.dumps({"job_id": JOB_ID, "environment": env_meta, "completed": len(done), "total_wall_minutes": wall_min, "files": done}, indent=2), encoding="utf-8")
    zip_out = shutil.make_archive(str(root / "rev1_job4_results"), "zip", str(res_dir))
    print(f"\n[COMPLETE] Job 4 finished in {wall_min:.1f} min -> {zip_out} ({len(done)} files)")


if __name__ == "__main__":
    main()
