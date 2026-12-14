#!/usr/bin/env python3
"""
Revision-2 — PRIORITY 1: Audited 3-Seed Official Standard AutoAttack Verification
==================================================================================
Purpose:
  1. Forensically audit the Revision-1 Official AutoAttack anomalies on Intel Natural Scenes:
     - ConvNeXt-Tiny Seed 0: PGD-AT 32.40% vs SAC (beta=0.2) 67.00% (while S6 reduced-AA was ~67.1% for both)
     - Swin-Tiny Seed 0: PGD-AT 6.40% & SAC (beta=0.2) 6.80% (while S6 reduced-AA was ~37.8% / 36.9%)
  2. Fix every provenance/verification weakness identified in the code audit:
     - `load_state_dict(..., strict=True)` (zero silent missing/unexpected keys)
     - Full resolved checkpoint path, file size, SHA-256 hash, and on-disk tensor dtypes logged
     - Explicit `model.eval()` and FP32 parameter dtype assertions across every submodule
     - Explicit PixelSpaceNormalizedWrapper vs manual ImageNet-normalization logit parity assertion (< 1e-4)
     - Same-checkpoint pre-AA diagnostic suite on the EXACT same N=500 stratified images BEFORE AutoAttack:
       Clean, FGSM(0.03), PGD-10(0.03), 25-step APGD-CE(0.03), Unbounded PGD(0.50), FGSM-PGD10 gap, grad L2 norm
  3. Run official `autoattack` (`version='standard'`: APGD-CE, APGD-T [5 targets], FAB-T [5 targets], Square-5000)
     at eps=0.03 on N=500 stratified Intel test images (seed=42) in strict FP32 across ALL 3 seeds {0, 1, 2} for:
     - ConvNeXt-Tiny x {PGD-AT (beta=0.0), SAC-PGD-AT (beta=0.2)} x Seeds {0, 1, 2}  (6 units)
     - Swin-Tiny     x {PGD-AT (beta=0.0), SAC-PGD-AT (beta=0.2)} x Seeds {0, 1, 2}  (6 units)
  4. Split into two <= 8 h dual-T4 presets so Kaggle session timeouts never lose work:
     - `--preset p1a`: ConvNeXt Seeds {0, 1} (4 units, ~5.5-7.4 h on 2x T4) + ~15m Seed-0 retrain diagnostic
     - `--preset p1b`: ConvNeXt Seed 2 + Swin Seeds {0, 1, 2} (8 units, ~5.0-6.5 h on 2x T4)

Target Hardware : Kaggle 2x Tesla T4 (14.5 GB VRAM each), strict FP32, dual-GPU independent processes.
Inputs to Attach:
  - Dataset : `Intel Image Classification` (`puneet6060/intel-image-classification`)
  - Notebook: `notebook12b3779eb4`  (S1 clean ConvNeXt-Tiny checkpoints: seeds 0, 1, 2)
  - Notebook: `notebook04eeb49274`  (S1 clean Swin-Tiny checkpoints: seeds 0, 1, 2)
  - Notebook: `rev1-job2-s6-val-beta` (optional but recommended for Seed-0 Job-2 checkpoint audit)
Outputs to Download:
  - `/kaggle/working/rev2_<preset>_results.zip` (< 1 MB: per-unit JSONs, raw AutoAttack `.log`s, summary JSON)
  - Strict FP32 checkpoints saved outside the zip in `/kaggle/working/checkpoints/` (~440-880 MB) for optional reuse.
"""

import argparse
import gc
import hashlib
import json
import math
import multiprocessing as mp
import os
import random
import re
import shutil
import subprocess
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

import timm

JOB_ID = "rev2_p1_official_aa_3seeds"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
TIMM_REGISTRY = {
    "convnext_tiny": "convnext_tiny",
    "swin_tiny": "swin_tiny_patch4_window7_224",
}

PRESET_UNITS: Dict[str, List[Tuple[str, str, int]]] = {
    # Interleaved by defense so GPU 0 runs PGD-AT and GPU 1 runs SAC in parallel (balanced wall time)
    "p1a": [
        ("convnext_tiny", "pgd_at", 0),
        ("convnext_tiny", "sac_b0p2", 0),
        ("convnext_tiny", "pgd_at", 1),
        ("convnext_tiny", "sac_b0p2", 1),
    ],
    "p1b": [
        ("convnext_tiny", "pgd_at", 2),
        ("convnext_tiny", "sac_b0p2", 2),
        ("swin_tiny", "pgd_at", 0),
        ("swin_tiny", "sac_b0p2", 0),
        ("swin_tiny", "pgd_at", 1),
        ("swin_tiny", "sac_b0p2", 1),
        ("swin_tiny", "pgd_at", 2),
        ("swin_tiny", "sac_b0p2", 2),
    ],
    "all": [
        ("convnext_tiny", "pgd_at", 0),
        ("convnext_tiny", "sac_b0p2", 0),
        ("convnext_tiny", "pgd_at", 1),
        ("convnext_tiny", "sac_b0p2", 1),
        ("convnext_tiny", "pgd_at", 2),
        ("convnext_tiny", "sac_b0p2", 2),
        ("swin_tiny", "pgd_at", 0),
        ("swin_tiny", "sac_b0p2", 0),
        ("swin_tiny", "pgd_at", 1),
        ("swin_tiny", "sac_b0p2", 1),
        ("swin_tiny", "pgd_at", 2),
        ("swin_tiny", "sac_b0p2", 2),
    ],
}


# ---------------------------------------------------------------------------
# Strict-FP32 Pixel-Space Wrapper (Input in [0, 1] -> ImageNet Normalized)
# ---------------------------------------------------------------------------
class PixelSpaceNormalizedWrapper(nn.Module):
    """Wraps an ImageNet-normalized classifier to accept [0, 1] pixel tensors in strict FP32."""

    def __init__(self, base_model: nn.Module):
        super().__init__()
        self.base_model = base_model
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1))

    def forward(self, x_01: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=x_01.device.type, enabled=False):
            x_norm = (x_01.float() - self.mean) / self.std
            return self.base_model(x_norm).float()


# ---------------------------------------------------------------------------
# Environment, Determinism, Discovery & Provenance Helpers
# ---------------------------------------------------------------------------
def set_seed(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def print_system_header(preset: str, time_box_min: float) -> Dict[str, Any]:
    print("=" * 84)
    print(f"JOB: {JOB_ID} | Preset: {preset} | Time Box Guard: {time_box_min:.0f} min")
    print("=" * 84)
    try:
        print(
            subprocess.check_output(
                ["nvidia-smi", "--query-gpu=index,name,memory.total,memory.free", "--format=csv"],
                text=True,
            ).strip()
        )
    except Exception:
        pass
    try:
        print(subprocess.check_output(["free", "-h"], text=True).strip())
    except Exception:
        pass
    import autoattack  # type: ignore

    work = Path("/kaggle/working") if Path("/kaggle/working").is_dir() else Path.cwd()
    free_gb = shutil.disk_usage(work).free / (1024 ** 3)
    print(
        f"Disk Free ({work}): {free_gb:.2f} GB | PyTorch: {torch.__version__} | "
        f"timm: {timm.__version__} | GPUs: {torch.cuda.device_count()}"
    )
    print(f"Official AutoAttack module: {autoattack.__file__}")
    return {
        "job_id": JOB_ID,
        "preset": preset,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "torch_version": torch.__version__,
        "timm_version": timm.__version__,
        "autoattack_module": str(autoattack.__file__),
        "gpu_count": torch.cuda.device_count(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "disk_free_gb_start": round(free_gb, 2),
    }


def get_dirs(out_root: Optional[str] = None) -> Tuple[Path, Path, Path]:
    root = (
        Path(out_root)
        if out_root
        else (Path("/kaggle/working") if Path("/kaggle/working").is_dir() else Path.cwd())
    )
    res_dir = root / "results"
    ckpt_dir = root / "checkpoints"
    cache_dir = root / "pretrained_cache"
    for d in (res_dir, ckpt_dir, cache_dir):
        d.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(cache_dir / "hf")
    os.environ["TORCH_HOME"] = str(cache_dir / "torch")
    os.environ["TIMM_CACHE_DIR"] = str(cache_dir / "timm")
    return root, res_dir, ckpt_dir


def discover_files(res_dir: Path, ckpt_dir: Path) -> Tuple[Dict[str, Path], Dict[str, List[str]]]:
    """Deterministic checkpoint discovery that records duplicates and copies prior rev2_p1 logs."""
    candidates: Dict[str, List[Path]] = {}
    for cf in sorted(ckpt_dir.glob("*.pth")):
        candidates.setdefault(cf.name, []).append(cf)
    k_in = Path("/kaggle/input")
    if k_in.is_dir():
        for cf in sorted(k_in.rglob("*.pth")):
            candidates.setdefault(cf.name, []).append(cf)
        for pat in ("rev2_p1_*.json", "rev2_p1_*_aa.log"):
            for jf in sorted(k_in.rglob(pat)):
                dst = res_dir / jf.name
                if not dst.is_file():
                    shutil.copy2(jf, dst)

    def _rank_path(p: Path) -> Tuple[int, str]:
        s = str(p).lower()
        if str(ckpt_dir).lower() in s:
            return (0, s)
        if "rev2" in s:
            return (1, s)
        if "job2" in s:
            return (2, s)
        if "notebook" in s:
            return (3, s)
        return (4, s)

    resolved: Dict[str, Path] = {}
    duplicates: Dict[str, List[str]] = {}
    for name, paths in sorted(candidates.items()):
        ordered = sorted(paths, key=_rank_path)
        resolved[name] = ordered[0]
        if len(ordered) > 1:
            duplicates[name] = [str(x) for x in ordered]
            print(f"[DISCOVERY][WARN] Duplicate checkpoint {name}: using {ordered[0]} (all={duplicates[name]})")
    print(f"[DISCOVERY] Resolved {len(resolved)} unique .pth checkpoints ({len(duplicates)} duplicates resolved deterministically).")
    return resolved, duplicates


def find_intel_dirs(data_dir: Optional[str] = None) -> Tuple[Path, Path]:
    roots = [Path(data_dir)] if data_dir else []
    k_in = Path("/kaggle/input")
    if k_in.is_dir():
        for seg_tr in sorted(k_in.rglob("seg_train")):
            if seg_tr.is_dir():
                roots.append(seg_tr.parent)
    roots.extend([Path("./data/intel"), Path("./data")])
    for r in roots:
        if not r.is_dir():
            continue
        for tr, te in [
            (r / "seg_train" / "seg_train", r / "seg_test" / "seg_test"),
            (r / "seg_train", r / "seg_test"),
        ]:
            if tr.is_dir() and te.is_dir():
                subdirs = [d for d in tr.iterdir() if d.is_dir() and d.name != "seg_train"]
                if len(subdirs) == 6:
                    return tr, te
    import kagglehub  # type: ignore

    dl = Path(kagglehub.dataset_download("puneet6060/intel-image-classification"))
    for tr, te in [
        (dl / "seg_train" / "seg_train", dl / "seg_test" / "seg_test"),
        (dl / "seg_train", dl / "seg_test"),
    ]:
        if tr.is_dir() and te.is_dir():
            return tr, te
    raise FileNotFoundError("Intel seg_train/seg_test not found.")


class TransformSubset(Dataset):
    def __init__(self, ds: Dataset, indices: Sequence[int], tf, targets: Sequence[int]):
        self.ds, self.indices, self.tf = ds, list(indices), tf
        self.targets = [int(targets[i]) for i in self.indices]

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        img, lbl = self.ds[self.indices[i]]
        return self.tf(img), int(lbl)


def stratified_split(targets: Sequence[int], val_ratio: float = 0.15, seed: int = 0) -> Tuple[List[int], List[int]]:
    rng = np.random.default_rng(seed)
    arr = np.asarray(targets)
    tr, va = [], []
    for c in np.unique(arr):
        idx = np.where(arr == c)[0]
        rng.shuffle(idx)
        nv = max(1, int(len(idx) * val_ratio))
        va.extend(idx[:nv].tolist())
        tr.extend(idx[nv:].tolist())
    rng.shuffle(tr)
    rng.shuffle(va)
    return tr, va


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


def _norm_bounds(device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m = torch.tensor(IMAGENET_MEAN, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    s = torch.tensor(IMAGENET_STD, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    return (0.0 - m) / s, (1.0 - m) / s, s


def swin_reshape(t: torch.Tensor) -> torch.Tensor:
    if t.ndim == 4:
        return t.permute(0, 3, 1, 2)
    b, n, c = t.shape
    h = int(math.isqrt(n))
    return t.reshape(b, h, h, c).permute(0, 3, 1, 2)


def convnext_reshape(t: torch.Tensor) -> torch.Tensor:
    return t.permute(0, 3, 1, 2) if (t.ndim == 4 and t.shape[-1] > t.shape[1]) else t


def get_target_layer(model: nn.Module, model_name: str) -> Tuple[nn.Module, Optional[Callable[[torch.Tensor], torch.Tensor]]]:
    if model_name == "convnext_tiny":
        return model.stages[-1].blocks[-1], convnext_reshape
    if model_name == "swin_tiny":
        return model.layers[-1].blocks[-1].norm1, swin_reshape
    raise ValueError(f"Unsupported model for Priority 1: {model_name}")


# ---------------------------------------------------------------------------
# Strict Model Loading & Integrity Verification
# ---------------------------------------------------------------------------
def load_model_strict_fp32(model_name: str, ckpt_path: Path, device: torch.device) -> Tuple[nn.Module, Dict[str, Any]]:
    """Loads checkpoint with strict=True, logs exact path/SHA256/on-disk dtypes, upcasts to strict FP32."""
    model = timm.create_model(TIMM_REGISTRY[model_name], pretrained=False, num_classes=6, drop_rate=0.2).float()
    raw_obj = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    meta_flag_fp16 = None
    if isinstance(raw_obj, dict) and "model_state_dict" in raw_obj:
        meta_flag_fp16 = raw_obj.get("fp16_state_dict")
        raw_sd = raw_obj["model_state_dict"]
    elif isinstance(raw_obj, dict) and "state_dict" in raw_obj:
        raw_sd = raw_obj["state_dict"]
    else:
        raw_sd = raw_obj

    dtype_counts = Counter(str(v.dtype) for v in raw_sd.values() if torch.is_tensor(v))
    clean_sd = {
        k.replace("module.", ""): (v.float() if torch.is_tensor(v) and v.is_floating_point() else v)
        for k, v in raw_sd.items()
    }
    incompat = model.load_state_dict(clean_sd, strict=True)
    assert len(incompat.missing_keys) == 0 and len(incompat.unexpected_keys) == 0, f"Strict load failed: {incompat}"

    model = model.to(device).float().eval()
    assert all(not m.training for m in model.modules()), "Model contains submodules still in training mode!"
    assert all(p.dtype == torch.float32 for p in model.parameters()), "Model contains non-FP32 parameters!"

    info = {
        "full_path": str(ckpt_path),
        "filename": ckpt_path.name,
        "size_mb": round(ckpt_path.stat().st_size / (1024 ** 2), 2),
        "sha256": file_sha256(ckpt_path),
        "on_disk_tensor_dtypes": dict(dtype_counts),
        "metadata_fp16_flag": meta_flag_fp16,
        "upcast_from_fp16": ("torch.float16" in dtype_counts),
        "strict_load_verified": True,
    }
    return model, info


def verify_pixel_wrapper_parity(wrapped: PixelSpaceNormalizedWrapper, x_01: torch.Tensor, device: torch.device) -> Dict[str, Any]:
    """Asserts PixelSpaceNormalizedWrapper matches manual ImageNet normalization and eval/FP32 invariants."""
    assert not wrapped.training and all(not m.training for m in wrapped.modules()), "Wrapper not in eval()!"
    assert all(p.dtype == torch.float32 for p in wrapped.parameters()), "Wrapper has non-FP32 params!"
    x_sub = x_01[:16].to(device).float()
    x_min, x_max = float(x_sub.min().item()), float(x_sub.max().item())
    assert x_min >= -1e-6 and x_max <= 1.0 + 1e-6, f"Input tensor not in [0, 1]: [{x_min}, {x_max}]"

    mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    with torch.no_grad():
        with torch.amp.autocast(device_type=device.type, enabled=False):
            out_wrap = wrapped(x_sub)
            out_manual = wrapped.base_model((x_sub - mean) / std).float()
    max_diff = float((out_wrap - out_manual).abs().max().item())
    assert max_diff < 1e-4, f"Normalization parity failed: max_diff={max_diff}"
    return {
        "all_modules_eval": True,
        "all_params_fp32": True,
        "input_range_01": [round(x_min, 5), round(x_max, 5)],
        "wrapper_vs_manual_norm_max_logit_diff": round(max_diff, 8),
    }


# ---------------------------------------------------------------------------
# Canonical Strict-FP32 3-Epoch Defense Training (For Seeds Missing Defended Ckpt)
# ---------------------------------------------------------------------------
def pgd_norm_fp32(model: nn.Module, images: torch.Tensor, labels: torch.Tensor, eps: float = 0.03, steps: int = 2) -> torch.Tensor:
    model.eval()
    lo, hi, std = _norm_bounds(images.device)
    eps_s = eps / std
    alpha_s = (2.5 * eps / max(1, steps)) / std
    with torch.amp.autocast(device_type=images.device.type, enabled=False):
        orig = images.detach().float()
        adv = torch.max(torch.min(orig + torch.empty_like(orig).uniform_(-1.0, 1.0) * eps_s, hi), lo).detach()
        for _ in range(steps):
            adv.requires_grad_(True)
            loss = F.cross_entropy(model(adv), labels)
            model.zero_grad(set_to_none=True)
            loss.backward()
            with torch.no_grad():
                adv = torch.max(torch.min(orig + torch.clamp(adv + alpha_s * adv.grad.sign() - orig, -eps_s, eps_s), hi), lo).detach()
    return adv


def train_defended_canonical_fp32(
    model_name: str,
    defense: str,
    seed: int,
    beta_val: float,
    clean_ckpt: Path,
    train_ds: Dataset,
    val_ds: Dataset,
    device: torch.device,
    save_ckpt_path: Optional[Path] = None,
    dry_run: bool = False,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Canonical strict-FP32 3-epoch PGD-AT / SAC-PGD-AT fine-tuning (deterministic num_workers=0)."""
    set_seed(seed + int(round(beta_val * 1000)))
    model, init_info = load_model_strict_fp32(model_name, clean_ckpt, device)
    t_layer, r_tf = get_target_layer(model, model_name)
    cap: Dict[str, torch.Tensor] = {}

    def _hook(_m, _i, out):
        cap["act"] = out[0] if isinstance(out, tuple) else out

    h = t_layer.register_forward_hook(_hook)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    epochs = 1 if dry_run else 3
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    ce = nn.CrossEntropyLoss(label_smoothing=0.05)

    # num_workers=0 guarantees exact deterministic augmentation/shuffling under set_seed()
    tr_loader = DataLoader(train_ds, batch_size=64, shuffle=True, num_workers=0, pin_memory=(device.type == "cuda"))
    val_idx = get_stratified_indices(getattr(val_ds, "targets", []), 32 if dry_run else 300, seed=seed)
    val_sub = DataLoader(Subset(val_ds, val_idx), batch_size=64, shuffle=False, num_workers=0)

    best_score, best_ep, best_sd = -1.0, 1, None
    history: Dict[str, Any] = {"train_loss": [], "reg_loss": [], "val_clean_acc": [], "val_pgd5_acc": []}
    t_tr0 = time.perf_counter()
    try:
        for ep in range(1, epochs + 1):
            model.train()
            tot_loss = tot_reg = 0.0
            tot_n = 0
            for bi, (imgs, lbls) in enumerate(tr_loader):
                if dry_run and bi >= 2:
                    break
                imgs, lbls = imgs.to(device).float(), lbls.to(device)
                adv = pgd_norm_fp32(model, imgs, lbls, eps=0.03, steps=2)
                cap.clear()
                model.train()
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type, enabled=False):
                    lc = model(imgs)
                    ac = r_tf(cap["act"]) if r_tf else cap["act"]
                    ec = F.normalize(torch.sqrt(torch.sum(ac.float() ** 2, dim=1) + 1e-8).reshape(imgs.size(0), -1), p=2, dim=1)
                    cap.clear()
                    la = model(adv)
                    aa = r_tf(cap["act"]) if r_tf else cap["act"]
                    ea = F.normalize(torch.sqrt(torch.sum(aa.float() ** 2, dim=1) + 1e-8).reshape(imgs.size(0), -1), p=2, dim=1)
                    cap.clear()
                    reg = torch.mean(torch.sum((ec - ea) ** 2, dim=1))
                    loss = 0.5 * ce(lc, lbls) + 0.5 * ce(la, lbls) + float(beta_val) * reg
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                bs_i = imgs.size(0)
                tot_loss += float(loss.item()) * bs_i
                tot_reg += float(reg.item()) * bs_i
                tot_n += bs_i
            sch.step()

            model.eval()
            cc = pc_n = v_tot = 0
            for vi, vl in val_sub:
                vi, vl = vi.to(device).float(), vl.to(device)
                va = pgd_norm_fp32(model, vi, vl, eps=0.03, steps=5)
                with torch.no_grad():
                    with torch.amp.autocast(device_type=device.type, enabled=False):
                        cc += int((model(vi).argmax(dim=1) == vl).sum().item())
                        pc_n += int((model(va).argmax(dim=1) == vl).sum().item())
                v_tot += vi.size(0)
            vc = cc / max(1, v_tot)
            vp = pc_n / max(1, v_tot)
            sc = 0.5 * vc + 0.5 * vp
            history["train_loss"].append(round(tot_loss / max(1, tot_n), 4))
            history["reg_loss"].append(round(tot_reg / max(1, tot_n), 5))
            history["val_clean_acc"].append(round(vc, 4))
            history["val_pgd5_acc"].append(round(vp, 4))
            if sc > best_score:
                best_score, best_ep = sc, ep
                best_sd = {k: v.detach().cpu().float().clone() for k, v in model.state_dict().items()}
    finally:
        h.remove()

    assert best_sd is not None
    model.load_state_dict(best_sd, strict=True)
    model = model.to(device).float().eval()
    history["best_epoch"] = best_ep
    history["best_val_score"] = round(best_score, 4)
    history["train_seconds"] = round(time.perf_counter() - t_tr0, 2)

    saved_info: Dict[str, Any] = {
        "source_type": "trained_canonical_fp32",
        "init_clean_checkpoint": init_info,
        "training_history": history,
        "saved_fp32_path": None,
        "sha256": None,
        "upcast_from_fp16": False,
        "strict_load_verified": True,
    }
    if save_ckpt_path is not None and not dry_run:
        torch.save(
            {
                "job_id": JOB_ID,
                "model_name": model_name,
                "defense": defense,
                "beta": beta_val,
                "seed": seed,
                "fp16_state_dict": False,
                "history": history,
                "model_state_dict": best_sd,
            },
            save_ckpt_path,
        )
        saved_info["saved_fp32_path"] = str(save_ckpt_path)
        saved_info["size_mb"] = round(save_ckpt_path.stat().st_size / (1024 ** 2), 2)
        saved_info["sha256"] = file_sha256(save_ckpt_path)
    return model, saved_info


# ---------------------------------------------------------------------------
# Same-Checkpoint Pre-AA Diagnostic Attacks (All in [0, 1] Pixel Space via `wrapped`)
# ---------------------------------------------------------------------------
def fgsm_pixel_fp32(wrapped: nn.Module, x_01: torch.Tensor, y: torch.Tensor, eps: float = 0.03) -> torch.Tensor:
    wrapped.eval()
    with torch.amp.autocast(device_type=x_01.device.type, enabled=False):
        adv = x_01.detach().float().clone().requires_grad_(True)
        loss = F.cross_entropy(wrapped(adv), y)
        wrapped.zero_grad(set_to_none=True)
        loss.backward()
        with torch.no_grad():
            return torch.clamp(adv + eps * adv.grad.detach().sign(), 0.0, 1.0).detach()


def pgd_pixel_fp32(wrapped: nn.Module, x_01: torch.Tensor, y: torch.Tensor, eps: float = 0.03, steps: int = 10) -> torch.Tensor:
    wrapped.eval()
    alpha = 2.5 * eps / max(1, steps)
    with torch.amp.autocast(device_type=x_01.device.type, enabled=False):
        orig = x_01.detach().float()
        adv = torch.clamp(orig + torch.empty_like(orig).uniform_(-eps, eps), 0.0, 1.0).detach()
        for _ in range(steps):
            adv.requires_grad_(True)
            loss = F.cross_entropy(wrapped(adv), y)
            wrapped.zero_grad(set_to_none=True)
            loss.backward()
            with torch.no_grad():
                adv = torch.clamp(orig + torch.clamp(adv + alpha * adv.grad.detach().sign() - orig, -eps, eps), 0.0, 1.0).detach()
    return adv


def apgd_ce_25step_pixel_fp32(wrapped: nn.Module, x_01: torch.Tensor, y: torch.Tensor, eps: float = 0.03, steps: int = 25) -> torch.Tensor:
    """Exact pixel-space equivalent of S6 reduced 25-step 1-restart APGD-CE."""
    wrapped.eval()
    orig = x_01.detach().float()
    b = orig.size(0)
    x = torch.clamp(orig + torch.empty_like(orig).uniform_(-eps, eps), 0.0, 1.0).detach()
    x_prev, x_best = x.clone(), x.clone()
    eta = 2.0 * eps * torch.ones((b, 1, 1, 1), device=orig.device, dtype=torch.float32)
    ckpts = {max(1, int(0.22 * steps)), max(2, int(0.50 * steps)), max(3, int(0.75 * steps))}

    with torch.amp.autocast(device_type=orig.device.type, enabled=False):
        x.requires_grad_(True)
        li = F.cross_entropy(wrapped(x), y, reduction="none")
        wrapped.zero_grad(set_to_none=True)
        li.sum().backward()
        grad = x.grad.detach()
        best_l, prev_best = li.detach().clone(), li.detach().clone()
        inc = torch.zeros(b, device=orig.device)
        since_ckpt = 0
        for st in range(1, steps + 1):
            with torch.no_grad():
                z = torch.clamp(orig + torch.clamp(x + eta * grad.sign() - orig, -eps, eps), 0.0, 1.0)
                xn = torch.clamp(orig + torch.clamp(x + 0.75 * (z - x) + 0.25 * (x - x_prev) - orig, -eps, eps), 0.0, 1.0)
            x_prev, x = x.detach(), xn.detach().requires_grad_(True)
            li = F.cross_entropy(wrapped(x), y, reduction="none")
            wrapped.zero_grad(set_to_none=True)
            li.sum().backward()
            grad = x.grad.detach()
            with torch.no_grad():
                imp = li.detach() > best_l
                inc += imp.float()
                since_ckpt += 1
                best_l = torch.where(imp, li.detach(), best_l)
                x_best = torch.where(imp.view(-1, 1, 1, 1), x.detach(), x_best)
                if st in ckpts:
                    halve = (inc < 0.75 * since_ckpt) | (best_l <= prev_best + 1e-6)
                    eta = torch.where(halve.view(-1, 1, 1, 1), eta * 0.5, eta)
                    x = torch.where(halve.view(-1, 1, 1, 1), x_best, x)
                    x_prev = x.clone()
                    prev_best = best_l.clone()
                    inc.zero_()
                    since_ckpt = 0
    return x_best.detach()


def run_pre_aa_diagnostics(
    wrapped: PixelSpaceNormalizedWrapper,
    x_all: torch.Tensor,
    y_all: torch.Tensor,
    device: torch.device,
    seed: int,
    bs: int,
    eps: float = 0.03,
) -> Dict[str, Any]:
    """Runs Clean, FGSM, PGD-10, 25-step APGD-CE, and Unbounded PGD-0.50 on the EXACT same N=500 images."""
    set_seed(seed + 2026)
    wrapped.eval()
    n = len(x_all)
    c_cl = c_fg = c_p10 = c_ap25 = c_unb = 0
    max_linf_p10 = 0.0
    grad_norms: List[float] = []
    t0 = time.perf_counter()

    for bi, st in enumerate(range(0, n, bs)):
        xb = x_all[st : st + bs].to(device).float()
        yb = y_all[st : st + bs].to(device).long()

        if bi == 0:
            xg = xb.detach().clone().requires_grad_(True)
            F.cross_entropy(wrapped(xg), yb).backward()
            grad_norms.extend(torch.norm(xg.grad.detach().reshape(xb.size(0), -1), p=2, dim=1).cpu().tolist())
            wrapped.zero_grad(set_to_none=True)

        with torch.no_grad():
            c_cl += int((wrapped(xb).argmax(dim=1) == yb).sum().item())

        adv_fg = fgsm_pixel_fp32(wrapped, xb, yb, eps=eps)
        adv_p10 = pgd_pixel_fp32(wrapped, xb, yb, eps=eps, steps=10)
        adv_ap25 = apgd_ce_25step_pixel_fp32(wrapped, xb, yb, eps=eps, steps=25)
        adv_unb = pgd_pixel_fp32(wrapped, xb, yb, eps=0.50, steps=10)

        max_linf_p10 = max(max_linf_p10, float((adv_p10 - xb).abs().max().item()))
        with torch.no_grad():
            c_fg += int((wrapped(adv_fg).argmax(dim=1) == yb).sum().item())
            c_p10 += int((wrapped(adv_p10).argmax(dim=1) == yb).sum().item())
            c_ap25 += int((wrapped(adv_ap25).argmax(dim=1) == yb).sum().item())
            c_unb += int((wrapped(adv_unb).argmax(dim=1) == yb).sum().item())

    fg_acc = c_fg / n
    p10_acc = c_p10 / n
    return {
        "num_eval_images": n,
        "clean_accuracy": round(c_cl / n, 4),
        "fgsm_003_accuracy": round(fg_acc, 4),
        "pgd10_003_accuracy": round(p10_acc, 4),
        "apgd_ce_25step_accuracy": round(c_ap25 / n, 4),
        "unbounded_pgd_050_accuracy": round(c_unb / n, 4),
        "fgsm_minus_pgd10_gap": round(fg_acc - p10_acc, 4),
        "max_linf_pgd10_verified": round(max_linf_p10, 5),
        "input_grad_l2_norm_mean": round(float(np.mean(grad_norms)) if grad_norms else 0.0, 5),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }


def parse_aa_log(log_file: Path) -> Tuple[Dict[str, float], List[str]]:
    stage_accs: Dict[str, float] = {}
    warnings: List[str] = []
    if log_file.is_file():
        txt = log_file.read_text(encoding="utf-8", errors="ignore")
        for st_name in ("APGD-CE", "APGD-T", "FAB-T", "SQUARE"):
            mm = re.search(rf"robust accuracy after {st_name}:\s*([0-9.]+)%", txt, flags=re.IGNORECASE)
            if mm:
                stage_accs[st_name.lower()] = round(float(mm.group(1)) / 100.0, 4)
        for line in txt.splitlines():
            if "warning:" in line.lower():
                warnings.append(line.strip())
    return stage_accs, warnings


# ---------------------------------------------------------------------------
# Worker Process (One Independent GPU per Process)
# ---------------------------------------------------------------------------
def worker_loop(
    gpu_id: int,
    units: List[Dict[str, Any]],
    found: Dict[str, Path],
    train_dir: Path,
    test_dir: Path,
    res_dir: Path,
    ckpt_dir: Path,
    budget_sec: float,
    job_t0: float,
    retrain_seed0: bool,
    run_seed0_retrain_diag: bool,
    dry_run: bool,
) -> None:
    from autoattack import AutoAttack  # type: ignore

    device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
    tf_01 = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor()])
    tr_tf = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.75, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.15, 0.15, 0.15),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    ev_tf_norm = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    base_tr = datasets.ImageFolder(root=str(train_dir))
    test_ds_01 = datasets.ImageFolder(root=str(test_dir), transform=tf_01)

    for u in units:
        uid = u["unit_id"]
        out_p = res_dir / f"{uid}.json"
        if out_p.is_file():
            print(f"[GPU{gpu_id}] SKIP {uid} (already exists)")
            continue
        if (time.perf_counter() - job_t0) > budget_sec:
            print(f"[GPU{gpu_id}] TIME GUARD reached ({(time.perf_counter()-job_t0)/60:.1f}m > {budget_sec/60:.0f}m) before {uid}")
            break

        m_name, df, s, beta_v = u["model"], u["defense"], u["seed"], u["beta"]
        b_tag = "0p0" if df == "pgd_at" else "0p2"
        def_ckpt_name = f"best_{m_name}_sac_beta{b_tag}_intel_seed{s}.pth"
        def_fp32_name = f"best_{m_name}_sac_beta{b_tag}_intel_seed{s}_fp32.pth"
        clean_ckpt_name = f"best_{m_name}_intel_seed{s}.pth"

        t0 = time.perf_counter()
        print(f"\n[GPU{gpu_id}] >>> START {uid} ({m_name} | {df} | seed={s} | N={u['n_img']}) <<<")
        try:
            # 1. Load existing defended checkpoint (strict=True) OR train canonical FP32 from S1 clean checkpoint
            use_attached_def = (not (retrain_seed0 and s == 0)) and (
                def_fp32_name in found or def_ckpt_name in found
            )
            if use_attached_def:
                src_p = found.get(def_fp32_name) or found[def_ckpt_name]
                print(f"[GPU{gpu_id}] Loading existing defended checkpoint (strict=True): {src_p}")
                base_model, ckpt_meta = load_model_strict_fp32(m_name, src_p, device)
                ckpt_meta["source_type"] = "attached_defended_checkpoint"
            else:
                if clean_ckpt_name not in found:
                    msg = f"Missing both defended ({def_ckpt_name}) and S1 clean ({clean_ckpt_name}) checkpoints!"
                    print(f"[GPU{gpu_id}] ERROR: {msg}")
                    out_p.write_text(json.dumps({"unit_id": uid, "status": "missing_checkpoint", "detail": msg}, indent=2), encoding="utf-8")
                    continue
                print(f"[GPU{gpu_id}] Training canonical strict-FP32 3-epoch {m_name} {df} seed={s} from {found[clean_ckpt_name]}")
                tr_idx, va_idx = stratified_split(base_tr.targets, 0.15, seed=s)
                train_ds = TransformSubset(base_tr, tr_idx, tr_tf, base_tr.targets)
                val_ds = TransformSubset(base_tr, va_idx, ev_tf_norm, base_tr.targets)
                save_p = ckpt_dir / def_fp32_name
                base_model, ckpt_meta = train_defended_canonical_fp32(
                    m_name, df, s, beta_v, found[clean_ckpt_name], train_ds, val_ds, device, save_ckpt_path=save_p, dry_run=dry_run
                )

            wrapped = PixelSpaceNormalizedWrapper(base_model).to(device).float().eval()

            # 2. Load exact stratified N=500 Intel test subset (seed=42) in [0, 1] pixel space
            idx = get_stratified_indices(test_ds_01.targets, u["n_img"], seed=42)
            loader = DataLoader(Subset(test_ds_01, idx), batch_size=len(idx), shuffle=False, num_workers=0)
            x_all, y_all = next(iter(loader))
            x_all = x_all.float()
            y_all = y_all.long()

            # 3. Verify eval(), FP32, [0, 1] range, and exact wrapper normalization parity
            audit_checks = verify_pixel_wrapper_parity(wrapped, x_all, device)

            # 4. Same-checkpoint Pre-AA diagnostics (Clean, FGSM, PGD-10, 25-step APGD-CE, Unbounded PGD-0.50)
            bs = 32 if m_name == "swin_tiny" else 50
            pre_diag = run_pre_aa_diagnostics(wrapped, x_all, y_all, device, seed=s, bs=bs, eps=0.03)
            print(
                f"[GPU{gpu_id}] PRE-AA {uid} | Clean={pre_diag['clean_accuracy']*100:.2f}% | "
                f"FGSM={pre_diag['fgsm_003_accuracy']*100:.2f}% | PGD10={pre_diag['pgd10_003_accuracy']*100:.2f}% "
                f"(FGSM-PGD10={pre_diag['fgsm_minus_pgd10_gap']*100:+.2f}pp) | "
                f"APGD25={pre_diag['apgd_ce_25step_accuracy']*100:.2f}% | Unb0.5={pre_diag['unbounded_pgd_050_accuracy']*100:.2f}%"
            )

            # 5. Official Standard AutoAttack (APGD-CE, APGD-T [5], FAB-T [5], Square-5000)
            log_file = res_dir / f"{uid}_aa.log"
            t_aa0 = time.perf_counter()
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
            adversary.apgd_targeted.n_target_classes = 5
            adversary.fab.n_target_classes = 5
            if dry_run:
                adversary.attacks_to_run = ["apgd-ce"]
                adversary.apgd.n_iter = 5
            x_adv = adversary.run_standard_evaluation(x_all, y_all, bs=bs)
            aa_sec = round(time.perf_counter() - t_aa0, 2)

            stage_accs, aa_warnings = parse_aa_log(log_file)

            adv_preds = []
            with torch.no_grad():
                for st in range(0, len(x_adv), 64):
                    adv_preds.append(wrapped(x_adv[st : st + 64].to(device)).argmax(dim=1).cpu())
            adv_preds = torch.cat(adv_preds, dim=0)
            robust_acc = float((adv_preds == y_all).float().mean().item())
            max_linf = float((x_adv - x_all).abs().max().item())
            nan_cnt = int(torch.isnan(x_adv).sum().item())
            assert max_linf <= 0.03005, f"Linf violation: {max_linf}"
            assert nan_cnt == 0, f"NaN found in x_adv: {nan_cnt}"

            payload = {
                "unit_id": uid,
                "status": "ok",
                "job_id": JOB_ID,
                "attack_suite": "official_autoattack_standard",
                "attacks": ["apgd-ce", "apgd-t", "fab-t", "square-5000"] if not dry_run else ["apgd-ce-dry"],
                "model": m_name,
                "defense": df,
                "beta": beta_v,
                "seed": s,
                "num_eval_images": len(x_all),
                "subset_seed": 42,
                "epsilon": 0.03,
                "batch_size": bs,
                "checkpoint_provenance": ckpt_meta,
                "audit_invariants": audit_checks,
                "pre_aa_diagnostics": pre_diag,
                "clean_accuracy": pre_diag["clean_accuracy"],
                "stage_accuracies": stage_accs,
                "official_autoattack_accuracy": round(robust_acc, 4),
                "autoattack_warnings": aa_warnings,
                "max_linf_verified": round(max_linf, 5),
                "x_adv_min": round(float(x_adv.min().item()), 5),
                "x_adv_max": round(float(x_adv.max().item()), 5),
                "nan_count": nan_cnt,
                "aa_elapsed_seconds": aa_sec,
                "total_elapsed_seconds": round(time.perf_counter() - t0, 2),
            }
            out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            print(
                f"[GPU{gpu_id}] DONE {uid} | Clean={pre_diag['clean_accuracy']*100:.2f}% | "
                f"PGD10={pre_diag['pgd10_003_accuracy']*100:.2f}% | APGD25={pre_diag['apgd_ce_25step_accuracy']*100:.2f}% | "
                f"Official APGD-CE={stage_accs.get('apgd-ce', -1)*100:.2f}% | Official AA={robust_acc*100:.2f}% "
                f"| Time={payload['total_elapsed_seconds']/60:.1f}m"
            )
            del wrapped, base_model, x_adv
        except Exception as e:
            import traceback

            traceback.print_exc()
            out_p.write_text(json.dumps({"unit_id": uid, "status": "error", "error": str(e)}, indent=2), encoding="utf-8")
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # Optional ~15-min within-seed stochasticity diagnostic on GPU 0 (in preset p1a):
    # If ConvNeXt PGD-AT Seed 0 used an attached Job-2 checkpoint, test ONE fresh deterministic
    # num_workers=0 Seed-0 retrain with Clean/FGSM/PGD-10/APGD-CE(25)/Official-APGD-CE(100)!
    diag_uid = "rev2_p1_diag_retrain_convnext_tiny_pgd_at_seed0"
    diag_out = res_dir / f"{diag_uid}.json"
    if (
        run_seed0_retrain_diag
        and gpu_id == 0
        and not diag_out.is_file()
        and (res_dir / "rev2_p1_official_aa_convnext_tiny_pgd_at_seed0.json").is_file()
        and "best_convnext_tiny_intel_seed0.pth" in found
        and (time.perf_counter() - job_t0) < (budget_sec - 2400.0)
    ):
        main_s0 = json.loads((res_dir / "rev2_p1_official_aa_convnext_tiny_pgd_at_seed0.json").read_text(encoding="utf-8"))
        if main_s0.get("checkpoint_provenance", {}).get("source_type") == "attached_defended_checkpoint":
            print(f"\n[GPU0] >>> RUNNING OPTIONAL 15-MIN WITHIN-SEED DIAGNOSTIC: {diag_uid} <<<")
            t_d0 = time.perf_counter()
            try:
                tr_idx, va_idx = stratified_split(base_tr.targets, 0.15, seed=0)
                train_ds = TransformSubset(base_tr, tr_idx, tr_tf, base_tr.targets)
                val_ds = TransformSubset(base_tr, va_idx, ev_tf_norm, base_tr.targets)
                base_m, ck_meta = train_defended_canonical_fp32(
                    "convnext_tiny",
                    "pgd_at",
                    0,
                    0.0,
                    found["best_convnext_tiny_intel_seed0.pth"],
                    train_ds,
                    val_ds,
                    device,
                    save_ckpt_path=ckpt_dir / "diag_retrain_convnext_tiny_pgd_at_seed0_fp32.pth",
                    dry_run=dry_run,
                )
                wrapped = PixelSpaceNormalizedWrapper(base_m).to(device).float().eval()
                n_diag = 16 if dry_run else 500
                idx = get_stratified_indices(test_ds_01.targets, n_diag, seed=42)
                x_all, y_all = next(iter(DataLoader(Subset(test_ds_01, idx), batch_size=len(idx), shuffle=False)))
                x_all, y_all = x_all.float(), y_all.long()
                inv = verify_pixel_wrapper_parity(wrapped, x_all, device)
                pre = run_pre_aa_diagnostics(wrapped, x_all, y_all, device, seed=0, bs=50, eps=0.03)
                log_f = res_dir / f"{diag_uid}_aa.log"
                adv_apgd = AutoAttack(
                    wrapped,
                    norm="Linf",
                    eps=0.03,
                    version="custom",
                    attacks_to_run=["apgd-ce"],
                    device=device,
                    verbose=True,
                    log_path=str(log_f),
                )
                adv_apgd.seed = 42
                if dry_run:
                    adv_apgd.apgd.n_iter = 5
                x_adv = adv_apgd.run_standard_evaluation(x_all, y_all, bs=50)
                st_accs, warns = parse_aa_log(log_f)
                preds = []
                with torch.no_grad():
                    for st in range(0, len(x_adv), 64):
                        preds.append(wrapped(x_adv[st : st + 64].to(device)).argmax(dim=1).cpu())
                apgd100_acc = float((torch.cat(preds, dim=0) == y_all).float().mean().item())
                diag_payload = {
                    "unit_id": diag_uid,
                    "status": "ok",
                    "purpose": "Within-seed training stochasticity check vs attached Job-2 Seed-0 checkpoint",
                    "checkpoint_provenance": ck_meta,
                    "audit_invariants": inv,
                    "pre_aa_diagnostics": pre,
                    "official_apgd_ce_100step_accuracy": round(apgd100_acc, 4),
                    "stage_accuracies": st_accs,
                    "warnings": warns,
                    "elapsed_seconds": round(time.perf_counter() - t_d0, 2),
                }
                diag_out.write_text(json.dumps(diag_payload, indent=2), encoding="utf-8")
                print(
                    f"[GPU0] DONE {diag_uid} | Clean={pre['clean_accuracy']*100:.2f}% | "
                    f"FGSM={pre['fgsm_003_accuracy']*100:.2f}% | PGD10={pre['pgd10_003_accuracy']*100:.2f}% | "
                    f"Official APGD-CE(100)={apgd100_acc*100:.2f}% ({diag_payload['elapsed_seconds']/60:.1f}m)"
                )
            except Exception as e:
                import traceback

                traceback.print_exc()
                diag_out.write_text(json.dumps({"unit_id": diag_uid, "status": "error", "error": str(e)}, indent=2), encoding="utf-8")
            finally:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()


def build_summary(res_dir: Path, env_meta: Dict[str, Any], wall_min: float, duplicates: Dict[str, List[str]]) -> Dict[str, Any]:
    rows: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    all_files = sorted(f.name for f in res_dir.glob("rev2_p1_official_aa_*.json"))
    for fn in all_files:
        d = json.loads((res_dir / fn).read_text(encoding="utf-8"))
        if d.get("status") != "ok":
            continue
        rows.setdefault(d["model"], {}).setdefault(d["defense"], []).append(d)

    agg: Dict[str, Any] = {}
    for m, defs in sorted(rows.items()):
        agg[m] = {}
        for df, runs in sorted(defs.items()):
            runs = sorted(runs, key=lambda r: r["seed"])
            def _ms(vals: List[float]) -> Dict[str, float]:
                a = np.asarray(vals, dtype=np.float64)
                return {"mean": round(float(a.mean()), 4), "std": round(float(a.std(ddof=0)), 4)}
            agg[m][df] = {
                "num_seeds": len(runs),
                "seeds": [r["seed"] for r in runs],
                "per_seed": [
                    {
                        "seed": r["seed"],
                        "source_type": r["checkpoint_provenance"]["source_type"],
                        "clean": r["pre_aa_diagnostics"]["clean_accuracy"],
                        "fgsm_003": r["pre_aa_diagnostics"]["fgsm_003_accuracy"],
                        "pgd10_003": r["pre_aa_diagnostics"]["pgd10_003_accuracy"],
                        "fgsm_minus_pgd10": r["pre_aa_diagnostics"]["fgsm_minus_pgd10_gap"],
                        "apgd_ce_25": r["pre_aa_diagnostics"]["apgd_ce_25step_accuracy"],
                        "official_apgd_ce": r["stage_accuracies"].get("apgd-ce"),
                        "official_apgd_t": r["stage_accuracies"].get("apgd-t"),
                        "official_fab_t": r["stage_accuracies"].get("fab-t"),
                        "official_aa": r["official_autoattack_accuracy"],
                        "warnings": r["autoattack_warnings"],
                    }
                    for r in runs
                ],
                "clean_accuracy": _ms([r["pre_aa_diagnostics"]["clean_accuracy"] for r in runs]),
                "fgsm_003_accuracy": _ms([r["pre_aa_diagnostics"]["fgsm_003_accuracy"] for r in runs]),
                "pgd10_003_accuracy": _ms([r["pre_aa_diagnostics"]["pgd10_003_accuracy"] for r in runs]),
                "apgd_ce_25step_accuracy": _ms([r["pre_aa_diagnostics"]["apgd_ce_25step_accuracy"] for r in runs]),
                "official_autoattack_accuracy": _ms([r["official_autoattack_accuracy"] for r in runs]),
            }
    return {
        "job_id": JOB_ID,
        "environment": env_meta,
        "total_wall_minutes": wall_min,
        "completed_unit_files": all_files,
        "duplicate_checkpoints_seen": duplicates,
        "aggregated": agg,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Revision-2 Priority 1: Audited 3-Seed Official AutoAttack")
    p.add_argument("--preset", type=str, default="p1a", choices=["p1a", "p1b", "all"])
    p.add_argument("--units", type=str, default=None, help="Optional comma-separated model:defense:seed list overriding --preset")
    p.add_argument("--data_dir", type=str, default=None)
    p.add_argument("--out_root", type=str, default=None)
    p.add_argument("--budget_minutes", type=float, default=460.0)
    p.add_argument("--retrain_seed0", action="store_true", help="Ignore attached Seed-0 defended checkpoints and retrain from S1 clean")
    p.add_argument("--no_seed0_diag", action="store_true", help="Disable optional 15-min within-seed retrain diagnostic in p1a")
    p.add_argument("--dry_run", action="store_true")
    args = p.parse_args()

    job_t0 = time.perf_counter()
    env_meta = print_system_header(args.preset, args.budget_minutes)
    root, res_dir, ckpt_dir = get_dirs(args.out_root)
    found, duplicates = discover_files(res_dir, ckpt_dir)
    train_dir, test_dir = find_intel_dirs(args.data_dir)

    if args.units:
        raw_specs = []
        for tok in args.units.split(","):
            m, df, s_str = tok.strip().split(":")
            raw_specs.append((m, df, int(s_str)))
    else:
        raw_specs = PRESET_UNITS[args.preset]

    n_img = 16 if args.dry_run else 500
    queue: List[Dict[str, Any]] = []
    for m, df, s in raw_specs:
        queue.append({
            "unit_id": f"rev2_p1_official_aa_{m}_{df}_seed{s}",
            "model": m,
            "defense": df,
            "beta": 0.0 if df == "pgd_at" else 0.2,
            "seed": s,
            "n_img": n_img,
        })

    pending = [u for u in queue if not (res_dir / f"{u['unit_id']}.json").is_file()]
    n_gpus = min(2, torch.cuda.device_count()) if torch.cuda.is_available() else 0
    est_per_unit_h = [3.6 if u["model"] == "convnext_tiny" else 0.7 for u in pending]
    est_wall_h = sum(est_per_unit_h) / max(1, n_gpus)
    print(f"[PLAN] Pending units: {len(pending)}/{len(queue)} | GPUs: {n_gpus}")
    print(f"[ESTIMATE] Projected wall time: ~{est_wall_h:.1f} h (time-box guard: {args.budget_minutes/60:.1f} h)")
    if est_wall_h > (args.budget_minutes / 60.0):
        print("[ESTIMATE][WARN] Projected wall time exceeds time-box guard; script will stop cleanly between units and remain 100% resumable.")

    budget_sec = args.budget_minutes * 60.0
    run_diag = (args.preset == "p1a") and (not args.no_seed0_diag)

    if n_gpus == 2 and len(pending) > 1:
        mp.set_start_method("spawn", force=True)
        p0 = mp.Process(
            target=worker_loop,
            args=(0, pending[0::2], found, train_dir, test_dir, res_dir, ckpt_dir, budget_sec, job_t0, args.retrain_seed0, run_diag, args.dry_run),
        )
        p1 = mp.Process(
            target=worker_loop,
            args=(1, pending[1::2], found, train_dir, test_dir, res_dir, ckpt_dir, budget_sec, job_t0, args.retrain_seed0, False, args.dry_run),
        )
        p0.start()
        p1.start()
        p0.join()
        p1.join()
    else:
        worker_loop(0, pending, found, train_dir, test_dir, res_dir, ckpt_dir, budget_sec, job_t0, args.retrain_seed0, run_diag, args.dry_run)

    wall_min = round((time.perf_counter() - job_t0) / 60.0, 2)
    summary = build_summary(res_dir, env_meta, wall_min, duplicates)
    (res_dir / f"rev2_p1_summary_{args.preset}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    zip_stem = f"rev2_{args.preset}_results"
    zip_out = shutil.make_archive(str(root / zip_stem), "zip", str(res_dir))
    print(f"\n[COMPLETE] {JOB_ID} ({args.preset}) finished in {wall_min:.1f} min -> {zip_out}")
    print(f"           Completed units in archive: {len(summary['completed_unit_files'])}")
    for cp in sorted(ckpt_dir.glob("*.pth")):
        print(f"  [FP32 CKPT SAVED OUTSIDE ZIP] {cp.name} ({cp.stat().st_size/(1024**2):.1f} MB)")


if __name__ == "__main__":
    main()
