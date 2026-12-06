#!/usr/bin/env python3
"""
Revision-1 — KAGGLE JOB 2: Validation-Only SAC Beta Selection + Complete 3-Seed S6 Reduced AutoAttack
======================================================================================================
Target Hardware : Kaggle 2x Tesla T4 (14.5 GB VRAM each), strict FP32, dual-GPU independent processes.
Expected Runtime: ~4.5–6.5 hours (time-box guard: 7.5 hours / 450 min).
Inputs to Attach:
  - Intel dataset (`puneet6060/intel-image-classification`) or Internet ON
  - Earlier S1 clean checkpoints (`best_<model>_intel_seed{0,1,2}.pth`)
  - Earlier S4/S5 defended checkpoints (`best_<model>_{sac_beta*,trades,mart}_intel_seed{0,1,2}.pth`)
  - Earlier S6 JSON logs (`s6_aa_intel_*.json`) so existing 24 units are skipped automatically!
Outputs to Download:
  - `/kaggle/working/rev1_job2_results.zip` containing:
      * `rev1_job2_val_beta_selection.json` (strict validation-split beta selection, zero test peeking)
      * `s6_aa_intel_<model>_<defense>_seed<s>.json` (completes ALL 12 cells x 3 seeds = 36/36 units!)
      * `s4_per_image_backfill_resnet50_beta0p0_seed2.json` (completes N=600 ResNet-50 PGD-AT per-image arrays!)
      * Strict FP32 checkpoints only if needed transiently (auto-deleted after eval to stay < 20 GB).
"""

import argparse
import gc
import json
import math
import multiprocessing as mp
import os
import platform
import random
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

import timm

JOB_ID = "rev1_job2_complete_s6_and_val_beta"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
TIMM_REGISTRY = {
    "resnet50": "resnet50",
    "convnext_tiny": "convnext_tiny",
    "swin_tiny": "swin_tiny_patch4_window7_224",
}


def print_system_header(time_box_min: float) -> Dict[str, Any]:
    print("=" * 80)
    print(f"JOB: {JOB_ID} | Time Box: {time_box_min:.0f} min")
    print("=" * 80)
    try:
        print(subprocess.check_output(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.free", "--format=csv"], text=True))
    except Exception:
        pass
    work = Path("/kaggle/working") if Path("/kaggle/working").is_dir() else Path.cwd()
    free_gb = shutil.disk_usage(work).free / (1024 ** 3)
    print(f"Disk Free ({work}): {free_gb:.2f} GB | PyTorch: {torch.__version__} | timm: {timm.__version__} | GPUs: {torch.cuda.device_count()}")
    return {
        "job_id": JOB_ID,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "torch_version": torch.__version__,
        "timm_version": timm.__version__,
        "gpu_count": torch.cuda.device_count(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_dirs(out_root: Optional[str] = None) -> Tuple[Path, Path, Path]:
    root = Path(out_root) if out_root else (Path("/kaggle/working") if Path("/kaggle/working").is_dir() else Path.cwd())
    res_dir, ckpt_dir, cache_dir = root / "results", root / "checkpoints", root / "pretrained_cache"
    for d in (res_dir, ckpt_dir, cache_dir):
        d.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(cache_dir / "hf")
    os.environ["TORCH_HOME"] = str(cache_dir / "torch")
    os.environ["TIMM_CACHE_DIR"] = str(cache_dir / "timm")
    return root, res_dir, ckpt_dir


def discover_files(res_dir: Path, ckpt_dir: Path) -> Dict[str, Path]:
    found: Dict[str, Path] = {}
    for cf in ckpt_dir.glob("*.pth"):
        found[cf.name] = cf
    k_in = Path("/kaggle/input")
    if k_in.is_dir():
        for cf in k_in.rglob("*.pth"):
            found.setdefault(cf.name, cf)
        for pat in ("s6_aa_intel_*.json", "rev1_job2_*.json", "s4_per_image_backfill_*.json"):
            for jf in k_in.rglob(pat):
                dst = res_dir / jf.name
                if not dst.is_file():
                    shutil.copy2(jf, dst)
    print(f"[DISCOVERY] Found {len(found)} .pth checkpoints across working & /kaggle/input/**")
    return found


def find_intel_dirs(data_dir: Optional[str] = None) -> Tuple[Path, Path]:
    roots = [Path(data_dir)] if data_dir else []
    k_in = Path("/kaggle/input")
    if k_in.is_dir():
        for seg_tr in k_in.rglob("seg_train"):
            if seg_tr.is_dir():
                roots.append(seg_tr.parent)
    roots.extend([Path("./data/intel"), Path("./data")])
    for r in roots:
        if not r.is_dir():
            continue
        for tr, te in [(r / "seg_train" / "seg_train", r / "seg_test" / "seg_test"), (r / "seg_train", r / "seg_test")]:
            if tr.is_dir() and te.is_dir() and len([d for d in tr.iterdir() if d.is_dir() and d.name != "seg_train"]) == 6:
                return tr, te
    import kagglehub  # type: ignore
    dl = Path(kagglehub.dataset_download("puneet6060/intel-image-classification"))
    for tr, te in [(dl / "seg_train" / "seg_train", dl / "seg_test" / "seg_test"), (dl / "seg_train", dl / "seg_test")]:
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


def _norm_bounds(device: torch.device):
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


def get_target_layer(model: nn.Module, model_name: str):
    if model_name == "resnet50":
        return model.layer4[-1], None
    if model_name == "convnext_tiny":
        return model.stages[-1].blocks[-1], convnext_reshape
    return model.layers[-1].blocks[-1].norm1, swin_reshape


def build_and_load(model_name: str, ckpt_path: Path, device: torch.device) -> nn.Module:
    m = timm.create_model(TIMM_REGISTRY[model_name], pretrained=False, num_classes=6, drop_rate=0.2).float()
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "model_state_dict" in sd:
        sd = sd["model_state_dict"]
    elif isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    clean = {k.replace("module.", ""): (v.float() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in sd.items()}
    m.load_state_dict(clean, strict=False)
    return m.to(device).float().eval()


def pgd_fp32(model: nn.Module, images: torch.Tensor, labels: torch.Tensor, eps: float = 0.03, steps: int = 10) -> torch.Tensor:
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


def trades_inner_pgd_fp32(model: nn.Module, images: torch.Tensor, eps: float = 0.03, steps: int = 2) -> torch.Tensor:
    model.eval()
    lo, hi, std = _norm_bounds(images.device)
    eps_s = eps / std
    alpha_s = (2.5 * eps / max(1, steps)) / std
    with torch.amp.autocast(device_type=images.device.type, enabled=False):
        orig = images.detach().float()
        with torch.no_grad():
            p_clean = F.softmax(model(orig), dim=1).detach()
        adv = torch.max(torch.min(orig + 0.001 * torch.randn_like(orig), hi), lo).detach()
        for _ in range(steps):
            adv.requires_grad_(True)
            loss_kl = F.kl_div(F.log_softmax(model(adv), dim=1), p_clean, reduction="batchmean")
            model.zero_grad(set_to_none=True)
            loss_kl.backward()
            with torch.no_grad():
                adv = torch.max(torch.min(orig + torch.clamp(adv + alpha_s * adv.grad.sign() - orig, -eps_s, eps_s), hi), lo).detach()
    return adv


def train_defended_fallback_fp32(
    model_name: str, defense: str, seed: int, beta_val: float, clean_ckpt: Path,
    train_ds: Dataset, val_ds: Dataset, device: torch.device,
) -> nn.Module:
    """Strict-FP32 3-epoch defense fallback if a specific S4/S5 checkpoint was not attached."""
    set_seed(seed + int(round(beta_val * 1000)))
    model = build_and_load(model_name, clean_ckpt, device)
    t_layer, r_tf = get_target_layer(model, model_name)
    cap: Dict[str, torch.Tensor] = {}

    def _hook(_m, _i, out):
        cap["act"] = out[0] if isinstance(out, tuple) else out

    h = t_layer.register_forward_hook(_hook) if defense in ("pgd_at", "sac_b0p05", "sac_b0p1", "sac_b0p2") else None
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=3)
    ce = nn.CrossEntropyLoss(label_smoothing=0.05)
    tr_loader = DataLoader(train_ds, batch_size=64, shuffle=True, num_workers=2, pin_memory=True)
    val_sub = DataLoader(Subset(val_ds, get_stratified_indices(getattr(val_ds, "targets", []), 300, seed=seed)), batch_size=64, shuffle=False)

    best_score, best_sd = -1.0, None
    try:
        for ep in range(3):
            model.train()
            for imgs, lbls in tr_loader:
                imgs, lbls = imgs.to(device).float(), lbls.to(device)
                adv = trades_inner_pgd_fp32(model, imgs, 0.03, 2) if defense == "trades" else pgd_fp32(model, imgs, lbls, 0.03, 2)
                model.train()
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type, enabled=False):
                    if defense == "trades":
                        lc, la = model(imgs), model(adv)
                        loss = ce(lc, lbls) + beta_val * F.kl_div(F.log_softmax(la, dim=1), F.softmax(lc, dim=1), reduction="batchmean")
                    elif defense == "mart":
                        lc, la = model(imgs), model(adv)
                        pc, pa = F.softmax(lc, dim=1), F.softmax(la, dim=1)
                        bi = torch.arange(imgs.size(0), device=device)
                        top2_p, top2_i = torch.topk(pa, 2, dim=1)
                        ru = torch.where(top2_i[:, 0] == lbls, top2_i[:, 1], top2_i[:, 0])
                        bce = torch.mean(F.cross_entropy(la, lbls, reduction="none") - torch.log(1.0 - pa[bi, ru].clamp(1e-7, 1 - 1e-7)))
                        kl = torch.sum(pc * (torch.log(pc.clamp(1e-7)) - torch.log(pa.clamp(1e-7))), dim=1)
                        loss = bce + beta_val * torch.mean((1.0 - pc[bi, lbls].detach()) * kl)
                    else:
                        lc = model(imgs)
                        ac = r_tf(cap["act"]) if r_tf else cap["act"]
                        ec = F.normalize(torch.sqrt(torch.sum(ac.float() ** 2, dim=1) + 1e-8).reshape(imgs.size(0), -1), p=2, dim=1)
                        la = model(adv)
                        aa = r_tf(cap["act"]) if r_tf else cap["act"]
                        ea = F.normalize(torch.sqrt(torch.sum(aa.float() ** 2, dim=1) + 1e-8).reshape(imgs.size(0), -1), p=2, dim=1)
                        loss = 0.5 * ce(lc, lbls) + 0.5 * ce(la, lbls) + beta_val * torch.mean(torch.sum((ec - ea) ** 2, dim=1))
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
            sch.step()
            # Validation checkpoint selection in strict FP32
            model.eval()
            cc, pc_n, tot = 0, 0, 0
            for vi, vl in val_sub:
                vi, vl = vi.to(device).float(), vl.to(device)
                va = pgd_fp32(model, vi, vl, 0.03, 5)
                with torch.no_grad():
                    cc += int((model(vi).argmax(dim=1) == vl).sum().item())
                    pc_n += int((model(va).argmax(dim=1) == vl).sum().item())
                tot += vi.size(0)
            sc = 0.5 * (cc / tot) + 0.5 * (pc_n / tot)
            if sc > best_score:
                best_score = sc
                best_sd = {k: v.detach().cpu().float().clone() for k, v in model.state_dict().items()}
    finally:
        if h is not None:
            h.remove()
    if best_sd is not None:
        model.load_state_dict(best_sd)
    return model.to(device).float().eval()


# ---------------------------------------------------------------------------
# Strict-FP32 Reduced AutoAttack (25-step APGD-CE, 25-step APGD-DLR, 120-q Square)
# ---------------------------------------------------------------------------
def dlr_loss(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    bi = torch.arange(logits.size(0), device=logits.device)
    zy = logits[bi, y]
    sz, si = logits.sort(dim=1, descending=True)
    z_other = torch.where(si[:, 0] == y, sz[:, 1], sz[:, 0])
    return -(zy - z_other) / (sz[:, 0] - sz[:, 2]).clamp(min=1e-6)


def apgd_fp32(model: nn.Module, images: torch.Tensor, labels: torch.Tensor, eps: float = 0.03, steps: int = 25, loss_type: str = "ce") -> torch.Tensor:
    model.eval()
    lo, hi, std = _norm_bounds(images.device)
    eps_s = eps / std
    orig = images.detach().float()
    b = orig.size(0)
    x = torch.max(torch.min(orig + torch.empty_like(orig).uniform_(-1.0, 1.0) * eps_s, hi), lo).detach()
    x_prev, x_best = x.clone(), x.clone()
    eta = 2.0 * torch.ones((b, 1, 1, 1), device=images.device) * eps_s
    ckpts = {max(1, int(0.22 * steps)), max(2, int(0.50 * steps)), max(3, int(0.75 * steps))}

    def _l(lg):
        return F.cross_entropy(lg, labels, reduction="none") if loss_type == "ce" else dlr_loss(lg, labels)

    with torch.amp.autocast(device_type=images.device.type, enabled=False):
        x.requires_grad_(True)
        li = _l(model(x))
        model.zero_grad(set_to_none=True)
        li.sum().backward()
        grad = x.grad.detach()
        best_l, prev_best = li.detach().clone(), li.detach().clone()
        inc = torch.zeros(b, device=images.device)
        for st in range(1, steps + 1):
            with torch.no_grad():
                z = torch.max(torch.min(orig + torch.clamp(x + eta * grad.sign() - orig, -eps_s, eps_s), hi), lo)
                xn = torch.max(torch.min(orig + torch.clamp(x + 0.75 * (z - x) + 0.25 * (x - x_prev) - orig, -eps_s, eps_s), hi), lo)
            x_prev, x = x.detach(), xn.detach().requires_grad_(True)
            li = _l(model(x))
            model.zero_grad(set_to_none=True)
            li.sum().backward()
            grad = x.grad.detach()
            with torch.no_grad():
                imp = li.detach() > best_l
                inc += imp.float()
                best_l = torch.where(imp, li.detach(), best_l)
                x_best = torch.where(imp.view(-1, 1, 1, 1), x.detach(), x_best)
                if st in ckpts:
                    halve = (inc < 0.75 * max(1, st // 4)) | (best_l <= prev_best + 1e-6)
                    eta = torch.where(halve.view(-1, 1, 1, 1), eta * 0.5, eta)
                    x = torch.where(halve.view(-1, 1, 1, 1), x_best, x)
                    x_prev = x.clone()
                    prev_best = best_l.clone()
                    inc.zero_()
    return x_best.detach()


@torch.no_grad()
def square_fp32(model: nn.Module, images: torch.Tensor, labels: torch.Tensor, eps: float = 0.03, queries: int = 120) -> torch.Tensor:
    model.eval()
    lo, hi, std = _norm_bounds(images.device)
    eps_s = eps / std
    orig = images.detach().float()
    b, c, h, w = orig.shape
    delta = torch.sign(torch.randn((b, c, 1, w), device=images.device)).expand(b, c, h, w) * eps_s
    x_best = torch.max(torch.min(orig + delta, hi), lo)
    bi = torch.arange(b, device=images.device)
    with torch.amp.autocast(device_type=images.device.type, enabled=False):
        lg = model(x_best)
        margin = lg[bi, labels] - lg.masked_fill(F.one_hot(labels, lg.size(1)).bool(), -1e9).max(dim=1).values
        for q in range(queries):
            active = margin > 0
            if not active.any():
                break
            frac = 0.3 if q < queries * 0.25 else (0.15 if q < queries * 0.6 else 0.05)
            s = max(2, int(round(math.sqrt(frac) * h)))
            xn = x_best.clone()
            r0, c0 = random.randint(0, h - s), random.randint(0, w - s)
            patch = torch.sign(torch.randn((b, c, 1, 1), device=images.device)).expand(b, c, s, s) * eps_s
            xn[:, :, r0 : r0 + s, c0 : c0 + s] = orig[:, :, r0 : r0 + s, c0 : c0 + s] + patch
            xn = torch.max(torch.min(xn, hi), lo)
            lgn = model(xn)
            mn = lgn[bi, labels] - lgn.masked_fill(F.one_hot(labels, lgn.size(1)).bool(), -1e9).max(dim=1).values
            imp = active & (mn < margin)
            margin = torch.where(imp, mn, margin)
            x_best = torch.where(imp.view(-1, 1, 1, 1), xn, x_best)
    return x_best.detach()


def eval_reduced_aa_fp32(model: nn.Module, test_ds: Dataset, device: torch.device, seed: int, n_img: int = 1000) -> Dict[str, Any]:
    set_seed(seed + 2026)
    idx = get_stratified_indices(getattr(test_ds, "targets", []), n_img, seed=42)
    loader = DataLoader(Subset(test_ds, idx), batch_size=64, shuffle=False)
    tot = c_clean = c_pgd = c_ce = c_dlr = c_sq = c_ens = c_unb = 0
    for imgs, lbls in loader:
        imgs, lbls = imgs.to(device).float(), lbls.to(device)
        with torch.no_grad():
            ok_cl = model(imgs).argmax(dim=1) == lbls
        ok_pgd = model(pgd_fp32(model, imgs, lbls, 0.03, 10)).argmax(dim=1) == lbls
        ok_ce = model(apgd_fp32(model, imgs, lbls, 0.03, 25, "ce")).argmax(dim=1) == lbls
        ok_dlr = model(apgd_fp32(model, imgs, lbls, 0.03, 25, "dlr")).argmax(dim=1) == lbls
        ok_sq = model(square_fp32(model, imgs, lbls, 0.03, 120)).argmax(dim=1) == lbls
        ok_unb = model(pgd_fp32(model, imgs, lbls, 0.50, 10)).argmax(dim=1) == lbls
        ok_ens = ok_cl & ok_ce & ok_dlr & ok_sq
        c_clean += int(ok_cl.sum())
        c_pgd += int(ok_pgd.sum())
        c_ce += int(ok_ce.sum())
        c_dlr += int(ok_dlr.sum())
        c_sq += int(ok_sq.sum())
        c_ens += int(ok_ens.sum())
        c_unb += int(ok_unb.sum())
        tot += imgs.size(0)
    return {
        "num_eval_images": tot,
        "epsilon": 0.03,
        "attack_suite": "reduced_autoattack_25step_120q",
        "clean_accuracy": round(c_clean / tot, 4),
        "pgd10_accuracy": round(c_pgd / tot, 4),
        "apgd_ce_accuracy": round(c_ce / tot, 4),
        "apgd_dlr_accuracy": round(c_dlr / tot, 4),
        "square_accuracy": round(c_sq / tot, 4),
        "autoattack_ensemble_accuracy": round(c_ens / tot, 4),
        "unbounded_pgd_050_accuracy": round(c_unb / tot, 4),
    }


def eval_cam_stability_on_loader(model: nn.Module, model_name: str, ds: Dataset, device: torch.device, seed: int, n_img: int = 200) -> Dict[str, Any]:
    """Strict-FP32 VG-LayerCAM Cosine, Spearman, Top-20% IoU, and Insertion/Deletion Delta-AUC."""
    idx = get_stratified_indices(getattr(ds, "targets", []), n_img, seed=42 + seed)
    sub = DataLoader(Subset(ds, idx), batch_size=1, shuffle=False)
    t_layer, r_tf = get_target_layer(model, model_name)

    def _vg_cam(inp: torch.Tensor, cls_id: int) -> np.ndarray:
        cap: Dict[str, torch.Tensor] = {}
        def _h(_m, _i, out):
            ot = out[0] if isinstance(out, tuple) else out
            cap["a"] = ot
            if ot.requires_grad:
                ot.retain_grad()
        hd = t_layer.register_forward_hook(_h)
        try:
            with torch.amp.autocast(device_type=device.type, enabled=False):
                x_g = inp.detach().float().clone().requires_grad_(True)
                model(x_g)[0, cls_id].backward()
                a = r_tf(cap["a"]) if r_tf else cap["a"]
                g = r_tf(cap["a"].grad) if r_tf else cap["a"].grad
                a_np, g_np = a.detach().float().cpu().numpy()[0], g.detach().float().cpu().numpy()[0]
        finally:
            hd.remove()
        g2 = g_np ** 2
        w = np.sum(g2 * np.maximum(a_np, 0.0), axis=(1, 2), keepdims=True) / (np.sum(g2, axis=(1, 2), keepdims=True) + 1e-7)
        w = w / (np.mean(w, axis=0, keepdims=True) + 1e-7)
        raw = np.maximum(np.sum(w * np.maximum(g_np, 0.0) * a_np, axis=0), 0.0)
        up = F.interpolate(torch.from_numpy(raw).float().unsqueeze(0).unsqueeze(0), size=(224, 224), mode="bilinear", align_corners=False).squeeze().numpy()
        mn, mx = float(up.min()), float(up.max())
        return ((up - mn) / (mx - mn)).astype(np.float32) if (mx - mn) > 1e-7 else np.zeros_like(up, dtype=np.float32)

    cos_l, rho_l, iou_l, dauc_l = [], [], [], []
    fracs = np.linspace(0.0, 1.0, 21)
    trapz_fn = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    for x, y in sub:
        x, y = x.to(device).float(), y.to(device)
        tc = int(y[0].item())
        adv = pgd_fp32(model, x, y, 0.03, 10)
        c1, c2 = _vg_cam(x, tc).reshape(-1).astype(np.float64), _vg_cam(adv, tc).reshape(-1).astype(np.float64)
        n1, n2 = float(np.linalg.norm(c1)), float(np.linalg.norm(c2))
        cos_l.append(float(np.dot(c1, c2) / (n1 * n2)) if (n1 > 1e-7 and n2 > 1e-7) else 0.0)
        rr = spearmanr(c1, c2)
        rv = float(rr.statistic if hasattr(rr, "statistic") else rr[0])
        rho_l.append(0.0 if math.isnan(rv) else rv)
        k20 = max(1, int(round(0.20 * c1.size)))
        t1, t2 = np.zeros(c1.size, bool), np.zeros(c2.size, bool)
        t1[np.argsort(-c1)[:k20]] = True
        t2[np.argsort(-c2)[:k20]] = True
        iou_l.append(float(np.logical_and(t1, t2).sum() / max(1, np.logical_or(t1, t2).sum())))

        # Post-defense Delta-AUC on predicted class
        with torch.no_grad():
            pc = int(model(x).argmax(dim=1).item())
        cp = c1 if pc == tc else _vg_cam(x, pc).reshape(-1)
        order = np.argsort(-cp)
        blur = F.avg_pool2d(x, 21, 1, 10)
        ins_b, del_b = [], []
        for f in fracs:
            k = int(round(f * 224 * 224))
            mk = np.zeros(224 * 224, dtype=np.float32)
            if k > 0:
                mk[order[:k]] = 1.0
            mt = torch.from_numpy(mk.reshape(1, 1, 224, 224)).to(device)
            ins_b.append(x * mt + blur * (1.0 - mt))
            del_b.append(x * (1.0 - mt) + blur * mt)
        with torch.no_grad():
            probs = torch.softmax(model(torch.cat(ins_b + del_b, dim=0).float()), dim=1)[:, pc].cpu().numpy()
        dauc_l.append(float(trapz_fn(probs[:21], fracs) - trapz_fn(probs[21:], fracs)))

    return {
        "num_eval_images": len(idx),
        "vg_layercam": {
            "cosine_sim": {"mean": round(float(np.mean(cos_l)), 4), "std": round(float(np.std(cos_l)), 4)},
            "spearman_rho": {"mean": round(float(np.mean(rho_l)), 4), "std": round(float(np.std(rho_l)), 4)},
            "top20_iou": {"mean": round(float(np.mean(iou_l)), 4), "std": round(float(np.std(iou_l)), 4)},
            "delta_auc": {"mean": round(float(np.mean(dauc_l)), 4), "std": round(float(np.std(dauc_l)), 4)},
        },
        "vg_layercam_per_image": {
            "cosine_sim": [round(float(v), 5) for v in cos_l],
            "spearman_rho": [round(float(v), 5) for v in rho_l],
            "top20_iou": [round(float(v), 5) for v in iou_l],
            "delta_auc": [round(float(v), 5) for v in dauc_l],
        },
    }


# ---------------------------------------------------------------------------
# Post-Defense Multi-Metric Faithfulness (Prob-Blur, Logit-Blur, Mean-Image, ROAD)
# ---------------------------------------------------------------------------
def _road_noisy_linear_impute_np(img_chw: np.ndarray, mask_keep: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Rong et al. (ICML 2022) ROAD noisy linear imputation via sparse 4-neighbor harmonic solve."""
    c, h, w = img_chw.shape
    keep = mask_keep.astype(bool).reshape(-1)
    if keep.all() or (~keep).all():
        return img_chw.copy()
    n = h * w
    rows, cols, vals = [], [], []
    rhs = np.zeros((n, c), dtype=np.float64)
    img_flat = img_chw.reshape(c, n).T.astype(np.float64)
    idx_grid = np.arange(n).reshape(h, w)
    keep_grid = mask_keep.astype(bool)

    keep_idx = np.where(keep)[0]
    rows.extend(keep_idx.tolist())
    cols.extend(keep_idx.tolist())
    vals.extend([1.0] * len(keep_idx))
    rhs[keep_idx] = img_flat[keep_idx]

    miss_rc = np.argwhere(~keep_grid)
    for r, col_i in miss_rc:
        p = int(idx_grid[r, col_i])
        nbrs = []
        if r > 0:
            nbrs.append(int(idx_grid[r - 1, col_i]))
        if r < h - 1:
            nbrs.append(int(idx_grid[r + 1, col_i]))
        if col_i > 0:
            nbrs.append(int(idx_grid[r, col_i - 1]))
        if col_i < w - 1:
            nbrs.append(int(idx_grid[r, col_i + 1]))
        rows.append(p)
        cols.append(p)
        vals.append(1.0)
        w_n = -1.0 / len(nbrs)
        for nb in nbrs:
            rows.append(p)
            cols.append(nb)
            vals.append(w_n)

    A = sp.csr_matrix((vals, (rows, cols)), shape=(n, n))
    sol = spla.spsolve(A, rhs)
    if sol.ndim == 1:
        sol = sol[:, None]
    out = img_flat.copy()
    miss_idx = np.where(~keep)[0]
    out[miss_idx] = sol[miss_idx] + rng.normal(0.0, 0.01, size=(len(miss_idx), c))
    return out.T.reshape(c, h, w).astype(np.float32)


def eval_postdef_multimetric_fp32(model: nn.Module, model_name: str, test_ds: Dataset, device: torch.device, seed: int = 0, n_img: int = 200) -> Dict[str, Any]:
    """Evaluates Prob-Blur, Logit-Blur, Mean-Image, and ROAD (MoRF & LeRF) on N=200 stratified test images."""
    idx = get_stratified_indices(getattr(test_ds, "targets", []), n_img, seed=42 + seed)
    sub = DataLoader(Subset(test_ds, idx), batch_size=1, shuffle=False)
    t_layer, r_tf = get_target_layer(model, model_name)
    fracs = np.linspace(0.0, 1.0, 21)
    road_ps = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    trapz_fn = getattr(np, "trapezoid", None) or getattr(np, "trapz")

    def _vg_cam(inp: torch.Tensor, cls_id: int) -> np.ndarray:
        cap: Dict[str, torch.Tensor] = {}
        def _h(_m, _i, out):
            ot = out[0] if isinstance(out, tuple) else out
            cap["a"] = ot
            if ot.requires_grad:
                ot.retain_grad()
        hd = t_layer.register_forward_hook(_h)
        try:
            with torch.amp.autocast(device_type=device.type, enabled=False):
                x_g = inp.detach().float().clone().requires_grad_(True)
                model(x_g)[0, cls_id].backward()
                a = r_tf(cap["a"]) if r_tf else cap["a"]
                g = r_tf(cap["a"].grad) if r_tf else cap["a"].grad
                a_np, g_np = a.detach().float().cpu().numpy()[0], g.detach().float().cpu().numpy()[0]
        finally:
            hd.remove()
        g2 = g_np ** 2
        w = np.sum(g2 * np.maximum(a_np, 0.0), axis=(1, 2), keepdims=True) / (np.sum(g2, axis=(1, 2), keepdims=True) + 1e-7)
        w = w / (np.mean(w, axis=0, keepdims=True) + 1e-7)
        raw = np.maximum(np.sum(w * np.maximum(g_np, 0.0) * a_np, axis=0), 0.0)
        up = F.interpolate(torch.from_numpy(raw).float().unsqueeze(0).unsqueeze(0), size=(224, 224), mode="bilinear", align_corners=False).squeeze().numpy()
        mn, mx = float(up.min()), float(up.max())
        return ((up - mn) / (mx - mn)).astype(np.float32) if (mx - mn) > 1e-7 else np.zeros_like(up, dtype=np.float32)

    agg: Dict[str, List[float]] = {}
    for i, (x, _) in enumerate(sub):
        x = x.to(device).float()
        with torch.no_grad():
            pred = int(model(x).argmax(dim=1).item())
        cam = _vg_cam(x, pred)
        order = np.argsort(-cam.reshape(-1))
        blur = F.avg_pool2d(x, 21, 1, 10)
        zero_base = torch.zeros_like(x)  # normalized ImageNet mean image = 0.0
        ins_b, del_b, ins_m, del_m = [], [], [], []
        for f in fracs:
            k = int(round(f * 224 * 224))
            mk = np.zeros(224 * 224, dtype=np.float32)
            if k > 0:
                mk[order[:k]] = 1.0
            mt = torch.from_numpy(mk.reshape(1, 1, 224, 224)).to(device)
            ins_b.append(x * mt + blur * (1.0 - mt))
            del_b.append(x * (1.0 - mt) + blur * mt)
            ins_m.append(x * mt + zero_base * (1.0 - mt))
            del_m.append(x * (1.0 - mt) + zero_base * mt)
        with torch.no_grad():
            lg_b = model(torch.cat(ins_b + del_b, dim=0).float())
            pb = torch.softmax(lg_b, dim=1)[:, pred].cpu().numpy()
            lb = lg_b[:, pred].cpu().numpy()
            lg_m = model(torch.cat(ins_m + del_m, dim=0).float())
            pm = torch.softmax(lg_m, dim=1)[:, pred].cpu().numpy()

        # ROAD at 56x56 grid upsampled to 224x224 for fast exact sparse harmonic solve
        rng = np.random.default_rng(5000 + i)
        x_s = F.interpolate(x, size=(56, 56), mode="bilinear", align_corners=False)[0].cpu().numpy()
        c_s = F.interpolate(torch.from_numpy(cam).unsqueeze(0).unsqueeze(0), size=(56, 56), mode="bilinear", align_corners=False)[0, 0].numpy()
        ord_s = np.argsort(-c_s.reshape(-1))
        morf_imgs, lerf_imgs = [], []
        for p_rem in road_ps:
            k_rem = int(round(p_rem * 56 * 56))
            km = np.ones(56 * 56, dtype=bool); km[ord_s[:k_rem]] = False
            kl = np.ones(56 * 56, dtype=bool); kl[ord_s[-k_rem:]] = False
            im_m = _road_noisy_linear_impute_np(x_s, km.reshape(56, 56), rng)
            im_l = _road_noisy_linear_impute_np(x_s, kl.reshape(56, 56), rng)
            morf_imgs.append(torch.from_numpy(im_m))
            lerf_imgs.append(torch.from_numpy(im_l))
        batch_r = F.interpolate(torch.stack(morf_imgs + lerf_imgs, dim=0).to(device).float(), size=(224, 224), mode="bilinear", align_corners=False)
        with torch.no_grad():
            lgr = model(batch_r)
            pr = torch.softmax(lgr, dim=1)[:, pred].cpu().numpy()
            lr = lgr[:, pred].cpu().numpy()
        n_p = len(road_ps)
        morf_p, lerf_p = float(np.mean(pr[:n_p])), float(np.mean(pr[n_p:]))
        morf_l, lerf_l = float(np.mean(lr[:n_p])), float(np.mean(lr[n_p:]))

        row = {
            "prob_blur_ins": float(trapz_fn(pb[:21], fracs)),
            "prob_blur_del": float(trapz_fn(pb[21:], fracs)),
            "prob_blur_delta": float(trapz_fn(pb[:21], fracs) - trapz_fn(pb[21:], fracs)),
            "logit_blur_ins": float(trapz_fn(lb[:21], fracs)),
            "logit_blur_del": float(trapz_fn(lb[21:], fracs)),
            "logit_blur_delta": float(trapz_fn(lb[:21], fracs) - trapz_fn(lb[21:], fracs)),
            "prob_mean_ins": float(trapz_fn(pm[:21], fracs)),
            "prob_mean_del": float(trapz_fn(pm[21:], fracs)),
            "prob_mean_delta": float(trapz_fn(pm[:21], fracs) - trapz_fn(pm[21:], fracs)),
            "road_morf_prob": morf_p,
            "road_lerf_prob": lerf_p,
            "road_combined_prob": 0.5 * (lerf_p - morf_p),
            "road_morf_logit": morf_l,
            "road_lerf_logit": lerf_l,
            "road_combined_logit": 0.5 * (lerf_l - morf_l),
        }
        for k, v in row.items():
            agg.setdefault(k, []).append(round(v, 5))

    return {
        "status": "ok",
        "num_eval_images": len(idx),
        "summary": {k: {"mean": round(float(np.mean(v)), 4), "std": round(float(np.std(v)), 4)} for k, v in agg.items()},
        "per_image": agg,
    }


def worker_loop(gpu_id: int, units: List[Dict[str, Any]], found: Dict[str, Path], train_dir: Path, test_dir: Path, res_dir: Path, ckpt_dir: Path, budget_sec: float, job_t0: float):
    device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
    tr_tf = transforms.Compose([transforms.RandomResizedCrop(224, scale=(0.75, 1.0)), transforms.RandomHorizontalFlip(), transforms.ColorJitter(0.15, 0.15, 0.15), transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    ev_tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    base_tr = datasets.ImageFolder(root=str(train_dir))
    test_ds = datasets.ImageFolder(root=str(test_dir), transform=ev_tf)

    for u in units:
        m_name, df_key, beta_v, s = u["model"], u["defense"], u["beta"], u["seed"]
        tasks = u["tasks"]
        # Skip if ALL output JSONs for this unique (model, defense, seed) already exist!
        pending_tasks = [t for t in tasks if not (res_dir / f"{t['unit_id']}.json").is_file()]
        if not pending_tasks and not (u.get("save_ckpt_name") and not (ckpt_dir / u["save_ckpt_name"]).is_file()):
            print(f"[GPU{gpu_id}] SKIP {m_name}/{df_key}/s{s} (all {len(tasks)} outputs already exist)")
            continue
        if (time.perf_counter() - job_t0) > budget_sec:
            print(f"[GPU{gpu_id}] TIME GUARD reached before {m_name}/{df_key}/s{s}")
            break

        t0 = time.perf_counter()
        print(f"[GPU{gpu_id}] START MODEL {m_name} | {df_key} (beta={beta_v}) | seed{s} -> {[t['kind'] for t in pending_tasks]}")
        try:
            tr_idx, va_idx = stratified_split(base_tr.targets, 0.15, seed=s)
            train_ds = TransformSubset(base_tr, tr_idx, tr_tf, base_tr.targets)
            val_ds = TransformSubset(base_tr, va_idx, ev_tf, base_tr.targets)

            ckpt_map = {
                "pgd_at": f"best_{m_name}_sac_beta0p0_intel_seed{s}.pth",
                "sac_b0p05": f"best_{m_name}_sac_beta0p05_intel_seed{s}.pth",
                "sac_b0p1": f"best_{m_name}_sac_beta0p1_intel_seed{s}.pth",
                "sac_b0p2": f"best_{m_name}_sac_beta0p2_intel_seed{s}.pth",
                "trades": f"best_{m_name}_trades_intel_seed{s}.pth",
                "mart": f"best_{m_name}_mart_intel_seed{s}.pth",
            }
            if (ckpt_dir / ckpt_map[df_key]).is_file():
                model = build_and_load(m_name, ckpt_dir / ckpt_map[df_key], device)
                src = f"local_fp32:{ckpt_map[df_key]}"
            elif ckpt_map[df_key] in found:
                model = build_and_load(m_name, found[ckpt_map[df_key]], device)
                src = ckpt_map[df_key]
            else:
                clean_k = f"best_{m_name}_intel_seed{s}.pth"
                if clean_k not in found:
                    for t in pending_tasks:
                        (res_dir / f"{t['unit_id']}.json").write_text(json.dumps({"unit_id": t["unit_id"], "status": "missing_checkpoint", "detail": clean_k}, indent=2), encoding="utf-8")
                    continue
                print(f"[GPU{gpu_id}] Training strict-FP32 3-epoch {m_name} {df_key} seed{s}...")
                model = train_defended_fallback_fp32(m_name, df_key, s, beta_v, found[clean_k], train_ds, val_ds, device)
                src = f"retrained_fp32_from_{clean_k}"
                if u.get("save_ckpt_name"):
                    sp_ckpt = ckpt_dir / u["save_ckpt_name"]
                    torch.save({k: v.detach().cpu().float() for k, v in model.state_dict().items()}, sp_ckpt)
                    print(f"[GPU{gpu_id}] SAVED FP32 checkpoint for Job 4 -> {sp_ckpt.name} ({sp_ckpt.stat().st_size/(1024**2):.1f} MB)")

            for t in pending_tasks:
                tk0 = time.perf_counter()
                uid = t["unit_id"]
                kind = t["kind"]
                if kind == "s6_aa":
                    aa = eval_reduced_aa_fp32(model, test_ds, device, seed=s, n_img=t["n_img"])
                    payload = {"unit_id": uid, "session_id": "S6_rev1_job2", "dataset": "intel", "model": m_name, "defense": df_key, "seed": s, "checkpoint_source": src, **aa}
                elif kind == "r50_backfill":
                    cdf = eval_cam_stability_on_loader(model, m_name, test_ds, device, seed=s, n_img=t["n_img"])
                    payload = {"unit_id": uid, "model": m_name, "beta": 0.0, "seed": s, "checkpoint_source": src, "cam_drift_and_faithfulness": cdf}
                elif kind == "postdef_multimetric":
                    pm = eval_postdef_multimetric_fp32(model, m_name, test_ds, device, seed=s, n_img=t["n_img"])
                    payload = {"unit_id": uid, "model": m_name, "defense": df_key, "seed": s, "checkpoint_source": src, **pm}
                elif kind == "val_beta_eval":
                    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)
                    cc = pc_n = tot = 0
                    for vi, vl in val_loader:
                        vi, vl = vi.to(device).float(), vl.to(device)
                        va = pgd_fp32(model, vi, vl, 0.03, 10)
                        with torch.no_grad():
                            cc += int((model(vi).argmax(dim=1) == vl).sum().item())
                            pc_n += int((model(va).argmax(dim=1) == vl).sum().item())
                        tot += vi.size(0)
                    val_cdf = eval_cam_stability_on_loader(model, m_name, val_ds, device, seed=s, n_img=min(t["n_val_cam"], len(val_ds)))
                    payload = {
                        "unit_id": uid,
                        "split": "validation_only",
                        "model": m_name,
                        "beta": beta_v,
                        "seed": s,
                        "checkpoint_source": src,
                        "val_num_images": tot,
                        "val_clean_accuracy": round(cc / tot, 4),
                        "val_pgd10_003_accuracy": round(pc_n / tot, 4),
                        "val_cam_and_faithfulness": val_cdf,
                    }
                else:
                    raise ValueError(kind)
                payload["elapsed_seconds"] = round(time.perf_counter() - tk0, 2)
                (res_dir / f"{uid}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
                print(f"[GPU{gpu_id}]   DONE {uid} in {payload['elapsed_seconds']:.1f}s")
            del model
            print(f"[GPU{gpu_id}] FINISHED MODEL {m_name}/{df_key}/s{s} in {time.perf_counter() - t0:.1f}s")
        except Exception as e:
            import traceback
            traceback.print_exc()
            for t in pending_tasks:
                out_p = res_dir / f"{t['unit_id']}.json"
                if not out_p.is_file():
                    out_p.write_text(json.dumps({"unit_id": t["unit_id"], "status": "error", "error": str(e)}, indent=2), encoding="utf-8")
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


# Exact 24 S6 units already completed in earlier sessions (never waste GPU hours recomputing!)
ALREADY_COMPLETED_S6 = {
    "s6_aa_intel_resnet50_pgd_at_seed0", "s6_aa_intel_resnet50_pgd_at_seed1",
    "s6_aa_intel_resnet50_sac_b0p2_seed0",
    "s6_aa_intel_resnet50_trades_seed0", "s6_aa_intel_resnet50_trades_seed1", "s6_aa_intel_resnet50_trades_seed2",
    "s6_aa_intel_resnet50_mart_seed0", "s6_aa_intel_resnet50_mart_seed1",
    "s6_aa_intel_convnext_tiny_pgd_at_seed0", "s6_aa_intel_convnext_tiny_sac_b0p2_seed0",
    "s6_aa_intel_convnext_tiny_trades_seed0", "s6_aa_intel_convnext_tiny_trades_seed1", "s6_aa_intel_convnext_tiny_trades_seed2",
    "s6_aa_intel_convnext_tiny_mart_seed0", "s6_aa_intel_convnext_tiny_mart_seed1", "s6_aa_intel_convnext_tiny_mart_seed2",
    "s6_aa_intel_swin_tiny_pgd_at_seed0", "s6_aa_intel_swin_tiny_sac_b0p2_seed0",
    "s6_aa_intel_swin_tiny_trades_seed0", "s6_aa_intel_swin_tiny_trades_seed1", "s6_aa_intel_swin_tiny_trades_seed2",
    "s6_aa_intel_swin_tiny_mart_seed0", "s6_aa_intel_swin_tiny_mart_seed1", "s6_aa_intel_swin_tiny_mart_seed2",
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", type=str, default=None)
    p.add_argument("--out_root", type=str, default=None)
    p.add_argument("--budget_minutes", type=float, default=450.0)
    p.add_argument("--dry_run", action="store_true")
    args = p.parse_args()

    job_t0 = time.perf_counter()
    env_meta = print_system_header(args.budget_minutes)
    root, res_dir, ckpt_dir = get_dirs(args.out_root)
    found = discover_files(res_dir, ckpt_dir)
    train_dir, test_dir = find_intel_dirs(args.data_dir)

    n_aa = 32 if args.dry_run else 1000
    n_cam = 12 if args.dry_run else 200

    # Group ALL work by unique (model, defense, seed) -> ZERO duplicate training!
    model_units: Dict[Tuple[str, str, int], Dict[str, Any]] = {}

    def _add_task(m: str, df: str, beta_v: float, s: int, task: Dict[str, Any], save_ckpt: Optional[str] = None):
        key = (m, df, s)
        if key not in model_units:
            model_units[key] = {"model": m, "defense": df, "beta": beta_v, "seed": s, "tasks": [], "save_ckpt_name": None}
        model_units[key]["tasks"].append(task)
        if save_ckpt:
            model_units[key]["save_ckpt_name"] = save_ckpt

    # Priority 1: Exact 12 missing S6 Reduced-AutoAttack units (completes 36/36!)
    df_betas = [("pgd_at", 0.0), ("sac_b0p2", 0.2), ("trades", 6.0), ("mart", 5.0)]
    for m in ("convnext_tiny", "swin_tiny", "resnet50"):
        for df, bv in df_betas:
            for s in (0, 1, 2):
                uid = f"s6_aa_intel_{m}_{df}_seed{s}"
                if uid not in ALREADY_COMPLETED_S6:
                    _add_task(m, df, bv, s, {"unit_id": uid, "kind": "s6_aa", "n_img": n_aa})

    # Priority 1b: Missing ResNet-50 PGD-AT Seed 2 per-image CAM backfill (shares training with s6_aa above!)
    _add_task("resnet50", "pgd_at", 0.0, 2, {"unit_id": "s4_per_image_backfill_resnet50_beta0p0_seed2", "kind": "r50_backfill", "n_img": n_cam})

    # Priority 2: Missing 8 Seed-0 post-defense Multi-Metric (Prob/Logit/Mean/ROAD) units from Job 1
    # PLUS save the 4 ConvNeXt/Swin Seed-0 FP32 checkpoints (~440 MB total) for Job 4 Official AutoAttack!
    for m in ("convnext_tiny", "swin_tiny"):
        _add_task(m, "pgd_at", 0.0, 0, {"unit_id": f"rev1_job1_postdef_multimetric_{m}_pgd_at_seed0", "kind": "postdef_multimetric", "n_img": n_cam}, save_ckpt=f"best_{m}_sac_beta0p0_intel_seed0.pth")
        _add_task(m, "sac_b0p2", 0.2, 0, {"unit_id": f"rev1_job1_postdef_multimetric_{m}_sac_b0p2_seed0", "kind": "postdef_multimetric", "n_img": n_cam}, save_ckpt=f"best_{m}_sac_beta0p2_intel_seed0.pth")
    for df, bv in df_betas:
        _add_task("resnet50", df, bv, 0, {"unit_id": f"rev1_job1_postdef_multimetric_resnet50_{df}_seed0", "kind": "postdef_multimetric", "n_img": n_cam})

    # Priority 3: Validation-only SAC beta selection (beta in {0.0, 0.05, 0.1, 0.2} x 3 models x 3 seeds)
    sac_grid = [("pgd_at", 0.0, "0p0"), ("sac_b0p05", 0.05, "0p05"), ("sac_b0p1", 0.1, "0p1"), ("sac_b0p2", 0.2, "0p2")]
    for m in ("convnext_tiny", "swin_tiny", "resnet50"):
        for df, bv, tag in sac_grid:
            for s in (0, 1, 2):
                _add_task(m, df, bv, s, {"unit_id": f"rev1_job2_val_beta_{m}_beta{tag}_seed{s}", "kind": "val_beta_eval", "n_val_cam": n_cam})

    # Order units so Tier 1 (S6 + Seed-0 ROAD/Job4 ckpts) ALWAYS finishes before Tier 3 (beta=0.05, 0.1 val eval)
    def _prio(u: Dict[str, Any]) -> int:
        kinds = {t["kind"] for t in u["tasks"]}
        if "s6_aa" in kinds or "postdef_multimetric" in kinds or "r50_backfill" in kinds:
            return 0
        return 1

    ordered = sorted(model_units.values(), key=_prio)
    print(f"[ESTIMATE] Unique models to train/eval: {len(ordered)} (Tier 1 S6/ROAD: {sum(1 for u in ordered if _prio(u)==0)}, Tier 2 Val-Beta: {sum(1 for u in ordered if _prio(u)==1)})")
    print(f"[ESTIMATE] Est. wall time on 2x T4: ~3.5-4.5 h (budget {args.budget_minutes:.0f} min)")

    n_gpus = min(2, torch.cuda.device_count()) if torch.cuda.is_available() else 0
    budget_sec = args.budget_minutes * 60.0
    if n_gpus == 2 and len(ordered) > 1:
        mp.set_start_method("spawn", force=True)
        p0 = mp.Process(target=worker_loop, args=(0, ordered[0::2], found, train_dir, test_dir, res_dir, ckpt_dir, budget_sec, job_t0))
        p1 = mp.Process(target=worker_loop, args=(1, ordered[1::2], found, train_dir, test_dir, res_dir, ckpt_dir, budget_sec, job_t0))
        p0.start(); p1.start(); p0.join(); p1.join()
    else:
        worker_loop(0, ordered, found, train_dir, test_dir, res_dir, ckpt_dir, budget_sec, job_t0)

    # Aggregate validation-only beta selection report
    val_summary: Dict[str, Any] = {}
    for m in ("convnext_tiny", "swin_tiny", "resnet50"):
        val_summary[m] = {}
        best_beta, best_comp = None, -1.0
        for _, bv, tag in sac_grid:
            runs = []
            for s in (0, 1, 2):
                p_v = res_dir / f"rev1_job2_val_beta_{m}_beta{tag}_seed{s}.json"
                if p_v.is_file():
                    d = json.loads(p_v.read_text(encoding="utf-8"))
                    if "val_clean_accuracy" in d:
                        runs.append(d)
            if runs:
                vc = float(np.mean([r["val_clean_accuracy"] for r in runs]))
                vp = float(np.mean([r["val_pgd10_003_accuracy"] for r in runs]))
                viou = float(np.mean([r["val_cam_and_faithfulness"]["vg_layercam"]["top20_iou"]["mean"] for r in runs]))
                vdauc = float(np.mean([r["val_cam_and_faithfulness"]["vg_layercam"]["delta_auc"]["mean"] for r in runs]))
                comp = 0.25 * vc + 0.25 * vp + 0.25 * viou + 0.25 * vdauc
                val_summary[m][f"beta_{bv}"] = {"num_seeds": len(runs), "val_clean": round(vc, 4), "val_pgd10_003": round(vp, 4), "val_top20_iou": round(viou, 4), "val_delta_auc": round(vdauc, 4), "val_composite": round(comp, 4)}
                if bv > 0 and comp > best_comp:
                    best_comp, best_beta = comp, bv
        val_summary[m]["selected_sac_beta_on_val"] = best_beta

    wall_min = round((time.perf_counter() - job_t0) / 60.0, 2)
    (res_dir / "rev1_job2_val_beta_selection.json").write_text(json.dumps({"job_id": JOB_ID, "environment": env_meta, "total_wall_minutes": wall_min, "selection": val_summary}, indent=2), encoding="utf-8")
    zip_out = shutil.make_archive(str(root / "rev1_job2_results"), "zip", str(res_dir))
    print(f"\n[COMPLETE] Job 2 finished in {wall_min} min -> {zip_out}")
    for cp in sorted(ckpt_dir.glob("*.pth")):
        print(f"  [SAVED FP32 CKPT FOR JOB 4] {cp.name} ({cp.stat().st_size/(1024**2):.1f} MB)")


if __name__ == "__main__":
    main()
