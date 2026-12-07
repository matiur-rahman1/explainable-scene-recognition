#!/usr/bin/env python3
"""
Revision-1 — KAGGLE JOB 3: TRADES & MART Beta Frontier Sweep (Matched Accuracy/Robustness)
==========================================================================================
Target Hardware : Kaggle 2x Tesla T4 (14.5 GB VRAM each), strict FP32, dual-GPU independent processes.
Expected Runtime: ~6.0–7.5 hours (time-box guard: 7.5 hours / 450 min).
Inputs to Attach:
  - Intel dataset (`puneet6060/intel-image-classification`) or Internet ON
  - S1 clean checkpoints (`best_{convnext_tiny,swin_tiny,resnet50}_intel_seed{0,1,2}.pth`)
Outputs to Download:
  - `/kaggle/working/rev1_job3_results.zip` containing `results/rev1_job3_*.json`
    (All transient FP32 checkpoints are deleted immediately after evaluation to stay < 20 GB!)

Grid (equal 3-epoch budget, lr=1e-4, 2-step inner PGD eps=0.03, alpha=0.0375, strict FP32):
  Priority 1 (ConvNeXt-Tiny & Swin-Tiny, 3 seeds each):
    - TRADES beta in {1.0, 2.0, 6.0}
    - MART   beta in {2.0, 5.0}
  Priority 2 (ResNet-50, only if time remains in the 7.5 h budget):
    - TRADES beta in {1.0, 2.0}, MART beta = 2.0
Metrics per unit (strict FP32):
  - Full test Clean (N=3,000), PGD-10 (eps=0.01, 0.03, 0.05)
  - Reduced AutoAttack (N=1,000, eps=0.03: 25-step APGD-CE/DLR, 120-q Square)
  - CAM stability (N=200: Cosine, Spearman, Top-20% IoU) + post-defense VG-LayerCAM faithfulness
    (Prob-Blur Delta-AUC, Logit-Blur Delta-AUC, and Mean-Image Delta-AUC).
"""

import argparse
import gc
import json
import math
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
import torch.nn.functional as F
from scipy.stats import spearmanr
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

import timm

JOB_ID = "rev1_job3_trades_mart_frontier"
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
    print(f"Disk Free: {shutil.disk_usage(work).free/(1024**3):.2f} GB | PyTorch: {torch.__version__} | timm: {timm.__version__}")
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
        for jf in k_in.rglob("rev1_job3_*.json"):
            dst = res_dir / jf.name
            if not dst.is_file():
                shutil.copy2(jf, dst)
    print(f"[DISCOVERY] Found {len(found)} checkpoints.")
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
    raise FileNotFoundError("Intel dataset not found.")


class TransformSubset(Dataset):
    def __init__(self, ds: Dataset, indices: Sequence[int], tf, targets: Sequence[int]):
        self.ds, self.indices, self.tf = ds, list(indices), tf
        self.targets = [int(targets[i]) for i in self.indices]

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        img, lbl = self.ds[self.indices[i]]
        return self.tf(img), int(lbl)


def stratified_split(targets: Sequence[int], val_ratio: float = 0.15, seed: int = 0):
    rng = np.random.default_rng(seed)
    arr = np.asarray(targets)
    tr, va = [], []
    for c in np.unique(arr):
        idx = np.where(arr == c)[0]
        rng.shuffle(idx)
        nv = max(1, int(len(idx) * val_ratio))
        va.extend(idx[:nv].tolist())
        tr.extend(idx[nv:].tolist())
    rng.shuffle(tr); rng.shuffle(va)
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
    _l = (lambda lg: F.cross_entropy(lg, labels, reduction="none")) if loss_type == "ce" else (lambda lg: dlr_loss(lg, labels))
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
    x_best = torch.max(torch.min(orig + torch.sign(torch.randn((b, c, 1, w), device=images.device)).expand(b, c, h, w) * eps_s, hi), lo)
    bi = torch.arange(b, device=images.device)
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


def train_and_eval_unit(
    model_name: str, defense: str, beta_val: float, seed: int, clean_ckpt: Path,
    train_ds: Dataset, val_ds: Dataset, test_ds: Dataset, device: torch.device,
    dry_run: bool = False, predef_ckpt: Optional[Path] = None,
) -> Dict[str, Any]:
    set_seed(seed + int(round(beta_val * 1000)) + (100 if defense == "mart" else 0))
    model = timm.create_model(TIMM_REGISTRY[model_name], pretrained=False, num_classes=6, drop_rate=0.2).float()
    max_b = 2 if dry_run else None
    if predef_ckpt is not None and predef_ckpt.is_file():
        print(f"  [REUSE PRE-DEFENDED CKPT] {predef_ckpt.name} (skips 3-epoch retraining!)")
        sd = torch.load(predef_ckpt, map_location="cpu", weights_only=False)
        if isinstance(sd, dict) and "model_state_dict" in sd:
            sd = sd["model_state_dict"]
        elif isinstance(sd, dict) and "state_dict" in sd:
            sd = sd["state_dict"]
        model.load_state_dict({k.replace("module.", ""): (v.float() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in sd.items()}, strict=False)
        model = model.to(device).float().eval()
        ckpt_src = f"reused_defended:{predef_ckpt.name}"
    else:
        sd = torch.load(clean_ckpt, map_location="cpu", weights_only=False)
        if isinstance(sd, dict) and "model_state_dict" in sd:
            sd = sd["model_state_dict"]
        elif isinstance(sd, dict) and "state_dict" in sd:
            sd = sd["state_dict"]
        model.load_state_dict({k.replace("module.", ""): (v.float() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in sd.items()}, strict=False)
        model = model.to(device).float()

        epochs = 1 if dry_run else 3
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        ce = nn.CrossEntropyLoss(label_smoothing=0.05)
        tr_loader = DataLoader(train_ds, batch_size=64, shuffle=True, num_workers=2, pin_memory=True)
        val_sub = DataLoader(Subset(val_ds, get_stratified_indices(getattr(val_ds, "targets", []), 300, seed=seed)), batch_size=64, shuffle=False)

        best_score, best_sd = -1.0, None
        for ep in range(epochs):
            model.train()
            for bi_i, (imgs, lbls) in enumerate(tr_loader):
                if max_b is not None and bi_i >= max_b:
                    break
                imgs, lbls = imgs.to(device).float(), lbls.to(device)
                adv = trades_inner_pgd_fp32(model, imgs, 0.03, 2) if defense == "trades" else pgd_fp32(model, imgs, lbls, 0.03, 2)
                model.train()
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type, enabled=False):
                    lc, la = model(imgs), model(adv)
                    if defense == "trades":
                        loss = ce(lc, lbls) + beta_val * F.kl_div(F.log_softmax(la, dim=1), F.softmax(lc, dim=1), reduction="batchmean")
                    else:
                        pc, pa = F.softmax(lc, dim=1), F.softmax(la, dim=1)
                        b_r = torch.arange(imgs.size(0), device=device)
                        _, top2_i = torch.topk(pa, 2, dim=1)
                        ru = torch.where(top2_i[:, 0] == lbls, top2_i[:, 1], top2_i[:, 0])
                        bce = torch.mean(F.cross_entropy(la, lbls, reduction="none") - torch.log(1.0 - pa[b_r, ru].clamp(1e-7, 1 - 1e-7)))
                        kl = torch.sum(pc * (torch.log(pc.clamp(1e-7)) - torch.log(pa.clamp(1e-7))), dim=1)
                        loss = bce + beta_val * torch.mean((1.0 - pc[b_r, lbls].detach()) * kl)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
            sch.step()
            model.eval()
            cc = pc_n = tot = 0
            for b_i, (vi, vl) in enumerate(val_sub):
                if max_b is not None and b_i >= max_b:
                    break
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

        if best_sd is not None:
            model.load_state_dict(best_sd)
        model.to(device).float().eval()
        ckpt_src = f"trained_fp32_from:{clean_ckpt.name}"

    # 1. Full test Clean & PGD-10 (0.01, 0.03, 0.05)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False)
    cc = tot = 0
    with torch.no_grad():
        for b_i, (imgs, lbls) in enumerate(test_loader):
            if max_b is not None and b_i >= max_b:
                break
            imgs, lbls = imgs.to(device).float(), lbls.to(device)
            cc += int((model(imgs).argmax(dim=1) == lbls).sum().item())
            tot += imgs.size(0)
    clean_acc = round(cc / tot, 4)

    pgd_res = {}
    for eps in (0.01, 0.03, 0.05):
        pc_n = tot_e = 0
        set_seed(seed * 1000 + int(round(eps * 10000)))
        for b_i, (imgs, lbls) in enumerate(test_loader):
            if max_b is not None and b_i >= max_b:
                break
            imgs, lbls = imgs.to(device).float(), lbls.to(device)
            adv = pgd_fp32(model, imgs, lbls, eps, 10)
            with torch.no_grad():
                pc_n += int((model(adv).argmax(dim=1) == lbls).sum().item())
            tot_e += imgs.size(0)
        pgd_res[str(eps)] = round(pc_n / tot_e, 4)

    # 2. Reduced AutoAttack (N=1,000, eps=0.03)
    n_aa = 32 if dry_run else 1000
    aa_loader = DataLoader(Subset(test_ds, get_stratified_indices(getattr(test_ds, "targets", []), n_aa, seed=42)), batch_size=64, shuffle=False)
    c_ce = c_dlr = c_sq = c_ens = tot_aa = 0
    for imgs, lbls in aa_loader:
        imgs, lbls = imgs.to(device).float(), lbls.to(device)
        with torch.no_grad():
            ok_cl = model(imgs).argmax(dim=1) == lbls
        ok_ce = model(apgd_fp32(model, imgs, lbls, 0.03, 25, "ce")).argmax(dim=1) == lbls
        ok_dlr = model(apgd_fp32(model, imgs, lbls, 0.03, 25, "dlr")).argmax(dim=1) == lbls
        ok_sq = model(square_fp32(model, imgs, lbls, 0.03, 120)).argmax(dim=1) == lbls
        c_ce += int(ok_ce.sum()); c_dlr += int(ok_dlr.sum()); c_sq += int(ok_sq.sum())
        c_ens += int((ok_cl & ok_ce & ok_dlr & ok_sq).sum())
        tot_aa += imgs.size(0)

    # 3. CAM stability & multi-metric post-defense faithfulness (Prob-Blur, Logit-Blur, Mean-Image) on N=200
    n_cam = 12 if dry_run else 200
    cam_loader = DataLoader(Subset(test_ds, get_stratified_indices(getattr(test_ds, "targets", []), n_cam, seed=42 + seed)), batch_size=1, shuffle=False)
    t_layer, r_tf = get_target_layer(model, model_name)

    def _vg_cam(x_in: torch.Tensor, cls_id: int) -> np.ndarray:
        cap: Dict[str, torch.Tensor] = {}
        def _h(_m, _i, out):
            ot = out[0] if isinstance(out, tuple) else out
            cap["a"] = ot
            if ot.requires_grad:
                ot.retain_grad()
        hd = t_layer.register_forward_hook(_h)
        try:
            with torch.amp.autocast(device_type=device.type, enabled=False):
                xg = x_in.detach().float().clone().requires_grad_(True)
                model(xg)[0, cls_id].backward()
                a = (r_tf(cap["a"]) if r_tf else cap["a"]).detach().float().cpu().numpy()[0]
                g = (r_tf(cap["a"].grad) if r_tf else cap["a"].grad).detach().float().cpu().numpy()[0]
        finally:
            hd.remove()
        g2 = g ** 2
        w = np.sum(g2 * np.maximum(a, 0.0), axis=(1, 2), keepdims=True) / (np.sum(g2, axis=(1, 2), keepdims=True) + 1e-7)
        w = w / (np.mean(w, axis=0, keepdims=True) + 1e-7)
        raw = np.maximum(np.sum(w * np.maximum(g, 0.0) * a, axis=0), 0.0)
        up = F.interpolate(torch.from_numpy(raw).float().unsqueeze(0).unsqueeze(0), size=(224, 224), mode="bilinear", align_corners=False).squeeze().numpy()
        mn, mx = float(up.min()), float(up.max())
        return ((up - mn) / (mx - mn)).astype(np.float32) if (mx - mn) > 1e-7 else np.zeros_like(up, dtype=np.float32)

    cos_l, rho_l, iou_l, d_prob_blur, d_logit_blur, d_prob_mean = [], [], [], [], [], []
    fracs = np.linspace(0.0, 1.0, 21)
    trapz_fn = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    for x, y in cam_loader:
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
        t1[np.argsort(-c1)[:k20]] = True; t2[np.argsort(-c2)[:k20]] = True
        iou_l.append(float(np.logical_and(t1, t2).sum() / max(1, np.logical_or(t1, t2).sum())))

        with torch.no_grad():
            pc = int(model(x).argmax(dim=1).item())
        cp = c1 if pc == tc else _vg_cam(x, pc).reshape(-1)
        order = np.argsort(-cp)
        blur = F.avg_pool2d(x, 21, 1, 10)
        zero_b = torch.zeros_like(x)
        ib, db, iz, dz = [], [], [], []
        for f in fracs:
            k = int(round(f * 224 * 224))
            mk = np.zeros(224 * 224, dtype=np.float32)
            if k > 0:
                mk[order[:k]] = 1.0
            mt = torch.from_numpy(mk.reshape(1, 1, 224, 224)).to(device)
            ib.append(x * mt + blur * (1.0 - mt)); db.append(x * (1.0 - mt) + blur * mt)
            iz.append(x * mt + zero_b * (1.0 - mt)); dz.append(x * (1.0 - mt) + zero_b * mt)
        with torch.no_grad():
            lg_b = model(torch.cat(ib + db, dim=0).float())
            pb = torch.softmax(lg_b, dim=1)[:, pc].cpu().numpy()
            zb = lg_b[:, pc].cpu().numpy()
            pz = torch.softmax(model(torch.cat(iz + dz, dim=0).float()), dim=1)[:, pc].cpu().numpy()
        d_prob_blur.append(float(trapz_fn(pb[:21], fracs) - trapz_fn(pb[21:], fracs)))
        d_logit_blur.append(float(trapz_fn(zb[:21], fracs) - trapz_fn(zb[21:], fracs)))
        d_prob_mean.append(float(trapz_fn(pz[:21], fracs) - trapz_fn(pz[21:], fracs)))

    del model
    return {
        "model": model_name,
        "defense": defense,
        "beta": beta_val,
        "seed": seed,
        "checkpoint_source": ckpt_src,
        "clean_accuracy": clean_acc,
        "pgd10_accuracy": pgd_res,
        "reduced_autoattack": {
            "num_eval_images": tot_aa,
            "apgd_ce": round(c_ce / tot_aa, 4),
            "apgd_dlr": round(c_dlr / tot_aa, 4),
            "square_120q": round(c_sq / tot_aa, 4),
            "ensemble": round(c_ens / tot_aa, 4),
        },
        "cam_and_faithfulness": {
            "num_eval_images": len(cos_l),
            "cosine_sim": round(float(np.mean(cos_l)), 4),
            "spearman_rho": round(float(np.mean(rho_l)), 4),
            "top20_iou": round(float(np.mean(iou_l)), 4),
            "prob_blur_delta_auc": round(float(np.mean(d_prob_blur)), 4),
            "logit_blur_delta_auc": round(float(np.mean(d_logit_blur)), 4),
            "prob_mean_delta_auc": round(float(np.mean(d_prob_mean)), 4),
            "per_image_prob_blur_delta": [round(float(v), 5) for v in d_prob_blur],
            "per_image_logit_blur_delta": [round(float(v), 5) for v in d_logit_blur],
        },
    }


def worker_loop(gpu_id: int, units: List[Dict[str, Any]], found: Dict[str, Path], train_dir: Path, test_dir: Path, res_dir: Path, budget_sec: float, job_t0: float, dry_run: bool):
    device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
    tr_tf = transforms.Compose([transforms.RandomResizedCrop(224, scale=(0.75, 1.0)), transforms.RandomHorizontalFlip(), transforms.ColorJitter(0.15, 0.15, 0.15), transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    ev_tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    base_tr = datasets.ImageFolder(root=str(train_dir))
    test_ds = datasets.ImageFolder(root=str(test_dir), transform=ev_tf)

    for u in units:
        uid = u["unit_id"]
        out_p = res_dir / f"{uid}.json"
        if out_p.is_file():
            print(f"[GPU{gpu_id}] SKIP {uid}")
            continue
        if (time.perf_counter() - job_t0) > budget_sec:
            print(f"[GPU{gpu_id}] TIME GUARD reached before {uid}")
            break
        t0 = time.perf_counter()
        m_name, df, bv, s = u["model"], u["defense"], u["beta"], u["seed"]
        ck = f"best_{m_name}_intel_seed{s}.pth"
        if ck not in found:
            out_p.write_text(json.dumps({"unit_id": uid, "status": "missing_s1_checkpoint", "expected": ck}, indent=2), encoding="utf-8")
            continue
        print(f"[GPU{gpu_id}] START {uid}")
        try:
            tr_idx, va_idx = stratified_split(base_tr.targets, 0.15, seed=s)
            train_ds = TransformSubset(base_tr, tr_idx, tr_tf, base_tr.targets)
            val_ds = TransformSubset(base_tr, va_idx, ev_tf, base_tr.targets)
            predef = None
            if (df == "trades" and abs(bv - 6.0) < 1e-6) or (df == "mart" and abs(bv - 5.0) < 1e-6):
                predef = found.get(f"best_{m_name}_{df}_intel_seed{s}.pth")
            res = train_and_eval_unit(m_name, df, bv, s, found[ck], train_ds, val_ds, test_ds, device, dry_run=dry_run, predef_ckpt=predef)
            res["unit_id"] = uid
            res["status"] = "ok"
            res["elapsed_seconds"] = round(time.perf_counter() - t0, 2)
            out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
            print(f"[GPU{gpu_id}] DONE {uid} | Clean={res['clean_accuracy']*100:.2f}% | RedAA={res['reduced_autoattack']['ensemble']*100:.2f}% | dAUC={res['cam_and_faithfulness']['prob_blur_delta_auc']:+.4f} ({res['elapsed_seconds']/60:.1f}m)")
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
    p.add_argument("--budget_minutes", type=float, default=450.0)
    p.add_argument("--dry_run", action="store_true")
    args = p.parse_args()

    job_t0 = time.perf_counter()
    env_meta = print_system_header(args.budget_minutes)
    root, res_dir, ckpt_dir = get_dirs(args.out_root)
    found = discover_files(res_dir, ckpt_dir)
    train_dir, test_dir = find_intel_dirs(args.data_dir)

    queue: List[Dict[str, Any]] = []
    # Priority 1: New lower-beta frontier points FIRST (TRADES b={1,2}, MART b=2 x ConvNeXt & Swin x 3 seeds = 18 new trainings!)
    # Then default TRADES b=6 & MART b=5 (12 fast eval-only units reusing wave-1-batch-a/b checkpoints!)
    for s in (0, 1, 2):
        for m in ("convnext_tiny", "swin_tiny"):
            for df, bv in [("trades", 1.0), ("trades", 2.0), ("mart", 2.0)]:
                b_tag = str(bv).replace(".", "p")
                queue.append({"unit_id": f"rev1_job3_{df}_b{b_tag}_{m}_seed{s}", "model": m, "defense": df, "beta": bv, "seed": s})
    for s in (0, 1, 2):
        for m in ("convnext_tiny", "swin_tiny"):
            for df, bv in [("trades", 6.0), ("mart", 5.0)]:
                b_tag = str(bv).replace(".", "p")
                queue.append({"unit_id": f"rev1_job3_{df}_b{b_tag}_{m}_seed{s}", "model": m, "defense": df, "beta": bv, "seed": s})
    # Priority 2: ResNet-50 frontier points only if time remains
    for s in (0, 1, 2):
        for df, bv in [("trades", 1.0), ("trades", 2.0), ("mart", 2.0)]:
            b_tag = str(bv).replace(".", "p")
            queue.append({"unit_id": f"rev1_job3_{df}_b{b_tag}_resnet50_seed{s}", "model": "resnet50", "defense": df, "beta": bv, "seed": s})

    pending = [u for u in queue if not (res_dir / f"{u['unit_id']}.json").is_file()]
    print(f"[ESTIMATE] Pending units: {len(pending)}/{len(queue)} (~18-24 min/unit per GPU -> ~{len(pending)*20/max(1,min(2,torch.cuda.device_count())):.0f} min total; Priority 1 = 30 units)")

    n_gpus = min(2, torch.cuda.device_count()) if torch.cuda.is_available() else 0
    budget_sec = args.budget_minutes * 60.0
    if n_gpus == 2 and len(pending) > 1:
        mp.set_start_method("spawn", force=True)
        p0 = mp.Process(target=worker_loop, args=(0, pending[0::2], found, train_dir, test_dir, res_dir, budget_sec, job_t0, args.dry_run))
        p1 = mp.Process(target=worker_loop, args=(1, pending[1::2], found, train_dir, test_dir, res_dir, budget_sec, job_t0, args.dry_run))
        p0.start(); p1.start(); p0.join(); p1.join()
    else:
        worker_loop(0, pending, found, train_dir, test_dir, res_dir, budget_sec, job_t0, args.dry_run)

    done = sorted(f.name for f in res_dir.glob("rev1_job3_*.json"))
    (res_dir / "rev1_job3_manifest.json").write_text(json.dumps({"job_id": JOB_ID, "environment": env_meta, "completed": len(done), "files": done}, indent=2), encoding="utf-8")
    zip_out = shutil.make_archive(str(root / "rev1_job3_results"), "zip", str(res_dir))
    print(f"\n[COMPLETE] Job 3 finished in {(time.perf_counter()-job_t0)/60:.1f} min -> {zip_out} ({len(done)} files)")


if __name__ == "__main__":
    main()
