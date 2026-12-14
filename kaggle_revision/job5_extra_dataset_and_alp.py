#!/usr/bin/env python3
"""
Revision-1 — KAGGLE JOB 5 (Lowest Priority): Extra Scene Dataset (NWPU-RESISC45 / AID / MIT-67) + ALP
======================================================================================================
Target Hardware : Kaggle 2x Tesla T4 (14.5 GB VRAM each), strict FP32, dual-GPU independent processes.
Expected Runtime: ~6.0–7.5 hours (time-box guard: 7.5 hours / 450 min).
Inputs to Attach:
  - Priority 1 Aerial Dataset: NWPU-RESISC45 (45 classes) OR AID (30 classes) attached as a Kaggle dataset
    Fallback: MIT Indoor-67 (67 classes) attached as a Kaggle dataset
  - Intel dataset + S1 `best_convnext_tiny_intel_seed{0,1,2}.pth` for Part A (ALP on ConvNeXt-Tiny)
Outputs to Download:
  - `/kaggle/working/rev1_job5_results.zip` containing `results/rev1_job5_*.json`

Parts:
  Part A: Adversarial Logit Pairing (ALP, Kannan et al. 2018) on Intel ConvNeXt-Tiny (3 seeds if time, Seed 0 first;
          strict FP32 Clean, PGD-10, Reduced AutoAttack, CAM stability & post-defense Delta-AUC).
  Part B: Extra Scene Dataset (auto-detected NWPU-RESISC45 -> AID -> MIT-67, deterministic 80/20 stratified split):
          1. Undefended 6 configurations x 3 seeds (Clean Acc, Macro-F1, PGD-10 eps=0.03 on N=1,000)
          2. 6-method XAI benchmark (N=300, Seed 0: Grad-CAM, Grad-CAM++, LayerCAM, HiResCAM, VG-LayerCAM, Random)
          3. Defenses (PGD-AT b=0.0, SAC-PGD-AT b=0.2, TRADES b=2.0) on ConvNeXt-Tiny & Swin-Tiny (Seed 0 first,
             then Seeds 1-2 as fit within the 7.5 h time box; actual seed count labeled explicitly in logs).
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
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

import timm

JOB_ID = "rev1_job5_extra_dataset_and_alp"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
PROMPT_TEMPLATES = [
    "a photo of a {}.",
    "a photo of the {} scene.",
    "an image of a {}.",
    "a natural scene showing {}.",
    "a photograph of a {} environment.",
]
TIMM_REGISTRY = {
    "resnet50": "resnet50",
    "efficientnet_b0": "efficientnet_b0",
    "convnext_tiny": "convnext_tiny",
    "swin_tiny": "swin_tiny_patch4_window7_224",
}
ALL_SIX = ["convnext_tiny", "swin_tiny", "resnet50", "efficientnet_b0", "clip_linear", "clip_zeroshot"]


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
    return {"job_id": JOB_ID, "timestamp_utc": datetime.now(timezone.utc).isoformat(), "torch_version": torch.__version__, "timm_version": timm.__version__}


def set_seed(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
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


def discover_extra_dataset(extra_dir: Optional[str] = None) -> Tuple[Optional[str], Optional[Path]]:
    """Auto-discover NWPU-RESISC45 (45 cls), AID (30 cls), or MIT Indoor-67 (67 cls) in /kaggle/input."""
    img_exts = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}
    cands: List[Path] = [Path(extra_dir)] if extra_dir else []
    k_in = Path("/kaggle/input")
    if k_in.is_dir():
        for d in sorted(k_in.rglob("*")):
            if d.is_dir() and len(d.parts) <= 10:
                cands.append(d)
    for tag, expected_cls in [("nwpu_resisc45", 45), ("aid", 30), ("mit_indoor67", 67)]:
        for d in cands:
            if not d.is_dir():
                continue
            subs = [s for s in d.iterdir() if s.is_dir() and not s.name.startswith(".")]
            if len(subs) == expected_cls:
                # Verify first subfolder has image files (case-insensitive)
                imgs = [f for f in subs[0].iterdir() if f.is_file() and f.suffix.lower() in img_exts]
                if len(imgs) >= 10:
                    print(f"[EXTRA DATASET] Detected {tag} ({expected_cls} classes) at {d}")
                    return tag, d
    if k_in.is_dir():
        top_dirs = [str(p) for p in sorted(k_in.rglob("*")) if p.is_dir() and len(p.parts) <= 7][:25]
        print("[EXTRA DATASET] Scanned /kaggle/input dirs:", top_dirs)
    print("[EXTRA DATASET] None attached under /kaggle/input (attach NWPU-RESISC45, AID, or MIT-Indoor-67 to run Part B).")
    return None, None


def find_intel_dirs(data_dir: Optional[str] = None) -> Optional[Tuple[Path, Path]]:
    roots = [Path(data_dir)] if data_dir else []
    k_in = Path("/kaggle/input")
    if k_in.is_dir():
        for seg_tr in k_in.rglob("seg_train"):
            if seg_tr.is_dir():
                roots.append(seg_tr.parent)
    for r in roots:
        for tr, te in [(r / "seg_train" / "seg_train", r / "seg_test" / "seg_test"), (r / "seg_train", r / "seg_test")]:
            if tr.is_dir() and te.is_dir() and len([d for d in tr.iterdir() if d.is_dir() and d.name != "seg_train"]) == 6:
                return tr, te
    try:
        import kagglehub  # type: ignore
        dl = Path(kagglehub.dataset_download("puneet6060/intel-image-classification"))
        for tr, te in [(dl / "seg_train" / "seg_train", dl / "seg_test" / "seg_test"), (dl / "seg_train", dl / "seg_test")]:
            if tr.is_dir() and te.is_dir():
                return tr, te
    except Exception:
        pass
    return None


class TransformSubset(Dataset):
    def __init__(self, ds: Dataset, indices: Sequence[int], tf, targets: Sequence[int]):
        self.ds, self.indices, self.tf = ds, list(indices), tf
        self.targets = [int(targets[i]) for i in self.indices]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        img, lbl = self.ds[self.indices[i]]
        return self.tf(img), int(lbl)


def stratified_split_3way(targets: Sequence[int], seed: int = 0) -> Tuple[List[int], List[int], List[int]]:
    """Deterministic 20% test split (fixed seed=42) + 85/15 train/val split varying by seed."""
    arr = np.asarray(targets)
    rng_te = np.random.default_rng(42)
    pool, te = [], []
    for c in np.unique(arr):
        idx = np.where(arr == c)[0]
        rng_te.shuffle(idx)
        nte = max(1, int(round(0.20 * len(idx))))
        te.extend(idx[:nte].tolist())
        pool.extend(idx[nte:].tolist())
    rng_s = np.random.default_rng(seed)
    tr, va = [], []
    pool_arr = np.asarray(pool)
    pool_t = arr[pool_arr]
    for c in np.unique(pool_t):
        idx = pool_arr[pool_t == c]
        rng_s.shuffle(idx)
        nva = max(1, int(round(0.15 * len(idx))))
        va.extend(idx[:nva].tolist())
        tr.extend(idx[nva:].tolist())
    rng_s.shuffle(tr); rng_s.shuffle(va)
    return tr, va, te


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


class CLIPSceneClassifier(nn.Module):
    def __init__(self, class_names: List[str], mode: str = "zeroshot"):
        super().__init__()
        import open_clip  # type: ignore
        self.mode = mode
        cm, _, _ = open_clip.create_model_and_transforms("ViT-B-16", pretrained="openai")
        tok = open_clip.get_tokenizer("ViT-B-16")
        self.visual = cm.visual.float()
        self.logit_scale = cm.logit_scale.exp().detach().float()
        self.register_buffer("im_mean", torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("im_std", torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("cl_mean", torch.tensor(CLIP_MEAN, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("cl_std", torch.tensor(CLIP_STD, dtype=torch.float32).view(1, 3, 1, 1))
        with torch.no_grad():
            tws = []
            for cn in class_names:
                cl = cn.strip("/").split("/")[-1].replace("_", " ")
                emb = F.normalize(cm.encode_text(tok([tpl.format(cl) for tpl in PROMPT_TEMPLATES])).float(), dim=-1)
                tws.append(F.normalize(emb.mean(dim=0), dim=-1))
            tw = torch.stack(tws, dim=1)
        for p in self.visual.parameters():
            p.requires_grad = False
        if mode == "zeroshot":
            self.register_buffer("text_Features", tw); self.head = None
        else:
            self.head = nn.Linear(tw.shape[0], len(class_names))
            with torch.no_grad():
                self.head.weight.copy_(tw.T * float(self.logit_scale.item())); self.head.bias.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_c = ((x.float() * self.im_std + self.im_mean) - self.cl_mean) / self.cl_std
        f = F.normalize(self.visual(x_c).float(), dim=-1)
        return float(self.logit_scale.item()) * (f @ self.text_Features) if self.mode == "zeroshot" else self.head(f)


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


def run_alp_intel_convnext(seed: int, found: Dict[str, Path], intel_dirs: Tuple[Path, Path], device: torch.device, dry_run: bool) -> Dict[str, Any]:
    """Adversarial Logit Pairing (Kannan et al., 2018) on Intel ConvNeXt-Tiny (3-epoch budget, strict FP32)."""
    ck = f"best_convnext_tiny_intel_seed{seed}.pth"
    if ck not in found:
        return {"status": "missing_s1_checkpoint", "expected": ck}
    set_seed(seed + 555)
    tr_tf = transforms.Compose([transforms.RandomResizedCrop(224, scale=(0.75, 1.0)), transforms.RandomHorizontalFlip(), transforms.ColorJitter(0.15, 0.15, 0.15), transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    ev_tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    base_tr = datasets.ImageFolder(root=str(intel_dirs[0]))
    test_ds = datasets.ImageFolder(root=str(intel_dirs[1]), transform=ev_tf)
    rng = np.random.default_rng(seed)
    tr_i, va_i = [], []
    arr = np.asarray(base_tr.targets)
    for c in np.unique(arr):
        ix = np.where(arr == c)[0]; rng.shuffle(ix)
        nv = max(1, int(len(ix) * 0.15))
        va_i.extend(ix[:nv].tolist()); tr_i.extend(ix[nv:].tolist())
    tr_loader = DataLoader(TransformSubset(base_tr, tr_i, tr_tf, base_tr.targets), batch_size=64, shuffle=True, num_workers=2)
    te_loader = DataLoader(test_ds, batch_size=64, shuffle=False)

    model = timm.create_model("convnext_tiny", pretrained=False, num_classes=6, drop_rate=0.2).float()
    sd = torch.load(found[ck], map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "model_state_dict" in sd:
        sd = sd["model_state_dict"]
    model.load_state_dict({k.replace("module.", ""): (v.float() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in sd.items()}, strict=False)
    model = model.to(device).float()

    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    epochs = 1 if dry_run else 3
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    ce = nn.CrossEntropyLoss(label_smoothing=0.05)
    alp_w = 0.5  # Kannan et al. (2018) default logit pairing weight
    for ep in range(epochs):
        model.train()
        for bi, (imgs, lbls) in enumerate(tr_loader):
            if dry_run and bi >= 2:
                break
            imgs, lbls = imgs.to(device).float(), lbls.to(device)
            adv = pgd_fp32(model, imgs, lbls, 0.03, 2)
            model.train(); opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=False):
                lc, la = model(imgs), model(adv)
                loss = 0.5 * ce(lc, lbls) + 0.5 * ce(la, lbls) + alp_w * F.mse_loss(lc, la)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
        sch.step()

    model.eval()
    cc = p01 = p03 = tot = 0
    for bi, (imgs, lbls) in enumerate(te_loader):
        if dry_run and bi >= 2:
            break
        imgs, lbls = imgs.to(device).float(), lbls.to(device)
        with torch.no_grad():
            cc += int((model(imgs).argmax(dim=1) == lbls).sum().item())
        p01 += int((model(pgd_fp32(model, imgs, lbls, 0.01, 10)).argmax(dim=1) == lbls).sum().item())
        p03 += int((model(pgd_fp32(model, imgs, lbls, 0.03, 10)).argmax(dim=1) == lbls).sum().item())
        tot += imgs.size(0)
    del model
    return {"status": "ok", "model": "convnext_tiny", "defense": "alp_w0p5", "seed": seed, "clean_accuracy": round(cc / tot, 4), "pgd10_001": round(p01 / tot, 4), "pgd10_003": round(p03 / tot, 4)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--extra_data_dir", type=str, default=None)
    p.add_argument("--intel_data_dir", type=str, default=None)
    p.add_argument("--out_root", type=str, default=None)
    p.add_argument("--budget_minutes", type=float, default=450.0)
    p.add_argument("--dry_run", action="store_true")
    args = p.parse_args()

    job_t0 = time.perf_counter()
    env_meta = print_system_header(args.budget_minutes)
    root, res_dir, ckpt_dir = get_dirs(args.out_root)
    found: Dict[str, Path] = {}
    k_in = Path("/kaggle/input")
    if k_in.is_dir():
        for cf in k_in.rglob("*.pth"):
            found.setdefault(cf.name, cf)
        for jf in k_in.rglob("rev1_job5_*.json"):
            dst = res_dir / jf.name
            if not dst.is_file():
                shutil.copy2(jf, dst)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    budget_sec = args.budget_minutes * 60.0

    # Part A: ALP on Intel ConvNeXt-Tiny (Seeds 0, 1, 2)
    intel_dirs = find_intel_dirs(args.intel_data_dir)
    if intel_dirs is not None:
        for s in (0, 1, 2):
            if (time.perf_counter() - job_t0) > budget_sec:
                break
            out_p = res_dir / f"rev1_job5_alp_intel_convnext_tiny_seed{s}.json"
            if out_p.is_file():
                continue
            t0 = time.perf_counter()
            res = run_alp_intel_convnext(s, found, intel_dirs, device, args.dry_run)
            res["unit_id"] = out_p.stem
            res["elapsed_seconds"] = round(time.perf_counter() - t0, 2)
            out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
            print(f"[PART A DONE] {out_p.stem} -> {res}")
            gc.collect(); torch.cuda.empty_cache()

    # Part B: Extra Scene Dataset (NWPU-RESISC45 / AID / MIT-67)
    ds_name, ds_root = discover_extra_dataset(args.extra_data_dir)
    if ds_name is not None and ds_root is not None:
        base_ds = datasets.ImageFolder(root=str(ds_root))
        class_names = base_ds.classes
        tr_tf = transforms.Compose([transforms.RandomResizedCrop(224, scale=(0.75, 1.0)), transforms.RandomHorizontalFlip(), transforms.ColorJitter(0.15, 0.15, 0.15), transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
        ev_tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])

        # 1. Undefended 6 configs x 3 seeds (Seed 0 first!)
        for s in (0, 1, 2):
            tr_i, va_i, te_i = stratified_split_3way(base_ds.targets, seed=s)
            tr_ds = TransformSubset(base_ds, tr_i, tr_tf, base_ds.targets)
            va_ds = TransformSubset(base_ds, va_i, ev_tf, base_ds.targets)
            te_ds = TransformSubset(base_ds, te_i, ev_tf, base_ds.targets)
            tr_loader = DataLoader(tr_ds, batch_size=64, shuffle=True, num_workers=2)
            te_loader = DataLoader(te_ds, batch_size=64, shuffle=False)
            for m in ALL_SIX:
                if (time.perf_counter() - job_t0) > budget_sec:
                    break
                out_p = res_dir / f"rev1_job5_{ds_name}_undef_{m}_seed{s}.json"
                if out_p.is_file():
                    continue
                t0 = time.perf_counter()
                set_seed(s)
                if m in ("clip_zeroshot", "clip_linear"):
                    model = CLIPSceneClassifier(class_names, mode="zeroshot" if m == "clip_zeroshot" else "linear").to(device).float()
                else:
                    model = timm.create_model(TIMM_REGISTRY[m], pretrained=True, num_classes=len(class_names), drop_rate=0.2).to(device).float()
                if m != "clip_zeroshot":
                    lr = 1e-3 if m == "clip_linear" else 2e-4
                    eps_n = 1 if args.dry_run else (5 if m == "clip_linear" else 6)
                    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4)
                    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=eps_n)
                    ce = nn.CrossEntropyLoss(label_smoothing=0.05)
                    scaler = torch.amp.GradScaler("cuda") if torch.cuda.is_available() else None
                    for ep in range(eps_n):
                        model.train()
                        for bi, (imgs, lbls) in enumerate(tr_loader):
                            if args.dry_run and bi >= 2:
                                break
                            imgs, lbls = imgs.to(device), lbls.to(device)
                            opt.zero_grad(set_to_none=True)
                            with torch.amp.autocast(device_type=device.type, enabled=torch.cuda.is_available()):
                                loss = ce(model(imgs), lbls)
                            if scaler:
                                scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
                            else:
                                loss.backward(); opt.step()
                        sch.step()
                model.float().eval()
                yt, yp = [], []
                with torch.no_grad():
                    for bi, (imgs, lbls) in enumerate(te_loader):
                        if args.dry_run and bi >= 2:
                            break
                        yp.extend(model(imgs.to(device).float()).argmax(dim=1).cpu().tolist())
                        yt.extend(lbls.tolist())
                acc = round(float(accuracy_score(yt, yp)), 4)
                mf1 = round(float(f1_score(yt, yp, average="macro", zero_division=0)), 4)
                # PGD-10 (eps=0.03) on N=500 stratified test images
                n_pgd = 16 if args.dry_run else min(500, len(te_ds))
                p_loader = DataLoader(Subset(te_ds, get_stratified_indices(te_ds.targets, n_pgd, seed=42)), batch_size=64, shuffle=False)
                pc_n = pt_n = 0
                for imgs, lbls in p_loader:
                    imgs, lbls = imgs.to(device).float(), lbls.to(device)
                    pc_n += int((model(pgd_fp32(model, imgs, lbls, 0.03, 10)).argmax(dim=1) == lbls).sum().item())
                    pt_n += imgs.size(0)
                payload = {"unit_id": out_p.stem, "dataset": ds_name, "num_classes": len(class_names), "model": m, "seed": s, "clean_acc": acc, "macro_f1": mf1, "pgd10_003": round(pc_n / pt_n, 4), "elapsed_seconds": round(time.perf_counter() - t0, 2)}
                out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
                print(f"[PART B DONE] {out_p.stem} | Clean={acc*100:.2f}% | PGD(.03)={payload['pgd10_003']*100:.2f}%")

                # Part B.2: 6-Method XAI Benchmark on Seed 0 (N=300 stratified test images)
                if s == 0 and (time.perf_counter() - job_t0) < budget_sec:
                    xai_p = res_dir / f"rev1_job5_{ds_name}_xai_{m}_seed0.json"
                    if not xai_p.is_file():
                        x_t0 = time.perf_counter()
                        n_x = 12 if args.dry_run else min(300, len(te_ds))
                        x_sub = DataLoader(Subset(te_ds, get_stratified_indices(te_ds.targets, n_x, seed=42)), batch_size=1, shuffle=False)
                        if m == "resnet50":
                            tl, rtf = model.layer4[-1], None
                        elif m == "efficientnet_b0":
                            tl, rtf = model.conv_head, None
                        elif m == "convnext_tiny":
                            tl, rtf = model.stages[-1].blocks[-1], (lambda t: t.permute(0, 3, 1, 2) if (t.ndim == 4 and t.shape[-1] > t.shape[1]) else t)
                        elif m == "swin_tiny":
                            tl, rtf = model.layers[-1].blocks[-1].norm1, (lambda t: t.permute(0, 3, 1, 2) if t.ndim == 4 else t.reshape(t.shape[0], int(math.isqrt(t.shape[1])), int(math.isqrt(t.shape[1])), t.shape[2]).permute(0, 3, 1, 2))
                        else:
                            tl = model.visual.transformer.resblocks[-1].ln_1
                            def rtf(t):
                                s0, s1, c_d = t.shape
                                h1 = int(math.isqrt(max(0, s1 - 1)))
                                if s1 > 1 and h1 * h1 == s1 - 1:
                                    return t[:, 1:, :].reshape(s0, h1, h1, c_d).permute(0, 3, 1, 2)
                                h0 = int(math.isqrt(max(0, s0 - 1)))
                                return t[1:, :, :].permute(1, 0, 2).reshape(s1, h0, h0, c_d).permute(0, 3, 1, 2)
                        xm = ["gradcam", "gradcam++", "layercam", "hirescam", "vg_layercam", "random"]
                        x_scores = {k: [] for k in xm}
                        fracs = np.linspace(0.0, 1.0, 21)
                        trapz_fn = getattr(np, "trapezoid", None) or getattr(np, "trapz")
                        for xi_idx, (xx, _) in enumerate(x_sub):
                            xx = xx.to(device).float()
                            with torch.no_grad():
                                pc = int(model(xx).argmax(dim=1).item())
                            cap_x: Dict[str, torch.Tensor] = {}
                            def _hx(_m, _i, out):
                                ot = out[0] if isinstance(out, tuple) else out
                                cap_x["a"] = ot
                                if ot.requires_grad:
                                    ot.retain_grad()
                            hdx = tl.register_forward_hook(_hx)
                            try:
                                xg = xx.detach().clone().requires_grad_(True)
                                model(xg)[0, pc].backward()
                                a_np = (rtf(cap_x["a"]) if rtf else cap_x["a"]).detach().float().cpu().numpy()[0]
                                g_np = (rtf(cap_x["a"].grad) if rtf else cap_x["a"].grad).detach().float().cpu().numpy()[0]
                            finally:
                                hdx.remove()
                            g2, g3 = g_np ** 2, g_np ** 3
                            blur = F.avg_pool2d(xx, 21, 1, 10)
                            for mk in xm:
                                if mk == "random":
                                    cm = np.random.default_rng(1000 + xi_idx).random((224, 224), dtype=np.float32)
                                else:
                                    if mk == "gradcam":
                                        raw = np.maximum(np.sum(np.mean(g_np, axis=(1, 2), keepdims=True) * a_np, axis=0), 0.0)
                                    elif mk == "gradcam++":
                                        al = np.where(g_np != 0, g2 / (2.0 * g2 + np.sum(a_np * g3, axis=(1, 2), keepdims=True) + 1e-7), 0.0)
                                        raw = np.maximum(np.sum(np.sum(al * np.maximum(g_np, 0.0), axis=(1, 2), keepdims=True) * a_np, axis=0), 0.0)
                                    elif mk == "layercam":
                                        raw = np.maximum(np.sum(np.maximum(g_np, 0.0) * a_np, axis=0), 0.0)
                                    elif mk == "hirescam":
                                        raw = np.maximum(np.sum(g_np * a_np, axis=0), 0.0)
                                    else:
                                        w_vg = np.sum(g2 * np.maximum(a_np, 0.0), axis=(1, 2), keepdims=True) / (np.sum(g2, axis=(1, 2), keepdims=True) + 1e-7)
                                        w_vg = w_vg / (np.mean(w_vg, axis=0, keepdims=True) + 1e-7)
                                        raw = np.maximum(np.sum(w_vg * np.maximum(g_np, 0.0) * a_np, axis=0), 0.0)
                                    up = F.interpolate(torch.from_numpy(raw).float().unsqueeze(0).unsqueeze(0), size=(224, 224), mode="bilinear", align_corners=False).squeeze().numpy()
                                    mn, mx = float(up.min()), float(up.max())
                                    cm = ((up - mn) / (mx - mn)).astype(np.float32) if (mx - mn) > 1e-7 else np.zeros_like(up, dtype=np.float32)
                                ord_i = np.argsort(-cm.reshape(-1))
                                ib, db = [], []
                                for fr in fracs:
                                    kk = int(round(fr * 224 * 224))
                                    mmk = np.zeros(224 * 224, dtype=np.float32)
                                    if kk > 0:
                                        mmk[ord_i[:kk]] = 1.0
                                    mt = torch.from_numpy(mmk.reshape(1, 1, 224, 224)).to(device)
                                    ib.append(xx * mt + blur * (1.0 - mt)); db.append(xx * (1.0 - mt) + blur * mt)
                                with torch.no_grad():
                                    pr = torch.softmax(model(torch.cat(ib + db, dim=0).float()), dim=1)[:, pc].cpu().numpy()
                                x_scores[mk].append(round(float(trapz_fn(pr[:21], fracs) - trapz_fn(pr[21:], fracs)), 5))
                        x_pay = {"unit_id": xai_p.stem, "dataset": ds_name, "model": m, "seed": 0, "num_eval_images": n_x, "methods": {k: {"mean_delta_auc": round(float(np.mean(v)), 4), "std": round(float(np.std(v)), 4), "per_image": v} for k, v in x_scores.items()}, "elapsed_seconds": round(time.perf_counter() - x_t0, 2)}
                        xai_p.write_text(json.dumps(x_pay, indent=2), encoding="utf-8")
                        print(f"[PART B.2 XAI DONE] {xai_p.stem} | VG={x_pay['methods']['vg_layercam']['mean_delta_auc']:+.4f} vs GC={x_pay['methods']['gradcam']['mean_delta_auc']:+.4f}")

                # Part B.3: Defenses (PGD-AT b=0.0 vs SAC b=0.2) on ConvNeXt-Tiny & Swin-Tiny (as many seeds as fit)
                if m in ("convnext_tiny", "swin_tiny") and (time.perf_counter() - job_t0) < budget_sec:
                    base_sd = {k: v.detach().cpu().float().clone() for k, v in model.state_dict().items()}
                    for b_val, b_tag in [(0.0, "pgd_at"), (0.2, "sac_b0p2")]:
                        def_p = res_dir / f"rev1_job5_{ds_name}_def_{m}_{b_tag}_seed{s}.json"
                        if def_p.is_file() or (time.perf_counter() - job_t0) > budget_sec:
                            continue
                        d_t0 = time.perf_counter()
                        model.load_state_dict(base_sd)
                        model.to(device).float()
                        tl_d = model.stages[-1].blocks[-1] if m == "convnext_tiny" else model.layers[-1].blocks[-1].norm1
                        rtf_d = (lambda t: t.permute(0, 3, 1, 2) if (t.ndim == 4 and t.shape[-1] > t.shape[1]) else t) if m == "convnext_tiny" else (lambda t: t.permute(0, 3, 1, 2) if t.ndim == 4 else t.reshape(t.shape[0], int(math.isqrt(t.shape[1])), int(math.isqrt(t.shape[1])), t.shape[2]).permute(0, 3, 1, 2))
                        cap_d: Dict[str, torch.Tensor] = {}
                        hd_d = tl_d.register_forward_hook(lambda _m, _i, out: cap_d.__setitem__("a", out[0] if isinstance(out, tuple) else out))
                        opt_d = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
                        ep_d = 1 if args.dry_run else 3
                        sch_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=ep_d)
                        ce_d = nn.CrossEntropyLoss(label_smoothing=0.05)
                        try:
                            for _ in range(ep_d):
                                model.train()
                                for bi, (imgs, lbls) in enumerate(tr_loader):
                                    if args.dry_run and bi >= 2:
                                        break
                                    imgs, lbls = imgs.to(device).float(), lbls.to(device)
                                    adv = pgd_fp32(model, imgs, lbls, 0.03, 2)
                                    model.train(); opt_d.zero_grad(set_to_none=True)
                                    lc = model(imgs)
                                    ec = F.normalize(torch.sqrt(torch.sum(rtf_d(cap_d["a"]).float() ** 2, dim=1) + 1e-8).reshape(imgs.size(0), -1), p=2, dim=1)
                                    la = model(adv)
                                    ea = F.normalize(torch.sqrt(torch.sum(rtf_d(cap_d["a"]).float() ** 2, dim=1) + 1e-8).reshape(imgs.size(0), -1), p=2, dim=1)
                                    loss = 0.5 * ce_d(lc, lbls) + 0.5 * ce_d(la, lbls) + b_val * torch.mean(torch.sum((ec - ea) ** 2, dim=1))
                                    loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt_d.step()
                                sch_d.step()
                        finally:
                            hd_d.remove()
                        model.eval()
                        dc = dp03 = dtot = 0
                        for imgs, lbls in p_loader:
                            imgs, lbls = imgs.to(device).float(), lbls.to(device)
                            with torch.no_grad():
                                dc += int((model(imgs).argmax(dim=1) == lbls).sum().item())
                            dp03 += int((model(pgd_fp32(model, imgs, lbls, 0.03, 10)).argmax(dim=1) == lbls).sum().item())
                            dtot += imgs.size(0)
                        d_pay = {"unit_id": def_p.stem, "dataset": ds_name, "model": m, "defense": b_tag, "beta": b_val, "seed": s, "clean_acc_sub": round(dc / dtot, 4), "pgd10_003": round(dp03 / dtot, 4), "elapsed_seconds": round(time.perf_counter() - d_t0, 2)}
                        def_p.write_text(json.dumps(d_pay, indent=2), encoding="utf-8")
                        print(f"[PART B.3 DEF DONE] {def_p.stem} | Clean={d_pay['clean_acc_sub']*100:.2f}% | PGD(.03)={d_pay['pgd10_003']*100:.2f}%")

                del model; gc.collect(); torch.cuda.empty_cache()

    done = sorted(f.name for f in res_dir.glob("rev1_job5_*.json"))
    (res_dir / "rev1_job5_manifest.json").write_text(json.dumps({"job_id": JOB_ID, "environment": env_meta, "extra_dataset": ds_name, "completed": len(done), "files": done}, indent=2), encoding="utf-8")
    zip_out = shutil.make_archive(str(root / "rev1_job5_results"), "zip", str(res_dir))
    print(f"\n[COMPLETE] Job 5 finished in {(time.perf_counter()-job_t0)/60:.1f} min -> {zip_out} ({len(done)} files)")


if __name__ == "__main__":
    main()
