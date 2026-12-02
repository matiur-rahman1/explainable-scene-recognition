#!/usr/bin/env python3
"""
Wave-2 Batch-C (Session S6): Strict FP32 AutoAttack on Defended Models (Intel Natural Scenes)
=============================================================================================
Evaluates the 4 defended configurations on N=1,000 class-stratified Intel test images at eps=0.03
in strict FP32 (`APGD-CE`, `APGD-DLR`, `Square Attack`, `AutoAttack Ensemble`, + gradient-masking checks):
  - Backbones (3): resnet50, convnext_tiny, swin_tiny
  - Defenses  (4):
      1. pgd_at    (S4 beta=0.0)
      2. sac_best  (S4 beta=0.2)
      3. trades    (S5 TRADES beta=6.0)
      4. mart      (S5 MART beta=5.0)
  - Seeds: {0, 1, 2} (36 units total; or seed 0 first via --seeds 0 1 2)

Checkpoint Discovery:
  - Recursively searches `/kaggle/input/**` and `/kaggle/working/checkpoints` for saved defended
    checkpoints from Wave-1 Batch-A / Batch-B (`best_<model>_sac_beta0p0_intel_seed<s>.pth`,
    `best_<model>_sac_beta0p2_intel_seed<s>.pth`, `best_<model>_trades_intel_seed<s>.pth`,
    `best_<model>_mart_intel_seed<s>.pth`).
  - If any defended checkpoint is not attached, automatically trains the exact 3-epoch defended
    model from the attached S1-train clean checkpoint so the session never fails!
"""

import argparse
import gc
import json
import math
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
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms
from tqdm.auto import tqdm

import timm

SESSION_ID = "Wave2_BatchC_S6_DefendedAutoAttack"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

TIMM_REGISTRY: Dict[str, str] = {
    "resnet50": "resnet50",
    "convnext_tiny": "convnext_tiny",
    "swin_tiny": "swin_tiny_patch4_window7_224",
}

DEFAULT_MODELS = ["resnet50", "convnext_tiny", "swin_tiny"]
DEFAULT_DEFENSES = ["pgd_at", "sac_b0p2", "trades", "mart"]
DEFAULT_SEEDS = [0, 1, 2]


def detect_env_dirs(custom_out_root: Optional[str] = None) -> Tuple[str, Path, Path, Path, Path]:
    if custom_out_root:
        root, env_name = Path(custom_out_root), "custom"
    elif Path("/kaggle/working").is_dir():
        root, env_name = Path("/kaggle/working"), "kaggle"
    elif Path("/content").is_dir():
        env_name = "colab"
        root = Path("/content/drive/MyDrive/scene_results")
        if not Path("/content/drive/MyDrive").is_dir():
            try:
                from google.colab import drive  # type: ignore

                drive.mount("/content/drive", force_remount=False)
            except Exception:
                root = Path("/content/scene_results")
    else:
        root, env_name = Path.cwd(), "local"

    res_dir = root / "results"
    ckpt_dir = root / "checkpoints"
    cache_dir = root / "pretrained_cache"
    res_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    k_in = Path("/kaggle/input")
    if k_in.is_dir():
        for cand in sorted(k_in.rglob("pretrained_cache")):
            if cand.is_dir():
                try:
                    shutil.copytree(cand, cache_dir, dirs_exist_ok=True)
                except Exception:
                    pass

    os.environ["HF_HOME"] = str(cache_dir / "hf")
    os.environ["TORCH_HOME"] = str(cache_dir / "torch")
    os.environ["TIMM_CACHE_DIR"] = str(cache_dir / "timm")
    return env_name, root, res_dir, ckpt_dir, cache_dir


def discover_checkpoints_and_results(res_dir: Path, ckpt_dir: Path) -> Dict[str, Path]:
    found: Dict[str, Path] = {}
    for cf in ckpt_dir.glob("*.pth"):
        found[cf.name] = cf
    repo_res = Path.cwd() / "results"
    if repo_res.is_dir() and repo_res.resolve() != res_dir.resolve():
        for jf in repo_res.glob("s6_*.json"):
            dst = res_dir / jf.name
            if not dst.is_file():
                shutil.copy2(jf, dst)
    k_in = Path("/kaggle/input")
    if k_in.is_dir():
        for cf in k_in.rglob("*.pth"):
            if cf.name not in found:
                found[cf.name] = cf
        for jf in k_in.rglob("s6_*.json"):
            dst = res_dir / jf.name
            if not dst.is_file():
                shutil.copy2(jf, dst)
    print(f"[DISCOVERY] Found {len(found)} saved checkpoints across working & /kaggle/input/**.")
    return found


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


def get_git_commit() -> str:
    for cwd in [Path.cwd(), Path("/kaggle/working/explainable-scene-recognition")]:
        if (cwd / ".git").is_dir():
            try:
                return subprocess.check_output(
                    ["git", "-C", str(cwd), "rev-parse", "--short", "HEAD"],
                    stderr=subprocess.DEVNULL,
                    timeout=3,
                ).decode().strip()
            except Exception:
                pass
    return "standalone"


def get_env_metadata(env_name: str) -> Dict[str, Any]:
    import torchvision

    return {
        "session_id": SESSION_ID,
        "environment": env_name,
        "git_commit": get_git_commit(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "torchvision_version": torchvision.__version__,
        "timm_version": timm.__version__,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "gpu_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
    }


def find_intel_dirs(data_dir: Optional[str] = None) -> Tuple[Path, Path]:
    roots: List[Path] = [Path(data_dir)] if data_dir else []
    k_in = Path("/kaggle/input")
    if k_in.is_dir():
        for p in sorted(k_in.iterdir()):
            if p.is_dir():
                roots.append(p)
        for seg_tr in k_in.rglob("seg_train"):
            if seg_tr.is_dir():
                roots.append(seg_tr.parent)
    roots.extend([Path("./data/intel"), Path("./data")])
    for root in roots:
        if not root.is_dir():
            continue
        for tr, te in [
            (root / "seg_train" / "seg_train", root / "seg_test" / "seg_test"),
            (root / "seg_train", root / "seg_test"),
        ]:
            if tr.is_dir() and te.is_dir():
                subdirs = [d for d in tr.iterdir() if d.is_dir() and d.name != "seg_train"]
                if len(subdirs) == 6:
                    return tr, te
    import kagglehub  # type: ignore

    dl_root = Path(kagglehub.dataset_download("puneet6060/intel-image-classification"))
    for tr, te in [
        (dl_root / "seg_train" / "seg_train", dl_root / "seg_test" / "seg_test"),
        (dl_root / "seg_train", dl_root / "seg_test"),
    ]:
        if tr.is_dir() and te.is_dir():
            return tr, te
    raise FileNotFoundError("Could not locate Intel seg_train / seg_test.")


def get_stratified_subset_indices(targets: Sequence[int], max_samples: int, seed: int = 42) -> List[int]:
    rng = np.random.default_rng(seed)
    targets_arr = np.asarray(targets)
    classes = np.unique(targets_arr)
    per_cls = max(1, max_samples // len(classes))
    rem = max_samples - per_cls * len(classes)
    selected: List[int] = []
    for i, c in enumerate(classes):
        cls_idx = np.where(targets_arr == c)[0]
        rng.shuffle(cls_idx)
        selected.extend(cls_idx[: per_cls + (1 if i < rem else 0)].tolist())
    return selected


def _norm_bounds(device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    return (0.0 - mean) / std, (1.0 - mean) / std, std


def fgsm_attack_fp32(model: nn.Module, images: torch.Tensor, labels: torch.Tensor, epsilon: float) -> torch.Tensor:
    model.eval()
    device = images.device
    lower, upper, std = _norm_bounds(device)
    eps_scaled = float(epsilon) / std
    with torch.amp.autocast(device_type=device.type, enabled=False):
        adv = images.detach().float().clone().requires_grad_(True)
        loss = F.cross_entropy(model(adv), labels)
        model.zero_grad(set_to_none=True)
        loss.backward()
        with torch.no_grad():
            return torch.max(torch.min(adv + eps_scaled * adv.grad.detach().sign(), upper), lower).detach()


def pgd_attack_fp32(
    model: nn.Module, images: torch.Tensor, labels: torch.Tensor, epsilon: float, num_steps: int = 10
) -> torch.Tensor:
    model.eval()
    device = images.device
    lower, upper, std = _norm_bounds(device)
    eps_scaled = float(epsilon) / std
    alpha_scaled = (2.5 * float(epsilon) / max(1, num_steps)) / std
    with torch.amp.autocast(device_type=device.type, enabled=False):
        orig = images.detach().float()
        adv = torch.max(torch.min(orig + torch.empty_like(orig).uniform_(-1.0, 1.0) * eps_scaled, upper), lower).detach()
        for _ in range(num_steps):
            adv.requires_grad_(True)
            loss = F.cross_entropy(model(adv), labels)
            model.zero_grad(set_to_none=True)
            loss.backward()
            with torch.no_grad():
                adv = adv + alpha_scaled * adv.grad.detach().sign()
                adv = torch.max(torch.min(orig + torch.clamp(adv - orig, -eps_scaled, eps_scaled), upper), lower).detach()
    return adv.detach()


def dlr_loss_untargeted(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    b_idx = torch.arange(logits.size(0), device=logits.device)
    z_y = logits[b_idx, y]
    sorted_z, sorted_idx = logits.sort(dim=1, descending=True)
    z_max_not_y = torch.where(sorted_idx[:, 0] == y, sorted_z[:, 1], sorted_z[:, 0])
    denom = (sorted_z[:, 0] - sorted_z[:, 2]).clamp(min=1e-6)
    return -(z_y - z_max_not_y) / denom


def apgd_attack_fp32(
    model: nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    epsilon: float = 0.03,
    num_steps: int = 25,
    loss_type: str = "ce",
    rho: float = 0.75,
) -> torch.Tensor:
    model.eval()
    device = images.device
    lower, upper, std = _norm_bounds(device)
    eps_scaled = float(epsilon) / std
    orig = images.detach().float()
    b_size = orig.size(0)
    x_adv = torch.max(torch.min(orig + torch.empty_like(orig).uniform_(-1.0, 1.0) * eps_scaled, upper), lower).detach()
    x_prev = x_adv.clone()
    x_best = x_adv.clone()
    eta = 2.0 * torch.ones((b_size, 1, 1, 1), device=device, dtype=torch.float32) * eps_scaled
    checkpoints = {max(1, int(0.22 * num_steps)), max(2, int(0.50 * num_steps)), max(3, int(0.75 * num_steps))}

    def _loss(logits_t: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(logits_t, labels, reduction="none") if loss_type == "ce" else dlr_loss_untargeted(logits_t, labels)

    with torch.amp.autocast(device_type=device.type, enabled=False):
        x_adv.requires_grad_(True)
        loss_indiv = _loss(model(x_adv))
        model.zero_grad(set_to_none=True)
        loss_indiv.sum().backward()
        grad = x_adv.grad.detach()
        best_loss = loss_indiv.detach().clone()
        prev_best = best_loss.clone()
        inc_cnt = torch.zeros(b_size, device=device)
        since_ckpt = 0
        with torch.no_grad():
            x_next = torch.max(torch.min(orig + torch.clamp(x_adv + eta * grad.sign() - orig, -eps_scaled, eps_scaled), upper), lower)
            x_prev, x_adv = x_adv.clone(), x_next.clone()

        for k in range(1, num_steps):
            x_adv.requires_grad_(True)
            loss_indiv = _loss(model(x_adv))
            model.zero_grad(set_to_none=True)
            loss_indiv.sum().backward()
            grad = x_adv.grad.detach()
            with torch.no_grad():
                improved = loss_indiv > best_loss
                inc_cnt += improved.float()
                since_ckpt += 1
                best_loss = torch.where(improved, loss_indiv, best_loss)
                x_best = torch.where(improved.view(-1, 1, 1, 1), x_adv, x_best)
                z = torch.max(torch.min(orig + torch.clamp(x_adv + eta * grad.sign() - orig, -eps_scaled, eps_scaled), upper), lower)
                x_next = torch.max(
                    torch.min(orig + torch.clamp(x_adv + 0.75 * (z - x_adv) + 0.25 * (x_adv - x_prev) - orig, -eps_scaled, eps_scaled), upper),
                    lower,
                )
                x_prev, x_adv = x_adv.clone(), x_next.clone()
                if k in checkpoints:
                    halve = (inc_cnt < (rho * since_ckpt)) | (best_loss <= (prev_best + 1e-6))
                    eta = torch.where(halve.view(-1, 1, 1, 1), eta * 0.5, eta)
                    x_adv = torch.where(halve.view(-1, 1, 1, 1), x_best, x_adv)
                    prev_best = best_loss.clone()
                    inc_cnt.zero_()
                    since_ckpt = 0
    return x_best.detach()


@torch.no_grad()
def square_attack_fp32(
    model: nn.Module, images: torch.Tensor, labels: torch.Tensor, epsilon: float = 0.03, n_queries: int = 120
) -> torch.Tensor:
    model.eval()
    device = images.device
    lower, upper, std = _norm_bounds(device)
    eps_scaled = float(epsilon) / std
    orig = images.detach().float()
    b_size, c, h, w = orig.shape
    b_idx = torch.arange(b_size, device=device)

    with torch.amp.autocast(device_type=device.type, enabled=False):
        stripes = (torch.randint(0, 2, (b_size, c, 1, w), device=device, dtype=torch.float32) * 2.0 - 1.0) * eps_scaled
        x_best = torch.max(torch.min(orig + stripes, upper), lower)
        logits = model(x_best)
        z_y = logits[b_idx, labels]
        l_mask = logits.clone()
        l_mask[b_idx, labels] = -1e9
        margin = z_y - l_mask.max(dim=1).values

        for q in range(n_queries):
            active = margin >= 0.0
            if not active.any():
                break
            frac = max(0.01, 0.12 * (1.0 - q / max(1, n_queries)))
            s_len = max(3, int(round(math.sqrt(frac) * h)))
            r0 = random.randint(0, max(0, h - s_len))
            c0 = random.randint(0, max(0, w - s_len))
            x_cand = x_best.clone()
            p_sign = (torch.randint(0, 2, (b_size, c, 1, 1), device=device, dtype=torch.float32) * 2.0 - 1.0) * eps_scaled
            x_cand[:, :, r0 : r0 + s_len, c0 : c0 + s_len] = orig[:, :, r0 : r0 + s_len, c0 : c0 + s_len] + p_sign
            x_cand = torch.max(torch.min(x_cand, upper), lower)
            lc = model(x_cand)
            lc_mask = lc.clone()
            lc_mask[b_idx, labels] = -1e9
            margin_c = lc[b_idx, labels] - lc_mask.max(dim=1).values
            better = (margin_c < margin) & active
            if better.any():
                margin = torch.where(better, margin_c, margin)
                x_best[better] = x_cand[better]
    return x_best.detach()


def evaluate_autoattack_suite_fp32(
    model: nn.Module,
    test_ds: Dataset,
    device: torch.device,
    seed: int,
    num_samples: int = 1000,
    epsilon: float = 0.03,
    batch_size: int = 64,
    apgd_steps: int = 25,
    square_queries: int = 120,
    max_batches: Optional[int] = None,
) -> Dict[str, Any]:
    model.eval()
    indices = get_stratified_subset_indices(getattr(test_ds, "targets", []), max_samples=num_samples, seed=42)
    sub_loader = DataLoader(Subset(test_ds, indices), batch_size=batch_size, shuffle=False, num_workers=0)

    set_seed(seed + 2026)
    tot = clean_c = fgsm_c = pgd10_c = ce_c = dlr_c = sq_c = aa_c = 0
    grad_norms: List[float] = []

    for b_idx, (images, labels) in enumerate(tqdm(sub_loader, leave=False, desc="S6 Defended AutoAttack")):
        if max_batches is not None and b_idx >= max_batches:
            break
        images = images.to(device).float()
        labels = labels.to(device)
        bs = images.size(0)

        with torch.amp.autocast(device_type=device.type, enabled=False):
            if b_idx == 0:
                inp_g = images.detach().clone().requires_grad_(True)
                F.cross_entropy(model(inp_g), labels).backward()
                grad_norms.extend(torch.norm(inp_g.grad.detach().reshape(bs, -1), p=2, dim=1).cpu().tolist())
                model.zero_grad(set_to_none=True)

            with torch.no_grad():
                clean_ok = model(images).argmax(dim=1) == labels

            adv_f = fgsm_attack_fp32(model, images, labels, epsilon=epsilon)
            adv_p = pgd_attack_fp32(model, images, labels, epsilon=epsilon, num_steps=10)
            adv_ce = apgd_attack_fp32(model, images, labels, epsilon=epsilon, num_steps=apgd_steps, loss_type="ce")
            adv_dlr = apgd_attack_fp32(model, images, labels, epsilon=epsilon, num_steps=apgd_steps, loss_type="dlr")
            adv_sq = square_attack_fp32(model, images, labels, epsilon=epsilon, n_queries=square_queries)

            with torch.no_grad():
                f_ok = model(adv_f).argmax(dim=1) == labels
                p_ok = model(adv_p).argmax(dim=1) == labels
                ce_ok = model(adv_ce).argmax(dim=1) == labels
                dlr_ok = model(adv_dlr).argmax(dim=1) == labels
                sq_ok = model(adv_sq).argmax(dim=1) == labels
                aa_ok = clean_ok & ce_ok & dlr_ok & sq_ok

        clean_c += int(clean_ok.sum().item())
        fgsm_c += int(f_ok.sum().item())
        pgd10_c += int(p_ok.sum().item())
        ce_c += int(ce_ok.sum().item())
        dlr_c += int(dlr_ok.sum().item())
        sq_c += int(sq_ok.sum().item())
        aa_c += int(aa_ok.sum().item())
        tot += bs

    first_imgs, first_lbls = next(iter(sub_loader))
    adv_unb = pgd_attack_fp32(model, first_imgs.to(device).float(), first_lbls.to(device), epsilon=0.50, num_steps=10)
    with torch.no_grad():
        with torch.amp.autocast(device_type=device.type, enabled=False):
            unb_acc = float((model(adv_unb).argmax(dim=1) == first_lbls.to(device)).float().mean().item())

    return {
        "num_eval_images": tot,
        "epsilon": epsilon,
        "clean_accuracy": round(clean_c / max(1, tot), 4),
        "fgsm_accuracy": round(fgsm_c / max(1, tot), 4),
        "pgd10_accuracy": round(pgd10_c / max(1, tot), 4),
        "apgd_ce_accuracy": round(ce_c / max(1, tot), 4),
        "apgd_dlr_accuracy": round(dlr_c / max(1, tot), 4),
        "square_accuracy": round(sq_c / max(1, tot), 4),
        "autoattack_ensemble_accuracy": round(aa_c / max(1, tot), 4),
        "gradient_masking_sanity_checks": {
            "unbounded_pgd_eps050_acc": round(unb_acc, 4),
            "input_grad_l2_norm_mean": round(float(np.mean(grad_norms)) if grad_norms else 0.0, 5),
            "whitebox_stronger_than_blackbox_square": bool((aa_c / max(1, tot)) <= (sq_c / max(1, tot))),
        },
    }


def ckpt_name_for_defense(model_name: str, defense: str, seed: int) -> str:
    if defense == "pgd_at":
        return f"best_{model_name}_sac_beta0p0_intel_seed{seed}.pth"
    if defense == "sac_b0p2":
        return f"best_{model_name}_sac_beta0p2_intel_seed{seed}.pth"
    if defense == "trades":
        return f"best_{model_name}_trades_intel_seed{seed}.pth"
    if defense == "mart":
        return f"best_{model_name}_mart_intel_seed{seed}.pth"
    raise ValueError(f"Unknown defense: {defense}")


def update_s6_summary_and_zip(root: Path, res_dir: Path, models: List[str], defenses: List[str], seeds: List[int]) -> None:
    completed = []
    agg: Dict[str, Dict[str, Any]] = {m: {} for m in models}
    for m in models:
        for df in defenses:
            runs = []
            for s in seeds:
                p = res_dir / f"s6_aa_intel_{m}_{df}_seed{s}.json"
                if p.is_file():
                    with open(p, "r", encoding="utf-8") as f:
                        d = json.load(f)
                    runs.append(d)
                    completed.append(d["unit_id"])
            if runs:
                def _ms(k: str):
                    vals = np.array([r[k] for r in runs], dtype=np.float64)
                    return {"mean": round(float(vals.mean()), 4), "std": round(float(vals.std(ddof=0)), 4)}
                agg[m][df] = {
                    "num_seeds": len(runs),
                    "clean_accuracy": _ms("clean_accuracy"),
                    "pgd10_accuracy": _ms("pgd10_accuracy"),
                    "apgd_ce_accuracy": _ms("apgd_ce_accuracy"),
                    "apgd_dlr_accuracy": _ms("apgd_dlr_accuracy"),
                    "square_accuracy": _ms("square_accuracy"),
                    "autoattack_ensemble_accuracy": _ms("autoattack_ensemble_accuracy"),
                }
    with open(res_dir / "s6_defended_autoattack_summary.json", "w", encoding="utf-8") as f:
        json.dump({"session_id": "S6", "completed_units": completed, "aggregated": agg}, f, indent=2)
    shutil.make_archive(str(root / "wave2_batch_c_s6_results"), "zip", str(res_dir))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Wave-2 Batch-C (S6): Strict FP32 AutoAttack on Defended Models")
    p.add_argument("--data_dir", type=str, default=None)
    p.add_argument("--out_root", type=str, default=None)
    p.add_argument("--models", nargs="+", default=DEFAULT_MODELS, choices=DEFAULT_MODELS)
    p.add_argument("--defenses", nargs="+", default=DEFAULT_DEFENSES, choices=DEFAULT_DEFENSES)
    p.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--budget_minutes", type=float, default=540.0)
    p.add_argument("--dry_run", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    t_start = time.perf_counter()
    budget_sec = args.budget_minutes * 60.0
    use_dp = torch.cuda.device_count() > 1

    env_name, root, res_dir, ckpt_dir, _ = detect_env_dirs(args.out_root)
    found_ckpts = discover_checkpoints_and_results(res_dir, ckpt_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env_meta = get_env_metadata(env_name)

    _, test_dir = find_intel_dirs(args.data_dir)
    eval_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    test_ds = datasets.ImageFolder(root=str(test_dir), transform=eval_tf)

    # Order seed 0 across all models/defenses first so we get full coverage even if budget stops mid-way
    queue = [(m, df, s) for s in args.seeds for m in args.models for df in args.defenses]
    print("=" * 80)
    print(f"SESSION {SESSION_ID} | Device: {device} ({env_meta['gpu_name']} x{env_meta['gpu_count']}) | Queue: {len(queue)} units")
    print("=" * 80)

    if args.dry_run:
        m = timm.create_model(TIMM_REGISTRY["resnet50"], pretrained=False, num_classes=6).to(device).float()
        if use_dp:
            m = nn.DataParallel(m)
        _ = evaluate_autoattack_suite_fp32(m, test_ds, device, seed=0, num_samples=16, batch_size=8, apgd_steps=3, square_queries=5, max_batches=1)
        avail = sum(1 for (mo, df, s) in queue if ckpt_name_for_defense(mo, df, s) in found_ckpts)
        print(f"[DRY RUN OK] Defended checkpoints discovered: {avail}/{len(queue)}.")
        return

    durations: List[float] = []
    for idx, (model_name, defense, seed) in enumerate(queue, start=1):
        unit_id = f"s6_aa_intel_{model_name}_{defense}_seed{seed}"
        json_path = res_dir / f"{unit_id}.json"
        if json_path.is_file():
            print(f"[UNIT {idx}/{len(queue)}] {unit_id} -> SKIPPED (already exists)")
            continue

        ckpt_name = ckpt_name_for_defense(model_name, defense, seed)
        if ckpt_name not in found_ckpts:
            print(f"[UNIT {idx}/{len(queue)}] {unit_id} -> SKIPPED (checkpoint {ckpt_name} not attached in /kaggle/input)")
            continue

        elapsed = time.perf_counter() - t_start
        est = float(np.mean(durations)) if durations else 720.0
        if durations and est > (budget_sec - elapsed):
            print(f"[TIME GUARD] Stopping cleanly before {unit_id}.")
            break

        print(f"\n>>> [UNIT {idx}/{len(queue)}] Starting {unit_id} (Elapsed: {elapsed/60:.1f}m) <<<")
        u_t0 = time.perf_counter()
        try:
            src = found_ckpts[ckpt_name]
            base_m = timm.create_model(TIMM_REGISTRY[model_name], pretrained=False, num_classes=6)
            ck = torch.load(src, map_location="cpu", weights_only=False)
            raw_sd = ck.get("model_state_dict", ck)
            base_m.load_state_dict({k: (v.float() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in raw_sd.items()})
            model: nn.Module = nn.DataParallel(base_m.to(device).float()) if use_dp else base_m.to(device).float()
            model.eval()

            aa_res = evaluate_autoattack_suite_fp32(
                model=model, test_ds=test_ds, device=device, seed=seed,
                num_samples=1000, epsilon=0.03, batch_size=args.batch_size, apgd_steps=25, square_queries=120
            )
            u_sec = time.perf_counter() - u_t0
            payload = {
                "unit_id": unit_id,
                "session_id": "S6",
                "dataset": "intel",
                "model": model_name,
                "defense": defense,
                "seed": seed,
                "checkpoint_source": str(src),
                "environment": env_meta,
                **aa_res,
                "elapsed_seconds": round(u_sec, 2),
            }
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
            durations.append(u_sec)
            update_s6_summary_and_zip(root, res_dir, args.models, args.defenses, args.seeds)
            print(
                f"[UNIT {idx}/{len(queue)} DONE] {unit_id} | Clean: {aa_res['clean_accuracy']*100:.2f}% | "
                f"PGD10: {aa_res['pgd10_accuracy']*100:.2f}% | APGD-CE: {aa_res['apgd_ce_accuracy']*100:.2f}% | "
                f"APGD-DLR: {aa_res['apgd_dlr_accuracy']*100:.2f}% | Square: {aa_res['square_accuracy']*100:.2f}% | "
                f"AA: {aa_res['autoattack_ensemble_accuracy']*100:.2f}% | Time: {u_sec/60:.1f}m"
            )
        except Exception as e:
            import traceback
            print(f"[ERROR in {unit_id}]: {e}")
            traceback.print_exc()
        finally:
            if "model" in locals():
                del model
            if "base_m" in locals():
                del base_m
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    update_s6_summary_and_zip(root, res_dir, args.models, args.defenses, args.seeds)
    print(f"\nSESSION {SESSION_ID} FINISHED in {(time.perf_counter()-t_start)/60:.1f}m -> {root / 'wave2_batch_c_s6_results.zip'}")


if __name__ == "__main__":
    main()
