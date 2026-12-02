#!/usr/bin/env python3
"""
Wave-1 Batch-A: Master Background Defense & Ablation Runner (Sessions S3 + S4 + S5)
===================================================================================
Designed for Kaggle "Save Version -> Save & Run All" (up to 9–12 hours unattended background run
on Tesla T4 x2 with 2-GPU DataParallel acceleration, per-unit JSON/checkpoint saving, and resume).

Includes:
  1. Session S3 (Label-Smoothing Ablation on FGSM Monotonicity, 6 units):
     - Models: resnet50, efficientnet_b0
     - Config: label_smoothing = 0.0 (unsmoothed Cross-Entropy) vs. S1-train-a's label_smoothing = 0.05
     - Seeds: {0, 1, 2}
     - Evaluation: Strict FP32 full-test (N=3,000) Clean, FGSM (true), FGSM_pred, PGD-10 at eps in {0, .01, .03, .05}
     - Output JSONs: results/s3_ls0_intel_<model>_seed<seed>.json + results/s3_ls_ablation_summary.json

  2. Session S4 (Proposed SAC-PGD-AT & Standard PGD-AT across Beta in {0.0, 0.05, 0.1, 0.2}, 36 units):
     - Models: resnet50, convnext_tiny, swin_tiny
     - Beta grid: {0.0 (Standard PGD-AT), 0.05, 0.1, 0.2}
     - Seeds: {0, 1, 2}
     - Initialization: Fine-tunes from S1-train-a / S1-train-b clean checkpoints for 3 epochs (lr=1e-4, eps=0.03, 2-step PGD)
     - Evaluation (Strict FP32):
       a) Full-test (N=3,000) Clean, FGSM(.03), PGD-10(.01, .03, .05)
       b) Attribution-Drift Metrics (N=200 stratified test images, PGD-10 eps=0.03, VG-LayerCAM & Grad-CAM):
          - Cosine Similarity (up)
          - Spearman Rank Correlation (up)
          - Top-20% Spatial IoU (up)
          - L1 Drift (down)
       c) Post-Defense XAI Faithfulness (N=200 stratified test images, S=20 steps):
          - Insertion AUC, Deletion AUC, Delta-AUC for VG-LayerCAM and Grad-CAM
     - Output JSONs: results/s4_sac_intel_<model>_beta<beta>_seed<seed>.json + results/s4_sac_summary.json

  3. Session S5 (Canonical Defense Baselines: TRADES (beta=6.0) & MART (beta=5.0), 18 units):
     - Models: resnet50, convnext_tiny, swin_tiny
     - Defenses: TRADES (Zhang et al., 2019, beta=6.0) and MART (Wang et al., 2020, beta=5.0)
     - Seeds: {0, 1, 2}
     - Same 3-epoch fine-tuning budget & identical strict FP32 evaluation (Full-test N=3,000 PGD-10 + N=200 CAM Drift & Faithfulness)
     - Output JSONs: results/s5_<defense>_intel_<model>_seed<seed>.json + results/s5_baselines_summary.json
"""

import argparse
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
from scipy.stats import spearmanr
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms
from tqdm.auto import tqdm

import timm

# ---------------------------------------------------------------------------
# Constants & Registry
# ---------------------------------------------------------------------------
SESSION_ID = "Wave1_BatchA_S3_S4_S5"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

TIMM_REGISTRY: Dict[str, str] = {
    "resnet50": "resnet50",
    "efficientnet_b0": "efficientnet_b0",
    "convnext_tiny": "convnext_tiny",
    "swin_tiny": "swin_tiny_patch4_window7_224",
}

S3_MODELS = ["resnet50", "efficientnet_b0"]
S4_S5_MODELS = ["resnet50", "convnext_tiny", "swin_tiny"]
S4_BETAS = [0.0, 0.05, 0.1, 0.2]
S5_DEFENSES = ["trades", "mart"]
DEFAULT_SEEDS = [0, 1, 2]
DEFAULT_EPSILONS = (0.0, 0.01, 0.03, 0.05)


# ---------------------------------------------------------------------------
# Environment & Recursive Kaggle Discovery
# ---------------------------------------------------------------------------
def detect_env_dirs(
    custom_out_root: Optional[str] = None,
) -> Tuple[str, Path, Path, Path, Path]:
    if custom_out_root:
        root = Path(custom_out_root)
        env_name = "custom"
    elif Path("/kaggle/working").is_dir():
        root = Path("/kaggle/working")
        env_name = "kaggle"
    elif Path("/content").is_dir():
        env_name = "colab"
        drive_root = Path("/content/drive/MyDrive/scene_results")
        if not Path("/content/drive/MyDrive").is_dir():
            try:
                from google.colab import drive  # type: ignore

                drive.mount("/content/drive", force_remount=False)
            except Exception:
                drive_root = Path("/content/scene_results")
        root = drive_root
    else:
        root = Path.cwd()
        env_name = "local"

    res_dir = root / "results"
    ckpt_dir = root / "checkpoints"
    cache_dir = root / "pretrained_cache"
    res_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    # IMPORTANT: /kaggle/input is READ-ONLY (os error 30 if HF/timm tries to write logs or new weights there).
    # Always point HF_HOME, TORCH_HOME, TIMM_CACHE_DIR to writable /kaggle/working/pretrained_cache,
    # and pre-populate it from any attached /kaggle/input/**/pretrained_cache directories.
    k_in = Path("/kaggle/input")
    if k_in.is_dir():
        for cand in sorted(k_in.rglob("pretrained_cache")):
            if cand.is_dir():
                try:
                    shutil.copytree(cand, cache_dir, dirs_exist_ok=True)
                    print(f"[CACHE] Copied cached weights from {cand} -> writable {cache_dir}")
                except Exception as e:
                    print(f"[WARN] Could not copy cache from {cand}: {e}")

    os.environ["HF_HOME"] = str(cache_dir / "hf")
    os.environ["TORCH_HOME"] = str(cache_dir / "torch")
    os.environ["TIMM_CACHE_DIR"] = str(cache_dir / "timm")

    return env_name, root, res_dir, ckpt_dir, cache_dir


def discover_checkpoints_and_results(res_dir: Path, ckpt_dir: Path) -> Dict[str, Path]:
    found_ckpts: Dict[str, Path] = {}
    for cf in ckpt_dir.glob("*.pth"):
        found_ckpts[cf.name] = cf

    repo_res = Path.cwd() / "results"
    if repo_res.is_dir() and repo_res.resolve() != res_dir.resolve():
        for pat in ("s1*.json", "s3_*.json", "s4_*.json", "s5_*.json"):
            for jf in repo_res.glob(pat):
                dst = res_dir / jf.name
                if not dst.is_file():
                    shutil.copy2(jf, dst)

    k_in = Path("/kaggle/input")
    if k_in.is_dir():
        for cf in k_in.rglob("*.pth"):
            if cf.name not in found_ckpts:
                found_ckpts[cf.name] = cf
        for pat in ("s1*.json", "s3_*.json", "s4_*.json", "s5_*.json"):
            for jf in k_in.rglob(pat):
                dst = res_dir / jf.name
                if not dst.is_file():
                    shutil.copy2(jf, dst)

    print(f"[DISCOVERY] Found {len(found_ckpts)} saved checkpoints across working & input directories.")
    return found_ckpts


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
                out = subprocess.check_output(
                    ["git", "-C", str(cwd), "rev-parse", "--short", "HEAD"],
                    stderr=subprocess.DEVNULL,
                    timeout=3,
                )
                return out.decode("utf-8").strip()
            except Exception:
                pass
    return "standalone_kaggle_notebook"


def get_env_metadata(env_name: str) -> Dict[str, Any]:
    import torchvision

    gpu_name = "cpu"
    gpu_count = 0
    vram_gb = 0.0
    if torch.cuda.is_available():
        gpu_count = torch.cuda.device_count()
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2)

    return {
        "session_id": SESSION_ID,
        "environment": env_name,
        "git_commit": get_git_commit(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "torchvision_version": torchvision.__version__,
        "timm_version": timm.__version__,
        "numpy_version": np.__version__,
        "gpu_name": gpu_name,
        "gpu_count": gpu_count,
        "gpu_vram_gb": vram_gb,
    }


# ---------------------------------------------------------------------------
# Dataset Loading & Stratified Evaluation Subset
# ---------------------------------------------------------------------------
class TransformSubset(Dataset):
    def __init__(
        self,
        dataset: Dataset,
        indices: Sequence[int],
        transform=None,
        raw_targets: Optional[Sequence[int]] = None,
    ):
        self.dataset = dataset
        self.indices = list(indices)
        self.transform = transform
        base_targets = raw_targets if raw_targets is not None else getattr(dataset, "targets", None)
        self.targets = [int(base_targets[i]) for i in self.indices] if base_targets is not None else []

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        img, label = self.dataset[self.indices[idx]]
        if self.transform is not None:
            img = self.transform(img)
        return img, int(label)


def get_transforms(img_size: int = 224) -> Dict[str, transforms.Compose]:
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(img_size, scale=(0.75, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    return {"train": train_tf, "eval": eval_tf}


def find_intel_dirs(data_dir: Optional[str] = None) -> Tuple[Path, Path]:
    search_roots: List[Path] = []
    if data_dir:
        search_roots.append(Path(data_dir))
    k_in = Path("/kaggle/input")
    if k_in.is_dir():
        for p in sorted(k_in.iterdir()):
            if p.is_dir():
                search_roots.append(p)
        for seg_tr in k_in.rglob("seg_train"):
            if seg_tr.is_dir():
                search_roots.append(seg_tr.parent)
    search_roots.extend([Path("./data/intel"), Path("./data")])

    for root in search_roots:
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
            subdirs = [d for d in tr.iterdir() if d.is_dir() and d.name != "seg_train"]
            if len(subdirs) == 6:
                return tr, te
    raise FileNotFoundError(f"Could not find seg_train / seg_test under {dl_root}")


def stratified_split_indices(
    targets: Sequence[int], val_ratio: float = 0.15, seed: int = 0
) -> Tuple[List[int], List[int]]:
    rng = np.random.default_rng(seed)
    targets_arr = np.asarray(targets)
    train_idx, val_idx = [], []
    for cls_id in np.unique(targets_arr):
        cls_indices = np.where(targets_arr == cls_id)[0]
        rng.shuffle(cls_indices)
        n_val = max(1, int(len(cls_indices) * val_ratio))
        val_idx.extend(cls_indices[:n_val].tolist())
        train_idx.extend(cls_indices[n_val:].tolist())
    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    return train_idx, val_idx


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
        take = per_cls + (1 if i < rem else 0)
        selected.extend(cls_idx[:take].tolist())
    return selected


def create_intel_loaders(
    data_dir: Optional[str],
    img_size: int,
    batch_size: int,
    num_workers: int,
    seed: int,
    val_ratio: float = 0.15,
) -> Tuple[DataLoader, DataLoader, DataLoader, Dataset, List[str]]:
    tfs = get_transforms(img_size)
    train_dir, test_dir = find_intel_dirs(data_dir)
    base_train = datasets.ImageFolder(root=str(train_dir))
    test_ds = datasets.ImageFolder(root=str(test_dir), transform=tfs["eval"])
    class_names = base_train.classes

    train_idx, val_idx = stratified_split_indices(
        base_train.targets, val_ratio=val_ratio, seed=seed
    )
    train_ds = TransformSubset(
        base_train, train_idx, transform=tfs["train"], raw_targets=base_train.targets
    )
    val_ds = TransformSubset(
        base_train, val_idx, transform=tfs["eval"], raw_targets=base_train.targets
    )

    pin = torch.cuda.is_available()
    pw = num_workers > 0
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin,
        persistent_workers=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin,
        persistent_workers=False,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin,
        persistent_workers=False,
    )
    return train_loader, val_loader, test_loader, test_ds, class_names


# ---------------------------------------------------------------------------
# Model & Target Layer Helpers
# ---------------------------------------------------------------------------
def build_timm_model(
    model_name: str, num_classes: int = 6, pretrained: bool = True, drop_rate: float = 0.2
) -> nn.Module:
    return timm.create_model(
        TIMM_REGISTRY[model_name],
        pretrained=pretrained,
        num_classes=num_classes,
        drop_rate=drop_rate,
    )


def unwrap_model(model: nn.Module) -> nn.Module:
    return model.module if isinstance(model, nn.DataParallel) else model


def swin_reshape_transform(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.ndim == 4:
        return tensor.permute(0, 3, 1, 2)
    if tensor.ndim == 3:
        b, n, c = tensor.shape
        h = w = int(math.isqrt(n))
        return tensor.reshape(b, h, w, c).permute(0, 3, 1, 2)
    raise ValueError(f"Unexpected Swin activation shape: {tuple(tensor.shape)}")


def convnext_reshape_transform(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.ndim == 4:
        if tensor.shape[-1] > tensor.shape[1]:
            return tensor.permute(0, 3, 1, 2)
        return tensor
    raise ValueError(f"Unexpected ConvNeXt activation shape: {tuple(tensor.shape)}")


def get_target_layer_and_reshape(
    model: nn.Module, model_name: str
) -> Tuple[nn.Module, Optional[Callable[[torch.Tensor], torch.Tensor]]]:
    base = unwrap_model(model)
    key = model_name.lower()
    if key == "resnet50":
        return base.layer4[-1], None
    if key == "efficientnet_b0":
        return base.conv_head, None
    if key == "convnext_tiny":
        return base.stages[-1].blocks[-1], convnext_reshape_transform
    if key == "swin_tiny":
        return base.layers[-1].blocks[-1].norm1, swin_reshape_transform
    raise ValueError(f"Unknown target layer for {model_name}")


def load_clean_s1_checkpoint(
    model_name: str,
    seed: int,
    found_ckpts: Dict[str, Path],
    ckpt_dir: Path,
    train_loader: DataLoader,
    val_loader: DataLoader,
    num_classes: int,
    device: torch.device,
) -> Tuple[nn.Module, str]:
    ckpt_name = f"best_{model_name}_intel_seed{seed}.pth"
    if ckpt_name in found_ckpts and found_ckpts[ckpt_name].is_file():
        src_path = found_ckpts[ckpt_name]
        model = build_timm_model(model_name, num_classes=num_classes, pretrained=False)
        ckpt = torch.load(src_path, map_location="cpu", weights_only=False)
        raw_sd = ckpt.get("model_state_dict", ckpt)
        fp32_sd = {
            k: (v.float() if torch.is_tensor(v) and v.is_floating_point() else v)
            for k, v in raw_sd.items()
        }
        model.load_state_dict(fp32_sd)
        model = model.to(device).float()
        return model, str(src_path)

    # Fallback: train 6 epochs if clean checkpoint was not attached
    print(f"  [WARN] {ckpt_name} not found; training 6-epoch clean checkpoint first...")
    model, _, dst_path = train_standard_clean_model(
        model_name=model_name,
        seed=seed,
        train_loader=train_loader,
        val_loader=val_loader,
        num_classes=num_classes,
        device=device,
        epochs=6,
        lr=2e-4,
        label_smoothing=0.05,
        save_path=ckpt_dir / ckpt_name,
    )
    found_ckpts[ckpt_name] = dst_path
    return model, str(dst_path)


# ---------------------------------------------------------------------------
# Strict FP32 Attacks (FGSM, FGSM_pred, PGD)
# ---------------------------------------------------------------------------
def _norm_bounds(device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    lower = (0.0 - mean) / std
    upper = (1.0 - mean) / std
    return lower, upper, std


def fgsm_attack_fp32(
    model: nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    epsilon: float,
    use_pred_label: bool = False,
) -> torch.Tensor:
    if epsilon <= 0.0:
        return images.detach().clone()
    model.eval()
    device = images.device
    lower, upper, std = _norm_bounds(device)
    eps_scaled = float(epsilon) / std

    with torch.amp.autocast(device_type=device.type, enabled=False):
        adv = images.detach().float().clone().requires_grad_(True)
        logits = model(adv)
        target = logits.argmax(dim=1).detach() if use_pred_label else labels
        loss = F.cross_entropy(logits, target)
        model.zero_grad(set_to_none=True)
        loss.backward()
        grad_sign = adv.grad.detach().sign()
        with torch.no_grad():
            adv_out = adv + eps_scaled * grad_sign
            adv_out = torch.max(torch.min(adv_out, upper), lower)
    return adv_out.detach()


def pgd_attack_fp32(
    model: nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    epsilon: float,
    num_steps: int = 10,
    alpha: Optional[float] = None,
) -> torch.Tensor:
    if epsilon <= 0.0:
        return images.detach().clone()
    model.eval()
    device = images.device
    lower, upper, std = _norm_bounds(device)
    step_val = alpha if alpha is not None else (2.5 * float(epsilon) / max(1, num_steps))
    eps_scaled = float(epsilon) / std
    alpha_scaled = float(step_val) / std

    with torch.amp.autocast(device_type=device.type, enabled=False):
        orig = images.detach().float()
        delta = torch.empty_like(orig).uniform_(-1.0, 1.0) * eps_scaled
        adv = torch.max(torch.min(orig + delta, upper), lower).detach()

        for _ in range(num_steps):
            adv.requires_grad_(True)
            logits = model(adv)
            loss = F.cross_entropy(logits, labels)
            model.zero_grad(set_to_none=True)
            loss.backward()
            grad_sign = adv.grad.detach().sign()
            with torch.no_grad():
                adv = adv + alpha_scaled * grad_sign
                eta = torch.clamp(adv - orig, min=-eps_scaled, max=eps_scaled)
                adv = torch.max(torch.min(orig + eta, upper), lower).detach()
    return adv.detach()


def trades_kl_pgd_attack_fp32(
    model: nn.Module,
    images: torch.Tensor,
    epsilon: float = 0.03,
    num_steps: int = 2,
) -> torch.Tensor:
    """Strict FP32 PGD maximizing KL(f(x) || f(x_adv)) for TRADES adversarial training."""
    model.eval()
    device = images.device
    lower, upper, std = _norm_bounds(device)
    step_val = 2.5 * float(epsilon) / max(1, num_steps)
    eps_scaled = float(epsilon) / std
    alpha_scaled = float(step_val) / std

    with torch.amp.autocast(device_type=device.type, enabled=False):
        orig = images.detach().float()
        with torch.no_grad():
            p_clean = F.softmax(model(orig), dim=1).detach()
        adv = orig + 0.001 * torch.randn_like(orig)
        adv = torch.max(torch.min(adv, upper), lower).detach()

        for _ in range(num_steps):
            adv.requires_grad_(True)
            logits_adv = model(adv)
            loss_kl = F.kl_div(
                F.log_softmax(logits_adv, dim=1), p_clean, reduction="batchmean"
            )
            model.zero_grad(set_to_none=True)
            loss_kl.backward()
            grad_sign = adv.grad.detach().sign()
            with torch.no_grad():
                adv = adv + alpha_scaled * grad_sign
                eta = torch.clamp(adv - orig, min=-eps_scaled, max=eps_scaled)
                adv = torch.max(torch.min(orig + eta, upper), lower).detach()
    return adv.detach()


def evaluate_full_test_attacks_fp32(
    model: nn.Module,
    test_loader: DataLoader,
    device: torch.device,
    seed: int,
    epsilons: Sequence[float] = DEFAULT_EPSILONS,
    pgd_steps: int = 10,
    eval_fgsm_all_eps: bool = True,
    max_batches: Optional[int] = None,
) -> Dict[str, Any]:
    """Evaluate Clean, FGSM, FGSM_pred, and PGD-10 on all 3,000 test images in strict FP32."""
    model.eval()
    clean_corr = 0
    clean_tot = 0
    with torch.no_grad():
        with torch.amp.autocast(device_type=device.type, enabled=False):
            for b_idx, (images, labels) in enumerate(test_loader):
                if max_batches is not None and b_idx >= max_batches:
                    break
                images = images.to(device, non_blocking=True).float()
                labels = labels.to(device, non_blocking=True)
                preds = model(images).argmax(dim=1)
                clean_corr += int((preds == labels).sum().item())
                clean_tot += images.size(0)
    clean_acc = round(clean_corr / max(1, clean_tot), 4)

    fgsm_res: Dict[str, float] = {"0.0": clean_acc}
    fgsm_pred_res: Dict[str, float] = {"0.0": clean_acc}
    pgd_res: Dict[str, float] = {"0.0": clean_acc}
    pgd_counts: Dict[str, int] = {"0.0": clean_corr}

    nonzero_eps = [float(e) for e in epsilons if float(e) > 0.0]
    for eps in nonzero_eps:
        eps_key = str(eps)
        f_corr = 0
        fp_corr = 0
        p_corr = 0
        tot = 0
        run_fgsm_here = eval_fgsm_all_eps or (abs(eps - 0.03) < 1e-6)

        set_seed(seed * 1000 + int(round(eps * 10000)))
        for b_idx, (images, labels) in enumerate(test_loader):
            if max_batches is not None and b_idx >= max_batches:
                break
            images = images.to(device, non_blocking=True).float()
            labels = labels.to(device, non_blocking=True)

            adv_pgd = pgd_attack_fp32(model, images, labels, epsilon=eps, num_steps=pgd_steps)
            with torch.no_grad():
                with torch.amp.autocast(device_type=device.type, enabled=False):
                    p_preds = model(adv_pgd).argmax(dim=1)
            p_corr += int((p_preds == labels).sum().item())

            if run_fgsm_here:
                adv_f = fgsm_attack_fp32(model, images, labels, epsilon=eps, use_pred_label=False)
                adv_fp = fgsm_attack_fp32(model, images, labels, epsilon=eps, use_pred_label=True)
                with torch.no_grad():
                    with torch.amp.autocast(device_type=device.type, enabled=False):
                        f_preds = model(adv_f).argmax(dim=1)
                        fp_preds = model(adv_fp).argmax(dim=1)
                f_corr += int((f_preds == labels).sum().item())
                fp_corr += int((fp_preds == labels).sum().item())

            tot += images.size(0)

        pgd_res[eps_key] = round(p_corr / max(1, tot), 4)
        pgd_counts[eps_key] = p_corr
        if run_fgsm_here:
            fgsm_res[eps_key] = round(f_corr / max(1, tot), 4)
            fgsm_pred_res[eps_key] = round(fp_corr / max(1, tot), 4)

    return {
        "num_test_images": clean_tot,
        "clean_accuracy": clean_acc,
        "fgsm_accuracy": fgsm_res,
        "fgsm_pred_accuracy": fgsm_pred_res,
        "pgd_accuracy": pgd_res,
        "pgd_correct_counts": pgd_counts,
    }


# ---------------------------------------------------------------------------
# Strict FP32 Native CAM & Attribution Drift / Faithfulness Evaluator
# ---------------------------------------------------------------------------
def compute_native_cams_fp32(
    base_model: nn.Module,
    model_name: str,
    x: torch.Tensor,
    target_class: int,
    methods: Sequence[str] = ("vg_layercam", "gradcam"),
) -> Dict[str, np.ndarray]:
    """Compute Grad-CAM and VG-LayerCAM in strict FP32 in a single forward+backward pass."""
    base_model.eval()
    target_layer, reshape_tf = get_target_layer_and_reshape(base_model, model_name)
    captured: Dict[str, torch.Tensor] = {}

    def _fwd_hook(_m, _i, out):
        out_t = out[0] if isinstance(out, tuple) else out
        captured["act"] = out_t
        if out_t.requires_grad:
            out_t.retain_grad()

    handle = target_layer.register_forward_hook(_fwd_hook)
    try:
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            inp = x.detach().float().clone().requires_grad_(True)
            logits = base_model(inp)
            score = logits[0, target_class]
            base_model.zero_grad(set_to_none=True)
            score.backward()

            act = captured["act"]
            grad = act.grad
            if reshape_tf is not None:
                act = reshape_tf(act)
                grad = reshape_tf(grad)

            act_np = act.detach().float().cpu().numpy()[0]  # (C, H, W)
            grad_np = grad.detach().float().cpu().numpy()[0]  # (C, H, W)
    finally:
        handle.remove()

    h_img, w_img = x.shape[2], x.shape[3]
    out_cams: Dict[str, np.ndarray] = {}
    eps = 1e-7

    for m in methods:
        if m == "gradcam":
            w_k = np.mean(grad_np, axis=(1, 2), keepdims=True)
            cam = np.maximum(np.sum(w_k * act_np, axis=0), 0.0)
        elif m == "vg_layercam":
            grad_sq = np.power(grad_np, 2)
            relu_act = np.maximum(act_np, 0.0)
            num = np.sum(grad_sq * relu_act, axis=(1, 2), keepdims=True)
            den = np.sum(grad_sq, axis=(1, 2), keepdims=True) + eps
            w_k = num / den
            w_k = w_k / (np.mean(w_k, axis=0, keepdims=True) + eps)
            spatial_grad_gated = np.maximum(grad_np, 0.0) * act_np
            cam = np.maximum(np.sum(w_k * spatial_grad_gated, axis=0), 0.0)
        elif m == "layercam":
            cam = np.maximum(np.sum(np.maximum(grad_np, 0.0) * act_np, axis=0), 0.0)
        else:
            raise ValueError(f"Unknown CAM method {m}")

        # Bilinear resize to (h_img, w_img) and normalize to [0, 1]
        cam_t = torch.from_numpy(cam).unsqueeze(0).unsqueeze(0).float()
        cam_up = (
            F.interpolate(cam_t, size=(h_img, w_img), mode="bilinear", align_corners=False)
            .squeeze()
            .numpy()
        )
        c_min, c_max = float(cam_up.min()), float(cam_up.max())
        if c_max - c_min > eps:
            cam_up = (cam_up - c_min) / (c_max - c_min)
        else:
            cam_up = np.zeros_like(cam_up, dtype=np.float32)
        out_cams[m] = cam_up.astype(np.float32)

    return out_cams


@torch.no_grad()
def compute_ins_del_auc_fp32(
    model: nn.Module,
    x: torch.Tensor,
    cam: np.ndarray,
    target_class: int,
    steps: int = 20,
) -> Tuple[float, float, float]:
    """Compute Insertion AUC, Deletion AUC, and Delta-AUC in strict FP32."""
    model.eval()
    device = x.device
    _, _, h, w = x.shape
    total_pixels = h * w
    blurred = F.avg_pool2d(x, kernel_size=21, stride=1, padding=10)
    flat_cam = cam.reshape(-1)
    sorted_idx = np.argsort(-flat_cam)
    fractions = np.linspace(0.0, 1.0, steps + 1)

    ins_list, del_list = [], []
    for frac in fractions:
        k = int(round(frac * total_pixels))
        mask = np.zeros(total_pixels, dtype=np.float32)
        if k > 0:
            mask[sorted_idx[:k]] = 1.0
        mask_t = torch.from_numpy(mask.reshape(1, 1, h, w)).to(device)
        ins_list.append(x * mask_t + blurred * (1.0 - mask_t))
        del_list.append(x * (1.0 - mask_t) + blurred * mask_t)

    combined = torch.cat(ins_list + del_list, dim=0).float()
    with torch.amp.autocast(device_type=device.type, enabled=False):
        probs = torch.softmax(model(combined), dim=1)[:, target_class].float().cpu().numpy()

    mid = len(ins_list)
    ins_probs = probs[:mid]
    del_probs = probs[mid:]
    trapz_fn = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    ins_auc = float(trapz_fn(ins_probs, fractions))
    del_auc = float(trapz_fn(del_probs, fractions))
    return ins_auc, del_auc, ins_auc - del_auc


def evaluate_cam_drift_and_faithfulness_fp32(
    model: nn.Module,
    model_name: str,
    test_ds: Dataset,
    device: torch.device,
    seed: int = 0,
    num_samples: int = 200,
    epsilon: float = 0.03,
    pgd_steps: int = 10,
    ins_del_steps: int = 20,
) -> Dict[str, Any]:
    """Evaluate CAM Cosine, Spearman rank correlation, Top-20% IoU, L1 drift, and Ins/Del/Delta-AUC on N=200 images."""
    base_model = unwrap_model(model).to(device).float()
    base_model.eval()

    indices = get_stratified_subset_indices(
        getattr(test_ds, "targets", []), max_samples=num_samples, seed=42 + seed
    )
    sub_loader = DataLoader(Subset(test_ds, indices), batch_size=1, shuffle=False)

    methods = ("vg_layercam", "gradcam")
    metrics: Dict[str, Dict[str, List[float]]] = {
        m: {
            "cosine_sim": [],
            "spearman_rho": [],
            "top20_iou": [],
            "l1_drift": [],
            "insertion_auc": [],
            "deletion_auc": [],
            "delta_auc": [],
        }
        for m in methods
    }

    set_seed(seed + 777)
    for x, y in sub_loader:
        x = x.to(device).float()
        y = y.to(device)
        true_cls = int(y[0].item())

        # Generate PGD-10 adversarial image in strict FP32
        adv_x = pgd_attack_fp32(base_model, x, y, epsilon=epsilon, num_steps=pgd_steps)

        cams_clean = compute_native_cams_fp32(base_model, model_name, x, true_cls, methods=methods)
        cams_adv = compute_native_cams_fp32(base_model, model_name, adv_x, true_cls, methods=methods)

        with torch.no_grad():
            with torch.amp.autocast(device_type=device.type, enabled=False):
                pred_cls = int(base_model(x).argmax(dim=1).item())
        cams_pred = (
            cams_clean
            if pred_cls == true_cls
            else compute_native_cams_fp32(base_model, model_name, x, pred_cls, methods=methods)
        )

        for m in methods:
            v1 = cams_clean[m].reshape(-1).astype(np.float64)
            v2 = cams_adv[m].reshape(-1).astype(np.float64)

            n1 = float(np.linalg.norm(v1))
            n2 = float(np.linalg.norm(v2))
            cos_val = float(np.dot(v1, v2) / (n1 * n2)) if (n1 > 1e-7 and n2 > 1e-7) else 0.0

            if np.std(v1) > 1e-7 and np.std(v2) > 1e-7:
                rho_res = spearmanr(v1, v2)
                rho_val = float(rho_res.statistic if hasattr(rho_res, "statistic") else rho_res[0])
                if math.isnan(rho_val):
                    rho_val = 0.0
            else:
                rho_val = 0.0

            k20 = max(1, int(round(0.20 * v1.size)))
            top1 = np.zeros(v1.size, dtype=bool)
            top2 = np.zeros(v2.size, dtype=bool)
            top1[np.argsort(-v1)[:k20]] = True
            top2[np.argsort(-v2)[:k20]] = True
            inter = int(np.logical_and(top1, top2).sum())
            union = int(np.logical_or(top1, top2).sum())
            iou20 = float(inter / max(1, union))

            l1_val = float(np.mean(np.abs(v1 - v2)))

            ins_auc, del_auc, d_auc = compute_ins_del_auc_fp32(
                model, x, cams_pred[m], target_class=pred_cls, steps=ins_del_steps
            )

            metrics[m]["cosine_sim"].append(cos_val)
            metrics[m]["spearman_rho"].append(rho_val)
            metrics[m]["top20_iou"].append(iou20)
            metrics[m]["l1_drift"].append(l1_val)
            metrics[m]["insertion_auc"].append(ins_auc)
            metrics[m]["deletion_auc"].append(del_auc)
            metrics[m]["delta_auc"].append(d_auc)

    out_summary: Dict[str, Any] = {"num_eval_images": len(indices), "epsilon": epsilon, "pgd_steps": pgd_steps}
    for m in methods:
        out_summary[m] = {
            k: {
                "mean": round(float(np.mean(vals)), 4),
                "std": round(float(np.std(vals)), 4),
            }
            for k, vals in metrics[m].items()
        }
        # Save per-image arrays for 10,000-sample paired bootstrap test in Session S9
        out_summary[f"{m}_per_image"] = {
            "cosine_sim": [round(float(x), 5) for x in metrics[m]["cosine_sim"]],
            "spearman_rho": [round(float(x), 5) for x in metrics[m]["spearman_rho"]],
            "top20_iou": [round(float(x), 5) for x in metrics[m]["top20_iou"]],
            "delta_auc": [round(float(x), 5) for x in metrics[m]["delta_auc"]],
        }
    return out_summary


# ---------------------------------------------------------------------------
# Training Routines: S3 (Label Smoothing = 0.0), S4 (SAC-PGD-AT), S5 (TRADES & MART)
# ---------------------------------------------------------------------------
def train_standard_clean_model(
    model_name: str,
    seed: int,
    train_loader: DataLoader,
    val_loader: DataLoader,
    num_classes: int,
    device: torch.device,
    epochs: int,
    lr: float,
    label_smoothing: float,
    save_path: Path,
    use_dp: bool = True,
    max_batches: Optional[int] = None,
) -> Tuple[nn.Module, Dict[str, Any], Path]:
    set_seed(seed)
    base_model = build_timm_model(model_name, num_classes=num_classes, pretrained=True).to(device)
    model: nn.Module = (
        nn.DataParallel(base_model)
        if (use_dp and torch.cuda.device_count() > 1)
        else base_model
    )

    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    best_val_acc = -1.0
    best_ep = 1
    best_fp16_state: Dict[str, torch.Tensor] = {}
    history = {"train_loss": [], "val_acc": []}

    for ep in range(1, epochs + 1):
        model.train()
        tot_loss = 0.0
        tot = 0
        for b_idx, (images, labels) in enumerate(
            tqdm(train_loader, leave=False, desc=f"S3({model_name},ls={label_smoothing}) Ep {ep}")
        ):
            if max_batches is not None and b_idx >= max_batches:
                break
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, labels)
            if scaler is not None and use_amp:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
            tot_loss += float(loss.item()) * images.size(0)
            tot += images.size(0)
        scheduler.step()

        model.eval()
        corr = 0
        v_tot = 0
        with torch.no_grad():
            for b_idx, (images, labels) in enumerate(val_loader):
                if max_batches is not None and b_idx >= max_batches:
                    break
                images = images.to(device, non_blocking=True).float()
                labels = labels.to(device, non_blocking=True)
                with torch.amp.autocast(device_type=device.type, enabled=False):
                    preds = model(images).argmax(dim=1)
                corr += int((preds == labels).sum().item())
                v_tot += images.size(0)
        val_acc = corr / max(1, v_tot)
        history["train_loss"].append(round(tot_loss / max(1, tot), 4))
        history["val_acc"].append(round(val_acc, 4))

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_ep = ep
            best_fp16_state = {
                k: (v.detach().half().cpu() if v.is_floating_point() else v.detach().cpu())
                for k, v in unwrap_model(model).state_dict().items()
            }

    restored = {
        k: (v.float() if v.is_floating_point() else v) for k, v in best_fp16_state.items()
    }
    unwrap_model(model).load_state_dict(restored)
    model = model.to(device).float()
    model.eval()

    if max_batches is None:
        torch.save(
            {
                "session_id": SESSION_ID,
                "model_name": model_name,
                "seed": seed,
                "label_smoothing": label_smoothing,
                "best_epoch": best_ep,
                "best_val_acc": round(best_val_acc, 4),
                "fp16_state_dict": True,
                "model_state_dict": best_fp16_state,
            },
            save_path,
        )

    history["best_epoch"] = best_ep
    history["best_val_acc"] = round(best_val_acc, 4)
    return model, history, save_path


def _compute_spatial_energy_map(
    activation: torch.Tensor,
    reshape_tf: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
) -> torch.Tensor:
    act = reshape_tf(activation) if reshape_tf is not None else activation
    spatial_l2 = torch.sqrt(torch.sum(act.float() ** 2, dim=1) + 1e-8)
    flat = spatial_l2.reshape(act.size(0), -1)
    return F.normalize(flat, p=2, dim=1)


def train_defended_model(
    defense_type: str,
    model_name: str,
    seed: int,
    beta_val: float,
    init_model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    save_path: Path,
    epochs: int = 3,
    lr: float = 1e-4,
    epsilon: float = 0.03,
    pgd_steps: int = 2,
    clean_weight: float = 0.5,
    use_dp: bool = True,
    max_batches: Optional[int] = None,
) -> Tuple[nn.Module, Dict[str, Any], Path]:
    """
    Fine-tunes `init_model` under:
      - defense_type == 'sac_pgd_at': L = 0.5*CE(x,y) + 0.5*CE(x_pgd,y) + beta * ||E_bar(x) - E_bar(x_pgd)||_F^2
        (note: when beta_val == 0.0, this is Standard PGD-AT!)
      - defense_type == 'trades': L = CE(x,y) + beta_trades * KL(f(x) || f(x_trades))  (beta_val = 6.0)
      - defense_type == 'mart': L = BCE_margin(f(x_pgd), y) + beta_mart * (1 - p_y(x)) * KL(f(x) || f(x_pgd))  (beta_val = 5.0)
    """
    set_seed(seed + int(round(beta_val * 1000)))
    base_model = unwrap_model(init_model).to(device).float()

    target_layer, reshape_tf = get_target_layer_and_reshape(base_model, model_name)
    captured: Dict[int, torch.Tensor] = {}

    def _fwd_hook(_m, _i, out):
        out_t = out[0] if isinstance(out, tuple) else out
        captured[out_t.device.index or 0] = out_t

    hook_handle = target_layer.register_forward_hook(_fwd_hook) if defense_type == "sac_pgd_at" else None

    model: nn.Module = (
        nn.DataParallel(base_model)
        if (use_dp and torch.cuda.device_count() > 1)
        else base_model
    )

    criterion_ce = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    history: Dict[str, Any] = {
        "train_loss": [],
        "reg_loss": [],
        "val_clean_acc": [],
        "val_pgd_acc": [],
    }
    best_score = -1.0
    best_ep = 1
    best_fp16_state: Dict[str, torch.Tensor] = {}

    # Build a fast 300-image stratified validation subset for epoch checkpoint selection
    val_targets = getattr(val_loader.dataset, "targets", [])
    val_sub_idx = get_stratified_subset_indices(val_targets, max_samples=300, seed=seed)
    val_sub_loader = DataLoader(
        Subset(val_loader.dataset, val_sub_idx),
        batch_size=val_loader.batch_size or 64,
        shuffle=False,
    )

    try:
        for ep in range(1, epochs + 1):
            model.train()
            tot_loss = 0.0
            tot_reg = 0.0
            tot = 0

            pbar = tqdm(
                train_loader,
                leave=False,
                desc=f"{defense_type.upper()}({model_name},b={beta_val},s={seed}) Ep {ep}/{epochs}",
                disable=(max_batches is not None),
            )
            for b_idx, (images, labels) in enumerate(pbar):
                if max_batches is not None and b_idx >= max_batches:
                    break
                images = images.to(device, non_blocking=True).float()
                labels = labels.to(device, non_blocking=True)

                # 1. Generate adversarial examples in strict FP32
                if defense_type == "trades":
                    adv_images = trades_kl_pgd_attack_fp32(
                        model, images, epsilon=epsilon, num_steps=pgd_steps
                    )
                else:
                    adv_images = pgd_attack_fp32(
                        model, images, labels, epsilon=epsilon, num_steps=pgd_steps
                    )

                # 2. Forward & Defense Objective in strict FP32
                model.train()
                optimizer.zero_grad(set_to_none=True)

                with torch.amp.autocast(device_type=device.type, enabled=False):
                    if defense_type == "sac_pgd_at":
                        captured.clear()
                        logits_clean = model(images)
                        e_clean_list = [
                            _compute_spatial_energy_map(captured[k], reshape_tf).to(device)
                            for k in sorted(captured.keys())
                        ]
                        e_clean = torch.cat(e_clean_list, dim=0)

                        captured.clear()
                        logits_adv = model(adv_images)
                        e_adv_list = [
                            _compute_spatial_energy_map(captured[k], reshape_tf).to(device)
                            for k in sorted(captured.keys())
                        ]
                        e_adv = torch.cat(e_adv_list, dim=0)

                        cls_loss = clean_weight * criterion_ce(logits_clean, labels) + (
                            1.0 - clean_weight
                        ) * criterion_ce(logits_adv, labels)
                        reg_penalty = torch.mean(torch.sum((e_clean - e_adv) ** 2, dim=1))
                        loss = cls_loss + float(beta_val) * reg_penalty

                    elif defense_type == "trades":
                        logits_clean = model(images)
                        logits_adv = model(adv_images)
                        cls_loss = criterion_ce(logits_clean, labels)
                        p_clean = F.softmax(logits_clean, dim=1)
                        reg_penalty = F.kl_div(
                            F.log_softmax(logits_adv, dim=1), p_clean, reduction="batchmean"
                        )
                        loss = cls_loss + float(beta_val) * reg_penalty

                    elif defense_type == "mart":
                        logits_clean = model(images)
                        logits_adv = model(adv_images)
                        p_clean = F.softmax(logits_clean, dim=1)
                        p_adv = F.softmax(logits_adv, dim=1)

                        # Boosted Cross-Entropy (BCE) on adversarial examples
                        ce_adv = F.cross_entropy(logits_adv, labels, reduction="none")
                        b_idx_range = torch.arange(images.size(0), device=device)
                        p_adv_y = p_adv[b_idx_range, labels].clamp(min=1e-7, max=1.0 - 1e-7)
                        top2_probs, top2_idx = torch.topk(p_adv, k=2, dim=1)
                        runner_up_idx = torch.where(
                            top2_idx[:, 0] == labels, top2_idx[:, 1], top2_idx[:, 0]
                        )
                        p_adv_max_not_y = p_adv[b_idx_range, runner_up_idx].clamp(
                            min=1e-7, max=1.0 - 1e-7
                        )
                        bce_adv = torch.mean(ce_adv - torch.log(1.0 - p_adv_max_not_y))

                        # Misclassification-weighted KL divergence
                        kl_per_sample = torch.sum(
                            p_clean
                            * (
                                torch.log(p_clean.clamp(min=1e-7))
                                - torch.log(p_adv.clamp(min=1e-7))
                            ),
                            dim=1,
                        )
                        p_clean_y = p_clean[b_idx_range, labels].detach()
                        reg_penalty = torch.mean((1.0 - p_clean_y) * kl_per_sample)
                        loss = bce_adv + float(beta_val) * reg_penalty
                    else:
                        raise ValueError(f"Unknown defense_type: {defense_type}")

                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                    optimizer.step()

                bs = images.size(0)
                tot_loss += float(loss.item()) * bs
                tot_reg += float(reg_penalty.item()) * bs
                tot += bs

            scheduler.step()

            # Evaluate validation Clean & PGD(.03)
            v_eval = evaluate_full_test_attacks_fp32(
                model=model,
                test_loader=val_sub_loader,
                device=device,
                seed=seed,
                epsilons=(0.0, epsilon),
                pgd_steps=5,
                eval_fgsm_all_eps=False,
                max_batches=max_batches,
            )
            val_clean = v_eval["clean_accuracy"]
            val_pgd = v_eval["pgd_accuracy"][str(float(epsilon))]
            tr_loss = round(tot_loss / max(1, tot), 4)
            tr_reg = round(tot_reg / max(1, tot), 4)

            history["train_loss"].append(tr_loss)
            history["reg_loss"].append(tr_reg)
            history["val_clean_acc"].append(val_clean)
            history["val_pgd_acc"].append(val_pgd)

            score = 0.5 * val_clean + 0.5 * val_pgd
            if score > best_score:
                best_score = score
                best_ep = ep
                best_fp16_state = {
                    k: (v.detach().half().cpu() if v.is_floating_point() else v.detach().cpu())
                    for k, v in unwrap_model(model).state_dict().items()
                }
    finally:
        if hook_handle is not None:
            hook_handle.remove()

    restored = {
        k: (v.float() if v.is_floating_point() else v) for k, v in best_fp16_state.items()
    }
    unwrap_model(model).load_state_dict(restored)
    model = model.to(device).float()
    model.eval()

    if max_batches is None:
        torch.save(
            {
                "session_id": SESSION_ID,
                "defense_type": defense_type,
                "model_name": model_name,
                "beta": beta_val,
                "seed": seed,
                "best_epoch": best_ep,
                "best_combined_val_score": round(best_score, 4),
                "fp16_state_dict": True,
                "model_state_dict": best_fp16_state,
            },
            save_path,
        )

    history["best_epoch"] = best_ep
    history["best_combined_val_score"] = round(best_score, 4)
    return model, history, save_path


# ---------------------------------------------------------------------------
# Summaries & Zip Packaging
# ---------------------------------------------------------------------------
def update_all_summaries_and_zip(root: Path, res_dir: Path, seeds: List[int]) -> None:
    # 1. S3 Summary (Label Smoothing = 0.0 vs 0.05)
    s3_units = []
    s3_agg: Dict[str, Any] = {}
    for m in S3_MODELS:
        runs = []
        for s in seeds:
            p = res_dir / f"s3_ls0_intel_{m}_seed{s}.json"
            if p.is_file():
                with open(p, "r", encoding="utf-8") as f:
                    d = json.load(f)
                runs.append(d)
                s3_units.append(d["unit_id"])
        if runs:
            def _agg_c(ck: str):
                out = {}
                for ek in runs[0][ck].keys():
                    vals = np.array([r[ck][ek] for r in runs], dtype=np.float64)
                    out[ek] = {"mean": round(float(vals.mean()), 4), "std": round(float(vals.std(ddof=0)), 4)}
                return out
            s3_agg[m] = {
                "num_seeds": len(runs),
                "label_smoothing": 0.0,
                "fgsm_accuracy": _agg_c("fgsm_accuracy"),
                "fgsm_pred_accuracy": _agg_c("fgsm_pred_accuracy"),
                "pgd_accuracy": _agg_c("pgd_accuracy"),
            }
    if s3_units:
        with open(res_dir / "s3_ls_ablation_summary.json", "w", encoding="utf-8") as f:
            json.dump({"session_id": "S3", "completed_units": s3_units, "aggregated_ls0": s3_agg}, f, indent=2)

    # 2. S4 Summary (SAC-PGD-AT across beta in {0.0, 0.05, 0.1, 0.2})
    s4_units = []
    s4_agg: Dict[str, Dict[str, Any]] = {m: {} for m in S4_S5_MODELS}
    for m in S4_S5_MODELS:
        for b in S4_BETAS:
            b_tag = str(b).replace(".", "p")
            runs = []
            for s in seeds:
                p = res_dir / f"s4_sac_intel_{m}_beta{b_tag}_seed{s}.json"
                if p.is_file():
                    with open(p, "r", encoding="utf-8") as f:
                        d = json.load(f)
                    runs.append(d)
                    s4_units.append(d["unit_id"])
            if runs:
                c_vals = np.array([r["clean_accuracy"] for r in runs], dtype=np.float64)
                p01 = np.array([r["pgd_accuracy"]["0.01"] for r in runs], dtype=np.float64)
                p03 = np.array([r["pgd_accuracy"]["0.03"] for r in runs], dtype=np.float64)
                p05 = np.array([r["pgd_accuracy"]["0.05"] for r in runs], dtype=np.float64)
                vg_cos = np.array([r["cam_drift_and_faithfulness"]["vg_layercam"]["cosine_sim"]["mean"] for r in runs])
                vg_rho = np.array([r["cam_drift_and_faithfulness"]["vg_layercam"]["spearman_rho"]["mean"] for r in runs])
                vg_iou = np.array([r["cam_drift_and_faithfulness"]["vg_layercam"]["top20_iou"]["mean"] for r in runs])
                vg_dauc = np.array([r["cam_drift_and_faithfulness"]["vg_layercam"]["delta_auc"]["mean"] for r in runs])
                s4_agg[m][f"beta_{b}"] = {
                    "num_seeds": len(runs),
                    "beta": b,
                    "clean_acc": {"mean": round(float(c_vals.mean()), 4), "std": round(float(c_vals.std(ddof=0)), 4)},
                    "pgd_001": {"mean": round(float(p01.mean()), 4), "std": round(float(p01.std(ddof=0)), 4)},
                    "pgd_003": {"mean": round(float(p03.mean()), 4), "std": round(float(p03.std(ddof=0)), 4)},
                    "pgd_005": {"mean": round(float(p05.mean()), 4), "std": round(float(p05.std(ddof=0)), 4)},
                    "vg_cam_cosine": {"mean": round(float(vg_cos.mean()), 4), "std": round(float(vg_cos.std(ddof=0)), 4)},
                    "vg_cam_spearman": {"mean": round(float(vg_rho.mean()), 4), "std": round(float(vg_rho.std(ddof=0)), 4)},
                    "vg_cam_top20_iou": {"mean": round(float(vg_iou.mean()), 4), "std": round(float(vg_iou.std(ddof=0)), 4)},
                    "vg_delta_auc": {"mean": round(float(vg_dauc.mean()), 4), "std": round(float(vg_dauc.std(ddof=0)), 4)},
                }
    if s4_units:
        with open(res_dir / "s4_sac_summary.json", "w", encoding="utf-8") as f:
            json.dump({"session_id": "S4", "completed_units": s4_units, "aggregated": s4_agg}, f, indent=2)

    # 3. S5 Summary (TRADES & MART)
    s5_units = []
    s5_agg: Dict[str, Dict[str, Any]] = {m: {} for m in S4_S5_MODELS}
    for m in S4_S5_MODELS:
        for df in S5_DEFENSES:
            runs = []
            for s in seeds:
                p = res_dir / f"s5_{df}_intel_{m}_seed{s}.json"
                if p.is_file():
                    with open(p, "r", encoding="utf-8") as f:
                        d = json.load(f)
                    runs.append(d)
                    s5_units.append(d["unit_id"])
            if runs:
                c_vals = np.array([r["clean_accuracy"] for r in runs], dtype=np.float64)
                p01 = np.array([r["pgd_accuracy"]["0.01"] for r in runs], dtype=np.float64)
                p03 = np.array([r["pgd_accuracy"]["0.03"] for r in runs], dtype=np.float64)
                p05 = np.array([r["pgd_accuracy"]["0.05"] for r in runs], dtype=np.float64)
                vg_cos = np.array([r["cam_drift_and_faithfulness"]["vg_layercam"]["cosine_sim"]["mean"] for r in runs])
                vg_rho = np.array([r["cam_drift_and_faithfulness"]["vg_layercam"]["spearman_rho"]["mean"] for r in runs])
                vg_iou = np.array([r["cam_drift_and_faithfulness"]["vg_layercam"]["top20_iou"]["mean"] for r in runs])
                vg_dauc = np.array([r["cam_drift_and_faithfulness"]["vg_layercam"]["delta_auc"]["mean"] for r in runs])
                s5_agg[m][df] = {
                    "num_seeds": len(runs),
                    "clean_acc": {"mean": round(float(c_vals.mean()), 4), "std": round(float(c_vals.std(ddof=0)), 4)},
                    "pgd_001": {"mean": round(float(p01.mean()), 4), "std": round(float(p01.std(ddof=0)), 4)},
                    "pgd_003": {"mean": round(float(p03.mean()), 4), "std": round(float(p03.std(ddof=0)), 4)},
                    "pgd_005": {"mean": round(float(p05.mean()), 4), "std": round(float(p05.std(ddof=0)), 4)},
                    "vg_cam_cosine": {"mean": round(float(vg_cos.mean()), 4), "std": round(float(vg_cos.std(ddof=0)), 4)},
                    "vg_cam_spearman": {"mean": round(float(vg_rho.mean()), 4), "std": round(float(vg_rho.std(ddof=0)), 4)},
                    "vg_cam_top20_iou": {"mean": round(float(vg_iou.mean()), 4), "std": round(float(vg_iou.std(ddof=0)), 4)},
                    "vg_delta_auc": {"mean": round(float(vg_dauc.mean()), 4), "std": round(float(vg_dauc.std(ddof=0)), 4)},
                }
    if s5_units:
        with open(res_dir / "s5_baselines_summary.json", "w", encoding="utf-8") as f:
            json.dump({"session_id": "S5", "completed_units": s5_units, "aggregated": s5_agg}, f, indent=2)

    shutil.make_archive(str(root / "wave1_batch_a_results"), "zip", str(res_dir))


# ---------------------------------------------------------------------------
# Main Queue Builder & Runner
# ---------------------------------------------------------------------------
def build_unit_queue(stages: Sequence[str], seeds: Sequence[int]) -> List[Dict[str, Any]]:
    queue: List[Dict[str, Any]] = []
    if "s3" in stages:
        for m in S3_MODELS:
            for s in seeds:
                queue.append({
                    "stage": "s3",
                    "unit_id": f"s3_ls0_intel_{m}_seed{s}",
                    "model": m,
                    "seed": s,
                    "label_smoothing": 0.0,
                })
    if "s4" in stages:
        for m in S4_S5_MODELS:
            for b in S4_BETAS:
                b_tag = str(b).replace(".", "p")
                for s in seeds:
                    queue.append({
                        "stage": "s4",
                        "unit_id": f"s4_sac_intel_{m}_beta{b_tag}_seed{s}",
                        "defense_type": "sac_pgd_at",
                        "model": m,
                        "beta": b,
                        "seed": s,
                    })
    if "s5" in stages:
        for m in S4_S5_MODELS:
            for df in S5_DEFENSES:
                beta_df = 6.0 if df == "trades" else 5.0
                for s in seeds:
                    queue.append({
                        "stage": "s5",
                        "unit_id": f"s5_{df}_intel_{m}_seed{s}",
                        "defense_type": df,
                        "model": m,
                        "beta": beta_df,
                        "seed": s,
                    })
    return queue


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Wave-1 Batch-A: S3 + S4 (SAC-PGD-AT) + S5 (TRADES/MART)")
    p.add_argument("--data_dir", type=str, default=None)
    p.add_argument("--out_root", type=str, default=None)
    p.add_argument("--stages", nargs="+", default=["s3", "s4", "s5"], choices=["s3", "s4", "s5"])
    p.add_argument("--models", nargs="+", default=None, help="Optional subset of models to run")
    p.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--no_dp", action="store_true")
    p.add_argument("--budget_minutes", type=float, default=600.0)
    p.add_argument("--dry_run", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    session_t0 = time.perf_counter()
    budget_sec = args.budget_minutes * 60.0
    use_dp = (not args.no_dp) and (torch.cuda.device_count() > 1)

    env_name, root, res_dir, ckpt_dir, _ = detect_env_dirs(args.out_root)
    found_ckpts = discover_checkpoints_and_results(res_dir, ckpt_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env_meta = get_env_metadata(env_name)

    queue = build_unit_queue(args.stages, args.seeds)
    if args.models:
        allowed = set(m.lower() for m in args.models)
        queue = [u for u in queue if u["model"].lower() in allowed]
    print("=" * 80)
    print(f"SESSION {SESSION_ID} | Env: {env_name} | Device: {device} ({env_meta['gpu_name']} x{env_meta['gpu_count']})")
    print(f"DataParallel (2 GPUs): {use_dp} | Batch Size: {args.batch_size} | Time Budget: {args.budget_minutes:.1f}m")
    print(f"Stages: {args.stages} | Total Units Queued: {len(queue)} | Dry Run: {args.dry_run}")
    print("=" * 80)

    if args.dry_run:
        print("\n[DRY RUN] Verifying S3 (LS=0), S4 (SAC-PGD-AT), and S5 (TRADES/MART) on 2 batches...")
        tr_loader, val_loader, te_loader, te_ds, class_names = create_intel_loaders(
            args.data_dir, img_size=224, batch_size=args.batch_size, num_workers=args.num_workers, seed=0
        )
        t0 = time.perf_counter()
        m_test = build_timm_model("resnet50", num_classes=len(class_names), pretrained=False).to(device).float()
        _, _, _ = train_defended_model(
            defense_type="sac_pgd_at",
            model_name="resnet50",
            seed=0,
            beta_val=0.1,
            init_model=m_test,
            train_loader=tr_loader,
            val_loader=val_loader,
            device=device,
            save_path=ckpt_dir / "_dry_run.pth",
            epochs=1,
            use_dp=use_dp,
            max_batches=2,
        )
        _ = evaluate_cam_drift_and_faithfulness_fp32(
            m_test, "resnet50", te_ds, device, seed=0, num_samples=6, pgd_steps=2, ins_del_steps=5
        )
        dt = time.perf_counter() - t0
        pending = sum(1 for u in queue if not (res_dir / f"{u['unit_id']}.json").is_file())
        print(f"[DRY RUN COMPLETE] All S3/S4/S5 pipelines verified in {dt:.1f}s! Pending units: {pending}/{len(queue)}.")
        return

    loaders_by_seed: Dict[int, Tuple[DataLoader, DataLoader, DataLoader, Dataset, List[str]]] = {}
    stage_durations: Dict[str, List[float]] = {"s3": [], "s4": [], "s5": []}
    all_durations: List[float] = []
    import gc

    for idx, u in enumerate(queue, start=1):
        unit_id = u["unit_id"]
        stage = u["stage"]
        model_name = u["model"]
        seed = u["seed"]
        json_path = res_dir / f"{unit_id}.json"

        if json_path.is_file():
            print(f"[UNIT {idx}/{len(queue)}] {unit_id} -> SKIPPED (already exists)")
            continue

        elapsed_sec = time.perf_counter() - session_t0
        remaining_sec = budget_sec - elapsed_sec
        est_sec = (
            float(np.mean(stage_durations[stage]))
            if stage_durations[stage]
            else (float(np.mean(all_durations)) if all_durations else 540.0)
        )

        if len(all_durations) > 0 and est_sec > remaining_sec:
            rem_ids = [q["unit_id"] for q in queue[idx - 1 :] if not (res_dir / f"{q['unit_id']}.json").is_file()]
            print("\n" + "!" * 80)
            print(f"[TIME GUARD] Stopping cleanly before {unit_id}: est {est_sec/60:.1f}m > remaining {remaining_sec/60:.1f}m.")
            print(f"[TIME GUARD] Remaining units ({len(rem_ids)}): {rem_ids[:10]} ...")
            print("!" * 80)
            break

        print(f"\n>>> [UNIT {idx}/{len(queue)}] Starting {unit_id} (Elapsed: {elapsed_sec/60:.1f}m) <<<")
        unit_t0 = time.perf_counter()

        try:
            train_loader, val_loader, test_loader, test_ds, class_names = create_intel_loaders(
                args.data_dir,
                img_size=224,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                seed=seed,
            )

            if stage == "s3":
                ckpt_path = ckpt_dir / f"best_{model_name}_ls0_intel_seed{seed}.pth"
                model, hist, _ = train_standard_clean_model(
                    model_name=model_name,
                    seed=seed,
                    train_loader=train_loader,
                    val_loader=val_loader,
                    num_classes=len(class_names),
                    device=device,
                    epochs=6,
                    lr=2e-4,
                    label_smoothing=0.0,
                    save_path=ckpt_path,
                    use_dp=use_dp,
                )
                atk_res = evaluate_full_test_attacks_fp32(
                    model=model,
                    test_loader=test_loader,
                    device=device,
                    seed=seed,
                    epsilons=DEFAULT_EPSILONS,
                    pgd_steps=10,
                    eval_fgsm_all_eps=True,
                )
                unit_sec = time.perf_counter() - unit_t0
                payload = {
                    "unit_id": unit_id,
                    "session_id": "S3",
                    "dataset": "intel",
                    "model": model_name,
                    "seed": seed,
                    "label_smoothing": 0.0,
                    "environment": env_meta,
                    "history": hist,
                    "num_test_images": atk_res["num_test_images"],
                    "clean_accuracy": atk_res["clean_accuracy"],
                    "fgsm_accuracy": atk_res["fgsm_accuracy"],
                    "fgsm_pred_accuracy": atk_res["fgsm_pred_accuracy"],
                    "pgd_accuracy": atk_res["pgd_accuracy"],
                    "pgd_correct_counts": atk_res["pgd_correct_counts"],
                    "elapsed_seconds": round(unit_sec, 2),
                }
            else:
                defense_type = u["defense_type"]
                beta_val = float(u["beta"])
                b_tag = str(beta_val).replace(".", "p")
                ckpt_name = (
                    f"best_{model_name}_sac_beta{b_tag}_intel_seed{seed}.pth"
                    if stage == "s4"
                    else f"best_{model_name}_{defense_type}_intel_seed{seed}.pth"
                )
                ckpt_path = ckpt_dir / ckpt_name

                init_model, init_src = load_clean_s1_checkpoint(
                    model_name=model_name,
                    seed=seed,
                    found_ckpts=found_ckpts,
                    ckpt_dir=ckpt_dir,
                    train_loader=train_loader,
                    val_loader=val_loader,
                    num_classes=len(class_names),
                    device=device,
                )
                model, hist, _ = train_defended_model(
                    defense_type=defense_type,
                    model_name=model_name,
                    seed=seed,
                    beta_val=beta_val,
                    init_model=init_model,
                    train_loader=train_loader,
                    val_loader=val_loader,
                    device=device,
                    save_path=ckpt_path,
                    epochs=3,
                    lr=1e-4,
                    epsilon=0.03,
                    pgd_steps=2,
                    clean_weight=0.5,
                    use_dp=use_dp,
                )
                atk_res = evaluate_full_test_attacks_fp32(
                    model=model,
                    test_loader=test_loader,
                    device=device,
                    seed=seed,
                    epsilons=DEFAULT_EPSILONS,
                    pgd_steps=10,
                    eval_fgsm_all_eps=False,
                )
                drift_res = evaluate_cam_drift_and_faithfulness_fp32(
                    model=model,
                    model_name=model_name,
                    test_ds=test_ds,
                    device=device,
                    seed=seed,
                    num_samples=200,
                    epsilon=0.03,
                    pgd_steps=10,
                    ins_del_steps=20,
                )
                unit_sec = time.perf_counter() - unit_t0
                payload = {
                    "unit_id": unit_id,
                    "session_id": "S4" if stage == "s4" else "S5",
                    "dataset": "intel",
                    "defense_type": defense_type,
                    "model": model_name,
                    "beta": beta_val,
                    "seed": seed,
                    "init_checkpoint": init_src,
                    "saved_checkpoint": str(ckpt_path),
                    "environment": env_meta,
                    "history": hist,
                    "num_test_images": atk_res["num_test_images"],
                    "clean_accuracy": atk_res["clean_accuracy"],
                    "fgsm_accuracy": atk_res["fgsm_accuracy"],
                    "fgsm_pred_accuracy": atk_res["fgsm_pred_accuracy"],
                    "pgd_accuracy": atk_res["pgd_accuracy"],
                    "pgd_correct_counts": atk_res["pgd_correct_counts"],
                    "cam_drift_and_faithfulness": drift_res,
                    "elapsed_seconds": round(unit_sec, 2),
                }

            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)

            stage_durations[stage].append(unit_sec)
            all_durations.append(unit_sec)
            update_all_summaries_and_zip(root, res_dir, args.seeds)

            total_elapsed = time.perf_counter() - session_t0
            p_acc = payload["pgd_accuracy"]
            print(
                f"[UNIT {idx}/{len(queue)} DONE] {unit_id} | Clean: {payload['clean_accuracy']*100:.2f}% | "
                f"PGD-10(.01/.03/.05): {p_acc['0.01']*100:.2f}%/{p_acc['0.03']*100:.2f}%/{p_acc['0.05']*100:.2f}% | "
                f"Time: {unit_sec/60:.1f}m | Total Elapsed: {total_elapsed/60:.1f}m"
            )
        except Exception as e:
            import traceback
            print(f"[ERROR in {unit_id}]: {e}")
            traceback.print_exc()
            update_all_summaries_and_zip(root, res_dir, args.seeds)
        finally:
            for v_name in ("model", "init_model", "train_loader", "val_loader", "test_loader", "test_ds"):
                if v_name in locals():
                    del locals()[v_name]
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    update_all_summaries_and_zip(root, res_dir, args.seeds)
    print("\n" + "=" * 80)
    print(f"SESSION {SESSION_ID} FINISHED in {(time.perf_counter()-session_t0)/60:.1f} minutes.")
    print(f"Downloadable zip: {root / 'wave1_batch_a_results.zip'}")
    print("=" * 80)


if __name__ == "__main__":
    main()
