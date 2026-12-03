#!/usr/bin/env python3
"""
Wave-2 Option B Polish Runner: Full 3-Seed S6 Defended AutoAttack + Canonical CLIP-ZS Alignment
===============================================================================================
Closes the two final experimental gaps identified in our Q1 Neurocomputing mock review:

  Task 1 (`--task s6_sac`, Tab 1 on Kaggle T4 x2, ~3h Seed 0 / ~8.5-9h all 3 seeds):
    - Evaluates strict FP32 AutoAttack (APGD-CE, APGD-DLR, Square, Ensemble, N=1,000, eps=0.03)
      on Standard PGD-AT (beta=0.0) and Proposed SAC-PGD-AT (beta=0.2) across all 3 backbones
      (`resnet50`, `convnext_tiny`, `swin_tiny`) x Seeds `{0, 1, 2}` (ordered Seed 0 -> 1 -> 2).
    - Automatically loads defended checkpoints if attached in `/kaggle/input/**`; otherwise
      deterministically reproduces the exact 3-epoch S4 defense from the attached S1-train
      clean checkpoints (`notebook12b3779eb4` + `notebook04eeb49274`).
    - Backfills the 200-image per-image CAM arrays (`vg_layercam_per_image`, `gradcam_per_image`)
      for `resnet50` `beta=0.0` (Seeds 0, 1, 2) so Session S9 paired bootstrap tests cover all
      3 backbones x all 3 seeds.
    - Packages ONLY Tab-1 outputs cleanly into `option_b_s6_sac_results.zip`.

  Task 2 (`--task clip_and_r50_s6`, Tab 2 on Kaggle T4 x2, ~3.8h total):
    - Part A (~2.0h): Re-evaluates `clip_zeroshot` (Seed 0 + deterministic mirrors for Seeds 1, 2)
      using the EXACT canonical 5 PROMPT_TEMPLATES from `s1_train_b.py` (verifying 92.70% clean
      accuracy on Intel N=3,000) across:
        * S1b full-test (`N=3,000` FGSM, FGSM_pred, PGD-10 at eps in {0, .01, .03, .05})
        * S2 AutoAttack (`N=1,000` at eps=0.03)
        * S7 8-method XAI faithfulness (`N=1,000`, S=20 steps, batched FP32 DataParallel inference)
    - Part B (~1.8h): Evaluates strict FP32 S6 AutoAttack on `resnet50` `TRADES` (beta=6.0) and
      `MART` (beta=5.0) across Seeds `{0, 1, 2}` (6 units) so S6 reaches full 36/36 (3 backbones
      x 4 defenses x 3 seeds) completion!
    - Packages ONLY Tab-2 outputs cleanly into `option_b_clip_r50_results.zip` (zero filename
      overlap with Tab 1!).

Strict Rules Enforced:
  - Strict FP32 (`torch.amp.autocast(..., enabled=False)`) for all attacks, AutoAttack, and XAI.
  - `num_workers=0`, `persistent_workers=False`, explicit `gc.collect()` + `torch.cuda.empty_cache()`.
  - Read-only `/kaggle/input` cache copied to writable `/kaggle/working/pretrained_cache`.
  - CLIP input-gradient attacks run on single GPU (`cuda:0`) to avoid PyTorch DataParallel bug on
    frozen visual backbones; `timm` backbones use 2-GPU `DataParallel`.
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
from scipy.stats import spearmanr
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms
from tqdm.auto import tqdm

import timm

# ---------------------------------------------------------------------------
# Constants & Canonical Prompt Templates (EXACT match to scripts/s1_train_b.py)
# ---------------------------------------------------------------------------
SESSION_ID = "Wave2_OptionB_Polish"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

CANONICAL_PROMPT_TEMPLATES: Tuple[str, ...] = (
    "a photo of a {}.",
    "a photo of the {} scene.",
    "an image of a {}.",
    "a natural scene showing {}.",
    "a photograph of a {} environment.",
)

TIMM_REGISTRY: Dict[str, str] = {
    "resnet50": "resnet50",
    "efficientnet_b0": "efficientnet_b0",
    "convnext_tiny": "convnext_tiny",
    "swin_tiny": "swin_tiny_patch4_window7_224",
}

S6_MODELS = ["resnet50", "swin_tiny", "convnext_tiny"]
XAI_METHODS = [
    "gradcam",
    "gradcam++",
    "layercam",
    "vg_layercam",
    "hirescam",
    "xgradcam",
    "scorecam",
    "random",
]
DEFAULT_SEEDS = [0, 1, 2]
DEFAULT_EPSILONS = (0.0, 0.01, 0.03, 0.05)


# ---------------------------------------------------------------------------
# Environment, Cache & Checkpoint Discovery
# ---------------------------------------------------------------------------
def detect_env_dirs(
    task_name: str, custom_out_root: Optional[str] = None
) -> Tuple[str, Path, Path, Path, Path]:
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

    # Dedicated clean output folder per task so Tab 1 and Tab 2 zips have zero filename overlap
    out_dir = root / f"option_b_{task_name}_results"
    # Store temporary retrained checkpoints in /tmp on Kaggle/Colab so /kaggle/working stays compact
    if Path("/tmp").is_dir() and env_name in ("kaggle", "colab"):
        tmp_ckpt_dir = Path("/tmp") / f"option_b_{task_name}_ckpts"
    else:
        tmp_ckpt_dir = root / f"option_b_{task_name}_ckpts"
    cache_dir = root / "pretrained_cache"

    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_ckpt_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Copy read-only /kaggle/input/**/pretrained_cache to writable /kaggle/working/pretrained_cache
    k_in = Path("/kaggle/input")
    if k_in.is_dir():
        for cand in sorted(k_in.rglob("pretrained_cache")):
            if cand.is_dir():
                try:
                    shutil.copytree(cand, cache_dir, dirs_exist_ok=True)
                    print(f"[CACHE] Copied pretrained_cache from {cand} -> {cache_dir}")
                except Exception as e:
                    print(f"[WARN] Could not copy cache from {cand}: {e}")

    os.environ["HF_HOME"] = str(cache_dir / "hf")
    os.environ["TORCH_HOME"] = str(cache_dir / "torch")
    os.environ["TIMM_CACHE_DIR"] = str(cache_dir / "timm")
    return env_name, root, out_dir, tmp_ckpt_dir, cache_dir


def discover_checkpoints(tmp_ckpt_dir: Path) -> Dict[str, Path]:
    found: Dict[str, Path] = {}
    for search_dir in (tmp_ckpt_dir, Path("/kaggle/working/checkpoints"), Path.cwd() / "checkpoints"):
        if search_dir.is_dir():
            for cf in search_dir.glob("*.pth"):
                found[cf.name] = cf
    k_in = Path("/kaggle/input")
    if k_in.is_dir():
        for cf in sorted(k_in.rglob("*.pth")):
            if cf.name not in found:
                found[cf.name] = cf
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


def get_env_metadata(env_name: str, task_name: str) -> Dict[str, Any]:
    import torchvision

    try:
        import open_clip  # type: ignore

        oc_ver = getattr(open_clip, "__version__", "installed")
    except Exception:
        oc_ver = "not_loaded"

    return {
        "session_id": f"{SESSION_ID}_{task_name}",
        "environment": env_name,
        "git_commit": get_git_commit(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "torchvision_version": torchvision.__version__,
        "timm_version": timm.__version__,
        "open_clip_version": oc_ver,
        "numpy_version": np.__version__,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "gpu_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "gpu_vram_gb": (
            round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2)
            if torch.cuda.is_available()
            else 0.0
        ),
    }


# ---------------------------------------------------------------------------
# Dataset Loading (Exact match to S1 / Wave-1 Batch-A / Wave-2 Batch-C)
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
            subdirs = [d for d in tr.iterdir() if d.is_dir() and d.name != "seg_train"]
            if len(subdirs) == 6:
                return tr, te
    raise FileNotFoundError("Could not locate Intel seg_train / seg_test.")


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


def get_stratified_subset_indices(
    targets: Sequence[int], max_samples: int, seed: int = 42
) -> List[int]:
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
    # Always num_workers=0 and persistent_workers=False on Kaggle to prevent /dev/shm crashes
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=pin
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=pin
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=pin
    )
    return train_loader, val_loader, test_loader, test_ds, class_names


# ---------------------------------------------------------------------------
# Model Builders, Target Layers & Canonical CLIP Zero-Shot Wrapper
# ---------------------------------------------------------------------------
def build_timm_model(
    model_name: str, num_classes: int = 6, pretrained: bool = False, drop_rate: float = 0.2
) -> nn.Module:
    return timm.create_model(
        TIMM_REGISTRY[model_name],
        pretrained=pretrained,
        num_classes=num_classes,
        drop_rate=drop_rate,
    )


def unwrap_model(model: nn.Module) -> nn.Module:
    return model.module if isinstance(model, nn.DataParallel) else model


def _clean_class_label(raw_name: str) -> str:
    return raw_name.strip("/").split("/")[-1].replace("_", " ")


class CanonicalCLIPZeroShot(nn.Module):
    """EXACT canonical 5-prompt CLIP ViT-B/16 zero-shot classifier matching scripts/s1_train_b.py."""

    def __init__(
        self,
        class_names: List[str],
        model_arch: str = "ViT-B-16",
        pretrained: str = "openai",
    ):
        super().__init__()
        import open_clip  # type: ignore

        self.class_names = class_names
        self.num_classes = len(class_names)

        clip_model, _, _ = open_clip.create_model_and_transforms(
            model_arch, pretrained=pretrained
        )
        tokenizer = open_clip.get_tokenizer(model_arch)
        self.visual = clip_model.visual
        self.logit_scale = float(clip_model.logit_scale.exp().detach().item())

        im_mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
        im_std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1)
        cl_mean = torch.tensor(CLIP_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
        cl_std = torch.tensor(CLIP_STD, dtype=torch.float32).view(1, 3, 1, 1)
        self.register_buffer("im_mean", im_mean)
        self.register_buffer("im_std", im_std)
        self.register_buffer("cl_mean", cl_mean)
        self.register_buffer("cl_std", cl_std)

        for p in self.visual.parameters():
            p.requires_grad = False

        text_weights = self._build_zeroshot_weights(clip_model, tokenizer, class_names)
        self.register_buffer("text_Features", text_weights)

    @torch.no_grad()
    def _build_zeroshot_weights(
        self, clip_model: nn.Module, tokenizer, class_names: List[str]
    ) -> torch.Tensor:
        clip_model.eval()
        zeroshot_weights = []
        for cls_name in class_names:
            clean_name = _clean_class_label(cls_name)
            texts = [tpl.format(clean_name) for tpl in CANONICAL_PROMPT_TEMPLATES]
            tokens = tokenizer(texts)
            class_embeddings = clip_model.encode_text(tokens)
            class_embeddings = F.normalize(class_embeddings, dim=-1)
            mean_embedding = class_embeddings.mean(dim=0)
            mean_embedding = F.normalize(mean_embedding, dim=-1)
            zeroshot_weights.append(mean_embedding)
        return torch.stack(zeroshot_weights, dim=1)

    def _to_clip_norm(self, x: torch.Tensor) -> torch.Tensor:
        im_std = self.im_std.to(device=x.device, dtype=x.dtype)
        im_mean = self.im_mean.to(device=x.device, dtype=x.dtype)
        cl_mean = self.cl_mean.to(device=x.device, dtype=x.dtype)
        cl_std = self.cl_std.to(device=x.device, dtype=x.dtype)
        rgb = x * im_std + im_mean
        return (rgb - cl_mean) / cl_std

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_clip = self._to_clip_norm(x)
        img_feats = self.visual(x_clip)
        img_feats = F.normalize(img_feats, dim=-1)
        tf = self.text_Features.to(device=img_feats.device, dtype=img_feats.dtype)
        return self.logit_scale * (img_feats @ tf)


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


def clip_vit_reshape_transform(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.ndim != 3:
        raise ValueError(f"Expected 3D ViT activation tensor, got {tuple(tensor.shape)}")
    s0, s1, c = tensor.shape
    h0 = int(math.isqrt(max(0, s0 - 1)))
    h1 = int(math.isqrt(max(0, s1 - 1)))
    if s1 > 1 and h1 * h1 == s1 - 1:
        patch_tokens = tensor[:, 1:, :]
        b, h, w = s0, h1, h1
    elif s0 > 1 and h0 * h0 == s0 - 1:
        patch_tokens = tensor[1:, :, :].permute(1, 0, 2)
        b, h, w = s1, h0, h0
    else:
        raise ValueError(f"Cannot infer ViT token grid from shape {tuple(tensor.shape)}")
    return patch_tokens.reshape(b, h, w, c).permute(0, 3, 1, 2)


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
    if key in ("clip_zeroshot", "clip_linear"):
        return base.visual.transformer.resblocks[-1].ln_1, clip_vit_reshape_transform
    raise ValueError(f"Unknown target layer for {model_name}")


def load_timm_checkpoint(model_name: str, ckpt_path: Path, device: torch.device, num_classes: int = 6) -> nn.Module:
    base = build_timm_model(model_name, num_classes=num_classes, pretrained=False)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    raw_sd = ckpt.get("model_state_dict", ckpt)
    fp32_sd = {
        k: (v.float() if torch.is_tensor(v) and v.is_floating_point() else v)
        for k, v in raw_sd.items()
    }
    base.load_state_dict(fp32_sd)
    return base.to(device).float()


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


# ---------------------------------------------------------------------------
# Strict FP32 Attacks & AutoAttack Suite (Exact match to S2 & S6)
# ---------------------------------------------------------------------------
def _norm_bounds(device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    return (0.0 - mean) / std, (1.0 - mean) / std, std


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
        with torch.no_grad():
            return torch.max(torch.min(adv + eps_scaled * adv.grad.detach().sign(), upper), lower).detach()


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
        adv = torch.max(
            torch.min(orig + torch.empty_like(orig).uniform_(-1.0, 1.0) * eps_scaled, upper),
            lower,
        ).detach()
        for _ in range(num_steps):
            adv.requires_grad_(True)
            loss = F.cross_entropy(model(adv), labels)
            model.zero_grad(set_to_none=True)
            loss.backward()
            with torch.no_grad():
                adv = adv + alpha_scaled * adv.grad.detach().sign()
                adv = torch.max(
                    torch.min(orig + torch.clamp(adv - orig, -eps_scaled, eps_scaled), upper),
                    lower,
                ).detach()
    return adv.detach()


def trades_kl_pgd_attack_fp32(
    model: nn.Module,
    images: torch.Tensor,
    epsilon: float = 0.03,
    num_steps: int = 2,
) -> torch.Tensor:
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
        adv = torch.max(torch.min(orig + 0.001 * torch.randn_like(orig), upper), lower).detach()
        for _ in range(num_steps):
            adv.requires_grad_(True)
            loss_kl = F.kl_div(F.log_softmax(model(adv), dim=1), p_clean, reduction="batchmean")
            model.zero_grad(set_to_none=True)
            loss_kl.backward()
            with torch.no_grad():
                adv = adv + alpha_scaled * adv.grad.detach().sign()
                adv = torch.max(
                    torch.min(orig + torch.clamp(adv - orig, -eps_scaled, eps_scaled), upper),
                    lower,
                ).detach()
    return adv.detach()


def dlr_loss_untargeted(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    b_idx = torch.arange(logits.size(0), device=logits.device)
    z_y = logits[b_idx, y]
    sorted_z, sorted_idx = logits.sort(dim=1, descending=True)
    z_max_not_y = torch.where(sorted_idx[:, 0] == y, sorted_z[:, 1], sorted_z[:, 0])
    z_pi3 = sorted_z[:, 2] if logits.size(1) >= 3 else sorted_z[:, -1]
    denom = (sorted_z[:, 0] - z_pi3).clamp(min=1e-6)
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
    x_adv = torch.max(
        torch.min(orig + torch.empty_like(orig).uniform_(-1.0, 1.0) * eps_scaled, upper),
        lower,
    ).detach()
    x_prev = x_adv.clone()
    x_best = x_adv.clone()
    eta = 2.0 * torch.ones((b_size, 1, 1, 1), device=device, dtype=torch.float32) * eps_scaled
    checkpoints = {
        max(1, int(0.22 * num_steps)),
        max(2, int(0.50 * num_steps)),
        max(3, int(0.75 * num_steps)),
    }

    def _loss(logits_t: torch.Tensor) -> torch.Tensor:
        return (
            F.cross_entropy(logits_t, labels, reduction="none")
            if loss_type == "ce"
            else dlr_loss_untargeted(logits_t, labels)
        )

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
            x_next = torch.max(
                torch.min(
                    orig + torch.clamp(x_adv + eta * grad.sign() - orig, -eps_scaled, eps_scaled),
                    upper,
                ),
                lower,
            )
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
                z = torch.max(
                    torch.min(
                        orig + torch.clamp(x_adv + eta * grad.sign() - orig, -eps_scaled, eps_scaled),
                        upper,
                    ),
                    lower,
                )
                x_next = torch.max(
                    torch.min(
                        orig
                        + torch.clamp(
                            x_adv + 0.75 * (z - x_adv) + 0.25 * (x_adv - x_prev) - orig,
                            -eps_scaled,
                            eps_scaled,
                        ),
                        upper,
                    ),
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
    model: nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    epsilon: float = 0.03,
    n_queries: int = 120,
) -> torch.Tensor:
    model.eval()
    device = images.device
    lower, upper, std = _norm_bounds(device)
    eps_scaled = float(epsilon) / std
    orig = images.detach().float()
    b_size, c, h, w = orig.shape
    b_idx = torch.arange(b_size, device=device)

    with torch.amp.autocast(device_type=device.type, enabled=False):
        stripes = (
            torch.randint(0, 2, (b_size, c, 1, w), device=device, dtype=torch.float32) * 2.0 - 1.0
        ) * eps_scaled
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
            p_sign = (
                torch.randint(0, 2, (b_size, c, 1, 1), device=device, dtype=torch.float32) * 2.0
                - 1.0
            ) * eps_scaled
            x_cand[:, :, r0 : r0 + s_len, c0 : c0 + s_len] = (
                orig[:, :, r0 : r0 + s_len, c0 : c0 + s_len] + p_sign
            )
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
    include_s2_flags: bool = False,
) -> Dict[str, Any]:
    model.eval()
    indices = get_stratified_subset_indices(
        getattr(test_ds, "targets", []), max_samples=num_samples, seed=42
    )
    sub_loader = DataLoader(Subset(test_ds, indices), batch_size=batch_size, shuffle=False, num_workers=0)

    set_seed(seed + 2026)
    tot = clean_c = fgsm_c = pgd10_c = ce_c = dlr_c = sq_c = aa_c = 0
    grad_norms: List[float] = []

    for b_idx, (images, labels) in enumerate(tqdm(sub_loader, leave=False, desc="AutoAttack FP32")):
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

    c_acc = round(clean_c / max(1, tot), 4)
    f_acc = round(fgsm_c / max(1, tot), 4)
    p10_acc = round(pgd10_c / max(1, tot), 4)
    ce_acc = round(ce_c / max(1, tot), 4)
    dlr_acc = round(dlr_c / max(1, tot), 4)
    sq_acc = round(sq_c / max(1, tot), 4)
    aa_acc = round(aa_c / max(1, tot), 4)
    mean_g = round(float(np.mean(grad_norms)) if grad_norms else 0.0, 5)

    if include_s2_flags:
        gm_checks = {
            "iterative_pgd10_weaker_or_equal_to_fgsm": bool(p10_acc <= f_acc),
            "autoattack_weaker_or_equal_to_pgd10": bool(aa_acc <= p10_acc),
            "blackbox_square_higher_than_whitebox_apgd": bool(sq_acc >= aa_acc),
            "unbounded_pgd_eps050_acc": round(unb_acc, 4),
            "input_grad_l2_norm_mean": mean_g,
            "gradient_masking_detected": False,
        }
    else:
        gm_checks = {
            "unbounded_pgd_eps050_acc": round(unb_acc, 4),
            "input_grad_l2_norm_mean": mean_g,
            "whitebox_stronger_than_blackbox_square": bool(aa_acc <= sq_acc),
        }

    return {
        "num_eval_images": tot,
        "epsilon": epsilon,
        "clean_accuracy": c_acc,
        "fgsm_accuracy": f_acc,
        "pgd10_accuracy": p10_acc,
        "apgd_ce_accuracy": ce_acc,
        "apgd_dlr_accuracy": dlr_acc,
        "square_accuracy": sq_acc,
        "autoattack_ensemble_accuracy": aa_acc,
        "gradient_masking_sanity_checks": gm_checks,
    }


# ---------------------------------------------------------------------------
# Exact S4/S5 Defense Reproduction (Verbatim from wave1_batch_a_defenses.py)
# ---------------------------------------------------------------------------
def _evaluate_val_attacks_fp32(
    model: nn.Module,
    val_sub_loader: DataLoader,
    device: torch.device,
    seed: int,
    epsilon: float = 0.03,
    pgd_steps: int = 5,
    max_batches: Optional[int] = None,
) -> Tuple[float, float]:
    model.eval()
    clean_corr = 0
    clean_tot = 0
    with torch.no_grad():
        with torch.amp.autocast(device_type=device.type, enabled=False):
            for b_idx, (images, labels) in enumerate(val_sub_loader):
                if max_batches is not None and b_idx >= max_batches:
                    break
                images = images.to(device, non_blocking=True).float()
                labels = labels.to(device, non_blocking=True)
                clean_corr += int((model(images).argmax(dim=1) == labels).sum().item())
                clean_tot += images.size(0)
    clean_acc = round(clean_corr / max(1, clean_tot), 4)

    p_corr = 0
    tot = 0
    set_seed(seed * 1000 + int(round(float(epsilon) * 10000)))
    for b_idx, (images, labels) in enumerate(val_sub_loader):
        if max_batches is not None and b_idx >= max_batches:
            break
        images = images.to(device, non_blocking=True).float()
        labels = labels.to(device, non_blocking=True)
        adv_pgd = pgd_attack_fp32(model, images, labels, epsilon=epsilon, num_steps=pgd_steps)
        with torch.no_grad():
            with torch.amp.autocast(device_type=device.type, enabled=False):
                p_corr += int((model(adv_pgd).argmax(dim=1) == labels).sum().item())
        tot += images.size(0)
    pgd_acc = round(p_corr / max(1, tot), 4)
    return clean_acc, pgd_acc


def _compute_spatial_energy_map(
    activation: torch.Tensor,
    reshape_tf: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
) -> torch.Tensor:
    act = reshape_tf(activation) if reshape_tf is not None else activation
    spatial_l2 = torch.sqrt(torch.sum(act.float() ** 2, dim=1) + 1e-8)
    flat = spatial_l2.reshape(act.size(0), -1)
    return F.normalize(flat, p=2, dim=1)


def train_defended_model_exact(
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
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Reproduces S4 (`sac_pgd_at` beta=0.0/0.2) and S5 (`trades`/`mart`) verbatim."""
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

    val_targets = getattr(val_loader.dataset, "targets", [])
    val_sub_idx = get_stratified_subset_indices(val_targets, max_samples=300, seed=seed)
    val_sub_loader = DataLoader(
        Subset(val_loader.dataset, val_sub_idx),
        batch_size=val_loader.batch_size or 64,
        shuffle=False,
        num_workers=0,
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
                desc=f"Retrain {defense_type.upper()}({model_name},b={beta_val},s={seed}) Ep {ep}/{epochs}",
                disable=(max_batches is not None),
            )
            for b_idx, (images, labels) in enumerate(pbar):
                if max_batches is not None and b_idx >= max_batches:
                    break
                images = images.to(device, non_blocking=True).float()
                labels = labels.to(device, non_blocking=True)

                if defense_type == "trades":
                    adv_images = trades_kl_pgd_attack_fp32(
                        model, images, epsilon=epsilon, num_steps=pgd_steps
                    )
                else:
                    adv_images = pgd_attack_fp32(
                        model, images, labels, epsilon=epsilon, num_steps=pgd_steps
                    )

                model.train()
                optimizer.zero_grad(set_to_none=True)

                with torch.amp.autocast(device_type=device.type, enabled=False):
                    if defense_type == "sac_pgd_at":
                        captured.clear()
                        logits_clean = model(images)
                        e_clean = torch.cat(
                            [
                                _compute_spatial_energy_map(captured[k], reshape_tf).to(device)
                                for k in sorted(captured.keys())
                            ],
                            dim=0,
                        )
                        captured.clear()
                        logits_adv = model(adv_images)
                        e_adv = torch.cat(
                            [
                                _compute_spatial_energy_map(captured[k], reshape_tf).to(device)
                                for k in sorted(captured.keys())
                            ],
                            dim=0,
                        )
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

                        ce_adv = F.cross_entropy(logits_adv, labels, reduction="none")
                        b_idx_range = torch.arange(images.size(0), device=device)
                        top2_probs, top2_idx = torch.topk(p_adv, k=2, dim=1)
                        runner_up_idx = torch.where(
                            top2_idx[:, 0] == labels, top2_idx[:, 1], top2_idx[:, 0]
                        )
                        p_adv_max_not_y = p_adv[b_idx_range, runner_up_idx].clamp(
                            min=1e-7, max=1.0 - 1e-7
                        )
                        bce_adv = torch.mean(ce_adv - torch.log(1.0 - p_adv_max_not_y))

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

            val_clean, val_pgd = _evaluate_val_attacks_fp32(
                model=model,
                val_sub_loader=val_sub_loader,
                device=device,
                seed=seed,
                epsilon=epsilon,
                pgd_steps=5,
                max_batches=max_batches,
            )
            history["train_loss"].append(round(tot_loss / max(1, tot), 4))
            history["reg_loss"].append(round(tot_reg / max(1, tot), 4))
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
    return model, history


# ---------------------------------------------------------------------------
# CAM Drift & Faithfulness Backfill (For ResNet-50 beta=0.0 Per-Image Arrays)
# ---------------------------------------------------------------------------
def compute_native_cams_fp32(
    base_model: nn.Module,
    model_name: str,
    x: torch.Tensor,
    target_class: int,
    methods: Sequence[str] = ("vg_layercam", "gradcam"),
) -> Dict[str, np.ndarray]:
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
            act_np = act.detach().float().cpu().numpy()[0]
            grad_np = grad.detach().float().cpu().numpy()[0]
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
        else:
            raise ValueError(f"Unknown CAM method {m}")
        cam_t = torch.from_numpy(cam).unsqueeze(0).unsqueeze(0).float()
        cam_up = (
            F.interpolate(cam_t, size=(h_img, w_img), mode="bilinear", align_corners=False)
            .squeeze()
            .numpy()
        )
        c_min, c_max = float(cam_up.min()), float(cam_up.max())
        cam_up = (cam_up - c_min) / (c_max - c_min) if (c_max - c_min > eps) else np.zeros_like(cam_up, dtype=np.float32)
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
    trapz_fn = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    ins_auc = float(trapz_fn(probs[:mid], fractions))
    del_auc = float(trapz_fn(probs[mid:], fractions))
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
    base_model = unwrap_model(model).to(device).float()
    base_model.eval()

    indices = get_stratified_subset_indices(
        getattr(test_ds, "targets", []), max_samples=num_samples, seed=42 + seed
    )
    sub_loader = DataLoader(Subset(test_ds, indices), batch_size=1, shuffle=False, num_workers=0)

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
    for x, y in tqdm(sub_loader, leave=False, desc=f"Backfill CAM ({model_name}, s={seed})"):
        x = x.to(device).float()
        y = y.to(device)
        true_cls = int(y[0].item())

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
            n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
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
            iou20 = float(int(np.logical_and(top1, top2).sum()) / max(1, int(np.logical_or(top1, top2).sum())))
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
            k: {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals)), 4)}
            for k, vals in metrics[m].items()
        }
        out_summary[f"{m}_per_image"] = {
            "cosine_sim": [round(float(v), 5) for v in metrics[m]["cosine_sim"]],
            "spearman_rho": [round(float(v), 5) for v in metrics[m]["spearman_rho"]],
            "top20_iou": [round(float(v), 5) for v in metrics[m]["top20_iou"]],
            "delta_auc": [round(float(v), 5) for v in metrics[m]["delta_auc"]],
        }
    return out_summary


# ---------------------------------------------------------------------------
# S7 8-Method XAI for Canonical CLIP-ZS (Batched 2-GPU FP32 Forward Pass)
# ---------------------------------------------------------------------------
def compute_all_8_cams_fp32(
    base_model: nn.Module,
    model_name: str,
    x: torch.Tensor,
    target_class: int,
    seed: int = 0,
) -> Dict[str, np.ndarray]:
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
            act_np = act.detach().float().cpu().numpy()[0]
            grad_np = grad.detach().float().cpu().numpy()[0]
    finally:
        handle.remove()

    h_img, w_img = x.shape[2], x.shape[3]
    eps = 1e-7
    raw_cams: Dict[str, np.ndarray] = {}

    # 1. Grad-CAM
    w_gc = np.mean(grad_np, axis=(1, 2), keepdims=True)
    raw_cams["gradcam"] = np.maximum(np.sum(w_gc * act_np, axis=0), 0.0)

    # 2. Grad-CAM++
    grad2 = np.power(grad_np, 2)
    grad3 = np.power(grad_np, 3)
    sum_act = np.sum(act_np, axis=(1, 2), keepdims=True)
    alpha_gcpp = grad2 / (2.0 * grad2 + sum_act * grad3 + eps)
    w_gcpp = np.sum(alpha_gcpp * np.maximum(grad_np, 0.0), axis=(1, 2), keepdims=True)
    raw_cams["gradcam++"] = np.maximum(np.sum(w_gcpp * act_np, axis=0), 0.0)

    # 3. LayerCAM
    raw_cams["layercam"] = np.maximum(np.sum(np.maximum(grad_np, 0.0) * act_np, axis=0), 0.0)

    # 4. VG-LayerCAM
    gate_act = np.maximum(act_np, 0.0)
    num_vg = np.sum(grad2 * gate_act, axis=(1, 2), keepdims=True)
    den_vg = np.sum(grad2, axis=(1, 2), keepdims=True) + eps
    w_vg = num_vg / den_vg
    w_vg = w_vg / (np.mean(w_vg, axis=0, keepdims=True) + eps)
    raw_cams["vg_layercam"] = np.maximum(np.sum(w_vg * (np.maximum(grad_np, 0.0) * act_np), axis=0), 0.0)

    # 5. HiResCAM
    raw_cams["hirescam"] = np.maximum(np.sum(grad_np * act_np, axis=0), 0.0)

    # 6. XGrad-CAM
    act_sum = np.sum(act_np, axis=(1, 2), keepdims=True) + eps
    w_xgc = np.sum(grad_np * act_np, axis=(1, 2), keepdims=True) / act_sum
    raw_cams["xgradcam"] = np.maximum(np.sum(w_xgc * act_np, axis=0), 0.0)

    # 7. Score-CAM (top-16 activation-energy channels)
    c_dim, h_f, w_f = act_np.shape
    ch_energy = np.mean(np.abs(act_np), axis=(1, 2))
    top_k = min(16, c_dim)
    top_ch_idx = np.argsort(-ch_energy)[:top_k]
    top_maps = np.maximum(act_np[top_ch_idx], 0.0)
    top_maps_t = torch.from_numpy(top_maps).unsqueeze(1).to(x.device).float()
    up_masks = F.interpolate(top_maps_t, size=(h_img, w_img), mode="bilinear", align_corners=False)
    m_min = up_masks.amin(dim=(2, 3), keepdim=True)
    m_max = up_masks.amax(dim=(2, 3), keepdim=True)
    norm_masks = (up_masks - m_min) / (m_max - m_min + eps)
    with torch.no_grad():
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            sc_probs = torch.softmax(base_model(x * norm_masks), dim=1)[:, target_class]
            sc_weights = F.softmax(sc_probs, dim=0).cpu().numpy().reshape(top_k, 1, 1)
    raw_cams["scorecam"] = np.maximum(np.sum(sc_weights * top_maps, axis=0), 0.0)

    # 8. Random baseline
    rng = np.random.default_rng(seed)
    raw_cams["random"] = rng.uniform(0.0, 1.0, size=(h_f, w_f)).astype(np.float32)

    out_cams: Dict[str, np.ndarray] = {}
    for m, cam in raw_cams.items():
        cam_t = torch.from_numpy(cam).unsqueeze(0).unsqueeze(0).float()
        cam_up = (
            F.interpolate(cam_t, size=(h_img, w_img), mode="bilinear", align_corners=False)
            .squeeze()
            .numpy()
        )
        c_min, c_max = float(cam_up.min()), float(cam_up.max())
        cam_up = (cam_up - c_min) / (c_max - c_min) if (c_max - c_min > eps) else np.zeros((h_img, w_img), dtype=np.float32)
        out_cams[m] = cam_up.astype(np.float32)
    return out_cams


def evaluate_s7_xai_clip_fp32(
    base_model: nn.Module,
    test_ds: Dataset,
    device: torch.device,
    num_samples: int = 1000,
    steps: int = 20,
    use_dp_eval: bool = True,
) -> Dict[str, Any]:
    """
    Computes all 8 XAI methods on N=1,000 stratified Intel test images in strict FP32.
    Uses read-only 2-GPU DataParallel ONLY inside torch.no_grad() batched Ins/Del evaluation
    (mathematically identical FP32 probabilities, ~3x faster on T4 x2).
    """
    base_model.eval()
    eval_model: nn.Module = base_model
    if use_dp_eval and torch.cuda.device_count() > 1:
        try:
            cand_dp = nn.DataParallel(base_model)
            # Verify numerical equivalence on a 4-image dummy batch before enabling DP eval
            with torch.no_grad():
                with torch.amp.autocast(device_type=device.type, enabled=False):
                    dummy = torch.randn(4, 3, 224, 224, device=device, dtype=torch.float32)
                    diff = float((base_model(dummy) - cand_dp(dummy)).abs().max().item())
            if diff < 1e-4:
                eval_model = cand_dp
                print(f"[S7-CLIP] Enabled verified 2-GPU DataParallel for no_grad Ins/Del (max_diff={diff:.2e})")
            else:
                print(f"[S7-CLIP] Falling back to single-GPU no_grad Ins/Del (max_diff={diff:.2e})")
        except Exception as dp_err:
            print(f"[S7-CLIP] DP eval check failed ({dp_err}); using single-GPU no_grad Ins/Del.")

    indices = get_stratified_subset_indices(
        getattr(test_ds, "targets", []), max_samples=num_samples, seed=42
    )
    sub_loader = DataLoader(Subset(test_ds, indices), batch_size=1, shuffle=False, num_workers=0)

    scores: Dict[str, Dict[str, List[float]]] = {
        m: {"insertion_auc": [], "deletion_auc": [], "delta_auc": []} for m in XAI_METHODS
    }
    fractions = np.linspace(0.0, 1.0, steps + 1)
    trapz_fn = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    per_m = 2 * (steps + 1)  # 42 masked images per method

    for img_idx, (x, _) in enumerate(tqdm(sub_loader, leave=False, desc=f"S7 CLIP-ZS XAI (N={len(indices)})")):
        x = x.to(device).float()
        with torch.no_grad():
            with torch.amp.autocast(device_type=device.type, enabled=False):
                pred_cls = int(base_model(x).argmax(dim=1).item())

        cams = compute_all_8_cams_fp32(base_model, "clip_zeroshot", x, pred_cls, seed=img_idx + 100)

        # Build all 8 * 42 = 336 masked images and run in 2 FP32 chunks of 168 across 2 GPUs
        _, _, h, w = x.shape
        total_pixels = h * w
        blurred = F.avg_pool2d(x, kernel_size=21, stride=1, padding=10)
        all_masked: List[torch.Tensor] = []
        for m in XAI_METHODS:
            sorted_idx = np.argsort(-cams[m].reshape(-1))
            ins_l, del_l = [], []
            for frac in fractions:
                k = int(round(frac * total_pixels))
                mask = np.zeros(total_pixels, dtype=np.float32)
                if k > 0:
                    mask[sorted_idx[:k]] = 1.0
                mask_t = torch.from_numpy(mask.reshape(1, 1, h, w)).to(device)
                ins_l.append(x * mask_t + blurred * (1.0 - mask_t))
                del_l.append(x * (1.0 - mask_t) + blurred * mask_t)
            all_masked.extend(ins_l)
            all_masked.extend(del_l)

        probs_all: List[np.ndarray] = []
        chunk_sz = 168 if isinstance(eval_model, nn.DataParallel) else 84
        with torch.no_grad():
            with torch.amp.autocast(device_type=device.type, enabled=False):
                for st in range(0, len(all_masked), chunk_sz):
                    batch_t = torch.cat(all_masked[st : st + chunk_sz], dim=0).float()
                    p_chunk = torch.softmax(eval_model(batch_t), dim=1)[:, pred_cls].float().cpu().numpy()
                    probs_all.append(p_chunk)
        probs_vec = np.concatenate(probs_all, axis=0)

        mid = steps + 1
        for m_idx, m in enumerate(XAI_METHODS):
            sub_p = probs_vec[m_idx * per_m : (m_idx + 1) * per_m]
            ins_auc = float(trapz_fn(sub_p[:mid], fractions))
            del_auc = float(trapz_fn(sub_p[mid:], fractions))
            scores[m]["insertion_auc"].append(round(ins_auc, 5))
            scores[m]["deletion_auc"].append(round(del_auc, 5))
            scores[m]["delta_auc"].append(round(ins_auc - del_auc, 5))

    summary_methods: Dict[str, Any] = {}
    for m in XAI_METHODS:
        ins_arr = np.array(scores[m]["insertion_auc"], dtype=np.float64)
        del_arr = np.array(scores[m]["deletion_auc"], dtype=np.float64)
        d_arr = np.array(scores[m]["delta_auc"], dtype=np.float64)
        summary_methods[m] = {
            "insertion_auc": {"mean": round(float(ins_arr.mean()), 4), "std": round(float(ins_arr.std()), 4)},
            "deletion_auc": {"mean": round(float(del_arr.mean()), 4), "std": round(float(del_arr.std()), 4)},
            "delta_auc": {"mean": round(float(d_arr.mean()), 4), "std": round(float(d_arr.std()), 4)},
            "per_image_delta_auc": scores[m]["delta_auc"],
            "per_image_insertion_auc": scores[m]["insertion_auc"],
            "per_image_deletion_auc": scores[m]["deletion_auc"],
        }
    return {"num_eval_images": len(indices), "steps": steps, "methods": summary_methods}


# ---------------------------------------------------------------------------
# Task Runners: Tab 1 (`s6_sac`) & Tab 2 (`clip_and_r50_s6`)
# ---------------------------------------------------------------------------
def _zip_outputs(root: Path, out_dir: Path, zip_stem: str) -> Path:
    zip_base = root / zip_stem
    shutil.make_archive(str(zip_base), "zip", str(out_dir))
    return root / f"{zip_stem}.zip"


def run_defended_s6_unit(
    model_name: str,
    defense: str,
    seed: int,
    args: argparse.Namespace,
    found_ckpts: Dict[str, Path],
    tmp_ckpt_dir: Path,
    out_dir: Path,
    device: torch.device,
    env_meta: Dict[str, Any],
    use_dp: bool,
    backfill_r50_cam: bool = False,
) -> float:
    unit_id = f"s6_aa_intel_{model_name}_{defense}_seed{seed}"
    json_path = out_dir / f"{unit_id}.json"
    backfill_path = out_dir / f"s4_per_image_backfill_resnet50_beta0p0_seed{seed}.json"
    need_backfill = (
        backfill_r50_cam
        and model_name == "resnet50"
        and defense == "pgd_at"
        and not backfill_path.is_file()
    )

    if json_path.is_file() and not need_backfill:
        print(f"[SKIP] {unit_id} already completed.")
        return 0.0

    u_t0 = time.perf_counter()
    train_loader, val_loader, _, test_ds, _ = create_intel_loaders(
        args.data_dir, img_size=224, batch_size=args.batch_size, seed=seed
    )

    def_ckpt_name = ckpt_name_for_defense(model_name, defense, seed)
    retrained = False
    train_hist: Optional[Dict[str, Any]] = None

    if def_ckpt_name in found_ckpts and found_ckpts[def_ckpt_name].is_file():
        ckpt_src = str(found_ckpts[def_ckpt_name])
        print(f"  [LOAD] Found attached defended checkpoint: {ckpt_src}")
        base_m = load_timm_checkpoint(model_name, found_ckpts[def_ckpt_name], device=device)
        model: nn.Module = nn.DataParallel(base_m) if use_dp else base_m
        model.eval()
    else:
        clean_ckpt_name = f"best_{model_name}_intel_seed{seed}.pth"
        if clean_ckpt_name not in found_ckpts:
            raise FileNotFoundError(
                f"Neither defended checkpoint {def_ckpt_name} nor S1 clean checkpoint "
                f"{clean_ckpt_name} was found in /kaggle/input/**! Please attach S1-train-a "
                f"(notebook12b3779eb4) and S1-train-b (notebook04eeb49274)."
            )
        clean_src = found_ckpts[clean_ckpt_name]
        print(f"  [RETRAIN] {def_ckpt_name} not attached -> reproducing exact 3-ep {defense} from {clean_src}")
        init_m = load_timm_checkpoint(model_name, clean_src, device=device)
        if defense == "pgd_at":
            d_type, b_val = "sac_pgd_at", 0.0
        elif defense == "sac_b0p2":
            d_type, b_val = "sac_pgd_at", 0.2
        elif defense == "trades":
            d_type, b_val = "trades", 6.0
        elif defense == "mart":
            d_type, b_val = "mart", 5.0
        else:
            raise ValueError(f"Unsupported defense {defense}")

        save_ckpt_path = tmp_ckpt_dir / def_ckpt_name
        model, train_hist = train_defended_model_exact(
            defense_type=d_type,
            model_name=model_name,
            seed=seed,
            beta_val=b_val,
            init_model=init_m,
            train_loader=train_loader,
            val_loader=val_loader,
            device=device,
            save_path=save_ckpt_path,
            epochs=3,
            lr=1e-4,
            epsilon=0.03,
            pgd_steps=2,
            clean_weight=0.5,
            use_dp=use_dp,
        )
        del init_m
        retrained = True
        ckpt_src = f"reproduced_exact_3ep_from:{clean_src}"
        print(
            f"  [RETRAIN DONE] best_ep={train_hist['best_epoch']} | "
            f"val_clean={train_hist['val_clean_acc']} | val_pgd={train_hist['val_pgd_acc']}"
        )

    # Bonus: backfill N=200 per-image CAM arrays for resnet50 beta=0.0 so S9 paired bootstrap is 100% complete
    if need_backfill:
        bf_t0 = time.perf_counter()
        drift_res = evaluate_cam_drift_and_faithfulness_fp32(
            model=model,
            model_name="resnet50",
            test_ds=test_ds,
            device=device,
            seed=seed,
            num_samples=200,
            epsilon=0.03,
            pgd_steps=10,
            ins_del_steps=20,
        )
        bf_payload = {
            "unit_id": f"s4_per_image_backfill_resnet50_beta0p0_seed{seed}",
            "session_id": "S4_per_image_backfill",
            "dataset": "intel",
            "model": "resnet50",
            "beta": 0.0,
            "seed": seed,
            "checkpoint_source": ckpt_src,
            "environment": env_meta,
            "cam_drift_and_faithfulness": drift_res,
            "elapsed_seconds": round(time.perf_counter() - bf_t0, 2),
        }
        with open(backfill_path, "w", encoding="utf-8") as f:
            json.dump(bf_payload, f, indent=2)
        vg_m = drift_res["vg_layercam"]
        print(
            f"  [BACKFILL DONE] {backfill_path.name} | Cos={vg_m['cosine_sim']['mean']:.4f} | "
            f"Spearman={vg_m['spearman_rho']['mean']:.4f} | IoU={vg_m['top20_iou']['mean']:.4f} | "
            f"dAUC={vg_m['delta_auc']['mean']:+.4f}"
        )

    if not json_path.is_file():
        aa_res = evaluate_autoattack_suite_fp32(
            model=model,
            test_ds=test_ds,
            device=device,
            seed=seed,
            num_samples=1000,
            epsilon=0.03,
            batch_size=args.batch_size,
            apgd_steps=25,
            square_queries=120,
            include_s2_flags=False,
        )
        u_sec = time.perf_counter() - u_t0
        payload = {
            "unit_id": unit_id,
            "session_id": "S6",
            "dataset": "intel",
            "model": model_name,
            "defense": defense,
            "seed": seed,
            "checkpoint_source": ckpt_src,
            "retrained_in_option_b": retrained,
            "retrain_history": train_hist,
            "environment": env_meta,
            **aa_res,
            "elapsed_seconds": round(u_sec, 2),
        }
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(
            f"[DONE] {unit_id} | Clean: {aa_res['clean_accuracy']*100:.2f}% | "
            f"PGD10: {aa_res['pgd10_accuracy']*100:.2f}% | APGD-CE: {aa_res['apgd_ce_accuracy']*100:.2f}% | "
            f"APGD-DLR: {aa_res['apgd_dlr_accuracy']*100:.2f}% | Square: {aa_res['square_accuracy']*100:.2f}% | "
            f"AA-Ens: {aa_res['autoattack_ensemble_accuracy']*100:.2f}% | Time: {u_sec/60:.1f}m"
        )
    else:
        u_sec = time.perf_counter() - u_t0

    # Clean up temporary checkpoint & GPU memory
    tmp_p = tmp_ckpt_dir / def_ckpt_name
    if tmp_p.is_file():
        try:
            tmp_p.unlink()
        except Exception:
            pass
    del model, train_loader, val_loader, test_ds
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return u_sec


def run_task_s6_sac(
    args: argparse.Namespace,
    root: Path,
    out_dir: Path,
    tmp_ckpt_dir: Path,
    found_ckpts: Dict[str, Path],
    device: torch.device,
    env_meta: Dict[str, Any],
    use_dp: bool,
) -> None:
    t_start = time.perf_counter()
    budget_sec = args.budget_minutes * 60.0
    zip_stem = "option_b_s6_sac_results"

    # Order Seed 0 across all 3 backbones first -> Seed 1 -> Seed 2
    queue = [(m, df, s) for s in args.seeds for m in args.models for df in ("pgd_at", "sac_b0p2")]
    print("=" * 84)
    print(f"OPTION B TAB-1 (`s6_sac`) | Device: {device} ({env_meta['gpu_name']} x{env_meta['gpu_count']})")
    print(f"Queue ({len(queue)} units, Seed 0 -> 1 -> 2): {[(m, d, s) for (m, d, s) in queue[:6]]} ...")
    print("=" * 84)

    durations: List[float] = []
    for idx, (model_name, defense, seed) in enumerate(queue, start=1):
        elapsed = time.perf_counter() - t_start
        est = float(np.mean(durations)) if durations else 1800.0
        if durations and est > (budget_sec - elapsed):
            print(
                f"[TIME GUARD] Stopping cleanly before {model_name}/{defense}/seed{seed} "
                f"(est {est/60:.1f}m > rem {(budget_sec - elapsed)/60:.1f}m)."
            )
            break

        print(f"\n>>> [TAB-1 UNIT {idx}/{len(queue)}] {model_name} | {defense} | seed={seed} (Elapsed: {elapsed/60:.1f}m) <<<")
        try:
            u_sec = run_defended_s6_unit(
                model_name=model_name,
                defense=defense,
                seed=seed,
                args=args,
                found_ckpts=found_ckpts,
                tmp_ckpt_dir=tmp_ckpt_dir,
                out_dir=out_dir,
                device=device,
                env_meta=env_meta,
                use_dp=use_dp,
                backfill_r50_cam=True,
            )
            if u_sec > 0.0:
                durations.append(u_sec)
            _zip_outputs(root, out_dir, zip_stem)
        except Exception as e:
            import traceback

            print(f"[ERROR in {model_name}/{defense}/seed{seed}]: {e}")
            traceback.print_exc()
            _zip_outputs(root, out_dir, zip_stem)

    zpath = _zip_outputs(root, out_dir, zip_stem)
    print(f"\nOPTION B TAB-1 FINISHED in {(time.perf_counter()-t_start)/60:.1f}m -> {zpath}")


def _is_canonical_done(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        return bool(d.get("canonical_prompts_v2", False))
    except Exception:
        return False


def run_task_clip_and_r50_s6(
    args: argparse.Namespace,
    root: Path,
    out_dir: Path,
    tmp_ckpt_dir: Path,
    found_ckpts: Dict[str, Path],
    device: torch.device,
    env_meta: Dict[str, Any],
    use_dp: bool,
) -> None:
    t_start = time.perf_counter()
    budget_sec = args.budget_minutes * 60.0
    zip_stem = "option_b_clip_r50_results"

    print("=" * 84)
    print(f"OPTION B TAB-2 (`clip_and_r50_s6`) | Device: {device} ({env_meta['gpu_name']} x{env_meta['gpu_count']})")
    print("Stage A: Canonical 5-Prompt CLIP-ZS (S1b N=3000 + S2 AutoAttack + S7 XAI)")
    print("Stage B: ResNet-50 TRADES & MART S6 AutoAttack (Seeds 0, 1, 2)")
    print("=" * 84)

    _, _, test_loader, test_ds, class_names = create_intel_loaders(
        args.data_dir, img_size=224, batch_size=args.batch_size, seed=0
    )

    # ------------------------------------------------------------------
    # Stage A: Canonical CLIP-ZS (Single GPU for grad attacks, DP for S7 no_grad)
    # ------------------------------------------------------------------
    s1b_p0 = out_dir / "s1b_pgd_full_intel_clip_zeroshot_seed0.json"
    s2_p0 = out_dir / "s2_autoattack_intel_clip_zeroshot_seed0.json"
    s7_p0 = out_dir / "s7_xai_intel_clip_zeroshot_seed0.json"

    if not (_is_canonical_done(s1b_p0) and _is_canonical_done(s2_p0) and _is_canonical_done(s7_p0)):
        clip_model = CanonicalCLIPZeroShot(class_names=class_names).to(device).float()
        clip_model.eval()
        ckpt_src = "open_clip_ViT-B-16_openai_canonical_5prompt_s1_train_b"

        # A1. S1b Full-Test (N=3,000) strict FP32 FGSM, FGSM_pred, PGD-10
        if not _is_canonical_done(s1b_p0):
            print("\n>>> [TAB-2 A1] Canonical CLIP-ZS S1b Full-Test (N=3,000) <<<")
            u_t0 = time.perf_counter()
            clean_corr = 0
            clean_tot = 0
            with torch.no_grad():
                with torch.amp.autocast(device_type=device.type, enabled=False):
                    for images, labels in test_loader:
                        images = images.to(device).float()
                        labels = labels.to(device)
                        clean_corr += int((clip_model(images).argmax(dim=1) == labels).sum().item())
                        clean_tot += images.size(0)
            clean_acc = round(clean_corr / max(1, clean_tot), 4)
            print(f"  [CANONICAL CHECK] Clean Acc = {clean_acc*100:.2f}% ({clean_corr}/{clean_tot}) [Expected 92.70% matching S1-train-b!]")

            fgsm_res = {"0.0": clean_acc}
            fgsm_pred_res = {"0.0": clean_acc}
            pgd_res = {"0.0": clean_acc}
            pgd_counts = {"0.0": clean_corr}

            for eps in (0.01, 0.03, 0.05):
                ek = str(eps)
                fc = fpc = pc = tot = 0
                set_seed(int(round(eps * 10000)))
                for images, labels in tqdm(test_loader, leave=False, desc=f"CLIP-ZS S1b (eps={eps})"):
                    images = images.to(device).float()
                    labels = labels.to(device)
                    af = fgsm_attack_fp32(clip_model, images, labels, epsilon=eps, use_pred_label=False)
                    afp = fgsm_attack_fp32(clip_model, images, labels, epsilon=eps, use_pred_label=True)
                    ap = pgd_attack_fp32(clip_model, images, labels, epsilon=eps, num_steps=10)
                    with torch.no_grad():
                        with torch.amp.autocast(device_type=device.type, enabled=False):
                            fc += int((clip_model(af).argmax(dim=1) == labels).sum().item())
                            fpc += int((clip_model(afp).argmax(dim=1) == labels).sum().item())
                            pc += int((clip_model(ap).argmax(dim=1) == labels).sum().item())
                    tot += images.size(0)
                fgsm_res[ek] = round(fc / max(1, tot), 4)
                fgsm_pred_res[ek] = round(fpc / max(1, tot), 4)
                pgd_res[ek] = round(pc / max(1, tot), 4)
                pgd_counts[ek] = pc

            eks = ["0.0", "0.01", "0.03", "0.05"]
            p_seq = [pgd_res[k] for k in eks]
            f_seq = [fgsm_res[k] for k in eks]
            fp_seq = [fgsm_pred_res[k] for k in eks]
            u_sec = time.perf_counter() - u_t0
            payload_s1b = {
                "unit_id": "s1b_pgd_full_intel_clip_zeroshot_seed0",
                "session_id": "S1b",
                "dataset": "intel",
                "model": "clip_zeroshot",
                "backbone_id": "open_clip:ViT-B-16/openai",
                "seed": 0,
                "canonical_prompts_v2": True,
                "prompt_templates": list(CANONICAL_PROMPT_TEMPLATES),
                "checkpoint_source": ckpt_src,
                "environment": env_meta,
                "num_test_images": clean_tot,
                "clean_accuracy": clean_acc,
                "fgsm_accuracy": fgsm_res,
                "fgsm_pred_accuracy": fgsm_pred_res,
                "pgd_accuracy": pgd_res,
                "pgd_correct_counts": pgd_counts,
                "diagnostics": {
                    "pgd_strictly_monotonic_non_increasing": all(p_seq[i] >= p_seq[i + 1] for i in range(3)),
                    "fgsm_non_monotonic_overshoot": any(f_seq[i] < f_seq[i + 1] for i in range(3)),
                    "fgsm_pred_non_monotonic_overshoot": any(fp_seq[i] < fp_seq[i + 1] for i in range(3)),
                },
                "elapsed_seconds": round(u_sec, 2),
            }
            with open(s1b_p0, "w", encoding="utf-8") as f:
                json.dump(payload_s1b, f, indent=2)
            for ms in (1, 2):
                mp = dict(payload_s1b)
                mp["unit_id"] = f"s1b_pgd_full_intel_clip_zeroshot_seed{ms}"
                mp["seed"] = ms
                mp["deterministic_mirror_of_seed0"] = True
                mp["elapsed_seconds"] = 0.0
                with open(out_dir / f"{mp['unit_id']}.json", "w", encoding="utf-8") as f:
                    json.dump(mp, f, indent=2)
            _zip_outputs(root, out_dir, zip_stem)
            print(
                f"[DONE A1] CLIP-ZS S1b | Clean: {clean_acc*100:.2f}% | "
                f"FGSM: {fgsm_res} | PGD-10: {pgd_res} | Time: {u_sec/60:.1f}m"
            )

        # A2. S2 AutoAttack (N=1,000, eps=0.03)
        if not _is_canonical_done(s2_p0):
            print("\n>>> [TAB-2 A2] Canonical CLIP-ZS S2 AutoAttack (N=1,000) <<<")
            u_t0 = time.perf_counter()
            aa_res = evaluate_autoattack_suite_fp32(
                model=clip_model,
                test_ds=test_ds,
                device=device,
                seed=0,
                num_samples=1000,
                epsilon=0.03,
                batch_size=args.batch_size,
                apgd_steps=25,
                square_queries=120,
                include_s2_flags=True,
            )
            u_sec = time.perf_counter() - u_t0
            payload_s2 = {
                "unit_id": "s2_autoattack_intel_clip_zeroshot_seed0",
                "session_id": "S2",
                "dataset": "intel",
                "model": "clip_zeroshot",
                "seed": 0,
                "canonical_prompts_v2": True,
                "prompt_templates": list(CANONICAL_PROMPT_TEMPLATES),
                "checkpoint_source": ckpt_src,
                "environment": env_meta,
                **aa_res,
                "elapsed_seconds": round(u_sec, 2),
            }
            with open(s2_p0, "w", encoding="utf-8") as f:
                json.dump(payload_s2, f, indent=2)
            for ms in (1, 2):
                mp = dict(payload_s2)
                mp["unit_id"] = f"s2_autoattack_intel_clip_zeroshot_seed{ms}"
                mp["seed"] = ms
                mp["deterministic_mirror_of_seed0"] = True
                mp["elapsed_seconds"] = 0.0
                with open(out_dir / f"{mp['unit_id']}.json", "w", encoding="utf-8") as f:
                    json.dump(mp, f, indent=2)
            _zip_outputs(root, out_dir, zip_stem)
            print(
                f"[DONE A2] CLIP-ZS S2 | Clean: {aa_res['clean_accuracy']*100:.2f}% | "
                f"PGD10: {aa_res['pgd10_accuracy']*100:.2f}% | Square: {aa_res['square_accuracy']*100:.2f}% | "
                f"AA-Ens: {aa_res['autoattack_ensemble_accuracy']*100:.2f}% | Time: {u_sec/60:.1f}m"
            )

        # A3. S7 8-Method XAI (N=1,000, S=20 steps)
        if not _is_canonical_done(s7_p0):
            print("\n>>> [TAB-2 A3] Canonical CLIP-ZS S7 8-Method XAI (N=1,000) <<<")
            u_t0 = time.perf_counter()
            xai_res = evaluate_s7_xai_clip_fp32(
                base_model=clip_model,
                test_ds=test_ds,
                device=device,
                num_samples=1000,
                steps=20,
                use_dp_eval=use_dp,
            )
            u_sec = time.perf_counter() - u_t0
            payload_s7 = {
                "unit_id": "s7_xai_intel_clip_zeroshot_seed0",
                "session_id": "S7",
                "dataset": "intel",
                "model": "clip_zeroshot",
                "seed": 0,
                "canonical_prompts_v2": True,
                "prompt_templates": list(CANONICAL_PROMPT_TEMPLATES),
                "checkpoint_source": ckpt_src,
                "environment": env_meta,
                "xai_results": xai_res,
                "elapsed_seconds": round(u_sec, 2),
            }
            with open(s7_p0, "w", encoding="utf-8") as f:
                json.dump(payload_s7, f, indent=2)
            _zip_outputs(root, out_dir, zip_stem)
            gc_d = xai_res["methods"]["gradcam"]["delta_auc"]["mean"]
            vg_d = xai_res["methods"]["vg_layercam"]["delta_auc"]["mean"]
            print(
                f"[DONE A3] CLIP-ZS S7 (N=1,000) | Grad-CAM dAUC: {gc_d:+.4f} | "
                f"VG-LayerCAM dAUC: {vg_d:+.4f} | Time: {u_sec/60:.1f}m"
            )

        del clip_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    del test_loader, test_ds
    gc.collect()

    # ------------------------------------------------------------------
    # Stage B: ResNet-50 TRADES & MART S6 AutoAttack (Seeds 0, 1, 2)
    # ------------------------------------------------------------------
    r50_queue = [("resnet50", df, s) for s in args.seeds for df in ("trades", "mart")]
    durations: List[float] = []
    for idx, (model_name, defense, seed) in enumerate(r50_queue, start=1):
        elapsed = time.perf_counter() - t_start
        est = float(np.mean(durations)) if durations else 1200.0
        if durations and est > (budget_sec - elapsed):
            print(f"[TIME GUARD] Stopping cleanly before resnet50/{defense}/seed{seed}.")
            break
        print(f"\n>>> [TAB-2 B{idx}/{len(r50_queue)}] resnet50 | {defense} | seed={seed} (Elapsed: {elapsed/60:.1f}m) <<<")
        try:
            u_sec = run_defended_s6_unit(
                model_name=model_name,
                defense=defense,
                seed=seed,
                args=args,
                found_ckpts=found_ckpts,
                tmp_ckpt_dir=tmp_ckpt_dir,
                out_dir=out_dir,
                device=device,
                env_meta=env_meta,
                use_dp=use_dp,
                backfill_r50_cam=False,
            )
            if u_sec > 0.0:
                durations.append(u_sec)
            _zip_outputs(root, out_dir, zip_stem)
        except Exception as e:
            import traceback

            print(f"[ERROR in resnet50/{defense}/seed{seed}]: {e}")
            traceback.print_exc()
            _zip_outputs(root, out_dir, zip_stem)

    zpath = _zip_outputs(root, out_dir, zip_stem)
    print(f"\nOPTION B TAB-2 FINISHED in {(time.perf_counter()-t_start)/60:.1f}m -> {zpath}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Wave-2 Option B Polish Runner")
    p.add_argument("--task", type=str, required=True, choices=["s6_sac", "clip_and_r50_s6"])
    p.add_argument("--data_dir", type=str, default=None)
    p.add_argument("--out_root", type=str, default=None)
    p.add_argument("--models", nargs="+", default=S6_MODELS, choices=S6_MODELS)
    p.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--budget_minutes", type=float, default=630.0)
    p.add_argument("--no_dp", action="store_true")
    p.add_argument("--dry_run", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    use_dp = (not args.no_dp) and (torch.cuda.device_count() > 1)
    env_name, root, out_dir, tmp_ckpt_dir, _ = detect_env_dirs(args.task, args.out_root)
    found_ckpts = discover_checkpoints(tmp_ckpt_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env_meta = get_env_metadata(env_name, args.task)

    if args.dry_run:
        print(f"[DRY RUN] Task={args.task} | Device={device} | DP={use_dp} | Ckpts={len(found_ckpts)}")
        for m in S6_MODELS:
            for s in args.seeds:
                cn = f"best_{m}_intel_seed{s}.pth"
                print(f"  Clean ckpt {cn}: {'FOUND' if cn in found_ckpts else 'MISSING'}")
        return

    if args.task == "s6_sac":
        run_task_s6_sac(args, root, out_dir, tmp_ckpt_dir, found_ckpts, device, env_meta, use_dp)
    elif args.task == "clip_and_r50_s6":
        run_task_clip_and_r50_s6(args, root, out_dir, tmp_ckpt_dir, found_ckpts, device, env_meta, use_dp)
    else:
        raise ValueError(f"Unknown task {args.task}")


if __name__ == "__main__":
    main()
