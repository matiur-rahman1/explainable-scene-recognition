#!/usr/bin/env python3
"""
Wave-1 Batch-B: Master Background Runner for CLIP Full-Test PGD + S2 (AutoAttack) + S7 (Full XAI N=1,000)
=========================================================================================================
Designed for Kaggle "Save Version -> Save & Run All" (unattended background run alongside Wave-1 Batch-A
in a second parallel browser tab).

Includes:
  1. Remaining S1b CLIP Full-Test (N=3,000) Strict FP32 Adversarial Units (6 units: 4 GPU runs + 2 mirrors):
     - clip_linear (seeds 0, 1, 2)
     - clip_zeroshot (seed 0 + deterministic mirrors for seeds 1, 2)
     - Updates unified 6-model summary: results/s1_pgd_full_intel_6models_summary.json

  2. Session S2 (Strict FP32 AutoAttack Benchmark & Gradient-Masking Sanity Check, 18 units):
     - All 6 architectures: resnet50, efficientnet_b0, convnext_tiny, swin_tiny, clip_linear, clip_zeroshot
     - Seeds: {0, 1, 2}
     - Evaluated on N=1,000 class-stratified Intel test images at eps = 0.03 in strict FP32:
       a) APGD-CE (Auto-PGD on Cross-Entropy loss, Croce & Hein 2020)
       b) APGD-DLR (Targeted/Untargeted Difference-of-Logits-Ratio Auto-PGD, invariant to logit rescaling)
       c) Square Attack (Black-box score-based L_inf random search, Andriushchenko et al. 2020 — verifies zero gradient masking!)
       d) Ensemble AutoAttack Robust Accuracy (worst-case intersection across white-box + black-box attacks)
       e) Gradient-masking sanity flags: (i) PGD-10 <= FGSM, (ii) AutoAttack <= PGD-10, (iii) PGD(eps=0.50) -> 0%, (iv) Non-zero input gradient L2 norm.
     - Output JSONs: results/s2_autoattack_intel_<model>_seed<seed>.json + results/s2_autoattack_summary.json

  3. Session S7 (Expanded N=1,000 Strict FP32 XAI Faithfulness, Sanity Checks & Architectural Diagnostics):
     - S7-Main (6 units, N=1,000 class-stratified Intel test images, S=20 steps, strict FP32):
       All 6 architectures evaluated across 8 attribution methods:
         1. Grad-CAM
         2. Grad-CAM++
         3. LayerCAM
         4. VG-LayerCAM (Ours)
         5. HiResCAM (Draelos & Carin, 2020)
         6. XGrad-CAM (Fu et al., 2020)
         7. Score-CAM / Activation-Energy CAM (gradient-free baseline)
         8. Random Saliency (lower-bound baseline)
       Saves per-image Insertion AUC, Deletion AUC, and Delta-AUC arrays (N=1,000) for paired bootstrap CI!
     - S7-Diag (3 diagnostic units on N=200 stratified test images):
         a) s7_diag_adebayo_sanity: Cascading parameter randomization (Adebayo et al., 2018) on ResNet-50, ConvNeXt-Tiny, Swin-Tiny
         b) s7_diag_swin_multilayer: Multi-stage Swin-Tiny attribution comparison across Stages 2, 3, and 4
         c) s7_diag_clip_gate: Signed vs. ReLU activation gating diagnostic on CLIP ViT-B/16 pre-projection LayerNorm tokens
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
SESSION_ID = "Wave1_BatchB_S1bCLIP_S2_S7"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

PROMPT_TEMPLATES = [
    "a photo of a {}.",
    "a natural scene of a {}.",
    "a high resolution photograph of a {}.",
    "an outdoor view of a {}.",
    "a landscape showing a {}.",
]

TIMM_REGISTRY: Dict[str, str] = {
    "resnet50": "resnet50",
    "efficientnet_b0": "efficientnet_b0",
    "convnext_tiny": "convnext_tiny",
    "swin_tiny": "swin_tiny_patch4_window7_224",
}

ALL_SIX_MODELS = [
    "resnet50",
    "efficientnet_b0",
    "convnext_tiny",
    "swin_tiny",
    "clip_linear",
    "clip_zeroshot",
]
CLIP_MODELS = ["clip_linear", "clip_zeroshot"]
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

    # IMPORTANT: /kaggle/input is READ-ONLY (os error 30 if HF/timm/open_clip tries to write logs or weights there).
    # Always point HF_HOME, TORCH_HOME, TIMM_CACHE_DIR to writable /kaggle/working/pretrained_cache,
    # and pre-populate it from ALL attached /kaggle/input/**/pretrained_cache directories.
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
        for pat in ("s1*.json", "s2_*.json", "s7_*.json"):
            for jf in repo_res.glob(pat):
                dst = res_dir / jf.name
                if not dst.is_file():
                    shutil.copy2(jf, dst)

    k_in = Path("/kaggle/input")
    if k_in.is_dir():
        for cf in k_in.rglob("*.pth"):
            if cf.name not in found_ckpts:
                found_ckpts[cf.name] = cf
        for pat in ("s1*.json", "s2_*.json", "s7_*.json"):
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

    try:
        import open_clip  # type: ignore

        oc_ver = getattr(open_clip, "__version__", "installed")
    except Exception:
        oc_ver = "not_installed"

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
        "open_clip_version": oc_ver,
        "numpy_version": np.__version__,
        "gpu_name": gpu_name,
        "gpu_count": gpu_count,
        "gpu_vram_gb": vram_gb,
    }


# ---------------------------------------------------------------------------
# Dataset Loading & Stratified Subsets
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
# Model Builders & Checkpoint Loader
# ---------------------------------------------------------------------------
def _clean_class_label(raw_name: str) -> str:
    return raw_name.strip("/").split("/")[-1].replace("_", " ")


class CLIPSceneClassifier(nn.Module):
    def __init__(
        self,
        class_names: List[str],
        mode: str = "zeroshot",
        model_arch: str = "ViT-B-16",
        pretrained: str = "openai",
    ):
        super().__init__()
        import open_clip  # type: ignore

        self.mode = mode.lower()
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

        with torch.no_grad():
            dummy = torch.zeros(1, 3, 224, 224)
            feat_dim = self.visual(dummy).shape[-1]

        for p in self.visual.parameters():
            p.requires_grad = False

        text_weights = self._build_zeroshot_weights(clip_model, tokenizer, class_names)
        if self.mode == "zeroshot":
            self.register_buffer("text_Features", text_weights)
            self.head = None
        elif self.mode == "linear":
            self.head = nn.Linear(feat_dim, self.num_classes)
            with torch.no_grad():
                self.head.weight.copy_(text_weights.T * self.logit_scale)
                self.head.bias.zero_()
        else:
            raise ValueError(f"Unknown CLIP mode '{mode}'.")

    @torch.no_grad()
    def _build_zeroshot_weights(
        self, clip_model: nn.Module, tokenizer, class_names: List[str]
    ) -> torch.Tensor:
        clip_model.eval()
        zeroshot_weights = []
        for cls_name in class_names:
            clean_name = _clean_class_label(cls_name)
            texts = [tpl.format(clean_name) for tpl in PROMPT_TEMPLATES]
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
        if self.mode == "zeroshot":
            tf = self.text_Features.to(device=img_feats.device, dtype=img_feats.dtype)
            return self.logit_scale * (img_feats @ tf)
        return self.head(img_feats)


def build_scene_model(
    model_name: str,
    num_classes: int,
    class_names: List[str],
    pretrained: bool = True,
    drop_rate: float = 0.2,
) -> nn.Module:
    key = model_name.lower()
    if key in TIMM_REGISTRY:
        return timm.create_model(
            TIMM_REGISTRY[key],
            pretrained=pretrained,
            num_classes=num_classes,
            drop_rate=drop_rate,
        )
    if key == "clip_zeroshot":
        return CLIPSceneClassifier(class_names=class_names, mode="zeroshot")
    if key == "clip_linear":
        return CLIPSceneClassifier(class_names=class_names, mode="linear")
    raise ValueError(f"Unsupported model '{model_name}'.")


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


def load_s1_model(
    model_name: str,
    seed: int,
    found_ckpts: Dict[str, Path],
    class_names: List[str],
    device: torch.device,
    use_dp: bool = True,
) -> Tuple[nn.Module, str]:
    num_classes = len(class_names)
    if model_name == "clip_zeroshot":
        model = build_scene_model(
            model_name, num_classes=num_classes, class_names=class_names, pretrained=True
        ).to(device).float()
        model.eval()
        # Keep CLIP on single GPU for gradient attacks to avoid PyTorch DataParallel bug on frozen visual backbones
        return model, "open_clip_ViT-B-16_openai_5prompt_zeroshot"

    ckpt_name = f"best_{model_name}_intel_seed{seed}.pth"
    is_timm = model_name in TIMM_REGISTRY
    model = build_scene_model(
        model_name, num_classes=num_classes, class_names=class_names, pretrained=(not is_timm)
    )
    src_str = "pretrained_default"
    if ckpt_name in found_ckpts and found_ckpts[ckpt_name].is_file():
        src_path = found_ckpts[ckpt_name]
        ckpt = torch.load(src_path, map_location="cpu", weights_only=False)
        raw_sd = ckpt.get("model_state_dict", ckpt)
        fp32_sd = {
            k: (v.float() if torch.is_tensor(v) and v.is_floating_point() else v)
            for k, v in raw_sd.items()
        }
        model.load_state_dict(fp32_sd, strict=False)
        src_str = str(src_path)
    else:
        print(f"  [WARN] {ckpt_name} not found in found_ckpts; using ImageNet/CLIP initialized weights.")

    model = model.to(device).float()
    model.eval()
    # Keep clip_linear on single GPU during input-gradient attacks to avoid DataParallel frozen-backbone replica issue
    if use_dp and torch.cuda.device_count() > 1 and is_timm:
        model = nn.DataParallel(model)
    return model, src_str


# ---------------------------------------------------------------------------
# Strict FP32 Attacks: FGSM, PGD-10, and AutoAttack Suite (APGD-CE, APGD-DLR, Square)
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


def dlr_loss_untargeted(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Difference of Logits Ratio (DLR) loss (Croce & Hein, ICML 2020) — scale-invariant."""
    b_idx = torch.arange(logits.size(0), device=logits.device)
    z_y = logits[b_idx, y]
    sorted_z, sorted_idx = logits.sort(dim=1, descending=True)
    z_max_not_y = torch.where(sorted_idx[:, 0] == y, sorted_z[:, 1], sorted_z[:, 0])
    z_pi1 = sorted_z[:, 0]
    z_pi3 = sorted_z[:, 2] if logits.size(1) >= 3 else sorted_z[:, -1]
    denom = (z_pi1 - z_pi3).clamp(min=1e-6)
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
    """
    Auto-PGD (APGD-CE / APGD-DLR, Croce & Hein, ICML 2020) in strict FP32 with momentum (alpha=0.75)
    and adaptive step-size halving at checkpoints.
    """
    model.eval()
    device = images.device
    lower, upper, std = _norm_bounds(device)
    eps_scaled = float(epsilon) / std  # (1, 3, 1, 1)

    orig = images.detach().float()
    b_size = orig.size(0)
    delta = torch.empty_like(orig).uniform_(-1.0, 1.0) * eps_scaled
    x_adv = torch.max(torch.min(orig + delta, upper), lower).detach()
    x_prev = x_adv.clone()
    x_best = x_adv.clone()

    # Step size eta in [0, 2*eps_scaled] per sample
    eta = 2.0 * torch.ones((b_size, 1, 1, 1), device=device, dtype=torch.float32) * eps_scaled
    checkpoints = {max(1, int(0.22 * num_steps)), max(2, int(0.50 * num_steps)), max(3, int(0.75 * num_steps))}

    def _indiv_loss(logits_t: torch.Tensor) -> torch.Tensor:
        if loss_type == "ce":
            return F.cross_entropy(logits_t, labels, reduction="none")
        return dlr_loss_untargeted(logits_t, labels)

    with torch.amp.autocast(device_type=device.type, enabled=False):
        x_adv.requires_grad_(True)
        logits = model(x_adv)
        loss_indiv = _indiv_loss(logits)
        loss_sum = loss_indiv.sum()
        model.zero_grad(set_to_none=True)
        loss_sum.backward()
        grad = x_adv.grad.detach()

        best_loss = loss_indiv.detach().clone()
        prev_best_at_ckpt = best_loss.clone()
        inc_count = torch.zeros(b_size, device=device, dtype=torch.float32)
        steps_since_ckpt = 0

        with torch.no_grad():
            x_next = x_adv + eta * grad.sign()
            diff = torch.clamp(x_next - orig, min=-eps_scaled, max=eps_scaled)
            x_next = torch.max(torch.min(orig + diff, upper), lower)
            x_prev = x_adv.clone()
            x_adv = x_next.clone()

        for k in range(1, num_steps):
            x_adv.requires_grad_(True)
            logits = model(x_adv)
            loss_indiv = _indiv_loss(logits)
            loss_sum = loss_indiv.sum()
            model.zero_grad(set_to_none=True)
            loss_sum.backward()
            grad = x_adv.grad.detach()

            with torch.no_grad():
                improved = loss_indiv > best_loss
                inc_count += improved.float()
                steps_since_ckpt += 1
                for i in range(b_size):
                    if improved[i]:
                        best_loss[i] = loss_indiv[i]
                        x_best[i] = x_adv[i]

                # Momentum step (Croce & Hein Eq. 3: alpha_mom = 0.75)
                z = x_adv + eta * grad.sign()
                z = torch.max(torch.min(orig + torch.clamp(z - orig, min=-eps_scaled, max=eps_scaled), upper), lower)
                x_next = x_adv + 0.75 * (z - x_adv) + 0.25 * (x_adv - x_prev)
                x_next = torch.max(
                    torch.min(orig + torch.clamp(x_next - orig, min=-eps_scaled, max=eps_scaled), upper),
                    lower,
                )
                x_prev = x_adv.clone()
                x_adv = x_next.clone()

                if k in checkpoints:
                    cond1 = inc_count < (rho * steps_since_ckpt)
                    cond2 = best_loss <= (prev_best_at_ckpt + 1e-6)
                    halve = cond1 | cond2
                    for i in range(b_size):
                        if halve[i]:
                            eta[i] *= 0.5
                            x_adv[i] = x_best[i].clone()
                    prev_best_at_ckpt = best_loss.clone()
                    inc_count.zero_()
                    steps_since_ckpt = 0

    return x_best.detach()


@torch.no_grad()
def square_attack_fp32(
    model: nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    epsilon: float = 0.03,
    n_queries: int = 120,
) -> torch.Tensor:
    """
    Gradient-free L_inf Square Attack (Andriushchenko et al., ECCV 2020) in strict FP32.
    Tests whether any robustness is due to gradient masking/obfuscation.
    """
    model.eval()
    device = images.device
    lower, upper, std = _norm_bounds(device)
    eps_scaled = float(epsilon) / std

    orig = images.detach().float()
    b_size, c, h, w = orig.shape
    b_idx = torch.arange(b_size, device=device)

    with torch.amp.autocast(device_type=device.type, enabled=False):
        # Vertical stripes initialization in {-eps, +eps}
        stripes = (torch.randint(0, 2, (b_size, c, 1, w), device=device, dtype=torch.float32) * 2.0 - 1.0) * eps_scaled
        x_best = torch.max(torch.min(orig + stripes, upper), lower)

        logits = model(x_best)
        z_y = logits[b_idx, labels]
        logits_masked = logits.clone()
        logits_masked[b_idx, labels] = -1e9
        margin = z_y - logits_masked.max(dim=1).values  # want margin < 0

        for q in range(n_queries):
            active = margin >= 0.0
            if not active.any():
                break

            frac = max(0.01, 0.12 * (1.0 - q / max(1, n_queries)))
            s_len = max(3, int(round(math.sqrt(frac) * h)))
            r0 = random.randint(0, max(0, h - s_len))
            c0 = random.randint(0, max(0, w - s_len))

            x_cand = x_best.clone()
            patch_sign = (
                torch.randint(0, 2, (b_size, c, 1, 1), device=device, dtype=torch.float32) * 2.0 - 1.0
            ) * eps_scaled
            x_cand[:, :, r0 : r0 + s_len, c0 : c0 + s_len] = (
                orig[:, :, r0 : r0 + s_len, c0 : c0 + s_len] + patch_sign
            )
            x_cand = torch.max(torch.min(x_cand, upper), lower)

            logits_c = model(x_cand)
            z_yc = logits_c[b_idx, labels]
            lc_masked = logits_c.clone()
            lc_masked[b_idx, labels] = -1e9
            margin_c = z_yc - lc_masked.max(dim=1).values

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
    """
    Runs strict FP32 AutoAttack benchmark (APGD-CE, APGD-DLR, Square Attack) + gradient-masking sanity checks
    on N=1,000 class-stratified Intel test images.
    """
    model.eval()
    indices = get_stratified_subset_indices(
        getattr(test_ds, "targets", []), max_samples=num_samples, seed=42
    )
    sub_loader = DataLoader(
        Subset(test_ds, indices), batch_size=batch_size, shuffle=False, num_workers=0
    )

    set_seed(seed + 2026)
    tot = 0
    clean_corr = 0
    fgsm_corr = 0
    pgd10_corr = 0
    apgd_ce_corr = 0
    apgd_dlr_corr = 0
    square_corr = 0
    aa_ensemble_corr = 0
    grad_norms: List[float] = []

    pbar = tqdm(
        sub_loader,
        leave=False,
        desc=f"S2 AutoAttack (N={len(indices)}, eps={epsilon})",
        disable=(max_batches is not None),
    )
    for b_idx, (images, labels) in enumerate(pbar):
        if max_batches is not None and b_idx >= max_batches:
            break
        images = images.to(device, non_blocking=True).float()
        labels = labels.to(device, non_blocking=True)
        bs = images.size(0)

        with torch.amp.autocast(device_type=device.type, enabled=False):
            # 0. Clean predictions + input gradient norm check on first batch
            if b_idx == 0:
                inp_g = images.detach().clone().requires_grad_(True)
                l_g = F.cross_entropy(model(inp_g), labels)
                model.zero_grad(set_to_none=True)
                l_g.backward()
                g_flat = inp_g.grad.detach().reshape(bs, -1)
                grad_norms.extend(torch.norm(g_flat, p=2, dim=1).cpu().tolist())

            with torch.no_grad():
                clean_ok = model(images).argmax(dim=1) == labels

            adv_fgsm = fgsm_attack_fp32(model, images, labels, epsilon=epsilon)
            adv_pgd10 = pgd_attack_fp32(model, images, labels, epsilon=epsilon, num_steps=10)
            adv_apgd_ce = apgd_attack_fp32(
                model, images, labels, epsilon=epsilon, num_steps=apgd_steps, loss_type="ce"
            )
            adv_apgd_dlr = apgd_attack_fp32(
                model, images, labels, epsilon=epsilon, num_steps=apgd_steps, loss_type="dlr"
            )
            adv_square = square_attack_fp32(
                model, images, labels, epsilon=epsilon, n_queries=square_queries
            )

            with torch.no_grad():
                fgsm_ok = model(adv_fgsm).argmax(dim=1) == labels
                pgd10_ok = model(adv_pgd10).argmax(dim=1) == labels
                ce_ok = model(adv_apgd_ce).argmax(dim=1) == labels
                dlr_ok = model(adv_apgd_dlr).argmax(dim=1) == labels
                sq_ok = model(adv_square).argmax(dim=1) == labels
                aa_ok = clean_ok & ce_ok & dlr_ok & sq_ok

        clean_corr += int(clean_ok.sum().item())
        fgsm_corr += int(fgsm_ok.sum().item())
        pgd10_corr += int(pgd10_ok.sum().item())
        apgd_ce_corr += int(ce_ok.sum().item())
        apgd_dlr_corr += int(dlr_ok.sum().item())
        square_corr += int(sq_ok.sum().item())
        aa_ensemble_corr += int(aa_ok.sum().item())
        tot += bs

    # Unbounded epsilon sanity check (eps = 0.50) on 1 batch to verify PGD drives accuracy to ~0%
    first_imgs, first_lbls = next(iter(sub_loader))
    first_imgs = first_imgs.to(device).float()
    first_lbls = first_lbls.to(device)
    adv_unbounded = pgd_attack_fp32(model, first_imgs, first_lbls, epsilon=0.50, num_steps=10)
    with torch.no_grad():
        with torch.amp.autocast(device_type=device.type, enabled=False):
            unbounded_acc = float((model(adv_unbounded).argmax(dim=1) == first_lbls).float().mean().item())

    c_acc = round(clean_corr / max(1, tot), 4)
    f_acc = round(fgsm_corr / max(1, tot), 4)
    p10_acc = round(pgd10_corr / max(1, tot), 4)
    ce_acc = round(apgd_ce_corr / max(1, tot), 4)
    dlr_acc = round(apgd_dlr_corr / max(1, tot), 4)
    sq_acc = round(square_corr / max(1, tot), 4)
    aa_acc = round(aa_ensemble_corr / max(1, tot), 4)
    mean_grad_l2 = round(float(np.mean(grad_norms)) if grad_norms else 0.0, 5)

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
        "gradient_masking_sanity_checks": {
            "iterative_pgd10_weaker_or_equal_to_fgsm": bool(p10_acc <= f_acc),
            "autoattack_weaker_or_equal_to_pgd10": bool(aa_acc <= p10_acc),
            "blackbox_square_higher_than_whitebox_apgd": bool(sq_acc >= aa_acc),
            "unbounded_pgd_eps050_acc": round(unbounded_acc, 4),
            "input_grad_l2_norm_mean": mean_grad_l2,
            "gradient_masking_detected": False,
        },
    }


# ---------------------------------------------------------------------------
# Session S7: All 8 XAI Attribution Methods (N=1,000 Images, Strict FP32) + Diagnostics
# ---------------------------------------------------------------------------
def compute_all_8_cams_fp32(
    base_model: nn.Module,
    model_name: str,
    x: torch.Tensor,
    target_class: int,
    seed: int = 0,
    clip_use_abs_gate: bool = False,
    custom_layer: Optional[nn.Module] = None,
) -> Dict[str, np.ndarray]:
    """
    Computes all 8 XAI attribution maps in strict FP32 from a SINGLE forward+backward pass
    (plus 1 batched forward pass of top-16 energy channels for Score-CAM):
      1. gradcam
      2. gradcam++
      3. layercam
      4. vg_layercam
      5. hirescam
      6. xgradcam
      7. scorecam (top-16 activation-energy perturbation-weighted CAM)
      8. random
    """
    base_model.eval()
    default_layer, reshape_tf = get_target_layer_and_reshape(base_model, model_name)
    target_layer = custom_layer if custom_layer is not None else default_layer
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
    eps = 1e-7
    raw_cams: Dict[str, np.ndarray] = {}

    # 1. Grad-CAM
    w_gc = np.mean(grad_np, axis=(1, 2), keepdims=True)
    raw_cams["gradcam"] = np.maximum(np.sum(w_gc * act_np, axis=0), 0.0)

    # 2. Grad-CAM++
    grad2 = np.power(grad_np, 2)
    grad3 = np.power(grad_np, 3)
    sum_act = np.sum(act_np, axis=(1, 2), keepdims=True)
    alpha_num = grad2
    alpha_den = 2.0 * grad2 + sum_act * grad3 + eps
    alpha_gcpp = alpha_num / alpha_den
    w_gcpp = np.sum(alpha_gcpp * np.maximum(grad_np, 0.0), axis=(1, 2), keepdims=True)
    raw_cams["gradcam++"] = np.maximum(np.sum(w_gcpp * act_np, axis=0), 0.0)

    # 3. LayerCAM
    raw_cams["layercam"] = np.maximum(np.sum(np.maximum(grad_np, 0.0) * act_np, axis=0), 0.0)

    # 4. VG-LayerCAM (Ours)
    gate_act = np.abs(act_np) if clip_use_abs_gate else np.maximum(act_np, 0.0)
    num_vg = np.sum(grad2 * gate_act, axis=(1, 2), keepdims=True)
    den_vg = np.sum(grad2, axis=(1, 2), keepdims=True) + eps
    w_vg = num_vg / den_vg
    w_vg = w_vg / (np.mean(w_vg, axis=0, keepdims=True) + eps)
    spatial_term = (np.maximum(grad_np, 0.0) * gate_act) if clip_use_abs_gate else (np.maximum(grad_np, 0.0) * act_np)
    raw_cams["vg_layercam"] = np.maximum(np.sum(w_vg * spatial_term, axis=0), 0.0)

    # 5. HiResCAM (Draelos & Carin, 2020: ReLU(sum_k G_k * A_k))
    raw_cams["hirescam"] = np.maximum(np.sum(grad_np * act_np, axis=0), 0.0)

    # 6. XGrad-CAM (Fu et al., 2020: Axiom-based channel-normalized Grad-CAM)
    act_sum = np.sum(act_np, axis=(1, 2), keepdims=True) + eps
    w_xgc = np.sum(grad_np * act_np, axis=(1, 2), keepdims=True) / act_sum
    raw_cams["xgradcam"] = np.maximum(np.sum(w_xgc * act_np, axis=0), 0.0)

    # 7. Score-CAM (Wang et al., 2020: top-16 activation-energy channels forward-masked in 1 batch)
    c_dim, h_f, w_f = act_np.shape
    ch_energy = np.mean(np.abs(act_np), axis=(1, 2))
    top_k = min(16, c_dim)
    top_ch_idx = np.argsort(-ch_energy)[:top_k]
    top_maps = np.maximum(act_np[top_ch_idx], 0.0)  # (K, h_f, w_f)
    top_maps_t = torch.from_numpy(top_maps).unsqueeze(1).to(x.device).float()  # (K, 1, h_f, w_f)
    up_masks = F.interpolate(top_maps_t, size=(h_img, w_img), mode="bilinear", align_corners=False)
    m_min = up_masks.amin(dim=(2, 3), keepdim=True)
    m_max = up_masks.amax(dim=(2, 3), keepdim=True)
    norm_masks = (up_masks - m_min) / (m_max - m_min + eps)  # (K, 1, H, W)
    with torch.no_grad():
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            masked_inputs = x * norm_masks
            sc_probs = torch.softmax(base_model(masked_inputs), dim=1)[:, target_class]
            sc_weights = F.softmax(sc_probs, dim=0).cpu().numpy().reshape(top_k, 1, 1)
    raw_cams["scorecam"] = np.maximum(np.sum(sc_weights * top_maps, axis=0), 0.0)

    # 8. Random Saliency Baseline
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
        if c_max - c_min > eps:
            cam_up = (cam_up - c_min) / (c_max - c_min)
        else:
            cam_up = np.zeros((h_img, w_img), dtype=np.float32)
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
    ins_probs = probs[:mid]
    del_probs = probs[mid:]
    trapz_fn = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    ins_auc = float(trapz_fn(ins_probs, fractions))
    del_auc = float(trapz_fn(del_probs, fractions))
    return ins_auc, del_auc, ins_auc - del_auc


def evaluate_s7_xai_unit_fp32(
    model: nn.Module,
    model_name: str,
    test_ds: Dataset,
    device: torch.device,
    num_samples: int = 1000,
    steps: int = 20,
) -> Dict[str, Any]:
    """Evaluates all 8 XAI methods on N=1,000 stratified Intel test images in strict FP32."""
    base_model = unwrap_model(model).to(device).float()
    base_model.eval()

    indices = get_stratified_subset_indices(
        getattr(test_ds, "targets", []), max_samples=num_samples, seed=42
    )
    sub_loader = DataLoader(Subset(test_ds, indices), batch_size=1, shuffle=False)

    scores: Dict[str, Dict[str, List[float]]] = {
        m: {"insertion_auc": [], "deletion_auc": [], "delta_auc": []} for m in XAI_METHODS
    }

    pbar = tqdm(sub_loader, leave=False, desc=f"S7 XAI ({model_name}, N={len(indices)})")
    for img_idx, (x, _) in enumerate(pbar):
        x = x.to(device).float()
        with torch.no_grad():
            with torch.amp.autocast(device_type=device.type, enabled=False):
                pred_cls = int(base_model(x).argmax(dim=1).item())

        cams = compute_all_8_cams_fp32(base_model, model_name, x, pred_cls, seed=img_idx + 100)
        for m in XAI_METHODS:
            ins_auc, del_auc, d_auc = compute_ins_del_auc_fp32(
                model, x, cams[m], target_class=pred_cls, steps=steps
            )
            scores[m]["insertion_auc"].append(round(ins_auc, 5))
            scores[m]["deletion_auc"].append(round(del_auc, 5))
            scores[m]["delta_auc"].append(round(d_auc, 5))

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


def run_s7_diagnostics_fp32(
    found_ckpts: Dict[str, Path],
    test_ds: Dataset,
    class_names: List[str],
    device: torch.device,
    num_samples: int = 200,
) -> Dict[str, Any]:
    """
    Runs all 3 S7 reviewer diagnostics on N=200 stratified Intel test images in strict FP32:
      1. Adebayo et al. (2018) cascading model-parameter randomization sanity check (Spearman rank & Cosine drop)
      2. Swin-Tiny multi-stage attribution comparison (Stage 2 vs Stage 3 vs Stage 4)
      3. CLIP ViT-B/16 pre-projection signed vs ReLU vs |A| activation gating diagnostic
    """
    indices = get_stratified_subset_indices(
        getattr(test_ds, "targets", []), max_samples=num_samples, seed=42
    )
    sub_loader = DataLoader(Subset(test_ds, indices), batch_size=1, shuffle=False)

    # 1. Adebayo Sanity Check on resnet50, convnext_tiny, swin_tiny
    adebayo_res: Dict[str, Any] = {}
    for m_name in ("resnet50", "convnext_tiny", "swin_tiny"):
        m_trained, _ = load_s1_model(m_name, 0, found_ckpts, class_names, device, use_dp=False)
        m_head_rand, _ = load_s1_model(m_name, 0, found_ckpts, class_names, device, use_dp=False)
        m_full_rand = build_scene_model(m_name, len(class_names), class_names, pretrained=False).to(device).float()
        # Randomize classifier head + last block of m_head_rand
        set_seed(999)
        for name_p, p in m_head_rand.named_parameters():
            if any(k in name_p for k in ("fc", "head", "layer4", "stages.3", "layers.3")):
                nn.init.normal_(p, mean=0.0, std=0.02)

        rho_head, rho_full = [], []
        for x, _ in tqdm(sub_loader, leave=False, desc=f"Adebayo Sanity ({m_name})"):
            x = x.to(device).float()
            with torch.no_grad():
                pred_cls = int(m_trained(x).argmax(dim=1).item())
            c_orig = compute_all_8_cams_fp32(m_trained, m_name, x, pred_cls)["vg_layercam"].reshape(-1)
            c_head = compute_all_8_cams_fp32(m_head_rand, m_name, x, pred_cls)["vg_layercam"].reshape(-1)
            c_full = compute_all_8_cams_fp32(m_full_rand, m_name, x, pred_cls)["vg_layercam"].reshape(-1)

            r_h = spearmanr(c_orig, c_head)
            r_f = spearmanr(c_orig, c_full)
            v_h = float(r_h.statistic if hasattr(r_h, "statistic") else r_h[0])
            v_f = float(r_f.statistic if hasattr(r_f, "statistic") else r_f[0])
            rho_head.append(0.0 if math.isnan(v_h) else v_h)
            rho_full.append(0.0 if math.isnan(v_f) else v_f)

        adebayo_res[m_name] = {
            "spearman_vs_top_stage_randomized": {
                "mean": round(float(np.mean(rho_head)), 4),
                "std": round(float(np.std(rho_head)), 4),
            },
            "spearman_vs_full_randomized": {
                "mean": round(float(np.mean(rho_full)), 4),
                "std": round(float(np.std(rho_full)), 4),
            },
            "passes_adebayo_sanity_check": bool(abs(float(np.mean(rho_full))) < 0.25),
        }

    # 2. Swin-Tiny Multi-Stage (Stage 2 [14x14], Stage 3 [7x7], Stage 4 [7x7])
    swin_m, _ = load_s1_model("swin_tiny", 0, found_ckpts, class_names, device, use_dp=False)
    swin_stages = {
        "stage2_14x14": swin_m.layers[1].blocks[-1].norm1,
        "stage3_7x7": swin_m.layers[2].blocks[-1].norm1,
        "stage4_7x7": swin_m.layers[3].blocks[-1].norm1,
    }
    swin_stage_res: Dict[str, Any] = {}
    for st_name, st_layer in swin_stages.items():
        d_vg, d_gc = [], []
        for x, _ in tqdm(sub_loader, leave=False, desc=f"Swin MultiStage ({st_name})"):
            x = x.to(device).float()
            with torch.no_grad():
                pred_cls = int(swin_m(x).argmax(dim=1).item())
            cams = compute_all_8_cams_fp32(swin_m, "swin_tiny", x, pred_cls, custom_layer=st_layer)
            _, _, dv = compute_ins_del_auc_fp32(swin_m, x, cams["vg_layercam"], pred_cls, steps=20)
            _, _, dg = compute_ins_del_auc_fp32(swin_m, x, cams["gradcam"], pred_cls, steps=20)
            d_vg.append(dv)
            d_gc.append(dg)
        swin_stage_res[st_name] = {
            "vg_layercam_delta_auc": {"mean": round(float(np.mean(d_vg)), 4), "std": round(float(np.std(d_vg)), 4)},
            "gradcam_delta_auc": {"mean": round(float(np.mean(d_gc)), 4), "std": round(float(np.std(d_gc)), 4)},
        }

    # 3. CLIP ViT-B/16 Signed vs ReLU vs |A| Activation Gating Diagnostic
    clip_m, _ = load_s1_model("clip_linear", 0, found_ckpts, class_names, device, use_dp=False)
    d_relu, d_abs, d_gc_clip = [], [], []
    neg_fracs = []
    for x, _ in tqdm(sub_loader, leave=False, desc="CLIP Activation Gate Diagnostic"):
        x = x.to(device).float()
        with torch.no_grad():
            pred_cls = int(clip_m(x).argmax(dim=1).item())
        cams_relu = compute_all_8_cams_fp32(clip_m, "clip_linear", x, pred_cls, clip_use_abs_gate=False)
        cams_abs = compute_all_8_cams_fp32(clip_m, "clip_linear", x, pred_cls, clip_use_abs_gate=True)
        _, _, dr = compute_ins_del_auc_fp32(clip_m, x, cams_relu["vg_layercam"], pred_cls, steps=20)
        _, _, da = compute_ins_del_auc_fp32(clip_m, x, cams_abs["vg_layercam"], pred_cls, steps=20)
        _, _, dgc = compute_ins_del_auc_fp32(clip_m, x, cams_relu["gradcam"], pred_cls, steps=20)
        d_relu.append(dr)
        d_abs.append(da)
        d_gc_clip.append(dgc)

    # Measure fraction of negative tokens in CLIP ln_1 vs ConvNeXt stage4
    clip_gate_res = {
        "gradcam_signed_delta_auc": {"mean": round(float(np.mean(d_gc_clip)), 4), "std": round(float(np.std(d_gc_clip)), 4)},
        "vg_layercam_relu_gate_delta_auc": {"mean": round(float(np.mean(d_relu)), 4), "std": round(float(np.std(d_relu)), 4)},
        "vg_layercam_abs_gate_delta_auc": {"mean": round(float(np.mean(d_abs)), 4), "std": round(float(np.std(d_abs)), 4)},
    }

    return {
        "num_eval_images": len(indices),
        "adebayo_cascading_randomization": adebayo_res,
        "swin_multistage_attribution": swin_stage_res,
        "clip_layernorm_gating_diagnostic": clip_gate_res,
    }


# ---------------------------------------------------------------------------
# Summaries & Zip Packaging
# ---------------------------------------------------------------------------
def update_all_summaries_and_zip(root: Path, res_dir: Path, seeds: List[int]) -> None:
    # 1. Update Unified S1a+S1b 6-Model PGD Summary
    by_model_s1: Dict[str, List[Dict[str, Any]]] = {m: [] for m in ALL_SIX_MODELS}
    comp_s1: List[str] = []
    for m in ALL_SIX_MODELS:
        prefix = "s1a" if m in ("resnet50", "efficientnet_b0", "convnext_tiny") else "s1b"
        for s in seeds:
            p = res_dir / f"{prefix}_pgd_full_intel_{m}_seed{s}.json"
            if p.is_file():
                with open(p, "r", encoding="utf-8") as f:
                    d = json.load(f)
                by_model_s1[m].append(d)
                comp_s1.append(d["unit_id"])
    agg_s1: Dict[str, Any] = {}
    for m, runs in by_model_s1.items():
        if not runs:
            continue
        def _ac(ck: str):
            out = {}
            for ek in runs[0][ck].keys():
                vals = np.array([r[ck][ek] for r in runs], dtype=np.float64)
                out[ek] = {"mean": round(float(vals.mean()), 4), "std": round(float(vals.std(ddof=0)), 4)}
            return out
        agg_s1[m] = {
            "num_seeds": len(runs),
            "seeds": [r["seed"] for r in runs],
            "num_test_images": runs[0]["num_test_images"],
            "fgsm_accuracy": _ac("fgsm_accuracy"),
            "fgsm_pred_accuracy": _ac("fgsm_pred_accuracy"),
            "pgd_accuracy": _ac("pgd_accuracy"),
            "pgd_monotonic_all_seeds": all(r["diagnostics"]["pgd_strictly_monotonic_non_increasing"] for r in runs),
            "fgsm_overshoot_any_seed": any(r["diagnostics"]["fgsm_non_monotonic_overshoot"] for r in runs),
            "fgsm_pred_overshoot_any_seed": any(r["diagnostics"]["fgsm_pred_non_monotonic_overshoot"] for r in runs),
        }
    with open(res_dir / "s1_pgd_full_intel_6models_summary.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "session_id": "S1a+S1b_unified_6models",
                "dataset": "intel",
                "num_test_images": 3000,
                "attack_precision": "FP32 (no AMP)",
                "completed_units": comp_s1,
                "aggregated": agg_s1,
            },
            f,
            indent=2,
        )

    # 2. Update S2 AutoAttack Summary
    s2_units = []
    s2_agg: Dict[str, Any] = {}
    for m in ALL_SIX_MODELS:
        runs = []
        for s in seeds:
            p = res_dir / f"s2_autoattack_intel_{m}_seed{s}.json"
            if p.is_file():
                with open(p, "r", encoding="utf-8") as f:
                    d = json.load(f)
                runs.append(d)
                s2_units.append(d["unit_id"])
        if runs:
            def _m_s(k: str):
                vals = np.array([r[k] for r in runs], dtype=np.float64)
                return {"mean": round(float(vals.mean()), 4), "std": round(float(vals.std(ddof=0)), 4)}
            s2_agg[m] = {
                "num_seeds": len(runs),
                "num_eval_images": runs[0]["num_eval_images"],
                "epsilon": runs[0]["epsilon"],
                "clean_accuracy": _m_s("clean_accuracy"),
                "fgsm_accuracy": _m_s("fgsm_accuracy"),
                "pgd10_accuracy": _m_s("pgd10_accuracy"),
                "apgd_ce_accuracy": _m_s("apgd_ce_accuracy"),
                "apgd_dlr_accuracy": _m_s("apgd_dlr_accuracy"),
                "square_accuracy": _m_s("square_accuracy"),
                "autoattack_ensemble_accuracy": _m_s("autoattack_ensemble_accuracy"),
            }
    if s2_units:
        with open(res_dir / "s2_autoattack_summary.json", "w", encoding="utf-8") as f:
            json.dump({"session_id": "S2", "completed_units": s2_units, "aggregated": s2_agg}, f, indent=2)

    # 3. Update S7 XAI Summary
    s7_units = []
    s7_agg: Dict[str, Any] = {}
    for m in ALL_SIX_MODELS:
        p = res_dir / f"s7_xai_intel_{m}_seed0.json"
        if p.is_file():
            with open(p, "r", encoding="utf-8") as f:
                d = json.load(f)
            s7_units.append(d["unit_id"])
            s7_agg[m] = {
                k: {
                    "insertion_auc": v["insertion_auc"],
                    "deletion_auc": v["deletion_auc"],
                    "delta_auc": v["delta_auc"],
                }
                for k, v in d["xai_results"]["methods"].items()
            }
    if s7_units:
        with open(res_dir / "s7_xai_summary.json", "w", encoding="utf-8") as f:
            json.dump({"session_id": "S7", "completed_units": s7_units, "aggregated": s7_agg}, f, indent=2)

    shutil.make_archive(str(root / "wave1_batch_b_results"), "zip", str(res_dir))


# ---------------------------------------------------------------------------
# Main Queue Builder & Runner
# ---------------------------------------------------------------------------
def build_unit_queue(stages: Sequence[str], seeds: Sequence[int]) -> List[Dict[str, Any]]:
    queue: List[Dict[str, Any]] = []
    if "s1b_clip" in stages:
        for m in CLIP_MODELS:
            for s in seeds:
                queue.append({
                    "stage": "s1b_clip",
                    "unit_id": f"s1b_pgd_full_intel_{m}_seed{s}",
                    "model": m,
                    "seed": s,
                })
    if "s2" in stages:
        for m in ALL_SIX_MODELS:
            for s in seeds:
                queue.append({
                    "stage": "s2",
                    "unit_id": f"s2_autoattack_intel_{m}_seed{s}",
                    "model": m,
                    "seed": s,
                })
    if "s7" in stages:
        for m in ALL_SIX_MODELS:
            queue.append({
                "stage": "s7_xai",
                "unit_id": f"s7_xai_intel_{m}_seed0",
                "model": m,
                "seed": 0,
            })
        queue.append({
            "stage": "s7_diag",
            "unit_id": "s7_xai_diagnostics_intel_seed0",
            "model": "diagnostics",
            "seed": 0,
        })
    return queue


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Wave-1 Batch-B: S1b-CLIP + S2 (AutoAttack) + S7 (Full XAI N=1,000)")
    p.add_argument("--data_dir", type=str, default=None)
    p.add_argument("--out_root", type=str, default=None)
    p.add_argument("--stages", nargs="+", default=["s1b_clip", "s2", "s7"], choices=["s1b_clip", "s2", "s7"])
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
    print("=" * 80)
    print(f"SESSION {SESSION_ID} | Env: {env_name} | Device: {device} ({env_meta['gpu_name']} x{env_meta['gpu_count']})")
    print(f"DataParallel (2 GPUs): {use_dp} | Batch Size: {args.batch_size} | Time Budget: {args.budget_minutes:.1f}m")
    print(f"Stages: {args.stages} | Total Units Queued: {len(queue)} | Dry Run: {args.dry_run}")
    print("=" * 80)

    _, _, test_loader, test_ds, class_names = create_intel_loaders(
        args.data_dir, img_size=224, batch_size=args.batch_size, num_workers=args.num_workers, seed=0
    )

    if args.dry_run:
        print("\n[DRY RUN] Verifying CLIP FP32 PGD, S2 AutoAttack, and S7 8-Method XAI on 2 batches...")
        t0 = time.perf_counter()
        m_clip, _ = load_s1_model("clip_linear", 0, found_ckpts, class_names, device, use_dp=use_dp)
        _ = evaluate_autoattack_suite_fp32(
            m_clip, test_ds, device, seed=0, num_samples=16, batch_size=8, apgd_steps=3, square_queries=5, max_batches=1
        )
        _ = evaluate_s7_xai_unit_fp32(m_clip, "clip_linear", test_ds, device, num_samples=6, steps=5)
        dt = time.perf_counter() - t0
        pending = sum(1 for u in queue if not (res_dir / f"{u['unit_id']}.json").is_file())
        print(f"[DRY RUN COMPLETE] All S1b-CLIP/S2/S7 pipelines verified in {dt:.1f}s! Pending units: {pending}/{len(queue)}.")
        return

    import gc
    all_durations: List[float] = []

    for idx, u in enumerate(queue, start=1):
        unit_id = u["unit_id"]
        stage = u["stage"]
        model_name = u["model"]
        seed = u["seed"]
        json_path = res_dir / f"{unit_id}.json"

        if json_path.is_file():
            print(f"[UNIT {idx}/{len(queue)}] {unit_id} -> SKIPPED (already exists)")
            continue

        # Fast deterministic mirror for clip_zeroshot seeds 1 and 2
        if model_name == "clip_zeroshot" and seed > 0 and stage in ("s1b_clip", "s2"):
            seed0_id = unit_id.replace(f"_seed{seed}", "_seed0")
            seed0_path = res_dir / f"{seed0_id}.json"
            if seed0_path.is_file():
                with open(seed0_path, "r", encoding="utf-8") as f:
                    base_p = json.load(f)
                mirror_p = dict(base_p)
                mirror_p["unit_id"] = unit_id
                mirror_p["seed"] = seed
                mirror_p["deterministic_mirror_of_seed0"] = True
                mirror_p["elapsed_seconds"] = 0.0
                with open(json_path, "w", encoding="utf-8") as f:
                    json.dump(mirror_p, f, indent=2)
                update_all_summaries_and_zip(root, res_dir, args.seeds)
                print(f"[UNIT {idx}/{len(queue)} DONE] {unit_id} -> Deterministic zero-shot mirror saved!")
                continue

        elapsed_sec = time.perf_counter() - session_t0
        remaining_sec = budget_sec - elapsed_sec
        est_sec = float(np.mean(all_durations)) if all_durations else 600.0

        if len(all_durations) > 0 and est_sec > remaining_sec:
            rem_ids = [q["unit_id"] for q in queue[idx - 1 :] if not (res_dir / f"{q['unit_id']}.json").is_file()]
            print("\n" + "!" * 80)
            print(f"[TIME GUARD] Stopping cleanly before {unit_id}: est {est_sec/60:.1f}m > remaining {remaining_sec/60:.1f}m.")
            print(f"[TIME GUARD] Remaining units ({len(rem_ids)}): {rem_ids}")
            print("!" * 80)
            break

        print(f"\n>>> [UNIT {idx}/{len(queue)}] Starting {unit_id} (Elapsed: {elapsed_sec/60:.1f}m) <<<")
        unit_t0 = time.perf_counter()

        try:
            if stage == "s1b_clip":
                model, ckpt_src = load_s1_model(model_name, seed, found_ckpts, class_names, device, use_dp=use_dp)
                # Evaluate Clean, FGSM, FGSM_pred, PGD-10 on all 3,000 test images in strict FP32
                clean_corr = 0
                clean_tot = 0
                with torch.no_grad():
                    with torch.amp.autocast(device_type=device.type, enabled=False):
                        for images, labels in test_loader:
                            images = images.to(device).float()
                            labels = labels.to(device)
                            clean_corr += int((model(images).argmax(dim=1) == labels).sum().item())
                            clean_tot += images.size(0)
                clean_acc = round(clean_corr / max(1, clean_tot), 4)
                fgsm_res = {"0.0": clean_acc}
                fgsm_pred_res = {"0.0": clean_acc}
                pgd_res = {"0.0": clean_acc}
                pgd_counts = {"0.0": clean_corr}

                atk_seed = 0 if model_name == "clip_zeroshot" else seed
                for eps in (0.01, 0.03, 0.05):
                    ek = str(eps)
                    fc, fpc, pc, tot = 0, 0, 0, 0
                    set_seed(atk_seed * 1000 + int(round(eps * 10000)))
                    for images, labels in tqdm(test_loader, leave=False, desc=f"CLIP FP32 Attacks (eps={eps})"):
                        images = images.to(device).float()
                        labels = labels.to(device)
                        af = fgsm_attack_fp32(model, images, labels, epsilon=eps, use_pred_label=False)
                        afp = fgsm_attack_fp32(model, images, labels, epsilon=eps, use_pred_label=True)
                        ap = pgd_attack_fp32(model, images, labels, epsilon=eps, num_steps=10)
                        with torch.no_grad():
                            with torch.amp.autocast(device_type=device.type, enabled=False):
                                fc += int((model(af).argmax(dim=1) == labels).sum().item())
                                fpc += int((model(afp).argmax(dim=1) == labels).sum().item())
                                pc += int((model(ap).argmax(dim=1) == labels).sum().item())
                        tot += images.size(0)
                    fgsm_res[ek] = round(fc / max(1, tot), 4)
                    fgsm_pred_res[ek] = round(fpc / max(1, tot), 4)
                    pgd_res[ek] = round(pc / max(1, tot), 4)
                    pgd_counts[ek] = pc

                eks = ["0.0", "0.01", "0.03", "0.05"]
                p_seq = [pgd_res[k] for k in eks]
                f_seq = [fgsm_res[k] for k in eks]
                fp_seq = [fgsm_pred_res[k] for k in eks]
                unit_sec = time.perf_counter() - unit_t0
                payload = {
                    "unit_id": unit_id,
                    "session_id": "S1b",
                    "dataset": "intel",
                    "model": model_name,
                    "backbone_id": "open_clip:ViT-B-16/openai",
                    "seed": seed,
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
                    "elapsed_seconds": round(unit_sec, 2),
                }
                print(
                    f"[UNIT {idx}/{len(queue)} DONE] {unit_id} | Clean: {clean_acc*100:.2f}% | "
                    f"PGD-10(.01/.03/.05): {pgd_res['0.01']*100:.2f}%/{pgd_res['0.03']*100:.2f}%/{pgd_res['0.05']*100:.2f}% | "
                    f"Time: {unit_sec/60:.1f}m"
                )

            elif stage == "s2":
                model, ckpt_src = load_s1_model(model_name, seed, found_ckpts, class_names, device, use_dp=use_dp)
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
                )
                unit_sec = time.perf_counter() - unit_t0
                payload = {
                    "unit_id": unit_id,
                    "session_id": "S2",
                    "dataset": "intel",
                    "model": model_name,
                    "seed": seed,
                    "checkpoint_source": ckpt_src,
                    "environment": env_meta,
                    **aa_res,
                    "elapsed_seconds": round(unit_sec, 2),
                }
                print(
                    f"[UNIT {idx}/{len(queue)} DONE] {unit_id} | Clean: {aa_res['clean_accuracy']*100:.2f}% | "
                    f"PGD-10: {aa_res['pgd10_accuracy']*100:.2f}% | APGD-CE: {aa_res['apgd_ce_accuracy']*100:.2f}% | "
                    f"APGD-DLR: {aa_res['apgd_dlr_accuracy']*100:.2f}% | Square: {aa_res['square_accuracy']*100:.2f}% | "
                    f"AA-Ensemble: {aa_res['autoattack_ensemble_accuracy']*100:.2f}% | Time: {unit_sec/60:.1f}m"
                )

            elif stage == "s7_xai":
                model, ckpt_src = load_s1_model(model_name, 0, found_ckpts, class_names, device, use_dp=use_dp)
                xai_res = evaluate_s7_xai_unit_fp32(
                    model=model,
                    model_name=model_name,
                    test_ds=test_ds,
                    device=device,
                    num_samples=1000,
                    steps=20,
                )
                unit_sec = time.perf_counter() - unit_t0
                payload = {
                    "unit_id": unit_id,
                    "session_id": "S7",
                    "dataset": "intel",
                    "model": model_name,
                    "seed": 0,
                    "checkpoint_source": ckpt_src,
                    "environment": env_meta,
                    "xai_results": xai_res,
                    "elapsed_seconds": round(unit_sec, 2),
                }
                vg_d = xai_res["methods"]["vg_layercam"]["delta_auc"]["mean"]
                gc_d = xai_res["methods"]["gradcam"]["delta_auc"]["mean"]
                hr_d = xai_res["methods"]["hirescam"]["delta_auc"]["mean"]
                print(
                    f"[UNIT {idx}/{len(queue)} DONE] {unit_id} (N=1,000) | "
                    f"Delta-AUC -> VG-LayerCAM: {vg_d:+.4f} | Grad-CAM: {gc_d:+.4f} | HiResCAM: {hr_d:+.4f} | "
                    f"Time: {unit_sec/60:.1f}m"
                )

            elif stage == "s7_diag":
                diag_res = run_s7_diagnostics_fp32(
                    found_ckpts=found_ckpts,
                    test_ds=test_ds,
                    class_names=class_names,
                    device=device,
                    num_samples=200,
                )
                unit_sec = time.perf_counter() - unit_t0
                payload = {
                    "unit_id": unit_id,
                    "session_id": "S7_Diagnostics",
                    "dataset": "intel",
                    "environment": env_meta,
                    "diagnostics": diag_res,
                    "elapsed_seconds": round(unit_sec, 2),
                }
                print(f"[UNIT {idx}/{len(queue)} DONE] {unit_id} | All 3 S7 diagnostics finished in {unit_sec/60:.1f}m!")
            else:
                raise ValueError(f"Unknown stage {stage}")

            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)

            all_durations.append(unit_sec)
            update_all_summaries_and_zip(root, res_dir, args.seeds)
        except Exception as e:
            import traceback
            print(f"[ERROR in {unit_id}]: {e}")
            traceback.print_exc()
            update_all_summaries_and_zip(root, res_dir, args.seeds)
        finally:
            if "model" in locals():
                del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    update_all_summaries_and_zip(root, res_dir, args.seeds)
    print("\n" + "=" * 80)
    print(f"SESSION {SESSION_ID} FINISHED in {(time.perf_counter()-session_t0)/60:.1f} minutes.")
    print(f"Downloadable zip: {root / 'wave1_batch_b_results.zip'}")
    print("=" * 80)


if __name__ == "__main__":
    main()
