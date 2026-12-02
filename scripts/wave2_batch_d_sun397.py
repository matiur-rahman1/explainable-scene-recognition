#!/usr/bin/env python3
"""
Wave-2 Batch-D (Session S8): Complete SUN397-100 Large-Scale Generalization Benchmark
=====================================================================================
Uses fast in-RAM / /tmp uint8 tensor caching (10,000 x 3 x 224 x 224 = 1.5 GB) so zero slow
JPEG decoding happens during 3-seed training, XAI, or SAC-PGD-AT!

Includes:
  1. s8_train (18 units = 6 models x 3 seeds {0,1,2}):
     - Models: resnet50, efficientnet_b0, convnext_tiny, swin_tiny, clip_linear, clip_zeroshot
     - Clean accuracy & Macro-F1 on ALL 5,000 SUN397-100 test images (strict FP32)
     - Consistent strict FP32 FGSM(.03), PGD-10(.01), and PGD-10(.03) on N=1,000 stratified test images
  2. s8_xai (6 units = 6 models, seed 0):
     - Expanded N=500 stratified SUN397-100 test images, S=20 steps, strict FP32
     - 6 methods: gradcam, gradcam++, layercam, vg_layercam, hirescam, random
  3. s8_sac (12 units = 2 models [convnext_tiny, swin_tiny] x 2 betas [0.0, 0.1] x 3 seeds {0,1,2}):
     - 3-epoch adversarial fine-tuning on SUN397-100 (eps=0.03, 2-step PGD, lr=1e-4)
     - Strict FP32 Clean (N=5,000), FGSM(.03), PGD-10(.01), PGD-10(.03) (N=1,000),
       plus N=200 VG-LayerCAM Cosine, Spearman, Top-20% IoU, and Insertion/Deletion/Delta-AUC!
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
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms
from tqdm.auto import tqdm

import timm

SESSION_ID = "Wave2_BatchD_S8_SUN397_100"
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

TIMM_REGISTRY: Dict[str, str] = {
    "resnet50": "resnet50",
    "efficientnet_b0": "efficientnet_b0",
    "convnext_tiny": "convnext_tiny",
    "swin_tiny": "swin_tiny_patch4_window7_224",
}
ALL_SIX_MODELS = ["resnet50", "efficientnet_b0", "convnext_tiny", "swin_tiny", "clip_linear", "clip_zeroshot"]
SAC_MODELS = ["convnext_tiny", "swin_tiny"]
XAI_METHODS = ["gradcam", "gradcam++", "layercam", "vg_layercam", "hirescam", "random"]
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


def sync_existing_s8_results(res_dir: Path) -> None:
    repo_res = Path.cwd() / "results"
    if repo_res.is_dir() and repo_res.resolve() != res_dir.resolve():
        for jf in repo_res.glob("s8_*.json"):
            dst = res_dir / jf.name
            if not dst.is_file():
                shutil.copy2(jf, dst)
    k_in = Path("/kaggle/input")
    if k_in.is_dir():
        for jf in k_in.rglob("s8_*.json"):
            dst = res_dir / jf.name
            if not dst.is_file():
                shutil.copy2(jf, dst)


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


# ---------------------------------------------------------------------------
# Fast Cached SUN397-100 Tensor Dataset (224x224 uint8 in /tmp)
# ---------------------------------------------------------------------------
class CachedTensorDataset(Dataset):
    def __init__(self, images_u8: torch.Tensor, targets: List[int], is_train: bool = False):
        self.images_u8 = images_u8  # (N, 3, 224, 224) uint8
        self.targets = targets
        self.is_train = is_train
        self.mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(3, 1, 1)

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, idx: int):
        x = self.images_u8[idx].float() / 255.0
        if self.is_train:
            if random.random() < 0.5:
                x = torch.flip(x, dims=[2])
            # Mild random crop & resize simulation via padding + crop
            if random.random() < 0.5:
                pad = 16
                x_pad = F.pad(x.unsqueeze(0), (pad, pad, pad, pad), mode="reflect").squeeze(0)
                r0 = random.randint(0, 2 * pad)
                c0 = random.randint(0, 2 * pad)
                x = x_pad[:, r0 : r0 + 224, c0 : c0 + 224]
        x = (x - self.mean) / self.std
        return x, int(self.targets[idx])


def load_or_build_sun397_100_cache(cache_path: Path = Path("/tmp/sun397_100_u8_cache.pt")) -> Dict[str, Any]:
    if cache_path.is_file():
        print(f"[SUN397-100] Loading pre-cached 224x224 uint8 tensors from {cache_path}...")
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    print("[SUN397-100] Downloading tanganke/sun397 and building 224x224 uint8 tensor cache (one-time ~2 min)...")
    from datasets import load_dataset  # type: ignore

    hf_ds = load_dataset("tanganke/sun397", cache_dir="/tmp/hf_sun397_cache")
    all_classes = list(hf_ds["train"].features["label"].names)
    rng = np.random.default_rng(42)  # Exact canonical 100-class subset seed=42
    chosen_orig_ids = sorted(rng.choice(len(all_classes), size=100, replace=False).tolist())
    label_map = {orig_id: new_id for new_id, orig_id in enumerate(chosen_orig_ids)}
    class_names = [all_classes[i] for i in chosen_orig_ids]
    chosen_set = set(chosen_orig_ids)

    resize_tf = transforms.Resize((224, 224))

    def _pack_split(split_obj, desc: str) -> Tuple[torch.Tensor, List[int]]:
        raw_labels = [int(x) for x in split_obj["label"]]
        sel_idx = [i for i, lbl in enumerate(raw_labels) if lbl in chosen_set]
        imgs = torch.empty((len(sel_idx), 3, 224, 224), dtype=torch.uint8)
        targets: List[int] = []
        for out_i, src_i in enumerate(tqdm(sel_idx, desc=desc, leave=False)):
            item = split_obj[int(src_i)]
            pil_img = item["image"]
            if getattr(pil_img, "mode", "RGB") != "RGB":
                pil_img = pil_img.convert("RGB")
            pil_img = resize_tf(pil_img)
            arr = np.asarray(pil_img, dtype=np.uint8)  # (224, 224, 3)
            imgs[out_i] = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
            targets.append(label_map[int(item["label"])])
        return imgs, targets

    tr_imgs, tr_targets = _pack_split(hf_ds["train"], "Caching SUN397-100 Train (5,000)")
    te_imgs, te_targets = _pack_split(hf_ds["test"], "Caching SUN397-100 Test (5,000)")

    payload = {
        "class_names": class_names,
        "train_pool_imgs": tr_imgs,
        "train_pool_targets": tr_targets,
        "test_imgs": te_imgs,
        "test_targets": te_targets,
    }
    torch.save(payload, cache_path)
    print(f"[SUN397-100] Saved tensor cache ({cache_path.stat().st_size / (1024**2):.1f} MB) -> {cache_path}")
    return payload


def stratified_split_indices(targets: Sequence[int], val_ratio: float = 0.15, seed: int = 0) -> Tuple[List[int], List[int]]:
    rng = np.random.default_rng(seed)
    arr = np.asarray(targets)
    tr, va = [], []
    for c in np.unique(arr):
        idx = np.where(arr == c)[0]
        rng.shuffle(idx)
        n_v = max(1, int(len(idx) * val_ratio))
        va.extend(idx[:n_v].tolist())
        tr.extend(idx[n_v:].tolist())
    rng.shuffle(tr)
    rng.shuffle(va)
    return tr, va


def get_stratified_subset_indices(targets: Sequence[int], max_samples: int, seed: int = 42) -> List[int]:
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


def create_sun397_loaders(
    cache_data: Dict[str, Any], seed: int, batch_size: int = 64
) -> Tuple[DataLoader, DataLoader, DataLoader, Dataset, List[str]]:
    tr_idx, val_idx = stratified_split_indices(cache_data["train_pool_targets"], val_ratio=0.15, seed=seed)
    tr_imgs = cache_data["train_pool_imgs"][tr_idx]
    tr_lbls = [cache_data["train_pool_targets"][i] for i in tr_idx]
    va_imgs = cache_data["train_pool_imgs"][val_idx]
    va_lbls = [cache_data["train_pool_targets"][i] for i in val_idx]

    train_ds = CachedTensorDataset(tr_imgs, tr_lbls, is_train=True)
    val_ds = CachedTensorDataset(va_imgs, va_lbls, is_train=False)
    test_ds = CachedTensorDataset(cache_data["test_imgs"], cache_data["test_targets"], is_train=False)

    pin = torch.cuda.is_available()
    return (
        DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=pin),
        DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=pin),
        DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=pin),
        test_ds,
        cache_data["class_names"],
    )


# ---------------------------------------------------------------------------
# Model Factory (timm + CLIP ViT-B/16)
# ---------------------------------------------------------------------------
def _clean_class_label(raw_name: str) -> str:
    return raw_name.strip("/").split("/")[-1].replace("_", " ")


class CLIPSceneClassifier(nn.Module):
    def __init__(self, class_names: List[str], mode: str = "zeroshot", model_arch: str = "ViT-B-16", pretrained: str = "openai"):
        super().__init__()
        import open_clip  # type: ignore

        self.mode = mode.lower()
        self.num_classes = len(class_names)
        clip_model, _, _ = open_clip.create_model_and_transforms(model_arch, pretrained=pretrained)
        tokenizer = open_clip.get_tokenizer(model_arch)
        self.visual = clip_model.visual
        self.logit_scale = float(clip_model.logit_scale.exp().detach().item())

        self.register_buffer("im_mean", torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("im_std", torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("cl_mean", torch.tensor(CLIP_MEAN, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("cl_std", torch.tensor(CLIP_STD, dtype=torch.float32).view(1, 3, 1, 1))

        with torch.no_grad():
            feat_dim = self.visual(torch.zeros(1, 3, 224, 224)).shape[-1]
        for p in self.visual.parameters():
            p.requires_grad = False

        text_weights = self._build_zeroshot_weights(clip_model, tokenizer, class_names)
        if self.mode == "zeroshot":
            self.register_buffer("text_Features", text_weights)
            self.head = None
        else:
            self.head = nn.Linear(feat_dim, self.num_classes)
            with torch.no_grad():
                self.head.weight.copy_(text_weights.T * self.logit_scale)
                self.head.bias.zero_()

    @torch.no_grad()
    def _build_zeroshot_weights(self, clip_model: nn.Module, tokenizer, class_names: List[str]) -> torch.Tensor:
        clip_model.eval()
        zs = []
        for cls_name in class_names:
            c_clean = _clean_class_label(cls_name)
            tokens = tokenizer([tpl.format(c_clean) for tpl in PROMPT_TEMPLATES])
            emb = F.normalize(clip_model.encode_text(tokens), dim=-1)
            zs.append(F.normalize(emb.mean(dim=0), dim=-1))
        return torch.stack(zs, dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rgb = x * self.im_std.to(x.device, x.dtype) + self.im_mean.to(x.device, x.dtype)
        x_clip = (rgb - self.cl_mean.to(x.device, x.dtype)) / self.cl_std.to(x.device, x.dtype)
        feats = F.normalize(self.visual(x_clip), dim=-1)
        if self.mode == "zeroshot":
            return self.logit_scale * (feats @ self.text_Features.to(feats.device, feats.dtype))
        return self.head(feats)


def build_model(model_name: str, num_classes: int, class_names: List[str], pretrained: bool = True) -> nn.Module:
    if model_name in TIMM_REGISTRY:
        return timm.create_model(TIMM_REGISTRY[model_name], pretrained=pretrained, num_classes=num_classes, drop_rate=0.2)
    if model_name == "clip_zeroshot":
        return CLIPSceneClassifier(class_names, mode="zeroshot")
    if model_name == "clip_linear":
        return CLIPSceneClassifier(class_names, mode="linear")
    raise ValueError(model_name)


def unwrap_model(m: nn.Module) -> nn.Module:
    return m.module if isinstance(m, nn.DataParallel) else m


def swin_reshape(t: torch.Tensor) -> torch.Tensor:
    if t.ndim == 4:
        return t.permute(0, 3, 1, 2)
    b, n, c = t.shape
    h = w = int(math.isqrt(n))
    return t.reshape(b, h, w, c).permute(0, 3, 1, 2)


def convnext_reshape(t: torch.Tensor) -> torch.Tensor:
    return t.permute(0, 3, 1, 2) if t.shape[-1] > t.shape[1] else t


def clip_reshape(t: torch.Tensor) -> torch.Tensor:
    s0, s1, c = t.shape
    h1 = int(math.isqrt(max(0, s1 - 1)))
    if s1 > 1 and h1 * h1 == s1 - 1:
        return t[:, 1:, :].reshape(s0, h1, h1, c).permute(0, 3, 1, 2)
    h0 = int(math.isqrt(max(0, s0 - 1)))
    return t[1:, :, :].permute(1, 0, 2).reshape(s1, h0, h0, c).permute(0, 3, 1, 2)


def get_target_layer_and_reshape(model: nn.Module, model_name: str) -> Tuple[nn.Module, Optional[Callable]]:
    base = unwrap_model(model)
    if model_name == "resnet50":
        return base.layer4[-1], None
    if model_name == "efficientnet_b0":
        return base.conv_head, None
    if model_name == "convnext_tiny":
        return base.stages[-1].blocks[-1], convnext_reshape
    if model_name == "swin_tiny":
        return base.layers[-1].blocks[-1].norm1, swin_reshape
    if model_name in ("clip_linear", "clip_zeroshot"):
        return base.visual.transformer.resblocks[-1].ln_1, clip_reshape
    raise ValueError(model_name)


# ---------------------------------------------------------------------------
# Strict FP32 Attacks, Evaluation, CAMs, and SAC-PGD-AT
# ---------------------------------------------------------------------------
def _norm_bounds(device: torch.device):
    mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    return (0.0 - mean) / std, (1.0 - mean) / std, std


def fgsm_fp32(model: nn.Module, x: torch.Tensor, y: torch.Tensor, eps: float) -> torch.Tensor:
    model.eval()
    lower, upper, std = _norm_bounds(x.device)
    with torch.amp.autocast(device_type=x.device.type, enabled=False):
        adv = x.detach().float().clone().requires_grad_(True)
        F.cross_entropy(model(adv), y).backward()
        model.zero_grad(set_to_none=True)
        with torch.no_grad():
            return torch.max(torch.min(adv + (eps / std) * adv.grad.detach().sign(), upper), lower).detach()


def pgd_fp32(model: nn.Module, x: torch.Tensor, y: torch.Tensor, eps: float, steps: int = 10) -> torch.Tensor:
    model.eval()
    lower, upper, std = _norm_bounds(x.device)
    eps_s = eps / std
    alpha_s = (2.5 * eps / max(1, steps)) / std
    with torch.amp.autocast(device_type=x.device.type, enabled=False):
        orig = x.detach().float()
        adv = torch.max(torch.min(orig + torch.empty_like(orig).uniform_(-1.0, 1.0) * eps_s, upper), lower).detach()
        for _ in range(steps):
            adv.requires_grad_(True)
            F.cross_entropy(model(adv), y).backward()
            model.zero_grad(set_to_none=True)
            with torch.no_grad():
                adv = adv + alpha_s * adv.grad.detach().sign()
                adv = torch.max(torch.min(orig + torch.clamp(adv - orig, -eps_s, eps_s), upper), lower).detach()
    return adv.detach()


@torch.no_grad()
def eval_clean_fp32(model: nn.Module, loader: DataLoader, device: torch.device) -> Tuple[float, float]:
    model.eval()
    preds, labels = [], []
    with torch.amp.autocast(device_type=device.type, enabled=False):
        for x, y in loader:
            p = model(x.to(device).float()).argmax(dim=1)
            preds.extend(p.cpu().tolist())
            labels.extend(y.tolist())
    return round(float(accuracy_score(labels, preds)), 4), round(float(f1_score(labels, preds, average="macro", zero_division=0)), 4)


def eval_robustness_sun397_fp32(
    model: nn.Module, test_ds: Dataset, device: torch.device, seed: int, num_samples: int = 1000, batch_size: int = 64
) -> Dict[str, float]:
    indices = get_stratified_subset_indices(getattr(test_ds, "targets", []), max_samples=num_samples, seed=42)
    loader = DataLoader(Subset(test_ds, indices), batch_size=batch_size, shuffle=False, num_workers=0)
    set_seed(seed + 500)
    fg03 = p01 = p03 = tot = 0
    for x, y in loader:
        x, y = x.to(device).float(), y.to(device)
        af = fgsm_fp32(model, x, y, eps=0.03)
        ap1 = pgd_fp32(model, x, y, eps=0.01, steps=10)
        ap3 = pgd_fp32(model, x, y, eps=0.03, steps=10)
        with torch.no_grad():
            with torch.amp.autocast(device_type=device.type, enabled=False):
                fg03 += int((model(af).argmax(dim=1) == y).sum().item())
                p01 += int((model(ap1).argmax(dim=1) == y).sum().item())
                p03 += int((model(ap3).argmax(dim=1) == y).sum().item())
        tot += x.size(0)
    return {
        "num_robust_eval_images": tot,
        "fgsm_003": round(fg03 / max(1, tot), 4),
        "pgd10_001": round(p01 / max(1, tot), 4),
        "pgd10_003": round(p03 / max(1, tot), 4),
    }


def compute_cams_fp32(base_model: nn.Module, model_name: str, x: torch.Tensor, target_cls: int, seed: int = 0) -> Dict[str, np.ndarray]:
    base_model.eval()
    target_layer, reshape_tf = get_target_layer_and_reshape(base_model, model_name)
    cap: Dict[str, torch.Tensor] = {}

    def _hook(_m, _i, out):
        t = out[0] if isinstance(out, tuple) else out
        cap["act"] = t
        if t.requires_grad:
            t.retain_grad()

    h = target_layer.register_forward_hook(_hook)
    try:
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            inp = x.detach().float().clone().requires_grad_(True)
            base_model(inp)[0, target_cls].backward()
            base_model.zero_grad(set_to_none=True)
            act, grad = cap["act"], cap["act"].grad
            if reshape_tf is not None:
                act, grad = reshape_tf(act), reshape_tf(grad)
            act_np = act.detach().float().cpu().numpy()[0]
            grad_np = grad.detach().float().cpu().numpy()[0]
    finally:
        h.remove()

    eps = 1e-7
    raw: Dict[str, np.ndarray] = {}
    raw["gradcam"] = np.maximum(np.sum(np.mean(grad_np, axis=(1, 2), keepdims=True) * act_np, axis=0), 0.0)
    g2, g3 = np.power(grad_np, 2), np.power(grad_np, 3)
    a_gcpp = g2 / (2.0 * g2 + np.sum(act_np, axis=(1, 2), keepdims=True) * g3 + eps)
    w_gcpp = np.sum(a_gcpp * np.maximum(grad_np, 0.0), axis=(1, 2), keepdims=True)
    raw["gradcam++"] = np.maximum(np.sum(w_gcpp * act_np, axis=0), 0.0)
    raw["layercam"] = np.maximum(np.sum(np.maximum(grad_np, 0.0) * act_np, axis=0), 0.0)
    w_vg = np.sum(g2 * np.maximum(act_np, 0.0), axis=(1, 2), keepdims=True) / (np.sum(g2, axis=(1, 2), keepdims=True) + eps)
    w_vg = w_vg / (np.mean(w_vg, axis=0, keepdims=True) + eps)
    raw["vg_layercam"] = np.maximum(np.sum(w_vg * np.maximum(grad_np, 0.0) * act_np, axis=0), 0.0)
    raw["hirescam"] = np.maximum(np.sum(grad_np * act_np, axis=0), 0.0)
    raw["random"] = np.random.default_rng(seed).uniform(0.0, 1.0, size=act_np.shape[1:]).astype(np.float32)

    out: Dict[str, np.ndarray] = {}
    for m, cam in raw.items():
        up = F.interpolate(torch.from_numpy(cam).unsqueeze(0).unsqueeze(0).float(), size=(224, 224), mode="bilinear", align_corners=False).squeeze().numpy()
        lo, hi = float(up.min()), float(up.max())
        out[m] = ((up - lo) / (hi - lo) if hi - lo > eps else np.zeros((224, 224), dtype=np.float32)).astype(np.float32)
    return out


@torch.no_grad()
def ins_del_auc_fp32(model: nn.Module, x: torch.Tensor, cam: np.ndarray, target_cls: int, steps: int = 20) -> Tuple[float, float, float]:
    blurred = F.avg_pool2d(x, kernel_size=21, stride=1, padding=10)
    sorted_idx = np.argsort(-cam.reshape(-1))
    fracs = np.linspace(0.0, 1.0, steps + 1)
    ins_l, del_l = [], []
    for f_val in fracs:
        k = int(round(f_val * 224 * 224))
        mask = np.zeros(224 * 224, dtype=np.float32)
        if k > 0:
            mask[sorted_idx[:k]] = 1.0
        mt = torch.from_numpy(mask.reshape(1, 1, 224, 224)).to(x.device)
        ins_l.append(x * mt + blurred * (1.0 - mt))
        del_l.append(x * (1.0 - mt) + blurred * mt)
    with torch.amp.autocast(device_type=x.device.type, enabled=False):
        probs = torch.softmax(model(torch.cat(ins_l + del_l, dim=0).float()), dim=1)[:, target_cls].float().cpu().numpy()
    mid = len(ins_l)
    trapz_fn = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    i_auc, d_auc = float(trapz_fn(probs[:mid], fracs)), float(trapz_fn(probs[mid:], fracs))
    return i_auc, d_auc, i_auc - d_auc


def eval_xai_sun397_fp32(model: nn.Module, model_name: str, test_ds: Dataset, device: torch.device, num_samples: int = 500) -> Dict[str, Any]:
    base = unwrap_model(model).to(device).float()
    base.eval()
    indices = get_stratified_subset_indices(getattr(test_ds, "targets", []), max_samples=num_samples, seed=42)
    loader = DataLoader(Subset(test_ds, indices), batch_size=1, shuffle=False)
    scores = {m: {"ins": [], "del": [], "delta": []} for m in XAI_METHODS}
    for i, (x, _) in enumerate(tqdm(loader, leave=False, desc=f"S8 XAI ({model_name}, N={len(indices)})")):
        x = x.to(device).float()
        with torch.no_grad():
            with torch.amp.autocast(device_type=device.type, enabled=False):
                pred_cls = int(base(x).argmax(dim=1).item())
        cams = compute_cams_fp32(base, model_name, x, pred_cls, seed=i + 100)
        for m in XAI_METHODS:
            ia, da, dlt = ins_del_auc_fp32(model, x, cams[m], pred_cls, steps=20)
            scores[m]["ins"].append(round(ia, 5))
            scores[m]["del"].append(round(da, 5))
            scores[m]["delta"].append(round(dlt, 5))
    out = {}
    for m in XAI_METHODS:
        out[m] = {
            "insertion_auc": {"mean": round(float(np.mean(scores[m]["ins"])), 4), "std": round(float(np.std(scores[m]["ins"])), 4)},
            "deletion_auc": {"mean": round(float(np.mean(scores[m]["del"])), 4), "std": round(float(np.std(scores[m]["del"])), 4)},
            "delta_auc": {"mean": round(float(np.mean(scores[m]["delta"])), 4), "std": round(float(np.std(scores[m]["delta"])), 4)},
            "per_image_delta_auc": scores[m]["delta"],
        }
    return {"num_eval_images": len(indices), "steps": 20, "methods": out}


def eval_cam_drift_sun397_fp32(model: nn.Module, model_name: str, test_ds: Dataset, device: torch.device, seed: int, num_samples: int = 200) -> Dict[str, Any]:
    base = unwrap_model(model).to(device).float()
    base.eval()
    indices = get_stratified_subset_indices(getattr(test_ds, "targets", []), max_samples=num_samples, seed=42 + seed)
    loader = DataLoader(Subset(test_ds, indices), batch_size=1, shuffle=False)
    cos_l, rho_l, iou_l, ins_l, del_l, dlt_l = [], [], [], [], [], []
    set_seed(seed + 777)
    for x, y in loader:
        x, y = x.to(device).float(), y.to(device)
        tc = int(y[0].item())
        adv_x = pgd_fp32(base, x, y, eps=0.03, steps=10)
        c1 = compute_cams_fp32(base, model_name, x, tc)["vg_layercam"]
        c2 = compute_cams_fp32(base, model_name, adv_x, tc)["vg_layercam"]
        v1, v2 = c1.reshape(-1).astype(np.float64), c2.reshape(-1).astype(np.float64)
        n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
        cos_l.append(float(np.dot(v1, v2) / (n1 * n2)) if n1 > 1e-7 and n2 > 1e-7 else 0.0)
        r = spearmanr(v1, v2) if (np.std(v1) > 1e-7 and np.std(v2) > 1e-7) else 0.0
        rv = float(r.statistic if hasattr(r, "statistic") else (r[0] if isinstance(r, tuple) else r))
        rho_l.append(0.0 if math.isnan(rv) else rv)
        k20 = max(1, int(round(0.2 * v1.size)))
        t1, t2 = np.zeros(v1.size, dtype=bool), np.zeros(v2.size, dtype=bool)
        t1[np.argsort(-v1)[:k20]] = True
        t2[np.argsort(-v2)[:k20]] = True
        iou_l.append(float(np.logical_and(t1, t2).sum() / max(1, np.logical_or(t1, t2).sum())))
        with torch.no_grad():
            pc = int(base(x).argmax(dim=1).item())
        cp = c1 if pc == tc else compute_cams_fp32(base, model_name, x, pc)["vg_layercam"]
        ia, da, dlt = ins_del_auc_fp32(model, x, cp, pc, steps=20)
        ins_l.append(ia)
        del_l.append(da)
        dlt_l.append(dlt)
    return {
        "num_eval_images": len(indices),
        "vg_cam_cosine": round(float(np.mean(cos_l)), 4),
        "vg_cam_spearman": round(float(np.mean(rho_l)), 4),
        "vg_cam_top20_iou": round(float(np.mean(iou_l)), 4),
        "vg_insertion_auc": round(float(np.mean(ins_l)), 4),
        "vg_deletion_auc": round(float(np.mean(del_l)), 4),
        "vg_delta_auc": round(float(np.mean(dlt_l)), 4),
    }


def train_clean_sun397(
    model_name: str, seed: int, train_loader: DataLoader, val_loader: DataLoader,
    class_names: List[str], device: torch.device, ckpt_path: Path, use_dp: bool = True
) -> nn.Module:
    set_seed(seed)
    base = build_model(model_name, num_classes=len(class_names), class_names=class_names, pretrained=True).to(device)
    if model_name == "clip_zeroshot":
        base.eval()
        return base
    is_timm = model_name in TIMM_REGISTRY
    model: nn.Module = nn.DataParallel(base) if (use_dp and is_timm and torch.cuda.device_count() > 1) else base
    epochs = 6 if is_timm else 5
    lr = 2e-4 if is_timm else 1e-3
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None
    best_va, best_sd = -1.0, {}

    for ep in range(1, epochs + 1):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                loss = crit(model(x), y)
            if scaler:
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                opt.step()
        sched.step()
        va, _ = eval_clean_fp32(model, val_loader, device)
        if va > best_va:
            best_va = va
            best_sd = {k: (v.detach().half().cpu() if v.is_floating_point() else v.detach().cpu()) for k, v in unwrap_model(model).state_dict().items()}

    unwrap_model(model).load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in best_sd.items()})
    torch.save({"model_state_dict": best_sd, "best_val_acc": best_va}, ckpt_path)
    return model.to(device).float().eval()


def train_sac_sun397(
    model_name: str, seed: int, beta: float, init_ckpt: Path, train_loader: DataLoader,
    val_loader: DataLoader, class_names: List[str], device: torch.device, use_dp: bool = True
) -> nn.Module:
    set_seed(seed + int(round(beta * 1000)))
    base = build_model(model_name, num_classes=len(class_names), class_names=class_names, pretrained=False)
    ck = torch.load(init_ckpt, map_location="cpu", weights_only=False)
    base.load_state_dict({k: (v.float() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in ck["model_state_dict"].items()})
    base = base.to(device).float()

    target_layer, reshape_tf = get_target_layer_and_reshape(base, model_name)
    cap: Dict[int, torch.Tensor] = {}

    def _hook(_m, _i, out):
        t = out[0] if isinstance(out, tuple) else out
        cap[t.device.index or 0] = t

    handle = target_layer.register_forward_hook(_hook)
    model: nn.Module = nn.DataParallel(base) if (use_dp and torch.cuda.device_count() > 1) else base
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=3)
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)

    def _energy(act_t: torch.Tensor) -> torch.Tensor:
        a = reshape_tf(act_t) if reshape_tf is not None else act_t
        return F.normalize(torch.sqrt(torch.sum(a.float() ** 2, dim=1) + 1e-8).reshape(a.size(0), -1), p=2, dim=1)

    try:
        for _ in range(3):
            model.train()
            for x, y in train_loader:
                x, y = x.to(device).float(), y.to(device)
                adv_x = pgd_fp32(model, x, y, eps=0.03, steps=2)
                model.train()
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type, enabled=False):
                    cap.clear()
                    lc = model(x)
                    ec = torch.cat([_energy(cap[k]).to(device) for k in sorted(cap.keys())], dim=0)
                    cap.clear()
                    la = model(adv_x)
                    ea = torch.cat([_energy(cap[k]).to(device) for k in sorted(cap.keys())], dim=0)
                    loss = 0.5 * crit(lc, y) + 0.5 * crit(la, y) + float(beta) * torch.mean(torch.sum((ec - ea) ** 2, dim=1))
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
            sched.step()
    finally:
        handle.remove()
    return model.eval()


def update_s8_summary_and_zip(root: Path, res_dir: Path, seeds: List[int]) -> None:
    train_agg, xai_agg, sac_agg = {}, {}, {}
    for m in ALL_SIX_MODELS:
        runs = []
        for s in seeds:
            p = res_dir / f"s8_train_sun397_{m}_seed{s}.json"
            if p.is_file():
                runs.append(json.loads(p.read_text(encoding="utf-8")))
        if runs:
            def _ms(vals):
                a = np.array(vals, dtype=np.float64)
                return {"mean": round(float(a.mean()), 4), "std": round(float(a.std(ddof=0)), 4)}
            train_agg[m] = {
                "num_seeds": len(runs),
                "clean_acc": _ms([r["clean_accuracy"] for r in runs]),
                "macro_f1": _ms([r["macro_f1"] for r in runs]),
                "fgsm_003": _ms([r["robustness"]["fgsm_003"] for r in runs]),
                "pgd10_001": _ms([r["robustness"]["pgd10_001"] for r in runs]),
                "pgd10_003": _ms([r["robustness"]["pgd10_003"] for r in runs]),
            }
        xp = res_dir / f"s8_xai_sun397_{m}_seed0.json"
        if xp.is_file():
            xd = json.loads(xp.read_text(encoding="utf-8"))
            xai_agg[m] = {k: {"ins": v["insertion_auc"], "del": v["deletion_auc"], "delta": v["delta_auc"]} for k, v in xd["xai_results"]["methods"].items()}

    for m in SAC_MODELS:
        sac_agg[m] = {}
        for b in (0.0, 0.1):
            bt = str(b).replace(".", "p")
            runs = []
            for s in seeds:
                p = res_dir / f"s8_sac_sun397_{m}_beta{bt}_seed{s}.json"
                if p.is_file():
                    runs.append(json.loads(p.read_text(encoding="utf-8")))
            if runs:
                def _ms(vals):
                    a = np.array(vals, dtype=np.float64)
                    return {"mean": round(float(a.mean()), 4), "std": round(float(a.std(ddof=0)), 4)}
                sac_agg[m][f"beta_{b}"] = {
                    "num_seeds": len(runs),
                    "clean_acc": _ms([r["clean_accuracy"] for r in runs]),
                    "macro_f1": _ms([r["macro_f1"] for r in runs]),
                    "fgsm_003": _ms([r["robustness"]["fgsm_003"] for r in runs]),
                    "pgd10_001": _ms([r["robustness"]["pgd10_001"] for r in runs]),
                    "pgd10_003": _ms([r["robustness"]["pgd10_003"] for r in runs]),
                    "vg_cam_cosine": _ms([r["cam_drift"]["vg_cam_cosine"] for r in runs]),
                    "vg_cam_spearman": _ms([r["cam_drift"]["vg_cam_spearman"] for r in runs]),
                    "vg_cam_top20_iou": _ms([r["cam_drift"]["vg_cam_top20_iou"] for r in runs]),
                    "vg_delta_auc": _ms([r["cam_drift"]["vg_delta_auc"] for r in runs]),
                }

    with open(res_dir / "s8_sun397_summary.json", "w", encoding="utf-8") as f:
        json.dump({"session_id": "S8", "dataset": "sun397_100", "train": train_agg, "xai": xai_agg, "sac": sac_agg}, f, indent=2)
    shutil.make_archive(str(root / "wave2_batch_d_s8_sun397_results"), "zip", str(res_dir))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Wave-2 Batch-D (S8): SUN397-100 3-Seed + XAI + SAC-PGD-AT")
    p.add_argument("--out_root", type=str, default=None)
    p.add_argument("--stages", nargs="+", default=["s8_train", "s8_xai", "s8_sac"], choices=["s8_train", "s8_xai", "s8_sac"])
    p.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--budget_minutes", type=float, default=540.0)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.perf_counter()
    budget_sec = args.budget_minutes * 60.0
    use_dp = torch.cuda.device_count() > 1

    env_name, root, res_dir, ckpt_dir, _ = detect_env_dirs(args.out_root)
    sync_existing_s8_results(res_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env_meta = get_env_metadata(env_name)
    cache_data = load_or_build_sun397_100_cache()

    print("=" * 80)
    print(f"SESSION {SESSION_ID} | Device: {device} ({env_meta['gpu_name']} x{env_meta['gpu_count']}) | Stages: {args.stages}")
    print("=" * 80)

    # 1. s8_train (6 models x 3 seeds)
    if "s8_train" in args.stages:
        for m in ALL_SIX_MODELS:
            for s in args.seeds:
                uid = f"s8_train_sun397_{m}_seed{s}"
                jp = res_dir / f"{uid}.json"
                if jp.is_file():
                    print(f"[SKIP] {uid}")
                    continue
                if m == "clip_zeroshot" and s > 0 and (res_dir / "s8_train_sun397_clip_zeroshot_seed0.json").is_file():
                    base_d = json.loads((res_dir / "s8_train_sun397_clip_zeroshot_seed0.json").read_text(encoding="utf-8"))
                    base_d["unit_id"], base_d["seed"], base_d["deterministic_mirror_of_seed0"] = uid, s, True
                    jp.write_text(json.dumps(base_d, indent=2), encoding="utf-8")
                    update_s8_summary_and_zip(root, res_dir, args.seeds)
                    continue
                if (time.perf_counter() - t0) > (budget_sec - 900):
                    print(f"[TIME GUARD] Stopping before {uid}")
                    update_s8_summary_and_zip(root, res_dir, args.seeds)
                    return
                ut0 = time.perf_counter()
                tr_l, va_l, te_l, te_ds, cnames = create_sun397_loaders(cache_data, seed=s, batch_size=args.batch_size)
                ckpt_p = ckpt_dir / f"best_{m}_sun397_seed{s}.pth"
                model = train_clean_sun397(m, s, tr_l, va_l, cnames, device, ckpt_p, use_dp=use_dp)
                c_acc, m_f1 = eval_clean_fp32(model, te_l, device)
                rob = eval_robustness_sun397_fp32(model, te_ds, device, seed=s, num_samples=1000, batch_size=args.batch_size)
                payload = {
                    "unit_id": uid, "session_id": "S8_train", "dataset": "sun397_100", "model": m, "seed": s,
                    "environment": env_meta, "clean_accuracy": c_acc, "macro_f1": m_f1, "robustness": rob,
                    "elapsed_seconds": round(time.perf_counter() - ut0, 2),
                }
                jp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
                update_s8_summary_and_zip(root, res_dir, args.seeds)
                print(f"[DONE] {uid} | Clean: {c_acc*100:.2f}% | FGSM(.03): {rob['fgsm_003']*100:.2f}% | PGD(.01/.03): {rob['pgd10_001']*100:.2f}%/{rob['pgd10_003']*100:.2f}% | {(time.perf_counter()-ut0)/60:.1f}m")
                del model
                gc.collect()
                torch.cuda.empty_cache()

    # 2. s8_xai (6 models, seed 0, N=500)
    if "s8_xai" in args.stages:
        _, _, _, te_ds, cnames = create_sun397_loaders(cache_data, seed=0, batch_size=args.batch_size)
        for m in ALL_SIX_MODELS:
            uid = f"s8_xai_sun397_{m}_seed0"
            jp = res_dir / f"{uid}.json"
            if jp.is_file():
                print(f"[SKIP] {uid}")
                continue
            if (time.perf_counter() - t0) > (budget_sec - 900):
                print(f"[TIME GUARD] Stopping before {uid}")
                update_s8_summary_and_zip(root, res_dir, args.seeds)
                return
            ut0 = time.perf_counter()
            ckpt_p = ckpt_dir / f"best_{m}_sun397_seed0.pth"
            model = build_model(m, num_classes=len(cnames), class_names=cnames, pretrained=(m.startswith("clip"))).to(device).float()
            if ckpt_p.is_file() and m != "clip_zeroshot":
                ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
                model.load_state_dict({k: (v.float() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in ck["model_state_dict"].items()}, strict=False)
            model = model.to(device).float().eval()
            xai_res = eval_xai_sun397_fp32(model, m, te_ds, device, num_samples=500)
            payload = {
                "unit_id": uid, "session_id": "S8_xai", "dataset": "sun397_100", "model": m, "seed": 0,
                "environment": env_meta, "xai_results": xai_res, "elapsed_seconds": round(time.perf_counter() - ut0, 2),
            }
            jp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            update_s8_summary_and_zip(root, res_dir, args.seeds)
            print(f"[DONE] {uid} | VG-LCAM dAUC: {xai_res['methods']['vg_layercam']['delta_auc']['mean']:+.4f} | Grad-CAM: {xai_res['methods']['gradcam']['delta_auc']['mean']:+.4f} | {(time.perf_counter()-ut0)/60:.1f}m")
            del model
            gc.collect()
            torch.cuda.empty_cache()

    # 3. s8_sac (convnext_tiny & swin_tiny x beta in {0.0, 0.1} x seeds {0,1,2})
    if "s8_sac" in args.stages:
        for m in SAC_MODELS:
            for b in (0.0, 0.1):
                bt = str(b).replace(".", "p")
                for s in args.seeds:
                    uid = f"s8_sac_sun397_{m}_beta{bt}_seed{s}"
                    jp = res_dir / f"{uid}.json"
                    if jp.is_file():
                        print(f"[SKIP] {uid}")
                        continue
                    if (time.perf_counter() - t0) > (budget_sec - 900):
                        print(f"[TIME GUARD] Stopping before {uid}")
                        update_s8_summary_and_zip(root, res_dir, args.seeds)
                        return
                    ut0 = time.perf_counter()
                    tr_l, va_l, te_l, te_ds, cnames = create_sun397_loaders(cache_data, seed=s, batch_size=args.batch_size)
                    init_ckpt = ckpt_dir / f"best_{m}_sun397_seed{s}.pth"
                    if not init_ckpt.is_file():
                        _ = train_clean_sun397(m, s, tr_l, va_l, cnames, device, init_ckpt, use_dp=use_dp)
                    model = train_sac_sun397(m, s, b, init_ckpt, tr_l, va_l, cnames, device, use_dp=use_dp)
                    c_acc, m_f1 = eval_clean_fp32(model, te_l, device)
                    rob = eval_robustness_sun397_fp32(model, te_ds, device, seed=s, num_samples=1000, batch_size=args.batch_size)
                    drift = eval_cam_drift_sun397_fp32(model, m, te_ds, device, seed=s, num_samples=200)
                    payload = {
                        "unit_id": uid, "session_id": "S8_sac", "dataset": "sun397_100", "model": m, "beta": b, "seed": s,
                        "environment": env_meta, "clean_accuracy": c_acc, "macro_f1": m_f1, "robustness": rob, "cam_drift": drift,
                        "elapsed_seconds": round(time.perf_counter() - ut0, 2),
                    }
                    jp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
                    update_s8_summary_and_zip(root, res_dir, args.seeds)
                    print(f"[DONE] {uid} | Clean: {c_acc*100:.2f}% | PGD(.01/.03): {rob['pgd10_001']*100:.2f}%/{rob['pgd10_003']*100:.2f}% | Cos: {drift['vg_cam_cosine']:.4f} | IoU: {drift['vg_cam_top20_iou']:.4f} | {(time.perf_counter()-ut0)/60:.1f}m")
                    del model
                    gc.collect()
                    torch.cuda.empty_cache()

    update_s8_summary_and_zip(root, res_dir, args.seeds)
    print(f"\nSESSION {SESSION_ID} FINISHED in {(time.perf_counter()-t0)/60:.1f}m -> {root / 'wave2_batch_d_s8_sun397_results.zip'}")


if __name__ == "__main__":
    main()
