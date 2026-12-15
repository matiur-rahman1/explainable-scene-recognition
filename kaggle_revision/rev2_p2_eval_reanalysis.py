#!/usr/bin/env python3
"""
Revision-2 — PRIORITY 2: Comprehensive Eval-Only Reanalysis + Frontier 100-Step APGD-CE
=======================================================================================
Strictly skips Priority 4 per user instructions. Designed for Kaggle 2x Tesla T4 (strict FP32,
dynamic dual-GPU work-stealing queue, 100% resumable per-unit JSON output).

Priority-Ordered Tiers (all <= ~5.0 h total wall time on 2x T4; time-box guard 420 min = 7.0 h):
  Tier 0 — P2(b) & P2(e): Swin-Tiny fairer Stage-4 hooks (norm1, norm2, block_out, final_norm) +
           Swin Stage-4 Global-Window Attention Rollout & Chefer Grad-Attention +
           complete 4-stage (56x56..7x7) formal sign-cancellation vs Grad-CAM/VG-LayerCAM Delta-AUC (N=200, Seed 0).
  Tier 1 — P2(c) (Unified P1 + Wave-1 Checkpoints): Post-defense faithfulness probed with VG-LayerCAM,
           Grad-CAM, AND HiResCAM (+ Swin final_norm probes) across Prob-Blur, Logit-Blur, Mean-Image,
           ROAD + PGD-10 CAM drift (N=200) on ALL 12 native-FP32 P1 checkpoints (ConvNeXt & Swin PGD-AT/SAC,
           Seeds 0-2) + Wave-1 TRADES (b=6) & MART (b=5) (Seed 0 first, then Seeds 1-2).
  Tier 2 — P2(a) Seed 0: Multi-metric attribution benchmark (Prob-Blur, Logit-Blur, Prob-Mean,
           Logit-Mean, ROAD) for VG-LayerCAM, Grad-CAM, HiResCAM, LayerCAM, Eigen-CAM, Ablation-CAM,
           Random on ALL 6 Intel configs (N=150, Seed 0).
  Tier 3 — P2(g): NWPU-RESISC45 CLIP aerial prompt templates ("a satellite image of {}") +
           strictly validation-selected 3-seed Linear-Probe sweep (zero test leakage) + Seed-0 PGD-10 & XAI.
  Tier 4 — P2(a) Seeds 1-2: 3-seed replication of Multi-metric (Prob/Logit/Mean/ROAD) for 6 fast CAM
           methods across all 5 trained Intel configs (N=150).
  Tier 5 — Frontier 100-Step APGD-CE (Existing Wave-1 TRADES b=6 & MART b=5, Seeds 0-2):
           Official autoattack 100-step APGD-CE (eps=0.03, N=500) + same-ckpt FGSM/PGD-10/APGD-25 (ZERO retraining).
  Tier 6 — Frontier 100-Step APGD-CE (Matched Lower-Beta Seed-0 TRADES b={1,2} & MART b=2 on ConvNeXt & Swin):
           3-epoch FP32 train + Official 100-step APGD-CE (N=500) + multi-probe Prob/Logit/Mean/ROAD (N=200).

Inputs to Attach on Kaggle (+ Add Input):
  - Dataset : `Intel Image Classification` (`puneet6060/intel-image-classification`)
  - Dataset : `NWPU-RESISC45` (for Tier 3 / P2g; auto-detected if attached)
  - Notebook: `notebook12b3779eb4`  (S1 clean ResNet-50, EfficientNet-B0, ConvNeXt-Tiny seeds 0-2)
  - Notebook: `notebook04eeb49274`  (S1 clean Swin-Tiny & CLIP-Linear seeds 0-2)
  - Notebook: `rev2_p1a_convnext_s01` (Native-FP32 P1 ConvNeXt PGD-AT/SAC seeds 0-1)
  - Notebook: `rev2_p1b_convnext_s2_swin_s012` (Native-FP32 P1 ConvNeXt seed 2 + Swin seeds 0-2)
  - Notebook: `Wave 1 Batch-A` (TRADES/MART ConvNeXt seeds 0-2)
  - Notebook: `Wave 1 Batch-B` (TRADES/MART Swin seeds 0-2)

Output to Download:
  - `/kaggle/working/rev2_p2_results.zip` (all `rev2_p2*.json` logs + summary manifest)
"""

import argparse
import gc
import hashlib
import json
import math
import multiprocessing as mp
import os
import queue as pyqueue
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
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

import timm

JOB_ID = "rev2_p2_eval_reanalysis"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

GENERIC_PROMPTS = [
    "a photo of a {}.",
    "a photo of the {} scene.",
    "an image of a {}.",
    "a natural scene showing {}.",
    "a photograph of a {} environment.",
]
AERIAL_SINGLE_PROMPT = [
    "a satellite image of {}.",
]
AERIAL_ENSEMBLE_PROMPTS = [
    "a satellite image of {}.",
    "a centered satellite photo of {}.",
    "an aerial photograph of {}.",
    "a remote sensing image of {}.",
    "an overhead satellite view of {}.",
    "a satellite view showing {}.",
    "aerial imagery of {}.",
]

TIMM_REGISTRY = {
    "resnet50": "resnet50",
    "efficientnet_b0": "efficientnet_b0",
    "convnext_tiny": "convnext_tiny",
    "swin_tiny": "swin_tiny_patch4_window7_224",
}
ALL_SIX = ["resnet50", "efficientnet_b0", "convnext_tiny", "swin_tiny", "clip_linear", "clip_zeroshot"]


# ---------------------------------------------------------------------------
# Environment, Determinism, Discovery & Strict Provenance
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


def print_system_header(time_box_min: float) -> Dict[str, Any]:
    print("=" * 84)
    print(f"JOB: {JOB_ID} | Time Box Guard: {time_box_min:.0f} min")
    print("=" * 84)
    try:
        print(subprocess.check_output(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.free", "--format=csv"], text=True).strip())
    except Exception:
        pass
    try:
        print(subprocess.check_output(["free", "-h"], text=True).strip())
    except Exception:
        pass
    import autoattack  # type: ignore
    import open_clip  # type: ignore

    work = Path("/kaggle/working") if Path("/kaggle/working").is_dir() else Path.cwd()
    free_gb = shutil.disk_usage(work).free / (1024 ** 3)
    print(
        f"Disk Free ({work}): {free_gb:.2f} GB | PyTorch: {torch.__version__} | timm: {timm.__version__} | "
        f"open_clip: {getattr(open_clip, '__version__', 'installed')} | GPUs: {torch.cuda.device_count()}"
    )
    print(f"AutoAttack: {autoattack.__file__}")
    return {
        "job_id": JOB_ID,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "torch_version": torch.__version__,
        "timm_version": timm.__version__,
        "autoattack_module": str(autoattack.__file__),
        "gpu_count": torch.cuda.device_count(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "disk_free_gb_start": round(free_gb, 2),
    }


def get_dirs(out_root: Optional[str] = None) -> Tuple[Path, Path, Path]:
    root = Path(out_root) if out_root else (Path("/kaggle/working") if Path("/kaggle/working").is_dir() else Path.cwd())
    res_dir, ckpt_dir, cache_dir = root / "results", root / "checkpoints", root / "pretrained_cache"
    for d in (res_dir, ckpt_dir, cache_dir):
        d.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(cache_dir / "hf")
    os.environ["TORCH_HOME"] = str(cache_dir / "torch")
    os.environ["TIMM_CACHE_DIR"] = str(cache_dir / "timm")
    return root, res_dir, ckpt_dir


def discover_files(res_dir: Path, ckpt_dir: Path) -> Tuple[Dict[str, Path], Dict[str, List[str]]]:
    candidates: Dict[str, List[Path]] = {}
    for cf in sorted(ckpt_dir.glob("*.pth")):
        candidates.setdefault(cf.name, []).append(cf)
    k_in = Path("/kaggle/input")
    if k_in.is_dir():
        for cf in sorted(k_in.rglob("*.pth")):
            candidates.setdefault(cf.name, []).append(cf)
        for jf in sorted(k_in.rglob("rev2_p2*.json")):
            dst = res_dir / jf.name
            if not dst.is_file():
                shutil.copy2(jf, dst)

    def _rank(p: Path) -> Tuple[int, str]:
        s = str(p).lower()
        if str(ckpt_dir).lower() in s:
            return (0, s)
        if "rev2" in s or "p1a" in s or "p1b" in s:
            return (1, s)
        if "job2" in s:
            return (2, s)
        if "wave" in s:
            return (3, s)
        if "notebook" in s:
            return (4, s)
        return (5, s)

    resolved: Dict[str, Path] = {}
    dups: Dict[str, List[str]] = {}
    for name, paths in sorted(candidates.items()):
        ordered = sorted(paths, key=_rank)
        resolved[name] = ordered[0]
        if len(ordered) > 1:
            dups[name] = [str(x) for x in ordered]
    print(f"[DISCOVERY] Resolved {len(resolved)} unique .pth checkpoints ({len(dups)} duplicates resolved deterministically).")
    return resolved, dups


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
        for tr, te in [(r / "seg_train" / "seg_train", r / "seg_test" / "seg_test"), (r / "seg_train", r / "seg_test")]:
            if tr.is_dir() and te.is_dir() and len([d for d in tr.iterdir() if d.is_dir() and d.name != "seg_train"]) == 6:
                return tr, te
    import kagglehub  # type: ignore

    dl = Path(kagglehub.dataset_download("puneet6060/intel-image-classification"))
    for tr, te in [(dl / "seg_train" / "seg_train", dl / "seg_test" / "seg_test"), (dl / "seg_train", dl / "seg_test")]:
        if tr.is_dir() and te.is_dir():
            return tr, te
    raise FileNotFoundError("Intel seg_train/seg_test not found.")


def discover_nwpu_dir(extra_dir: Optional[str] = None) -> Optional[Path]:
    img_exts = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}
    cands: List[Path] = [Path(extra_dir)] if extra_dir else []
    k_in = Path("/kaggle/input")
    if k_in.is_dir():
        for d in sorted(k_in.rglob("*")):
            if d.is_dir() and len(d.parts) <= 10:
                cands.append(d)
    for d in cands:
        if not d.is_dir():
            continue
        subs = [s for s in d.iterdir() if s.is_dir() and not s.name.startswith(".")]
        if len(subs) == 45:
            imgs = [f for f in subs[0].iterdir() if f.is_file() and f.suffix.lower() in img_exts]
            if len(imgs) >= 10:
                print(f"[NWPU-RESISC45] Detected 45-class aerial dataset at {d}")
                return d
    print("[NWPU-RESISC45] Not attached under /kaggle/input (P2g NWPU CLIP check will be skipped).")
    return None


# ---------------------------------------------------------------------------
# Dataset Splits & Wrappers
# ---------------------------------------------------------------------------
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


def stratified_split_3way(targets: Sequence[int], seed: int = 0) -> Tuple[List[int], List[int], List[int]]:
    """Exact Job-5 NWPU-RESISC45 split: 20% deterministic test holdout (seed=42) + 85/15 train/val varying by seed."""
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
    rng_s.shuffle(tr)
    rng_s.shuffle(va)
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


class PixelSpaceNormalizedWrapper(nn.Module):
    """Wraps an ImageNet-normalized classifier to accept [0, 1] pixel tensors in strict FP32."""

    def __init__(self, base_model: nn.Module):
        super().__init__()
        self.base_model = base_model
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1))

    def forward(self, x_01: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=x_01.device.type, enabled=False):
            return self.base_model((x_01.float() - self.mean) / self.std).float()


class CLIPSceneClassifier(nn.Module):
    """Exact attribute-compatible CLIP ViT-B/16 wrapper matching s1_train_b.py."""

    def __init__(self, class_names: Sequence[str], mode: str = "zeroshot", prompt_templates: Sequence[str] = GENERIC_PROMPTS):
        super().__init__()
        import open_clip  # type: ignore

        self.mode = mode.lower()
        self.class_names = list(class_names)
        clip_m, _, _ = open_clip.create_model_and_transforms("ViT-B-16", pretrained="openai")
        tok = open_clip.get_tokenizer("ViT-B-16")
        self.visual = clip_m.visual.float()
        self.logit_scale = clip_m.logit_scale.exp().detach().float()
        self.register_buffer("im_mean", torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("im_std", torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("cl_mean", torch.tensor(CLIP_MEAN, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("cl_std", torch.tensor(CLIP_STD, dtype=torch.float32).view(1, 3, 1, 1))
        with torch.no_grad():
            tws = []
            for cn in class_names:
                cl = cn.strip("/").split("/")[-1].replace("_", " ")
                emb = F.normalize(clip_m.encode_text(tok([tpl.format(cl) for tpl in prompt_templates])).float(), dim=-1)
                tws.append(F.normalize(emb.mean(dim=0), dim=-1))
            tw = torch.stack(tws, dim=1)  # (D, K)
        for p in self.visual.parameters():
            p.requires_grad = False
        if self.mode == "zeroshot":
            self.register_buffer("text_Features", tw)
            self.head = None
        else:
            self.head = nn.Linear(tw.shape[0], len(class_names))
            with torch.no_grad():
                self.head.weight.copy_(tw.T * float(self.logit_scale.item()))
                self.head.bias.zero_()
        del clip_m

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            rgb = torch.clamp(x.float() * self.im_std + self.im_mean, 0.0, 1.0)
            x_c = (rgb - self.cl_mean) / self.cl_std
            feats = F.normalize(self.visual(x_c).float(), dim=-1)
            if self.mode == "zeroshot":
                return float(self.logit_scale.item()) * (feats @ self.text_Features)
            return self.head(feats)


def load_model_strict_fp32(
    model_name: str,
    ckpt_path: Optional[Path],
    class_names: Sequence[str],
    device: torch.device,
) -> Tuple[nn.Module, Dict[str, Any]]:
    if model_name == "clip_zeroshot":
        m = CLIPSceneClassifier(class_names, mode="zeroshot").to(device).float().eval()
        return m, {"source_type": "openai_clip_zeroshot_fp32", "upcast_from_fp16": False, "strict_load_verified": True}

    if model_name == "clip_linear":
        assert ckpt_path is not None
        m = CLIPSceneClassifier(class_names, mode="linear")
        raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = raw.get("model_state_dict", raw.get("state_dict", raw)) if isinstance(raw, dict) else raw
        dtypes = Counter(str(v.dtype) for v in sd.values() if torch.is_tensor(v))
        clean = {k.replace("module.", ""): (v.float() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in sd.items()}
        assert "head.weight" in clean and "head.bias" in clean, f"CLIP linear ckpt missing head keys: {list(clean.keys())[:10]}"
        incompat = m.load_state_dict(clean, strict=False)
        bad_missing = [k for k in incompat.missing_keys if k.startswith("head.") or k.startswith("visual.")]
        assert len(bad_missing) == 0, f"CLIP linear missing critical keys: {bad_missing}"
        m = m.to(device).float().eval()
        return m, {
            "full_path": str(ckpt_path),
            "filename": ckpt_path.name,
            "sha256": file_sha256(ckpt_path),
            "on_disk_tensor_dtypes": dict(dtypes),
            "upcast_from_fp16": ("torch.float16" in dtypes),
            "strict_load_verified": True,
        }

    assert ckpt_path is not None
    m = timm.create_model(TIMM_REGISTRY[model_name], pretrained=False, num_classes=len(class_names), drop_rate=0.2).float()
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = raw.get("model_state_dict", raw.get("state_dict", raw)) if isinstance(raw, dict) else raw
    dtypes = Counter(str(v.dtype) for v in sd.values() if torch.is_tensor(v))
    clean = {k.replace("module.", ""): (v.float() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in sd.items()}
    incompat = m.load_state_dict(clean, strict=True)
    assert len(incompat.missing_keys) == 0 and len(incompat.unexpected_keys) == 0, f"Strict load failed: {incompat}"
    m = m.to(device).float().eval()
    assert all(not sub.training for sub in m.modules())
    assert all(p.dtype == torch.float32 for p in m.parameters())
    return m, {
        "full_path": str(ckpt_path),
        "filename": ckpt_path.name,
        "sha256": file_sha256(ckpt_path),
        "on_disk_tensor_dtypes": dict(dtypes),
        "upcast_from_fp16": ("torch.float16" in dtypes),
        "strict_load_verified": True,
    }


# ---------------------------------------------------------------------------
# Reshape, Target Layers, Sign-Cancellation, CAMs, Ablation-CAM, Swin Attention
# ---------------------------------------------------------------------------
def _swin_reshape(t: torch.Tensor) -> torch.Tensor:
    if t.ndim == 4:
        if t.shape[1] == t.shape[2] and t.shape[-1] >= t.shape[1]:
            return t.permute(0, 3, 1, 2).contiguous()
        return t.contiguous()
    b, l, c = t.shape
    h = int(math.isqrt(l))
    return t.reshape(b, h, h, c).permute(0, 3, 1, 2).contiguous()


def _convnext_reshape(t: torch.Tensor) -> torch.Tensor:
    return t.permute(0, 3, 1, 2).contiguous() if (t.ndim == 4 and t.shape[-1] > t.shape[1]) else t.contiguous()


def _clip_reshape(t: torch.Tensor) -> torch.Tensor:
    if t.ndim == 3 and t.shape[0] == 197 and t.shape[1] != 197:
        t = t.permute(1, 0, 2).contiguous()
    patches = t[:, 1:, :]
    b, l, c = patches.shape
    h = int(math.isqrt(l))
    return patches.reshape(b, h, h, c).permute(0, 3, 1, 2).contiguous()


def get_target_layer(model: nn.Module, model_name: str) -> Tuple[nn.Module, Optional[Callable[[torch.Tensor], torch.Tensor]]]:
    if model_name == "resnet50":
        return model.layer4[-1], None
    if model_name == "efficientnet_b0":
        return model.conv_head, None
    if model_name == "convnext_tiny":
        return model.stages[-1].blocks[-1], _convnext_reshape
    if model_name == "swin_tiny":
        return model.layers[3].blocks[-1].norm1, _swin_reshape
    if model_name in ("clip_linear", "clip_zeroshot"):
        return model.visual.transformer.resblocks[-1].ln_1, _clip_reshape
    raise ValueError(model_name)


def _upsample_norm(raw_2d: np.ndarray, size: int = 224) -> np.ndarray:
    t = torch.from_numpy(np.asarray(raw_2d, dtype=np.float32)).unsqueeze(0).unsqueeze(0)
    up = F.interpolate(t, size=(size, size), mode="bilinear", align_corners=False).squeeze().numpy()
    mn, mx = float(up.min()), float(up.max())
    if mx - mn > 1e-7:
        return ((up - mn) / (mx - mn)).astype(np.float32)
    return np.zeros((size, size), dtype=np.float32)


def compute_act_grad_at_layer(
    model: nn.Module,
    layer: nn.Module,
    reshape_tf: Optional[Callable[[torch.Tensor], torch.Tensor]],
    x: torch.Tensor,
    target_cls: int,
) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    cap: Dict[str, torch.Tensor] = {}

    def _fhook(_m, _i, out):
        t = out[0] if isinstance(out, tuple) else out
        if t.requires_grad:
            t.retain_grad()
        cap["act"] = t

    h = layer.register_forward_hook(_fhook)
    try:
        model.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            xg = x.detach().float().clone().requires_grad_(True)
            model(xg)[0, target_cls].backward()
            a = reshape_tf(cap["act"]) if reshape_tf else cap["act"]
            g = reshape_tf(cap["act"].grad) if reshape_tf else cap["act"].grad
            return a.detach().float().cpu().numpy()[0], g.detach().float().cpu().numpy()[0]
    finally:
        h.remove()


def sign_cancel_stats(act: np.ndarray, grad: np.ndarray) -> Dict[str, float]:
    """Formal sign-cancellation metrics C_ch, C_mass, and negative activation mass fraction rho_neg."""
    eps = 1e-12
    abs_sum = np.sum(np.abs(grad), axis=(1, 2))
    net_abs = np.abs(np.sum(grad, axis=(1, 2)))
    valid = abs_sum > eps
    c_ch = float(np.mean(1.0 - net_abs[valid] / abs_sum[valid])) if valid.any() else 0.0
    c_mass = float(1.0 - np.sum(net_abs[valid]) / (np.sum(abs_sum[valid]) + eps)) if valid.any() else 0.0
    rho_neg = float(np.sum(np.maximum(-act, 0.0)) / (np.sum(np.abs(act)) + eps))
    return {"c_ch": c_ch, "c_mass": c_mass, "rho_neg": rho_neg}


def cams_from_act_grad(act: np.ndarray, grad: np.ndarray, methods: Sequence[str], seed: int = 0) -> Dict[str, np.ndarray]:
    eps = 1e-7
    out: Dict[str, np.ndarray] = {}
    g2 = grad ** 2
    for m in methods:
        if m == "gradcam":
            w = np.mean(grad, axis=(1, 2), keepdims=True)
            raw = np.maximum(np.sum(w * act, axis=0), 0.0)
        elif m == "layercam":
            raw = np.maximum(np.sum(np.maximum(grad, 0.0) * act, axis=0), 0.0)
        elif m == "hirescam":
            raw = np.maximum(np.sum(grad * act, axis=0), 0.0)
        elif m == "vg_layercam":
            w = np.sum(g2 * np.maximum(act, 0.0), axis=(1, 2), keepdims=True) / (np.sum(g2, axis=(1, 2), keepdims=True) + eps)
            w = w / (np.mean(w, axis=0, keepdims=True) + eps)
            raw = np.maximum(np.sum(w * np.maximum(grad, 0.0) * act, axis=0), 0.0)
        elif m == "eigencam":
            c, h, w_s = act.shape
            mat = act.reshape(c, h * w_s)
            mat = mat - np.mean(mat, axis=1, keepdims=True)
            try:
                _, _, vt = np.linalg.svd(mat, full_matrices=False)
                comp = vt[0].reshape(h, w_s)
                if np.corrcoef(comp.reshape(-1), act.mean(axis=0).reshape(-1))[0, 1] < 0:
                    comp = -comp
                raw = np.maximum(comp, 0.0)
            except Exception:
                raw = np.maximum(np.mean(act, axis=0), 0.0)
        elif m == "random":
            out[m] = np.random.default_rng(seed).random((224, 224), dtype=np.float32)
            continue
        else:
            raise ValueError(f"Unknown CAM method: {m}")
        out[m] = _upsample_norm(raw)
    return out


@torch.no_grad()
def pure_pytorch_ablation_cam_fp32(
    model: nn.Module,
    model_name: str,
    x: torch.Tensor,
    target_cls: int,
    act_np: np.ndarray,
    batch_ch: int = 64,
) -> np.ndarray:
    """Exact pure-PyTorch FP32 Ablation-CAM (Desai & Ramaswamy, WACV 2020)."""
    t_layer, _ = get_target_layer(model, model_name)
    device = x.device
    with torch.amp.autocast(device_type=device.type, enabled=False):
        base_score = float(model(x.float())[0, target_cls].item())
    c_total = act_np.shape[0]
    weights = np.zeros(c_total, dtype=np.float32)

    probe: Dict[str, Any] = {}

    def _ph(_m, _i, out):
        t = out[0] if isinstance(out, tuple) else out
        probe["shape"] = tuple(t.shape)

    hd = t_layer.register_forward_hook(_ph)
    try:
        with torch.amp.autocast(device_type=device.type, enabled=False):
            _ = model(x.float())
    finally:
        hd.remove()
    rs = probe["shape"]
    is_bchw = (len(rs) == 4 and rs[1] == c_total)
    is_bhwc = (len(rs) == 4 and rs[-1] == c_total)
    is_lbc = (len(rs) == 3 and rs[0] == 197 and rs[-1] == c_total)
    is_blc = (len(rs) == 3 and rs[1] == 197 and rs[-1] == c_total)

    for st in range(0, c_total, batch_ch):
        ed = min(c_total, st + batch_ch)
        k_n = ed - st
        xb = x.float().expand(k_n, -1, -1, -1).contiguous()

        def _ablate(_m, _i, out):
            is_tup = isinstance(out, tuple)
            t = (out[0] if is_tup else out).clone()
            idx_b = torch.arange(k_n, device=t.device)
            idx_c = torch.arange(st, ed, device=t.device)
            if is_bchw:
                t[idx_b, idx_c, :, :] = 0.0
            elif is_bhwc:
                t[idx_b, :, :, idx_c] = 0.0
            elif is_lbc:
                t[:, idx_b, idx_c] = 0.0
            elif is_blc:
                t[idx_b, :, idx_c] = 0.0
            return (t, *out[1:]) if is_tup else t

        ha = t_layer.register_forward_hook(_ablate)
        try:
            with torch.amp.autocast(device_type=device.type, enabled=False):
                scores = model(xb)[:, target_cls].float().cpu().numpy()
        finally:
            ha.remove()
        denom = abs(base_score) + 1e-7
        weights[st:ed] = np.maximum((base_score - scores) / denom, 0.0)

    raw = np.maximum(np.sum(weights[:, None, None] * act_np, axis=0), 0.0)
    return _upsample_norm(raw)


def compute_swin_stage4_rollout_and_chefer(
    model: nn.Module,
    x: torch.Tensor,
    target_cls: int,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Exact Swin-Tiny Stage-4 Global-Window (7x7=49 tokens, shift_size=0) Attention Rollout & Chefer Grad-Attention.
    Sets `fused_attn = False` on Stage-4 WindowAttention blocks to expose exact post-softmax attention tensors
    and verifies logit parity vs fused_attn.
    """
    model.eval()
    blocks = list(model.layers[3].blocks)
    orig_flags = [getattr(b.attn, "fused_attn", None) for b in blocks]

    with torch.no_grad():
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            logits_ref = model(x.float()).float()

    for b in blocks:
        if hasattr(b.attn, "fused_attn"):
            b.attn.fused_attn = False

    captured: List[torch.Tensor] = []
    handles = []
    try:
        for b in blocks:
            def _ah(_m, _i, out):
                t = out[0] if isinstance(out, tuple) else out
                if t.requires_grad:
                    t.retain_grad()
                captured.append(t)
            target_attn_mod = b.attn.softmax if hasattr(b.attn, "softmax") else b.attn.attn_drop
            handles.append(target_attn_mod.register_forward_hook(_ah))

        model.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            xg = x.detach().float().clone().requires_grad_(True)
            logits_unf = model(xg).float()
            parity_diff = float((logits_unf.detach() - logits_ref).abs().max().item())
            logits_unf[0, target_cls].backward()

        assert len(captured) == len(blocks), f"Expected {len(blocks)} Stage-4 attention tensors, got {len(captured)}"
        n_tok = captured[0].shape[-1]
        h_s = int(math.isqrt(n_tok))
        assert h_s * h_s == n_tok and captured[0].shape[0] == 1, f"Unexpected Stage-4 attn shape: {tuple(captured[0].shape)}"

        # 1. Abnar & Zuidema Attention Rollout across Stage-4 global blocks
        eye = np.eye(n_tok, dtype=np.float64)
        r_roll = eye.copy()
        for t in captured:
            a_mean = t[0].detach().float().cpu().numpy().mean(axis=0).astype(np.float64)  # (49, 49)
            a_aug = 0.5 * a_mean + 0.5 * eye
            a_aug = a_aug / (a_aug.sum(axis=-1, keepdims=True) + 1e-8)
            r_roll = a_aug @ r_roll
        # Uniform GAP query readout (Swin uses Global Average Pooling, no [CLS] token)
        roll_2d = r_roll.mean(axis=0).reshape(h_s, h_s)

        # 2. Chefer et al. (2021) Grad-Attention across Stage-4 global blocks
        r_chef = eye.copy()
        for t in captured:
            assert t.grad is not None, "Stage-4 attention gradient is None!"
            a_np = t[0].detach().float().cpu().numpy().astype(np.float64)
            g_np = t.grad[0].detach().float().cpu().numpy().astype(np.float64)
            w_bar = np.maximum(a_np * g_np, 0.0).mean(axis=0)  # (49, 49)
            r_chef = r_chef + (w_bar @ r_chef)
        chef_2d = np.maximum((r_chef - eye).mean(axis=0), 0.0).reshape(h_s, h_s)

        return _upsample_norm(roll_2d), _upsample_norm(chef_2d), parity_diff
    finally:
        for h in handles:
            h.remove()
        for b, fl in zip(blocks, orig_flags):
            if fl is not None:
                b.attn.fused_attn = fl


# ---------------------------------------------------------------------------
# Faithfulness Evaluation: Prob-Blur, Logit-Blur, Prob-Mean, Logit-Mean, ROAD
# ---------------------------------------------------------------------------
def _trapz(y: np.ndarray, x: np.ndarray) -> float:
    fn = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    return float(fn(y, x))


def _road_noisy_linear_impute_np(img_chw: np.ndarray, mask_keep: np.ndarray, rng: np.random.Generator) -> np.ndarray:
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

    a_mat = sp.csr_matrix((vals, (rows, cols)), shape=(n, n))
    sol = spla.spsolve(a_mat, rhs)
    if sol.ndim == 1:
        sol = sol[:, None]
    out = img_flat.copy()
    miss_idx = np.where(~keep)[0]
    out[miss_idx] = sol[miss_idx] + rng.normal(0.0, 0.01, size=(len(miss_idx), c))
    return out.T.reshape(c, h, w).astype(np.float32)


@torch.no_grad()
def eval_cam_multimetric(
    model: nn.Module,
    x: torch.Tensor,
    cam: np.ndarray,
    target_class: int,
    img_seed: int,
    compute_road: bool = True,
    steps: int = 20,
) -> Dict[str, float]:
    """Computes Prob-Blur, Logit-Blur, Prob-Mean, Logit-Mean, and ROAD (Prob & Logit) in strict FP32."""
    model.eval()
    device = x.device
    _, _, h, w = x.shape
    total = h * w
    blur = F.avg_pool2d(x, 21, 1, 10)
    mean_base = torch.zeros_like(x)  # In ImageNet-normalized space, 0.0 == ImageNet mean image
    order = np.argsort(-cam.reshape(-1))
    fracs = np.linspace(0.0, 1.0, steps + 1)

    ins_b, del_b, ins_m, del_m = [], [], [], []
    for f in fracs:
        k = int(round(f * total))
        mk = np.zeros(total, dtype=np.float32)
        if k > 0:
            mk[order[:k]] = 1.0
        mt = torch.from_numpy(mk.reshape(1, 1, h, w)).to(device)
        ins_b.append(x * mt + blur * (1.0 - mt))
        del_b.append(x * (1.0 - mt) + blur * mt)
        ins_m.append(x * mt + mean_base * (1.0 - mt))
        del_m.append(x * (1.0 - mt) + mean_base * mt)

    with torch.amp.autocast(device_type=device.type, enabled=False):
        lg_b = model(torch.cat(ins_b + del_b, dim=0).float()).float()
        pb = torch.softmax(lg_b, dim=1)[:, target_class].cpu().numpy()
        lb = lg_b[:, target_class].cpu().numpy()
        lg_m = model(torch.cat(ins_m + del_m, dim=0).float()).float()
        pm = torch.softmax(lg_m, dim=1)[:, target_class].cpu().numpy()
        lm = lg_m[:, target_class].cpu().numpy()

    mid = len(fracs)
    res = {
        "prob_blur_delta": _trapz(pb[:mid], fracs) - _trapz(pb[mid:], fracs),
        "logit_blur_delta": _trapz(lb[:mid], fracs) - _trapz(lb[mid:], fracs),
        "prob_mean_delta": _trapz(pm[:mid], fracs) - _trapz(pm[mid:], fracs),
        "logit_mean_delta": _trapz(lm[:mid], fracs) - _trapz(lm[mid:], fracs),
    }

    if compute_road:
        road_ps = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
        rng = np.random.default_rng(5000 + img_seed)
        x_s = F.interpolate(x, size=(56, 56), mode="bilinear", align_corners=False)[0].cpu().numpy()
        c_s = F.interpolate(torch.from_numpy(cam).unsqueeze(0).unsqueeze(0), size=(56, 56), mode="bilinear", align_corners=False)[0, 0].numpy()
        ord_s = np.argsort(-c_s.reshape(-1))
        morf_l, lerf_l = [], []
        for p_rem in road_ps:
            k_rem = int(round(p_rem * 56 * 56))
            km = np.ones(56 * 56, dtype=bool); km[ord_s[:k_rem]] = False
            kl = np.ones(56 * 56, dtype=bool); kl[ord_s[-k_rem:]] = False
            morf_l.append(torch.from_numpy(_road_noisy_linear_impute_np(x_s, km.reshape(56, 56), rng)))
            lerf_l.append(torch.from_numpy(_road_noisy_linear_impute_np(x_s, kl.reshape(56, 56), rng)))
        batch_r = F.interpolate(torch.stack(morf_l + lerf_l, dim=0).to(device).float(), size=(224, 224), mode="bilinear", align_corners=False)
        with torch.amp.autocast(device_type=device.type, enabled=False):
            lgr = model(batch_r).float()
            pr = torch.softmax(lgr, dim=1)[:, target_class].cpu().numpy()
            lr = lgr[:, target_class].cpu().numpy()
        n_p = len(road_ps)
        res["road_combined_prob"] = 0.5 * (float(np.mean(pr[n_p:])) - float(np.mean(pr[:n_p])))
        res["road_combined_logit"] = 0.5 * (float(np.mean(lr[n_p:])) - float(np.mean(lr[:n_p])))
    return res


def summarize_metric_dict(agg: Dict[str, List[float]], keep_per_image: bool = True) -> Dict[str, Any]:
    out = {
        "summary": {k: {"mean": round(float(np.mean(v)), 4), "std": round(float(np.std(v)), 4)} for k, v in agg.items()}
    }
    if keep_per_image:
        out["per_image"] = {k: [round(float(x), 5) for x in v] for k, v in agg.items()}
    return out


# ---------------------------------------------------------------------------
# Attacks (Pixel-Space & Normalized-Space) + TRADES/MART Training (Tier 6)
# ---------------------------------------------------------------------------
def _norm_bounds(device: torch.device):
    m = torch.tensor(IMAGENET_MEAN, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    s = torch.tensor(IMAGENET_STD, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    return (0.0 - m) / s, (1.0 - m) / s, s


def pgd_norm_fp32(model: nn.Module, images: torch.Tensor, labels: torch.Tensor, eps: float = 0.03, steps: int = 10) -> torch.Tensor:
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


def eval_frontier_apgd100(
    base_model: nn.Module,
    model_name: str,
    test_ds_01: Dataset,
    device: torch.device,
    seed: int,
    n_img: int = 500,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Runs Clean, FGSM, PGD-10, 25-step APGD-CE, Unbounded PGD(0.50), and Official AutoAttack 100-step APGD-CE."""
    from autoattack import AutoAttack  # type: ignore

    wrapped = PixelSpaceNormalizedWrapper(base_model).to(device).float().eval()
    idx = get_stratified_indices(getattr(test_ds_01, "targets", []), n_img, seed=42)
    x_all, y_all = next(iter(DataLoader(Subset(test_ds_01, idx), batch_size=len(idx), shuffle=False)))
    x_all, y_all = x_all.float(), y_all.long()
    bs = 32 if model_name == "swin_tiny" else 50

    set_seed(seed + 2026)
    n = len(x_all)
    c_cl = c_fg = c_p10 = c_ap25 = c_unb = 0
    for st in range(0, n, bs):
        xb = x_all[st : st + bs].to(device).float()
        yb = y_all[st : st + bs].to(device).long()
        with torch.no_grad():
            c_cl += int((wrapped(xb).argmax(dim=1) == yb).sum().item())
        adv_fg = fgsm_pixel_fp32(wrapped, xb, yb, 0.03)
        adv_p10 = pgd_pixel_fp32(wrapped, xb, yb, 0.03, 10)
        adv_ap25 = apgd_ce_25step_pixel_fp32(wrapped, xb, yb, 0.03, 25)
        adv_unb = pgd_pixel_fp32(wrapped, xb, yb, 0.50, 10)
        with torch.no_grad():
            c_fg += int((wrapped(adv_fg).argmax(dim=1) == yb).sum().item())
            c_p10 += int((wrapped(adv_p10).argmax(dim=1) == yb).sum().item())
            c_ap25 += int((wrapped(adv_ap25).argmax(dim=1) == yb).sum().item())
            c_unb += int((wrapped(adv_unb).argmax(dim=1) == yb).sum().item())

    adversary = AutoAttack(
        wrapped,
        norm="Linf",
        eps=0.03,
        version="custom",
        attacks_to_run=["apgd-ce"],
        device=device,
        verbose=False,
    )
    adversary.seed = 42 + seed
    if dry_run:
        adversary.apgd.n_iter = 5
    x_adv = adversary.run_standard_evaluation(x_all, y_all, bs=bs)
    preds = []
    with torch.no_grad():
        for st in range(0, len(x_adv), 64):
            preds.append(wrapped(x_adv[st : st + 64].to(device)).argmax(dim=1).cpu())
    ap100 = float((torch.cat(preds, dim=0) == y_all).float().mean().item())
    max_linf = float((x_adv - x_all).abs().max().item())
    assert max_linf <= 0.03005

    return {
        "num_eval_images": n,
        "epsilon": 0.03,
        "clean_accuracy": round(c_cl / n, 4),
        "fgsm_003_accuracy": round(c_fg / n, 4),
        "pgd10_003_accuracy": round(c_p10 / n, 4),
        "fgsm_minus_pgd10_gap": round((c_fg - c_p10) / n, 4),
        "apgd_ce_25step_accuracy": round(c_ap25 / n, 4),
        "official_apgd_ce_100step_accuracy": round(ap100, 4),
        "unbounded_pgd_050_accuracy": round(c_unb / n, 4),
        "max_linf_verified": round(max_linf, 5),
    }


def train_trades_mart_fp32(
    model_name: str,
    defense: str,
    beta_val: float,
    seed: int,
    clean_ckpt: Path,
    train_ds: Dataset,
    val_ds: Dataset,
    class_names: Sequence[str],
    device: torch.device,
    dry_run: bool = False,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Canonical 3-epoch strict-FP32 TRADES/MART training (exact Job-3 recipe)."""
    set_seed(seed + int(round(beta_val * 1000)) + (100 if defense == "mart" else 0))
    model, init_info = load_model_strict_fp32(model_name, clean_ckpt, class_names, device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    epochs = 1 if dry_run else 3
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    ce = nn.CrossEntropyLoss(label_smoothing=0.05)
    tr_loader = DataLoader(train_ds, batch_size=64, shuffle=True, num_workers=2, pin_memory=(device.type == "cuda"))
    val_sub = DataLoader(Subset(val_ds, get_stratified_indices(getattr(val_ds, "targets", []), 32 if dry_run else 300, seed=seed)), batch_size=64, shuffle=False)

    best_score, best_sd = -1.0, None
    for _ in range(epochs):
        model.train()
        for bi, (imgs, lbls) in enumerate(tr_loader):
            if dry_run and bi >= 2:
                break
            imgs, lbls = imgs.to(device).float(), lbls.to(device)
            adv = trades_inner_pgd_fp32(model, imgs, 0.03, 2) if defense == "trades" else pgd_norm_fp32(model, imgs, lbls, 0.03, 2)
            model.train()
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=False):
                lc, la = model(imgs), model(adv)
                if defense == "trades":
                    loss = ce(lc, lbls) + float(beta_val) * F.kl_div(F.log_softmax(la, dim=1), F.softmax(lc, dim=1), reduction="batchmean")
                else:
                    pc, pa = F.softmax(lc, dim=1), F.softmax(la, dim=1)
                    b_r = torch.arange(imgs.size(0), device=device)
                    _, t2i = torch.topk(pa, 2, dim=1)
                    ru = torch.where(t2i[:, 0] == lbls, t2i[:, 1], t2i[:, 0])
                    bce = torch.mean(F.cross_entropy(la, lbls, reduction="none") - torch.log(1.0 - pa[b_r, ru].clamp(1e-7, 1 - 1e-7)))
                    kl = torch.sum(pc * (torch.log(pc.clamp(1e-7)) - torch.log(pa.clamp(1e-7))), dim=1)
                    loss = bce + float(beta_val) * torch.mean((1.0 - pc[b_r, lbls].detach()) * kl)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
        sch.step()
        model.eval()
        cc = pc_n = tot = 0
        for vi, vl in val_sub:
            vi, vl = vi.to(device).float(), vl.to(device)
            va = pgd_norm_fp32(model, vi, vl, 0.03, 5)
            with torch.no_grad():
                cc += int((model(vi).argmax(dim=1) == vl).sum().item())
                pc_n += int((model(va).argmax(dim=1) == vl).sum().item())
            tot += vi.size(0)
        sc = 0.5 * (cc / max(1, tot)) + 0.5 * (pc_n / max(1, tot))
        if sc > best_score:
            best_score = sc
            best_sd = {k: v.detach().cpu().float().clone() for k, v in model.state_dict().items()}
    assert best_sd is not None
    model.load_state_dict(best_sd, strict=True)
    return model.to(device).float().eval(), {"source_type": "retrained_fp32_frontier", "init_clean": init_info, "best_val_score": round(best_score, 4)}


# ---------------------------------------------------------------------------
# Task Execution Functions (Tiers 0 through 6)
# ---------------------------------------------------------------------------
def run_p2b_swin_hooks_and_attention(found: Dict[str, Path], test_ds: Dataset, class_names: Sequence[str], device: torch.device, n_img: int) -> Dict[str, Any]:
    ck = found.get("best_swin_tiny_intel_seed0.pth")
    if ck is None:
        return {"status": "missing_checkpoint", "expected": "best_swin_tiny_intel_seed0.pth"}
    model, meta = load_model_strict_fp32("swin_tiny", ck, class_names, device)
    hooks = {
        "stage4_norm1": model.layers[3].blocks[-1].norm1,
        "stage4_norm2": model.layers[3].blocks[-1].norm2,
        "stage4_block_out": model.layers[3].blocks[-1],
        "final_norm": model.norm,
    }
    methods = ["gradcam", "hirescam", "layercam", "vg_layercam", "eigencam", "random"]
    idx = get_stratified_indices(getattr(test_ds, "targets", []), n_img, seed=42)
    sub = DataLoader(Subset(test_ds, idx), batch_size=1, shuffle=False)

    hook_aggs: Dict[str, Dict[str, Dict[str, List[float]]]] = {hk: {m: {} for m in methods} for hk in hooks}
    hook_cancel: Dict[str, Dict[str, List[float]]] = {hk: {"c_ch": [], "c_mass": [], "rho_neg": []} for hk in hooks}
    attn_aggs: Dict[str, Dict[str, List[float]]] = {"swin_stage4_rollout": {}, "swin_stage4_chefer": {}}
    parity_diffs: List[float] = []

    for i, (x, _) in enumerate(sub):
        x = x.to(device).float()
        with torch.no_grad():
            pred = int(model(x).argmax(dim=1).item())
        for hk_name, hk_mod in hooks.items():
            act, grad = compute_act_grad_at_layer(model, hk_mod, _swin_reshape, x, pred)
            sc = sign_cancel_stats(act, grad)
            for sk, sv in sc.items():
                hook_cancel[hk_name][sk].append(sv)
            cams = cams_from_act_grad(act, grad, methods, seed=1000 + i)
            for mk, cm in cams.items():
                mm = eval_cam_multimetric(model, x, cm, pred, img_seed=i, compute_road=True)
                for k, v in mm.items():
                    hook_aggs[hk_name][mk].setdefault(k, []).append(v)
        # Swin Stage-4 global-window Attention Rollout & Chefer Grad-Attention
        c_roll, c_chef, pdiff = compute_swin_stage4_rollout_and_chefer(model, x, pred)
        parity_diffs.append(pdiff)
        for aname, acam in [("swin_stage4_rollout", c_roll), ("swin_stage4_chefer", c_chef)]:
            mm = eval_cam_multimetric(model, x, acam, pred, img_seed=i, compute_road=True)
            for k, v in mm.items():
                attn_aggs[aname].setdefault(k, []).append(v)

    del model
    return {
        "status": "ok",
        "model": "swin_tiny",
        "seed": 0,
        "num_eval_images": len(idx),
        "checkpoint_provenance": meta,
        "swin_attention_applicability_note": "Stages 1-3 use partitioned 7x7 shifted local windows with 2x2 PatchMerging; Stage 4 (layers[3].blocks[0..1], 7x7 grid, window_size=7, shift_size=0) computes full global self-attention over all 49 tokens, where native Rollout and Chefer Grad-Attention apply directly with uniform GAP query readout.",
        "fused_vs_unfused_max_logit_diff": round(float(max(parity_diffs)), 7) if parity_diffs else 0.0,
        "hooks": {
            hk: {
                "sign_cancellation": {sk: {"mean": round(float(np.mean(sv)), 4), "std": round(float(np.std(sv)), 4)} for sk, sv in hook_cancel[hk].items()},
                "methods": {mk: summarize_metric_dict(hook_aggs[hk][mk], keep_per_image=True) for mk in methods},
            }
            for hk in hooks
        },
        "stage4_attention_methods": {an: summarize_metric_dict(attn_aggs[an], keep_per_image=True) for an in attn_aggs},
    }


def run_p2e_swin_4stage_sign_cancel(found: Dict[str, Path], test_ds: Dataset, class_names: Sequence[str], device: torch.device, n_img: int) -> Dict[str, Any]:
    ck = found.get("best_swin_tiny_intel_seed0.pth")
    if ck is None:
        return {"status": "missing_checkpoint", "expected": "best_swin_tiny_intel_seed0.pth"}
    model, meta = load_model_strict_fp32("swin_tiny", ck, class_names, device)
    methods = ["gradcam", "hirescam", "layercam", "vg_layercam"]
    idx = get_stratified_indices(getattr(test_ds, "targets", []), n_img, seed=42)
    sub = DataLoader(Subset(test_ds, idx), batch_size=1, shuffle=False)

    stage_specs = []
    for st_i in range(4):
        stage_specs.append((f"stage{st_i+1}_norm1", model.layers[st_i].blocks[-1].norm1, True))
        stage_specs.append((f"stage{st_i+1}_block_out", model.layers[st_i].blocks[-1], False))

    aggs: Dict[str, Dict[str, Dict[str, List[float]]]] = {sn: {m: {} for m in methods} for sn, _, _ in stage_specs}
    canc: Dict[str, Dict[str, List[float]]] = {sn: {"c_ch": [], "c_mass": [], "rho_neg": []} for sn, _, _ in stage_specs}
    shapes: Dict[str, List[int]] = {}

    for i, (x, _) in enumerate(sub):
        x = x.to(device).float()
        with torch.no_grad():
            pred = int(model(x).argmax(dim=1).item())
        for sn, mod, do_road in stage_specs:
            act, grad = compute_act_grad_at_layer(model, mod, _swin_reshape, x, pred)
            shapes[sn] = list(act.shape)
            sc = sign_cancel_stats(act, grad)
            for sk, sv in sc.items():
                canc[sn][sk].append(sv)
            cams = cams_from_act_grad(act, grad, methods, seed=2000 + i)
            for mk, cm in cams.items():
                mm = eval_cam_multimetric(model, x, cm, pred, img_seed=i, compute_road=do_road)
                for k, v in mm.items():
                    aggs[sn][mk].setdefault(k, []).append(v)

    del model
    stages_out = {}
    for sn, _, _ in stage_specs:
        stages_out[sn] = {
            "act_shape_CHW": shapes.get(sn),
            "sign_cancellation": {sk: {"mean": round(float(np.mean(sv)), 4), "std": round(float(np.std(sv)), 4)} for sk, sv in canc[sn].items()},
            "methods": {mk: summarize_metric_dict(aggs[sn][mk], keep_per_image=False) for mk in methods},
        }
    return {
        "status": "ok",
        "model": "swin_tiny",
        "seed": 0,
        "num_eval_images": len(idx),
        "checkpoint_provenance": meta,
        "formal_metric_definitions": {
            "C_ch": "(1/C) * sum_k (1 - |sum_{i,j} g_{k,i,j}| / (sum_{i,j} |g_{k,i,j}| + eps))",
            "C_mass": "1 - (sum_k |sum_{i,j} g_{k,i,j}|) / (sum_k sum_{i,j} |g_{k,i,j}| + eps)",
            "rho_neg": "sum max(-A, 0) / (sum |A| + eps)",
        },
        "stages": stages_out,
    }


def run_p2c_postdef_probes(
    model_name: str,
    defense: str,
    seed: int,
    found: Dict[str, Path],
    test_ds: Dataset,
    class_names: Sequence[str],
    device: torch.device,
    n_img: int,
) -> Dict[str, Any]:
    """Post-defense multi-probe faithfulness (VG-LayerCAM, Grad-CAM, HiResCAM) + PGD-10 CAM drift."""
    cand_map = {
        "pgd_at": [f"best_{model_name}_sac_beta0p0_intel_seed{seed}_fp32.pth", f"best_{model_name}_sac_beta0p0_intel_seed{seed}.pth"],
        "sac_b0p2": [f"best_{model_name}_sac_beta0p2_intel_seed{seed}_fp32.pth", f"best_{model_name}_sac_beta0p2_intel_seed{seed}.pth"],
        "trades": [f"best_{model_name}_trades_intel_seed{seed}.pth"],
        "mart": [f"best_{model_name}_mart_intel_seed{seed}.pth"],
    }
    ck = None
    for nm in cand_map[defense]:
        if nm in found:
            ck = found[nm]
            break
    if ck is None:
        return {"status": "missing_checkpoint", "expected": cand_map[defense]}

    model, meta = load_model_strict_fp32(model_name, ck, class_names, device)
    idx = get_stratified_indices(getattr(test_ds, "targets", []), n_img, seed=42 + seed)
    sub = DataLoader(Subset(test_ds, idx), batch_size=1, shuffle=False)

    # Probe list: primary hook on both models + fairer final_norm hook on Swin-Tiny
    hook_specs: List[Tuple[str, nn.Module, Optional[Callable], List[str]]] = []
    t_layer, r_tf = get_target_layer(model, model_name)
    hook_specs.append(("primary", t_layer, r_tf, ["vg_layercam", "gradcam", "hirescam"]))
    if model_name == "swin_tiny":
        hook_specs.append(("final_norm", model.norm, _swin_reshape, ["vg_layercam", "gradcam", "hirescam"]))

    faith_agg: Dict[str, Dict[str, List[float]]] = {}
    drift_agg: Dict[str, Dict[str, List[float]]] = {}
    c_clean = c_pgd = 0

    set_seed(seed + 777)
    for i, (x, y) in enumerate(sub):
        x, y = x.to(device).float(), y.to(device)
        tc = int(y[0].item())
        adv = pgd_norm_fp32(model, x, y, 0.03, 10)
        with torch.no_grad():
            pc = int(model(x).argmax(dim=1).item())
            pa = int(model(adv).argmax(dim=1).item())
        c_clean += int(pc == tc)
        c_pgd += int(pa == tc)

        for htag, hmod, hrtf, mlist in hook_specs:
            ac_t, gc_t = compute_act_grad_at_layer(model, hmod, hrtf, x, tc)
            aa_t, ga_t = compute_act_grad_at_layer(model, hmod, hrtf, adv, tc)
            cams_c_t = cams_from_act_grad(ac_t, gc_t, mlist, seed=i)
            cams_a_t = cams_from_act_grad(aa_t, ga_t, mlist, seed=i)
            if pc == tc:
                cams_p = cams_c_t
            else:
                ac_p, gc_p = compute_act_grad_at_layer(model, hmod, hrtf, x, pc)
                cams_p = cams_from_act_grad(ac_p, gc_p, mlist, seed=i)

            for mk in mlist:
                pkey = mk if htag == "primary" else f"{mk}_{htag}"
                # Faithfulness
                mm = eval_cam_multimetric(model, x, cams_p[mk], pc, img_seed=i, compute_road=True)
                for k, v in mm.items():
                    faith_agg.setdefault(pkey, {}).setdefault(k, []).append(v)
                # Adversarial CAM drift
                v1 = cams_c_t[mk].reshape(-1).astype(np.float64)
                v2 = cams_a_t[mk].reshape(-1).astype(np.float64)
                n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
                cos_v = float(np.dot(v1, v2) / (n1 * n2)) if (n1 > 1e-7 and n2 > 1e-7) else 0.0
                if np.std(v1) > 1e-7 and np.std(v2) > 1e-7:
                    rr = spearmanr(v1, v2)
                    rho_v = float(rr.statistic if hasattr(rr, "statistic") else rr[0])
                    if math.isnan(rho_v):
                        rho_v = 0.0
                else:
                    rho_v = 0.0
                k20 = max(1, int(round(0.20 * v1.size)))
                t1, t2 = np.zeros(v1.size, bool), np.zeros(v2.size, bool)
                t1[np.argsort(-v1)[:k20]] = True
                t2[np.argsort(-v2)[:k20]] = True
                iou_v = float(np.logical_and(t1, t2).sum() / max(1, np.logical_or(t1, t2).sum()))
                l1_v = float(np.mean(np.abs(v1 - v2)))
                for dk, dv in [("cosine_sim", cos_v), ("spearman_rho", rho_v), ("top20_iou", iou_v), ("l1_drift", l1_v)]:
                    drift_agg.setdefault(pkey, {}).setdefault(dk, []).append(dv)

    del model
    return {
        "status": "ok",
        "model": model_name,
        "defense": defense,
        "seed": seed,
        "num_eval_images": len(idx),
        "subset_seed": 42 + seed,
        "checkpoint_provenance": meta,
        "clean_accuracy_sub": round(c_clean / len(idx), 4),
        "pgd10_003_accuracy_sub": round(c_pgd / len(idx), 4),
        "faithfulness_by_probe": {pk: summarize_metric_dict(faith_agg[pk], keep_per_image=True) for pk in faith_agg},
        "drift_by_probe": {pk: summarize_metric_dict(drift_agg[pk], keep_per_image=True) for pk in drift_agg},
    }


def run_p2a_multimetric_xai(
    model_name: str,
    seed: int,
    include_ablation: bool,
    found: Dict[str, Path],
    test_ds: Dataset,
    class_names: Sequence[str],
    device: torch.device,
    n_img: int,
) -> Dict[str, Any]:
    """Undefended multi-metric attribution (Prob-Blur, Logit-Blur, Prob-Mean, Logit-Mean, ROAD) across 6 configs."""
    ck = None
    if model_name != "clip_zeroshot":
        ck_nm = f"best_{model_name}_intel_seed{seed}.pth"
        if ck_nm not in found:
            return {"status": "missing_checkpoint", "expected": ck_nm}
        ck = found[ck_nm]

    model, meta = load_model_strict_fp32(model_name, ck, class_names, device)
    t_layer, r_tf = get_target_layer(model, model_name)
    fast_methods = ["vg_layercam", "gradcam", "hirescam", "layercam", "eigencam", "random"]
    all_methods = fast_methods + (["ablationcam"] if include_ablation else [])
    idx = get_stratified_indices(getattr(test_ds, "targets", []), n_img, seed=42)
    sub = DataLoader(Subset(test_ds, idx), batch_size=1, shuffle=False)

    aggs: Dict[str, Dict[str, List[float]]] = {m: {} for m in all_methods}
    for i, (x, _) in enumerate(sub):
        x = x.to(device).float()
        with torch.no_grad():
            pred = int(model(x).argmax(dim=1).item())
        act, grad = compute_act_grad_at_layer(model, t_layer, r_tf, x, pred)
        cams = cams_from_act_grad(act, grad, fast_methods, seed=3000 + seed * 500 + i)
        if include_ablation:
            cams["ablationcam"] = pure_pytorch_ablation_cam_fp32(model, model_name, x, pred, act, batch_ch=64)
        for mk, cm in cams.items():
            mm = eval_cam_multimetric(model, x, cm, pred, img_seed=i, compute_road=True)
            for k, v in mm.items():
                aggs[mk].setdefault(k, []).append(v)

    del model
    return {
        "status": "ok",
        "model": model_name,
        "seed": seed,
        "num_eval_images": len(idx),
        "include_ablationcam": include_ablation,
        "checkpoint_provenance": meta,
        "methods": {mk: summarize_metric_dict(aggs[mk], keep_per_image=True) for mk in all_methods},
    }


def run_p2g_nwpu_clip_recheck(nwpu_root: Optional[Path], device: torch.device, dry_run: bool) -> Dict[str, Any]:
    """NWPU-RESISC45 CLIP aerial prompt templates + strictly validation-selected 3-seed linear-probe sweep."""
    if nwpu_root is None:
        return {"status": "dataset_not_attached"}

    import open_clip  # type: ignore

    ev_tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    base_ds = datasets.ImageFolder(root=str(nwpu_root), transform=ev_tf)
    class_names = base_ds.classes
    targets = np.asarray(base_ds.targets, dtype=np.int64)

    # 1. Load OpenAI CLIP ViT-B/16 visual encoder & text encoder once in FP32
    clip_m, _, _ = open_clip.create_model_and_transforms("ViT-B-16", pretrained="openai")
    tok = open_clip.get_tokenizer("ViT-B-16")
    clip_m = clip_m.to(device).float().eval()
    logit_scale = float(clip_m.logit_scale.exp().detach().cpu().item())

    def _encode_prompts(tpls: Sequence[str]) -> np.ndarray:
        tws = []
        with torch.no_grad():
            for cn in class_names:
                cl = cn.strip("/").split("/")[-1].replace("_", " ")
                t = tok([tpl.format(cl) for tpl in tpls]).to(device)
                emb = F.normalize(clip_m.encode_text(t).float(), dim=-1)
                tws.append(F.normalize(emb.mean(dim=0), dim=-1))
        return torch.stack(tws, dim=1).cpu().numpy()  # (512, 45)

    text_sets = {
        "generic_5prompts": _encode_prompts(GENERIC_PROMPTS),
        "satellite_single_prompt": _encode_prompts(AERIAL_SINGLE_PROMPT),
        "aerial_7prompts": _encode_prompts(AERIAL_ENSEMBLE_PROMPTS),
    }

    # 2. Extract frozen visual features once for all 31,500 images (strict FP32)
    im_m = torch.tensor(IMAGENET_MEAN, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    im_s = torch.tensor(IMAGENET_STD, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    cl_m = torch.tensor(CLIP_MEAN, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    cl_s = torch.tensor(CLIP_STD, dtype=torch.float32, device=device).view(1, 3, 1, 1)

    if dry_run:
        sub_idx = get_stratified_indices(targets, 450, seed=42)
        loader = DataLoader(Subset(base_ds, sub_idx), batch_size=64, shuffle=False, num_workers=2)
        targets = targets[sub_idx]
    else:
        loader = DataLoader(base_ds, batch_size=128, shuffle=False, num_workers=2, pin_memory=(device.type == "cuda"))

    feats_list = []
    with torch.no_grad():
        for imgs, _ in loader:
            imgs = imgs.to(device).float()
            rgb = torch.clamp(imgs * im_s + im_m, 0.0, 1.0)
            xc = (rgb - cl_m) / cl_s
            with torch.amp.autocast(device_type=device.type, enabled=False):
                f = F.normalize(clip_m.visual(xc).float(), dim=-1)
            feats_list.append(f.cpu().numpy())
    all_feats = np.concatenate(feats_list, axis=0).astype(np.float32)  # (N, 512)
    del clip_m
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Exact Job-5 deterministic 20% test split (seed=42)
    _, _, te_idx_0 = stratified_split_3way(targets, seed=0)
    x_te = all_feats[te_idx_0]
    y_te = targets[te_idx_0]

    # 3. Zero-Shot evaluation on held-out test set for all 3 prompt sets
    zs_results = {}
    for pname, tw in text_sets.items():
        logits = logit_scale * (x_te @ tw)
        preds = logits.argmax(axis=1)
        zs_results[pname] = {
            "num_test_images": int(len(y_te)),
            "clean_acc": round(float(accuracy_score(y_te, preds)), 4),
            "macro_f1": round(float(f1_score(y_te, preds, average="macro", zero_division=0)), 4),
        }

    # 4. Strictly validation-selected 3-seed Linear Probe sweep (ZERO test peeking!)
    lp_per_seed = []
    seed0_best_head_sd = None
    for s in (0, 1, 2):
        tr_i, va_i, te_i = stratified_split_3way(targets, seed=s)
        xtr, ytr = all_feats[tr_i], targets[tr_i]
        xva, yva = all_feats[va_i], targets[va_i]
        xte, yte = all_feats[te_i], targets[te_i]

        # A. Convex L2 LogisticRegression swept strictly on val
        best_lr_val, best_c, best_lr_clf = -1.0, 1.0, None
        c_grid = [1.0, 10.0] if dry_run else [0.1, 1.0, 10.0, 50.0, 100.0]
        lr_val_curve = {}
        for c_val in c_grid:
            clf = LogisticRegression(C=c_val, max_iter=500, random_state=s)
            clf.fit(xtr, ytr)
            va_acc = float(accuracy_score(yva, clf.predict(xva)))
            lr_val_curve[str(c_val)] = round(va_acc, 4)
            if va_acc > best_lr_val:
                best_lr_val, best_c, best_lr_clf = va_acc, c_val, clf
        te_preds_lr = best_lr_clf.predict(xte)

        # B. PyTorch AdamW Linear Probe swept strictly on val
        xtr_t = torch.from_numpy(xtr).to(device)
        ytr_t = torch.from_numpy(ytr).long().to(device)
        xva_t = torch.from_numpy(xva).to(device)
        yva_t = torch.from_numpy(yva).long().to(device)
        xte_t = torch.from_numpy(xte).to(device)

        best_pt_val = -1.0
        best_pt_cfg: Dict[str, Any] = {}
        best_pt_sd = None
        grid = [("aerial_zs", 1e-2, 0.0)] if dry_run else [
            (imode, lr_v, wd_v)
            for imode in ("aerial_zs", "xavier")
            for lr_v in (1e-3, 1e-2, 5e-2, 1e-1)
            for wd_v in (0.0, 1e-4)
        ]
        epochs_lp = 10 if dry_run else 50
        val_sweep_log = []
        for imode, lr_v, wd_v in grid:
            set_seed(s)
            head = nn.Linear(all_feats.shape[1], len(class_names)).to(device).float()
            if imode == "aerial_zs":
                with torch.no_grad():
                    head.weight.copy_(torch.from_numpy(text_sets["aerial_7prompts"].T * logit_scale).to(device))
                    head.bias.zero_()
            opt = torch.optim.AdamW(head.parameters(), lr=lr_v, weight_decay=wd_v)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs_lp)
            ce = nn.CrossEntropyLoss(label_smoothing=0.05)
            perm_rng = torch.Generator(device=device).manual_seed(s)
            cfg_best_va, cfg_best_ep, cfg_best_sd = -1.0, 0, None
            for ep in range(1, epochs_lp + 1):
                head.train()
                perm = torch.randperm(len(xtr_t), generator=perm_rng, device=device)
                for st in range(0, len(xtr_t), 256):
                    bi = perm[st : st + 256]
                    opt.zero_grad(set_to_none=True)
                    loss = ce(head(xtr_t[bi]), ytr_t[bi])
                    loss.backward()
                    opt.step()
                sch.step()
                head.eval()
                with torch.no_grad():
                    va_acc = float((head(xva_t).argmax(dim=1) == yva_t).float().mean().item())
                if va_acc > cfg_best_va:
                    cfg_best_va, cfg_best_ep = va_acc, ep
                    cfg_best_sd = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
            val_sweep_log.append({"init": imode, "lr": lr_v, "wd": wd_v, "best_val_acc": round(cfg_best_va, 4), "best_epoch": cfg_best_ep})
            if cfg_best_va > best_pt_val:
                best_pt_val = cfg_best_va
                best_pt_cfg = {"init": imode, "lr": lr_v, "wd": wd_v, "best_epoch": cfg_best_ep, "val_acc": round(cfg_best_va, 4)}
                best_pt_sd = cfg_best_sd

        head_eval = nn.Linear(all_feats.shape[1], len(class_names)).to(device).float()
        head_eval.load_state_dict(best_pt_sd, strict=True)
        head_eval.eval()
        with torch.no_grad():
            te_preds_pt = head_eval(xte_t).argmax(dim=1).cpu().numpy()
        if s == 0:
            seed0_best_head_sd = best_pt_sd

        lp_per_seed.append({
            "seed": s,
            "n_train": len(tr_i),
            "n_val": len(va_i),
            "n_test": len(te_i),
            "logreg_val_selected": {
                "best_C": best_c,
                "val_acc": round(best_lr_val, 4),
                "val_curve": lr_val_curve,
                "test_clean_acc": round(float(accuracy_score(yte, te_preds_lr)), 4),
                "test_macro_f1": round(float(f1_score(yte, te_preds_lr, average="macro", zero_division=0)), 4),
            },
            "pytorch_val_selected": {
                "selected_config": best_pt_cfg,
                "test_clean_acc": round(float(accuracy_score(yte, te_preds_pt)), 4),
                "test_macro_f1": round(float(f1_score(yte, te_preds_pt, average="macro", zero_division=0)), 4),
                "val_sweep_top5": sorted(val_sweep_log, key=lambda r: -r["best_val_acc"])[:5],
            },
        })

    # 5. Seed-0 PGD-10 (eps=0.03, N=500) on val-selected best PyTorch CLIP-Linear probe
    pgd_res = None
    if seed0_best_head_sd is not None and not dry_run:
        clip_probe = CLIPSceneClassifier(class_names, mode="linear", prompt_templates=AERIAL_ENSEMBLE_PROMPTS).to(device).float()
        clip_probe.head.load_state_dict(seed0_best_head_sd, strict=True)
        clip_probe.eval()
        te_ds = Subset(base_ds, te_idx_0)
        te_targets = [int(targets[i]) for i in te_idx_0]
        p_idx = get_stratified_indices(te_targets, 500, seed=42)
        p_loader = DataLoader(Subset(te_ds, p_idx), batch_size=64, shuffle=False, num_workers=2)
        pc_c = pc_p = pt_n = 0
        for imgs, lbls in p_loader:
            imgs, lbls = imgs.to(device).float(), lbls.to(device)
            with torch.no_grad():
                pc_c += int((clip_probe(imgs).argmax(dim=1) == lbls).sum().item())
            adv = pgd_norm_fp32(clip_probe, imgs, lbls, 0.03, 10)
            with torch.no_grad():
                pc_p += int((clip_probe(adv).argmax(dim=1) == lbls).sum().item())
            pt_n += imgs.size(0)
        pgd_res = {"num_eval_images": pt_n, "clean_acc_sub": round(pc_c / pt_n, 4), "pgd10_003": round(pc_p / pt_n, 4)}
        del clip_probe

    pt_accs = [r["pytorch_val_selected"]["test_clean_acc"] for r in lp_per_seed]
    lr_accs = [r["logreg_val_selected"]["test_clean_acc"] for r in lp_per_seed]
    return {
        "status": "ok",
        "dataset": "nwpu_resisc45",
        "validation_protocol": "Strict 68/12/20 stratified split (deterministic 20% test holdout seed=42); all hyperparameters (init, lr, wd, C, best epoch) selected strictly on the 12% validation split with zero test peeking.",
        "zeroshot_prompt_comparison": zs_results,
        "linear_probe_3seed_summary": {
            "pytorch_val_selected_test_acc": {"mean": round(float(np.mean(pt_accs)), 4), "std": round(float(np.std(pt_accs)), 4)},
            "logreg_val_selected_test_acc": {"mean": round(float(np.mean(lr_accs)), 4), "std": round(float(np.std(lr_accs)), 4)},
        },
        "linear_probe_per_seed": lp_per_seed,
        "seed0_best_pytorch_probe_pgd10": pgd_res,
    }


# ---------------------------------------------------------------------------
# Dynamic Dual-GPU Worker Loop
# ---------------------------------------------------------------------------
def worker_loop(
    gpu_id: int,
    task_q: mp.Queue,
    found: Dict[str, Path],
    train_dir: Path,
    test_dir: Path,
    nwpu_root: Optional[Path],
    res_dir: Path,
    budget_sec: float,
    job_t0: float,
    dry_run: bool,
) -> None:
    device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
    ev_tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    tf_01 = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor()])
    tr_tf = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.75, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.15, 0.15, 0.15),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    base_tr = datasets.ImageFolder(root=str(train_dir))
    test_ds = datasets.ImageFolder(root=str(test_dir), transform=ev_tf)
    test_ds_01 = datasets.ImageFolder(root=str(test_dir), transform=tf_01)
    class_names = test_ds.classes

    while True:
        task = task_q.get()
        if task is None:
            break

        uid = task["unit_id"]
        out_p = res_dir / f"{uid}.json"
        if out_p.is_file():
            print(f"[GPU{gpu_id}] SKIP {uid} (already exists)")
            continue
        if (time.perf_counter() - job_t0) > budget_sec:
            print(f"[GPU{gpu_id}] TIME GUARD reached ({(time.perf_counter()-job_t0)/60:.1f}m > {budget_sec/60:.0f}m) before {uid}")
            break

        t0 = time.perf_counter()
        kind = task["kind"]
        print(f"\n[GPU{gpu_id}] >>> START [Tier {task['tier']}] {uid} ({kind}) <<<")
        try:
            if kind == "p2b_swin_hooks":
                res = run_p2b_swin_hooks_and_attention(found, test_ds, class_names, device, n_img=task["n_img"])
            elif kind == "p2e_swin_4stage":
                res = run_p2e_swin_4stage_sign_cancel(found, test_ds, class_names, device, n_img=task["n_img"])
            elif kind == "p2c_postdef":
                res = run_p2c_postdef_probes(task["model"], task["defense"], task["seed"], found, test_ds, class_names, device, n_img=task["n_img"])
            elif kind == "p2a_xai":
                res = run_p2a_multimetric_xai(task["model"], task["seed"], task["include_ablation"], found, test_ds, class_names, device, n_img=task["n_img"])
            elif kind == "p2g_nwpu_clip":
                res = run_p2g_nwpu_clip_recheck(nwpu_root, device, dry_run=dry_run)
            elif kind == "frontier_apgd100_saved":
                ck_nm = f"best_{task['model']}_{task['defense']}_intel_seed{task['seed']}.pth"
                if ck_nm not in found:
                    res = {"status": "missing_checkpoint", "expected": ck_nm}
                else:
                    m, meta = load_model_strict_fp32(task["model"], found[ck_nm], class_names, device)
                    aa = eval_frontier_apgd100(m, task["model"], test_ds_01, device, seed=task["seed"], n_img=task["n_img"], dry_run=dry_run)
                    del m
                    res = {"status": "ok", "model": task["model"], "defense": task["defense"], "beta": task["beta"], "seed": task["seed"], "checkpoint_provenance": meta, **aa}
            elif kind == "frontier_apgd100_train":
                ck_cl = f"best_{task['model']}_intel_seed{task['seed']}.pth"
                if ck_cl not in found:
                    res = {"status": "missing_checkpoint", "expected": ck_cl}
                else:
                    tr_i, va_i = stratified_split(base_tr.targets, 0.15, seed=task["seed"])
                    m, meta = train_trades_mart_fp32(
                        task["model"], task["defense"], task["beta"], task["seed"], found[ck_cl],
                        TransformSubset(base_tr, tr_i, tr_tf, base_tr.targets),
                        TransformSubset(base_tr, va_i, ev_tf, base_tr.targets),
                        class_names, device, dry_run=dry_run,
                    )
                    aa = eval_frontier_apgd100(m, task["model"], test_ds_01, device, seed=task["seed"], n_img=task["n_img"], dry_run=dry_run)
                    # Multi-probe faithfulness on the exact same frontier model (N=200)
                    n_f = 12 if dry_run else 200
                    f_idx = get_stratified_indices(test_ds.targets, n_f, seed=42)
                    t_l, r_t = get_target_layer(m, task["model"])
                    probes = [("primary", t_l, r_t)] + ([("final_norm", m.norm, _swin_reshape)] if task["model"] == "swin_tiny" else [])
                    f_agg: Dict[str, Dict[str, List[float]]] = {}
                    for ii, (xx, _) in enumerate(DataLoader(Subset(test_ds, f_idx), batch_size=1, shuffle=False)):
                        xx = xx.to(device).float()
                        with torch.no_grad():
                            pc = int(m(xx).argmax(dim=1).item())
                        for htag, hmod, hrtf in probes:
                            a_np, g_np = compute_act_grad_at_layer(m, hmod, hrtf, xx, pc)
                            cms = cams_from_act_grad(a_np, g_np, ["vg_layercam", "gradcam", "hirescam"], seed=ii)
                            for mk, cm in cms.items():
                                pk = mk if htag == "primary" else f"{mk}_{htag}"
                                mm = eval_cam_multimetric(m, xx, cm, pc, img_seed=ii, compute_road=True)
                                for k, v in mm.items():
                                    f_agg.setdefault(pk, {}).setdefault(k, []).append(v)
                    del m
                    res = {
                        "status": "ok",
                        "model": task["model"],
                        "defense": task["defense"],
                        "beta": task["beta"],
                        "seed": task["seed"],
                        "checkpoint_provenance": meta,
                        **aa,
                        "faithfulness_by_probe": {pk: summarize_metric_dict(f_agg[pk], keep_per_image=False) for pk in f_agg},
                    }
            else:
                raise ValueError(f"Unknown kind: {kind}")

            res["unit_id"] = uid
            res["elapsed_seconds"] = round(time.perf_counter() - t0, 2)
            out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
            print(f"[GPU{gpu_id}] DONE {uid} | status={res.get('status')} | {res['elapsed_seconds']/60:.1f}m")
        except Exception as e:
            import traceback

            traceback.print_exc()
            out_p.write_text(json.dumps({"unit_id": uid, "status": "error", "error": str(e)}, indent=2), encoding="utf-8")
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


def main() -> None:
    p = argparse.ArgumentParser(description="Revision-2 Priority 2: Eval-Only Reanalysis + Frontier APGD-100")
    p.add_argument("--data_dir", type=str, default=None)
    p.add_argument("--nwpu_dir", type=str, default=None)
    p.add_argument("--out_root", type=str, default=None)
    p.add_argument("--budget_minutes", type=float, default=420.0)
    p.add_argument("--dry_run", action="store_true")
    args = p.parse_args()

    job_t0 = time.perf_counter()
    env_meta = print_system_header(args.budget_minutes)
    root, res_dir, ckpt_dir = get_dirs(args.out_root)
    found, dups = discover_files(res_dir, ckpt_dir)
    train_dir, test_dir = find_intel_dirs(args.data_dir)
    nwpu_root = discover_nwpu_dir(args.nwpu_dir)

    n_swin = 12 if args.dry_run else 200
    n_p2c = 12 if args.dry_run else 200
    n_p2a = 12 if args.dry_run else 150
    n_aa = 16 if args.dry_run else 500

    tasks: List[Dict[str, Any]] = []

    # Tier 0: P2(b) Swin fairer hooks + Stage-4 Rollout/Chefer & P2(e) 4-stage sign-cancellation
    tasks.append({"tier": 0, "kind": "p2b_swin_hooks", "unit_id": "rev2_p2b_swin_hooks_and_attention_seed0", "n_img": n_swin})
    tasks.append({"tier": 0, "kind": "p2e_swin_4stage", "unit_id": "rev2_p2e_swin_4stage_sign_cancel_seed0", "n_img": n_swin})

    # Tier 1a: P2(c) Seed 0 across all 8 ConvNeXt/Swin defended cells (P1 FP32 PGD-AT/SAC + Wave-1 TRADES/MART)
    for m in ("convnext_tiny", "swin_tiny"):
        for df in ("pgd_at", "sac_b0p2", "trades", "mart"):
            tasks.append({"tier": 1, "kind": "p2c_postdef", "unit_id": f"rev2_p2c_postdef_probes_{m}_{df}_seed0", "model": m, "defense": df, "seed": 0, "n_img": n_p2c})

    # Tier 2: P2(a) Seed 0 multi-metric XAI (Prob/Logit/Mean/ROAD) across all 6 Intel configs incl. Ablation-CAM
    for m in ("clip_linear", "clip_zeroshot", "resnet50", "swin_tiny", "convnext_tiny", "efficientnet_b0"):
        tasks.append({"tier": 2, "kind": "p2a_xai", "unit_id": f"rev2_p2a_multimetric_xai_{m}_seed0", "model": m, "seed": 0, "include_ablation": True, "n_img": n_p2a})

    # Tier 3: P2(g) NWPU-RESISC45 CLIP aerial prompt + strictly val-selected 3-seed Linear Probe
    tasks.append({"tier": 3, "kind": "p2g_nwpu_clip", "unit_id": "rev2_p2g_nwpu_clip_recheck"})

    # Tier 1b: P2(c) Seeds 1 & 2 on all remaining 8 native-FP32 P1 checkpoints + 8 Wave-1 TRADES/MART (complete 3-seed unified Table 7/10!)
    for s in (1, 2):
        for m in ("convnext_tiny", "swin_tiny"):
            for df in ("pgd_at", "sac_b0p2", "trades", "mart"):
                tasks.append({"tier": 4, "kind": "p2c_postdef", "unit_id": f"rev2_p2c_postdef_probes_{m}_{df}_seed{s}", "model": m, "defense": df, "seed": s, "n_img": n_p2c})

    # Tier 4b: P2(a) Seeds 1 & 2 multi-metric XAI (6 fast methods) across all 5 trained Intel configs
    for s in (1, 2):
        for m in ("swin_tiny", "convnext_tiny", "resnet50", "efficientnet_b0", "clip_linear"):
            tasks.append({"tier": 5, "kind": "p2a_xai", "unit_id": f"rev2_p2a_multimetric_xai_{m}_seed{s}", "model": m, "seed": s, "include_ablation": False, "n_img": n_p2a})

    # Tier 5: Frontier 100-step Official APGD-CE on existing Wave-1 TRADES (b=6) & MART (b=5) across Seeds 0,1,2 (ZERO retraining)
    for s in (0, 1, 2):
        for m in ("convnext_tiny", "swin_tiny"):
            for df, bv in (("trades", 6.0), ("mart", 5.0)):
                tasks.append({"tier": 6, "kind": "frontier_apgd100_saved", "unit_id": f"rev2_p2_frontier_apgd100_{m}_{df}_b{str(bv).replace('.','p')}_seed{s}", "model": m, "defense": df, "beta": bv, "seed": s, "n_img": n_aa})

    # Tier 6: Matched lower-beta Frontier Seed 0 (TRADES b=1,2 & MART b=2 on ConvNeXt & Swin) + 100-step Official APGD-CE + multi-probe ROAD
    for m in ("convnext_tiny", "swin_tiny"):
        for df, bv in (("trades", 1.0), ("trades", 2.0), ("mart", 2.0)):
            tasks.append({"tier": 7, "kind": "frontier_apgd100_train", "unit_id": f"rev2_p2_frontier_apgd100_{m}_{df}_b{str(bv).replace('.','p')}_seed0", "model": m, "defense": df, "beta": bv, "seed": 0, "n_img": n_aa})

    pending = [t for t in tasks if not (res_dir / f"{t['unit_id']}.json").is_file()]
    n_gpus = min(2, torch.cuda.device_count()) if torch.cuda.is_available() else 0
    print(f"[PLAN] Total queued tasks: {len(tasks)} | Pending: {len(pending)} | GPUs: {n_gpus} (dynamic work-stealing)")
    print(f"[ESTIMATE] Est. total wall time on 2x T4: ~4.5-5.5 h (Tiers 0-3 core evals finish in ~2.2 h; time-box guard {args.budget_minutes/60:.1f} h)")

    budget_sec = args.budget_minutes * 60.0

    # Pre-warm OpenAI CLIP ViT-B/16 weights once in the main process to prevent dual-GPU download races
    if any(t["kind"] in ("p2a_xai", "p2g_nwpu_clip") for t in pending):
        try:
            import open_clip  # type: ignore
            print("[PREWARM] Caching OpenAI CLIP ViT-B/16 weights once before spawning GPU workers...")
            _cm, _, _ = open_clip.create_model_and_transforms("ViT-B-16", pretrained="openai")
            del _cm
            gc.collect()
        except Exception as _e:
            print(f"[PREWARM][WARN] Could not pre-warm CLIP cache: {_e}")

    if n_gpus == 2 and len(pending) > 1:
        ctx = mp.get_context("spawn")
        q = ctx.Queue()
        for t in pending:
            q.put(t)
        q.put(None)
        q.put(None)
        p0 = ctx.Process(target=worker_loop, args=(0, q, found, train_dir, test_dir, nwpu_root, res_dir, budget_sec, job_t0, args.dry_run))
        p1 = ctx.Process(target=worker_loop, args=(1, q, found, train_dir, test_dir, nwpu_root, res_dir, budget_sec, job_t0, args.dry_run))
        p0.start()
        p1.start()
        p0.join()
        p1.join()
        q.close()
        q.cancel_join_thread()
    else:
        q = pyqueue.Queue()
        for t in pending:
            q.put(t)
        q.put(None)
        worker_loop(0, q, found, train_dir, test_dir, nwpu_root, res_dir, budget_sec, job_t0, args.dry_run)

    done = sorted(f.name for f in res_dir.glob("rev2_p2*.json"))
    status_counts = Counter()
    for fn in done:
        if fn == "rev2_p2_manifest.json":
            continue
        try:
            status_counts[json.loads((res_dir / fn).read_text(encoding="utf-8")).get("status", "unknown")] += 1
        except Exception:
            status_counts["parse_error"] += 1

    wall_min = round((time.perf_counter() - job_t0) / 60.0, 2)
    manifest = {
        "job_id": JOB_ID,
        "environment": env_meta,
        "total_wall_minutes": wall_min,
        "total_planned_units": len(tasks),
        "completed_files": len(done),
        "status_counts": dict(status_counts),
        "duplicate_checkpoints_resolved": dups,
        "files": done,
    }
    (res_dir / "rev2_p2_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    zip_out = shutil.make_archive(str(root / "rev2_p2_results"), "zip", str(res_dir))
    print(f"\n[COMPLETE] {JOB_ID} finished in {wall_min:.1f} min -> {zip_out}")
    print(f"           Status breakdown: {dict(status_counts)} ({len(done)} files)")


if __name__ == "__main__":
    main()
