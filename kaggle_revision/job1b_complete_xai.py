#!/usr/bin/env python3
"""
Revision-1 — KAGGLE JOB 1B: Complete Remaining Job 1 XAI Units (~35–45 min on 2x T4)
====================================================================================
Completes the 13 units from Job 1 that were skipped/errored due to pytorch_grad_cam's
reshape/memory bugs on ResNet-50, Swin-Tiny, and CLIP:
  1. Remaining 8 multi-seed XAI units (N=300/seed, matching Job 1 exactly):
       - resnet50 (seeds 0, 2), convnext_tiny (seeds 0, 2), clip_linear (seeds 0, 2)
       - swin_tiny (seed 1), efficientnet_b0 (seed 1)
       (Note: clip_zeroshot has no training seed; S0 == S2 == +0.1085 already verified!)
  2. Remaining 5 extra XAI baseline units (N=200/model, strict FP32):
       - resnet50, convnext_tiny, swin_tiny, clip_linear, clip_zeroshot
       - Pure-PyTorch batched Ablation-CAM (works uniformly on 4D-BCHW, 4D-BHWC, 3D-LBC; zero OOM!)
       - Pure-PyTorch Eigen-CAM (SVD on activations)
       - Pure-PyTorch FullGrad (input*grad + all Conv2d/Linear bias*grad; CNNs only, explicit note for ViTs)
       - CLIP ViT-B/16 true Attention Rollout & Chefer-style grad-weighted attention proxy
         (with explicit non-applicability notes for CNNs and shifted-window Swin-Tiny).

Inputs to Attach (same 4 notebooks as Job 1 + Intel):
  - `notebook12b3779eb4`, `notebook04eeb49274` (S1 clean checkpoints)
  - `puneet6060/intel-image-classification` (or Internet ON)
Outputs to Download:
  - `/kaggle/working/rev1_job1b_results.zip`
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
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

import timm

JOB_ID = "rev1_job1b_complete_xai"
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


def get_stratified_indices(targets: Sequence[int], n_samples: int, seed: int = 42) -> List[int]:
    rng = np.random.default_rng(seed)
    arr = np.asarray(targets)
    classes = np.unique(arr)
    per_cls = max(1, n_samples // len(classes))
    out: List[int] = []
    for c in classes:
        idx = np.where(arr == c)[0]
        out.extend(rng.choice(idx, size=min(per_cls, len(idx)), replace=False).tolist())
    if len(out) < n_samples:
        rem = list(set(range(len(arr))) - set(out))
        if rem:
            out.extend(rng.choice(rem, size=min(n_samples - len(out), len(rem)), replace=False).tolist())
    rng.shuffle(out)
    return out[:n_samples]


class CLIPSceneClassifier(nn.Module):
    def __init__(self, class_names: Sequence[str], mode: str = "zeroshot"):
        super().__init__()
        import open_clip  # type: ignore
        clip_model, _, _ = open_clip.create_model_and_transforms("ViT-B-16", pretrained="openai")
        tokenizer = open_clip.get_tokenizer("ViT-B-16")
        self.visual = clip_model.visual
        self.mode = mode
        with torch.no_grad():
            text_feats = []
            for cname in class_names:
                clean_name = cname.replace("_", " ")
                prompts = [t.format(clean_name) for t in PROMPT_TEMPLATES]
                toks = tokenizer(prompts)
                emb = F.normalize(clip_model.encode_text(toks).float(), dim=-1)
                text_feats.append(F.normalize(emb.mean(dim=0), dim=-1))
            text_w = torch.stack(text_feats, dim=0)
            scale = float(clip_model.logit_scale.exp().item())
        self.register_buffer("in_mean", torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("in_std", torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("clip_mean", torch.tensor(CLIP_MEAN, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("clip_std", torch.tensor(CLIP_STD, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("text_weights", text_w)
        self.register_buffer("logit_scale", torch.tensor(scale, dtype=torch.float32))
        if mode == "linear":
            self.head = nn.Linear(text_w.shape[1], len(class_names))
            with torch.no_grad():
                self.head.weight.copy_(text_w * scale)
                self.head.bias.zero_()
        else:
            self.head = None
        del clip_model

    def forward(self, x_in: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=x_in.device.type, enabled=False):
            x = x_in.float()
            x_rgb = torch.clamp(x * self.in_std + self.in_mean, 0.0, 1.0)
            x_clip = (x_rgb - self.clip_mean) / self.clip_std
            feats = F.normalize(self.visual(x_clip).float(), dim=-1)
            if self.head is not None:
                return self.head(feats)
            return self.logit_scale * (feats @ self.text_weights.t())


def build_model_fp32(model_name: str, class_names: Sequence[str], pretrained: bool = True) -> nn.Module:
    if model_name == "clip_zeroshot":
        return CLIPSceneClassifier(class_names, mode="zeroshot").float()
    if model_name == "clip_linear":
        return CLIPSceneClassifier(class_names, mode="linear").float()
    return timm.create_model(TIMM_REGISTRY[model_name], pretrained=pretrained, num_classes=len(class_names), drop_rate=0.2).float()


def load_ckpt_into_model(model: nn.Module, ckpt_path: Path, device: torch.device) -> nn.Module:
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = raw.get("state_dict", raw) if isinstance(raw, dict) else raw
    clean_sd = {k.replace("module.", ""): (v.float() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in sd.items()}
    model.load_state_dict(clean_sd, strict=True)
    return model.to(device).float().eval()


def _swin_reshape(t: torch.Tensor) -> torch.Tensor:
    if t.ndim == 4:
        return t.permute(0, 3, 1, 2).contiguous()
    b, l, c = t.shape
    h = int(round(l ** 0.5))
    return t.reshape(b, h, h, c).permute(0, 3, 1, 2).contiguous()


def _clip_reshape(t: torch.Tensor) -> torch.Tensor:
    # open_clip may emit [L, B, C] (L=197) or [B, L, C]
    if t.ndim == 3 and t.shape[0] == 197 and t.shape[1] != 197:
        t = t.permute(1, 0, 2).contiguous()
    patches = t[:, 1:, :]
    b, l, c = patches.shape
    h = int(round(l ** 0.5))
    return patches.reshape(b, h, h, c).permute(0, 3, 1, 2).contiguous()


def get_target_layer(model: nn.Module, model_name: str) -> Tuple[nn.Module, Optional[Callable[[torch.Tensor], torch.Tensor]]]:
    if model_name == "resnet50":
        return model.layer4[-1], None
    if model_name == "efficientnet_b0":
        return model.conv_head, None
    if model_name == "convnext_tiny":
        return model.stages[-1].blocks[-1], None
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


def compute_act_grad_fp32(model: nn.Module, model_name: str, x: torch.Tensor, target_cls: int) -> Tuple[np.ndarray, np.ndarray]:
    t_layer, r_tf = get_target_layer(model, model_name)
    cap: Dict[str, torch.Tensor] = {}

    def _fhook(_m, _i, out):
        t = out[0] if isinstance(out, tuple) else out
        t.retain_grad()
        cap["act"] = t

    h = t_layer.register_forward_hook(_fhook)
    try:
        model.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            xg = x.detach().float().clone().requires_grad_(True)
            model(xg)[0, target_cls].backward()
            a = r_tf(cap["act"]) if r_tf else cap["act"]
            g = r_tf(cap["act"].grad) if r_tf else cap["act"].grad
            return a.detach().float().cpu().numpy()[0], g.detach().float().cpu().numpy()[0]
    finally:
        h.remove()


def cams_from_act_grad(act: np.ndarray, grad: np.ndarray, methods: Sequence[str], seed: int = 0) -> Dict[str, np.ndarray]:
    eps = 1e-7
    out: Dict[str, np.ndarray] = {}
    for m in methods:
        if m == "gradcam":
            w = np.mean(grad, axis=(1, 2), keepdims=True)
            raw = np.maximum(np.sum(w * act, axis=0), 0.0)
        elif m == "gradcam++":
            g_pos = np.maximum(grad, 0.0)
            g2 = grad ** 2
            g3 = g2 * grad
            denom = 2.0 * g2 + np.sum(act * g3, axis=(1, 2), keepdims=True)
            denom = np.where(np.abs(denom) > eps, denom, eps)
            alpha = g2 / denom
            w = np.sum(alpha * g_pos, axis=(1, 2), keepdims=True)
            raw = np.maximum(np.sum(w * act, axis=0), 0.0)
        elif m == "xgradcam":
            denom = np.sum(act, axis=(1, 2), keepdims=True)
            denom = np.where(np.abs(denom) > eps, denom, eps)
            w = np.sum(grad * act, axis=(1, 2), keepdims=True) / denom
            raw = np.maximum(np.sum(w * act, axis=0), 0.0)
        elif m == "layercam":
            raw = np.maximum(np.sum(np.maximum(grad, 0.0) * act, axis=0), 0.0)
        elif m == "hirescam":
            raw = np.maximum(np.sum(grad * act, axis=0), 0.0)
        elif m == "vg_layercam":
            g2 = grad ** 2
            w = np.sum(g2 * np.maximum(act, 0.0), axis=(1, 2), keepdims=True) / (np.sum(g2, axis=(1, 2), keepdims=True) + eps)
            w = w / (np.mean(w, axis=0, keepdims=True) + eps)
            raw = np.maximum(np.sum(w * np.maximum(grad, 0.0) * act, axis=0), 0.0)
        elif m == "eigencam":
            c, h, w_s = act.shape
            mat = act.reshape(c, h * w_s)
            mat = mat - np.mean(mat, axis=1, keepdims=True)
            try:
                _, _, vt = np.linalg.svd(mat, full_matrices=False)
                proj = (vt[0:1, :] @ mat.T) @ mat
                raw = np.maximum(proj.reshape(h, w_s), 0.0)
            except Exception:
                raw = np.maximum(np.mean(act, axis=0), 0.0)
        elif m == "random":
            rng = np.random.default_rng(seed)
            out[m] = rng.random((224, 224), dtype=np.float32)
            continue
        else:
            raise ValueError(m)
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
    """
    Exact Ablation-CAM (Desai & Ramaswamy, WACV 2020) in pure PyTorch FP32.
    Handles 4D-BCHW (CNNs), 4D-BHWC (Swin), and 3D-LBC / 3D-BLC (CLIP) cleanly without OOM!
    """
    t_layer, _ = get_target_layer(model, model_name)
    device = x.device
    with torch.amp.autocast(device_type=device.type, enabled=False):
        base_score = float(model(x.float())[0, target_cls].item())
    c_total = act_np.shape[0]
    weights = np.zeros(c_total, dtype=np.float32)

    # Probe raw output shape once to determine channel axis
    probe: Dict[str, Any] = {}
    def _probe_hook(_m, _i, out):
        t = out[0] if isinstance(out, tuple) else out
        probe["shape"] = tuple(t.shape)
    ph = t_layer.register_forward_hook(_probe_hook)
    try:
        with torch.amp.autocast(device_type=device.type, enabled=False):
            _ = model(x.float())
    finally:
        ph.remove()
    raw_shape = probe["shape"]
    # Determine layout:
    # CNNs: [B, C, H, W] (raw_shape[1] == c_total)
    # Swin: [B, H, W, C] (raw_shape[-1] == c_total and ndim == 4)
    # CLIP: [L, B, C] (ndim == 3 and raw_shape[0] == 197) or [B, L, C] (ndim == 3 and raw_shape[1] == 197)
    is_bchw = (len(raw_shape) == 4 and raw_shape[1] == c_total)
    is_bhwc = (len(raw_shape) == 4 and raw_shape[-1] == c_total)
    is_lbc = (len(raw_shape) == 3 and raw_shape[0] == 197 and raw_shape[-1] == c_total)
    is_blc = (len(raw_shape) == 3 and raw_shape[1] == 197 and raw_shape[-1] == c_total)

    # For models with many channels (ResNet-50 2048), ablate all channels in batches of `batch_ch`
    # Use top-256 channels by L2 activation energy ONLY if > 1024? No, ResNet-50 2048/64 = 32 fwd passes
    # (~80ms/image -> 16s for 200 images!) so we ablate EVERY SINGLE channel faithfully!
    for start in range(0, c_total, batch_ch):
        end = min(c_total, start + batch_ch)
        k = end - start
        xb = x.float().expand(k, -1, -1, -1).contiguous()
        ch_idx = torch.arange(start, end, device=device)
        b_idx = torch.arange(k, device=device)

        def _ablate_hook(_m, _i, out):
            is_tup = isinstance(out, tuple)
            t = (out[0] if is_tup else out).clone()
            if is_bchw:
                t[b_idx, ch_idx, :, :] = 0.0
            elif is_bhwc:
                t[b_idx, :, :, ch_idx] = 0.0
            elif is_lbc:
                t[:, b_idx, ch_idx] = 0.0
            elif is_blc:
                t[b_idx, :, ch_idx] = 0.0
            else:
                raise RuntimeError(f"Unexpected activation shape {tuple(t.shape)} for c={c_total}")
            return (t, *out[1:]) if is_tup else t

        hh = t_layer.register_forward_hook(_ablate_hook)
        try:
            with torch.amp.autocast(device_type=device.type, enabled=False):
                scores = model(xb)[:, target_cls].detach().cpu().numpy()
        finally:
            hh.remove()
        denom = abs(base_score) + 1e-7
        weights[start:end] = np.maximum((base_score - scores) / denom, 0.0)

    raw = np.maximum(np.sum(weights[:, None, None] * act_np, axis=0), 0.0)
    return _upsample_norm(raw)


def pure_pytorch_fullgrad_cnn_fp32(model: nn.Module, x: torch.Tensor, target_cls: int) -> np.ndarray:
    """
    Exact FullGrad (Srinivas & Fleuret, NeurIPS 2019) for CNNs in pure PyTorch FP32:
    aggregates |input * grad_input| + sum over all Conv2d/BatchNorm2d bias layers of upsampled |bias * grad_out|.
    """
    bias_acts: List[Tuple[torch.Tensor, torch.Tensor]] = []
    hooks = []

    def _make_hook(bias_param: torch.Tensor):
        def _h(_m, _i, out):
            if torch.is_tensor(out) and out.ndim == 4:
                out.retain_grad()
                bias_acts.append((bias_param, out))
        return _h

    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.BatchNorm2d)) and m.bias is not None:
            hooks.append(m.register_forward_hook(_make_hook(m.bias)))

    try:
        model.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            xg = x.detach().float().clone().requires_grad_(True)
            model(xg)[0, target_cls].backward()

            def _post(m2d: torch.Tensor) -> torch.Tensor:
                m_abs = m2d.abs()
                mn, mx = m_abs.min(), m_abs.max()
                return (m_abs - mn) / (mx - mn + 1e-7)

            acc = _post((xg.grad * xg).sum(dim=1, keepdim=True))
            for b_param, out_t in bias_acts:
                if out_t.grad is None:
                    continue
                b_view = b_param.detach().float().view(1, -1, 1, 1)
                bg = (out_t.grad.detach().float() * b_view).sum(dim=1, keepdim=True)
                bg_up = F.interpolate(_post(bg), size=(224, 224), mode="bilinear", align_corners=False)
                acc = acc + bg_up
            res = acc.squeeze().detach().cpu().numpy()
            mn, mx = float(res.min()), float(res.max())
            return ((res - mn) / (mx - mn)).astype(np.float32) if (mx - mn) > 1e-7 else np.zeros((224, 224), dtype=np.float32)
    finally:
        for h in hooks:
            h.remove()


def clip_attention_rollout_and_chefer_fp32(model: CLIPSceneClassifier, x: torch.Tensor, target_cls: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Computes true multi-layer Attention Rollout (Abnar & Zuidema, 2020) and
    Chefer-style gradient-weighted attention rollout (Chefer et al., CVPR 2021)
    on CLIP ViT-B/16 by temporarily capturing per-block softmax attention maps from all 12 blocks.
    """
    device = x.device
    attn_maps: List[torch.Tensor] = []
    resblocks = list(model.visual.transformer.resblocks)
    orig_forwards = [blk.attention for blk in resblocks]

    # Patch each block's forward to compute exact [B, H, L, L] attention with grad retention
    orig_blk_fwds = [blk.forward for blk in resblocks]

    def _make_patched(blk):
        def _patched(q_x: torch.Tensor, k_x=None, v_x=None, attn_mask=None):
            # open_clip ResidualAttentionBlock calls self.attention(self.ln_1(q_x), ...)
            ln1 = blk.ln_1(q_x)
            # Detect [L, B, D] vs [B, L, D]
            batch_first = getattr(blk.attn, "batch_first", False) if hasattr(blk, "attn") else False
            attn_mod = blk.attn
            if not batch_first:
                x_bld = ln1.permute(1, 0, 2)  # [B, L, D]
            else:
                x_bld = ln1
            b, l, d = x_bld.shape
            n_h = attn_mod.num_heads
            hd = d // n_h
            qkv = F.linear(x_bld, attn_mod.in_proj_weight, attn_mod.in_proj_bias)
            q, k, v = qkv.chunk(3, dim=-1)
            q = q.reshape(b, l, n_h, hd).permute(0, 2, 1, 3)
            k = k.reshape(b, l, n_h, hd).permute(0, 2, 1, 3)
            v = v.reshape(b, l, n_h, hd).permute(0, 2, 1, 3)
            scale = hd ** -0.5
            att = torch.softmax((q @ k.transpose(-2, -1)) * scale, dim=-1)  # [B, H, L, L]
            att.retain_grad()
            attn_maps.append(att)
            ctx = (att @ v).permute(0, 2, 1, 3).reshape(b, l, d)
            out_a = F.linear(ctx, attn_mod.out_proj.weight, attn_mod.out_proj.bias)
            if not batch_first:
                out_a = out_a.permute(1, 0, 2)
            ls1 = getattr(blk, "ls_1", nn.Identity())
            ls2 = getattr(blk, "ls_2", nn.Identity())
            x_res = q_x + ls1(out_a)
            x_res = x_res + ls2(blk.mlp(blk.ln_2(x_res)))
            return x_res
        return _patched

    for blk in resblocks:
        blk.forward = _make_patched(blk)
    try:
        model.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=False):
            xg = x.detach().float().clone().requires_grad_(True)
            model(xg)[0, target_cls].backward()

        L = attn_maps[0].shape[-1]
        eye = torch.eye(L, device=device)
        rollout = eye.clone()
        chefer = eye.clone()
        for att in attn_maps:
            # Standard Attention Rollout: mean over heads + residual I
            a_mean = att[0].detach().float().mean(dim=0)
            a_aug = 0.5 * a_mean + 0.5 * eye
            a_aug = a_aug / (a_aug.sum(dim=-1, keepdim=True) + 1e-7)
            rollout = a_aug @ rollout

            # Chefer et al. (2021) generic attention-model relevance: E_h[ReLU(grad * attn)]
            g = att.grad[0].detach().float() if att.grad is not None else torch.zeros_like(att[0])
            cam_h = torch.clamp(att[0].detach().float() * g, min=0.0).mean(dim=0)
            chefer = chefer + (cam_h @ chefer)

        r_cls = rollout[0, 1:].reshape(14, 14).cpu().numpy()
        c_cls = chefer[0, 1:].reshape(14, 14).cpu().numpy()
        return _upsample_norm(r_cls), _upsample_norm(c_cls)
    finally:
        for blk, orig in zip(resblocks, orig_blk_fwds):
            blk.forward = orig


@torch.no_grad()
def eval_prob_blur_delta_fp32(model: nn.Module, x: torch.Tensor, cam: np.ndarray, target_cls: int, steps: int = 20) -> float:
    device = x.device
    fracs = np.linspace(0.0, 1.0, steps + 1)
    order = np.argsort(-cam.reshape(-1))
    blur = F.avg_pool2d(x, kernel_size=21, stride=1, padding=10)
    ins_b, del_b = [], []
    for f in fracs:
        k = int(round(f * 224 * 224))
        mk = np.zeros(224 * 224, dtype=np.float32)
        if k > 0:
            mk[order[:k]] = 1.0
        mt = torch.from_numpy(mk.reshape(1, 1, 224, 224)).to(device)
        ins_b.append(x * mt + blur * (1.0 - mt))
        del_b.append(x * (1.0 - mt) + blur * mt)
    with torch.amp.autocast(device_type=device.type, enabled=False):
        probs = torch.softmax(model(torch.cat(ins_b + del_b, dim=0).float()), dim=1)[:, target_cls].cpu().numpy()
    trapz_fn = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    return float(trapz_fn(probs[: steps + 1], fracs) - trapz_fn(probs[steps + 1 :], fracs))


def worker_loop(gpu_id: int, units: List[Dict[str, Any]], found: Dict[str, Path], test_dir: Path, res_dir: Path, budget_sec: float, job_t0: float):
    device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
    ev_tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    test_ds = datasets.ImageFolder(root=str(test_dir), transform=ev_tf)
    class_names = test_ds.classes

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
        print(f"[GPU{gpu_id}] START {uid} ({u['kind']})")
        try:
            m_name = u["model"]
            if u["kind"] == "xai_multiseed":
                s = u["seed"]
                ckpt = found.get(f"best_{m_name}_intel_seed{s}.pth")
                if ckpt is None:
                    out_p.write_text(json.dumps({"unit_id": uid, "status": "missing_checkpoint"}, indent=2), encoding="utf-8")
                    continue
                model = load_ckpt_into_model(build_model_fp32(m_name, class_names, pretrained=False), ckpt, device)
                idx = get_stratified_indices(test_ds.targets, u["n_img"], seed=42)
                sub = DataLoader(Subset(test_ds, idx), batch_size=1, shuffle=False)
                methods = ["gradcam", "layercam", "hirescam", "vg_layercam", "random"]
                res_m = {m: [] for m in methods}
                for i, (x, _) in enumerate(sub):
                    x = x.to(device).float()
                    with torch.no_grad():
                        pred = int(model(x).argmax(dim=1).item())
                    act, grad = compute_act_grad_fp32(model, m_name, x, pred)
                    cams = cams_from_act_grad(act, grad, methods, seed=1000 + i)
                    for m in methods:
                        res_m[m].append(round(eval_prob_blur_delta_fp32(model, x, cams[m], pred, steps=20), 5))
                payload = {
                    "unit_id": uid,
                    "status": "ok",
                    "model": m_name,
                    "seed": s,
                    "num_eval_images": len(idx),
                    "methods": {m: {"mean_delta_auc": round(float(np.mean(v)), 4), "std": round(float(np.std(v)), 4), "per_image": v} for m, v in res_m.items()},
                }
                del model
            elif u["kind"] == "extra_xai":
                if m_name == "clip_zeroshot":
                    model = build_model_fp32(m_name, class_names).to(device).float().eval()
                else:
                    ckpt = found.get(f"best_{m_name}_intel_seed0.pth")
                    if ckpt is None:
                        out_p.write_text(json.dumps({"unit_id": uid, "status": "missing_checkpoint"}, indent=2), encoding="utf-8")
                        continue
                    model = load_ckpt_into_model(build_model_fp32(m_name, class_names, pretrained=False), ckpt, device)
                idx = get_stratified_indices(test_ds.targets, u["n_img"], seed=42)
                sub = DataLoader(Subset(test_ds, idx), batch_size=1, shuffle=False)
                is_cnn = m_name in ("resnet50", "efficientnet_b0", "convnext_tiny")
                is_clip = m_name in ("clip_linear", "clip_zeroshot")
                res_ex: Dict[str, List[float]] = {"eigencam": [], "ablationcam": []}
                notes: Dict[str, str] = {}
                if is_cnn:
                    res_ex["fullgrad"] = []
                    notes["attention_rollout_chefer"] = "Not applicable to convolutional backbones (no self-attention layers)."
                elif m_name == "swin_tiny":
                    notes["fullgrad"] = "Not applicable: FullGrad aggregates convolutional bias gradients across Conv2d layers."
                    notes["attention_rollout_chefer"] = "Not directly applicable: Swin-Tiny uses local 7x7 shifted-window partitions and hierarchical patch merging across stages rather than a fixed global token-to-token attention graph."
                elif is_clip:
                    res_ex["attention_rollout"] = []
                    res_ex["chefer_grad_attn"] = []
                    notes["fullgrad"] = "Not applicable: FullGrad aggregates convolutional bias gradients across Conv2d layers."
                    notes["attention_rollout_chefer"] = "Exact 12-layer Attention Rollout (Abnar & Zuidema, 2020) and Chefer et al. (CVPR 2021) gradient-weighted attention relevance across all 12 isotropic CLIP ViT-B/16 blocks."

                for i, (x, _) in enumerate(sub):
                    x = x.to(device).float()
                    with torch.no_grad():
                        pred = int(model(x).argmax(dim=1).item())
                    act, grad = compute_act_grad_fp32(model, m_name, x, pred)
                    ec = cams_from_act_grad(act, grad, ["eigencam"])["eigencam"]
                    res_ex["eigencam"].append(round(eval_prob_blur_delta_fp32(model, x, ec, pred, steps=20), 5))
                    ab = pure_pytorch_ablation_cam_fp32(model, m_name, x, pred, act, batch_ch=64)
                    res_ex["ablationcam"].append(round(eval_prob_blur_delta_fp32(model, x, ab, pred, steps=20), 5))
                    if is_cnn:
                        fg = pure_pytorch_fullgrad_cnn_fp32(model, x, pred)
                        res_ex["fullgrad"].append(round(eval_prob_blur_delta_fp32(model, x, fg, pred, steps=20), 5))
                    if is_clip:
                        try:
                            ar, ch = clip_attention_rollout_and_chefer_fp32(model, x, pred)
                            res_ex["attention_rollout"].append(round(eval_prob_blur_delta_fp32(model, x, ar, pred, steps=20), 5))
                            res_ex["chefer_grad_attn"].append(round(eval_prob_blur_delta_fp32(model, x, ch, pred, steps=20), 5))
                        except Exception as attn_e:
                            notes["attention_rollout_error"] = str(attn_e)

                payload = {
                    "unit_id": uid,
                    "status": "ok",
                    "model": m_name,
                    "seed": 0,
                    "num_eval_images": len(idx),
                    "applicability_notes": notes,
                    "methods": {k: {"mean_delta_auc": round(float(np.mean(v)), 4), "std": round(float(np.std(v)), 4), "per_image": v} for k, v in res_ex.items()},
                }
                del model
            elif u["kind"] == "adebayo_all_fixed":
                ckpt = found.get(f"best_{m_name}_intel_seed0.pth")
                if ckpt is None:
                    out_p.write_text(json.dumps({"unit_id": uid, "status": "missing_checkpoint"}, indent=2), encoding="utf-8")
                    continue
                methods = ["gradcam", "gradcam++", "layercam", "hirescam", "xgradcam", "eigencam", "vg_layercam"]
                # Exact top-level module prefix matching (fixes substring "fc" matching mlp.fc1/fc2!)
                depths = {
                    "head_only": ("fc.", "head."),
                    "top_stage": ("fc.", "head.", "layer4.", "stages.3.", "layers.3."),
                    "top2_stages": ("fc.", "head.", "layer4.", "layer3.", "stages.3.", "stages.2.", "layers.3.", "layers.2."),
                    "full_random": None,
                }
                m_base = load_ckpt_into_model(build_model_fp32(m_name, class_names, pretrained=False), ckpt, device)
                idx = get_stratified_indices(test_ds.targets, u["n_img"], seed=42)
                sub = DataLoader(Subset(test_ds, idx), batch_size=1, shuffle=False)
                base_cams, preds = [], []
                for x, _ in sub:
                    x = x.to(device).float()
                    with torch.no_grad():
                        pred = int(m_base(x).argmax(dim=1).item())
                    preds.append(pred)
                    act, grad = compute_act_grad_fp32(m_base, m_name, x, pred)
                    base_cams.append({k: v.reshape(-1) for k, v in cams_from_act_grad(act, grad, methods).items()})
                del m_base

                depth_res: Dict[str, Any] = {}
                for d_name, prefixes in depths.items():
                    if prefixes is None:
                        m_rand = build_model_fp32(m_name, class_names, pretrained=False).to(device).float().eval()
                    else:
                        m_rand = load_ckpt_into_model(build_model_fp32(m_name, class_names, pretrained=False), ckpt, device)
                        torch.manual_seed(999)
                        for pn, param in m_rand.named_parameters():
                            if pn.startswith(prefixes):
                                nn.init.normal_(param, mean=0.0, std=0.02)
                    rhos = {m: [] for m in methods}
                    for i, (x, _) in enumerate(sub):
                        x = x.to(device).float()
                        act, grad = compute_act_grad_fp32(m_rand, m_name, x, preds[i])
                        rc = cams_from_act_grad(act, grad, methods)
                        for m in methods:
                            v1, v2 = base_cams[i][m], rc[m].reshape(-1)
                            if np.std(v1) > 1e-7 and np.std(v2) > 1e-7:
                                rr = spearmanr(v1, v2)
                                rv = float(rr.statistic if hasattr(rr, "statistic") else rr[0])
                                rhos[m].append(0.0 if np.isnan(rv) else rv)
                            else:
                                rhos[m].append(0.0)
                    depth_res[d_name] = {m: {"mean_spearman": round(float(np.mean(v)), 4), "std": round(float(np.std(v)), 4)} for m, v in rhos.items()}
                    del m_rand
                    torch.cuda.empty_cache()
                payload = {"unit_id": uid, "status": "ok", "model": m_name, "num_eval_images": len(idx), "prefix_match_fixed": True, "depths": depth_res}
            else:
                raise ValueError(u["kind"])

            payload["elapsed_seconds"] = round(time.perf_counter() - t0, 2)
            out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            print(f"[GPU{gpu_id}] DONE {uid} in {payload['elapsed_seconds']:.1f}s")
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
    p.add_argument("--budget_minutes", type=float, default=120.0)
    p.add_argument("--dry_run", action="store_true")
    args = p.parse_args()

    job_t0 = time.perf_counter()
    env_meta = print_system_header(args.budget_minutes)
    root, res_dir, ckpt_dir = get_dirs(args.out_root)
    found = discover_files(res_dir, ckpt_dir)
    _, test_dir = find_intel_dirs(args.data_dir)

    n_ms = 12 if args.dry_run else 300
    n_ex = 12 if args.dry_run else 200

    # Exact 15 units: 2 fixed prefix-matched Adebayo + 5 remaining extra_xai + 8 remaining xai_multiseed
    n_ad = 12 if args.dry_run else 100
    queue: List[Dict[str, Any]] = [
        # 2 fixed prefix-matched Adebayo (fixes substring "fc" matching mlp.fc1/fc2 on ConvNeXt & Swin!)
        {"unit_id": "rev1_job1_adebayo_all_convnext_tiny_seed0", "kind": "adebayo_all_fixed", "model": "convnext_tiny", "n_img": n_ad},
        {"unit_id": "rev1_job1_adebayo_all_swin_tiny_seed0", "kind": "adebayo_all_fixed", "model": "swin_tiny", "n_img": n_ad},
        # 5 remaining extra_xai baselines (pure-PyTorch Ablation-CAM + Eigen-CAM + FullGrad + CLIP Rollout/Chefer)
        {"unit_id": "rev1_job1_extra_xai_swin_tiny_seed0", "kind": "extra_xai", "model": "swin_tiny", "n_img": n_ex},
        {"unit_id": "rev1_job1_extra_xai_convnext_tiny_seed0", "kind": "extra_xai", "model": "convnext_tiny", "n_img": n_ex},
        {"unit_id": "rev1_job1_extra_xai_resnet50_seed0", "kind": "extra_xai", "model": "resnet50", "n_img": n_ex},
        {"unit_id": "rev1_job1_extra_xai_clip_linear_seed0", "kind": "extra_xai", "model": "clip_linear", "n_img": n_ex},
        {"unit_id": "rev1_job1_extra_xai_clip_zeroshot_seed0", "kind": "extra_xai", "model": "clip_zeroshot", "n_img": n_ex},
        # 8 remaining xai_multiseed units (completing 3/3 seeds across all models)
        {"unit_id": "rev1_job1_xai_multiseed_swin_tiny_seed1", "kind": "xai_multiseed", "model": "swin_tiny", "seed": 1, "n_img": n_ms},
        {"unit_id": "rev1_job1_xai_multiseed_convnext_tiny_seed0", "kind": "xai_multiseed", "model": "convnext_tiny", "seed": 0, "n_img": n_ms},
        {"unit_id": "rev1_job1_xai_multiseed_convnext_tiny_seed2", "kind": "xai_multiseed", "model": "convnext_tiny", "seed": 2, "n_img": n_ms},
        {"unit_id": "rev1_job1_xai_multiseed_resnet50_seed0", "kind": "xai_multiseed", "model": "resnet50", "seed": 0, "n_img": n_ms},
        {"unit_id": "rev1_job1_xai_multiseed_resnet50_seed2", "kind": "xai_multiseed", "model": "resnet50", "seed": 2, "n_img": n_ms},
        {"unit_id": "rev1_job1_xai_multiseed_efficientnet_b0_seed1", "kind": "xai_multiseed", "model": "efficientnet_b0", "seed": 1, "n_img": n_ms},
        {"unit_id": "rev1_job1_xai_multiseed_clip_linear_seed0", "kind": "xai_multiseed", "model": "clip_linear", "seed": 0, "n_img": n_ms},
        {"unit_id": "rev1_job1_xai_multiseed_clip_linear_seed2", "kind": "xai_multiseed", "model": "clip_linear", "seed": 2, "n_img": n_ms},
    ]

    pending = [u for u in queue if not (res_dir / f"{u['unit_id']}.json").is_file()]
    print(f"[ESTIMATE] Pending units: {len(pending)}/{len(queue)} | Est. wall time on 2x T4: ~35-50 min")

    n_gpus = min(2, torch.cuda.device_count()) if torch.cuda.is_available() else 0
    budget_sec = args.budget_minutes * 60.0
    if n_gpus == 2 and len(pending) > 1:
        mp.set_start_method("spawn", force=True)
        p0 = mp.Process(target=worker_loop, args=(0, pending[0::2], found, test_dir, res_dir, budget_sec, job_t0))
        p1 = mp.Process(target=worker_loop, args=(1, pending[1::2], found, test_dir, res_dir, budget_sec, job_t0))
        p0.start(); p1.start(); p0.join(); p1.join()
    else:
        worker_loop(0, pending, found, test_dir, res_dir, budget_sec, job_t0)

    done = sorted(p.name for p in res_dir.glob("rev1_job1_*.json"))
    manifest = {
        "job_id": JOB_ID,
        "environment": env_meta,
        "total_units": len(queue),
        "completed_units": len(done),
        "files": done,
        "total_wall_minutes": round((time.perf_counter() - job_t0) / 60.0, 2),
    }
    (res_dir / "rev1_job1b_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    zip_out = shutil.make_archive(str(root / "rev1_job1b_results"), "zip", str(res_dir))
    print(f"\n[COMPLETE] Job 1B finished in {manifest['total_wall_minutes']} min -> {zip_out} ({len(done)} files)")


if __name__ == "__main__":
    main()
