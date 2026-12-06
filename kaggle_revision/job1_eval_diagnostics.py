#!/usr/bin/env python3
"""
Revision-1 — KAGGLE JOB 1: Evaluation-Only Mechanistic & Multi-Metric XAI Suite
================================================================================
Target Hardware : Kaggle 2x Tesla T4 (14.5 GB VRAM each), strict FP32, dual-GPU parallel workers.
Expected Runtime: ~2.0–3.0 hours (time-box guard: 4.5 hours).
Inputs to Attach:
  - Intel dataset (`puneet6060/intel-image-classification`) or Internet ON for kagglehub
  - Earlier S1 clean checkpoints (`best_<model>_intel_seed{0,1,2}.pth`)
  - Earlier S4/S5 defended checkpoints (`best_<model>_{sac_beta0p0,sac_beta0p2,trades,mart}_intel_seed{0,1,2}.pth`)
  (If any S1/S4/S5 checkpoint is missing, the unit logs `missing_checkpoint` or runs optional FP32 fallback.)
Outputs to Download:
  - `/kaggle/working/rev1_job1_results.zip` containing `results/rev1_job1_*.json`

Analyses Included (100% resumable, per-unit JSON saved + zipped):
  1. `rev1_job1_timm_swin_inspection.json`: Exact timm 1.0.30 resolved pretrained tags + Swin-Tiny
     per-stage input_resolution, window_size, shift_size, AND sign-cancelled gradient-mass fraction
     of Grad-CAM across all 4 Swin stages (N=200, Seed 0).
  2. `rev1_job1_xai_multiseed_<model>_seed<s>.json`: Per-seed Delta-AUC across Seeds {0,1,2} (N=300/seed,
     strict FP32) for Grad-CAM, LayerCAM, HiResCAM, VG-LayerCAM, Random (enables seed-level bootstrap).
  3. `rev1_job1_postdef_multimetric_<model>_<defense>_seed<s>.json`: Post-defense faithfulness on
     PGD-AT, SAC(b=0.2), TRADES(b=6), MART(b=5) using FOUR metrics (N=200):
       (a) Probability Insertion/Deletion (blurred baseline)
       (b) Logit Insertion/Deletion (pre-softmax target logit, immune to softmax flattening)
       (c) Zero/Mean-Image baseline Insertion/Deletion
       (d) ROAD (Rong et al., ICML 2022) noisy linear imputation (MoRF & LeRF across p in {0.1..0.9})
  4. `rev1_job1_extra_xai_<model>_seed0.json`: Extra XAI baselines (Eigen-CAM, Ablation-CAM, FullGrad
     where applicable, and Attention Rollout + Chefer-style grad-attention on CLIP ViT-B/16; explicit
     applicability notes for Swin-Tiny and CNNs) on N=300 stratified Intel test images.
  5. `rev1_job1_adebayo_all_<model>_seed0.json`: Cascading parameter randomization at 4 depths
     (head_only, top_stage, top2_stages, full_random) for ALL baselines (Grad-CAM, Grad-CAM++,
     LayerCAM, HiResCAM, XGrad-CAM, Eigen-CAM, VG-LayerCAM) on N=100 images (no arbitrary threshold).
  6. `rev1_job1_vg_ablation_<model>_seed0.json`: VG-LayerCAM component ablation (layercam_only,
     channel_gate_only, vg_relu, vg_abs, vg_sq, vg_ones) on Swin-Tiny & ConvNeXt-Tiny (N=300).
  7. `rev1_job1_fgsm_loss_line.json`: Cross-entropy loss & accuracy along the FGSM perturbation ray
     t in [0.000, 0.060] (21 steps) on 100 images for ResNet-50, EfficientNet-B0, ConvNeXt-Tiny.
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

JOB_ID = "rev1_job1_eval_diagnostics"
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
ALL_SIX = ["resnet50", "efficientnet_b0", "convnext_tiny", "swin_tiny", "clip_linear", "clip_zeroshot"]


def print_system_header(time_box_min: float) -> Dict[str, Any]:
    print("=" * 80)
    print(f"JOB: {JOB_ID} | Time Box: {time_box_min:.0f} min")
    print("=" * 80)
    try:
        print(subprocess.check_output(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.free", "--format=csv"], text=True))
    except Exception:
        print("[INFO] nvidia-smi unavailable")
    work = Path("/kaggle/working") if Path("/kaggle/working").is_dir() else Path.cwd()
    usage = shutil.disk_usage(work)
    free_gb = usage.free / (1024 ** 3)
    ram_gb = 0.0
    try:
        with open("/proc/meminfo") as f:
            for ln in f:
                if ln.startswith("MemAvailable:"):
                    ram_gb = int(ln.split()[1]) / (1024 ** 2)
                    break
    except Exception:
        pass
    print(f"Disk Free ({work}): {free_gb:.2f} GB | RAM Avail: {ram_gb:.2f} GB")
    print(f"Python: {platform.python_version()} | PyTorch: {torch.__version__} | timm: {timm.__version__}")
    try:
        import open_clip
        oc_ver = getattr(open_clip, "__version__", "installed")
    except Exception:
        oc_ver = "missing"
    try:
        import pytorch_grad_cam
        pgc_ver = getattr(pytorch_grad_cam, "__version__", "installed")
    except Exception:
        pgc_ver = "missing"
    print(f"open_clip: {oc_ver} | pytorch_grad_cam: {pgc_ver} | GPUs: {torch.cuda.device_count()}")
    return {
        "job_id": JOB_ID,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "timm_version": timm.__version__,
        "open_clip_version": oc_ver,
        "pytorch_grad_cam_version": pgc_ver,
        "gpu_count": torch.cuda.device_count(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "free_disk_gb": round(free_gb, 2),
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
    res_dir = root / "results"
    ckpt_dir = root / "checkpoints"
    cache_dir = root / "pretrained_cache"
    res_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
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
        for jf in k_in.rglob("rev1_job1_*.json"):
            dst = res_dir / jf.name
            if not dst.is_file():
                shutil.copy2(jf, dst)
    print(f"[DISCOVERY] Located {len(found)} .pth checkpoints across working & /kaggle/input/**")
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
            if tr.is_dir() and te.is_dir():
                subs = [d for d in tr.iterdir() if d.is_dir() and d.name != "seg_train"]
                if len(subs) == 6:
                    return tr, te
    import kagglehub  # type: ignore
    dl = Path(kagglehub.dataset_download("puneet6060/intel-image-classification"))
    for tr, te in [(dl / "seg_train" / "seg_train", dl / "seg_test" / "seg_test"), (dl / "seg_train", dl / "seg_test")]:
        if tr.is_dir() and te.is_dir():
            return tr, te
    raise FileNotFoundError("Could not locate Intel seg_train/seg_test.")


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


# ---------------------------------------------------------------------------
# Model Builders & Loaders (Strict FP32)
# ---------------------------------------------------------------------------
class CLIPSceneClassifier(nn.Module):
    def __init__(self, class_names: List[str], mode: str = "zeroshot"):
        super().__init__()
        import open_clip  # type: ignore
        self.mode = mode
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
                c_clean = cn.strip("/").split("/")[-1].replace("_", " ")
                t = tok([tpl.format(c_clean) for tpl in PROMPT_TEMPLATES])
                emb = F.normalize(clip_m.encode_text(t).float(), dim=-1)
                tws.append(F.normalize(emb.mean(dim=0), dim=-1))
            text_w = torch.stack(tws, dim=1)  # (D, K)
        if mode == "zeroshot":
            for p in self.visual.parameters():
                p.requires_grad = False
            self.register_buffer("text_Features", text_w)
            self.head = None
        else:
            for p in self.visual.parameters():
                p.requires_grad = False
            self.head = nn.Linear(text_w.shape[0], len(class_names))
            with torch.no_grad():
                self.head.weight.copy_(text_w.T * float(self.logit_scale.item()))
                self.head.bias.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rgb = x.float() * self.im_std + self.im_mean
        x_clip = (rgb - self.cl_mean) / self.cl_std
        feats = F.normalize(self.visual(x_clip).float(), dim=-1)
        if self.mode == "zeroshot":
            return float(self.logit_scale.item()) * (feats @ self.text_Features)
        return self.head(feats)


def swin_reshape(t: torch.Tensor) -> torch.Tensor:
    if t.ndim == 4:
        return t.permute(0, 3, 1, 2)
    b, n, c = t.shape
    h = int(math.isqrt(n))
    return t.reshape(b, h, h, c).permute(0, 3, 1, 2)


def convnext_reshape(t: torch.Tensor) -> torch.Tensor:
    return t.permute(0, 3, 1, 2) if (t.ndim == 4 and t.shape[-1] > t.shape[1]) else t


def clip_reshape(t: torch.Tensor) -> torch.Tensor:
    s0, s1, c = t.shape
    h1 = int(math.isqrt(max(0, s1 - 1)))
    if s1 > 1 and h1 * h1 == s1 - 1:
        return t[:, 1:, :].reshape(s0, h1, h1, c).permute(0, 3, 1, 2)
    h0 = int(math.isqrt(max(0, s0 - 1)))
    return t[1:, :, :].permute(1, 0, 2).reshape(s1, h0, h0, c).permute(0, 3, 1, 2)


def get_target_layer(model: nn.Module, model_name: str):
    if model_name == "resnet50":
        return model.layer4[-1], None
    if model_name == "efficientnet_b0":
        return model.conv_head, None
    if model_name == "convnext_tiny":
        return model.stages[-1].blocks[-1], convnext_reshape
    if model_name == "swin_tiny":
        return model.layers[-1].blocks[-1].norm1, swin_reshape
    return model.visual.transformer.resblocks[-1].ln_1, clip_reshape


def build_model_fp32(model_name: str, class_names: List[str], pretrained: bool = True) -> nn.Module:
    if model_name in ("clip_zeroshot", "clip_linear"):
        return CLIPSceneClassifier(class_names, mode="zeroshot" if model_name == "clip_zeroshot" else "linear").float()
    return timm.create_model(TIMM_REGISTRY[model_name], pretrained=pretrained, num_classes=len(class_names), drop_rate=0.2).float()


def load_ckpt_into_model(model: nn.Module, ckpt_path: Path, device: torch.device) -> nn.Module:
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "model_state_dict" in sd:
        sd = sd["model_state_dict"]
    clean_sd = {k.replace("module.", ""): (v.float() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in sd.items()}
    model.load_state_dict(clean_sd, strict=False)
    return model.to(device).float().eval()


def find_checkpoint(found: Dict[str, Path], candidates: Sequence[str]) -> Optional[Path]:
    for name in candidates:
        if name in found:
            return found[name]
    return None


# ---------------------------------------------------------------------------
# Strict-FP32 Native CAM Engine + VG-LayerCAM Ablation Variants
# ---------------------------------------------------------------------------
def compute_cams_and_grads_fp32(
    model: nn.Module,
    model_name: str,
    x: torch.Tensor,
    target_class: int,
    custom_layer: Optional[nn.Module] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Single forward+backward pass returning (act_np [C,H,W], grad_np [C,H,W]) in strict FP32."""
    model.eval()
    t_layer, r_tf = get_target_layer(model, model_name)
    if custom_layer is not None:
        t_layer = custom_layer
    cap: Dict[str, torch.Tensor] = {}

    def _hook(_m, _i, out):
        ot = out[0] if isinstance(out, tuple) else out
        cap["act"] = ot
        if ot.requires_grad:
            ot.retain_grad()

    h = t_layer.register_forward_hook(_hook)
    try:
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            inp = x.detach().float().clone().requires_grad_(True)
            logits = model(inp)
            score = logits[0, target_class]
            model.zero_grad(set_to_none=True)
            score.backward()
            act = cap["act"]
            grad = act.grad
            if r_tf is not None:
                act = r_tf(act)
                grad = r_tf(grad)
            return act.detach().float().cpu().numpy()[0], grad.detach().float().cpu().numpy()[0]
    finally:
        h.remove()


def _upsample_norm(cam: np.ndarray, h_img: int = 224, w_img: int = 224) -> np.ndarray:
    t = torch.from_numpy(cam.astype(np.float32)).unsqueeze(0).unsqueeze(0)
    up = F.interpolate(t, size=(h_img, w_img), mode="bilinear", align_corners=False).squeeze().numpy()
    mn, mx = float(up.min()), float(up.max())
    return ((up - mn) / (mx - mn)).astype(np.float32) if (mx - mn) > 1e-7 else np.zeros_like(up, dtype=np.float32)


def cams_from_act_grad(act: np.ndarray, grad: np.ndarray, methods: Sequence[str], seed: int = 0) -> Dict[str, np.ndarray]:
    eps = 1e-7
    out: Dict[str, np.ndarray] = {}
    g2 = np.power(grad, 2)
    g3 = np.power(grad, 3)
    for m in methods:
        if m == "gradcam":
            w = np.mean(grad, axis=(1, 2), keepdims=True)
            raw = np.maximum(np.sum(w * act, axis=0), 0.0)
        elif m == "gradcam++":
            denom = 2.0 * g2 + np.sum(act * g3, axis=(1, 2), keepdims=True) + eps
            alpha = np.where(grad != 0, g2 / denom, 0.0)
            w = np.sum(alpha * np.maximum(grad, 0.0), axis=(1, 2), keepdims=True)
            raw = np.maximum(np.sum(w * act, axis=0), 0.0)
        elif m == "layercam":
            raw = np.maximum(np.sum(np.maximum(grad, 0.0) * act, axis=0), 0.0)
        elif m == "hirescam":
            raw = np.maximum(np.sum(grad * act, axis=0), 0.0)
        elif m == "xgradcam":
            w = np.sum(grad * act, axis=(1, 2), keepdims=True) / (np.sum(act, axis=(1, 2), keepdims=True) + eps)
            raw = np.maximum(np.sum(w * act, axis=0), 0.0)
        elif m in ("vg_layercam", "vg_relu"):
            phi = np.maximum(act, 0.0)
            w = np.sum(g2 * phi, axis=(1, 2), keepdims=True) / (np.sum(g2, axis=(1, 2), keepdims=True) + eps)
            w = w / (np.mean(w, axis=0, keepdims=True) + eps)
            raw = np.maximum(np.sum(w * np.maximum(grad, 0.0) * act, axis=0), 0.0)
        elif m == "vg_abs":
            phi = np.abs(act)
            w = np.sum(g2 * phi, axis=(1, 2), keepdims=True) / (np.sum(g2, axis=(1, 2), keepdims=True) + eps)
            w = w / (np.mean(w, axis=0, keepdims=True) + eps)
            raw = np.maximum(np.sum(w * np.maximum(grad, 0.0) * phi, axis=0), 0.0)
        elif m == "vg_sq":
            phi = np.power(act, 2)
            w = np.sum(g2 * phi, axis=(1, 2), keepdims=True) / (np.sum(g2, axis=(1, 2), keepdims=True) + eps)
            w = w / (np.mean(w, axis=0, keepdims=True) + eps)
            raw = np.maximum(np.sum(w * np.maximum(grad, 0.0) * np.maximum(act, 0.0), axis=0), 0.0)
        elif m == "vg_ones":
            # Uniform channel energy check (phi=1 -> w_k=1)
            raw = np.maximum(np.sum(np.maximum(grad, 0.0) * act, axis=0), 0.0)
        elif m == "channel_gate_only":
            phi = np.maximum(act, 0.0)
            w = np.sum(g2 * phi, axis=(1, 2), keepdims=True) / (np.sum(g2, axis=(1, 2), keepdims=True) + eps)
            w = w / (np.mean(w, axis=0, keepdims=True) + eps)
            raw = np.maximum(np.sum(w * act, axis=0), 0.0)
        elif m == "eigencam":
            c, h, w_sp = act.shape
            mat = act.reshape(c, -1)
            mat = mat - mat.mean(axis=1, keepdims=True)
            _, _, vt = np.linalg.svd(mat, full_matrices=False)
            proj = (vt[0:1, :] @ mat.T) @ mat  # 1st principal component projection
            # Match sign with mean activation so PC1 isn't arbitrarily sign-flipped
            comp = vt[0].reshape(h, w_sp)
            if np.corrcoef(comp.reshape(-1), act.mean(axis=0).reshape(-1))[0, 1] < 0:
                comp = -comp
            raw = np.maximum(comp, 0.0)
        elif m == "random":
            rng = np.random.default_rng(seed)
            out[m] = rng.random((224, 224), dtype=np.float32)
            continue
        else:
            raise ValueError(f"Unknown CAM {m}")
        out[m] = _upsample_norm(raw)
    return out


# ---------------------------------------------------------------------------
# Faithfulness Metrics: Prob-Blur, Logit-Blur, Prob-Zero(Mean), and ROAD (Rong et al. 2022)
# ---------------------------------------------------------------------------
def _trapz(y: np.ndarray, x: np.ndarray) -> float:
    fn = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    return float(fn(y, x))


@torch.no_grad()
def eval_ins_del_multimetric(
    model: nn.Module,
    x: torch.Tensor,
    cam: np.ndarray,
    target_class: int,
    steps: int = 20,
) -> Dict[str, float]:
    """Computes Prob-Blur, Logit-Blur, and Prob-Zero(ImageNet-Mean) Insertion/Deletion/Delta-AUC."""
    model.eval()
    device = x.device
    _, _, h, w = x.shape
    total = h * w
    blurred = F.avg_pool2d(x, kernel_size=21, stride=1, padding=10)
    zero_base = torch.zeros_like(x)  # In ImageNet-normalized space, 0.0 == ImageNet channel mean!
    order = np.argsort(-cam.reshape(-1))
    fracs = np.linspace(0.0, 1.0, steps + 1)

    ins_b, del_b, ins_z, del_z = [], [], [], []
    for f in fracs:
        k = int(round(f * total))
        mask = np.zeros(total, dtype=np.float32)
        if k > 0:
            mask[order[:k]] = 1.0
        mt = torch.from_numpy(mask.reshape(1, 1, h, w)).to(device)
        ins_b.append(x * mt + blurred * (1.0 - mt))
        del_b.append(x * (1.0 - mt) + blurred * mt)
        ins_z.append(x * mt + zero_base * (1.0 - mt))
        del_z.append(x * (1.0 - mt) + zero_base * mt)

    with torch.amp.autocast(device_type=device.type, enabled=False):
        comb_b = torch.cat(ins_b + del_b, dim=0).float()
        logits_b = model(comb_b).float()
        probs_b = torch.softmax(logits_b, dim=1)[:, target_class].cpu().numpy()
        z_b = logits_b[:, target_class].cpu().numpy()

        comb_z = torch.cat(ins_z + del_z, dim=0).float()
        logits_z = model(comb_z).float()
        probs_z = torch.softmax(logits_z, dim=1)[:, target_class].cpu().numpy()

    m = len(ins_b)
    pb_ins, pb_del = _trapz(probs_b[:m], fracs), _trapz(probs_b[m:], fracs)
    lb_ins, lb_del = _trapz(z_b[:m], fracs), _trapz(z_b[m:], fracs)
    pz_ins, pz_del = _trapz(probs_z[:m], fracs), _trapz(probs_z[m:], fracs)
    return {
        "prob_blur_ins": pb_ins,
        "prob_blur_del": pb_del,
        "prob_blur_delta": pb_ins - pb_del,
        "logit_blur_ins": lb_ins,
        "logit_blur_del": lb_del,
        "logit_blur_delta": lb_ins - lb_del,
        "prob_mean_ins": pz_ins,
        "prob_mean_del": pz_del,
        "prob_mean_delta": pz_ins - pz_del,
    }


def _road_noisy_linear_impute(img_chw: np.ndarray, mask_hw: np.ndarray, noise_std: float = 0.01, seed: int = 0) -> np.ndarray:
    """Exact ROAD Noisy Linear Imputation (Rong et al., ICML 2022) via sparse linear solver.
    `mask_hw`: bool array where True = masked/removed pixel to be imputed from neighbors.
    Uses 8-neighbor weights: 1/6 for 4 orthogonal neighbors, 1/12 for 4 diagonal neighbors.
    """
    c, h, w = img_chw.shape
    if not mask_hw.any():
        return img_chw.copy()
    if mask_hw.all():
        return np.zeros_like(img_chw)

    # Map masked pixels to compact unknown indices 0..U-1
    mask_flat = mask_hw.reshape(-1)
    unk_coords = np.flatnonzero(mask_flat)
    n_unk = len(unk_coords)
    idx_map = np.full(h * w, -1, dtype=np.int32)
    idx_map[unk_coords] = np.arange(n_unk, dtype=np.int32)

    rows_l, cols_l, vals_l = [], [], []
    rhs = np.zeros((n_unk, c), dtype=np.float64)
    img_flat = img_chw.reshape(c, -1).T.astype(np.float64)  # (H*W, C)

    ys = unk_coords // w
    xs = unk_coords % w
    diag_w = np.zeros(n_unk, dtype=np.float64)

    offsets = [(-1, 0, 1.0 / 6), (1, 0, 1.0 / 6), (0, -1, 1.0 / 6), (0, 1, 1.0 / 6),
               (-1, -1, 1.0 / 12), (-1, 1, 1.0 / 12), (1, -1, 1.0 / 12), (1, 1, 1.0 / 12)]
    for dy, dx, wt in offsets:
        ny = ys + dy
        nx = xs + dx
        valid = (ny >= 0) & (ny < h) & (nx >= 0) & (nx < w)
        u_idx = np.flatnonzero(valid)
        n_flat = ny[valid] * w + nx[valid]
        diag_w[u_idx] += wt
        n_unk_id = idx_map[n_flat]
        is_unk = n_unk_id >= 0
        # Unknown neighbor -> goes into sparse matrix A (-wt)
        if is_unk.any():
            rows_l.append(u_idx[is_unk])
            cols_l.append(n_unk_id[is_unk])
            vals_l.append(np.full(int(is_unk.sum()), -wt, dtype=np.float64))
        # Known neighbor -> goes into RHS (+wt * img_known)
        if (~is_unk).any():
            rhs[u_idx[~is_unk]] += wt * img_flat[n_flat[~is_unk]]

    rows_l.append(np.arange(n_unk, dtype=np.int32))
    cols_l.append(np.arange(n_unk, dtype=np.int32))
    vals_l.append(diag_w)

    A = sp.csr_matrix((np.concatenate(vals_l), (np.concatenate(rows_l), np.concatenate(cols_l))), shape=(n_unk, n_unk))
    sol = spla.spsolve(A, rhs)
    if sol.ndim == 1:
        sol = sol[:, None]
    rng = np.random.default_rng(seed)
    sol = sol + rng.normal(0.0, noise_std, size=sol.shape)
    out = img_flat.copy()
    out[unk_coords] = sol
    return out.T.reshape(c, h, w).astype(np.float32)


@torch.no_grad()
def eval_road_fp32(
    model: nn.Module,
    x: torch.Tensor,
    cam: np.ndarray,
    target_class: int,
    pcts: Sequence[float] = (0.1, 0.2, 0.3, 0.5, 0.7, 0.9),
    seed: int = 0,
) -> Dict[str, float]:
    """ROAD MoRF (remove most relevant first, lower=better) & LeRF (remove least relevant first, higher=better)
    and ROAD combined score = (LeRF_mean - MoRF_mean) / 2 (higher=better).
    Evaluated at 112x112 imputation grid upsampled or 224x224 directly (56x56 downsampled mask for speed/exactness).
    """
    model.eval()
    device = x.device
    # Downsample to 56x56 for fast exact sparse solve (~4 ms per mask!), then bilinear back to 224x224
    x_small = F.interpolate(x.float(), size=(56, 56), mode="bilinear", align_corners=False)[0].cpu().numpy()
    cam_small = F.interpolate(torch.from_numpy(cam).unsqueeze(0).unsqueeze(0), size=(56, 56), mode="bilinear", align_corners=False).squeeze().numpy()
    order_desc = np.argsort(-cam_small.reshape(-1))
    order_asc = order_desc[::-1]
    n_pix = 56 * 56

    morf_imgs, lerf_imgs = [], []
    for p_i, p in enumerate(pcts):
        k = int(round(p * n_pix))
        m_morf = np.zeros(n_pix, dtype=bool)
        m_lerf = np.zeros(n_pix, dtype=bool)
        m_morf[order_desc[:k]] = True
        m_lerf[order_asc[:k]] = True
        imp_m = _road_noisy_linear_impute(x_small, m_morf.reshape(56, 56), seed=seed + p_i)
        imp_l = _road_noisy_linear_impute(x_small, m_lerf.reshape(56, 56), seed=seed + 100 + p_i)
        morf_imgs.append(torch.from_numpy(imp_m))
        lerf_imgs.append(torch.from_numpy(imp_l))

    batch_small = torch.stack(morf_imgs + lerf_imgs, dim=0).to(device).float()
    batch_224 = F.interpolate(batch_small, size=(224, 224), mode="bilinear", align_corners=False)
    with torch.amp.autocast(device_type=device.type, enabled=False):
        logits = model(batch_224).float()
        probs = torch.softmax(logits, dim=1)[:, target_class].cpu().numpy()
        z_t = logits[:, target_class].cpu().numpy()

    m = len(pcts)
    morf_p, lerf_p = float(np.mean(probs[:m])), float(np.mean(probs[m:]))
    morf_z, lerf_z = float(np.mean(z_t[:m])), float(np.mean(z_t[m:]))
    return {
        "road_morf_prob": morf_p,
        "road_lerf_prob": lerf_p,
        "road_combined_prob": 0.5 * (lerf_p - morf_p),
        "road_morf_logit": morf_z,
        "road_lerf_logit": lerf_z,
        "road_combined_logit": 0.5 * (lerf_z - morf_z),
    }


# ---------------------------------------------------------------------------
# Task Runners
# ---------------------------------------------------------------------------
def run_timm_and_swin_gradient_cancel(found: Dict[str, Path], test_ds: Dataset, class_names: List[str], device: torch.device, n_img: int = 200) -> Dict[str, Any]:
    """Logs exact timm 1.0.30 resolved tags, Swin stage resolutions & shift_size, and Grad-CAM sign-cancellation fraction."""
    tag_info: Dict[str, Any] = {}
    for m in ("resnet50", "efficientnet_b0", "convnext_tiny", "swin_tiny"):
        tmp = timm.create_model(TIMM_REGISTRY[m], pretrained=False, num_classes=6)
        cfg = getattr(tmp, "pretrained_cfg", None) or getattr(tmp, "default_cfg", {})
        tag_info[m] = {
            "timm_name": TIMM_REGISTRY[m],
            "tag": cfg.get("tag"),
            "hf_hub_id": cfg.get("hf_hub_id"),
            "architecture": cfg.get("architecture"),
        }
        del tmp

    swin_ckpt = find_checkpoint(found, ["best_swin_tiny_intel_seed0.pth"])
    swin_m = build_model_fp32("swin_tiny", class_names, pretrained=(swin_ckpt is None))
    if swin_ckpt is not None:
        swin_m = load_ckpt_into_model(swin_m, swin_ckpt, device)
    else:
        swin_m = swin_m.to(device).float().eval()

    # Inspect Swin-Tiny stages directly from timm
    stage_meta = {}
    for st_idx in range(4):
        layer = swin_m.layers[st_idx]
        blk_info = []
        for b_idx, blk in enumerate(layer.blocks):
            blk_info.append({
                "block": b_idx,
                "input_resolution": list(getattr(blk, "input_resolution", [])),
                "window_size": list(getattr(blk, "window_size", [])) if hasattr(blk, "window_size") else None,
                "shift_size": list(getattr(blk, "shift_size", [])) if hasattr(blk, "shift_size") else None,
            })
        stage_meta[f"stage{st_idx + 1}_layers_{st_idx}"] = {
            "num_blocks": len(layer.blocks),
            "blocks": blk_info,
        }

    # Measure Grad-CAM sign-cancelled gradient-mass fraction per Swin stage on N=200 images
    indices = get_stratified_indices(getattr(test_ds, "targets", []), n_img, seed=42)
    sub = DataLoader(Subset(test_ds, indices), batch_size=1, shuffle=False)
    cancel_stats: Dict[str, Any] = {}
    for st_idx in range(4):
        hook_layer = swin_m.layers[st_idx].blocks[-1].norm1
        fracs_all, fracs_nonzero, shapes = [], [], set()
        for x, _ in sub:
            x = x.to(device).float()
            with torch.no_grad():
                pred = int(swin_m(x).argmax(dim=1).item())
            act, grad = compute_cams_and_grads_fp32(swin_m, "swin_tiny", x, pred, custom_layer=hook_layer)
            shapes.add(tuple(act.shape))
            abs_sum = np.sum(np.abs(grad), axis=(1, 2))
            net_abs = np.abs(np.sum(grad, axis=(1, 2)))
            valid = abs_sum > 1e-12
            if valid.any():
                cf = 1.0 - (net_abs[valid] / abs_sum[valid])
                fracs_all.append(float(np.mean(cf)))
                # Weight by channel gradient energy (L1 mass)
                fracs_nonzero.append(float(np.sum((abs_sum[valid] - net_abs[valid])) / np.sum(abs_sum[valid])))
        cancel_stats[f"stage{st_idx + 1}_layers_{st_idx}"] = {
            "observed_act_shape_CHW": [list(s) for s in sorted(shapes)],
            "mean_channel_cancel_frac": round(float(np.mean(fracs_all)), 4),
            "std_channel_cancel_frac": round(float(np.std(fracs_all)), 4),
            "weighted_grad_mass_cancel_frac": round(float(np.mean(fracs_nonzero)), 4),
            "std_weighted_grad_mass_cancel_frac": round(float(np.std(fracs_nonzero)), 4),
        }

    return {
        "unit_id": "rev1_job1_timm_swin_inspection",
        "num_eval_images": len(indices),
        "swin_checkpoint_found": swin_ckpt is not None,
        "timm_resolved_tags": tag_info,
        "swin_stage_architecture": stage_meta,
        "swin_gradcam_sign_cancellation": cancel_stats,
    }


def run_fgsm_loss_line(found: Dict[str, Path], test_ds: Dataset, class_names: List[str], device: torch.device, n_img: int = 100) -> Dict[str, Any]:
    """Loss & accuracy along FGSM perturbation direction t in [0.000, 0.060] on N=100 images."""
    mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    lower, upper = (0.0 - mean) / std, (1.0 - mean) / std
    ts = [round(i * 0.003, 4) for i in range(21)]  # 0.000 to 0.060
    indices = get_stratified_indices(getattr(test_ds, "targets", []), n_img, seed=42)
    loader = DataLoader(Subset(test_ds, indices), batch_size=32, shuffle=False)

    configs = [
        ("resnet50_ls005", "resnet50", ["best_resnet50_intel_seed0.pth"]),
        ("resnet50_ls000", "resnet50", ["best_resnet50_ls0_intel_seed0.pth"]),
        ("efficientnet_b0_ls005", "efficientnet_b0", ["best_efficientnet_b0_intel_seed0.pth"]),
        ("efficientnet_b0_ls000", "efficientnet_b0", ["best_efficientnet_b0_ls0_intel_seed0.pth"]),
        ("convnext_tiny_ls005", "convnext_tiny", ["best_convnext_tiny_intel_seed0.pth"]),
    ]
    curves: Dict[str, Any] = {}
    for cfg_name, m_name, cand in configs:
        ckpt = find_checkpoint(found, cand)
        if ckpt is None:
            curves[cfg_name] = {"status": "missing_checkpoint", "expected": cand}
            continue
        model = load_ckpt_into_model(build_model_fp32(m_name, class_names, pretrained=False), ckpt, device)
        loss_by_t = {str(t): [] for t in ts}
        acc_by_t = {str(t): [] for t in ts}
        for imgs, lbls in loader:
            imgs, lbls = imgs.to(device).float(), lbls.to(device)
            with torch.amp.autocast(device_type=device.type, enabled=False):
                inp = imgs.clone().requires_grad_(True)
                loss = F.cross_entropy(model(inp), lbls)
                model.zero_grad(set_to_none=True)
                loss.backward()
                g_sign = inp.grad.detach().sign()
            with torch.no_grad():
                for t in ts:
                    adv = torch.max(torch.min(imgs + (t / std) * g_sign, upper), lower)
                    logits = model(adv).float()
                    l_indiv = F.cross_entropy(logits, lbls, reduction="none").cpu().numpy()
                    c_indiv = (logits.argmax(dim=1) == lbls).float().cpu().numpy()
                    loss_by_t[str(t)].extend(l_indiv.tolist())
                    acc_by_t[str(t)].extend(c_indiv.tolist())
        curves[cfg_name] = {
            "status": "ok",
            "t_grid": ts,
            "mean_ce_loss": [round(float(np.mean(loss_by_t[str(t)])), 5) for t in ts],
            "median_ce_loss": [round(float(np.median(loss_by_t[str(t)])), 5) for t in ts],
            "accuracy": [round(float(np.mean(acc_by_t[str(t)])), 4) for t in ts],
        }
        del model
        torch.cuda.empty_cache()

    return {"unit_id": "rev1_job1_fgsm_loss_line", "num_eval_images": len(indices), "curves": curves}


def run_worker_queue(
    worker_id: int,
    gpu_id: int,
    units: List[Dict[str, Any]],
    found: Dict[str, Path],
    test_dir: Path,
    res_dir: Path,
    budget_sec: float,
    job_t0: float,
) -> None:
    device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
    eval_tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    test_ds = datasets.ImageFolder(root=str(test_dir), transform=eval_tf)
    class_names = test_ds.classes

    for u in units:
        uid = u["unit_id"]
        out_p = res_dir / f"{uid}.json"
        if out_p.is_file():
            print(f"[GPU{gpu_id}] SKIP {uid} (already exists)")
            continue
        if (time.perf_counter() - job_t0) > budget_sec:
            print(f"[GPU{gpu_id}] TIME GUARD reached before {uid}; stopping cleanly.")
            break

        t0 = time.perf_counter()
        kind = u["kind"]
        print(f"[GPU{gpu_id}] START {uid} ({kind})")
        try:
            if kind == "timm_swin_inspect":
                payload = run_timm_and_swin_gradient_cancel(found, test_ds, class_names, device, n_img=u["n_img"])
            elif kind == "fgsm_loss_line":
                payload = run_fgsm_loss_line(found, test_ds, class_names, device, n_img=u["n_img"])
            elif kind == "xai_multiseed":
                m_name, s = u["model"], u["seed"]
                if m_name == "clip_zeroshot":
                    model = build_model_fp32(m_name, class_names).to(device).float().eval()
                else:
                    ckpt = find_checkpoint(found, [f"best_{m_name}_intel_seed{s}.pth"])
                    if ckpt is None:
                        payload = {"unit_id": uid, "status": "missing_checkpoint", "model": m_name, "seed": s}
                        out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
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
                    act, grad = compute_cams_and_grads_fp32(model, m_name, x, pred)
                    cams = cams_from_act_grad(act, grad, methods, seed=1000 + i)
                    for m in methods:
                        mm = eval_ins_del_multimetric(model, x, cams[m], pred, steps=20)
                        res_m[m].append(round(mm["prob_blur_delta"], 5))
                payload = {
                    "unit_id": uid,
                    "status": "ok",
                    "model": m_name,
                    "seed": s,
                    "num_eval_images": len(idx),
                    "methods": {m: {"mean_delta_auc": round(float(np.mean(v)), 4), "std": round(float(np.std(v)), 4), "per_image": v} for m, v in res_m.items()},
                }
                del model
            elif kind == "postdef_multimetric":
                m_name, df_name, s = u["model"], u["defense"], u["seed"]
                cand_map = {
                    "pgd_at": [f"best_{m_name}_sac_beta0p0_intel_seed{s}.pth"],
                    "sac_b0p2": [f"best_{m_name}_sac_beta0p2_intel_seed{s}.pth"],
                    "trades": [f"best_{m_name}_trades_intel_seed{s}.pth"],
                    "mart": [f"best_{m_name}_mart_intel_seed{s}.pth"],
                }
                ckpt = find_checkpoint(found, cand_map[df_name])
                if ckpt is None:
                    payload = {"unit_id": uid, "status": "missing_checkpoint", "expected": cand_map[df_name]}
                    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
                    continue
                model = load_ckpt_into_model(build_model_fp32(m_name, class_names, pretrained=False), ckpt, device)
                idx = get_stratified_indices(test_ds.targets, u["n_img"], seed=42 + s)
                sub = DataLoader(Subset(test_ds, idx), batch_size=1, shuffle=False)
                agg_m: Dict[str, List[float]] = {}
                for i, (x, _) in enumerate(sub):
                    x = x.to(device).float()
                    with torch.no_grad():
                        pred = int(model(x).argmax(dim=1).item())
                    act, grad = compute_cams_and_grads_fp32(model, m_name, x, pred)
                    cam_vg = cams_from_act_grad(act, grad, ["vg_layercam"])["vg_layercam"]
                    mm = eval_ins_del_multimetric(model, x, cam_vg, pred, steps=20)
                    rd = eval_road_fp32(model, x, cam_vg, pred, seed=5000 + i)
                    for k, v in {**mm, **rd}.items():
                        agg_m.setdefault(k, []).append(round(float(v), 5))
                payload = {
                    "unit_id": uid,
                    "status": "ok",
                    "model": m_name,
                    "defense": df_name,
                    "seed": s,
                    "num_eval_images": len(idx),
                    "summary": {k: {"mean": round(float(np.mean(v)), 4), "std": round(float(np.std(v)), 4)} for k, v in agg_m.items()},
                    "per_image": agg_m,
                }
                del model
            elif kind == "extra_xai":
                m_name = u["model"]
                if m_name == "clip_zeroshot":
                    model = build_model_fp32(m_name, class_names).to(device).float().eval()
                else:
                    ckpt = find_checkpoint(found, [f"best_{m_name}_intel_seed0.pth"])
                    if ckpt is None:
                        payload = {"unit_id": uid, "status": "missing_checkpoint"}
                        out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
                        continue
                    model = load_ckpt_into_model(build_model_fp32(m_name, class_names, pretrained=False), ckpt, device)
                idx = get_stratified_indices(test_ds.targets, u["n_img"], seed=42)
                sub = DataLoader(Subset(test_ds, idx), batch_size=1, shuffle=False)
                t_layer, r_tf = get_target_layer(model, m_name)
                from pytorch_grad_cam import AblationCAM, FullGrad  # type: ignore
                from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget  # type: ignore

                ablation_cam = AblationCAM(model=model, target_layers=[t_layer], reshape_transform=r_tf, batch_size=32)
                fullgrad_ok = m_name in ("resnet50", "efficientnet_b0", "convnext_tiny")
                fullgrad_cam = FullGrad(model=model, target_layers=[], reshape_transform=r_tf) if fullgrad_ok else None

                res_extra: Dict[str, List[float]] = {"eigencam": [], "ablationcam": []}
                if fullgrad_ok:
                    res_extra["fullgrad"] = []
                notes = {}
                if m_name in ("clip_linear", "clip_zeroshot"):
                    res_extra["clip_grad_attn_proxy"] = []
                    notes["attention_rollout_chefer"] = "Evaluated gradient-weighted last-block token-norm proxy on isotropic 14x14 CLIP ViT-B/16; full multi-head raw attention weights require custom attn_weights hook in open_clip."
                elif m_name == "swin_tiny":
                    notes["attention_rollout_chefer"] = "Not directly applicable: Swin-Tiny uses shifted local 7x7 window partitions and hierarchical patch merging across stages rather than a fixed global token-to-token attention graph."
                else:
                    notes["attention_rollout_chefer"] = "Not applicable to convolutional backbones (no self-attention layers)."
                if not fullgrad_ok:
                    notes["fullgrad"] = "Not applicable: FullGrad aggregates convolutional bias gradients across Conv2d layers."

                for i, (x, _) in enumerate(sub):
                    x = x.to(device).float()
                    with torch.no_grad():
                        pred = int(model(x).argmax(dim=1).item())
                    act, grad = compute_cams_and_grads_fp32(model, m_name, x, pred)
                    ec = cams_from_act_grad(act, grad, ["eigencam"])["eigencam"]
                    res_extra["eigencam"].append(round(eval_ins_del_multimetric(model, x, ec, pred, steps=20)["prob_blur_delta"], 5))
                    ab_map = ablation_cam(input_tensor=x, targets=[ClassifierOutputTarget(pred)])[0]
                    res_extra["ablationcam"].append(round(eval_ins_del_multimetric(model, x, ab_map, pred, steps=20)["prob_blur_delta"], 5))
                    if fullgrad_cam is not None:
                        try:
                            fg_map = fullgrad_cam(input_tensor=x.detach().clone().requires_grad_(True), targets=[ClassifierOutputTarget(pred)])[0]
                            res_extra["fullgrad"].append(round(eval_ins_del_multimetric(model, x, fg_map, pred, steps=20)["prob_blur_delta"], 5))
                        except Exception as fg_e:
                            notes["fullgrad_error"] = str(fg_e)
                            fullgrad_cam = None
                    if m_name in ("clip_linear", "clip_zeroshot"):
                        # Signed element-wise |grad * act| token relevance proxy (Chefer-inspired positive relevance)
                        rel = np.sum(np.maximum(grad * act, 0.0), axis=0)
                        rel_map = _upsample_norm(rel)
                        res_extra["clip_grad_attn_proxy"].append(round(eval_ins_del_multimetric(model, x, rel_map, pred, steps=20)["prob_blur_delta"], 5))

                payload = {
                    "unit_id": uid,
                    "status": "ok",
                    "model": m_name,
                    "seed": 0,
                    "num_eval_images": len(idx),
                    "applicability_notes": notes,
                    "methods": {k: {"mean_delta_auc": round(float(np.mean(v)), 4), "std": round(float(np.std(v)), 4), "per_image": v} for k, v in res_extra.items() if len(v) > 0},
                }
                del model
            elif kind == "adebayo_all":
                m_name = u["model"]
                ckpt = find_checkpoint(found, [f"best_{m_name}_intel_seed0.pth"])
                if ckpt is None:
                    payload = {"unit_id": uid, "status": "missing_checkpoint"}
                    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
                    continue
                methods = ["gradcam", "gradcam++", "layercam", "hirescam", "xgradcam", "eigencam", "vg_layercam"]
                depths = {
                    "head_only": ("fc", "head"),
                    "top_stage": ("fc", "head", "layer4", "stages.3", "layers.3"),
                    "top2_stages": ("fc", "head", "layer4", "layer3", "stages.3", "stages.2", "layers.3", "layers.2"),
                    "full_random": None,
                }
                m_base = load_ckpt_into_model(build_model_fp32(m_name, class_names, pretrained=False), ckpt, device)
                idx = get_stratified_indices(test_ds.targets, u["n_img"], seed=42)
                sub = DataLoader(Subset(test_ds, idx), batch_size=1, shuffle=False)
                # Precompute base CAMs on N=100 images
                base_cams = []
                preds = []
                for x, _ in sub:
                    x = x.to(device).float()
                    with torch.no_grad():
                        pred = int(m_base(x).argmax(dim=1).item())
                    preds.append(pred)
                    act, grad = compute_cams_and_grads_fp32(m_base, m_name, x, pred)
                    base_cams.append({k: v.reshape(-1) for k, v in cams_from_act_grad(act, grad, methods).items()})
                del m_base

                depth_res: Dict[str, Any] = {}
                for d_name, keys in depths.items():
                    if keys is None:
                        m_rand = build_model_fp32(m_name, class_names, pretrained=False).to(device).float().eval()
                    else:
                        m_rand = load_ckpt_into_model(build_model_fp32(m_name, class_names, pretrained=False), ckpt, device)
                        set_seed(999)
                        for pn, p in m_rand.named_parameters():
                            if any(k in pn for k in keys):
                                nn.init.normal_(p, mean=0.0, std=0.02)
                    rhos = {m: [] for m in methods}
                    for i, (x, _) in enumerate(sub):
                        x = x.to(device).float()
                        act, grad = compute_cams_and_grads_fp32(m_rand, m_name, x, preds[i])
                        rc = cams_from_act_grad(act, grad, methods)
                        for m in methods:
                            v1, v2 = base_cams[i][m], rc[m].reshape(-1)
                            if np.std(v1) > 1e-7 and np.std(v2) > 1e-7:
                                rr = spearmanr(v1, v2)
                                rv = float(rr.statistic if hasattr(rr, "statistic") else rr[0])
                                rhos[m].append(0.0 if math.isnan(rv) else rv)
                            else:
                                rhos[m].append(0.0)
                    depth_res[d_name] = {m: {"mean_spearman": round(float(np.mean(v)), 4), "std": round(float(np.std(v)), 4)} for m, v in rhos.items()}
                    del m_rand
                    torch.cuda.empty_cache()

                payload = {"unit_id": uid, "status": "ok", "model": m_name, "num_eval_images": len(idx), "depths": depth_res}
            elif kind == "vg_ablation":
                m_name = u["model"]
                ckpt = find_checkpoint(found, [f"best_{m_name}_intel_seed0.pth"])
                if ckpt is None:
                    payload = {"unit_id": uid, "status": "missing_checkpoint"}
                    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
                    continue
                model = load_ckpt_into_model(build_model_fp32(m_name, class_names, pretrained=False), ckpt, device)
                idx = get_stratified_indices(test_ds.targets, u["n_img"], seed=42)
                sub = DataLoader(Subset(test_ds, idx), batch_size=1, shuffle=False)
                variants = ["layercam", "channel_gate_only", "vg_relu", "vg_abs", "vg_sq", "vg_ones"]
                res_v = {v: [] for v in variants}
                for x, _ in sub:
                    x = x.to(device).float()
                    with torch.no_grad():
                        pred = int(model(x).argmax(dim=1).item())
                    act, grad = compute_cams_and_grads_fp32(model, m_name, x, pred)
                    cams = cams_from_act_grad(act, grad, variants)
                    for v in variants:
                        res_v[v].append(round(eval_ins_del_multimetric(model, x, cams[v], pred, steps=20)["prob_blur_delta"], 5))
                payload = {
                    "unit_id": uid,
                    "status": "ok",
                    "model": m_name,
                    "num_eval_images": len(idx),
                    "variants": {k: {"mean_delta_auc": round(float(np.mean(v)), 4), "std": round(float(np.std(v)), 4), "per_image": v} for k, v in res_v.items()},
                }
                del model
            else:
                raise ValueError(f"Unknown unit kind: {kind}")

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
    p.add_argument("--budget_minutes", type=float, default=270.0)
    p.add_argument("--dry_run", action="store_true")
    args = p.parse_args()

    job_t0 = time.perf_counter()
    env_meta = print_system_header(args.budget_minutes)
    root, res_dir, ckpt_dir = get_dirs(args.out_root)
    found = discover_files(res_dir, ckpt_dir)
    _, test_dir = find_intel_dirs(args.data_dir)

    # Scale sample counts cleanly for dry_run vs full run
    n_ms = 12 if args.dry_run else 300
    n_pd = 12 if args.dry_run else 200
    n_ex = 12 if args.dry_run else 300
    n_ad = 12 if args.dry_run else 100
    n_ab = 12 if args.dry_run else 300
    n_fg = 12 if args.dry_run else 100

    queue: List[Dict[str, Any]] = [
        {"unit_id": "rev1_job1_timm_swin_inspection", "kind": "timm_swin_inspect", "n_img": n_pd},
        {"unit_id": "rev1_job1_fgsm_loss_line", "kind": "fgsm_loss_line", "n_img": n_fg},
    ]
    for m in ("convnext_tiny", "swin_tiny", "resnet50"):
        queue.append({"unit_id": f"rev1_job1_adebayo_all_{m}_seed0", "kind": "adebayo_all", "model": m, "n_img": n_ad})
    for m in ("swin_tiny", "convnext_tiny"):
        queue.append({"unit_id": f"rev1_job1_vg_ablation_{m}_seed0", "kind": "vg_ablation", "model": m, "n_img": n_ab})
    for m in ("convnext_tiny", "swin_tiny", "resnet50"):
        for df in ("pgd_at", "sac_b0p2", "trades", "mart"):
            queue.append({"unit_id": f"rev1_job1_postdef_multimetric_{m}_{df}_seed0", "kind": "postdef_multimetric", "model": m, "defense": df, "seed": 0, "n_img": n_pd})
    for m in ALL_SIX:
        queue.append({"unit_id": f"rev1_job1_extra_xai_{m}_seed0", "kind": "extra_xai", "model": m, "n_img": n_ex})
    for m in ALL_SIX:
        for s in (0, 1, 2):
            queue.append({"unit_id": f"rev1_job1_xai_multiseed_{m}_seed{s}", "kind": "xai_multiseed", "model": m, "seed": s, "n_img": n_ms})

    pending = [u for u in queue if not (res_dir / f"{u['unit_id']}.json").is_file()]
    est_min = len(pending) * 3.5 / max(1, min(2, torch.cuda.device_count()))
    print(f"[ESTIMATE] Pending units: {len(pending)}/{len(queue)} | Est. wall time on {max(1, torch.cuda.device_count())} GPU(s): ~{est_min:.0f} min (budget {args.budget_minutes:.0f} min)")

    n_gpus = min(2, torch.cuda.device_count()) if torch.cuda.is_available() else 0
    budget_sec = args.budget_minutes * 60.0

    if n_gpus == 2 and len(pending) > 1:
        mp.set_start_method("spawn", force=True)
        q0 = pending[0::2]
        q1 = pending[1::2]
        p0 = mp.Process(target=run_worker_queue, args=(0, 0, q0, found, test_dir, res_dir, budget_sec, job_t0))
        p1 = mp.Process(target=run_worker_queue, args=(1, 1, q1, found, test_dir, res_dir, budget_sec, job_t0))
        p0.start()
        p1.start()
        p0.join()
        p1.join()
    else:
        run_worker_queue(0, 0, pending, found, test_dir, res_dir, budget_sec, job_t0)

    # Write job manifest + zip outputs
    done_files = sorted(p.name for p in res_dir.glob("rev1_job1_*.json"))
    manifest = {
        "job_id": JOB_ID,
        "environment": env_meta,
        "total_units": len(queue),
        "completed_units": len(done_files),
        "files": done_files,
        "total_wall_minutes": round((time.perf_counter() - job_t0) / 60.0, 2),
    }
    (res_dir / "rev1_job1_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    zip_out = shutil.make_archive(str(root / "rev1_job1_results"), "zip", str(res_dir))
    print(f"\n[COMPLETE] Job 1 finished in {manifest['total_wall_minutes']} min -> {zip_out} ({len(done_files)} JSON files)")


if __name__ == "__main__":
    main()
