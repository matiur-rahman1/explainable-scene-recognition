#!/usr/bin/env python3
"""Packages each self-contained Kaggle Job script (job1..job5.py) into a ready-to-upload Kaggle .ipynb notebook."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent

JOBS = [
    (
        "job1_eval_diagnostics",
        "Revision-1 — Kaggle Job 1: Evaluation-Only Mechanistic & Multi-Metric XAI Suite (~2–3 h)",
        "!pip install -q timm==1.0.30 open-clip-torch==4.2.2 grad-cam==1.5.5 kagglehub",
        "--budget_minutes 270",
    ),
    (
        "job1b_complete_xai",
        "Revision-1 — Kaggle Job 1B: Complete Remaining 13 Job 1 XAI Units (Pure-PyTorch Ablation/FullGrad/CLIP Rollout + Multi-Seed, ~35–45 min)",
        "!pip install -q timm==1.0.30 open-clip-torch==4.2.2 kagglehub",
        "--budget_minutes 120",
    ),
    (
        "job2_complete_s6_and_val_beta",
        "Revision-1 — Kaggle Job 2: Complete 3-Seed S6 + 12/12 Post-Defense ROAD/Logit/Mean + Val-Only Beta + FP32 Ckpts for Job 4 (~3.5–4.5 h)",
        "!pip install -q timm==1.0.30 kagglehub",
        "--budget_minutes 450",
    ),
    (
        "job3_trades_mart_frontier",
        "Revision-1 — Kaggle Job 3: TRADES & MART Beta Frontier Sweep (~6–7.5 h)",
        "!pip install -q timm==1.0.30 kagglehub",
        "--budget_minutes 450",
    ),
    (
        "job4_official_autoattack",
        "Revision-1 — Kaggle Job 4: Official `autoattack` Standard Suite (ConvNeXt-Tiny + Swin-Tiny, N=500)",
        "!pip install -q timm==1.0.30 kagglehub git+https://github.com/fra31/auto-attack.git",
        "--budget_minutes 420",
    ),
    (
        "job4b_swin_official_aa",
        "Revision-1 — Kaggle Job 4B: Official `autoattack` Standard Suite (Swin-Tiny 4/4 Seed 0, ~4.5–5.5 h)",
        "!pip install -q timm==1.0.30 kagglehub git+https://github.com/fra31/auto-attack.git",
        "--models swin_tiny --budget_minutes 420",
    ),
    (
        "job5_extra_dataset_and_alp",
        "Revision-1 — Kaggle Job 5 (Lowest Priority): Extra Scene Dataset (NWPU-RESISC45/AID/MIT-67) + ALP (~6–7.5 h)",
        "!pip install -q timm==1.0.30 open-clip-torch==4.2.2 kagglehub",
        "--budget_minutes 450",
    ),
]


def make_cell(cell_type: str, source: str):
    lines = source.splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines[-1] += "\n"
    cell = {"cell_type": cell_type, "metadata": {}, "source": lines}
    if cell_type == "code":
        cell["execution_count"] = None
        cell["outputs"] = []
    return cell


def main():
    for stem, title, pip_cmd, run_flags in JOBS:
        src_stem = "job4_official_autoattack" if stem == "job4b_swin_official_aa" else stem
        py_src = (ROOT / f"{src_stem}.py").read_text(encoding="utf-8")
        nb = {
            "nbformat": 4,
            "nbformat_minor": 5,
            "metadata": {
                "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                "language_info": {"name": "python", "version": "3.11.0"},
            },
            "cells": [
                make_cell(
                    "markdown",
                    f"# {title}\n\n"
                    "**Kaggle Settings Required:**\n"
                    "- Accelerator: **GPU T4 x2**\n"
                    "- Internet: **ON**\n"
                    "- Persistence: **Files only** (or Save & Run All background version)\n"
                    "- See `README_KAGGLE.md` in the repository for exact datasets to attach.\n",
                ),
                make_cell(
                    "code",
                    f"# Cell 1: Pinned dependency installation & hardware/environment verification\n"
                    f"{pip_cmd}\n"
                    "!nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv\n"
                    "!free -h\n"
                    "!df -h /kaggle/working /tmp\n"
                    "import torch, timm\n"
                    "print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| GPUs:', torch.cuda.device_count(), '| timm:', timm.__version__)\n",
                ),
                make_cell(
                    "code",
                    f"%%writefile /kaggle/working/{stem}.py\n{py_src}",
                ),
                make_cell(
                    "code",
                    f"# Cell 3: Execute resumable dual-T4 job (strict FP32)\n"
                    f"!python3 /kaggle/working/{stem}.py {run_flags}\n",
                ),
                make_cell(
                    "code",
                    "# Cell 4: Verify output archive ready for download\n"
                    "import glob, os\n"
                    "for p in sorted(glob.glob('/kaggle/working/rev1_job*.zip')):\n"
                    "    print(f'DOWNLOAD READY: {p} ({os.path.getsize(p)/(1024**2):.2f} MB)')\n",
                ),
            ],
        }
        out_nb = ROOT / f"{stem}.ipynb"
        out_nb.write_text(json.dumps(nb, indent=2), encoding="utf-8")
        print(f"BUILT NOTEBOOK: {out_nb.name} ({out_nb.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
