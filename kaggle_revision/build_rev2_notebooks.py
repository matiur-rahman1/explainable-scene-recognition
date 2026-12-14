#!/usr/bin/env python3
"""Packages Revision-2 Priority 1 Kaggle job script into two <= 8h dual-T4 .ipynb notebooks."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent

REV2_P1_JOBS = [
    (
        "rev2_p1a_convnext_s01",
        "rev2_p1_official_aa_3seeds",
        "Revision-2 Priority 1A — Audited Official AutoAttack (ConvNeXt-Tiny Seeds 0 & 1 + Seed-0 Diagnostic, ~5.5–7.4 h)",
        "!pip install -q timm==1.0.30 kagglehub git+https://github.com/fra31/auto-attack.git",
        "--preset p1a --budget_minutes 460",
        "rev2_p1a_results.zip",
        (
            "- Dataset: **Intel Image Classification** (`puneet6060/intel-image-classification`)\n"
            "- Notebook: **notebook12b3779eb4** (S1 clean ConvNeXt-Tiny checkpoints, seeds 0–2)\n"
            "- Notebook: **rev1-job2-s6-val-beta** (Job 2 Seed-0 FP32 defended checkpoints for exact audit)\n"
        ),
    ),
    (
        "rev2_p1b_convnext_s2_swin_s012",
        "rev2_p1_official_aa_3seeds",
        "Revision-2 Priority 1B — Audited Official AutoAttack (ConvNeXt-Tiny Seed 2 + Swin-Tiny Seeds 0, 1, 2, ~5.0–6.5 h)",
        "!pip install -q timm==1.0.30 kagglehub git+https://github.com/fra31/auto-attack.git",
        "--preset p1b --budget_minutes 460",
        "rev2_p1b_results.zip",
        (
            "- Dataset: **Intel Image Classification** (`puneet6060/intel-image-classification`)\n"
            "- Notebook: **notebook12b3779eb4** (S1 clean ConvNeXt-Tiny checkpoints, seeds 0–2)\n"
            "- Notebook: **notebook04eeb49274** (S1 clean Swin-Tiny checkpoints, seeds 0–2)\n"
            "- Notebook: **rev1-job2-s6-val-beta** (Job 2 Seed-0 FP32 defended checkpoints for exact audit)\n"
        ),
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


def main() -> None:
    for nb_stem, py_stem, title, pip_cmd, run_flags, zip_name, inputs_md in REV2_P1_JOBS:
        py_src = (ROOT / f"{py_stem}.py").read_text(encoding="utf-8")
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
                    "- Persistence: **Files only** (use **Save Version -> Save & Run All**)\n\n"
                    "**Inputs to Attach (+ Add Input):**\n"
                    f"{inputs_md}\n"
                    f"**Output to Download:** `/kaggle/working/{zip_name}` (< 1 MB; extract into repo `results/`)\n",
                ),
                make_cell(
                    "code",
                    "# Cell 1: Pinned dependency installation & hardware/environment verification\n"
                    f"{pip_cmd}\n"
                    "!nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv\n"
                    "!free -h\n"
                    "!df -h /kaggle/working /tmp\n"
                    "import torch, timm, autoattack\n"
                    "print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| GPUs:', torch.cuda.device_count(), '| timm:', timm.__version__)\n"
                    "print('AutoAttack:', autoattack.__file__)\n",
                ),
                make_cell(
                    "code",
                    f"%%writefile /kaggle/working/{py_stem}.py\n{py_src}",
                ),
                make_cell(
                    "code",
                    "# Cell 3: Execute resumable dual-T4 Priority 1 verification (strict FP32)\n"
                    f"!python3 /kaggle/working/{py_stem}.py {run_flags}\n",
                ),
                make_cell(
                    "code",
                    "# Cell 4: Verify output zip & print per-seed summary\n"
                    "import glob, json, os\n"
                    "for p in sorted(glob.glob('/kaggle/working/rev2_*.zip')):\n"
                    "    print(f'DOWNLOAD READY: {p} ({os.path.getsize(p)/1024:.1f} KB)')\n"
                    "for sp in sorted(glob.glob('/kaggle/working/results/rev2_p1_summary_*.json')):\n"
                    "    print('\\n=== SUMMARY:', os.path.basename(sp), '===')\n"
                    "    print(json.dumps(json.load(open(sp))['aggregated'], indent=2))\n",
                ),
            ],
        }
        out_nb = ROOT / f"{nb_stem}.ipynb"
        out_nb.write_text(json.dumps(nb, indent=2), encoding="utf-8")
        print(f"BUILT NOTEBOOK: {out_nb.name} ({out_nb.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
