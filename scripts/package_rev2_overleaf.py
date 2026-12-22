#!/usr/bin/env python3
"""Package clean, self-contained Overleaf upload ZIPs for Revision-2."""
from __future__ import annotations

import re
import zipfile
from pathlib import Path

ROOT = Path(r"C:\Projects\explainable-scene-recognition")
PAPER = ROOT / "paper"


def build_zip(tex_name: str, zip_path: Path) -> None:
    tex = (PAPER / tex_name).read_text(encoding="utf-8")
    tables = sorted(set(re.findall(r"\\input\{(tables/[^}]+)\}", tex)))
    figs = sorted(set(re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex)))

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        # Always name main entry main.tex inside the zip for 1-click Overleaf compilation
        zf.write(PAPER / tex_name, arcname="main.tex")
        zf.write(PAPER / "references.bib", arcname="references.bib")
        for t in tables:
            p = PAPER / t
            assert p.is_file(), f"Missing table: {p}"
            zf.write(p, arcname=t)
        for f in figs:
            p = PAPER / f
            assert p.is_file(), f"Missing figure: {p}"
            zf.write(p, arcname=f)

    # Verify zip contents
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = set(zf.namelist())
        assert "main.tex" in names and "references.bib" in names
        for t in tables:
            assert t in names
        for f in figs:
            assert f in names
        print(
            f"CREATED: {zip_path.name} ({zip_path.stat().st_size / (1024*1024):.2f} MB) | "
            f"{len(names)} files (main.tex, references.bib, {len(tables)} tables, {len(figs)} figures)"
        )


def main() -> None:
    build_zip("main.tex", ROOT / "overleaf_neurocomputing_rev2.zip")
    build_zip("main_single_author.tex", ROOT / "overleaf_neurocomputing_rev2_single_author.zip")


if __name__ == "__main__":
    main()
