#!/usr/bin/env python3
r"""
Revision-2 Forensic Manuscript & Log Audit (`explainable-scene-recognition`).
Verifies:
1. Syncs `paper/main_single_author.tex` from `paper/main.tex`.
2. Abstract word count <= 200 words.
3. Zero banned phrases, zero generative-AI text, zero AI clichés, zero markdown leaks.
4. Zero internal code identifiers in prose or table captions.
5. Zero Adebayo binary 'pass' wording anywhere.
6. 100% BibTeX key resolution, \ref <-> \label integrity, figure/table file existence.
7. Balanced LaTeX braces, environments, $ math-mode parity, and ASCII/pdfLaTeX safety.
8. Zero-mismatch verification of 100+ numbers across all 15 tables & prose vs raw JSON logs.
9. Elsevier highlights.txt / highlights.md <= 85 chars per bullet (5 bullets).
10. Humanization & originality checks (transition spam check, verbatim n-gram repetition check).
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(r"C:\Projects\explainable-scene-recognition")
PAPER = ROOT / "paper"
TABLES = PAPER / "tables"
FIGURES = PAPER / "figures"
RES = ROOT / "results"


def sync_single_author(main_tex: str) -> None:
    sa = main_tex
    sa = sa.replace("pdfauthor={MD Matiur Rahman, Huanjie Tao}", "pdfauthor={MD Matiur Rahman}")
    sa = re.sub(
        r"\\author\[ntu\]\{MD Matiur Rahman\}.*?\\address\[nwpu\]\{[^\n]+\}",
        (
            r"\\author[ntu]{MD Matiur Rahman\\corref{cor1}}\n"
            r"\\ead{matiurrahman1353@gmail.com}\n"
            r"\\ead[url]{https://orcid.org/0009-0002-1525-2879}\n\n"
            r"\\cortext[cor1]{Corresponding author.}\n\n"
            r"\\address[ntu]{Department of Artificial Intelligence and Computer Science, Nantong University, Jiangsu, China}"
        ),
        sa,
        flags=re.S,
    )
    sa = re.sub(
        r"\\section\*\{CRediT authorship contribution statement\}\n.*?\n\n",
        (
            r"\\section*{CRediT authorship contribution statement}\n"
            r"\\textbf{MD Matiur Rahman:} Conceptualization, Methodology, Software, Validation, "
            r"Formal analysis, Investigation, Data curation, Visualization, Writing -- original draft, "
            r"Writing -- review \\& editing.\n\n"
        ),
        sa,
        flags=re.S,
    )
    (PAPER / "main_single_author.tex").write_text(sa, encoding="utf-8")


def strip_latex_for_words(s: str) -> str:
    s = re.sub(r"\\textbf\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\emph\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\[a-zA-Z]+", " ", s)
    s = re.sub(r"[\{\}\$\\%]", "", s)
    s = s.replace("---", " ").replace("--", " ")
    return s


def check_abstract(main_tex: str, errors: List[str]) -> int:
    m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", main_tex, flags=re.S)
    if not m:
        errors.append("Abstract environment missing!")
        return -1
    raw = m.group(1).strip()
    words = [w for w in re.split(r"\s+", strip_latex_for_words(raw).strip()) if w]
    if len(words) > 200:
        errors.append(f"Abstract exceeds 200 words: {len(words)} words")
    return len(words)


def check_banned_and_style(text_map: Dict[str, str], errors: List[str], warnings: List[str]) -> None:
    banned_patterns = [
        (r"66\s*[x×]|66\\times", "Banned '66x' claim"),
        (r"\+3\.20\s*(?:pp|percentage)", "Banned '+3.20 pp' NWPU overclaim"),
        (r"bimodal\s+phase\s+transition", "Banned 'bimodal phase transition' wording"),
        (r"36/36", "Banned '36/36' hype wording"),
        (r"no\s+evidence\s+of\s+gradient\s+masking", "Banned 'no evidence of gradient masking' claim"),
        (r"generative\s+ai|ai-assisted|google\s+gemini|antigravity", "Forbidden Generative AI / LLM mention"),
        (r"67\.00%.*?32\.40%|32\.40%.*?67\.00%", "Banned single-seed '67% vs 32%' abstract/headline claim"),
        (r"\*\*[^*]+\*\*", "Accidental Markdown bold (**...**) inside LaTeX"),
        (r"(?<!`)`(?!`)[^`\n]+(?<!`)`(?!`)", "Accidental single-backtick Markdown code span inside LaTeX"),
        (r"tulla2025phishing|apedo2025crack|tao2023smoke|tao2024hierarchical", "Removed tangential self-citation still referenced"),
    ]
    ai_cliches = [
        r"\bdelve[sd]?\b", r"\btapestry\b", r"\btestament\b", r"\bparadigm\s+shift\b",
        r"\bmeticulously\b", r"\bpivotal\b", r"\bholistic\b", r"\bseamless(?:ly)?\b",
        r"\bsheds?\s+light\b", r"\bcrucial(?:ly)?\b", r"\bunderscor(?:e|es|ed|ing)\b",
        r"\bleverag(?:e|es|ed|ing)\b", r"\bharness(?:es|ed|ing)?\b", r"\brealm\b",
    ]
    code_ids_prose = [
        r"\bvg_relu\b", r"\bvg_abs\b", r"\bvg_sq\b", r"\bvg_ones\b", r"\bchannel_gate_only\b",
        r"\bhead_only\b", r"\btop_stage\b", r"\btop2_stages\b", r"\bfull_random\b",
        r"\bsac_b0p2\b", r"\bpgd_at\b", r"\bS6\b", r"\bS5\b", r"\bS4\b", r"\bS1\b",
        r"\bnorm1\b", r"\bblock_out\b", r"\bfinal_norm\b", r"\bshift_size\b",
        r"\bautocast\b", r"\bstate_dict\b",
    ]

    for fname, content in text_map.items():
        prose = re.sub(r"\\(?:label|ref|input|includegraphics|bibliography|cite)\{[^}]*\}", "", content)
        prose_no_tt = re.sub(r"\\texttt\{[^}]*\}", "", prose)

        for pat, desc in banned_patterns:
            for m in re.finditer(pat, content, flags=re.I | re.S):
                if "32.40" in desc and fname in ("main.tex", "main_single_author.tex"):
                    pos = m.start()
                    intro_end = content.find(r"\section{Related Work}")
                    concl_start = content.find(r"\section{Conclusion}")
                    if intro_end < pos < concl_start:
                        continue
                errors.append(f"[{fname}] {desc}: '{m.group(0)[:80]}'")

        for pat in ai_cliches:
            for m in re.finditer(pat, prose_no_tt, flags=re.I):
                warnings.append(f"[{fname}] AI-cliché check: '{m.group(0)}'")

        for pat in code_ids_prose:
            for m in re.finditer(pat, prose):
                errors.append(f"[{fname}] Code identifier leaked into prose/table: '{m.group(0)}'")

        for line_no, line in enumerate(content.splitlines(), 1):
            if "adebayo" in line.lower() and re.search(r"\bpass(?:es|ed|ing)?\b", line, flags=re.I):
                errors.append(f"[{fname}:{line_no}] Adebayo 'pass' wording found: {line.strip()[:90]}")


def check_humanization(main_tex: str, warnings: List[str]) -> Dict[str, int]:
    # Strip preamble, tables, equations, and bibliography to inspect body prose
    body = main_tex[main_tex.find(r"\section{Introduction}"):main_tex.find(r"\bibliographystyle")]
    body = re.sub(r"\\begin\{table\*?\}.*?\\end\{table\*?\}", " ", body, flags=re.S)
    body = re.sub(r"\\begin\{equation\}.*?\\end\{equation\}", " ", body, flags=re.S)
    body = re.sub(r"\\begin\{align\}.*?\\end\{align\}", " ", body, flags=re.S)
    clean = strip_latex_for_words(body).lower()
    stats = {
        "moreover": len(re.findall(r"\bmoreover\b", clean)),
        "furthermore": len(re.findall(r"\bfurthermore\b", clean)),
        "additionally": len(re.findall(r"\badditionally\b", clean)),
        "notably": len(re.findall(r"\bnotably\b", clean)),
        "importantly": len(re.findall(r"\bimportantly\b", clean)),
    }
    for k, v in stats.items():
        if v > 2:
            warnings.append(f"[main.tex] High robotic-transition count: '{k}' used {v} times")
    # Check duplicate 14-word prose shingles (excluding boilerplate captions)
    words = re.findall(r"[a-z]+", clean)
    shingles = Counter(" ".join(words[i:i+14]) for i in range(max(0, len(words) - 14)))
    dups = [(s, c) for s, c in shingles.items() if c >= 2 and "table" not in s and "fig" not in s]
    stats["dup_14grams"] = len(dups)
    if dups:
        warnings.append(f"[main.tex] {len(dups)} repeated 14-word prose shingles found (sample: '{dups[0][0]}')")
    return stats


def check_latex_integrity(main_tex: str, included_tables: Dict[str, str], errors: List[str]) -> None:
    full_tex = main_tex + "\n" + "\n".join(included_tables.values())

    bib_text = (PAPER / "references.bib").read_text(encoding="utf-8")
    bib_keys = set(re.findall(r"@\w+\{([^,\s]+),", bib_text))
    cited_keys = set()
    for m in re.finditer(r"\\cite\{([^}]+)\}", full_tex):
        for k in m.group(1).split(","):
            if k.strip():
                cited_keys.add(k.strip())
    missing_bib = sorted(cited_keys - bib_keys)
    if missing_bib:
        errors.append(f"Missing BibTeX keys: {missing_bib}")

    labels = set(re.findall(r"\\label\{([^}]+)\}", full_tex))
    refs = set(re.findall(r"\\ref\{([^}]+)\}", full_tex))
    missing_refs = sorted(refs - labels)
    if missing_refs:
        errors.append(f"Unresolved \\ref labels: {missing_refs}")

    figs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", full_tex)
    for f in figs:
        if not (PAPER / f).is_file():
            errors.append(f"Missing figure file: {PAPER / f}")

    for fname, content in [("main.tex", main_tex)] + list(included_tables.items()):
        clean_lines = []
        for ln_no, ln in enumerate(content.splitlines(), 1):
            ln_nc = re.sub(r"(?<!\\)%.*", "", ln)
            bad_chars = [ch for ch in ln_nc if ord(ch) > 127]
            if bad_chars:
                errors.append(f"[{fname}:{ln_no}] Non-ASCII characters found: {set(bad_chars)}")
            clean_lines.append(ln_nc)
        clean = "\n".join(clean_lines)
        clean_esc = clean.replace(r"\{", "").replace(r"\}", "").replace(r"\$", "")
        if clean_esc.count("{") != clean_esc.count("}"):
            errors.append(f"[{fname}] Unbalanced braces: {{={clean_esc.count('{')} vs }}={clean_esc.count('}')}")
        dollars = re.findall(r"\$\$|\$", clean_esc)
        single_dollars = [d for d in dollars if d == "$"]
        if len(single_dollars) % 2 != 0:
            errors.append(f"[{fname}] Odd number of inline $ math delimiters ({len(single_dollars)})")
        begins = re.findall(r"\\begin\{([^}]+)\}", clean)
        ends = re.findall(r"\\end\{([^}]+)\}", clean)
        if sorted(begins) != sorted(ends):
            errors.append(f"[{fname}] Mismatched \\begin/\\end environments")


def check_numbers_against_logs(main_tex: str, included_tables: Dict[str, str], errors: List[str]) -> List[Tuple[str, bool]]:
    ms = json.loads((RES / "rev2_master_summary.json").read_text(encoding="utf-8"))
    loc = json.loads((RES / "rev2_p2_local_reanalysis.json").read_text(encoding="utf-8"))
    p2e = json.loads((RES / "rev2_p2e_swin_4stage_sign_cancel_seed0.json").read_text(encoding="utf-8"))["stages"]
    s8 = json.loads((RES / "s8_sun397_summary.json").read_text(encoding="utf-8"))
    s4 = json.loads((RES / "s4_sac_summary.json").read_text(encoding="utf-8"))["aggregated"]
    s6 = json.loads((RES / "s6_defended_autoattack_summary.json").read_text(encoding="utf-8"))["aggregated"]
    vg_sw = json.loads((RES / "rev1_job1_vg_ablation_swin_tiny_seed0.json").read_text(encoding="utf-8"))["variants"]
    vg_cn = json.loads((RES / "rev1_job1_vg_ablation_convnext_tiny_seed0.json").read_text(encoding="utf-8"))["variants"]
    full = main_tex + "\n" + "\n".join(included_tables.values())

    checks: List[Tuple[str, str]] = []

    # 1. P1 Official Standard AutoAttack (all 12 seeds + means/SDs + paired p-values + Set A Seed 0)
    for mk in ("convnext_tiny", "swin_tiny"):
        for df in ("pgd_at", "sac_b0p2"):
            d = ms["p1_official_aa_and_apgd100"]["p1_3seed"][mk][df]
            checks.append((f"P1 {mk} {df} mean±SD", f"{d['mean_official_aa']:.2f} \\pm {d['sd_official_aa']:.2f}"))
            for s_i, sv in enumerate(d["per_seed_official_aa"]):
                checks.append((f"P1 {mk} {df} seed{s_i}", f"{sv:.2f}"))
            checks.append((f"P1 {mk} {df} apgd100 mean", f"{d['mean_apgd100']:.2f}"))
        checks.append((f"P1 {mk} paired p", f"p={loc['priority1_official_aa_3seed_paired_t'][mk]['p_two_sided']:.3f}"))
    for k, d in ms["p1_official_aa_and_apgd100"]["set_a_seed0"].items():
        checks.append((f"Set A {k} Official AA", f"{d['official_aa']:.2f}"))
        checks.append((f"Set A {k} APGD-100", f"{d['apgd100']:.2f}"))

    # 2. P2(a) 3-seed Multi-metric XAI (all 6 configs x top methods across Prob-Blur, Logit-Blur, Prob-Mean, ROAD-Prob)
    for mk in ("convnext_tiny", "swin_tiny", "resnet50", "efficientnet_b0", "clip_linear", "clip_zeroshot"):
        for mt in ("gradcam", "hirescam", "layercam", "vg_layercam", "eigencam", "ablationcam"):
            md = ms["p2a_multimetric_xai"][mk]["methods"][mt]
            checks.append((f"P2a {mk} {mt} Prob-Blur", f"{md['prob_blur_mean']:+.4f}"))
            checks.append((f"P2a {mk} {mt} ROAD-Prob", f"{md['road_prob_mean']:+.4f}"))

    # 3. P2(b) Swin fairer hooks + Stage-4 Chefer/Rollout + CLIP |A| gate
    for hk, hv in ms["p2b_swin_hooks_and_clip"]["p2b_hooks"].items():
        checks.append((f"P2b {hk} gradcam", f"{hv['gradcam']:+.4f}"))
        checks.append((f"P2b {hk} vg_layercam", f"{hv['vg_layercam']:+.4f}"))
    checks.append(("P2b Stage-4 Rollout", f"{ms['p2b_swin_hooks_and_clip']['p2b_attention']['rollout_prob_blur']:+.4f}"))
    checks.append(("P2b Stage-4 Chefer", f"{ms['p2b_swin_hooks_and_clip']['p2b_attention']['chefer_prob_blur']:+.4f}"))
    checks.append(("P2b Stage-4 Chefer ROAD", f"{ms['p2b_swin_hooks_and_clip']['p2b_attention']['chefer_road_prob']:+.4f}"))
    checks.append(("CLIP |A| gate", f"{ms['p2b_swin_hooks_and_clip']['clip_gate']['vg_abs']:+.4f}"))

    # 4. P2(e) 4-stage sign cancellation
    for sk in ("stage1_norm1", "stage1_block_out", "stage2_norm1", "stage3_norm1", "stage4_norm1", "stage4_block_out"):
        checks.append((f"P2e {sk} C_ch", f"{p2e[sk]['sign_cancellation']['c_ch']['mean']:.3f}"))
        checks.append((f"P2e {sk} Grad-CAM", f"{p2e[sk]['methods']['gradcam']['summary']['prob_blur_delta']['mean']:+.4f}"))

    # 5. P2(d) 4-depth Adebayo
    for mk in ("resnet50", "convnext_tiny", "swin_tiny"):
        for dk in ("head_only", "top_stage", "top2_stages", "full_random"):
            v = ms["p2d_adebayo_4depth"][mk][dk]["vg_layercam"][0]
            checks.append((f"P2d {mk} {dk} VG", f"{v:+.3f}"))

    # 6. P2(c) Post-defense multi-probes (Set F + Set A)
    for mk, probes in [("convnext_tiny", ("vg_layercam", "gradcam")), ("swin_tiny", ("vg_layercam", "gradcam_final_norm"))]:
        for df in ("pgd_at", "sac_b0p2", "trades", "mart"):
            for pr in probes:
                pd = ms["p2c_postdef_multiprobes"][mk][df][pr]
                checks.append((f"P2c {mk} {df} {pr} Prob-Blur", f"{pd['prob_blur'][0]:+.4f}"))
                checks.append((f"P2c {mk} {df} {pr} ROAD", f"{pd['road_prob'][0]:+.4f}"))
                checks.append((f"P2c {mk} {df} {pr} IoU", f"{pd['top20_iou'][0]:.4f}"))

    # 7. Set A ResNet-50 seed-level paired t-tests & S4 values
    checks.append(("ResNet SAC Cosine p", f"p={loc['defended_intel_per_seed_and_seed_level']['resnet50'][0]['seed_level_paired_t']['p_two_sided']:.4f}"))
    checks.append(("ResNet SAC Spearman p", f"p={loc['defended_intel_per_seed_and_seed_level']['resnet50'][1]['seed_level_paired_t']['p_two_sided']:.4f}"))
    checks.append(("ResNet SAC IoU p", f"p={loc['defended_intel_per_seed_and_seed_level']['resnet50'][2]['seed_level_paired_t']['p_two_sided']:.4f}"))
    checks.append(("S4 ConvNeXt PGD IoU SD", f"{s4['convnext_tiny']['beta_0.0']['vg_cam_top20_iou']['std']:.4f}"))
    checks.append(("S4 ConvNeXt SAC IoU SD", f"{s4['convnext_tiny']['beta_0.2']['vg_cam_top20_iou']['std']:.4f}"))

    # 8. S6 Reduced AA + Frontier + ALP
    checks.append(("S6 ConvNeXt TRADES Red AA", f"{s6['convnext_tiny']['trades']['autoattack_ensemble_accuracy']['mean']*100:.2f}"))
    checks.append(("S6 Swin PGD-AT Red AA", f"{s6['swin_tiny']['pgd_at']['autoattack_ensemble_accuracy']['mean']*100:.2f}"))
    checks.append(("ALP Clean", f"{ms['frontier_lower_beta_and_alp']['alp']['clean_mean']:.2f}"))
    checks.append(("ALP PGD-10", f"{ms['frontier_lower_beta_and_alp']['alp']['pgd10_mean']:.2f}"))

    # 9. SUN397 & NWPU-RESISC45 + CLIP recheck + VG ablation
    checks.append(("SUN397 CLIP Linear Clean", f"{s8['train']['clip_linear']['clean_acc']['mean']*100:.2f}"))
    checks.append(("SUN397 ConvNeXt PGD-AT PGD-10", f"{s8['sac']['convnext_tiny']['beta_0.0']['pgd10_003']['mean']*100:.2f}"))
    checks.append(("SUN397 ConvNeXt SAC PGD-10", f"{s8['sac']['convnext_tiny']['beta_0.1']['pgd10_003']['mean']*100:.2f}"))
    checks.append(("NWPU CLIP aerial 7-prompt", f"{ms['nwpu_clip_recheck']['zs_aerial7']:.2f}"))
    checks.append(("NWPU CLIP PyTorch LP", f"{ms['nwpu_clip_recheck']['lp_pytorch_mean']:.2f}"))
    checks.append(("NWPU CLIP LogReg LP", f"{ms['nwpu_clip_recheck']['lp_logreg_mean']:.2f}"))
    checks.append(("NWPU ConvNeXt def paired p", f"p={loc['nwpu_defenses_3seed_paired_t']['convnext_tiny']['pgd10_003']['p_two_sided']:.3f}"))
    checks.append(("NWPU Swin def paired p", f"p={loc['nwpu_defenses_3seed_paired_t']['swin_tiny']['pgd10_003']['p_two_sided']:.3f}"))
    for k in ("vg_relu", "channel_gate_only", "layercam"):
        checks.append((f"VG abl Swin {k}", f"{vg_sw[k]['mean_delta_auc']:+.4f}"))
        checks.append((f"VG abl ConvNeXt {k}", f"{vg_cn[k]['mean_delta_auc']:+.4f}"))

    results = []
    for label, needle in checks:
        ok = (needle in full) or (needle.replace(" \\pm ", "\\pm") in full)
        results.append((label, ok))
        if not ok:
            errors.append(f"Number mismatch / missing in manuscript+tables: {label} (expected '{needle}')")
    return results


def check_highlights(errors: List[str]) -> List[Tuple[str, int]]:
    hl = [ln.strip() for ln in (PAPER / "highlights.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(hl) != 5:
        errors.append(f"highlights.txt should have 5 bullets, found {len(hl)}")
    out = []
    for ln in hl:
        text = ln[2:].strip() if ln.startswith("- ") else ln
        out.append((text, len(text)))
        if len(text) > 85:
            errors.append(f"Highlight exceeds 85 chars ({len(text)}): {text}")
    return out


def main() -> int:
    errors: List[str] = []
    warnings: List[str] = []

    main_tex = (PAPER / "main.tex").read_text(encoding="utf-8")
    sync_single_author(main_tex)
    sa_tex = (PAPER / "main_single_author.tex").read_text(encoding="utf-8")

    tab_paths = re.findall(r"\\input\{(tables/[^}]+)\}", main_tex)
    included_tables: Dict[str, str] = {}
    for tp in tab_paths:
        p = PAPER / tp
        if not p.is_file():
            errors.append(f"Missing included table file: {p}")
        else:
            included_tables[tp] = p.read_text(encoding="utf-8")

    text_map = {
        "main.tex": main_tex,
        "main_single_author.tex": sa_tex,
        "cover_letter.tex": (PAPER / "cover_letter.tex").read_text(encoding="utf-8"),
        "highlights.txt": (PAPER / "highlights.txt").read_text(encoding="utf-8"),
        "highlights.md": (PAPER / "highlights.md").read_text(encoding="utf-8"),
    }
    text_map.update(included_tables)

    abs_words = check_abstract(main_tex, errors)
    check_banned_and_style(text_map, errors, warnings)
    human_stats = check_humanization(main_tex, warnings)
    check_latex_integrity(main_tex, included_tables, errors)
    num_checks = check_numbers_against_logs(main_tex, included_tables, errors)
    hl_checks = check_highlights(errors)

    n_tabs = len(re.findall(r"\\begin\{table\*?\}", main_tex + "\n" + "\n".join(included_tables.values())))
    n_figs = len(re.findall(r"\\begin\{figure\*?\}", main_tex))

    print("=" * 72)
    print("REVISION-2 FORENSIC MANUSCRIPT AUDIT (FULL SUITE)")
    print("=" * 72)
    print(f"Abstract word count : {abs_words} / 200 max")
    print(f"Active tables       : {n_tabs} (1 inline + {len(included_tables)} included)")
    print(f"Active figures      : {n_figs}")
    print(f"Number checks       : {sum(1 for _, ok in num_checks if ok)} / {len(num_checks)} EXACT MATCH")
    print(f"Humanization stats  : {human_stats}")
    print(f"Highlights bullets  : {len(hl_checks)} (max len = {max(c for _, c in hl_checks)} / 85 chars)")
    print(f"Warnings            : {len(warnings)}")
    for w in warnings:
        print(f"  WARN: {w}")
    print(f"Hard errors         : {len(errors)}")
    for e in errors:
        print(f"  ERR : {e}")
    print("=" * 72)
    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main())
