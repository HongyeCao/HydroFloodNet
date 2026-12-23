#!/usr/bin/env python3
"""Stage V4-4B: Build Flat Elsevier Editorial Manager Package & Open-Science Release Archive.

Creates:
  1. `deliverables/elsevier_submission_flat/` (strictly 0 subdirectories):
       - `manuscript_flat.tex` & compiled `manuscript_flat.pdf` (all 338 VFour macros & tab01-tab07 inlined)
       - `manuscript_double_blind.tex` & compiled `manuscript_double_blind.pdf` (strictly anonymized; 0 leaks)
       - `Figure_01.pdf` .. `Figure_16.pdf` (exact 1-to-1 copy of Fig01.pdf .. Fig16.pdf)
       - `Graphical_Abstract.pdf`
       - `references.bib` (79 live Crossref HTTP-200 verified entries)
       - `Highlights.txt` (4 bullets, <= 85 chars each)
       - `Title_Page.tex` / `.pdf`
       - `Cover_Letter_RSE.tex` / `.pdf` (explicit Hybrid / Subscription non-OA)
       - `Cover_Letter_ISPRS.tex` / `.pdf`
       - `Declaration_of_Interest.tex` / `.pdf`
       - `Supplementary_Information.pdf` (fresh compiled SI.pdf)
       - `Source_Data.xlsx` (35-sheet source data)
  2. `deliverables/elsevier_editable_source.zip`
  3. Refreshed `deliverables/release_package/` (with `v4_3_frozen_models_manifest.json` & `SHA256SUMS.txt`)
     and `deliverables/release_package_code_and_ledgers.zip`
  4. Updated `deliverables/EM_Upload_Checklist.md` & `deliverables/Suggested_Reviewers_Verified.md`
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path("/mnt/e/rse_hydro_flood_mapping")
MS_DIR = ROOT / "manuscript"
FIG_DIR = ROOT / "outputs" / "figures"
TABLES_DIR = ROOT / "outputs" / "tables"
DELIV_DIR = ROOT / "deliverables"
FLAT_DIR = DELIV_DIR / "elsevier_submission_flat"
REL_DIR = DELIV_DIR / "release_package"

V4_TITLE = (
    "Observation-reliability-gated hydro-terrain graph learning for "
    "cross-event flood mapping with Sentinel-1 and Sentinel-2"
)

FIG_ORDER_MAP: List[Tuple[str, str]] = [
    (f"Fig{i:02d}.pdf", f"Figure_{i:02d}.pdf") for i in range(1, 17)
]


def _load_macros() -> Dict[str, str]:
    txt = (MS_DIR / "generated_macros.tex").read_text(encoding="utf-8")
    return dict(re.findall(r"^\\newcommand\{\\([A-Za-z]+)\}\{(.+)\}$", txt, flags=re.MULTILINE))


def _inline_macros_and_tables(tex_src: str, macros: Dict[str, str]) -> str:
    out = re.sub(r"\\graphicspath\{\{[^}]+\}\}\s*\n?", "", tex_src)
    out = re.sub(r"\\input\{generated_macros\.tex\}\s*\n?", "", out)

    def _rep_tab(m: re.Match) -> str:
        rel_p = m.group(1)
        return (MS_DIR / rel_p).read_text(encoding="utf-8").strip() + "\n"

    out = re.sub(r"\\input\{(tables/tab\d+\.tex)\}", _rep_tab, out)

    def _rep_macro(m: re.Match) -> str:
        key = m.group(1)
        return macros.get(key, m.group(0))

    out = re.sub(r"\\(VFour[A-Za-z]+)\{\}", _rep_macro, out)
    out = re.sub(r"\\(VFour[A-Za-z]+)\b", _rep_macro, out)

    for orig, seq_name in FIG_ORDER_MAP:
        out = out.replace(f"{{{orig}}}", f"{{{seq_name}}}")

    return out


def _make_double_blind(flat_tex: str) -> str:
    anon = flat_tex
    anon = re.sub(
        r"\\author\[inst1,inst2\]\{Hongye Cao\\corref\{cor1\}\}.*?\\affiliation\[inst2\]\{(?:[^{}]|\{[^{}]*\})*\}\s*",
        lambda _: (
            "\\author[inst1]{Anonymous Author\\corref{cor1}}\n"
            "\\ead{anonymous@anonymized.org}\n"
            "\\cortext[cor1]{Corresponding author (anonymized for double-blind peer review).}\n\n"
            "\\affiliation[inst1]{organization={Anonymized for Double-Blind Peer Review},\n"
            "            city={Anonymized},\n"
            "            country={Anonymized}}\n\n"
        ),
        anon,
        flags=re.S,
    )
    anon = anon.replace(
        r"\url{https://github.com/HongyeCao/rse-hydro-flood-mapping}",
        r"[repository URL withheld for double-blind peer review]",
    )
    anon = re.sub(
        r"\\section\*\{Acknowledgments and Funding\}.*?\\section\*\{Declaration of Competing Interest\}",
        lambda _: (
            "\\section*{Acknowledgments and Funding}\n"
            "Funding grant identifiers and acknowledgments are withheld for double-blind peer review.\n\n"
            "\\section*{Declaration of Competing Interest}"
        ),
        anon,
        flags=re.S,
    )
    anon = anon.replace(r"\textbf{Hongye Cao}:", r"\textbf{Anonymous Author}:")

    for forbidden in (
        "Hongye", "Cao", "caohy", "Xianyang", "Chang'an",
        "Shaanxi", "2025ZC", "2026SF", "ZDZX2025", "0009-0005-9729-1207",
    ):
        if forbidden.lower() in anon.lower():
            raise RuntimeError(f"Double-blind anonymization leak detected: {forbidden!r}")
    return anon


def _compile_standalone(workdir: Path, tex_file: str, run_bibtex: bool = False) -> Tuple[bool, str]:
    base = tex_file[:-4]
    cmds = [["pdflatex", "-interaction=nonstopmode", "-halt-on-error", tex_file]]
    if run_bibtex:
        cmds += [
            ["bibtex", base],
            ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", tex_file],
            ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", tex_file],
        ]
    else:
        cmds += [["pdflatex", "-interaction=nonstopmode", "-halt-on-error", tex_file]]

    for cmd in cmds:
        r = subprocess.run(cmd, cwd=str(workdir), capture_output=True, text=True)
        if r.returncode != 0:
            return False, f"{' '.join(cmd)} failed (rc={r.returncode}): {r.stdout[-500:]}\n{r.stderr[-300:]}"

    log_txt = (workdir / f"{base}.log").read_text(encoding="utf-8", errors="replace")
    undef_c = re.findall(r"Citation `([^']+)' on page \d+ undefined", log_txt)
    undef_r = re.findall(r"Reference `([^']+)' on page \d+ undefined", log_txt)
    if undef_c or undef_r:
        return False, f"Undefined cites={undef_c}, refs={undef_r}"
    pdf_p = workdir / f"{base}.pdf"
    if not pdf_p.exists() or pdf_p.stat().st_size < 5000:
        return False, f"Missing or tiny output PDF {pdf_p}"
    return True, "OK"


def _write_companion_docs(flat_dir: Path, macros: Dict[str, str], ms_txt: str) -> None:
    # 1. Highlights.txt (exact 4 bullets expanded from manuscript.tex)
    m_hl = re.search(r"\\begin\{highlights\}(.+?)\\end\{highlights\}", ms_txt, re.S)
    bullets = [b.strip() for b in re.findall(r"\\item\s+(.+)", m_hl.group(1))]
    expanded = []
    for b in bullets:
        eb = re.sub(r"\\(VFour[A-Za-z]+)\{\}", lambda m: macros[m.group(1)].replace(r"\%", "%"), b)
        eb = re.sub(r"\\(VFour[A-Za-z]+)\b", lambda m: macros[m.group(1)].replace(r"\%", "%"), eb)
        eb = eb.replace(r"\%", "%")
        assert len(eb) <= 85, f"Highlight exceeds 85 chars: {eb!r} ({len(eb)})"
        expanded.append(f"- {eb}")
    (flat_dir / "Highlights.txt").write_text("\n".join(expanded) + "\n", encoding="utf-8")

    # 2. Title_Page.tex
    title_tex = rf"""\documentclass[12pt,a4paper]{{article}}
\usepackage[margin=2.4cm]{{geometry}}
\usepackage[T1]{{fontenc}}
\usepackage[utf8]{{inputenc}}
\usepackage{{mathptmx}}
\usepackage{{xcolor}}
\usepackage{{xurl}}
\usepackage[colorlinks=true,linkcolor=blue!55!black,urlcolor=blue!55!black,breaklinks=true]{{hyperref}}
\usepackage{{setspace}}
\onehalfspacing

\begin{{document}}
\thispagestyle{{empty}}

\begin{{center}}
{{\Large\bfseries {V4_TITLE}}}\\[1.2em]
{{\large Hongye Cao$^{{1,2,*}}$}}\\[0.5em]
{{\normalsize ORCID: \url{{https://orcid.org/0009-0005-9729-1207}}}}
\end{{center}}

\vspace{{0.8em}}
\noindent\textbf{{Affiliations:}}\\
$^{{1}}$ School of Geography and Environment, Xianyang Normal University, Xianyang 712000, Shaanxi, China\\
$^{{2}}$ College of Geological Engineering and Geomatics, Chang'an University, Xi'an 710054, Shaanxi, China

\vspace{{0.8em}}
\noindent\textbf{{*Corresponding Author:}}\\
Hongye Cao\\
Email: \href{{mailto:caohy@chd.edu.cn}}{{caohy@chd.edu.cn}}\\
ORCID: 0009-0005-9729-1207

\vspace{{0.8em}}
\noindent\textbf{{Target Journal:}} \textit{{Remote Sensing of Environment}} (Hybrid / Subscription non-Open-Access publication route)\\
\noindent\textbf{{Article Type:}} Full Length Research Paper\\
\noindent\textbf{{Manuscript Statistics:}} 16 Main Figures, 7 Main Tables, 12 Supplementary Figures, 10 Supplementary Tables, 79 Crossref-Verified References, 1 Graphical Abstract, 1 Multi-Sheet (35-Tab) Source Data Excel Archive.

\vspace{{0.8em}}
\noindent\textbf{{Funding:}}\\
This work was supported by the Shaanxi Provincial Science and Technology Program (Grant Nos. 2025ZC-KJXX-150, 2026SF-YBXM-754) and institutional research funds (Grant No. ZDZX2025-04).

\vspace{{0.8em}}
\noindent\textbf{{Declaration of Competing Interest:}}\\
The author declares no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.

\vspace{{0.8em}}
\noindent\textbf{{CRediT Authorship Contribution Statement:}}\\
\textbf{{Hongye Cao}}: Conceptualization, Methodology, Software, Validation, Formal analysis, Data curation, Visualization, Funding acquisition, Writing -- original draft, Writing -- review \& editing.

\vspace{{0.8em}}
\noindent\textbf{{Data and Code Availability:}}\\
All benchmark \textit{{Sen1Floods11}} imagery, Copernicus CEMS Rapid Mapping flood vectors, Copernicus Global Flood Monitoring products, and Google Earth Engine geophysical covariates are publicly accessible. Complete numerical source series underlying all 16 main figures, 12 supplementary figures, Graphical Abstract, and master statistical ledgers are supplied in the accompanying 35-sheet Source Data workbook, and all training, cryptographic freeze, calibration, evaluation, and zero-drift verification scripts are archived at \url{{https://github.com/HongyeCao/rse-hydro-flood-mapping}}.

\end{{document}}
"""
    (flat_dir / "Title_Page.tex").write_text(title_tex, encoding="utf-8")

    # 3. Cover_Letter_RSE.tex (explicitly Hybrid / Subscription non-OA)
    cl_rse = rf"""\documentclass[11pt,a4paper]{{article}}
\usepackage[margin=2.4cm]{{geometry}}
\usepackage[T1]{{fontenc}}
\usepackage[utf8]{{inputenc}}
\usepackage{{mathptmx}}
\usepackage{{xcolor}}
\usepackage{{xurl}}
\usepackage[colorlinks=true,urlcolor=blue!55!black,breaklinks=true]{{hyperref}}
\setlength{{\parindent}}{{0pt}}
\setlength{{\parskip}}{{0.75em}}

\begin{{document}}
\thispagestyle{{empty}}

\textbf{{Hongye Cao}}\\
School of Geography and Environment, Xianyang Normal University, Xianyang 712000, Shaanxi, China\\
College of Geological Engineering and Geomatics, Chang'an University, Xi'an 710054, Shaanxi, China\\
Email: \href{{mailto:caohy@chd.edu.cn}}{{caohy@chd.edu.cn}} \quad|\quad ORCID: 0009-0005-9729-1207

\vspace{{0.8em}}
\noindent\textbf{{Date:}} December 23, 2026

\vspace{{0.8em}}
\noindent\textbf{{To:}} Editors-in-Chief, \textit{{Remote Sensing of Environment}}

\noindent\textbf{{Subject:}} Submission of Original Research Manuscript (Hybrid / Subscription Non-Open-Access Route)

Dear Editors-in-Chief,

Please consider our original research manuscript entitled \textit{{"{V4_TITLE}"}} for publication as a Full Length Research Paper in \textit{{Remote Sensing of Environment}}. We confirm that we elect the \textbf{{Hybrid / Subscription (non-Open-Access)}} publishing option.

Operational satellite flood mapping across unseen basins remains constrained by three coupled mechanisms: cloud-induced optical blackout causing feature drift in multimodal networks, C-band SAR scattering ambiguities between smooth arid sand and wind-roughened water, and scale conflicts where coarse topographic smoothing erodes 10~m optical shorelines. In this study, we introduce \textit{{HydroFloodNet}} ({macros['VFourFullParamsM']}M parameters) and evaluate three falsifiable hypotheses across {macros['VFourOODChips']} held-out \textit{{Sen1Floods11}} out-of-distribution (OOD) chips, {macros['VFourESevenEvents']} cryptographically frozen external Copernicus CEMS Rapid Mapping flood events (delineated primarily from COSMO-SkyMed, PAZ X-SAR, and Pl\'{{e}}iades 0.5~m VHR imagery), and {macros['VFourWTWCount']} contiguous $25.6 \times 25.6$~km basins while strictly separating temporary floodwater from permanent water.

Key empirical findings verified across three random seeds under family-wise multiplicity control include:
\begin{{itemize}}
    \item \textbf{{Observation-reliability-gated terrain graph and D8 falsification (H1):}} Single-zero residual initialization ($\gamma_0={macros['VFourGammaInit']}, W_{{\mathrm{{out}}}}=0$), $U_{{\mathrm{{obs}}}}$ gating, and two-stage optical alignment lift OOD multimodal Temporary-Flood IoU to {macros['VFourOODFullMMTempIoU']} $\pm$ {macros['VFourOODFullMMTempSD']} (exceeding SegFormer-B2 by {macros['VFourGainMMvsSegFTemp']} and optical-only SegFormer by {macros['VFourGainMMvsOptTwoTemp']}, $p_{{\mathrm{{Holm}}}}\,${macros['VFourPHolmMMvsOptTwo']}) while preserving 10~m shorelines (first-ranked multimodal 10~m Boundary F1 of {macros['VFourESevenFullMMBFOneZero']} on external CEMS vectors). Controlled D8 pointer permutation falsifies strict discrete flow-pointer necessity on coarse grids, showing continuous bare-earth terrain-potential edge gating ($\Delta z, \Delta\mathrm{{HAND}}$) drives the anisotropic advantage over isotropic smoothing.
    \item \textbf{{Dominant microwave priors and honest causal trade-offs (H2):}} A Train+Val-anchored specular-sand gate cuts arid bare-sand FPR {macros['VFourSandFPRRatio']}-fold ({macros['VFourNoGatesSandFPR']} $\rightarrow$ {macros['VFourSandOnlySandFPR']}) and raises SAR-only Temporary-Flood IoU by {macros['VFourSandVsNoGatesGain']}, whereas C-band canopy brightening shows a null standalone effect and water-restricted wind augmentation recovers Cyclone Mora wind-roughened water ({macros['VFourMoraWindGainPts']}~pts) at a quantified calm-event precision trade-off.
    \item \textbf{{Blind external transfer, GFM complementarity, and 3-year harmonic resolution (H3):}} On frozen external CEMS events, all-weather fusion exceeds optical-only SegFormer by {macros['VFourESevenFullVsOptTwoMacroPts']} Event-Macro points, while transparently exposing where 1-year SAR-ADFI ({macros['VFourESevenADFISARMacro']}) and DOFA ({macros['VFourESevenDOFASARMacro']}) out-transfer 90-day-baseline SAR-only models ({macros['VFourESevenFullSARMacro']}). Without weight retraining, plugging in a 3-year same-orbit harmonic baseline with $z_{{\mathrm{{VV}}}} < -2.5$ gating cuts low-HAND playa commission {macros['VFourCamFPRCutX']}-fold in Cameroon ({macros['VFourCamHarmGainPts']}~pts plug-in IoU) and {macros['VFourMorFPRCutX']}-fold in Morocco. Across contiguous 655~km$^2$ basins, \textit{{HydroFloodNet}} matches Copernicus GFM inside valid zones while mapping GFM's {macros['VFourThesGFMExclPct']} excluded Thessaly farmland blind spot ({macros['VFourThesFullExclSAR']} vs. GFM zero coverage) at a measured batched latency of {macros['VFourLatSAREightSec']}~s per 81-tile scene.
\end{{itemize}}

We confirm that this manuscript is original, has not been published previously, and is not under consideration elsewhere. All underlying figure datasets (16 main figures, 12 supplementary figures, Graphical Abstract, and master ledgers) are supplied in the accompanying 35-sheet Source Data workbook, and reproducible code is archived at \url{{https://github.com/HongyeCao/rse-hydro-flood-mapping}}. The author has no competing interests to declare.

Thank you for your time and consideration.

Sincerely,

\textbf{{Hongye Cao}}\\
Corresponding Author (\href{{mailto:caohy@chd.edu.cn}}{{caohy@chd.edu.cn}})
\end{{document}}
"""
    (flat_dir / "Cover_Letter_RSE.tex").write_text(cl_rse, encoding="utf-8")

    # 4. Cover_Letter_ISPRS.tex
    cl_isprs = cl_rse.replace(
        r"\textit{Remote Sensing of Environment}",
        r"\textit{ISPRS Journal of Photogrammetry and Remote Sensing}",
    )
    (flat_dir / "Cover_Letter_ISPRS.tex").write_text(cl_isprs, encoding="utf-8")

    # 5. Declaration_of_Interest.tex
    doi_tex = rf"""\documentclass[12pt,a4paper]{{article}}
\usepackage[margin=2.4cm]{{geometry}}
\usepackage[T1]{{fontenc}}
\usepackage[utf8]{{inputenc}}
\usepackage{{mathptmx}}
\setlength{{\parindent}}{{0pt}}
\setlength{{\parskip}}{{0.85em}}

\begin{{document}}
\thispagestyle{{empty}}

{{\Large\bfseries Declaration of Competing Interest}}

\vspace{{0.5em}}
\textbf{{Manuscript Title:}} {V4_TITLE}

\textbf{{Author:}} Hongye Cao (ORCID: 0009-0005-9729-1207; Email: caohy@chd.edu.cn)

\textbf{{Affiliations:}}\\
1. School of Geography and Environment, Xianyang Normal University, Xianyang 712000, Shaanxi, China\\
2. College of Geological Engineering and Geomatics, Chang'an University, Xi'an 710054, Shaanxi, China

\vspace{{0.6em}}
The author declares that he has no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.

\vspace{{0.6em}}
\textbf{{Funding Disclosure:}} This work was supported by the Shaanxi Provincial Science and Technology Program (Grant Nos. 2025ZC-KJXX-150, 2026SF-YBXM-754) and institutional research funds (Grant No. ZDZX2025-04). The funding agencies had no role in study design, data collection and analysis, decision to publish, or preparation of the manuscript.

\vspace{{1.2em}}
\textbf{{Signed:}} Hongye Cao \hfill \textbf{{Date:}} December 23, 2026

\end{{document}}
"""
    (flat_dir / "Declaration_of_Interest.tex").write_text(doi_tex, encoding="utf-8")


def _refresh_release_package() -> int:
    REL_DIR.mkdir(parents=True, exist_ok=True)
    for child in list(REL_DIR.iterdir()):
        if child.name == ".git":
            continue
        if child.is_dir():
            shutil.rmtree(child)
        else:
            child.unlink()

    (REL_DIR / "configs").mkdir(exist_ok=True)
    for cfg in sorted((ROOT / "configs").glob("*")):
        if cfg.is_file():
            shutil.copy2(cfg, REL_DIR / "configs" / cfg.name)

    (REL_DIR / "scripts").mkdir(exist_ok=True)
    for pattern in ("v2_*.py", "v4_*.py"):
        for sp in sorted((ROOT / "scripts").glob(pattern)):
            shutil.copy2(sp, REL_DIR / "scripts" / sp.name)
    for sp_name in ("04b_pdf_print_qc.py", "lint_rse_prose.py"):
        if (ROOT / "scripts" / sp_name).exists():
            shutil.copy2(ROOT / "scripts" / sp_name, REL_DIR / "scripts" / sp_name)
    for subpkg in ("models_v2", "plotting_v4"):
        src_dir = ROOT / "scripts" / subpkg
        if src_dir.exists():
            shutil.copytree(src_dir, REL_DIR / "scripts" / subpkg, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))

    (REL_DIR / "tests").mkdir(exist_ok=True)
    for tp in sorted((ROOT / "tests").glob("test_*.py")):
        shutil.copy2(tp, REL_DIR / "tests" / tp.name)

    (REL_DIR / "metadata").mkdir(exist_ok=True)
    for mfile in ("ood_splits_v2.json", "chip_catalog_v2.csv"):
        src = ROOT / "data" / "processed_v2" / mfile
        if src.exists():
            shutil.copy2(src, REL_DIR / "metadata" / mfile)
    for rmanifest in ("data/raw/sha256_manifest.json", "data/raw_v2/sha256_manifest.json"):
        src = ROOT / rmanifest
        if src.exists():
            shutil.copy2(src, REL_DIR / "metadata" / rmanifest.replace("/", "_"))

    (REL_DIR / "outputs" / "tables").mkdir(parents=True, exist_ok=True)
    for pat in ("v4_*", "v2_ood_metrics_ledger.csv", "v2_statistical_tests.csv", "v2_reliability_raw_vs_cal.json", "v2_cloud_canopy_surface.csv"):
        for tbl in sorted(TABLES_DIR.glob(pat)):
            if tbl.is_file():
                shutil.copy2(tbl, REL_DIR / "outputs" / "tables" / tbl.name)
    for extra in ("Source_Data.xlsx", "pdf_print_qc_report.csv", "pdf_print_qc_report.json"):
        if (TABLES_DIR / extra).exists():
            shutil.copy2(TABLES_DIR / extra, REL_DIR / "outputs" / "tables" / extra)
    shutil.copy2(TABLES_DIR / "Source_Data.xlsx", REL_DIR / "Source_Data.xlsx")
    if (TABLES_DIR / "v4_3_frozen_models_manifest.json").exists():
        shutil.copy2(TABLES_DIR / "v4_3_frozen_models_manifest.json", REL_DIR / "v4_3_frozen_models_manifest.json")

    readme = f"""# HydroFloodNet: Observation-Reliability-Gated Hydro-Terrain Graph Learning

Official code, cryptographic freeze manifest, evaluation ledgers, and 35-sheet Source Data for:

> **{V4_TITLE}**  
> Hongye Cao (ORCID: 0009-0005-9729-1207; caohy@chd.edu.cn)  
> School of Geography and Environment, Xianyang Normal University; College of Geological Engineering and Geomatics, Chang'an University

## Contents
- `configs/`: Experiment & data YAML configurations.
- `scripts/models_v2/`: PyTorch implementation of `HydroFloodNet` (LayerNorm2d dual-stream encoders, microwave specular-sand gate, privileged optical LUPI distillation, single-zero initialized $U_{{\\mathrm{{obs}}}}$-gated multi-scale terrain-potential graph, and coastal-flat stability masking).
- `scripts/v4_*.py` & `scripts/v2_*.py`: End-to-end training, cryptographic checkpoint freeze (`v4_3_frozen_models_manifest.json`), controlled H1/H2 ablations (`E2`–`E6`), locked external CEMS blind validation (`E7`), multi-year 3-yr harmonic arid SAR resolution & dual-domain W2W audit (`E8`), empirical 81-tile latency benchmark, unified statistical engine, table/macro exporter, and automated parity/prose linters.
- `scripts/plotting_v4/`: Nature/NPG publication cartography & analytical figure renderers (29 vector PDFs: 16 Main + 12 SI + 1 Graphical Abstract).
- `outputs/tables/`: Master statistical ledger (`v4_3_master_stats_ledger.csv`), 31-test multiplicity ledger (`v4_3_hypothesis_tests.csv`), frozen checkpoint SHA-256 manifest, print QC report, zero-drift parity audit, and 35-sheet `Source_Data.xlsx`.
- `tests/`: Automated unit and integrity tests (`pytest`).

## Funding
Supported by the Shaanxi Provincial Science and Technology Program (Grant Nos. 2025ZC-KJXX-150, 2026SF-YBXM-754) and institutional research funds (Grant No. ZDZX2025-04).
"""
    (REL_DIR / "README.md").write_text(readme, encoding="utf-8")

    zenodo = {
        "title": f"HydroFloodNet: Code, Frozen Checkpoints Manifest, Ledgers, and Source Data for {V4_TITLE}",
        "upload_type": "software",
        "creators": [
            {
                "name": "Cao, Hongye",
                "affiliation": "School of Geography and Environment, Xianyang Normal University; College of Geological Engineering and Geomatics, Chang'an University",
                "orcid": "0009-0005-9729-1207",
            }
        ],
        "license": "MIT",
        "keywords": [
            "flood mapping", "Sentinel-1 SAR", "Sentinel-2",
            "terrain-conditioned graph neural network", "multi-year harmonic SAR baseline",
            "Copernicus Global Flood Monitoring", "Remote Sensing of Environment",
        ],
    }
    (REL_DIR / ".zenodo.json").write_text(json.dumps(zenodo, indent=2), encoding="utf-8")

    sums = []
    for p in sorted(REL_DIR.rglob("*")):
        if p.is_file() and ".git" not in p.parts and p.name != "SHA256SUMS.txt":
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            sums.append(f"{h}  {p.relative_to(REL_DIR)}")
    (REL_DIR / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf-8")

    rel_zip = DELIV_DIR / "release_package_code_and_ledgers.zip"
    if rel_zip.exists():
        rel_zip.unlink()
    with zipfile.ZipFile(rel_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(REL_DIR.rglob("*")):
            if p.is_file() and ".git" not in p.parts:
                zf.write(p, arcname=str(p.relative_to(REL_DIR)))
    print(f"[RELEASE] Refreshed {REL_DIR} ({len(sums)} checksummed files) & {rel_zip.name}")
    return len(sums)


def _write_checklists() -> None:
    fig_rows = "\n".join(
        f"| Fig. {i} | `Figure_{i:02d}.pdf` | `Fig{i:02d}.pdf` |" for i in range(1, 17)
    )
    checklist = f"""# Elsevier Editorial Manager (RSE) Upload Checklist

- **Target Journal:** *Remote Sensing of Environment* (Hybrid / Subscription Non-Open-Access Route)
- **Manuscript Title:** {V4_TITLE}
- **Corresponding Author:** Hongye Cao (`caohy@chd.edu.cn`, ORCID: `0009-0005-9729-1207`)
- **Affiliations:**
  1. School of Geography and Environment, Xianyang Normal University, Xianyang 712000, Shaanxi, China
  2. College of Geological Engineering and Geomatics, Chang'an University, Xi'an 710054, Shaanxi, China
- **Funding:** Shaanxi Provincial Science and Technology Program (Grant Nos. 2025ZC-KJXX-150, 2026SF-YBXM-754) and institutional research funds (Grant No. ZDZX2025-04).

## Flat Submission Directory (`deliverables/elsevier_submission_flat/`, 0 Subdirectories)

| EM Upload Item Type | File in `elsevier_submission_flat/` | Notes |
|---|---|---|
| **Cover Letter** | `Cover_Letter_RSE.pdf` (source: `Cover_Letter_RSE.tex`) | Explicitly specifies Hybrid / Subscription non-OA |
| **Title Page** | `Title_Page.pdf` (source: `Title_Page.tex`) | Full author, ORCID, affiliations, funding, CRediT |
| **Highlights** | `Highlights.txt` | 4 bullets, each ≤ 85 characters including spaces |
| **Graphical Abstract** | `Graphical_Abstract.pdf` | Exact `190.0 × 76.0 mm` vector PDF, 0 Type 3 fonts |
| **Manuscript (Single-Blind, RSE Default)** | `manuscript_flat.tex` + `references.bib` (preview: `manuscript_flat.pdf`) | All 338 macros & Tables 1–7 inlined; pure `pdflatex` |
| **Manuscript (Double-Blind Option)** | `manuscript_double_blind.tex` (preview: `manuscript_double_blind.pdf`) | Strictly anonymized (0 identity/grant leaks) |
| **Figures 1–16** | `Figure_01.pdf` through `Figure_16.pdf` | Exact 1-to-1 sequential order (`Fig01`–`Fig16`) |
| **Declaration of Interest** | `Declaration_of_Interest.pdf` (source: `.tex`) | Signed COI & funding disclosure |
| **Supplementary Material (PDF)** | `Supplementary_Information.pdf` | 12 SI Figures (`Fig. S1`–`S12`) + 10 SI Tables (`Table S1`–`S10`) |
| **Research Data / Source Data** | `Source_Data.xlsx` | 35 styled sheets covering every figure panel & master ledger |
| **Complete Editable Bundle** | `../elsevier_editable_source.zip` | One-click archive of flat LaTeX + BibTeX + Figures |

## Sequential 1-to-1 Figure Mapping Verification
| Manuscript Number | Flat EM Filename | Source Archive Name |
|---|---|---|
{fig_rows}
"""
    (DELIV_DIR / "EM_Upload_Checklist.md").write_text(checklist, encoding="utf-8")

    rev_path = DELIV_DIR / "Suggested_Reviewers_Verified.md"
    if rev_path.exists():
        rtxt = rev_path.read_text(encoding="utf-8")
        rtxt = re.sub(
            r"\*Kalman-Gated Multimodal Hydrological Graph Learning[^\n\*]+\*",
            f"*{V4_TITLE}*",
            rtxt,
        )
        rtxt = rtxt.replace("2026-12-20 (re-verified for final submission)", "2026-12-23 (re-verified for V4 submission)")
        rev_path.write_text(rtxt, encoding="utf-8")


def main() -> int:
    macros = _load_macros()
    ms_txt = (MS_DIR / "manuscript.tex").read_text(encoding="utf-8")

    # 1. Clean & recreate flat directory (strictly 0 subdirectories)
    if FLAT_DIR.exists():
        shutil.rmtree(FLAT_DIR)
    FLAT_DIR.mkdir(parents=True, exist_ok=True)

    # 2. Inline macros & tables -> manuscript_flat.tex & manuscript_double_blind.tex
    flat_tex = _inline_macros_and_tables(ms_txt, macros)
    assert r"\VFour" not in flat_tex, "Unexpanded \\VFour macro remains in manuscript_flat.tex!"
    blind_tex = _make_double_blind(flat_tex)
    (FLAT_DIR / "manuscript_flat.tex").write_text(flat_tex, encoding="utf-8")
    (FLAT_DIR / "manuscript_double_blind.tex").write_text(blind_tex, encoding="utf-8")

    # 3. Copy references.bib, 16 Figures (1-to-1), Graphical Abstract, SI.pdf, Source_Data.xlsx
    shutil.copy2(MS_DIR / "references.bib", FLAT_DIR / "references.bib")
    for src_name, dst_name in FIG_ORDER_MAP:
        shutil.copy2(FIG_DIR / src_name, FLAT_DIR / dst_name)
    shutil.copy2(FIG_DIR / "Graphical_Abstract.pdf", FLAT_DIR / "Graphical_Abstract.pdf")
    shutil.copy2(MS_DIR / "SI.pdf", FLAT_DIR / "Supplementary_Information.pdf")
    shutil.copy2(TABLES_DIR / "Source_Data.xlsx", FLAT_DIR / "Source_Data.xlsx")

    # 4. Write companion docs & Highlights.txt
    _write_companion_docs(FLAT_DIR, macros, ms_txt)

    # 5. Compile all 6 standalone PDFs inside FLAT_DIR
    targets = [
        ("manuscript_flat.tex", True),
        ("manuscript_double_blind.tex", True),
        ("Title_Page.tex", False),
        ("Cover_Letter_RSE.tex", False),
        ("Cover_Letter_ISPRS.tex", False),
        ("Declaration_of_Interest.tex", False),
    ]
    build_results: Dict[str, str] = {}
    for tname, use_bib in targets:
        ok, msg = _compile_standalone(FLAT_DIR, tname, run_bibtex=use_bib)
        build_results[tname] = msg
        print(f"[FLAT BUILD] {tname:30s}: {'PASS' if ok else 'FAIL'} ({msg})")
        if not ok:
            raise RuntimeError(f"Flat build failed for {tname}: {msg}")

    # 6. Clean LaTeX auxiliary files from FLAT_DIR & assert 0 subdirectories
    for ext in ("*.aux", "*.bbl", "*.blg", "*.log", "*.out", "*.spl", "*.fls", "*.fdb_latexmk"):
        for f in FLAT_DIR.glob(ext):
            f.unlink()
    subdirs = [p for p in FLAT_DIR.iterdir() if p.is_dir()]
    assert len(subdirs) == 0, f"FLAT_DIR must have 0 subdirectories, found {subdirs}"

    # 7. Create deliverables/elsevier_editable_source.zip
    edit_zip = DELIV_DIR / "elsevier_editable_source.zip"
    if edit_zip.exists():
        edit_zip.unlink()
    with zipfile.ZipFile(edit_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(FLAT_DIR.iterdir()):
            if p.is_file():
                zf.write(p, arcname=p.name)
    print(f"[FLAT ZIP] Built {edit_zip.name} ({len(list(FLAT_DIR.iterdir()))} flat files, 0 subdirs)")

    # 8. Refresh release_package & checklists
    n_rel_files = _refresh_release_package()
    _write_checklists()

    summary = {
        "passed": True,
        "flat_files_count": len(list(FLAT_DIR.iterdir())),
        "flat_subdirs_count": 0,
        "standalone_builds": build_results,
        "double_blind_zero_leak": True,
        "release_checksummed_files": n_rel_files,
    }
    (TABLES_DIR / "v4_12_package_audit.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[OK] Stage V4-4B Elsevier Flat Package & Open-Science Release Complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
