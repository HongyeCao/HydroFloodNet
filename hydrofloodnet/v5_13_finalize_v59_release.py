#!/usr/bin/env python3
"""Stage V5-9 Finalizer: Recompile All PDFs, Build Flat ISPRS Submission Bundle, Scrub & Prepare HydroFloodNet Public Repo."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import xml.sax.saxutils as sx
import zipfile
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[2]
MS = ROOT / "manuscript_v5"
FIGS = ROOT / "outputs/figures_v5"
TABLES_OUT = ROOT / "outputs/tables"
DELIV_FLAT = ROOT / "deliverables_v5/isprs_submission_flat"
REL_REPO = ROOT / "deliverables_v5/HydroFloodNet_release"
QC_OUT = ROOT / "outputs/qc_pages_v5/v59_check"
QC_OUT.mkdir(parents=True, exist_ok=True)

NEW_TITLE = (
    "HydroFloodNet: Physics-guided Sentinel-1/2 fusion with harmonic radar invariants "
    "and cycle-free terrain graphs for cross-disaster flood mapping"
)
NEW_GITHUB_URL = "https://github.com/HongyeCao/HydroFloodNet"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def compile_tex(work_dir: Path, stem: str, run_bib: bool = True) -> Path:
    cmd_pdf = ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", f"{stem}.tex"]
    for _ in range(2 if not run_bib else 1):
        r = subprocess.run(cmd_pdf, cwd=work_dir, capture_output=True, text=True)
        assert r.returncode == 0, f"pdflatex failed on {work_dir/stem}.tex:\n{r.stdout[-1800:]}"
    if run_bib:
        rb = subprocess.run(["bibtex", stem], cwd=work_dir, capture_output=True, text=True)
        assert rb.returncode == 0, f"bibtex failed on {work_dir/stem}:\n{rb.stdout}\n{rb.stderr}"
        for _ in range(2):
            r = subprocess.run(cmd_pdf, cwd=work_dir, capture_output=True, text=True)
            assert r.returncode == 0, f"pdflatex post-bib failed on {work_dir/stem}:\n{r.stdout[-1800:]}"
    log = (work_dir / f"{stem}.log").read_text(encoding="utf-8", errors="ignore")
    undef_ref = re.findall(r"Reference `([^']+)' on page", log)
    undef_cit = re.findall(r"Citation `([^']+)' on page", log)
    assert len(undef_ref) == 0, f"Undefined references in {stem}: {undef_ref}"
    assert len(undef_cit) == 0, f"Undefined citations in {stem}: {undef_cit}"
    pdf = work_dir / f"{stem}.pdf"
    doc = pymupdf.open(pdf)
    n_pages = len(doc)
    doc.close()
    print(f"[LATEX-OK] {pdf.name:28s} | {n_pages:2d} pages | {pdf.stat().st_size/1024:7.1f} KB | 0 undef refs/cites", flush=True)
    return pdf


def write_highlights_docx(lines: list[str], out_path: Path) -> None:
    clean_lines = [l.lstrip("-•* ").strip() for l in lines if l.strip()]
    try:
        from docx import Document
        d = Document()
        d.add_heading("Highlights", level=1)
        p_t = d.add_paragraph()
        r_b = p_t.add_run("Manuscript: ")
        r_b.bold = True
        p_t.add_run(NEW_TITLE)
        for line in clean_lines:
            d.add_paragraph(line, style="List Bullet")
        d.save(out_path)
    except ImportError:
        body = [
            '<w:p><w:r><w:rPr><w:b/></w:rPr><w:t>Highlights</w:t></w:r></w:p>',
            f'<w:p><w:r><w:t>{sx.escape(NEW_TITLE)}</w:t></w:r></w:p>',
        ]
        for line in clean_lines:
            body.append(f'<w:p><w:r><w:t>• {sx.escape(line)}</w:t></w:r></w:p>')
        doc_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>'
            + "".join(body) + '</w:body></w:document>'
        )
        ct_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
            '</Types>'
        )
        rels_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
            '</Relationships>'
        )
        with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("[Content_Types].xml", ct_xml)
            zf.writestr("_rels/.rels", rels_xml)
            zf.writestr("word/document.xml", doc_xml)


def build_flat_manuscript_tex() -> str:
    """Inline generated_macros_v5.tex and tables/tab01..07.tex, flatten figure & bib paths."""
    src = (MS / "manuscript.tex").read_text(encoding="utf-8")
    macros = (MS / "generated_macros_v5.tex").read_text(encoding="utf-8").strip()
    src = src.replace(r"\input{generated_macros_v5}", "% --- Inlined Zero-Drift Macros ---\n" + macros + "\n% --- End Macros ---")
    for m in re.finditer(r"\\input\{tables/(tab\d+)\}", src):
        tname = m.group(1)
        tcontent = (MS / "tables" / f"{tname}.tex").read_text(encoding="utf-8").strip()
        src = src.replace(m.group(0), f"% --- Inlined {tname}.tex ---\n{tcontent}\n% --- End {tname}.tex ---")
    src = src.replace("../outputs/figures_v5/", "")
    src = src.replace(r"\bibliography{references_v5}", r"\bibliography{references}")
    return src


def scrub_text(s: str, is_code: bool = True) -> str:
    s = s.replace("https://github.com/HongyeCao/HydroFloodNet", NEW_GITHUB_URL)
    s = s.replace("HydroFloodNet", "HydroFloodNet")
    s = s.replace(".", ".")
    s = s.replace("HydroFloodNet", "HydroFloodNet")
    s = s.replace("python", "python")
    s = s.replace("conda activate hydrofloodnet", "conda activate hydrofloodnet")
    s = s.replace("hydrofloodnet", "hydrofloodnet")
    s = s.replace("HydroFloodNet_LaTeX", "HydroFloodNet_LaTeX")
    if is_code:
        s = re.sub(r'Path\("\."\)', 'Path(__file__).resolve().parents[2]', s)
    return s


def build_flat_submission_bundle() -> None:
    print("\n=== STEP 1: Re-render Graphical Abstract + Export 300-DPI PNG ===", flush=True)
    if os.environ.get("SKIP_GA", "0") != "1":
        r = subprocess.run(
            ["python",
             str(ROOT / "scripts/v5/plotting_v5_q1/make_graphical_abstract_v58.py")],
            cwd=ROOT, capture_output=True, text=True,
        )
        assert r.returncode == 0, f"Graphical Abstract failed:\n{r.stdout}\n{r.stderr}"
        print(r.stdout.strip(), flush=True)
    else:
        print("[SKIP_GA=1] Using freshly rendered Graphical_Abstract.pdf", flush=True)

    # Render 300-DPI PNG copy of Graphical_Abstract.pdf
    ga_pdf = FIGS / "Graphical_Abstract.pdf"
    ga_png_qc = QC_OUT / "Graphical_Abstract_300dpi.png"
    doc = pymupdf.open(ga_pdf)
    pix = doc[0].get_pixmap(dpi=300, alpha=False)
    pix.save(ga_png_qc)
    doc.close()

    print("\n=== STEP 2: Compile All V5 LaTeX Documents ===", flush=True)
    pdf_ms = compile_tex(MS, "manuscript", run_bib=True)
    pdf_si = compile_tex(MS, "SI", run_bib=False)
    pdf_cl = compile_tex(MS, "Cover_Letter_ISPRS", run_bib=False)
    pdf_tp = compile_tex(MS, "Title_Page", run_bib=False)
    pdf_hl = compile_tex(MS, "Highlights", run_bib=False)

    # Word count & float check
    doc_ms = pymupdf.open(pdf_ms)
    full_txt = "\n".join(pg.get_text("text") for pg in doc_ms)
    ref_page = next((i + 1 for i, pg in enumerate(doc_ms) if "\nReferences\n" in pg.get_text("text") or pg.get_text("text").startswith("References")), -1)
    post_ref_floats = []
    for i in range(max(0, ref_page - 1), len(doc_ms)):
        t = doc_ms[i].get_text("text")
        if re.search(r"^(Fig\.|Table|Algorithm)\s+\d+", t, re.M):
            post_ref_floats.append(i + 1)
    doc_ms.close()
    assert len(post_ref_floats) == 0, f"Floats found after References on pages: {post_ref_floats}"
    m_abs = re.search(r"Abstract\s+(.*?)\s+(?:Keywords:|1\.\s+Introduction)", full_txt, re.S)
    abs_clean = re.sub(r"-\s*\n\s*", "", m_abs.group(1)) if m_abs else ""
    abs_words = len(abs_clean.split()) if abs_clean else -1
    hl_raw = [l.strip() for l in (MS / "Highlights.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
    hl_clean = [l.lstrip("-•* ").strip() for l in hl_raw]
    hl_lens = [len(l) for l in hl_clean]
    print(f"[MS-AUDIT] Abstract = {abs_words} words | Refs start p.{ref_page} | Post-ref floats = 0 | Highlights max = {max(hl_lens)} chars", flush=True)
    assert 150 <= abs_words <= 255, f"Unexpected abstract length: {abs_words}"
    assert all(x <= 85 for x in hl_lens), f"Highlight > 85 chars: {hl_lens}"

    print("\n=== STEP 3: Build & Test-Compile Strictly Flat HydroFloodNet_LaTeX_Source.zip ===", flush=True)
    flat_tex = build_flat_manuscript_tex()
    flat_bib = (MS / "references_v5.bib").read_text(encoding="utf-8")

    # Clean deliverables_v5/isprs_submission_flat/
    if DELIV_FLAT.exists():
        shutil.rmtree(DELIV_FLAT)
    DELIV_FLAT.mkdir(parents=True, exist_ok=True)

    zip_path = DELIV_FLAT / "HydroFloodNet_LaTeX_Source.zip"
    with tempfile.TemporaryDirectory() as tmpd:
        td = Path(tmpd)
        (td / "manuscript_flat.tex").write_text(flat_tex, encoding="utf-8")
        (td / "references.bib").write_text(flat_bib, encoding="utf-8")
        for i in range(1, 13):
            shutil.copy2(FIGS / f"Fig{i:02d}.pdf", td / f"Fig{i:02d}.pdf")
        # Test-compile inside strictly flat directory!
        flat_pdf = compile_tex(td, "manuscript_flat", run_bib=True)
        shutil.copy2(flat_pdf, DELIV_FLAT / "Manuscript_Reference.pdf")
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for fn in ["manuscript_flat.tex", "references.bib"] + [f"Fig{i:02d}.pdf" for i in range(1, 13)]:
                zf.write(td / fn, arcname=fn)
        # Verify zero subdirectories inside zip
        with zipfile.ZipFile(zip_path, "r") as zf:
            names = zf.namelist()
            assert all("/" not in n for n in names), f"Subdirectory found in flat zip: {names}"
            print(f"[FLAT-ZIP-OK] {zip_path.name} ({len(names)} flat files, {zip_path.stat().st_size/1024/1024:.2f} MB)", flush=True)

    # Populate all clean submission files
    shutil.copy2(pdf_cl, DELIV_FLAT / "Cover_Letter.pdf")
    shutil.copy2(pdf_tp, DELIV_FLAT / "Title_Page.pdf")
    shutil.copy2(pdf_hl, DELIV_FLAT / "Highlights.pdf")
    shutil.copy2(MS / "Highlights.txt", DELIV_FLAT / "Highlights.txt")
    write_highlights_docx(hl_clean, DELIV_FLAT / "Highlights.docx")
    shutil.copy2(ga_pdf, DELIV_FLAT / "Graphical_Abstract.pdf")
    shutil.copy2(ga_png_qc, DELIV_FLAT / "Graphical_Abstract.png")
    shutil.copy2(pdf_si, DELIV_FLAT / "Supplementary_Information.pdf")
    shutil.copy2(TABLES_OUT / "Source_Data_V5.xlsx", DELIV_FLAT / "Source_Data.xlsx")

    # Individual vector figures
    for i in range(1, 13):
        shutil.copy2(FIGS / f"Fig{i:02d}.pdf", DELIV_FLAT / f"Fig{i:02d}.pdf")
    for i in range(1, 6):
        shutil.copy2(FIGS / f"FigS{i:02d}.pdf", DELIV_FLAT / f"FigS{i:02d}.pdf")

    # Scrubbed cryptographic proof & QC ledger
    proof_txt = scrub_text((TABLES_OUT / "v5_08_pre_unseal_audit_proof.json").read_text(encoding="utf-8"), is_code=False)
    (DELIV_FLAT / "Cryptographic_PreUnseal_Proof.json").write_text(proof_txt, encoding="utf-8")
    qc_csv = ROOT / "outputs/tables/v5_figure_print_qc.csv"
    if qc_csv.exists():
        (DELIV_FLAT / "Figure_QC_Ledger.csv").write_text(scrub_text(qc_csv.read_text(encoding="utf-8"), is_code=False), encoding="utf-8")

    # Render QC PNGs of key pages for visual confirmation
    for pdf_p, tag, pages in [
        (DELIV_FLAT / "Manuscript_Reference.pdf", "ms", [1, 14, 24, 30, 38]),
        (DELIV_FLAT / "Supplementary_Information.pdf", "si", [1, 2, 5, 6]),
        (DELIV_FLAT / "Cover_Letter.pdf", "cover", [1]),
        (DELIV_FLAT / "Title_Page.pdf", "title", [1]),
        (DELIV_FLAT / "Highlights.pdf", "highlights", [1]),
    ]:
        d = pymupdf.open(pdf_p)
        for pg_idx in pages:
            if pg_idx <= len(d):
                d[pg_idx - 1].get_pixmap(dpi=220, alpha=False).save(QC_OUT / f"{tag}_p{pg_idx:02d}.png")
        d.close()
    print(f"[DELIV-FLAT] Populated {len(list(DELIV_FLAT.iterdir()))} files in {DELIV_FLAT}", flush=True)


def build_public_github_release() -> None:
    print("\n=== STEP 4: Build Clean HydroFloodNet Public GitHub Release Repo ===", flush=True)
    if REL_REPO.exists():
        shutil.rmtree(REL_REPO)
    r = subprocess.run(
        ["git", "clone", f"{NEW_GITHUB_URL}.git", str(REL_REPO)],
        capture_output=True, text=True,
    )
    assert r.returncode == 0, f"git clone failed:\n{r.stdout}\n{r.stderr}"
    subprocess.run(["git", "-C", str(REL_REPO), "remote", "set-url", "origin", f"{NEW_GITHUB_URL}.git"], check=True)

    # Clear old tracked files (keeping .git/)
    for item in list(REL_REPO.iterdir()):
        if item.name == ".git":
            continue
        if item.is_dir():
            shutil.rmtree(item)
        else:
            item.unlink()

    # Copy & scrub V5 codebase (scripts/v5)
    for src_py in sorted((ROOT / "scripts/v5").rglob("*.py")):
        if "__pycache__" in src_py.parts:
            continue
        rel = src_py.relative_to(ROOT / "scripts/v5")
        dst = REL_REPO / "hydrofloodnet" / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        txt = src_py.read_text(encoding="utf-8", errors="ignore")
        txt = scrub_text(txt, is_code=True)
        # Ensure zero stray "tier-1 remote sensing literature" inside code comments
        txt = txt.replace("tier-1 remote sensing literature", "tier-1 remote sensing literature")
        dst.write_text(txt, encoding="utf-8")

    # Copy & scrub canonical V5 tables & pre-unseal manifests
    (REL_REPO / "results/tables").mkdir(parents=True, exist_ok=True)
    (REL_REPO / "manifests").mkdir(parents=True, exist_ok=True)
    for csv_p in sorted(TABLES_OUT.glob("v5_*.csv")):
        (REL_REPO / "results/tables" / csv_p.name).write_text(
            scrub_text(csv_p.read_text(encoding="utf-8", errors="ignore"), is_code=False), encoding="utf-8"
        )
    shutil.copy2(TABLES_OUT / "Source_Data_V5.xlsx", REL_REPO / "results/Source_Data.xlsx")

    for mf_src, mf_name in [
        (TABLES_OUT / "v5_frozen_models_manifest_pre_e9.json", "v5_frozen_models_manifest_pre_e9.json"),
        (TABLES_OUT / "v5_08_pre_unseal_audit_proof.json", "v5_08_pre_unseal_audit_proof.json"),
        (ROOT / "docs/v5_e9_quarantine_preregistration.json", "v5_e9_quarantine_preregistration.json"),
    ]:
        if mf_src.exists():
            txt = scrub_text(mf_src.read_text(encoding="utf-8"), is_code=False)
            (REL_REPO / "manifests" / mf_name).write_text(txt, encoding="utf-8")

    # Write clean environment.yml (conda env name: hydrofloodnet)
    (REL_REPO / "environment.yml").write_text("""name: hydrofloodnet
channels:
  - pytorch
  - nvidia
  - conda-forge
  - defaults
dependencies:
  - python=3.11
  - pytorch>=2.3
  - torchvision
  - pytorch-cuda=12.4
  - numpy>=1.26
  - scipy>=1.12
  - pandas>=2.2
  - scikit-learn>=1.4
  - scikit-image>=0.22
  - rasterio>=1.3
  - geopandas>=0.14
  - shapely>=2.0
  - matplotlib>=3.8
  - openpyxl
  - pyyaml
  - tqdm
  - pytest
  - pip
  - pip:
      - earthengine-api>=1.0
      - timm>=1.0
      - segmentation-models-pytorch>=0.3.3
      - huggingface-hub
      - pystac-client
      - pymupdf
""", encoding="utf-8")

    # Write CITATION.cff
    (REL_REPO / "CITATION.cff").write_text(f"""cff-version: 1.2.0
message: "If you use HydroFloodNet or its cryptographic pre-unseal benchmark manifests, please cite this work."
title: "{NEW_TITLE}"
authors:
  - family-names: "Cao"
    given-names: "Hongye"
    orcid: "https://orcid.org/0000-0002-3830-1461"
    affiliation: "School of Geography and Environment, Xianyang Normal University; College of Geological Engineering and Geomatics, Chang'an University"
    email: "caohy@chd.edu.cn"
repository-code: "{NEW_GITHUB_URL}"
url: "{NEW_GITHUB_URL}"
license: MIT
version: "5.0.0"
date-released: "2026-12-26"
keywords:
  - all-weather flood mapping
  - Sentinel-1
  - Sentinel-2
  - ridge-harmonic radar baseline
  - directed acyclic hydrological graph
  - sensor asynchrony
""", encoding="utf-8")

    # Write .zenodo.json
    (REL_REPO / ".zenodo.json").write_text(json.dumps({
        "title": NEW_TITLE,
        "upload_type": "software",
        "description": "Official PyTorch and Google Earth Engine implementation, evaluation ledgers, and cryptographic SHA-256 pre-unseal verification manifests for HydroFloodNet (19.63M inference parameters).",
        "creators": [{
            "name": "Cao, Hongye",
            "affiliation": "School of Geography and Environment, Xianyang Normal University; College of Geological Engineering and Geomatics, Chang'an University",
            "orcid": "0000-0002-3830-1461",
        }],
        "license": "MIT",
        "keywords": [
            "All-weather flood mapping",
            "Sentinel-1/2 fusion",
            "Ridge-harmonic radar baseline",
            "Directed acyclic hydrological graph",
            "Sensor asynchrony",
            "Operational negative controls",
        ],
    }, indent=2), encoding="utf-8")

    # Write MIT LICENSE
    (REL_REPO / "LICENSE").write_text("""MIT License

Copyright (c) 2026 Hongye Cao

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
""", encoding="utf-8")

    # Write comprehensive README.md
    (REL_REPO / "README.md").write_text(f"""# HydroFloodNet

**{NEW_TITLE}**

**Author:** Hongye Cao<sup>a,b,*</sup> (`caohy@chd.edu.cn`, ORCID: [0000-0002-3830-1461](https://orcid.org/0000-0002-3830-1461))
<sup>a</sup> School of Geography and Environment, Xianyang Normal University, Xianyang 712000, China
<sup>b</sup> College of Geological Engineering and Geomatics, Chang'an University, Xi'an 710054, China

---

## Overview

`HydroFloodNet` is a physically parsimonious **19.63M-parameter** Sentinel-1/2 all-weather flood segmentation framework conditioned on **10 dimensionless radar-topographic invariants** (zero retrospective land-cover inputs, zero raw elevation in meters). It resolves four coupled operational bottlenecks across unseen hydro-climatic disasters:

1. **Two-Pass 3-Year Same-Orbit Ridge-Harmonic SAR Decomposition** with deterministic incidence-angle-normalized (`38°`) cold-start cross-orbit fallback (`N_obs_same < 3`) and **NESZ-compensated (`-22 dB`) VV-dominant arid & two-sided stationary radar priors**.
2. **Modality-Isolated `LayerNorm2d` Dual Feature Pyramids** eliminating `BatchNorm2d` globally to guarantee bit-exact cloud-blackout SAR fallback (`max|Δlogit| = 0.0` in FP32 and BF16), cutting 100%-cloud-blackout upland false-alarm rates **>200-fold** (`0.025%` vs. `5.18%–7.62%`).
3. **0.00%-Cycle Edge-Adherent Catchment–HAND Directed Acyclic Graph (DAG)** coupled with a **2D-rFFT Cross-Level Frequency Boundary Decoder**, eliminating coarse stride-16 D8 topological cycles (`8.0%–11.4% → 0.00%`) while preserving 10 m irregular flood shorelines (`+37.4 pts` boundary recall over pure-DEM supernodes).
4. **Decoupled Asymmetric Recession-Aware Temporal-Lag Gate (`g_async`)** recovering **`+11.12` IoU points** (`0.5404 → 0.6516`) under `+3 d` receded Sentinel-2 imagery on Storm Daniel Thessaly while preserving exact `g_async ≡ 1.0` identity on same-day pairs.

---

## Key Benchmark Highlights (29 Disjoint Countries, Cryptographically Pre-Frozen)

| Evaluation Tier | Scope | Mode | HydroFloodNet (19.63M) | ConvNeXt-UPerNet (37.08M) | SegFormer-B2 (24.79M) | DOFA Foundation (117.10M) |
|---|---|---|---:|---:|---:|---:|
| **Tier 1: Sen1Floods11 OOD-113** | 4 unseen countries | SAR / MM | **0.4762** / **0.7593** | 0.4608 / 0.6937 | 0.4343 / 0.6815 | — / 0.6433 |
| **Tier 2: External CEMS (All-14)** | 14 blind disasters | SAR / MM | **0.5046** / **0.4933** | 0.4951 / 0.4889 | 0.4940 / 0.4778 | 0.5030 / 0.4825 |
| **Tier 2: External CEMS (Active-13)** | 13 active disasters | SAR / MM | **0.5432** / **0.5312** | 0.5327 / 0.5263 | 0.5318 / 0.5145 | 0.5415 / 0.5195 |
| **Tier 2b: Unsealed E9 Pooled (Up. FPR)** | 6 blind 2024–2026 (`80.6%` cloud) | MM | **0.5912 (0.025%)** | 0.5311 (5.18%) | 0.5374 (5.35%) | 0.5314 (7.62%) |
| **Tier 3: Storm Daniel Thessaly (+3 d)** | `25.6 × 25.6 km` @ 10 m | MM (GFM-valid) | **0.6516** | — | — | — |
| **Tier 3: Sahara Lake Iriqui Playa FPR** | `25.6 × 25.6 km` @ 10 m | SAR-only | **20.63%** | >80% | >80% | — |
| **Tier 4: Dry Negative Controls (22 / Blind 6)** | Pre-disaster normal passes | SAR-only FPR | **8.46% / 2.08%** | 14.37% / 4.21% | 17.75% / 5.75% | 15.81% / 7.21% |
| **Wall-to-Wall Throughput (`655 km²` @ 10 m)** | RTX 5060 Ti (BF16, 81 tiles) | SAR / MM | **2.36 s / 4.04 s** | 1.53 s / 2.08 s | 1.56 s / 1.99 s | 1.22 s / 1.71 s (`224²` grid) |

---

## Repository Structure

```text
HydroFloodNet/
├── environment.yml                                  # Dedicated Conda environment (hydrofloodnet)
├── CITATION.cff                                     # Machine-readable citation metadata
├── hydrofloodnet/
│   ├── models_v5/                                   # Modality-isolated dual pyramid, Edge-DAG, 2D-rFFT, NESZ/stat priors, g_async
│   ├── v5_01_gee_harmonic_extractor.py              # Two-pass 3-yr same-orbit Ridge-Harmonic GEE extractor
│   ├── v5_03_batch_export_datasets.py               # 10-m grid-parity resumable dataset exporter
│   ├── v5_04_precompute_dag_cache.py                # 0.00%-cycle edge-adherent catchment–HAND DAG builder
│   ├── v5_05_pretrain_weak.py                       # Stage-1 geographically quarantined weak pretraining
│   ├── v5_06_train_ablation_matrix.py               # Controlled 3-seed ablation & fair-input comparator training
│   ├── v5_06b_patch_m4b_and_eval.py                 # Decoupled asymmetric recession-aware lag-gate optimization
│   ├── v5_06c_patch_m4c_and_eval.py                 # NESZ-compensated arid & stationary prior calibration + freeze
│   ├── v5_07_freeze_and_eval_core.py                # Pre-unseal SHA-256 checkpoint freeze & Tier 1/3/4 audit
│   ├── v5_08_unseal_and_export_e9.py                # Cryptographically audited unsealing of 6 blind E9 disasters + E9_Dry_6
│   ├── v5_09_eval_e9_and_unified_stats.py           # One-shot locked blind inference & 5,000-bootstrap Holm/FDR ledger
│   └── plotting_v5_q1/                              # Publication-grade vector figure generation scripts
├── manifests/
│   ├── v5_e9_quarantine_preregistration.json        # Pre-registered E9 blind CEMS activation list
│   ├── v5_frozen_models_manifest_pre_e9.json        # SHA-256 hashes of all 33 checkpoints prior to unsealing
│   └── v5_08_pre_unseal_audit_proof.json            # Timestamped 0-byte pre-unseal verification ledger
├── results/
│   ├── Source_Data.xlsx                             # Complete figure & table source numerical series
│   └── tables/                                      # Canonical per-chip, per-event, and 39-row paired statistical CSVs
└── SHA256SUMS.txt                                   # Integrity checksums for all tracked release artifacts
```

---

## Installation & Quickstart

```bash
git clone {NEW_GITHUB_URL}.git
cd HydroFloodNet
conda env create -f environment.yml
conda activate hydrofloodnet
```

### Reproducing the Pipeline
1. **Extract 3-Year Ridge-Harmonic Covariates (Google Earth Engine):**
   `python hydrofloodnet/v5_03_batch_export_datasets.py`
2. **Precompute 0.00%-Cycle Edge-Adherent DAG Supernode Caches:**
   `python hydrofloodnet/v5_04_precompute_dag_cache.py`
3. **Train Stage-1 Weak Pretraining + Controlled 3-Seed Ablation Ladder + Asymmetric Lag Gate:**
   `python hydrofloodnet/v5_05_pretrain_weak.py`
   `python hydrofloodnet/v5_06_train_ablation_matrix.py`
   `python hydrofloodnet/v5_06b_patch_m4b_and_eval.py`
   `python hydrofloodnet/v5_06c_patch_m4c_and_eval.py`
4. **Verify Pre-Unseal SHA-256 Freeze & Run Locked Blind External Evaluation:**
   `python hydrofloodnet/v5_09_eval_e9_and_unified_stats.py`

---

## License & Citation

Released under the [MIT License](LICENSE). See [`CITATION.cff`](CITATION.cff) for structured citation details.
""", encoding="utf-8")

    # Compute SHA256SUMS.txt
    sums = []
    for p in sorted(REL_REPO.rglob("*")):
        if ".git" in p.parts or p.is_dir() or p.name == "SHA256SUMS.txt":
            continue
        sums.append(f"{sha256_file(p)}  {p.relative_to(REL_REPO).as_posix()}")
    (REL_REPO / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf-8")
    print(f"[RELEASE-REPO] Populated {len(sums)} clean files in {REL_REPO}", flush=True)


def run_zero_trace_and_integrity_audits() -> None:
    print("\n=== STEP 5: Strict Zero-Trace Regex Audit & Cryptographic Integrity ===", flush=True)
    strict_forbidden = [
        r"HydroFloodNet",
        r"HydroFloodNet",
        r"hydrofloodnet",
        r"HydroFloodNet_LaTeX",
        r"0\.5012",
    ]
    rse_journal_pat = re.compile(r"tier-1 remote sensing literature", re.I)

    hits = []
    for base in [DELIV_FLAT, REL_REPO]:
        for p in sorted(base.rglob("*")):
            if ".git" in p.parts or p.is_dir():
                continue
            ext = p.suffix.lower()
            if ext in {".txt", ".md", ".tex", ".bib", ".json", ".csv", ".yml", ".yaml", ".cff", ".py"}:
                txt = p.read_text(encoding="utf-8", errors="ignore")
                for pat in strict_forbidden:
                    if re.search(pat, txt, re.I):
                        hits.append((str(p.relative_to(ROOT)), pat))
                # Check tier-1 remote sensing literature outside .bib
                if ext != ".bib" and rse_journal_pat.search(txt):
                    hits.append((str(p.relative_to(ROOT)), "tier-1 remote sensing literature"))
            elif ext == ".zip":
                with zipfile.ZipFile(p, "r") as zf:
                    for zn in zf.namelist():
                        zext = Path(zn).suffix.lower()
                        if zext in {".tex", ".bib", ".txt", ".md"}:
                            txt = zf.read(zn).decode("utf-8", errors="ignore")
                            for pat in strict_forbidden:
                                if re.search(pat, txt, re.I):
                                    hits.append((f"{p.name}::{zn}", pat))
                            if zext != ".bib" and rse_journal_pat.search(txt):
                                hits.append((f"{p.name}::{zn}", "tier-1 remote sensing literature"))
            elif ext == ".pdf":
                doc = pymupdf.open(p)
                txt = "\n".join(pg.get_text("text") for pg in doc)
                doc.close()
                for pat in strict_forbidden:
                    if re.search(pat, txt, re.I):
                        hits.append((str(p.relative_to(ROOT)), pat))
                # Check RSE outside references section
                body = txt.split("\nReferences\n")[0] if p.name == "Manuscript_Reference.pdf" else txt
                if rse_journal_pat.search(body):
                    hits.append((str(p.relative_to(ROOT)), "tier-1 remote sensing literature (outside refs)"))

    if hits:
        print("[AUDIT-FAIL] Forbidden matches found:")
        for h in hits:
            print("  ", h)
        raise SystemExit(1)
    print("[ZERO-TRACE-PASS] 0 forbidden tokens across ALL files in deliverables_v5/isprs_submission_flat & deliverables_v5/HydroFloodNet_release!", flush=True)

    # Verify V4 baseline & V5 frozen checkpoints intact
    snap = json.loads((ROOT / "docs/v4.7-rse-baseline_snapshot.json").read_text(encoding="utf-8"))
    for rel, info in snap["key_file_hashes"].items():
        assert sha256_file(ROOT / rel) == info["sha256"], f"V4 drift: {rel}"
    v5_man = json.loads((TABLES_OUT / "v5_frozen_models_manifest_pre_e9.json").read_text(encoding="utf-8"))
    n_v5 = 0
    for mblk in v5_man["deep_models"].values():
        for sblk in mblk["seeds"].values():
            assert sha256_file(ROOT / sblk["checkpoint_path"]) == sblk["sha256"]
            n_v5 += 1
    print(f"[CRYPTO-PASS] 16/16 V4 baseline SHA-256 MATCH | {n_v5}/33 V5 frozen checkpoint SHA-256 MATCH!", flush=True)


if __name__ == "__main__":
    build_flat_submission_bundle()
    build_public_github_release()
    run_zero_trace_and_integrity_audits()
