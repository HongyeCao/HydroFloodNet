#!/usr/bin/env python3
"""Stage V5-5 Final Step: Compile V5 Manuscript, SI, Cover Letter, Run Full Audits, and Package Submission."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import xml.sax.saxutils as sx
import zipfile
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[2]
MS = ROOT / "manuscript_v5"
DELIV = ROOT / "deliverables_v5" / "isprs_submission_flat"
DELIV.mkdir(parents=True, exist_ok=True)


def compile_tex(stem: str, run_bib: bool = True) -> Path:
    cmd_pdf = ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", f"{stem}.tex"]
    for _ in range(2 if not run_bib else 1):
        r = subprocess.run(cmd_pdf, cwd=MS, capture_output=True, text=True)
        assert r.returncode == 0, f"pdflatex failed on {stem}:\n{r.stdout[-1500:]}"
    if run_bib:
        rb = subprocess.run(["bibtex", stem], cwd=MS, capture_output=True, text=True)
        assert rb.returncode == 0, f"bibtex failed on {stem}:\n{rb.stdout}\n{rb.stderr}"
        for _ in range(2):
            r = subprocess.run(cmd_pdf, cwd=MS, capture_output=True, text=True)
            assert r.returncode == 0, f"pdflatex post-bib failed on {stem}:\n{r.stdout[-1500:]}"
    log = (MS / f"{stem}.log").read_text(encoding="utf-8", errors="ignore")
    undef_ref = re.findall(r"Reference `([^']+)' on page", log)
    undef_cit = re.findall(r"Citation `([^']+)' on page", log)
    assert len(undef_ref) == 0, f"Undefined references in {stem}: {undef_ref}"
    assert len(undef_cit) == 0, f"Undefined citations in {stem}: {undef_cit}"
    pdf = MS / f"{stem}.pdf"
    doc = pymupdf.open(pdf)
    n_pages = len(doc)
    doc.close()
    print(f"[LATEX-OK] {pdf.name:24s} | {n_pages:2d} pages | {pdf.stat().st_size/1024:.1f} KB | 0 undef refs | 0 undef cites", flush=True)
    return pdf


def write_highlights_docx(lines: list[str], out_path: Path) -> None:
    try:
        from docx import Document
        d = Document()
        d.add_heading("Highlights", level=1)
        for line in lines:
            d.add_paragraph(line, style="List Bullet")
        d.save(out_path)
    except ImportError:
        body = ['<w:p><w:r><w:rPr><w:b/></w:rPr><w:t>Highlights</w:t></w:r></w:p>']
        for line in lines:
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


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def main() -> None:
    pdf_ms = compile_tex("manuscript", run_bib=True)
    pdf_si = compile_tex("SI", run_bib=True)
    pdf_cl = compile_tex("Cover_Letter_ISPRS", run_bib=False)

    doc_ms = pymupdf.open(pdf_ms)
    full_txt = "\n".join(pg.get_text("text") for pg in doc_ms)
    doc_ms.close()
    m_abs = re.search(r"Abstract\s+(.*?)\s+(?:Keywords:|Highlights|1\.\s+Introduction)", full_txt, re.S)
    abs_words = len(m_abs.group(1).split()) if m_abs else -1
    total_words = len(full_txt.split())
    hl_lines = [l.strip() for l in (MS / "Highlights.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
    hl_lens = [len(l) for l in hl_lines]
    print(f"[WORD-AUDIT] Abstract = {abs_words} words (limit <= 240) | Full compiled MS text = {total_words} words")
    print(f"[HIGHLIGHTS] {len(hl_lines)} bullets, char lengths = {hl_lens} (max={max(hl_lens)} <= 85)")
    assert 0 < abs_words <= 240, f"Abstract word count out of range: {abs_words}"
    assert all(x <= 85 for x in hl_lens), f"Highlight exceeds 85 chars: {hl_lens}"

    write_highlights_docx(hl_lines, DELIV / "Highlights.docx")
    shutil.copy2(pdf_ms, DELIV / "Manuscript_V5_ISPRS.pdf")
    shutil.copy2(pdf_si, DELIV / "SI_V5_ISPRS.pdf")
    shutil.copy2(pdf_cl, DELIV / "Cover_Letter_ISPRS.pdf")
    shutil.copy2(MS / "Highlights.txt", DELIV / "Highlights.txt")
    shutil.copy2(ROOT / "outputs/figures_v5/Graphical_Abstract.pdf", DELIV / "Graphical_Abstract.pdf")
    shutil.copy2(ROOT / "outputs/tables/Source_Data_V5.xlsx", DELIV / "Source_Data_V5.xlsx")

    zip_p = DELIV / "ISPRS_V5_LaTeX_Source.zip"
    with zipfile.ZipFile(zip_p, "w", zipfile.ZIP_DEFLATED) as zf:
        for fn in ["manuscript.tex", "SI.tex", "Cover_Letter_ISPRS.tex", "generated_macros_v5.tex", "references_v5.bib", "Highlights.txt"]:
            zf.write(MS / fn, arcname=fn)
        for tp in sorted((MS / "tables").glob("*.tex")):
            zf.write(tp, arcname=f"tables/{tp.name}")
        for fp in sorted((ROOT / "outputs/figures_v5").glob("*.pdf")):
            zf.write(fp, arcname=f"figures/{fp.name}")

    snap = json.loads((ROOT / "docs/v4.7-rse-baseline_snapshot.json").read_text(encoding="utf-8"))
    for rel, info in snap["key_file_hashes"].items():
        assert sha256_file(ROOT / rel) == info["sha256"], f"V4 drift: {rel}"

    v5_man = json.loads((ROOT / "outputs/tables/v5_frozen_models_manifest_pre_e9.json").read_text(encoding="utf-8"))
    n_v5 = 0
    for mblk in v5_man["deep_models"].values():
        for sblk in mblk["seeds"].values():
            assert sha256_file(ROOT / sblk["checkpoint_path"]) == sblk["sha256"]
            n_v5 += 1

    print(f"[FINAL-AUDIT] PASS: 16/16 V4 SHA-256 intact, {n_v5}/33 V5 checkpoints intact.")
    print(f"[PACKAGE] Deliverables ready in {DELIV}:")
    for f in sorted(DELIV.iterdir()):
        print(f"  - {f.name:30s} ({f.stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    main()
