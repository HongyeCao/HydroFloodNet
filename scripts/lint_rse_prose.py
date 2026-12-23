#!/usr/bin/env python3
"""Stage V4-4B Automated RSE Prose, Zero-Drift Macro, Bibliography, and LaTeX Build Linter.

Enforces:
  (a) Zero banned AI cliches, dramatic overclaims, 'Kalman' claims, 'SAR blackout',
      'under 2 seconds', '\\texttt{}', markdown backticks, or raw code identifiers.
  (b) Zero stale v1/v2 macros or hardcoded 4-decimal empirical results in prose; all `\\VFour...`
      macros exist in `manuscript/generated_macros.tex`.
  (c) Abstract word count in [230, 260], Highlights = 4 bullets each <= 85 rendered characters,
      main prose word count in [8500, 9500], strict `pdflatex` compatibility (no `fontspec`).
  (d) Exact sequential inclusion of Fig01..Fig16 + tab01..tab07 in `manuscript.tex` and
      FigS1..FigS12 + tabS01..tabS10 in `SI.tex`, zero undefined/uncited BibTeX keys,
      75-85 verified refs with >= 82% in 2022-2026 and 100% live Crossref HTTP-200 DOIs.
  (e) Clean `latexmk -pdf` compilation of `manuscript/manuscript.pdf` and `manuscript/SI.pdf`
      with zero undefined references/citations and PyMuPDF page/margin audit.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

import pymupdf

ROOT = Path("/mnt/e/rse_hydro_flood_mapping")
MS_DIR = ROOT / "manuscript"
TABLES_DIR = ROOT / "outputs" / "tables"

BANNED_PATTERNS: List[Tuple[str, str]] = [
    (r"\bkalman\b", "forbidden 'Kalman' claim"),
    (r"\bsar\s+blackout\b", "forbidden 'SAR blackout' (use 'optical blackout')"),
    (r"\bunder\s+2\s+seconds?\b", "forbidden unverified 'under 2 seconds' claim"),
    (r"\bdelve[sd]?\b", "banned AI cliche 'delve'"),
    (r"\btapestry\b", "banned AI cliche 'tapestry'"),
    (r"\btestament\b", "banned AI cliche 'testament'"),
    (r"\bgame[\-\s]?changer\b", "banned AI cliche 'game-changer'"),
    (r"\bparadigm\s+shift\b", "banned AI cliche 'paradigm shift'"),
    (r"\bseamlessly\b", "banned AI cliche 'seamlessly'"),
    (r"\b(?:crucial|pivotal)\s+role\b", "banned AI cliche 'crucial/pivotal role'"),
    (r"\bunlock\s+the\s+potential\b", "banned AI cliche 'unlock the potential'"),
    (r"(?:^|[.!?]\s+)(?:Notably|Importantly),", "banned repetitive starter 'Notably,/Importantly,'"),
    (r"\bblow-ups?\b", "dramatic phrase 'blow-up(s)'"),
    (r"\bcollapses?\s+completely\b", "dramatic phrase 'collapse(s) completely'"),
    (r"\brazor-(?:sharp|clean)\b", "dramatic phrase 'razor-sharp/clean'"),
    (r"\bcompletely\s+eliminates?\b", "dramatic phrase 'completely eliminate(s)'"),
]

LEGACY_MACROS = [
    r"\\VTwo[A-Za-z]+", r"\\MZero", r"\\MOne", r"\\MTwo", r"\\MThree",
    r"\\TotalChips", r"\\TestChips", r"\\TrainChips", r"\\ValChips", r"\\OODValidPx",
]

# Case-sensitive raw code/audit identifier checks (applied after stripping \label/\ref/\includegraphics/\input)
FORBIDDEN_INTERNAL_TAGS = [
    (r"P0-0\d", "internal audit tag P0-0x"),
    (r"Stage[\-\s~]V[24]", "internal workflow stage tag"),
    (r"\bV[24][\.\-][0-9]", "internal workflow version tag"),
    (r"\bStage-A\b", "internal pretraining label 'Stage-A'"),
    (r"\bCorresponding Author\b", "placeholder 'Corresponding Author'"),
    (r"corresponding\.author@institution\.edu", "placeholder email"),
    (r"\bMctlormick\b", "BibTeX author OCR typo 'Mctlormick'"),
    (r"\\texttt\{", "forbidden monospace \\texttt{} code token"),
    (r"Ours(?:_|\\_)", "raw codebase identifier 'Ours_'"),
    (r"V2(?:_|\\_)", "raw codebase identifier 'V2_'"),
    (r"s1(?:_|\\_)only", "raw mode identifier 's1_only'"),
    (r"s1(?:_|\\_)s2", "raw mode identifier 's1_s2'"),
    (r"W2W(?:_|\\_)", "raw scene identifier 'W2W_'"),
    (r"E7(?:_|\\_)", "raw scene identifier 'E7_'"),
    (r"D[1-4](?:_|\\_)", "raw comparator code 'D1_..D4_'"),
    (r"B[1-3](?:_|\\_)", "raw baseline code 'B1_..B3_'"),
    (r"Bolivia(?:_|\\_)432776", "raw chip identifier 'Bolivia_432776'"),
    (r"s2(?:_|\\_)cloud(?:_|\\_)prob", "raw variable identifier 's2_cloud_prob'"),
    (r"VH_\{prc\}", "Table S1 subscript typo 'VH_{prc}'"),
    (r"cirras|cirus", "SI equation subscript typo 'cirras/cirus'"),
]


def _audit_live_dois(bib_txt: str) -> Tuple[int, int, List[str]]:
    """Verify live Crossref HTTP 200 resolution across all DOIs in references.bib (with 1 retry)."""
    ua = "HydroFloodNet-RSE-Linter/2.0 (mailto:caohy@chd.edu.cn)"
    blocks = re.split(r"\n(?=@)", bib_txt.strip())
    ok_cnt = 0
    bad_list: List[str] = []
    for b in blocks:
        km = re.search(r"@\w+\{([^,]+),", b)
        dm = re.search(r"doi\s*=\s*\{([^}]+)\}", b, re.I)
        if not km:
            continue
        key = km.group(1).strip()
        doi = dm.group(1).strip() if dm else ""
        if not doi:
            bad_list.append(f"{key}: missing DOI")
            continue
        url = f"https://api.crossref.org/works/{urllib.parse.quote(doi, safe='')}"
        resolved = False
        last_err = ""
        for _ in range(2):
            req = urllib.request.Request(url, headers={"User-Agent": ua, "Accept": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=18) as resp:
                    if resp.status == 200:
                        resolved = True
                        break
                    last_err = f"HTTP {resp.status}"
            except Exception as exc:
                last_err = str(exc)[:60]
                time.sleep(0.5)
        if resolved:
            ok_cnt += 1
        else:
            bad_list.append(f"{key} ({doi}): {last_err}")
        time.sleep(0.03)
    return ok_cnt, len(blocks), bad_list


def _load_macros() -> Dict[str, str]:
    txt = (MS_DIR / "generated_macros.tex").read_text(encoding="utf-8")
    return dict(re.findall(r"^\\newcommand\{\\([A-Za-z]+)\}\{(.+)\}$", txt, flags=re.MULTILINE))


def _expand_macros(s: str, macros: Dict[str, str]) -> str:
    def _rep(m: re.Match) -> str:
        k = m.group(1)
        return macros.get(k, m.group(0)).replace(r"\%", "%")
    s = re.sub(r"\\(VFour[A-Za-z]+)\{\}", _rep, s)
    s = re.sub(r"\\(VFour[A-Za-z]+)\b", _rep, s)
    s = s.replace(r"\%", "%")
    return s


def _strip_tex_words(s: str, macros: Dict[str, str]) -> List[str]:
    s = re.sub(r"%.*", "", s)
    s = _expand_macros(s, macros)
    s = re.sub(r"\\(begin|end)\{[^}]+\}", " ", s)
    s = re.sub(r"\\(citep|citet|ref|eqref|label|input|includegraphics|usepackage|newcommand|journal|bibliographystyle|bibliography)\b(\[[^\]]*\])?\{[^}]*\}", " ", s)
    s = re.sub(r"\\[A-Za-z]+\*?(\[[^\]]*\])?", " ", s)
    s = re.sub(r"[\{\}\$\[\]\\~]", " ", s)
    return re.findall(r"\b[A-Za-z0-9][A-Za-z0-9\-\.]*\b", s)


def _strip_math_and_comments(s: str) -> str:
    s = re.sub(r"%.*", "", s)
    s = re.sub(r"\\begin\{(equation|align)\*?\}.*?\\end\{\1\*?\}", " ", s, flags=re.S)
    return s


def _strip_tex_identifiers(s: str) -> str:
    s = re.sub(r"%.*", "", s)
    s = re.sub(r"\\(label|ref|eqref|includegraphics|input|url)\{[^}]*\}", " ", s)
    return s


def _compile_pdf(tex_name: str) -> Tuple[bool, str, Dict]:
    cmd = ["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error", tex_name]
    res = subprocess.run(cmd, cwd=str(MS_DIR), capture_output=True, text=True)
    log_path = MS_DIR / tex_name.replace(".tex", ".log")
    log_txt = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""

    undef_cites = re.findall(r"Citation `([^']+)' on page \d+ undefined", log_txt)
    undef_refs = re.findall(r"Reference `([^']+)' on page \d+ undefined", log_txt)
    overfulls = [float(x) for x in re.findall(r"Overfull \\hbox \(([0-9\.]+)pt too wide\)", log_txt)]
    severe_overfulls = [x for x in overfulls if x > 18.0]

    pdf_path = MS_DIR / tex_name.replace(".tex", ".pdf")
    n_pages = 0
    min_margin_pt = None
    if pdf_path.exists():
        doc = pymupdf.open(pdf_path)
        n_pages = len(doc)
        margins = []
        for page in doc:
            r = page.rect
            blocks = page.get_text("blocks")
            if not blocks:
                continue
            x0 = min(b[0] for b in blocks)
            y0 = min(b[1] for b in blocks)
            x1 = max(b[2] for b in blocks)
            y1 = max(b[3] for b in blocks)
            margins.append(min(x0, y0, r.width - x1, r.height - y1))
        min_margin_pt = round(min(margins), 1) if margins else None
        doc.close()

    ok = (res.returncode == 0) and (len(undef_cites) == 0) and (len(undef_refs) == 0) and (n_pages > 0)
    info = {
        "returncode": res.returncode,
        "pages": n_pages,
        "min_page_margin_pt": min_margin_pt,
        "undefined_citations": sorted(set(undef_cites)),
        "undefined_references": sorted(set(undef_refs)),
        "overfull_hbox_gt18pt": severe_overfulls,
    }
    return ok, (res.stdout[-500:] + "\n" + res.stderr[-500:]), info


def main() -> int:
    failures: List[str] = []
    warnings: List[str] = []

    macros = _load_macros()
    ms_txt = (MS_DIR / "manuscript.tex").read_text(encoding="utf-8")
    si_txt = (MS_DIR / "SI.tex").read_text(encoding="utf-8")
    bib_txt = (MS_DIR / "references.bib").read_text(encoding="utf-8")
    bib_keys = set(re.findall(r"@\w+\{([^,]+),", bib_txt))
    bib_years = [int(y) for y in re.findall(r"year\s*=\s*\{?(\d{4})\}?", bib_txt)]
    bib_recent = sum(1 for y in bib_years if 2022 <= y <= 2026)
    bib_pct_recent = 100.0 * bib_recent / max(len(bib_years), 1)

    # 1. Bibliography checks + live HTTP-200 Crossref DOI resolution
    if not (75 <= len(bib_keys) <= 85):
        failures.append(f"references.bib count {len(bib_keys)} outside [75, 85]")
    if bib_pct_recent < 82.0:
        failures.append(f"references.bib 2022-2026 share {bib_pct_recent:.1f}% < 82%")
    doi_ok, doi_tot, doi_bad = _audit_live_dois(bib_txt)
    if doi_bad or doi_ok != doi_tot:
        failures.append(f"Live Crossref HTTP-200 DOI check failed ({doi_ok}/{doi_tot}): {doi_bad[:5]}")

    # 1b. Internal workflow tag, standalone NaN/nan, and blank table data row checks
    scan_targets = [
        ("generated_macros.tex", (MS_DIR / "generated_macros.tex").read_text(encoding="utf-8")),
        ("manuscript.tex", ms_txt),
        ("SI.tex", si_txt),
        ("references.bib", bib_txt),
    ]
    for tp in sorted((MS_DIR / "tables").glob("*.tex")):
        ttxt_raw = tp.read_text(encoding="utf-8")
        scan_targets.append((f"tables/{tp.name}", ttxt_raw))
        # Check for blank / all-dash data rows in Booktabs tables
        for ln_no, ln in enumerate(ttxt_raw.splitlines(), 1):
            if "&" in ln and ln.strip().endswith(r"\\") and not ln.strip().startswith(r"\multicolumn"):
                cells = [c.strip() for c in ln.rstrip("\\").strip().split("&")]
                data_cells = [c for c in cells[1:] if c != ""]
                if data_cells and all(c in ("--", "---", "nan", "NaN") for c in data_cells):
                    failures.append(f"tables/{tp.name} L{ln_no}: all-blank/dash data row: {ln.strip()[:80]}")

    for tname, ttxt in scan_targets:
        clean_t = _strip_tex_identifiers(ttxt)
        for pat, desc in FORBIDDEN_INTERNAL_TAGS:
            hits = re.findall(pat, clean_t)
            if hits:
                failures.append(f"{tname}: {desc} ({hits[:3]})")
        nan_hits = re.findall(r"(?<![A-Za-z])(?:nan|NaN)(?![A-Za-z])", clean_t)
        # Allow legitimate "zero NaN" / "0 NaN" / "NaN/Inf" safety descriptions in prose
        bad_nans = [m.group(0) for m in re.finditer(r".{0,20}(?<![A-Za-z])(?:nan|NaN)(?![A-Za-z]).{0,20}", clean_t)
                    if not re.search(r"zero\s+NaN|0\s+NaN|NaN\s+(?:artifacts|edge)|NaN\s+or\s+Inf|NaN/Inf|boundary\s+NaNs?", m.group(0), re.I)]
        if bad_nans:
            failures.append(f"{tname}: standalone nan/NaN token detected: {bad_nans[:3]}")

    # 2. pdflatex compatibility checks
    for name, txt in [("manuscript.tex", ms_txt), ("SI.tex", si_txt)]:
        if "fontspec" in txt or "xelatex" in txt.lower():
            failures.append(f"{name}: forbidden XeLaTeX/fontspec package detected")
        if r"\usepackage[T1]{fontenc}" not in txt or r"\usepackage[utf8]{inputenc}" not in txt:
            failures.append(f"{name}: missing standard pdflatex fontenc/inputenc packages")

    # 3. Banned AI cliches, Kalman/SAR-blackout, legacy macros, hardcoded 4-dec metrics, citations
    cited_ms = set()
    for name, txt in [("manuscript.tex", ms_txt), ("SI.tex", si_txt)]:
        prose = _strip_math_and_comments(txt)
        for pat, desc in BANNED_PATTERNS:
            hits = re.findall(pat, prose, flags=re.I | re.M)
            if hits:
                failures.append(f"{name}: {desc} ({len(hits)} hits: {hits[:3]})")
        for pat in LEGACY_MACROS:
            hits = re.findall(pat, prose)
            if hits:
                failures.append(f"{name}: legacy macro {hits[:3]}")
        hardcoded_4dec = re.findall(r"\b0\.\d{4}\b", prose)
        if hardcoded_4dec:
            failures.append(f"{name}: hardcoded 4-decimal number(s) in prose: {sorted(set(hardcoded_4dec))[:6]}")
        used_v4 = set(re.findall(r"\\(VFour[A-Za-z]+)", txt))
        missing_v4 = sorted(used_v4 - set(macros.keys()))
        if missing_v4:
            failures.append(f"{name}: undefined V4 macros: {missing_v4}")
        cited = set()
        for grp in re.findall(r"\\cite[a-z]*\*?(?:\[[^\]]*\])*\{([^}]+)\}", txt):
            for k in grp.split(","):
                cited.add(k.strip())
        missing_cites = sorted(cited - bib_keys)
        if missing_cites:
            failures.append(f"{name}: undefined BibTeX keys: {missing_cites}")
        if name == "manuscript.tex":
            cited_ms = cited

    uncited_bib = sorted(bib_keys - cited_ms)
    if uncited_bib:
        failures.append(f"references.bib contains {len(uncited_bib)} keys not cited in manuscript.tex: {uncited_bib[:5]}")

    # 4. Abstract word count, Highlights length, Main body word count
    m_abs = re.search(r"\\begin\{abstract\}(.+?)\\end\{abstract\}", ms_txt, re.S)
    abs_wc = len(_strip_tex_words(m_abs.group(1), macros)) if m_abs else 0
    if not (230 <= abs_wc <= 260):
        failures.append(f"manuscript.tex Abstract word count {abs_wc} outside [230, 260]")

    m_hl = re.search(r"\\begin\{highlights\}(.+?)\\end\{highlights\}", ms_txt, re.S)
    hl_bullets = [b.strip() for b in re.findall(r"\\item\s+(.+)", m_hl.group(1))] if m_hl else []
    hl_lengths = [len(_expand_macros(b, macros)) for b in hl_bullets]
    if len(hl_bullets) != 4:
        failures.append(f"Expected exactly 4 Highlights bullets, found {len(hl_bullets)}")
    for idx, (b, ln) in enumerate(zip(hl_bullets, hl_lengths), 1):
        if ln > 85:
            failures.append(f"Highlight #{idx} length {ln} > 85 chars: {_expand_macros(b, macros)!r}")

    m_body = re.search(r"\\section\{Introduction\}(.+?)\\section\*\{Data", ms_txt, re.S)
    body_wc = len(_strip_tex_words(m_body.group(1), macros)) if m_body else 0
    if not (8500 <= body_wc <= 9500):
        failures.append(f"manuscript.tex main body word count {body_wc} outside [8500, 9500]")

    m_si_body = re.search(r"\\section\{.+", si_txt, re.S)
    si_wc = len(_strip_tex_words(m_si_body.group(0), macros)) if m_si_body else 0

    # 5. Exact sequential Figure & Table inclusion completeness
    fig_seq = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{(Fig\d+\.pdf)\}", ms_txt)
    expected_figs = [f"Fig{i:02d}.pdf" for i in range(1, 17)]
    if fig_seq != expected_figs:
        failures.append(f"manuscript.tex figure order mismatch: got {fig_seq}")
    for i in range(1, 8):
        if f"tables/tab{i:02d}.tex" not in ms_txt:
            failures.append(f"manuscript.tex missing tables/tab{i:02d}.tex")

    si_fig_seq = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{(FigS\d+\.pdf)\}", si_txt)
    expected_si_figs = [f"FigS{i}.pdf" for i in range(1, 13)]
    if si_fig_seq != expected_si_figs:
        failures.append(f"SI.tex figure order mismatch: got {si_fig_seq}")
    for i in range(1, 11):
        if f"tables/tabS{i:02d}.tex" not in si_txt:
            failures.append(f"SI.tex missing tables/tabS{i:02d}.tex")

    # 6. Compile both PDFs via latexmk -pdf
    ok_ms, log_ms_tail, info_ms = _compile_pdf("manuscript.tex")
    ok_si, log_si_tail, info_si = _compile_pdf("SI.tex")
    if not ok_ms:
        failures.append(f"manuscript.pdf build/ref check failed: {info_ms}\n{log_ms_tail[-300:]}")
    else:
        # Verify ALL 16 main figures appear strictly BEFORE References in manuscript.pdf
        doc_ms = pymupdf.open(MS_DIR / "manuscript.pdf")
        ref_page = None
        fig_pages = {}
        for pno, page in enumerate(doc_ms, 1):
            ptxt = page.get_text("text")
            if ref_page is None and re.search(r"^References\s*$", ptxt, re.M):
                ref_page = pno
            for fm in re.finditer(r"Figure\s+(\d+):", ptxt):
                fig_pages[int(fm.group(1))] = pno
        doc_ms.close()
        if ref_page is not None:
            late_figs = {k: v for k, v in fig_pages.items() if v >= ref_page}
            if late_figs:
                failures.append(f"manuscript.pdf figures floating onto/after References (p.{ref_page}): {late_figs}")
        info_ms["references_start_page"] = ref_page
        info_ms["last_figure_page"] = max(fig_pages.values()) if fig_pages else None
    if not ok_si:
        failures.append(f"SI.pdf build/ref check failed: {info_si}\n{log_si_tail[-300:]}")
    if info_ms.get("overfull_hbox_gt18pt"):
        warnings.append(f"manuscript.pdf overfull hboxes >18pt: {info_ms['overfull_hbox_gt18pt']}")
    if info_si.get("overfull_hbox_gt18pt"):
        warnings.append(f"SI.pdf overfull hboxes >18pt: {info_si['overfull_hbox_gt18pt']}")

    report = {
        "passed": len(failures) == 0,
        "abstract_words": abs_wc,
        "main_body_words": body_wc,
        "si_body_words": si_wc,
        "highlights_count": len(hl_bullets),
        "highlights_char_lengths": hl_lengths,
        "references_total": len(bib_keys),
        "references_cited_in_main": len(cited_ms),
        "references_http200": doi_ok,
        "references_2022_2026": bib_recent,
        "references_2022_2026_pct": round(bib_pct_recent, 1),
        "main_figures_exact_1_to_16": fig_seq == expected_figs,
        "si_figures_exact_1_to_12": si_fig_seq == expected_si_figs,
        "manuscript_pdf": info_ms,
        "si_pdf": info_si,
        "warnings": warnings,
        "failures": failures,
    }
    (TABLES_DIR / "v4_11_lint_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("=" * 74)
    print(f"V4 RSE LINT & BUILD AUDIT: {'PASS' if report['passed'] else 'FAIL'}")
    print(f"  Abstract words   : {abs_wc} (target 230-260)")
    print(f"  Main body words  : {body_wc} (target 8500-9500)")
    print(f"  SI body words    : {si_wc}")
    print(f"  Highlights chars : {hl_lengths} (4 bullets, each <= 85)")
    print(f"  References       : {len(bib_keys)} verified | Cited: {len(cited_ms)}/{len(bib_keys)} | HTTP 200: {doi_ok}/{doi_tot} | 2022-2026: {bib_recent}/{len(bib_keys)} ({bib_pct_recent:.1f}%)")
    print(f"  manuscript.pdf   : {info_ms['pages']} pages | min_margin={info_ms['min_page_margin_pt']} pt | undef_cites={len(info_ms['undefined_citations'])} | undef_refs={len(info_ms['undefined_references'])}")
    print(f"  SI.pdf           : {info_si['pages']} pages | min_margin={info_si['min_page_margin_pt']} pt | undef_cites={len(info_si['undefined_citations'])} | undef_refs={len(info_si['undefined_references'])}")
    if warnings:
        print("  Warnings:", warnings)
    if failures:
        print("  Failures:")
        for f in failures:
            print(f"    - {f}")
    print("=" * 74)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
