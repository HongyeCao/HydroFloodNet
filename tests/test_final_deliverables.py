#!/usr/bin/env python3
"""End-to-End Final Deliverables Audit Suite.

Verifies both submission-ready deliverables without modifying `data/raw/`:
  1. Elsevier Editorial Manager Flat Submission Bundle (`deliverables/elsevier_submission_flat/`)
  2. Open-Research Archival Package (`deliverables/release_package/`)

Assertions cover:
  - Strict zero-subdirectory flat bundle & editable source ZIP integrity
  - Standalone flat-directory LaTeX + BibTeX compilation with zero broken refs/citations
  - Highlights compliance (strictly 4 bullets, each <= 85 characters including spaces)
  - Double-blind anonymization & Title Page / Cover Letter requirements
  - Vector Graphical Abstract integrity (0 Type 3 fonts, verified numbers)
  - Exact numerical parity between rendered `manuscript_flat.pdf` and `Source_Data.xlsx`
  - Archival release package completeness, `.zenodo.json`, `environment.yml`, zero raw GeoTIFFs,
    and full cryptographic `SHA256SUMS.txt` verification
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

import pandas as pd
import pymupdf
import pytest
import yaml

ROOT = Path("/mnt/e/rse_hydro_flood_mapping")
FLAT_DIR = ROOT / "deliverables" / "elsevier_submission_flat"
ZIP_DELIV = ROOT / "deliverables" / "elsevier_editable_source.zip"
ZIP_FLAT = FLAT_DIR / "elsevier_editable_source.zip"
REL_DIR = ROOT / "deliverables" / "release_package"
SOURCE_XLSX = ROOT / "outputs" / "tables" / "Source_Data.xlsx"
RAW_MANIFEST = ROOT / "data" / "raw" / "sha256_manifest.json"

MAIN_FIGURES = [f"Fig0{i}.pdf" for i in range(1, 9)]
STANDALONE_DOCS = [
    "manuscript.tex",
    "manuscript_flat.tex",
    "manuscript_single_blind.tex",
    "manuscript_double_blind.tex",
    "Title_Page.tex",
    "Highlights.tex",
    "Cover_Letter_RSE.tex",
    "Cover_Letter_ISPRS.tex",
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _extract_pdf_text(pdf_path: Path) -> str:
    doc = pymupdf.open(pdf_path)
    chunks = [page.get_text("text") for page in doc]
    doc.close()
    return "\n".join(chunks)


# =============================================================================
# 1. Raw Data Integrity (Never Modified)
# =============================================================================

def test_raw_data_manifest_intact_and_readonly() -> None:
    assert RAW_MANIFEST.exists(), "Missing data/raw/sha256_manifest.json"
    # Verify read-only bit (owner write bit cleared)
    mode = RAW_MANIFEST.stat().st_mode
    assert (mode & 0o222) == 0, "data/raw/sha256_manifest.json should remain read-only"


# =============================================================================
# 2. Elsevier Flat Directory Structure & Source Flattening
# =============================================================================

def test_elsevier_flat_directory_zero_subdirectories_and_required_files() -> None:
    assert FLAT_DIR.is_dir(), f"Missing flat submission directory: {FLAT_DIR}"
    subdirs = [p.name for p in FLAT_DIR.iterdir() if p.is_dir()]
    assert subdirs == [], f"Flat directory must contain ZERO subdirectories, found: {subdirs}"

    required = (
        STANDALONE_DOCS
        + [Path(d).with_suffix(".pdf").name for d in STANDALONE_DOCS]
        + [
            "references.bib",
            "generated_macros.tex",
            "Highlights.txt",
            "Graphical_Abstract.pdf",
            "elsevier_editable_source.zip",
        ]
        + MAIN_FIGURES
    )
    missing = [f for f in required if not (FLAT_DIR / f).is_file()]
    assert missing == [], f"Missing required files in flat directory: {missing}"


def test_flattened_tex_inlining_bare_paths_and_stripped_comments() -> None:
    for fname in [
        "manuscript_flat.tex",
        "manuscript_single_blind.tex",
        "manuscript_double_blind.tex",
    ]:
        txt = (FLAT_DIR / fname).read_text(encoding="utf-8")
        # Zero remaining \input{...}
        assert not re.search(r"\\input\{", txt), f"Uninlined \\input found in {fname}"
        # Zero \graphicspath
        assert not re.search(r"\\graphicspath\{", txt), f"\\graphicspath not removed in {fname}"
        # All \includegraphics use bare filenames
        fig_refs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", txt)
        assert len(fig_refs) == 8, f"Expected 8 main figures in {fname}, found {len(fig_refs)}"
        for ref in fig_refs:
            assert "/" not in ref and "\\" not in ref, f"Non-bare figure path in {fname}: {ref}"
            assert ref in MAIN_FIGURES, f"Unexpected figure reference in {fname}: {ref}"
        # Zero full-line comments
        full_line_comments = [ln for ln in txt.splitlines() if ln.lstrip().startswith("%")]
        assert full_line_comments == [], f"Non-academic comments remain in {fname}: {full_line_comments[:3]}"


def test_double_blind_anonymization_and_title_page_and_cover_letters() -> None:
    db_txt = (FLAT_DIR / "manuscript_double_blind.tex").read_text(encoding="utf-8")
    for forbidden in [
        "Beijing",
        "corresponding.author@institution.edu",
        "Department of Earth Observation",
        "/mnt/e/",
        "hong1233718",
    ]:
        assert forbidden not in db_txt, f"Double-blind leakage of '{forbidden}'"
    assert "Anonymous Authors" in db_txt

    tp_txt = (FLAT_DIR / "Title_Page.tex").read_text(encoding="utf-8")
    for required_section in [
        "Authors:",
        "Affiliations:",
        "Corresponding Author:",
        "Acknowledgements",
        "Funding",
        "CRediT Authorship Contribution Statement",
        "Declaration of Competing Interest",
        "Declaration of Generative AI",
    ]:
        assert required_section in tp_txt, f"Title_Page.tex missing required block: {required_section}"

    rse_txt = (FLAT_DIR / "Cover_Letter_RSE.tex").read_text(encoding="utf-8")
    assert "Remote Sensing of Environment" in rse_txt
    assert "hybrid subscription" in rse_txt.lower()
    assert "non-open access" in rse_txt.lower()
    assert "reproducib" in rse_txt.lower()

    isprs_txt = (FLAT_DIR / "Cover_Letter_ISPRS.tex").read_text(encoding="utf-8")
    assert "ISPRS Journal of Photogrammetry and Remote Sensing" in isprs_txt
    assert "hybrid subscription" in isprs_txt.lower()
    assert "non-open access" in isprs_txt.lower()
    assert "reproducib" in isprs_txt.lower()


# =============================================================================
# 3. Highlights Compliance (Strictly 4 Bullets, Each <= 85 Chars)
# =============================================================================

def test_highlights_strictly_4_bullets_and_max_85_chars() -> None:
    hl_txt = (FLAT_DIR / "Highlights.txt").read_text(encoding="utf-8")
    lines = [ln.strip() for ln in hl_txt.splitlines() if ln.strip()]
    assert len(lines) == 4, f"Highlights.txt must have strictly 4 bullets, found {len(lines)}"
    plain_bullets = []
    for ln in lines:
        assert len(ln) <= 85, f"Highlights.txt line exceeds 85 chars ({len(ln)}): {ln}"
        bullet = re.sub(r"^[-*•]\s+", "", ln)
        assert len(bullet) <= 85, f"Highlights.txt bullet exceeds 85 chars ({len(bullet)}): {bullet}"
        plain_bullets.append(bullet)

    hl_tex = (FLAT_DIR / "Highlights.tex").read_text(encoding="utf-8")
    tex_items = re.findall(r"\\item\s+(.+)", hl_tex)
    assert len(tex_items) == 4, f"Highlights.tex must have strictly 4 items, found {len(tex_items)}"
    for item, plain in zip(tex_items, plain_bullets):
        unescaped = item.replace(r"\%", "%").replace(r"\&", "&").replace(r"\_", "_").strip()
        assert len(unescaped) <= 85, f"Highlights.tex bullet exceeds 85 chars ({len(unescaped)}): {unescaped}"
        assert unescaped == plain, f"Mismatch between Highlights.tex and Highlights.txt: {unescaped} != {plain}"


# =============================================================================
# 4. Graphical Abstract & Compiled PDF Quality + Standalone Flat Recompile Test
# =============================================================================

def test_all_flat_pdfs_valid_zero_type3_and_zero_unresolved_markers() -> None:
    pdfs_to_check = [Path(d).with_suffix(".pdf").name for d in STANDALONE_DOCS] + [
        "Graphical_Abstract.pdf"
    ]
    for pdf_name in pdfs_to_check:
        pdf_path = FLAT_DIR / pdf_name
        assert pdf_path.exists() and pdf_path.stat().st_size > 1024, f"Missing or tiny PDF: {pdf_name}"
        doc = pymupdf.open(pdf_path)
        assert len(doc) >= 1, f"PDF has 0 pages: {pdf_name}"
        for pno, page in enumerate(doc, start=1):
            for f in page.get_fonts():
                assert "type3" not in str(f[2]).lower(), f"Type 3 font in {pdf_name} page {pno}: {f}"
            txt = page.get_text("text")
            assert not re.search(r"(\?\?|\[!\])", txt), f"Unresolved reference marker in {pdf_name} page {pno}"
        doc.close()

    ga_text = _extract_pdf_text(FLAT_DIR / "Graphical_Abstract.pdf")
    for token in ["HydroFloodNet", "0.831", "93.4%", "93.7%", "10.0%"]:
        assert token in ga_text, f"Graphical_Abstract.pdf missing verified metric token '{token}'"


def test_isolated_flat_directory_compilation_zero_broken_refs() -> None:
    """Copy editable source zip into an empty temp flat directory and compile manuscript_flat.tex."""
    assert ZIP_DELIV.exists() and ZIP_FLAT.exists()
    assert _sha256(ZIP_DELIV) == _sha256(ZIP_FLAT), "ZIP copies differ"

    with zipfile.ZipFile(ZIP_DELIV, "r") as zf:
        assert zf.testzip() is None, "Corrupted entry in elsevier_editable_source.zip"
        names = zf.namelist()
        assert all("/" not in n and "\\" not in n for n in names), "ZIP must be strictly flat (no subdirs)"
        for req in ["manuscript_flat.tex", "manuscript_double_blind.tex", "references.bib", "Graphical_Abstract.pdf"] + MAIN_FIGURES:
            assert req in names, f"Missing {req} inside elsevier_editable_source.zip"

        env = os.environ.copy()
        local_bin = str(Path.home() / ".local" / "bin")
        if local_bin not in env.get("PATH", ""):
            env["PATH"] = f"{local_bin}:{env.get('PATH', '')}"

        with tempfile.TemporaryDirectory(prefix="flat_compile_audit_") as tmpdir:
            tmp = Path(tmpdir)
            zf.extractall(tmp)
            # Confirm ZERO subdirectories after extraction
            assert [p for p in tmp.iterdir() if p.is_dir()] == []

            for target_tex in ["manuscript_flat.tex", "manuscript_double_blind.tex"]:
                stem = Path(target_tex).stem
                for cmd in [
                    ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", target_tex],
                    ["bibtex", stem],
                    ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", target_tex],
                    ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", target_tex],
                ]:
                    res = subprocess.run(
                        cmd,
                        cwd=str(tmp),
                        env=env,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        timeout=180,
                        check=False,
                    )
                    assert res.returncode == 0, f"Command {' '.join(cmd)} failed:\n{res.stdout[-1500:]}"

                log_txt = (tmp / f"{stem}.log").read_text(encoding="utf-8", errors="ignore")
                blg_txt = (tmp / f"{stem}.blg").read_text(encoding="utf-8", errors="ignore")
                assert not re.search(r"Citation .* undefined|There were undefined citations", log_txt)
                assert not re.search(r"Reference .* undefined|There were undefined references", log_txt)
                assert not re.search(r"Undefined control sequence", log_txt)
                assert not re.search(r"Label .* multiply defined", log_txt)
                assert not any("Warning--" in ln or "error message" in ln.lower() for ln in blg_txt.splitlines())
                assert (tmp / f"{stem}.pdf").stat().st_size > 500_000


# =============================================================================
# 5. Exact Number Consistency: manuscript_flat.pdf <-> Source_Data.xlsx
# =============================================================================

def test_exact_number_consistency_manuscript_flat_pdf_vs_source_data_xlsx() -> None:
    pdf_text = _extract_pdf_text(FLAT_DIR / "manuscript_flat.pdf")
    # Normalize whitespace for reliable substring checks across line wraps
    norm_pdf = re.sub(r"\s+", " ", pdf_text)

    # 1. Overall OOD metrics (S1+S2 and S1-only) from Source_Data.xlsx
    overall = pd.read_excel(SOURCE_XLSX, sheet_name="OOD_Metrics_Overall")
    full = overall[overall["inference_mode"] == "s1_s2_cloud_filtered"].set_index("model")
    s1 = overall[overall["inference_mode"] == "s1_only"].set_index("model")

    for model in ["M0", "M1", "M2", "M3"]:
        for col in ["iou", "f1", "precision", "recall", "macro_chip_iou", "brier", "ece", "mono_violation"]:
            val_str = f"{float(full.loc[model, col]):.4f}"
            assert val_str in norm_pdf, (
                f"Overall S1+S2 {model}.{col}={val_str} from Source_Data.xlsx missing in manuscript_flat.pdf"
            )
        # Also verify S1-only pooled IoU and macro IoU
        for col in ["iou", "macro_chip_iou"]:
            val_str = f"{float(s1.loc[model, col]):.4f}"
            assert val_str in norm_pdf, (
                f"Overall S1-only {model}.{col}={val_str} from Source_Data.xlsx missing in manuscript_flat.pdf"
            )

    # Verify derived gains & relative reductions computed directly from Source_Data.xlsx
    gain_m3_m0_pp = (float(full.loc["M3", "iou"]) - float(full.loc["M0", "iou"])) * 100.0
    mono_red_pct = (1.0 - float(full.loc["M3", "mono_violation"]) / float(full.loc["M2", "mono_violation"])) * 100.0
    upland_red_pct = (1.0 - float(full.loc["M3", "upland_fpr"]) / float(full.loc["M0", "upland_fpr"])) * 100.0
    arid_red_pct = (1.0 - float(full.loc["M3", "arid_fpr"]) / float(full.loc["M0", "arid_fpr"])) * 100.0
    brier_red_pct = (1.0 - float(full.loc["M3", "brier"]) / float(full.loc["M0", "brier"])) * 100.0
    ece_red_pct = (1.0 - float(full.loc["M3", "ece"]) / float(full.loc["M0", "ece"])) * 100.0

    for label, expected in [
        ("GainIoUM3vsM0", f"+{gain_m3_m0_pp:.2f}"),
        ("RelRedMonoM3vsM2", f"{mono_red_pct:.1f}%"),
        ("RelRedUplandM3vsM0", f"{upland_red_pct:.1f}%"),
        ("RelRedAridM3vsM0", f"{arid_red_pct:.1f}%"),
        ("RelRedBrierM3vsM0", f"{brier_red_pct:.1f}%"),
        ("RelRedECEM3vsM0", f"{ece_red_pct:.1f}%"),
    ]:
        assert expected in norm_pdf, f"Derived metric {label}={expected} missing in manuscript_flat.pdf"

    # 2. Event-level OOD metrics from Source_Data.xlsx
    events = pd.read_excel(SOURCE_XLSX, sheet_name="OOD_Metrics_Events")
    ev_full = events[events["inference_mode"] == "s1_s2_cloud_filtered"]
    for ev_name in ["Bolivia", "Somalia", "Spain", "Sri-Lanka"]:
        for model in ["M0", "M3"]:
            row = ev_full[(ev_full["event"] == ev_name) & (ev_full["model"] == model)].iloc[0]
            iou_str = f"{float(row['iou']):.4f}"
            assert iou_str in norm_pdf, f"Event {ev_name} {model} IoU={iou_str} missing in manuscript_flat.pdf"

    # 3. Stratified extremes (Dense Canopy LAI >= 2.5, High Upland HAND >= 15 m, High Turbidity NDTI >= 0.05)
    strat = pd.read_excel(SOURCE_XLSX, sheet_name="Fig04_Stratified_S1S2")
    for var_name in ["MODIS_LAI", "MERIT_HAND", "S2_NDTI"]:
        sub = strat[(strat["variable"] == var_name) & (strat["bin_idx"] == 4)]
        for model in ["M0", "M3"]:
            val_str = f"{float(sub[sub['model'] == model].iloc[0]['iou']):.4f}"
            assert val_str in norm_pdf, f"Stratified {var_name} bin4 {model} IoU={val_str} missing in manuscript_flat.pdf"

    # 4. Operational Baseline B_op from Source_Data.xlsx
    bop = pd.read_excel(SOURCE_XLSX, sheet_name="Rob1_Operational_Baseline")
    bop_all = bop[(bop["variant"] == "B_op") & (bop["scope"] == "ALL_OOD")].iloc[0]
    bop_iou_str = f"{float(bop_all['iou']):.4f}"
    bop_gain_pp = (float(full.loc["M3", "iou"]) - float(bop_all["iou"])) * 100.0
    assert bop_iou_str in norm_pdf, f"B_op IoU={bop_iou_str} missing in manuscript_flat.pdf"
    assert f"+{bop_gain_pp:.2f}" in norm_pdf, f"B_op gain +{bop_gain_pp:.2f} missing in manuscript_flat.pdf"

    # 5. Dataset chip counts & valid OOD pixels from Fig01_Global_Events & OOD_Metrics_Overall
    ev_tbl = pd.read_excel(SOURCE_XLSX, sheet_name="Fig01_Global_Events")
    total_chips = int(ev_tbl["n_chips"].sum())
    test_chips = int(full.loc["M3", "n_chips"])
    valid_px_m = float(full.loc["M3", "valid_px"]) / 1e6
    for token in [str(total_chips), str(test_chips), f"{valid_px_m:.2f}"]:
        assert token in norm_pdf, f"Dataset count token '{token}' missing in manuscript_flat.pdf"


# =============================================================================
# 6. Open-Research Archival Package (`deliverables/release_package/`)
# =============================================================================

def test_release_package_structure_metadata_and_no_bulky_files() -> None:
    assert REL_DIR.is_dir(), f"Missing release package directory: {REL_DIR}"

    required_paths = [
        "README.md",
        "LICENSE",
        ".zenodo.json",
        "environment.yml",
        "reproduce_all.sh",
        "Source_Data.xlsx",
        "SHA256SUMS.txt",
        "configs/experiment.yaml",
        "configs/physics_spec.md",
        "scripts/01_download_sen1floods11.py",
        "scripts/02_gee_covariates.py",
        "scripts/03_train_ablation.py",
        "scripts/04_diagnose_and_plot.py",
        "scripts/05_export_macros.py",
        "scripts/08_flatten_elsevier_tex.py",
        "scripts/08e_generate_graphical_abstract.py",
        "scripts/09_build_release_package.py",
        "scripts/models/hydro_flood_net.py",
        "scripts/models/hydro_graph.py",
        "scripts/models/physics_loss.py",
        "tests/test_phase1_data.py",
        "tests/test_phase2_model.py",
        "tests/test_phase3_results.py",
        "tests/test_final_deliverables.py",
        "metadata/chip_catalog.csv",
        "metadata/ood_splits.json",
        "metadata/raw_sha256_manifest.json",
        "outputs/tables/ood_metrics_ledger.csv",
        "outputs/tables/Source_Data.xlsx",
    ]
    missing = [p for p in required_paths if not (REL_DIR / p).is_file()]
    assert missing == [], f"Missing files in release_package: {missing}"

    # Verify Source_Data.xlsx byte-for-byte parity
    src_hash = _sha256(SOURCE_XLSX)
    assert _sha256(REL_DIR / "Source_Data.xlsx") == src_hash
    assert _sha256(REL_DIR / "outputs" / "tables" / "Source_Data.xlsx") == src_hash

    # Verify ZERO bulky raw GeoTIFFs / NPZs / checkpoints / __pycache__
    forbidden_exts = {".tif", ".tiff", ".npz", ".npy", ".pt", ".pth", ".ckpt"}
    bad_files = [
        str(p.relative_to(REL_DIR))
        for p in REL_DIR.rglob("*")
        if (p.is_file() and p.suffix.lower() in forbidden_exts) or ("__pycache__" in p.parts)
    ]
    assert bad_files == [], f"Forbidden bulky/cache files found in release_package: {bad_files}"

    # Validate .zenodo.json schema
    zenodo = json.loads((REL_DIR / ".zenodo.json").read_text(encoding="utf-8"))
    for key in ["title", "upload_type", "version", "access_right", "license", "description", "creators", "keywords"]:
        assert key in zenodo and zenodo[key], f".zenodo.json missing/empty key: {key}"

    # Validate environment.yml YAML structure
    env_cfg = yaml.safe_load((REL_DIR / "environment.yml").read_text(encoding="utf-8"))
    assert env_cfg.get("name") == "hydrofloodnet"
    assert isinstance(env_cfg.get("dependencies"), list) and len(env_cfg["dependencies"]) >= 3

    # Validate README.md contains one-command reproduction instructions
    readme = (REL_DIR / "README.md").read_text(encoding="utf-8")
    assert "bash reproduce_all.sh" in readme
    assert "sha256sum -c SHA256SUMS.txt" in readme


def test_release_package_sha256sums_complete_and_verified() -> None:
    sums_path = REL_DIR / "SHA256SUMS.txt"
    lines = [ln.strip() for ln in sums_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) >= 40, f"Too few entries in SHA256SUMS.txt: {len(lines)}"

    listed_rel_paths = set()
    for ln in lines:
        m = re.fullmatch(r"([0-9a-f]{64})  (.+)", ln)
        assert m, f"Malformed SHA256SUMS line: {ln}"
        expected_hash, rel_path = m.group(1), m.group(2)
        fpath = REL_DIR / rel_path
        assert fpath.is_file(), f"Hashed file missing: {rel_path}"
        actual_hash = _sha256(fpath)
        assert actual_hash == expected_hash, f"SHA-256 mismatch for {rel_path}"
        listed_rel_paths.add(rel_path)

    # Confirm every archival file in release_package/ (except .git/ and SHA256SUMS.txt) is covered
    actual_rel_paths = {
        p.relative_to(REL_DIR).as_posix()
        for p in REL_DIR.rglob("*")
        if p.is_file()
        and p.name != "SHA256SUMS.txt"
        and ".git" not in p.relative_to(REL_DIR).parts
    }
    untracked = sorted(actual_rel_paths - listed_rel_paths)
    assert untracked == [], f"Files in release_package not covered by SHA256SUMS.txt: {untracked}"


# =============================================================================
# 7. Open-Science Archival Git Hygiene, Zenodo Manifest & DOI Back-Injection
# =============================================================================

def test_release_package_git_hygiene_and_50mb_limit() -> None:
    assert (REL_DIR / ".git").is_dir(), "Missing git repository inside deliverables/release_package/"
    assert (REL_DIR / ".gitignore").is_file(), "Missing strict .gitignore inside deliverables/release_package/"

    status = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=str(REL_DIR),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=True,
    )
    assert status.stdout.strip() == "", f"release_package git working tree is dirty:\n{status.stdout}"

    ls_proc = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=str(REL_DIR),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=True,
    )
    tracked = [p for p in ls_proc.stdout.split("\0") if p]
    assert len(tracked) >= 40, f"Unexpectedly few tracked files in release_package: {len(tracked)}"

    max_bytes = 50 * 1024 * 1024
    forbidden_exts = {".tif", ".tiff", ".npz", ".npy", ".pt", ".pth", ".ckpt", ".pem", ".key"}
    for rel_p in tracked:
        fpath = REL_DIR / rel_p
        assert fpath.is_file(), f"Tracked file missing: {rel_p}"
        assert fpath.stat().st_size <= max_bytes, f"Tracked file exceeds 50 MB: {rel_p}"
        assert fpath.suffix.lower() not in forbidden_exts, f"Forbidden extension tracked: {rel_p}"
        assert ".env" not in Path(rel_p).name.lower(), f"Credential file tracked: {rel_p}"

    for probe in [".env", "credentials.json", "raw_scene.tif", "tensor.npz", "__pycache__/x.pyc"]:
        chk = subprocess.run(
            ["git", "check-ignore", "-q", probe],
            cwd=str(REL_DIR),
            check=False,
        )
        assert chk.returncode == 0, f".gitignore failed to ignore '{probe}'"


def test_zenodo_manifest_payloads_and_doi_macro_back_injection() -> None:
    manifest_path = REL_DIR / "zenodo_deposit_manifest.json"
    release_zip = ROOT / "deliverables" / "release_package_code_and_ledgers.zip"
    assert manifest_path.is_file(), f"Missing {manifest_path}"
    assert release_zip.is_file(), f"Missing {release_zip}"

    with zipfile.ZipFile(release_zip, "r") as zf:
        assert zf.testzip() is None, "Corrupted release_package_code_and_ledgers.zip"
        assert "SHA256SUMS.txt" in zf.namelist()
        assert "Source_Data.xlsx" in zf.namelist()

    zdata = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert zdata["payload_checksums_verified"] is True
    assert zdata["resolved_doi"], "Missing resolved_doi in zenodo_deposit_manifest.json"
    assert len(zdata["payloads"]) == 2

    by_name = {p["filename"]: p for p in zdata["payloads"]}
    assert by_name["release_package_code_and_ledgers.zip"]["sha256"] == _sha256(release_zip)
    assert by_name["Source_Data.xlsx"]["sha256"] == _sha256(SOURCE_XLSX)
    assert zdata["cli_and_curl_instructions"]["curl_step_by_step_production"], "Missing curl instructions"

    # Verify CodeArchiveDOI macro synchronized across generated_macros.tex, manuscript_flat.tex, and manuscript_flat.pdf
    doi = zdata["resolved_doi"]
    macros_txt = (ROOT / "manuscript" / "generated_macros.tex").read_text(encoding="utf-8")
    assert f"\\newcommand{{\\CodeArchiveDOI}}{{{doi}}}" in macros_txt

    flat_tex = (FLAT_DIR / "manuscript_flat.tex").read_text(encoding="utf-8")
    assert f"\\newcommand{{\\CodeArchiveDOI}}{{{doi}}}" in flat_tex

    flat_pdf_text = re.sub(r"\s+", " ", _extract_pdf_text(FLAT_DIR / "manuscript_flat.pdf"))
    assert doi in flat_pdf_text, f"CodeArchiveDOI '{doi}' missing in rendered manuscript_flat.pdf"
