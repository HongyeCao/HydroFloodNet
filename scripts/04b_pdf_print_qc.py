#!/usr/bin/env python3
"""Phase 4b: Publication PDF Print Quality Control (Elsevier RSE / ISPRS Standards).

Inspects Fig01.pdf..Fig08.pdf and FigS1.pdf..FigS6.pdf using PyMuPDF (and `pdffonts` if present):
  (a) Zero Type 3 bitmap fonts; verifies embedded TrueType / Type0 Times New Roman fonts.
  (b) Non-clipped tight bounding boxes with safe outer margins on all 4 sides.
  (c) Legible font sizes when scaled to Elsevier single-column (90 mm) and double-column (190 mm) widths.

Writes detailed structured reports to:
  - outputs/tables/pdf_print_qc_report.json
  - outputs/tables/pdf_print_qc_report.csv
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import pymupdf

ROOT = Path("/mnt/e/rse_hydro_flood_mapping")
FIG_DIR = ROOT / "outputs/figures"
TABLES_DIR = ROOT / "outputs/tables"

REPORT_JSON = TABLES_DIR / "pdf_print_qc_report.json"
REPORT_CSV = TABLES_DIR / "pdf_print_qc_report.csv"

PT_PER_MM = 72.0 / 25.4
SINGLE_COL_MM = 90.0
DOUBLE_COL_MM = 190.0
SINGLE_COL_PT = SINGLE_COL_MM * PT_PER_MM   # 255.12 pt
DOUBLE_COL_PT = DOUBLE_COL_MM * PT_PER_MM   # 538.58 pt

# Stage V2-4A: 8 imagery-centric main figures + 6 imagery-centric SI figures (14 total)
V2_4A_SPECS: List[Tuple[str, str]] = (
    [(f"Fig{i:02d}.pdf", "double") for i in (1, 2, 3, 4, 5, 7, 8, 9)]
    + [(f"FigS{i}.pdf", "double") for i in (1, 2, 3, 4, 5, 10)]
)

# Full V2 (12 main + 10 SI + Graphical Abstract = 23 PDFs)
V2_FULL_SPECS: List[Tuple[str, str]] = (
    [(f"Fig{i:02d}.pdf", "double") for i in range(1, 13)]
    + [(f"FigS{i}.pdf", "double") for i in range(1, 11)]
    + [("Graphical_Abstract.pdf", "double")]
)

# Full V4-4A (16 main + 12 SI + Graphical Abstract = 29 PDFs)
V4_FULL_SPECS: List[Tuple[str, str]] = (
    [(f"Fig{i:02d}.pdf", "double") for i in range(1, 17)]
    + [(f"FigS{i}.pdf", "double") for i in range(1, 13)]
    + [("Graphical_Abstract.pdf", "double")]
)

RAW_CODE_IDENTIFIERS: Tuple[str, ...] = (
    "Ours_Full", "Ours_A3", "Ours_A2", "Ours_A1", "Ours_A0",
    "D1_ResUNet", "D2_SegFormer", "D3_ConvNeXt", "D4_RS_Foundation", "V2_M0_SAR",
    "G0_NoGraph", "G1_Unconditional", "G2_VisibilityOnly", "G3_VarianceOnly", "G4_Full_Reliability",
    "T1_Isotropic", "T2_Permuted", "T3_NoFlatMask",
    "E4_No_Gates", "E4_Sand_Only", "E4_Canopy_Only", "Ref_Matched_A3",
    "E5_RawSigma0", "E5_NoWindAug", "E5_RandomDBJitter",
    "Opt1_MNDWI", "Opt2_S2_", "SAR_ADFI_CD", "B1_Otsu", "B2_BiTemp", "B3_CEMS_GFM",
    "s1_only", "s1_s2_cloud_filtered", "pooled_temp_iou", "event_macro_temp_iou",
    "Pretrain_Scratch", "Pretrain_Unfiltered", "Pretrain_Cleanlab",
    "W2W_Arid_", "W2W_Crop_", "W2W_River_", "E7_Cameroon_", "E7_Mozambique_",
    "U_obs", "p_Holm", "z_VV", "P_Causal", "P_G4", "P_T3", "VV_pre", "v_opt",
    "VV-pre", "T-SAR", "T-MM", "W-out", "U-obs", "z-VV",
)

FIGURE_SPECS: List[Tuple[str, str]] = V4_FULL_SPECS


def _check_pdffonts_cli(pdf_path: Path) -> Dict[str, Any]:
    """Optional cross-check with poppler `pdffonts` if installed on PATH."""
    exe = shutil.which("pdffonts")
    if exe is None:
        return {"available": False, "type3_count": None}
    res = subprocess.run([exe, str(pdf_path)], capture_output=True, text=True)
    if res.returncode != 0:
        return {"available": True, "error": res.stderr.strip(), "type3_count": None}
    lines = res.stdout.strip().splitlines()[2:]
    type3 = [ln for ln in lines if "Type 3" in ln]
    return {"available": True, "font_lines": len(lines), "type3_count": len(type3)}


def inspect_single_pdf(pdf_path: Path, target_col: str = "double", min_scaled_pt: float = 6.5, check_raw_ids: bool = False) -> Dict[str, Any]:
    """Inspect a single vector PDF for fonts, margins/clipping, and scaled legibility."""
    if not pdf_path.exists() or pdf_path.stat().st_size == 0:
        return {
            "figure": pdf_path.name,
            "exists": False,
            "passed": False,
            "failures": ["File missing or empty"],
        }

    doc = pymupdf.open(pdf_path)
    n_pages = len(doc)
    page = doc[0]
    rect = page.rect
    w_pt, h_pt = float(rect.width), float(rect.height)
    w_mm, h_mm = w_pt / PT_PER_MM, h_pt / PT_PER_MM

    # (a) Font Audit
    fonts_raw = page.get_fonts(full=True)
    font_names: List[str] = []
    font_types: List[str] = []
    type3_fonts: List[str] = []
    for f in fonts_raw:
        # tuple: (xref, ext, type, basefont, name, encoding, referencer)
        f_ext = str(f[1])
        f_type = str(f[2])
        f_base = str(f[3])
        font_names.append(f_base)
        font_types.append(f_type)
        if "type3" in f_type.lower() or "type3" in f_ext.lower():
            type3_fonts.append(f_base or f_type)

    pdffonts_res = _check_pdffonts_cli(pdf_path)
    if pdffonts_res.get("type3_count") and pdffonts_res["type3_count"] > 0:
        type3_fonts.append(f"pdffonts_type3_count={pdffonts_res['type3_count']}")

    has_times = any("times" in fn.lower() for fn in font_names)

    # (b) Content Bounding Box & Clipping / Margin Audit
    x0_list: List[float] = []
    y0_list: List[float] = []
    x1_list: List[float] = []
    y1_list: List[float] = []
    clipped_spans: List[str] = []
    tight_text_spans: List[str] = []
    text_edge_margins: List[float] = []
    span_sizes: List[float] = []
    line_body_sizes: List[float] = []

    raw_id_hits: List[str] = []
    text_dict = page.get_text("dict")
    for block in text_dict.get("blocks", []):
        for line in block.get("lines", []):
            line_szs: List[float] = []
            for span in line.get("spans", []):
                txt = str(span.get("text", "")).strip()
                if not txt:
                    continue
                if check_raw_ids:
                    for rid in RAW_CODE_IDENTIFIERS:
                        if rid in txt:
                            raw_id_hits.append(f"{rid} in {txt!r}")
                sz = float(span.get("size", 0.0))
                if sz > 0:
                    span_sizes.append(sz)
                    line_szs.append(sz)
                bx0, by0, bx1, by1 = [float(v) for v in span["bbox"]]
                x0_list.append(bx0)
                y0_list.append(by0)
                x1_list.append(bx1)
                y1_list.append(by1)
                m_l, m_t, m_r, m_b = bx0, by0, w_pt - bx1, h_pt - by1
                m_min = min(m_l, m_t, m_r, m_b)
                text_edge_margins.append(m_min)
                if bx0 < -0.5 or by0 < -0.5 or bx1 > w_pt + 0.5 or by1 > h_pt + 0.5:
                    clipped_spans.append(f"{txt!r}@({bx0:.1f},{by0:.1f},{bx1:.1f},{by1:.1f})")
                elif m_min < 3.0:
                    tight_text_spans.append(
                        f"{txt!r}(min={m_min:.1f}pt;L={m_l:.1f},R={m_r:.1f},T={m_t:.1f},B={m_b:.1f})"
                    )
            if line_szs:
                # Line-level nominal body size (excludes 0.70x STIX mathtext subscript/superscript glyphs)
                line_body_sizes.append(max(line_szs))

    # Vector drawings (exclude full-canvas background white rect covering >=98% of page)
    for drw in page.get_drawings():
        r = drw.get("rect")
        if r is None:
            continue
        rx0, ry0, rx1, ry1 = float(r.x0), float(r.y0), float(r.x1), float(r.y1)
        if rx1 - rx0 >= 0.98 * w_pt and ry1 - ry0 >= 0.98 * h_pt:
            continue
        if rx1 <= rx0 and ry1 <= ry0:
            continue
        x0_list.append(rx0)
        y0_list.append(ry0)
        x1_list.append(rx1)
        y1_list.append(ry1)

    # Embedded raster images
    img_infos = page.get_image_info(xrefs=True)
    for info in img_infos:
        bx0, by0, bx1, by1 = [float(v) for v in info["bbox"]]
        x0_list.append(bx0)
        y0_list.append(by0)
        x1_list.append(bx1)
        y1_list.append(by1)

    if x0_list:
        cx0, cy0, cx1, cy1 = min(x0_list), min(y0_list), max(x1_list), max(y1_list)
    else:
        cx0, cy0, cx1, cy1 = 0.0, 0.0, w_pt, h_pt

    margin_left = cx0
    margin_top = cy0
    margin_right = w_pt - cx1
    margin_bottom = h_pt - cy1
    min_margin = min(margin_left, margin_top, margin_right, margin_bottom)
    max_margin_frac = max(
        margin_left / max(w_pt, 1.0),
        margin_right / max(w_pt, 1.0),
        margin_top / max(h_pt, 1.0),
        margin_bottom / max(h_pt, 1.0),
    )

    # (c) Font Legibility Scaling at 90 mm (single-col) and 190 mm (double-col)
    scale_double = DOUBLE_COL_PT / max(w_pt, 1.0)
    scale_single = SINGLE_COL_PT / max(w_pt, 1.0)
    target_scale = scale_double if target_col == "double" else scale_single

    if line_body_sizes:
        arr_sz = np.array(line_body_sizes, dtype=np.float64)
        min_pt = float(np.min(arr_sz))
        p10_pt = float(np.percentile(arr_sz, 10))
        med_pt = float(np.median(arr_sz))
        max_pt = float(np.max(arr_sz))
    else:
        min_pt = p10_pt = med_pt = max_pt = 0.0

    scaled_min_double = min_pt * scale_double
    scaled_med_double = med_pt * scale_double
    scaled_min_single = min_pt * scale_single
    scaled_med_single = med_pt * scale_single
    scaled_min_target = min_pt * target_scale
    scaled_med_target = med_pt * target_scale

    # (d) 300-DPI 8-Pixel 4-Side White-Perimeter Border-Ink Assertion (alpha=False, min(R,G,B) < 250)
    pix300 = page.get_pixmap(dpi=300, alpha=False)
    arr300 = np.frombuffer(pix300.samples, dtype=np.uint8).reshape(pix300.height, pix300.width, 3)
    b_px = 8
    ink_t = int((arr300[:b_px].min(axis=-1) < 250).sum())
    ink_b = int((arr300[-b_px:].min(axis=-1) < 250).sum())
    ink_l = int((arr300[:, :b_px].min(axis=-1) < 250).sum())
    ink_r = int((arr300[:, -b_px:].min(axis=-1) < 250).sum())
    border_ink_px = ink_t + ink_b + ink_l + ink_r

    # Pass/Fail Criteria (Elsevier Production Standards)
    failures: List[str] = []
    if n_pages != 1:
        failures.append(f"Expected 1 page, found {n_pages}")
    if len(type3_fonts) > 0:
        failures.append(f"Type 3 fonts detected: {type3_fonts}")
    if not has_times:
        failures.append(f"Times New Roman font not detected in {font_names}")
    if border_ink_px > 0:
        failures.append(f"Non-white ink in outer 8px@300dpi border (T={ink_t}, B={ink_b}, L={ink_l}, R={ink_r})")
    min_text_margin = float(min(text_edge_margins)) if text_edge_margins else float(min_margin)
    if len(clipped_spans) > 0:
        failures.append(f"Clipped text spans ({len(clipped_spans)}): {clipped_spans[:3]}")
    if len(tight_text_spans) > 0:
        failures.append(f"Text span <3.0pt from page edge ({len(tight_text_spans)}): {tight_text_spans[:3]}")
    if min_margin < 1.5:
        failures.append(
            f"Unsafe tight/clipped margin ({min_margin:.2f} pt < 1.5 pt; "
            f"L={margin_left:.1f}, R={margin_right:.1f}, T={margin_top:.1f}, B={margin_bottom:.1f})"
        )
    if max_margin_frac > 0.25:
        failures.append(f"Excessive blank outer margin ({max_margin_frac*100:.1f}% > 25%)")
    if scaled_min_target < min_scaled_pt:
        failures.append(f"Scaled min font too small at {target_col}-col ({scaled_min_target:.2f} pt < {min_scaled_pt:.1f} pt)")
    if scaled_med_target < min_scaled_pt:
        failures.append(f"Scaled median font too small at {target_col}-col ({scaled_med_target:.2f} pt < {min_scaled_pt:.1f} pt)")
    if check_raw_ids and len(raw_id_hits) > 0:
        failures.append(f"Raw code identifiers found ({len(raw_id_hits)}): {raw_id_hits[:3]}")

    doc.close()

    return {
        "figure": pdf_path.name,
        "exists": True,
        "bytes": int(pdf_path.stat().st_size),
        "target_column": target_col,
        "width_mm": round(w_mm, 2),
        "height_mm": round(h_mm, 2),
        "font_count": len(font_names),
        "type3_font_count": len(type3_fonts),
        "has_times_new_roman": has_times,
        "fonts": sorted(set(font_names)),
        "embedded_images": len(img_infos),
        "margin_left_pt": round(margin_left, 2),
        "margin_right_pt": round(margin_right, 2),
        "margin_top_pt": round(margin_top, 2),
        "margin_bottom_pt": round(margin_bottom, 2),
        "min_margin_pt": round(min_margin, 2),
        "min_text_margin_pt": round(min_text_margin, 2),
        "border_ink_8px_300dpi": int(border_ink_px),
        "clipped_text_count": len(clipped_spans),
        "tight_text_count": len(tight_text_spans),
        "raw_min_font_pt": round(min_pt, 2),
        "raw_median_font_pt": round(med_pt, 2),
        "raw_max_font_pt": round(max_pt, 2),
        "scale_at_190mm": round(scale_double, 3),
        "scaled_min_pt_190mm": round(scaled_min_double, 2),
        "scaled_med_pt_190mm": round(scaled_med_double, 2),
        "scaled_min_pt_90mm": round(scaled_min_single, 2),
        "scaled_med_pt_90mm": round(scaled_med_single, 2),
        "passed": len(failures) == 0,
        "failures": failures,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Elsevier RSE PDF Print Quality Control & PNG preview renderer.")
    parser.add_argument("--stage", choices=["v2_4a", "v2_full", "v4_full"], default="v4_full")
    parser.add_argument("--render-previews", type=str, default=None, help="Optional directory to render PNG previews for visual audit.")
    parser.add_argument("--preview-dpi", type=int, default=180)
    args = parser.parse_args()

    if args.stage == "v2_4a":
        specs, min_pt_req, chk_raw = V2_4A_SPECS, 6.5, False
    elif args.stage == "v2_full":
        specs, min_pt_req, chk_raw = V2_FULL_SPECS, 6.5, False
    else:
        specs, min_pt_req, chk_raw = V4_FULL_SPECS, 6.8, True
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    preview_dir = Path(args.render_previews) if args.render_previews else None
    if preview_dir is not None:
        preview_dir.mkdir(parents=True, exist_ok=True)

    results: List[Dict[str, Any]] = []
    for fname, col_type in specs:
        pdf_p = FIG_DIR / fname
        res = inspect_single_pdf(pdf_p, target_col=col_type, min_scaled_pt=min_pt_req, check_raw_ids=chk_raw)
        results.append(res)
        if preview_dir is not None and pdf_p.exists():
            doc = pymupdf.open(pdf_p)
            pix = doc[0].get_pixmap(dpi=args.preview_dpi)
            pix.save(str(preview_dir / f"{pdf_p.stem}.png"))
            doc.close()

    passed_all = all(r["passed"] for r in results)
    summary = {
        "all_passed": passed_all,
        "n_checked": len(results),
        "n_passed": sum(1 for r in results if r["passed"]),
        "n_failed": sum(1 for r in results if not r["passed"]),
        "total_type3_fonts": sum(int(r.get("type3_font_count", 0)) for r in results),
        "figures": results,
    }

    REPORT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    df_csv = pd.DataFrame(
        [
            {k: ("; ".join(v) if isinstance(v, list) else v) for k, v in r.items()}
            for r in results
        ]
    )
    df_csv.to_csv(REPORT_CSV, index=False)

    # Print crisp audit table
    cols = [
        "figure",
        "width_mm",
        "height_mm",
        "type3_font_count",
        "has_times_new_roman",
        "min_margin_pt",
        "min_text_margin_pt",
        "border_ink_8px_300dpi",
        "scaled_min_pt_190mm",
        "scaled_med_pt_190mm",
        "passed",
    ]
    print(df_csv[cols].to_string(index=False))

    if not passed_all:
        print("\n[PRINT QC FAIL] Detailed failures:", file=sys.stderr)
        for r in results:
            if not r["passed"]:
                print(f"  - {r['figure']}: {r['failures']}", file=sys.stderr)
        sys.exit(1)

    print(f"\n[PRINT QC PASS] All {len(results)} vector PDFs passed zero-Type3, margin, and Elsevier legibility checks!")


if __name__ == "__main__":
    main()
