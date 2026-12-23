#!/usr/bin/env python3
"""Stage V2-4B Automated Numerical Parity Audit.

Verifies zero numerical mismatch across:
  1. Stage V2-3.5 / V2-4B CSV & JSON source ledgers
  2. Multi-sheet `outputs/tables/Source_Data.xlsx` (26 sheets)
  3. All 14 Booktabs LaTeX tables (`manuscript/tables/tab01.tex`..`tab06.tex`, `tabS01.tex`..`tabS08.tex`)
  4. `manuscript/generated_macros.tex` & `outputs/tables/v2_exported_macros_manifest.json`
  5. `outputs/tables/pdf_print_qc_report.json` (23/23 PDFs PASS, 0 Type 3, Scaled Min >= 6.3 pt)

Writes structured report `outputs/tables/v2_4b_parity_audit.json` and exits non-zero on ANY failure.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import openpyxl
import pandas as pd

ROOT = Path("/mnt/e/rse_hydro_flood_mapping")
TABLES_DIR = ROOT / "outputs" / "tables"
MS_DIR = ROOT / "manuscript"
MS_TAB_DIR = MS_DIR / "tables"


def main() -> int:
    failures: List[str] = []
    checks_passed = 0

    def _check(cond: bool, msg: str) -> None:
        nonlocal checks_passed
        if cond:
            checks_passed += 1
        else:
            failures.append(msg)

    # Load source ledgers
    df_ood = pd.read_csv(TABLES_DIR / "v2_ood_metrics_ledger.csv")
    df_w2w = pd.read_csv(TABLES_DIR / "v2_wall_to_wall_ledger.csv")
    df_stat = pd.read_csv(TABLES_DIR / "v2_statistical_tests.csv")
    df_eff = pd.read_csv(TABLES_DIR / "v2_efficiency_benchmark.csv")
    df_cc = pd.read_csv(TABLES_DIR / "v2_cloud_canopy_surface.csv")
    df_params = pd.read_csv(TABLES_DIR / "v2_learned_gate_params.csv")
    all_ood = df_ood[df_ood["event"] == "ALL_OOD"]

    # 1. Verify exactly 14 clean V2 Booktabs tables (and zero leftover v1.0 tables)
    expected_tabs = [f"tab{i:02d}.tex" for i in range(1, 7)] + [f"tabS{i:02d}.tex" for i in range(1, 9)]
    actual_tabs = sorted(p.name for p in MS_TAB_DIR.glob("*.tex"))
    _check(actual_tabs == sorted(expected_tabs), f"Expected exactly 14 V2 tables {sorted(expected_tabs)}, found {actual_tabs}")

    tab_texts: Dict[str, str] = {}
    for tn in expected_tabs:
        p = MS_TAB_DIR / tn
        if not p.exists():
            continue
        txt = p.read_text(encoding="utf-8")
        tab_texts[tn] = txt
        _check("\\toprule" in txt and "\\midrule" in txt and "\\bottomrule" in txt, f"{tn}: missing booktabs rules")
        # Check tabular column spec has zero vertical rules '|'
        m_tab = re.search(r"\\begin\{tabular\}\{([^}]+)\}", txt)
        _check(m_tab is not None and "|" not in m_tab.group(1), f"{tn}: vertical rule '|' detected in tabular spec")

    # 2. Parse generated_macros.tex and verify exact parity against source ledgers
    macro_txt = (MS_DIR / "generated_macros.tex").read_text(encoding="utf-8")
    macro_map = dict(re.findall(r"^\\newcommand\{\\([A-Za-z]+)\}\{(.+)\}$", macro_txt, flags=re.MULTILINE))
    manifest_map = json.loads((TABLES_DIR / "v2_exported_macros_manifest.json").read_text(encoding="utf-8"))
    _check(len(macro_map) >= 120, f"Too few V2 macros exported: {len(macro_map)}")
    _check(macro_map == manifest_map, "Mismatch between generated_macros.tex and v2_exported_macros_manifest.json")

    # Cross-check headline metrics in macros AND LaTeX tables against CSV ledgers
    def _ood_m(m: str, md: str, col: str) -> float:
        return float(all_ood[(all_ood["model"] == m) & (all_ood["mode"] == md)][col].mean())

    def _w2w_m(m: str, md: str, site: str, col: str) -> float:
        return float(df_w2w[(df_w2w["model"] == m) & (df_w2w["mode"] == md) & (df_w2w["site_id"] == site)][col].mean())

    expected_pairs = [
        ("VTwoFullSOneIoU", f"{_ood_m('Ours_Full', 's1_only', 'pooled_iou'):.4f}", "tab02.tex"),
        ("VTwoFullMMIoU", f"{_ood_m('Ours_Full', 's1_s2_cloud_filtered', 'pooled_iou'):.4f}", "tab02.tex"),
        ("VTwoFullSOneECE", f"{_ood_m('Ours_Full', 's1_only', 'ece'):.4f}", "tab02.tex"),
        ("VTwoFullMMECE", f"{_ood_m('Ours_Full', 's1_s2_cloud_filtered', 'ece'):.4f}", "tab02.tex"),
        ("VTwoFullSOneSandFPRPct", f"{_ood_m('Ours_Full', 's1_only', 'sand_fpr')*100:.3f}\\%", "tab02.tex"),
        ("VTwoSegFormerSOneIoU", f"{_ood_m('D2_SegFormer_B2', 's1_only', 'pooled_iou'):.4f}", "tab02.tex"),
        ("VTwoSegFormerMMIoU", f"{_ood_m('D2_SegFormer_B2', 's1_s2_cloud_filtered', 'pooled_iou'):.4f}", "tab02.tex"),
        ("VTwoDOFASOneIoU", f"{_ood_m('D4_RS_Foundation', 's1_only', 'pooled_iou'):.4f}", "tab02.tex"),
        ("VTwoDOFAMMIoU", f"{_ood_m('D4_RS_Foundation', 's1_s2_cloud_filtered', 'pooled_iou'):.4f}", "tab02.tex"),
        ("VTwoAThreeMMIoU", f"{_ood_m('Ours_A3', 's1_s2_cloud_filtered', 'pooled_iou'):.4f}", "tab05.tex"),
        ("VTwoAZeroMMIoU", f"{_ood_m('Ours_A0', 's1_s2_cloud_filtered', 'pooled_iou'):.4f}", "tab05.tex"),
        ("VTwoWTwoWThessalyFullSOneIoU", f"{_w2w_m('Ours_Full', 's1_only', 'W2W_Crop_Thessaly_EMSR692', 'iou_s2'):.4f}", "tab04.tex"),
        ("VTwoWTwoWThessalyGFMSOneIoU", f"{_w2w_m('B3_CEMS_GFM', 's1_only', 'W2W_Crop_Thessaly_EMSR692', 'iou_s2'):.4f}", "tab04.tex"),
        ("VTwoWTwoWGuaibaFullMMIoU", f"{_w2w_m('Ours_Full', 's1_s2_cloud_filtered', 'W2W_River_Guaiba_2024', 'iou_s2'):.4f}", "tab04.tex"),
        ("VTwoWTwoWMoroccoFullMMIoU", f"{_w2w_m('Ours_Full', 's1_s2_cloud_filtered', 'W2W_Arid_Morocco_2024', 'iou_s2'):.4f}", "tab04.tex"),
        ("VTwoSriLankaFullSOneIoU", f"{float(df_ood[(df_ood['model']=='Ours_Full')&(df_ood['mode']=='s1_only')&(df_ood['event']=='Sri-Lanka')]['pooled_iou'].mean()):.4f}", "tab03.tex"),
    ]
    for mk, exp_val, tab_name in expected_pairs:
        _check(macro_map.get(mk) == exp_val, f"Macro {mk}: got {macro_map.get(mk)!r}, expected {exp_val!r}")
        _check(exp_val in tab_texts.get(tab_name, ""), f"Table {tab_name}: missing exact ledger value {exp_val!r} ({mk})")

    # Cross-check statistical tests table S3 parity (all 19 rows)
    for _, r in df_stat.iterrows():
        s_delta = f"{r['delta_pooled_iou']:+.4f}"
        _check(s_delta in tab_texts.get("tabS03.tex", ""), f"tabS03.tex missing delta {s_delta} for {r['mode']}/{r['baseline_model']}")

    # Cross-check efficiency table S7 parity
    for _, r in df_eff[df_eff["mode"] == "s1_only"].iterrows():
        s_lat = f"{r['latency_ms']:.2f}"
        _check(s_lat in tab_texts.get("tabS07.tex", ""), f"tabS07.tex missing latency {s_lat} for {r['model']}")

    # Cross-check learned params table S8 parity
    _check(f"{df_params['kalman_gamma'].mean():.4f}" in tab_texts.get("tabS08.tex", ""), "tabS08.tex missing kalman_gamma mean")

    # 3. Verify Source_Data.xlsx sheets & exact numeric parity
    xlsx_path = TABLES_DIR / "Source_Data.xlsx"
    _check(xlsx_path.exists() and xlsx_path.stat().st_size > 20000, "Source_Data.xlsx missing or too small")
    wb = openpyxl.load_workbook(xlsx_path, data_only=True)
    req_sheets = (
        [f"Fig{i:02d}" for i in range(1, 13)]
        + ["Graphical_Abstract"]
        + [f"FigS{i}" for i in (1, 2, 3, 4, 5, 6, 7, 9, 10)]
        + ["FigS8_TempCurves", "FigS8_GateSens", "FigS8_LearnedParams"]
        + ["Summary_OOD_Ledger", "Summary_W2W_Ledger", "Summary_Stat_Tests"]
    )
    for sh in req_sheets:
        _check(sh in wb.sheetnames, f"Source_Data.xlsx missing sheet {sh}")
        if sh in wb.sheetnames:
            ws = wb[sh]
            _check(ws.max_row >= 2 and ws.max_column >= 2, f"Source_Data.xlsx sheet {sh} is empty")

    # Exact numeric parity between Source_Data.xlsx Summary sheets and source CSVs
    xl_ood = pd.read_excel(xlsx_path, sheet_name="Summary_OOD_Ledger")
    xl_w2w = pd.read_excel(xlsx_path, sheet_name="Summary_W2W_Ledger")
    xl_stat = pd.read_excel(xlsx_path, sheet_name="Summary_Stat_Tests")
    xl_f12 = pd.read_excel(xlsx_path, sheet_name="Fig12")

    _check(len(xl_ood) == len(df_ood), f"XLSX Summary_OOD_Ledger row count {len(xl_ood)} != {len(df_ood)}")
    _check(len(xl_w2w) == len(df_w2w), f"XLSX Summary_W2W_Ledger row count {len(xl_w2w)} != {len(df_w2w)}")
    _check(len(xl_stat) == len(df_stat), f"XLSX Summary_Stat_Tests row count {len(xl_stat)} != {len(df_stat)}")
    _check(np.allclose(xl_ood["pooled_iou"].to_numpy(float), df_ood["pooled_iou"].to_numpy(float), atol=1e-6, equal_nan=True), "XLSX OOD pooled_iou mismatch")
    _check(np.allclose(xl_w2w["iou_s2"].to_numpy(float), df_w2w["iou_s2"].to_numpy(float), atol=1e-6, equal_nan=True), "XLSX W2W iou_s2 mismatch")
    _check(np.allclose(xl_stat["delta_pooled_iou"].to_numpy(float), df_stat["delta_pooled_iou"].to_numpy(float), atol=1e-6), "XLSX Stat delta mismatch")

    cc_agg = df_cc.groupby(["model", "cloud_frac", "ndvi_bin"], as_index=False)["iou"].mean()
    _check(len(xl_f12) == len(cc_agg), f"XLSX Fig12 rows {len(xl_f12)} != {len(cc_agg)}")
    _check(np.allclose(xl_f12["iou_mean"].to_numpy(float), cc_agg["iou"].to_numpy(float), atol=1e-6), "XLSX Fig12 iou_mean mismatch")

    # 4. Verify 23/23 PDF Print QC Pass
    qc = json.loads((TABLES_DIR / "pdf_print_qc_report.json").read_text(encoding="utf-8"))
    _check(qc["n_checked"] == 23, f"Expected 23 PDFs in QC report, found {qc['n_checked']}")
    _check(qc["all_passed"] is True, f"PDF Print QC failed: {[f['figure'] for f in qc['figures'] if not f['passed']]}")
    for f in qc["figures"]:
        _check(f["type3_font_count"] == 0, f"{f['figure']}: Type 3 font detected")
        _check(f["scaled_min_pt_190mm"] >= 6.5, f"{f['figure']}: scaled min font {f['scaled_min_pt_190mm']} < 6.5 pt")

    report = {
        "passed": len(failures) == 0,
        "checks_passed": checks_passed,
        "failures_count": len(failures),
        "failures": failures,
        "n_latex_tables": len(actual_tabs),
        "n_xlsx_sheets": len(wb.sheetnames),
        "n_v2_macros": len(macro_map),
        "n_qc_pdfs": qc["n_checked"],
        "qc_all_passed": qc["all_passed"],
    }
    (TABLES_DIR / "v2_4b_parity_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"[PARITY AUDIT] passed={report['passed']} | checks_passed={checks_passed} | failures={len(failures)}")
    print(f"  LaTeX tables: {len(actual_tabs)} | Source_Data sheets: {len(wb.sheetnames)} | V2 macros: {len(macro_map)} | PDF QC: {qc['n_passed']}/{qc['n_checked']}")
    if failures:
        for msg in failures:
            print(f"  [FAIL] {msg}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
