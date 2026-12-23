#!/usr/bin/env python3
"""Stage V4-4B Automated Zero-Drift Parity Audit.

Cross-checks numerical values deterministically across:
  1. outputs/tables/v4_3_master_stats_ledger.csv & v4_3_hypothesis_tests.csv
  2. manuscript/generated_macros.tex (all VFour macros)
  3. All 17 Booktabs tables (manuscript/tables/tab01..tab07 & tabS01..tabS10)
  4. The 35-sheet outputs/tables/Source_Data.xlsx workbook

Writes structured audit report to outputs/tables/v4_11_parity_audit.json.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import openpyxl
import pandas as pd

ROOT = Path("/mnt/e/rse_hydro_flood_mapping")
TAB_DIR = ROOT / "outputs" / "tables"
MS_DIR = ROOT / "manuscript"
MS_TAB_DIR = MS_DIR / "tables"


def _load_macros() -> Dict[str, str]:
    txt = (MS_DIR / "generated_macros.tex").read_text(encoding="utf-8")
    return dict(re.findall(r"^\\newcommand\{\\([A-Za-z]+)\}\{(.+)\}$", txt, flags=re.MULTILINE))


def main() -> int:
    checks: List[Tuple[str, bool, str]] = []
    macros = _load_macros()

    def _check(name: str, ok: bool, detail: str) -> None:
        checks.append((name, ok, detail))

    # 1. Macro count & manifest parity
    manifest_p = TAB_DIR / "v4_exported_macros_manifest.json"
    manifest_raw = json.loads(manifest_p.read_text(encoding="utf-8"))
    manifest = manifest_raw.get("macros", manifest_raw)
    _check(
        "macro_manifest_exact_match",
        macros == manifest and len(macros) >= 300,
        f"generated_macros.tex={len(macros)} vs manifest={len(manifest)}",
    )

    # 2. Ledger -> Macro numerical parity (exact 4-decimal checks)
    led = pd.read_csv(TAB_DIR / "v4_3_master_stats_ledger.csv")
    ht = pd.read_csv(TAB_DIR / "v4_3_hypothesis_tests.csv").set_index("hypothesis_id")
    e7s = pd.read_csv(TAB_DIR / "v4_3_e7_summary.csv")
    e8w = pd.read_csv(TAB_DIR / "v4_3_e8_w2w_rectified_summary.csv")
    e8h = pd.read_csv(TAB_DIR / "v4_3_e8_harmonic_arid.csv")
    lat = pd.read_csv(TAB_DIR / "v4_3_w2w_latency_audit.csv")

    def _led_val(ds: str, fam: str, mode: str, mdl: str, col: str) -> str:
        r = led[(led["dataset"] == ds) & (led["family"] == fam) & (led["mode"] == mode) & (led["model"] == mdl)].iloc[0]
        return f"{float(r[col]):.4f}"

    ledger_pairs = [
        ("VFourOODFullMMTempIoU", _led_val("Sen1Floods11_OOD113", "V2_Benchmark_P0_04", "s1_s2_cloud_filtered", "Ours_Full", "temp_pooled_iou_mean")),
        ("VFourOODFullSARTempIoU", _led_val("Sen1Floods11_OOD113", "V2_Benchmark_P0_04", "s1_only", "Ours_Full", "temp_pooled_iou_mean")),
        ("VFourOODFullMMTempMacro", _led_val("Sen1Floods11_OOD113", "V2_Benchmark_P0_04", "s1_s2_cloud_filtered", "Ours_Full", "temp_evmac_iou_mean")),
        ("VFourOODFullSARTempMacro", _led_val("Sen1Floods11_OOD113", "V2_Benchmark_P0_04", "s1_only", "Ours_Full", "temp_evmac_iou_mean")),
        ("VFourOODSegFMMTempIoU", _led_val("Sen1Floods11_OOD113", "V2_Benchmark_P0_04", "s1_s2_cloud_filtered", "D2_SegFormer_B2", "temp_pooled_iou_mean")),
        ("VFourOODSegFSARTempIoU", _led_val("Sen1Floods11_OOD113", "V2_Benchmark_P0_04", "s1_only", "D2_SegFormer_B2", "temp_pooled_iou_mean")),
        ("VFourOODDOFAMMTempIoU", _led_val("Sen1Floods11_OOD113", "V2_Benchmark_P0_04", "s1_s2_cloud_filtered", "D4_RS_Foundation", "temp_pooled_iou_mean")),
        ("VFourOODOptTwoSegFTempIoU", _led_val("Sen1Floods11_OOD113", "V4_2_E6_Optical_ADFI", "s1_s2_cloud_filtered", "Opt2_S2_SegFormer_B2", "temp_pooled_iou_mean")),
        ("VFourOODADFISARTempIoU", _led_val("Sen1Floods11_OOD113", "V4_2_E6_Optical_ADFI", "s1_only", "SAR_ADFI_CD_HAND", "temp_pooled_iou_mean")),
        ("VFourGainMMvsOptTwoTemp", f"{float(ht.loc['H_E6_OursFull_vs_Opt2SegF_mm', 'delta_pooled_point']):+.4f}"),
        ("VFourGainSARvsADFITemp", f"{float(ht.loc['H_E6_OursFull_vs_ADFI_s1', 'delta_pooled_point']):+.4f}"),
        ("VFourGainMMvsNoGraphTemp", f"{float(ht.loc['H_E2_OursFull_vs_G0_mm', 'delta_pooled_point']):+.4f}"),
        ("VFourESevenADFISARMacro", f"{float(e7s[(e7s['event_subset']=='ALL_8_EVENTS')&(e7s['mode']=='s1_only')&(e7s['model']=='SAR_ADFI_CD_HAND')]['event_macro_temp_iou_mean'].iloc[0]):.4f}"),
        ("VFourESevenDOFASARMacro", f"{float(e7s[(e7s['event_subset']=='ALL_8_EVENTS')&(e7s['mode']=='s1_only')&(e7s['model']=='D4_RS_Foundation')]['event_macro_temp_iou_mean'].iloc[0]):.4f}"),
        ("VFourESevenFullSARMacro", f"{float(e7s[(e7s['event_subset']=='ALL_8_EVENTS')&(e7s['mode']=='s1_only')&(e7s['model']=='Ours_Full_Published')]['event_macro_temp_iou_mean'].iloc[0]):.4f}"),
        ("VFourESevenFullMMBFOneZero", f"{float(e7s[(e7s['event_subset']=='ALL_8_EVENTS')&(e7s['mode']=='s1_s2_cloud_filtered')&(e7s['model']=='Ours_Full_Published')]['bf1_tmp_10m_macro_mean'].iloc[0]):.4f}"),
        ("VFourThesFullCommonSAR", f"{float(e8w[(e8w['site_id']=='W2W_Crop_Thessaly_EMSR692')&(e8w['orbit_tag']=='ASC_102_90d')&(e8w['mode']=='s1_only')&(e8w['model']=='Ours_Full_Published')&(e8w['domain_task']=='strict_gfm_common_temp')]['iou_mean'].iloc[0]):.4f}"),
        ("VFourThesFullExclSAR", f"{float(e8w[(e8w['site_id']=='W2W_Crop_Thessaly_EMSR692')&(e8w['orbit_tag']=='ASC_102_90d')&(e8w['mode']=='s1_only')&(e8w['model']=='Ours_Full_Published')&(e8w['domain_task']=='gfm_excluded_only_temp')]['iou_mean'].iloc[0]):.4f}"),
        ("VFourCamHarmPlugIoU", f"{float(e8h[(e8h['site_id']=='E7_Cameroon_EMSR772')&(e8h['domain']=='emsr_valid')&(e8h['model']=='Ours_Full_Published')&(e8h['baseline_mode']=='3yr_harmonic_plugin')]['temp_flood_iou'].mean()):.4f}"),
        ("VFourMorCommonHarmZIoU", f"{float(e8h[(e8h['site_id']=='W2W_Arid_Morocco_2024')&(e8h['domain']=='gfm_common_valid')&(e8h['model']=='Ours_Full_Published')&(e8h['baseline_mode']=='3yr_harmonic_plugin_zgate_m25')]['temp_flood_iou'].mean()):.4f}"),
        ("VFourLatSAREightSec", f"{float(lat[(lat['model_id']=='Ours_Full_Published')&(lat['mode']=='s1_only')&(lat['batch_size']==8)]['total_p50_ms'].iloc[0])/1000.0:.2f}"),
        ("VFourLatMMEightSec", f"{float(lat[(lat['model_id']=='Ours_Full_Published')&(lat['mode']=='s1_s2_cloud_filtered')&(lat['batch_size']==8)]['total_p50_ms'].iloc[0])/1000.0:.2f}"),
    ]
    for k, expected in ledger_pairs:
        got = macros.get(k)
        _check(f"macro_parity_{k}", got == expected, f"macro={got} expected={expected}")

    # 2b. Stage V4-7 Arithmetic & CI Containment Assertions (ZERO out-of-CI point estimates!)
    ht_df = pd.read_csv(TAB_DIR / "v4_3_hypothesis_tests.csv")
    out_of_ci = ht_df[(ht_df["delta_pooled_point"] < ht_df["delta_pooled_ci95_lo"] - 1e-5) | (ht_df["delta_pooled_point"] > ht_df["delta_pooled_ci95_hi"] + 1e-5)]
    _check("all_hypotheses_point_inside_ci95", len(out_of_ci) == 0, f"out_of_ci={len(out_of_ci)}/{len(ht_df)}")

    # Exact Table 2 column difference parity: |Delta_point - (Mean_A - Mean_B)| <= 0.00015
    t2_hyps = ht_df[ht_df["family"] == "H_Table2_OOD_Benchmark"]
    ood_b_l = led[(led["dataset"] == "Sen1Floods11_OOD113") & (led["family"].isin(["V2_Benchmark_P0_04", "V4_2_E6_Optical_ADFI"]))]
    max_col_err = 0.0
    for _, hr in t2_hyps.iterrows():
        ra = ood_b_l[(ood_b_l["mode"] == hr["mode"]) & (ood_b_l["model"] == hr["model_a"])].iloc[0]
        rb = ood_b_l[(ood_b_l["mode"] == hr["mode"]) & (ood_b_l["model"] == hr["model_b"])].iloc[0]
        diff_col = float(ra["temp_pooled_iou_mean"]) - float(rb["temp_pooled_iou_mean"])
        err = abs(float(hr["delta_pooled_point"]) - diff_col)
        max_col_err = max(max_col_err, err)
    _check("table2_exact_column_diff_parity", len(t2_hyps) == 17 and max_col_err <= 0.00015, f"n={len(t2_hyps)}, max_err={max_col_err:.6f}")

    tab2_txt = (MS_TAB_DIR / "tab02.tex").read_text(encoding="utf-8")
    _check("table2_zero_mixed_total_water_stars", "$^*$" not in tab2_txt, "zero mixed Total-Water * footnotes in tab02.tex")

    # 3. All 17 Booktabs tables existence, structural hygiene, and headline value presence
    expected_tables = [f"tab{i:02d}.tex" for i in range(1, 8)] + [f"tabS{i:02d}.tex" for i in range(1, 11)]
    missing_tabs = [t for t in expected_tables if not (MS_TAB_DIR / t).exists()]
    _check("all_17_tables_exist", len(missing_tabs) == 0, f"missing={missing_tabs}")

    table_value_checks = [
        ("tab02.tex", [macros["VFourOODFullMMTempIoU"], macros["VFourOODFullSARTempIoU"], macros["VFourOODOptTwoSegFTempIoU"], macros["VFourOODADFISARTempIoU"]]),
        ("tab03.tex", [macros["VFourFullMMNarrowBFOneZero"], macros["VFourGOneMMNarrowBFOneZero"], macros["VFourGThreeSARAUROC"], macros["VFourTTwoPermSARTemp"]]),
        ("tab04.tex", [macros["VFourSandOnlySARTemp"], macros["VFourNoGatesSARTemp"], macros["VFourCausalSARTemp"], macros["VFourUnfiltWeakSARTemp"]]),
        ("tab05.tex", [macros["VFourESevenADFISARMacro"], macros["VFourESevenDOFASARMacro"], macros["VFourESevenFullMMBFOneZero"]]),
        ("tab06.tex", [macros["VFourThesFullCommonSAR"], macros["VFourThesFullExclSAR"], macros["VFourGuaDescFullCommonMM"]]),
        ("tab07.tex", [macros["VFourCamHarmPlugIoU"], macros["VFourMorCommonHarmZIoU"], macros["VFourThruSAREight"]]),
        ("tabS03.tex", [macros["VFourDCycAllOneSix"], macros["VFourDCycCoastOneSix"]]),
        ("tabS06.tex", [macros["VFourGainMMvsOptTwoTemp"], macros["VFourGainSARvsADFITemp"]]),
        ("tabS08.tex", [macros["VFourFullSARECE"], macros["VFourFullMMECE"], macros["VFourFullSARECERaw"], macros["VFourFullMMECERaw"]]),
        ("tabS10.tex", [macros["VFourThruSAREight"], macros["VFourThruMMEight"]]),
    ]
    for tname, vals in table_value_checks:
        txt = (MS_TAB_DIR / tname).read_text(encoding="utf-8")
        absent = [v for v in vals if v not in txt]
        _check(f"table_parity_{tname}", len(absent) == 0, f"absent={absent}")

    # 4. Source_Data.xlsx 35-sheet integrity & master ledger parity
    xlsx_p = TAB_DIR / "Source_Data.xlsx"
    wb = openpyxl.load_workbook(xlsx_p, read_only=True, data_only=True)
    sheets = wb.sheetnames
    _check("source_data_35_sheets", len(sheets) == 35, f"sheet_count={len(sheets)}")
    required_sheets = ["README_Index", "Graphical_Abstract"] + [f"Fig{i:02d}" for i in range(1, 17)] + [f"FigS{i}" for i in range(1, 13)] + ["V4_Master_Stats_Ledger", "V4_Hypothesis_Tests"]
    missing_sh = [s for s in required_sheets if s not in sheets]
    _check("source_data_required_tabs", len(missing_sh) == 0, f"missing={missing_sh}")
    # Cross-check V4_Master_Stats_Ledger row count
    ws_led = wb["V4_Master_Stats_Ledger"]
    xlsx_led_rows = sum(1 for _ in ws_led.iter_rows(min_row=2, values_only=True))
    _check("source_data_master_ledger_rows", xlsx_led_rows == len(led), f"xlsx={xlsx_led_rows} csv={len(led)}")
    ws_ht = wb["V4_Hypothesis_Tests"]
    xlsx_ht_rows = sum(1 for _ in ws_ht.iter_rows(min_row=2, values_only=True))
    _check("source_data_hypothesis_rows", xlsx_ht_rows == len(ht), f"xlsx={xlsx_ht_rows} csv={len(ht)}")
    wb.close()

    # 5. Zero undefined VFour macros in manuscript.tex & SI.tex
    for fn in ("manuscript.tex", "SI.tex"):
        txt = (MS_DIR / fn).read_text(encoding="utf-8")
        used = set(re.findall(r"\\(VFour[A-Za-z]+)", txt))
        undef = sorted(used - set(macros.keys()))
        _check(f"zero_undef_macros_{fn}", len(undef) == 0, f"used={len(used)} undef={undef}")

    passed = all(ok for _, ok, _ in checks)
    report = {
        "passed": passed,
        "total_checks": len(checks),
        "passed_checks": sum(1 for _, ok, _ in checks if ok),
        "failed_checks": [{"name": n, "detail": d} for n, ok, d in checks if not ok],
        "checks": [{"name": n, "passed": ok, "detail": d} for n, ok, d in checks],
    }
    (TAB_DIR / "v4_11_parity_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("=" * 72)
    print(f"V4 ZERO-DRIFT PARITY AUDIT: {'PASS' if passed else 'FAIL'} ({report['passed_checks']}/{report['total_checks']})")
    for n, ok, d in checks:
        if not ok:
            print(f"  [FAIL] {n}: {d}")
    print("=" * 72)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
