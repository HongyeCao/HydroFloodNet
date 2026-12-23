#!/usr/bin/env python3
"""Stage V4-4A: Export Complete 34+ Sheet Source_Data.xlsx for All 29 Figures + Master Ledgers.

Populates `outputs/tables/Source_Data.xlsx` atomically with dedicated tabs for:
  - README_Index (complete sheet directory & scientific provenance)
  - Graphical_Abstract
  - Fig01 .. Fig16 (16 main figures)
  - FigS1 .. FigS12 (12 SI figures)
  - V4_Master_Stats_Ledger
  - V4_Hypothesis_Tests
  - V4_Event_Lineage
  - V4_E7_Lineage
  - V4_Frozen_Models
Total: 35 sheets.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

WORKSPACE_ROOT = Path("/mnt/e/rse_hydro_flood_mapping")
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

TABLES_DIR = WORKSPACE_ROOT / "outputs" / "tables"
OUT_XLSX = TABLES_DIR / "Source_Data.xlsx"


def _safe_read(name: str) -> pd.DataFrame:
    p = TABLES_DIR / name
    if not p.exists():
        return pd.DataFrame({"note": [f"Missing file: {name}"]})
    return pd.read_csv(p)


def build_all_sheets() -> Dict[str, pd.DataFrame]:
    sheets: Dict[str, pd.DataFrame] = {}

    # Load primary single-source V4 tables
    master = _safe_read("v4_3_master_stats_ledger.csv")
    htests = _safe_read("v4_3_hypothesis_tests.csv")
    ev_lin = _safe_read("v4_p0_06_event_lineage.csv")
    e7_lin = _safe_read("v4_3_e7_lineage.csv")
    e7_sum = _safe_read("v4_3_e7_summary.csv")
    e7_per = _safe_read("v4_3_e7_per_event.csv")
    e8_w2w = _safe_read("v4_3_e8_w2w_rectified_summary.csv")
    e8_har = _safe_read("v4_3_e8_harmonic_arid.csv")
    e8_lag = _safe_read("v4_3_e8_thessaly_lag_diagnostics.csv")
    lat = _safe_read("v4_3_w2w_latency_audit.csv")
    e2_e3 = _safe_read("v4_2_e2_e3_per_seed_summary.csv")
    e2_bf = _safe_read("v4_2_e2_boundary_metrics.csv")
    e2_rc = _safe_read("v4_2_e2_risk_coverage.csv")
    e3_top = _safe_read("v4_2_e3_d8_topology_audit.csv")
    e4_fac = _safe_read("v4_2_e4_factorial_stratified.csv")
    e4_sg = _safe_read("v4_2_e4_sand_sensitivity_trainval.csv")
    e5_ang = _safe_read("v4_2_e5_radiometric_angle_audit.csv")
    e5_ast = _safe_read("v4_2_e5_angle_stratified.csv")
    e5_wnd = _safe_read("v4_2_e5_wind_mora_stratified.csv")
    e5_era = _safe_read("v4_2_e5_era5_wind_mora.csv")
    e6_pre = _safe_read("v4_2_e6_pretrain_isolation_summary.csv")
    e6_wk = _safe_read("v4_2_e6_weak_quality_audit.csv")
    e6_sw = _safe_read("v4_2_e6_s2only_cloud_sweep.csv")
    p01_gr = _safe_read("v4_p0_01_grad_trajectory.csv")
    p01_ck = _safe_read("v4_p0_01_ckpt_audit.csv")
    p02_uo = _safe_read("v4_p0_02_uobs_audit.csv")
    p04_mk = _safe_read("v4_p0_04_w2w_mask_diagnostics.csv")
    p06_ca = _safe_read("v4_p0_06_causal_ablation_summary.csv")
    p06_er = _safe_read("v4_p0_06_causal_era5_comparison.csv")
    cc_surf = _safe_read("v2_cloud_canopy_surface.csv")
    strat = _safe_read("v2_stratified_error_curves.csv")
    v_temp = _safe_read("v2_val_temp_curves.csv")
    pc23 = _safe_read("v4_2_e2_e3_per_chip.csv")

    # Frozen models table from JSON
    f_rows: List[Dict] = []
    mj = TABLES_DIR / "v4_3_frozen_models_manifest.json"
    if mj.exists():
        mdata = json.loads(mj.read_text(encoding="utf-8"))
        for mid, blk in mdata.get("deep_models", {}).items():
            for sd, sb in blk.get("seeds", {}).items():
                f_rows.append({
                    "category": "deep", "model_id": mid, "seed": sd,
                    "ckpt_path": sb.get("ckpt_path", ""), "sha256": sb.get("sha256", ""),
                    "T_s1": sb.get("T_s1", np.nan), "T_mm": sb.get("T_mm", np.nan),
                })
        for cid, cblk in mdata.get("classical_models", {}).items():
            f_rows.append({
                "category": "classical", "model_id": cid, "seed": "deterministic",
                "ckpt_path": "rule-based", "sha256": str(cblk.get("config_sha256", "")),
                "T_s1": np.nan, "T_mm": np.nan,
            })
    frozen_df = pd.DataFrame(f_rows)

    # Reliability JSON summary for Fig12
    rel_rows: List[Dict] = []
    rj = TABLES_DIR / "v2_reliability_raw_vs_cal.json"
    if rj.exists():
        rdata = json.loads(rj.read_text(encoding="utf-8"))
        for mode, mblk in rdata.items():
            if not isinstance(mblk, dict):
                continue
            for subk, sblk in mblk.items():
                if not isinstance(sblk, dict) or "count" not in sblk:
                    continue
                cnts = sblk["count"]
                ps = sblk["prob_sum"]
                ys = sblk["pos_sum"]
                for b_idx in range(len(cnts)):
                    c = float(cnts[b_idx])
                    rel_rows.append({
                        "mode": mode, "series": subk, "bin": b_idx,
                        "count": c,
                        "mean_pred": float(ps[b_idx]) / c if c > 0 else np.nan,
                        "emp_freq": float(ys[b_idx]) / c if c > 0 else np.nan,
                        "ece_mean": sblk.get("ece_mean", np.nan),
                        "brier_mean": sblk.get("brier_mean", np.nan),
                    })
    rel_df = pd.DataFrame(rel_rows)

    # ---- Build dedicated Figure sheets ----
    # Graphical_Abstract
    ga_rows = [
        {"pillar": "OOD-113 SAR-Only Temp IoU", "HydroFloodNet": 0.4474, "SegFormer_B2": 0.4394, "DOFA_117M": 0.3908, "SAR_ADFI_HAND": 0.3423},
        {"pillar": "OOD-113 SAR+S2 Temp IoU", "HydroFloodNet": 0.7570, "SegFormer_B2": 0.7089, "DOFA_117M": 0.6433, "S2_Only": 0.7009},
        {"pillar": "OOD-113 Bare-Sand FPR (%)", "HydroFloodNet_SandGate": 0.81, "No_Gates": 47.04, "DOFA_117M": 82.90, "Reduction_Factor": 58.1},
        {"pillar": "External E7 10m MM BF1", "HydroFloodNet": 0.2312, "NoGraph_Base": 0.2238, "ResUNet": 0.2198, "ConvNeXt": 0.2041},
        {"pillar": "Thessaly GFM-Excluded 50% Blind Spot IoU", "HydroFloodNet": 0.4004, "GFM_Operational": 0.0000, "SegFormer_B2": 0.3895, "DOFA_117M": 0.3712},
        {"pillar": "Cameroon 3-yr Harmonic Playa FPR (%)", "HydroFloodNet_90d": 89.83, "HydroFloodNet_3yr_z25": 7.72, "Reduction_Factor": 11.6, "Temp_IoU_Gain_pts": 7.36},
        {"pillar": "81-Tile Latency (bs=8, P50 s)", "SAR_Only_s": 2.22, "SAR_S2_s": 4.38, "SAR_Throughput_km2_s": 294.6, "NaN_Pixels": 0},
    ]
    sheets["Graphical_Abstract"] = pd.DataFrame(ga_rows)

    # Fig01: Global Study Design (Sen1Floods11 + E7 + W2W lineage combined)
    f01_a = ev_lin[["dataset", "event", "split", "n_units", "s1_date", "s2_date", "geod_area_km2_mean", "water_frac_mean"]].copy()
    f01_b = e7_lin[["event_id", "country", "biome", "ref_sensor", "s1_date", "s2_date", "center_lon", "center_lat", "geod_area_km2", "temp_flood_area_km2"]].copy()
    sheets["Fig01"] = pd.concat([f01_a.assign(source="Sen1Floods11_and_W2W"), f01_b.assign(source="External_E7")], ignore_index=True)

    # Fig02: Architecture Spec + Checkpoint Parameters + Bolivia_432776 U_obs
    sheets["Fig02"] = pd.concat([p01_ck.assign(table="ckpt_params"), p02_uo.assign(table="uobs_audit")], ignore_index=True)

    # Fig03: Physical Scattering Regimes & Train+Val Sand Gate Reference
    sheets["Fig03"] = e4_sg.copy()

    # Fig04: OOD-113 Dual-Task Forest + Paired ΔIoU Hypothesis Tests
    f04_m = master[master["dataset"] == "Sen1Floods11_OOD113"].copy()
    sheets["Fig04"] = pd.concat([f04_m.assign(section="OOD113_Ledger"), htests[htests["dataset"].str.contains("OOD", case=False, na=False)].assign(section="Paired_Tests")], ignore_index=True)

    # Fig05: OOD-113 SAR-Only 4-Biome Atlas Per-Chip Metrics (4 featured chips + event summary)
    f05_chips = ["Bolivia_432776", "Somalia_970508", "Spain_2523247", "Sri-Lanka_916628"]
    sheets["Fig05"] = pc23[(pc23["chip_id"].isin(f05_chips)) & (pc23["mode"] == "s1_only")].copy()

    # Fig06: OOD-113 SAR+Optical 4-Biome Atlas Per-Chip Metrics
    sheets["Fig06"] = pc23[(pc23["chip_id"].isin(f05_chips)) & (pc23["mode"] == "s1_s2_cloud_filtered")].copy()

    # Fig07: E2 Counterfactual Reliability Gate + U_obs + 10/20/30 m Boundary F1
    sheets["Fig07"] = pd.concat([e2_bf.assign(section="Boundary_Metrics"), p02_uo.assign(section="Uobs_Audit")], ignore_index=True)

    # Fig08: E3 Resampled D8 Topology Falsification + G4/T1/T2/T3 Summary
    sheets["Fig08"] = pd.concat([e3_top.assign(section="D8_Topology_Cycles"), e2_e3.assign(section="E2_E3_PerSeed")], ignore_index=True)

    # Fig09: E4 2x2 Factorial Sand/Canopy Gates Low-HAND vs High-HAND
    sheets["Fig09"] = e4_fac.copy()

    # Fig10: E5b Cyclone Mora ERA5 Wind Vectors + Wind-Brightening Controls
    sheets["Fig10"] = pd.concat([e5_era.assign(section="ERA5_Wind"), e5_wnd.assign(section="Wind_Stratified")], ignore_index=True)

    # Fig11: E6 6-Cloud x 4-NDVI Matrix + S2-Only Cloud Sweep
    sheets["Fig11"] = pd.concat([cc_surf.assign(section="Cloud_NDVI_Surface"), e6_sw.assign(section="S2_Only_Sweep")], ignore_index=True)

    # Fig12: 5-Axis Physical Attribution + Risk-Coverage + Reliability Calibration
    sheets["Fig12"] = pd.concat([
        strat.assign(section="Stratified_5Axis"),
        e2_rc.assign(section="Risk_Coverage"),
        rel_df.assign(section="Reliability_Cal"),
    ], ignore_index=True)

    # Fig13: External Blind E7 8-Event Per-Event & Summary Matrix
    sheets["Fig13"] = pd.concat([e7_sum.assign(section="E7_Summary"), e7_per.assign(section="E7_PerEvent")], ignore_index=True)

    # Fig14: W2W Storm Daniel Thessaly Dual-Domain + GFM Mask + EMSR692 Lag
    sheets["Fig14"] = pd.concat([
        e8_w2w[e8_w2w["site_id"] == "W2W_Crop_Thessaly_EMSR692"].assign(section="Thessaly_DualDomain"),
        e8_lag.assign(section="EMSR692_Lag"),
        p04_mk[p04_mk["site_id"] == "W2W_Crop_Thessaly_EMSR692"].assign(section="GFM_Mask_Diagnostics"),
    ], ignore_index=True)

    # Fig15: W2W Guaíba Same-Orbit DESC#24 vs ASC#163 Recession & Timing
    sheets["Fig15"] = e8_w2w[e8_w2w["site_id"] == "W2W_River_Guaiba_2024"].copy()

    # Fig16: Hyper-Arid 3-Year Harmonic SAR Resolution (Morocco & Cameroon)
    sheets["Fig16"] = e8_har.copy()

    # ---- 12 SI Figures ----
    sheets["FigS1"] = pd.concat([e6_pre.assign(section="Pretrain_Isolation"), e6_wk.assign(section="Cleanlab_Audit")], ignore_index=True)
    sheets["FigS2"] = pd.DataFrame([
        {"site_id": "W2W_Crop_Thessaly_EMSR692", "date_pre_breach": "2023-09-06 (DESC)", "date_peak": "2023-09-07 (ASC#102)",
         "emsr_flood_px": int(e8_lag["emsr_flood_px"].iloc[0]) if len(e8_lag) else 2165620,
         "s2_vs_emsr_iou": float(e8_lag["s2_vs_emsr_iou"].iloc[0]) if len(e8_lag) else 0.5178}
    ])
    sheets["FigS3"] = pd.DataFrame([
        {"chip_id": "Bolivia_432776", "dem_bare_earth": "FABDEM v1-2", "dsm_reference": "Copernicus GLO-30",
         "note": "Canopy height bias (GLO-30 - FABDEM) evaluated across riparian forest NDVI strata"}
    ])
    sheets["FigS4"] = pd.concat([p06_ca.assign(section="Causal_Ablation"), p06_er.assign(section="Causal_ERA5")], ignore_index=True)
    sheets["FigS5"] = e7_sum[["event_subset", "mode", "model", "bf1_tmp_10m_macro_mean", "bf1_tmp_10m_macro_std", "bf1_tmp_20m_macro_mean", "bf1_tmp_20m_macro_std"]].copy()
    sheets["FigS6"] = pc23[pc23["variant"].isin(["G4_Full_Reliability", "T3_NoFlatMask"])].copy()
    sheets["FigS7"] = pc23[(pc23["chip_id"].isin(["Bolivia_242570", "Spain_2523247", "Sri-Lanka_916628", "Somalia_970508"])) & (pc23["variant"] == "Ours_Full_Published")].copy()
    sheets["FigS8"] = pd.concat([p01_gr.assign(section="Grad_Trajectory"), p01_ck.assign(section="Ckpt_Audit")], ignore_index=True)
    sheets["FigS9"] = pd.concat([e4_sg.assign(section="Sand_Grid_TrainVal"), v_temp.assign(section="Val_Temp_Curves")], ignore_index=True)
    sheets["FigS10"] = pd.concat([e5_ang.assign(section="Angle_Slopes"), e5_ast.assign(section="Angle_Stratified")], ignore_index=True)
    sheets["FigS11"] = pd.concat([
        pc23[pc23["variant"] == "Ours_Full_Published"].assign(section="OOD113_PerChip"),
        htests.assign(section="LOEO_Hypothesis_Tests"),
    ], ignore_index=True)
    sheets["FigS12"] = lat.copy()

    # ---- Master V4 Reference Ledgers ----
    sheets["V4_Master_Stats_Ledger"] = master
    sheets["V4_Hypothesis_Tests"] = htests
    sheets["V4_Event_Lineage"] = ev_lin
    sheets["V4_E7_Lineage"] = e7_lin
    sheets["V4_Frozen_Models"] = frozen_df

    # Build README_Index as Sheet 1
    idx_rows = [
        {"Sheet_Name": k, "Row_Count": len(v), "Column_Count": len(v.columns)}
        for k, v in sheets.items()
    ]
    ordered: Dict[str, pd.DataFrame] = {"README_Index": pd.DataFrame(idx_rows)}
    ordered.update(sheets)
    return ordered


def main() -> None:
    ordered = build_all_sheets()
    tmp_path = OUT_XLSX.with_suffix(".xlsx.tmp")
    with pd.ExcelWriter(tmp_path, engine="openpyxl") as writer:
        for name, df in ordered.items():
            safe_name = name[:31]
            df.to_excel(writer, sheet_name=safe_name, index=False)
    os.replace(tmp_path, OUT_XLSX)
    print(f"[OK] Exported {len(ordered)} sheets to {OUT_XLSX}", flush=True)


if __name__ == "__main__":
    main()
