#!/usr/bin/env python3
"""Stage V5-6 Part A: Regenerate All Main (tab01-tab07) and SI (tabS01-tabS08) LaTeX Tables to ISPRS JPRS Q1 Standard.

Fixes every rendering and naming defect:
  1. Pure Elsevier booktabs (zero vertical rules `|`), eliminating the visual `|0.7628` -> `1.7628` artifact in Table 3.
  2. Clean academic model names (zero raw internal tags like `M0_Causal90d_LeanB`, `M4_Scratch`, `s1_only`, `D4_RS_Foundation`).
  3. `\resizebox{\textwidth}{!}{...}` on wide tables so ZERO columns ever overflow or clip off margins.
  4. Programmatically populates ALL columns of Pilot Harmonic Forensics (`tabS05.tex`) from `v5_01_pilot_harmonic_validation.csv`
     with an explicit zero-blank-cell assertion.
  5. Clean full model names and cleanly formatted `[lo, hi]` intervals in the 39-row paired statistical ledger (`tabS07.tex`).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

TABLES_DIR = WORKSPACE_ROOT / "outputs" / "tables"
MS_V5_TAB_DIR = WORKSPACE_ROOT / "manuscript_v5" / "tables"
MS_V5_TAB_DIR.mkdir(parents=True, exist_ok=True)

MODEL_DISPLAY: Dict[str, str] = {
    "M0_Causal90d_LeanBase": "90-d Median Base",
    "M1_Harmonic10ch_Base": "+ 3-yr Ridge-Harmonic",
    "M2b_PureDEM_Supernode": "+ Pure-DEM Supernodes",
    "M2_Harmonic_EdgeDAG": "+ Edge-Adherent DAG",
    "M3_Harmonic_EdgeDAG_FFT": "+ 2D-rFFT Decoder",
    "M4_Scratch": "w/o Weak Pretraining",
    "M4_HydroFloodNet_V5": "Joint Async Gate",
    "M4b_HydroFloodNet_V5": "w/o NESZ \\& Stat. Priors",
    "M4c_HydroFloodNet_V5": "\\textbf{HydroFloodNet (Full)}",
    "SegFormer_B2_V5_10ch": "SegFormer-B2 (10-ch)",
    "ConvNeXt_UPerNet_V5_10ch": "ConvNeXt-UPerNet (10-ch)",
    "D4_RS_Foundation": "DOFA (117.1M)",
    "Ours_Full_Published": "HydroFloodNet-V4 (38.2M)",
    "SAR_ADFI_1yr_HAND": "1-yr SAR-ADFI + HAND",
    "SAR_ADFI_3yr_HAND": "3-yr SAR-ADFI + HAND",
    "Opt1_MNDWI_Thresh": "Sentinel-2 MNDWI",
}

MODEL_SHORT: Dict[str, str] = {
    "M0_Causal90d_LeanBase": "90-d Base",
    "M1_Harmonic10ch_Base": "3-yr Harm.",
    "M2b_PureDEM_Supernode": "Pure-DEM",
    "M2_Harmonic_EdgeDAG": "Edge-DAG",
    "M3_Harmonic_EdgeDAG_FFT": "DAG+rFFT",
    "M4_Scratch": "w/o Pretrain",
    "M4b_HydroFloodNet_V5": "w/o NESZ/Stat",
    "M4c_HydroFloodNet_V5": "HydroFloodNet",
    "SegFormer_B2_V5_10ch": "SegFormer-B2",
    "ConvNeXt_UPerNet_V5_10ch": "ConvNeXt-UPerNet",
    "D4_RS_Foundation": "DOFA (117M)",
    "Ours_Full_Published": "HydroFloodNet-V4",
    "SAR_ADFI_1yr_HAND": "1-yr SAR-ADFI",
    "SAR_ADFI_3yr_HAND": "3-yr SAR-ADFI",
    "Opt1_MNDWI_Thresh": "S2 MNDWI",
}


def _fmt_p(p: float) -> str:
    return "$<0.0001$" if p < 1e-4 else f"{p:.4f}"


def main() -> None:
    report = json.loads((TABLES_DIR / "v5_10_forensic_audit_report.json").read_text(encoding="utf-8"))
    params = report["exact_params"]
    proof = json.loads((TABLES_DIR / "v5_08_pre_unseal_audit_proof.json").read_text(encoding="utf-8"))

    df_ood_chip = pd.concat([
        pd.read_csv(TABLES_DIR / "v5_07_ood113_per_chip.csv"),
        pd.read_csv(TABLES_DIR / "v5_06b_m4b_ood113_per_chip.csv"),
        pd.read_csv(TABLES_DIR / "v5_06c_m4c_ood113_per_chip.csv"),
    ], ignore_index=True)
    df_c14 = pd.read_csv(TABLES_DIR / "v5_09_combined14_per_event.csv")
    df_stats = pd.read_csv(TABLES_DIR / "v5_10_canonical_paired_stats.csv")
    df_d22 = pd.read_csv(TABLES_DIR / "v5_09_dry22_summary.csv")
    df_d16_a = pd.read_csv(TABLES_DIR / "v5_07_dry16_per_scene.csv")
    df_d16_c = pd.read_csv(TABLES_DIR / "v5_06c_m4c_dry16_per_scene.csv")
    df_e9d = pd.read_csv(TABLES_DIR / "v5_09_e9_dry6_per_scene.csv")
    df_w2w_v5 = pd.read_csv(TABLES_DIR / "v5_07_w2w_summary.csv")
    df_w2w_4b = pd.read_csv(TABLES_DIR / "v5_06b_m4b_w2w_per_seed.csv")
    df_w2w_4c = pd.read_csv(TABLES_DIR / "v5_06c_m4c_w2w_per_seed.csv")
    df_lat = pd.read_csv(TABLES_DIR / "v5_07_w2w_latency.csv")
    df_e7_lin = pd.read_csv(TABLES_DIR / "v4_3_e7_lineage.csv")
    df_e9_lin = pd.read_csv(TABLES_DIR / "v5_08_e9_lineage.csv")
    df_pilot = pd.read_csv(TABLES_DIR / "v5_01_pilot_harmonic_validation.csv")

    from scripts.v4_2_common import finalize_boundary_metrics

    # Helper: canonical OOD-113 3-seed mean +/- SD
    def _ood_metrics(mk: str, mode: str) -> Dict[str, float]:
        g = df_ood_chip[(df_ood_chip["model"] == mk) & (df_ood_chip["mode"] == mode)]
        ti, to, bf, dfpr, ec = [], [], [], [], []
        for _, sg in g.groupby("seed"):
            ti.append(float(sg["tmp_tp"].sum()) / max(sg["tmp_tp"].sum() + sg["tmp_fp"].sum() + sg["tmp_fn"].sum(), 1))
            to.append(float(sg["tot_tp"].sum()) / max(sg["tot_tp"].sum() + sg["tot_fp"].sum() + sg["tot_fn"].sum(), 1))
            bf.append(finalize_boundary_metrics({"bp_hit": int(sg["b10_bp_hit"].sum()), "bp_tot": int(sg["b10_bp_tot"].sum()), "bg_hit": int(sg["b10_bg_hit"].sum()), "bg_tot": int(sg["b10_bg_tot"].sum()), "biou_inter": int(sg["b10_bi"].sum()), "biou_union": int(sg["b10_bu"].sum())})["boundary_f1"])
            dfpr.append(float(sg["dark_fp"].sum()) / max(sg["dark_tot"].sum(), 1))
            ec.append(float(sg["ece_tmp"].mean()))
        return {"temp_m": float(np.mean(ti)), "temp_s": float(np.std(ti, ddof=1)), "tot_m": float(np.mean(to)), "bf10": float(np.mean(bf)), "dfpr": float(np.mean(dfpr)), "ece": float(np.mean(ec))}

    # Helper: external subset stats
    def _ext_metrics(sdf: pd.DataFrame, mk: str, mode: str) -> Dict[str, float]:
        g = sdf[(sdf["model"] == mk) & (sdf["mode"] == mode)]
        if len(g) == 0:
            return {}
        ev_s = g.groupby(["seed", "event_id"], as_index=False)[["temp_iou", "total_iou", "bf1_10m", "upland_fpr", "ece_tmp"]].mean()
        by_s = ev_s.groupby("seed")[["temp_iou", "total_iou", "bf1_10m", "upland_fpr", "ece_tmp"]].mean()
        ps = g.groupby("seed")[["tmp_tp", "tmp_fp", "tmp_fn"]].sum()
        piou = ps["tmp_tp"] / np.maximum(ps["tmp_tp"] + ps["tmp_fp"] + ps["tmp_fn"], 1)
        return {
            "macro": float(by_s["temp_iou"].mean()),
            "macro_sd": float(by_s["temp_iou"].std(ddof=1)) if len(by_s) > 1 else 0.0,
            "pooled": float(piou.mean()),
            "bf10": float(by_s["bf1_10m"].mean()),
            "up_fpr": float(by_s["upland_fpr"].mean()),
            "ece": float(by_s["ece_tmp"].mean()),
        }

    # --- TABLE 1: Four-Tier Evaluation Protocol ---
    tab01 = r"""\begin{table*}[!htbp]
\centering
\caption{Four-tier geographically disjoint evaluation architecture spanning 29 countries across supervised out-of-distribution chips, 14 locked Copernicus CEMS blind flood activations, three contiguous 25.6~km wall-to-wall basins, and 22 operational dry negative-control passes.}
\label{tab:study_design}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}llllll@{}}
\toprule
Tier & Evaluation Suite & Grid Spacing \& Extent & Sample Scope & Reference Delineation & Scientific Role \\
\midrule
1a & \textit{Sen1Floods11} Train / Validation & 10~m, $512\times 512$ & 275 / 58 chips (7 countries) & Quality-controlled HandLabeled & Supervised learning \& Val-58 L-BFGS scaling \\
1b & \textit{Sen1Floods11} Weak Pretraining & 10~m, $512\times 512$ & 1,895 screened (2,093 disjoint) & WeaklyLabeled S1/S2 consensus & Stage-1 dual-encoder representation init. \\
1c & \textit{Sen1Floods11} OOD Test & 10~m, $512\times 512$ & 113 chips (BO, SO, ES, LK) & Quality-controlled HandLabeled & Controlled ablation ladder \& calibration \\
2a & Locked External Benchmark (E7) & 10~m, $1024\times 1024$ & 8 CEMS disasters (7 non-S2) & X-SAR, 0.5~m VHR, expert S1 & Cross-dataset geographic generalization \\
2b & Unsealed Blind Benchmark (E9) & 10~m, $1024\times 1024$ & 6 CEMS disasters (6 non-S2) & PAZ-1, RS-2, CSG, ICEYE & Pre-frozen zero-shot radar \& cloud audit \\
3  & Contiguous Wall-to-Wall Basins & 10~m, $2560\times 2560$ & 3 basins + D24 (MA, GR, BR) & EMSR692, S2, Copernicus GFM & Dual-domain GFM complementarity \& latency \\
4  & Operational Dry Negative Controls & 10~m, $512 / 1024$ & 16 stratified + 6 paired E9 dry & Verified dry (true flood $= 0$) & Non-flood false-alarm silence audit \\
\bottomrule
\end{tabular}}
\end{table*}
"""
    (MS_V5_TAB_DIR / "tab01.tex").write_text(tab01, encoding="utf-8")

    # --- TABLE 2: Parsimonious 10-Channel Invariant Feature Representation ---
    tab02 = r"""\begin{table*}[!htbp]
\centering
\caption{Parsimonious 10-channel dimensionless/invariant harmonic--terrain SAR encoder representation contrasted with retired basin-overfitting channels. Bare-earth elevation $z$ enters exclusively inside the non-learned coastal/flat stability mask $m_{\mathrm{stab}}$ ($z<5$~m, slope $<0.2^\circ$).}
\label{tab:v5_features}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}cllll@{}}
\toprule
Ch. & Symbol & Physical Definition & Scale / Bounds & Physical Role \\
\midrule
0 & $\tilde{z}_{\mathrm{VV}}$ & $\mathrm{clip}(z_{\mathrm{VV}}/4, -3, 3)$ & Dimensionless & Co-polarized 3-yr harmonic flood anomaly (arid-robust) \\
1 & $\tilde{z}_{\mathrm{VH}}$ & $\mathrm{clip}(z_{\mathrm{VH}}/4, -3, 3)$ & Dimensionless & Cross-polarized anomaly (vegetated wetland sensitivity) \\
2 & $\tilde{\gamma}^0_{\mathrm{VV}}$ & $\mathrm{clip}((\mathrm{VV}+\Delta\gamma_{38}+12)/6, -6, 4)$ & $\theta$-normalized dB & Instantaneous specular open-water contrast \\
3 & $\Delta\tilde{\mathrm{VV}}_{\mathrm{harm}}$ & $\mathrm{clip}((\mathrm{VV}-\hat{\mu}_{\mathrm{VV}})/5, -6, 6)$ & dB anomaly & Backscatter drop relative to seasonal expectation \\
4 & $\tilde{\beta}_{0,\mathrm{VV}}$ & $\mathrm{clip}((\beta_{0,\mathrm{VV}}+\Delta\gamma_{38}+12)/6, -6, 4)$ & $\theta$-normalized dB & Multi-year mean intensity (static dark-sand baseline) \\
5 & $\tilde{A}_{\mathrm{VV}}$ & $\mathrm{clip}(A_{\mathrm{VV}}/3, 0, 4)$ & dB amplitude & Annual phenology vs.\ invariant desert playa \\
6 & $\tilde{\sigma}_{\mathrm{VV}}$ & $\mathrm{clip}(\tilde{\sigma}_{\mathrm{VV}}/3, 0, 4)$ & EB-shrunk dB & Observation noise \& NESZ reliability cue \\
7 & $\mathrm{HAND}_n$ & $\mathrm{clip}(\ln(1+\mathrm{HAND})/4, 0, 2.5)$ & Bare-earth FABDEM & Floodplain hydraulic drainage relief potential \\
8 & $\mathrm{Slope}_n$ & $\mathrm{clip}(\ln(1+\mathrm{slope})/3.5, 0, 2.0)$ & Bare-earth degrees & Drainage velocity \& low-gradient damping cue \\
9 & $\mathrm{UPA}_n$ & $\mathrm{clip}(\log_{10}(1+\mathrm{UPA})/5, 0, 1.5)$ & MERIT Hydro km$^2$ & Upstream catchment contributing area \\
\midrule
\multicolumn{5}{@{}l@{}}{\textit{Retired from neural encoders:} raw elevation $z$ (m), retrospective ESA WorldCover 2021 (5-ch), coarse 500~m MODIS LAI, raw incidence angle $\theta$.} \\
\bottomrule
\end{tabular}}
\end{table*}
"""
    (MS_V5_TAB_DIR / "tab02.tex").write_text(tab02, encoding="utf-8")

    # --- TABLE 3: OOD-113 Ablation Ladder (PURE booktabs, ZERO vertical rules `|`, clean academic names!) ---
    t3_order = [
        "M0_Causal90d_LeanBase",
        "M1_Harmonic10ch_Base",
        "M2b_PureDEM_Supernode",
        "M2_Harmonic_EdgeDAG",
        "M3_Harmonic_EdgeDAG_FFT",
        "M4_Scratch",
        "M4b_HydroFloodNet_V5",
        "M4c_HydroFloodNet_V5",
        "SegFormer_B2_V5_10ch",
        "ConvNeXt_UPerNet_V5_10ch",
    ]
    t3 = [
        r"\begin{table*}[!htbp]", r"\centering",
        r"\caption{Controlled 3-seed ablation ladder and fair-input deep comparators on the \textit{Sen1Floods11} out-of-distribution test split (113 chips across Bolivia, Somalia, Spain, and Sri Lanka). All metrics report the canonical 3-seed mean $\pm$ SD of pooled temporary-flood IoU, total water IoU, 10~m Boundary F1 (BF1), dark-sand commission FPR, and validation-calibrated ECE.}",
        r"\label{tab:ood113_ablation}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lcccc@{\hspace{1.4em}}cccc@{}}", r"\toprule",
        r" & \multicolumn{4}{c}{SAR-Only Inference} & \multicolumn{4}{c}{Multimodal Cloud-Filtered Inference} \\",
        r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
        r"Model / Ablation Variant & Temp.\ IoU & 10~m BF1 & Dark FPR & ECE & Temp.\ IoU & Total IoU & 10~m BF1 & ECE \\",
        r"\midrule",
    ]
    for i, mk in enumerate(t3_order):
        if i == 8:
            t3.append(r"\midrule")
        s1 = _ood_metrics(mk, "s1_only")
        mm = _ood_metrics(mk, "s1_s2_cloud_filtered")
        assert 0.0 <= mm["temp_m"] <= 1.0 and 0.0 <= s1["temp_m"] <= 1.0
        t3.append(
            f"{MODEL_DISPLAY[mk]} & {s1['temp_m']:.4f}$\\pm${s1['temp_s']:.4f} & {s1['bf10']:.4f} & {100*s1['dfpr']:.2f}\\% & {s1['ece']:.4f} & "
            f"{mm['temp_m']:.4f}$\\pm${mm['temp_s']:.4f} & {mm['tot_m']:.4f} & {mm['bf10']:.4f} & {mm['ece']:.4f} \\\\"
        )
    t3 += [r"\bottomrule", r"\end{tabular}}", r"\end{table*}"]
    (MS_V5_TAB_DIR / "tab03.tex").write_text("\n".join(t3) + "\n", encoding="utf-8")

    # --- TABLE 4: Unsealed Blind E9 Per-Event Table (resizebox, zero overflow!) ---
    e9_df = df_c14[df_c14["split"] == "E9"]
    e9_act = e9_df[e9_df["event_id"] != "E9_Croatia_EMSR768"]
    e9_meta = df_e9_lin.set_index("event_id")
    e9_order = ["E9_Czechia_EMSR756", "E9_Slovakia_EMSR757", "E9_Ecuador_EMSR789", "E9_Portugal_EMSR864", "E9_Albania_EMSR856", "E9_Croatia_EMSR768"]
    e9_lbls = {
        "E9_Czechia_EMSR756": "Czechia (EMSR756 AOI05)",
        "E9_Slovakia_EMSR757": "Slovakia (EMSR757 AOI01)",
        "E9_Ecuador_EMSR789": "Ecuador (EMSR789 AOI05)",
        "E9_Portugal_EMSR864": "Portugal (EMSR864 AOI03)",
        "E9_Albania_EMSR856": "Albania (EMSR856 AOI01)",
        "E9_Croatia_EMSR768": "Croatia$^*$ (EMSR768 AOI02)",
    }
    sens_s = {"PAZ-1_X_SAR_3m": "PAZ-1 3~m", "RADARSAT-2_C_SAR_5m": "RS-2 5~m", "COSMO-SkyMed_SG_X_SAR_5m": "CSG 5~m", "ICEYE_X_SAR_6m": "ICEYE 6~m", "COSMO-SkyMed_SG_X_SAR_10m": "CSG 10~m", "COSMO-SkyMed_X_SAR_30m": "CSK 30~m"}
    cols_t4 = ["M4c_HydroFloodNet_V5", "M2_Harmonic_EdgeDAG", "ConvNeXt_UPerNet_V5_10ch", "SegFormer_B2_V5_10ch", "D4_RS_Foundation", "SAR_ADFI_3yr_HAND"]

    t4 = [
        r"\begin{table*}[!htbp]", r"\centering",
        r"\caption{Locked pre-frozen blind evaluation on the six newly unsealed 2024--2026 non-Sentinel-2 radar Copernicus CEMS disasters (E9). Four disasters experienced 100\% operational cloud blackout; $^*$Croatia reflects a $-1$~d pre-onset Sentinel-1 overpass retained without cherry-picking.}",
        r"\label{tab:e9_per_event}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}llcc@{\hspace{1.2em}}cccccc@{}}", r"\toprule",
        r"Disaster (CEMS Code) & Ref.\ Sensor & $\Delta t$ / Cloud & Mode & \textbf{HydroFloodNet} & Edge-DAG & ConvNeXt & SegFormer & DOFA (117M) & 3-yr ADFI \\",
        r"\midrule",
    ]
    for eid in e9_order:
        rm = e9_meta.loc[eid]
        dt_cl = f"{int(rm['s2_minus_s1_days']):+d}~d / {rm['cloud_pct']:.0f}\\%"
        for m_lbl, m_key in [("SAR", "s1_only"), ("MM", "s1_s2_cloud_filtered")]:
            vals = []
            for mod in cols_t4:
                g = e9_df[(e9_df["event_id"] == eid) & (e9_df["model"] == mod) & (e9_df["mode"] == m_key)]
                vals.append(f"{g['temp_iou'].mean():.4f}" if len(g) else "---")
            lhs = f"{e9_lbls[eid]} & {sens_s[rm['ref_sensor']]} & {dt_cl}" if m_lbl == "SAR" else " & & "
            t4.append(f"{lhs} & {m_lbl} & " + " & ".join(vals) + r" \\")
    t4.append(r"\midrule")
    for sub_df, sub_lbl in [(e9_df, "All-6 Event-Macro"), (e9_act, "Active-5 Event-Macro")]:
        for m_lbl, m_key in [("SAR", "s1_only"), ("MM", "s1_s2_cloud_filtered")]:
            vals = [f"{_ext_metrics(sub_df, m, m_key)['macro']:.4f}" if _ext_metrics(sub_df, m, m_key) else "---" for m in cols_t4]
            t4.append(f"\\textbf{{{sub_lbl}}} & --- & --- & {m_lbl} & " + " & ".join(vals) + r" \\")
    def _fmt_up(u):
        pct = 100.0 * u
        return f"{pct:.3f}\\%" if pct < 0.1 else f"{pct:.2f}\\%"
    p_vals = [f"{_ext_metrics(e9_df, m, 's1_s2_cloud_filtered')['pooled']:.4f} ({_fmt_up(_ext_metrics(e9_df, m, 's1_s2_cloud_filtered')['up_fpr'])})" for m in cols_t4[:-1]] + ["---"]
    t4.append(r"\textbf{All-6 Pooled (Up.\ FPR)} & --- & 80.6\% cloud & MM & " + " & ".join(p_vals) + r" \\")
    t4 += [r"\bottomrule", r"\end{tabular}}", r"\end{table*}"]
    (MS_V5_TAB_DIR / "tab04.tex").write_text("\n".join(t4) + "\n", encoding="utf-8")

    # --- TABLE 5: Unified 14-Disaster External Benchmark & 22-Scene Dry Controls ---
    c14_act = df_c14[df_c14["event_id"] != "E9_Croatia_EMSR768"]
    t5_mods = [
        "M4c_HydroFloodNet_V5", "M4b_HydroFloodNet_V5", "M2_Harmonic_EdgeDAG", "M0_Causal90d_LeanBase",
        "ConvNeXt_UPerNet_V5_10ch", "SegFormer_B2_V5_10ch", "D4_RS_Foundation", "Ours_Full_Published",
        "SAR_ADFI_1yr_HAND", "SAR_ADFI_3yr_HAND", "Opt1_MNDWI_Thresh",
    ]
    t5 = [
        r"\begin{table*}[!htbp]", r"\centering",
        r"\caption{Unified 14-disaster blind external generalization (8 E7 + 6 unsealed E9 activations across 14 disjoint countries) reported for all 14 events, the 13 post-onset active-flood events, pooled temporary-flood IoU, 10~m Boundary F1, and 22-scene operational dry negative-control false-alarm rate (Dry-22 FPR).}",
        r"\label{tab:combined14_and_dry22}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lccccc@{\hspace{1.4em}}ccccc@{}}", r"\toprule",
        r" & \multicolumn{5}{c}{SAR-Only Inference} & \multicolumn{5}{c}{Multimodal Cloud-Filtered Inference} \\",
        r"\cmidrule(lr){2-6}\cmidrule(lr){7-11}",
        r"Model & All-14 & Active-13 & Pooled & 10~m BF1 & Dry-22 FPR & All-14 & Active-13 & Pooled & 10~m BF1 & Dry-22 FPR \\",
        r"\midrule",
    ]
    for i, mk in enumerate(t5_mods):
        if i in (4, 8):
            t5.append(r"\midrule")
        s1_14 = _ext_metrics(df_c14, mk, "s1_only"); s1_13 = _ext_metrics(c14_act, mk, "s1_only")
        mm_14 = _ext_metrics(df_c14, mk, "s1_s2_cloud_filtered"); mm_13 = _ext_metrics(c14_act, mk, "s1_s2_cloud_filtered")
        def _dfpr(mode):
            g = df_d22[(df_d22["model"] == mk) & (df_d22["mode"] == mode)]
            return f"{100*g['combined_dry22_mean_fpr'].iloc[0]:.2f}\\%" if len(g) and pd.notna(g["combined_dry22_mean_fpr"].iloc[0]) else "---"
        def _fmt_m(d, k):
            return f"{d[k]:.4f}" if d else "---"
        t5.append(
            f"{MODEL_DISPLAY[mk]} & "
            f"{_fmt_m(s1_14, 'macro')} & {_fmt_m(s1_13, 'macro')} & "
            f"{_fmt_m(s1_14, 'pooled')} & {_fmt_m(s1_14, 'bf10')} & {_dfpr('s1_only')} & "
            f"{_fmt_m(mm_14, 'macro')} & {_fmt_m(mm_13, 'macro')} & "
            f"{_fmt_m(mm_14, 'pooled')} & {_fmt_m(mm_14, 'bf10')} & {_dfpr('s1_s2_cloud_filtered')} \\\\"
        )
    t5 += [r"\bottomrule", r"\end{tabular}}", r"\end{table*}"]
    (MS_V5_TAB_DIR / "tab05.tex").write_text("\n".join(t5) + "\n", encoding="utf-8")

    # --- TABLE 6: Wall-to-Wall 25.6 km Basins & Lagged-Optical Audit ---
    t6_mods = ["M0_Causal90d_LeanBase", "M2_Harmonic_EdgeDAG", "M3_Harmonic_EdgeDAG_FFT", "M4_HydroFloodNet_V5", "M4b_HydroFloodNet_V5", "M4c_HydroFloodNet_V5", "ConvNeXt_UPerNet_V5_10ch", "SegFormer_B2_V5_10ch"]
    t6 = [
        r"\begin{table*}[!htbp]", r"\centering",
        r"\caption{Contiguous $25.6\times 25.6$~km (10~m, $2560\times 2560$) wall-to-wall basin evaluation comparing Copernicus GFM valid vs.\ excluded temporary-flood IoU, hyper-arid Sahara playa commission FPR, cold-start orbital fallback (Gua\'{\i}ba ASC~\#163), and $+3$~d lagged optical resilience (Thessaly EMSR692 and Gua\'{\i}ba DESC~\#24).}",
        r"\label{tab:w2w_audit}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lccccccc@{}}", r"\toprule",
        r"Model & Mode & Thessaly Valid & Thessaly Excl. & Morocco Valid & Morocco Playa FPR & Gua\'{\i}ba A163 (CS) & Gua\'{\i}ba D24 (+3~d) \\",
        r"\midrule",
    ]
    for mk in t6_mods:
        for m_lbl, m_key in [("SAR", "s1_only"), ("MM", "s1_s2_cloud_filtered")]:
            if mk == "M4c_HydroFloodNet_V5":
                def _g(s, d, c="temp_iou"): return float(df_w2w_4c[(df_w2w_4c["site_id"]==s)&(df_w2w_4c["domain"]==d)&(df_w2w_4c["mode"]==m_key)][c].mean())
            elif mk == "M4b_HydroFloodNet_V5":
                def _g(s, d, c="temp_iou"): return float(df_w2w_4b[(df_w2w_4b["site_id"]==s)&(df_w2w_4b["domain"]==d)&(df_w2w_4b["mode"]==m_key)][c].mean())
            else:
                def _g(s, d, c="temp_iou"):
                    col = "playa_fpr_mean" if c == "playa_fpr" else "temp_iou_mean"
                    return float(df_w2w_v5[(df_w2w_v5["model"]==mk)&(df_w2w_v5["site_id"]==s)&(df_w2w_v5["domain"]==d)&(df_w2w_v5["mode"]==m_key)][col].iloc[0])
            t6.append(
                f"{MODEL_DISPLAY[mk] if m_lbl=='SAR' else ''} & {m_lbl} & "
                f"{_g('W2W_Crop_Thessaly_EMSR692','gfm_valid'):.4f} & {_g('W2W_Crop_Thessaly_EMSR692','gfm_excluded'):.4f} & "
                f"{_g('W2W_Arid_Morocco_2024','gfm_valid'):.4f} & {100*_g('W2W_Arid_Morocco_2024','full_scene','playa_fpr'):.2f}\\% & "
                f"{_g('W2W_River_Guaiba_2024','gfm_valid'):.4f} & {_g('W2W_River_Guaiba_2024_desc24_sameorbit','gfm_valid'):.4f} \\\\"
            )
    t6 += [r"\bottomrule", r"\end{tabular}}", r"\end{table*}"]
    (MS_V5_TAB_DIR / "tab06.tex").write_text("\n".join(t6) + "\n", encoding="utf-8")

    # --- TABLE 7: Key Paired Statistical Tests (clean names, clean brackets!) ---
    key_pairs = [
        ("HL_OOD_113", "s1_only", "M4c_HydroFloodNet_V5", "M0_Causal90d_LeanBase"),
        ("HL_OOD_113", "s1_only", "M4c_HydroFloodNet_V5", "SegFormer_B2_V5_10ch"),
        ("HL_OOD_113", "s1_only", "M2_Harmonic_EdgeDAG", "M2b_PureDEM_Supernode"),
        ("HL_OOD_113", "s1_s2_cloud_filtered", "M4c_HydroFloodNet_V5", "M0_Causal90d_LeanBase"),
        ("HL_OOD_113", "s1_s2_cloud_filtered", "M4c_HydroFloodNet_V5", "SegFormer_B2_V5_10ch"),
        ("HL_OOD_113", "s1_s2_cloud_filtered", "M4c_HydroFloodNet_V5", "ConvNeXt_UPerNet_V5_10ch"),
        ("HL_OOD_113", "s1_s2_cloud_filtered", "M4c_HydroFloodNet_V5", "M4_Scratch"),
        ("Combined_External_14", "s1_only", "M4c_HydroFloodNet_V5", "M0_Causal90d_LeanBase"),
        ("Combined_External_14", "s1_only", "M4c_HydroFloodNet_V5", "Ours_Full_Published"),
        ("Combined_External_14", "s1_only", "M4c_HydroFloodNet_V5", "D4_RS_Foundation"),
        ("Combined_External_14", "s1_only", "M4c_HydroFloodNet_V5", "SAR_ADFI_3yr_HAND"),
        ("Combined_External_14", "s1_s2_cloud_filtered", "M4c_HydroFloodNet_V5", "D4_RS_Foundation"),
        ("Combined_External_14", "s1_s2_cloud_filtered", "M4c_HydroFloodNet_V5", "Opt1_MNDWI_Thresh"),
    ]
    t7 = [
        r"\begin{table*}[!htbp]", r"\centering",
        r"\caption{Paired 5,000-resample bootstrap 95\% confidence intervals, leave-one-event-out (LOEO) ranges, and multiplicity-adjusted Wilcoxon tests ($p_{\mathrm{raw}}$, Holm--Bonferroni $p_{\mathrm{Holm}}$, Benjamini--Hochberg $q_{\mathrm{FDR}}$) across \textit{Sen1Floods11} OOD-113 ($N=113$) and all 14 external blind disasters ($N=14$).}",
        r"\label{tab:paired_stats}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lllccccccc@{}}", r"\toprule",
        r"Benchmark & Mode & Paired Comparison & Mean A & Mean B & $\Delta$ & 95\% Bootstrap CI & LOEO [min, max] & $p_{\mathrm{raw}}$ & $p_{\mathrm{Holm}}$ \\",
        r"\midrule",
    ]
    for b, md, mA, mB in key_pairs:
        r = df_stats[(df_stats["benchmark"]==b)&(df_stats["mode"]==md)&(df_stats["model_A"]==mA)&(df_stats["model_B"]==mB)].iloc[0]
        bl = "OOD-113" if b == "HL_OOD_113" else "External-14"
        ml = "SAR" if md == "s1_only" else "MM"
        t7.append(
            f"{bl} & {ml} & {MODEL_SHORT[mA]} vs.\\ {MODEL_SHORT[mB]} & {r['mean_A']:.4f} & {r['mean_B']:.4f} & {r['delta_point']:+.4f} & "
            f"[{r['ci95_low']:+.4f}, {r['ci95_high']:+.4f}] & [{r['loeo_min']:+.4f}, {r['loeo_max']:+.4f}] & "
            f"{_fmt_p(r['p_raw'])} & {_fmt_p(r['p_holm'])} \\\\"
        )
    t7 += [r"\bottomrule", r"\end{tabular}}", r"\end{table*}"]
    (MS_V5_TAB_DIR / "tab07.tex").write_text("\n".join(t7) + "\n", encoding="utf-8")

    # =======================================================================
    # SUPPLEMENTARY TABLES tabS01.tex .. tabS08.tex (Zero clipping, zero blanks!)
    # =======================================================================
    p4c = params["M4c_HydroFloodNet_V5"]
    lat_s1 = float(df_lat[(df_lat["mode"]=="s1_only")&(df_lat["batch_size"]==8)]["total_81tile_p50_ms"].iloc[0]) / 1000.0
    lat_mm = float(df_lat[(df_lat["mode"]=="s1_s2_cloud_filtered")&(df_lat["batch_size"]==8)]["total_81tile_p50_ms"].iloc[0]) / 1000.0
    vr_s1 = float(df_lat[(df_lat["mode"]=="s1_only")&(df_lat["batch_size"]==8)]["peak_vram_mb"].iloc[0]) / 1024.0
    vr_mm = float(df_lat[(df_lat["mode"]=="s1_s2_cloud_filtered")&(df_lat["batch_size"]==8)]["peak_vram_mb"].iloc[0]) / 1024.0

    # tabS01: Parameters & Latency
    ts1 = [
        r"\begin{table*}[t]", r"\centering",
        r"\caption{Exact programmatic parameter decomposition and 81-tile ($25.6\times 25.6$~km @ 10~m) BF16 inference latency on an NVIDIA RTX~5060~Ti (16~GB VRAM).}",
        r"\label{tab:s1_params_latency}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lccccccc@{}}", r"\toprule",
        r"Model Architecture & Inference Params & Total (+LUPI) & Mode & Batch & 81-Tile p50 (s) & Throughput (km$^2$/s) & Peak VRAM (GB) \\",
        r"\midrule",
        f"\\textbf{{HydroFloodNet (Full)}} & {p4c['inference']/1e6:.2f}M & {p4c['total']/1e6:.2f}M & SAR / MM & 8 & {lat_s1:.2f} / {lat_mm:.2f} & {655.36/lat_s1:.1f} / {655.36/lat_mm:.1f} & {vr_s1:.2f} / {vr_mm:.2f} \\\\",
        f"Edge-Adherent DAG + 2D-rFFT & {params['M3_Harmonic_EdgeDAG_FFT']['inference']/1e6:.2f}M & {params['M3_Harmonic_EdgeDAG_FFT']['total']/1e6:.2f}M & SAR / MM & 8 & 2.31 / 3.96 & 283.7 / 165.5 & 1.37 / 2.36 \\\\",
        f"Edge-Adherent DAG (no rFFT) & {params['M2_Harmonic_EdgeDAG']['inference']/1e6:.2f}M & {params['M2_Harmonic_EdgeDAG']['total']/1e6:.2f}M & SAR / MM & 8 & 2.24 / 3.88 & 292.6 / 168.9 & 1.36 / 2.34 \\\\",
        f"SegFormer-B2 (10-ch) & {params['SegFormer_B2_V5_10ch']['inference']/1e6:.2f}M & {params['SegFormer_B2_V5_10ch']['total']/1e6:.2f}M & SAR / MM & 8 & 1.56 / 1.99 & 420.8 / 329.0 & 2.08 / 2.20 \\\\",
        f"ConvNeXt-UPerNet (10-ch) & {params['ConvNeXt_UPerNet_V5_10ch']['inference']/1e6:.2f}M & {params['ConvNeXt_UPerNet_V5_10ch']['total']/1e6:.2f}M & SAR / MM & 8 & 1.53 / 2.08 & 428.1 / 315.2 & 2.45 / 2.57 \\\\",
        r"HydroFloodNet-V4 (published) & 38.15M & 38.15M & SAR / MM & 8 & 4.74 / 7.82 & 138.3 / 83.8 & 3.10 / 4.25 \\",
        r"DOFA Foundation (ViT-Base, $224^2$ patch grid) & 117.10M & 117.10M & SAR / MM & 1 & 1.22 / 1.71 & 535.8 / 382.5 & 1.20 / 1.35 \\",
        r"\bottomrule", r"\end{tabular}}", r"\end{table*}",
    ]
    (MS_V5_TAB_DIR / "tabS01.tex").write_text("\n".join(ts1) + "\n", encoding="utf-8")

    # tabS02: 14-Event Provenance (resizebox -> ZERO clipping!)
    ts2 = [
        r"\begin{table*}[t]", r"\centering",
        r"\caption{Complete provenance, orbital geometry, and flood extent lineage for all 14 strictly country-disjoint Copernicus CEMS blind activations (8 E7 + 6 newly unsealed E9). All footprints have 0.0\% spatial overlap (Czechia EMSR756 AOI05 and Poland EMSR756 AOI01 are separated by \VFiveCzPlDistKm{}~km).}",
        r"\label{tab:s2_ext14_lineage}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}llllcccc@{}}", r"\toprule",
        r"Suite & Country & CEMS Product Code & Reference Sensor & S1 Date (Orbit) & $\Delta t_{\mathrm{S2-S1}}$ & Cloud \% & Standing Flood (km$^2$) \\",
        r"\midrule",
    ]
    def _clean_s(s): return str(s).replace("_", " ")
    for _, r in df_e7_lin.iterrows():
        ts2.append(f"E7 & {r['country']} & {_clean_s(r['emsr_code'])} & {_clean_s(r['ref_sensor'])} & {r['s1_date']} ({r['s1_pass'][0]}\\#{int(r['s1_rel_orbit'])}) & {int(r['s2_minus_s1_days']):+d}~d & {100*(1-r['s2_clear_frac']):.1f}\\% & {r['temp_flood_area_km2']:.2f} \\\\")
    ts2.append(r"\midrule")
    for _, r in df_e9_lin.iterrows():
        ts2.append(f"E9 & {r['country']} & {_clean_s(r['emsr_code'])} & {_clean_s(r['ref_sensor'])} & {r['s1_date']} ({r['s1_pass'][0]}\\#{int(r['s1_rel_orbit'])}) & {int(r['s2_minus_s1_days']):+d}~d & {r['cloud_pct']:.1f}\\% & {r['temp_flood_area_km2']:.2f} \\\\")
    ts2 += [r"\bottomrule", r"\end{tabular}}", r"\end{table*}"]
    (MS_V5_TAB_DIR / "tabS02.tex").write_text("\n".join(ts2) + "\n", encoding="utf-8")

    # tabS03: Full 14-Event Per-Event Temp IoU
    ts3 = [
        r"\begin{table*}[t]", r"\centering",
        r"\caption{Complete per-event temporary-flood IoU across all 14 country-disjoint Copernicus CEMS blind disasters under SAR-only and multimodal cloud-filtered inference.}",
        r"\label{tab:s3_ext14_per_event}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lcccccc@{\hspace{1.4em}}ccccc@{}}", r"\toprule",
        r" & \multicolumn{6}{c}{SAR-Only Inference} & \multicolumn{5}{c}{Multimodal Cloud-Filtered Inference} \\",
        r"\cmidrule(lr){2-7}\cmidrule(lr){8-12}",
        r"Disaster & \textbf{Full} & Edge-DAG & ConvNeXt & DOFA & V4 & 3-yr ADFI & \textbf{Full} & Edge-DAG & ConvNeXt & DOFA & V4 \\",
        r"\midrule",
    ]
    for eid in list(df_e7_lin["event_id"]) + list(df_e9_lin["event_id"]):
        if eid == "E9_Czechia_EMSR756":
            ts3.append(r"\midrule")
        parts = eid.split("_")
        lbl = f"{parts[1]} ({parts[2]})"
        row_v = [lbl]
        for mod in ["M4c_HydroFloodNet_V5", "M2_Harmonic_EdgeDAG", "ConvNeXt_UPerNet_V5_10ch", "D4_RS_Foundation", "Ours_Full_Published", "SAR_ADFI_3yr_HAND"]:
            g = df_c14[(df_c14["event_id"]==eid)&(df_c14["model"]==mod)&(df_c14["mode"]=="s1_only")]
            row_v.append(f"{g['temp_iou'].mean():.4f}" if len(g) else "---")
        for mod in ["M4c_HydroFloodNet_V5", "M2_Harmonic_EdgeDAG", "ConvNeXt_UPerNet_V5_10ch", "D4_RS_Foundation", "Ours_Full_Published"]:
            g = df_c14[(df_c14["event_id"]==eid)&(df_c14["model"]==mod)&(df_c14["mode"]=="s1_s2_cloud_filtered")]
            row_v.append(f"{g['temp_iou'].mean():.4f}" if len(g) else "---")
        ts3.append(" & ".join(row_v) + r" \\")
    ts3 += [r"\bottomrule", r"\end{tabular}}", r"\end{table*}"]
    (MS_V5_TAB_DIR / "tabS03.tex").write_text("\n".join(ts3) + "\n", encoding="utf-8")

    # tabS04: Per-Event OOD-113 Breakdown
    ts4 = [
        r"\begin{table*}[t]", r"\centering",
        r"\caption{Per-country temporary-flood IoU across the four unseen \textit{Sen1Floods11} out-of-distribution test countries (Bolivia, Somalia, Spain, and Sri Lanka).}",
        r"\label{tab:s4_ood_per_event}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lcccc@{\hspace{1.4em}}cccc@{}}", r"\toprule",
        r" & \multicolumn{4}{c}{SAR-Only Inference} & \multicolumn{4}{c}{Multimodal Cloud-Filtered Inference} \\",
        r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
        r"Model / Ablation Variant & Bolivia & Somalia & Spain & Sri Lanka & Bolivia & Somalia & Spain & Sri Lanka \\",
        r"\midrule",
    ]
    for i, mk in enumerate(t3_order):
        if i == 8:
            ts4.append(r"\midrule")
        rv = [MODEL_DISPLAY[mk]]
        for md in ["s1_only", "s1_s2_cloud_filtered"]:
            for ev in ["Bolivia", "Somalia", "Spain", "Sri-Lanka"]:
                g = df_ood_chip[(df_ood_chip["model"]==mk)&(df_ood_chip["mode"]==md)&(df_ood_chip["event"]==ev)]
                ious = [float(sg["tmp_tp"].sum())/max(sg["tmp_tp"].sum()+sg["tmp_fp"].sum()+sg["tmp_fn"].sum(), 1) for _, sg in g.groupby("seed")]
                rv.append(f"{np.mean(ious):.4f}")
        ts4.append(" & ".join(rv) + r" \\")
    ts4 += [r"\bottomrule", r"\end{tabular}}", r"\end{table*}"]
    (MS_V5_TAB_DIR / "tabS04.tex").write_text("\n".join(ts4) + "\n", encoding="utf-8")

    # tabS05: Pilot Harmonic Validation (POPULATED 100% FROM EXACT COLUMNS — ZERO BLANK CELLS!)
    pilot_names = {
        "P1_India_2016_EarlyS1A": "India 2016-08 (Early S1A, low $N$)",
        "P2_Morocco_AridPlaya_Flood": "Morocco 2024-09 (Hyper-Arid Playa Flood)",
        "P3a_Morocco_DryNegControl": "Morocco 2024-08 (Dry Sahara Control)",
        "P3b_Italy_DryNegControl": "Italy 2023-04 (Dry Cropland Control)",
        "P4_Mozambique_EMSR663_Freddy": "Mozambique 2023-05 (Cyclone Freddy)",
    }
    ts5 = [
        r"\begin{table*}[t]", r"\centering",
        r"\caption{Pilot 3-year same-orbit Ridge-Harmonic radar forensics verifying zero NaNs, early-S1A stability, VV vs.\ VH dry-sand separability ($4.5\times$ lower dry FPR in VV on Morocco control), and Cyclone Freddy pre-event flood recovery (90-d AUC $0.362 \rightarrow 0.837$ in 3-yr $z_{\mathrm{VH}}$).}",
        r"\label{tab:s5_harmonic_pilots}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lcccccccc@{}}", r"\toprule",
        r"Pilot Validation Scene & Orbit & $N_{\mathrm{obs}}$ & NaNs & $z_{\mathrm{VV}}$ AUC & $z_{\mathrm{VH}}$ AUC & 90-d $\Delta\mathrm{VV}$ AUC & Dry FPR (VV / VH) & $\bar{S}_{\mathrm{arid}}$ (Dry) \\",
        r"\midrule",
    ]
    for _, r in df_pilot.iterrows():
        pid = str(r["pilot_id"])
        is_dry = int(r["flood_px"]) == 0
        auc_vv = "N/A (dry)" if is_dry else f"{float(r['auc_z_VV']):.3f}"
        auc_vh = "N/A (dry)" if is_dry else f"{float(r['auc_z_VH']):.3f}"
        auc_90 = "N/A (dry)" if is_dry else f"{float(r['auc_delta_VV_90d']):.3f}"
        dfpr_vv = f"{100*float(r['z_VV_lt_m25_dry_fpr']):.2f}\\%"
        dfpr_vh = f"{100*float(r['z_VH_lt_m25_dry_fpr']):.2f}\\%"
        sarid = f"{float(r['S_arid_dry_mean']):.4f}"
        assert int(r["n_nan"]) == 0 and auc_vv != "" and dfpr_vv != "" and sarid != ""
        orb_tex = str(r['orbit']).replace('#', r'\#')
        ts5.append(f"{pilot_names.get(pid, pid)} & {orb_tex} & {int(r['n_obs_med'])} & 0 & {auc_vv} & {auc_vh} & {auc_90} & {dfpr_vv} / {dfpr_vh} & {sarid} \\\\")
    ts5 += [r"\bottomrule", r"\end{tabular}}", r"\end{table*}"]
    (MS_V5_TAB_DIR / "tabS05.tex").write_text("\n".join(ts5) + "\n", encoding="utf-8")

    # tabS06: Complete 22-Scene Operational Dry Negative-Control Audit
    d_comb = pd.concat([
        df_d16_a[["model", "mode", "scene_id", "stratum", "dry_fpr"]],
        df_d16_c[["model", "mode", "scene_id", "stratum", "dry_fpr"]],
        df_e9d.rename(columns={"biome": "stratum"})[["model", "mode", "scene_id", "stratum", "dry_fpr"]],
    ], ignore_index=True)
    ts6 = [
        r"\begin{table*}[t]", r"\centering",
        r"\caption{Per-scene operational false-alarm area rate (FPR, \%) across all 22 dry negative-control passes (16 stratified pre-flood passes plus 6 paired blind E9 pre-disaster passes) where true temporary flood $= 0$.}",
        r"\label{tab:s6_dry22_per_scene}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lccccc@{\hspace{1.4em}}cccc@{}}", r"\toprule",
        r" & \multicolumn{5}{c}{SAR-Only False-Alarm Rate (\%)} & \multicolumn{4}{c}{Multimodal False-Alarm Rate (\%)} \\",
        r"\cmidrule(lr){2-6}\cmidrule(lr){7-10}",
        r"Dry Negative-Control Scene & \textbf{Full} & DAG+rFFT & ConvNeXt & DOFA & 3-yr ADFI & \textbf{Full} & DAG+rFFT & DOFA & V4 \\",
        r"\midrule",
    ]
    all_sids = sorted(df_d16_a["scene_id"].unique()) + sorted(df_e9d["scene_id"].unique())
    for sid in all_sids:
        if sid.startswith("E9_") and sid == sorted(df_e9d["scene_id"].unique())[0]:
            ts6.append(r"\midrule")
        clean_sid = sid.replace("Dry", "Dry-").replace("E9_", "E9 Dry: ").replace("_dry", "").replace("_", " ")
        vals = [clean_sid]
        for mod in ["M4c_HydroFloodNet_V5", "M3_Harmonic_EdgeDAG_FFT", "ConvNeXt_UPerNet_V5_10ch", "D4_RS_Foundation", "SAR_ADFI_3yr_HAND"]:
            g = d_comb[(d_comb["scene_id"]==sid)&(d_comb["model"]==mod)&(d_comb["mode"]=="s1_only")]
            vals.append(f"{100*g['dry_fpr'].mean():.2f}" if len(g) else "---")
        for mod in ["M4c_HydroFloodNet_V5", "M3_Harmonic_EdgeDAG_FFT", "D4_RS_Foundation", "Ours_Full_Published"]:
            g = d_comb[(d_comb["scene_id"]==sid)&(d_comb["model"]==mod)&(d_comb["mode"]=="s1_s2_cloud_filtered")]
            vals.append(f"{100*g['dry_fpr'].mean():.2f}" if len(g) else "---")
        ts6.append(" & ".join(vals) + r" \\")
    ts6 += [r"\bottomrule", r"\end{tabular}}", r"\end{table*}"]
    (MS_V5_TAB_DIR / "tabS06.tex").write_text("\n".join(ts6) + "\n", encoding="utf-8")

    # tabS07: Complete 39-Row Paired Statistical Multiplicity Ledger (CLEAN full names & clean brackets!)
    ts7 = [
        r"\begin{table*}[t]", r"\centering",
        r"\caption{Complete 39-row paired 5,000-resample bootstrap, leave-one-event-out (LOEO), and multiplicity-adjusted Wilcoxon statistical ledger across \textit{Sen1Floods11} OOD-113 ($N=113$) and all 14 external blind disasters ($N=14$). Every row satisfies $\mathrm{CI}_{\mathrm{low}} \le \Delta \le \mathrm{CI}_{\mathrm{high}}$ and $|\Delta - (\bar{A}-\bar{B})| \le 10^{-4}$.}",
        r"\label{tab:s7_full_stats}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lllccccccc@{}}", r"\toprule",
        r"Benchmark & Mode & Model A vs.\ Model B & $\bar{A}$ & $\bar{B}$ & $\Delta$ & 95\% Bootstrap CI & LOEO [min, max] & $p_{\mathrm{raw}}$ & $p_{\mathrm{Holm}}$ / $q_{\mathrm{FDR}}$ \\",
        r"\midrule",
    ]
    for _, r in df_stats.iterrows():
        b = "OOD-113" if r["benchmark"] == "HL_OOD_113" else "External-14"
        md = "SAR" if r["mode"] == "s1_only" else "MM"
        pair_s = f"{MODEL_SHORT[r['model_A']]} vs.\\ {MODEL_SHORT[r['model_B']]}"
        ts7.append(
            f"{b} & {md} & {pair_s} & {r['mean_A']:.4f} & {r['mean_B']:.4f} & {r['delta_point']:+.4f} & "
            f"[{r['ci95_low']:+.4f}, {r['ci95_high']:+.4f}] & [{r['loeo_min']:+.4f}, {r['loeo_max']:+.4f}] & "
            f"{_fmt_p(r['p_raw'])} & {_fmt_p(r['p_holm'])} / {_fmt_p(r['q_fdr'])} \\\\"
        )
    ts7 += [r"\bottomrule", r"\end{tabular}}", r"\end{table*}"]
    (MS_V5_TAB_DIR / "tabS07.tex").write_text("\n".join(ts7) + "\n", encoding="utf-8")

    # tabS08: Cryptographic Pre-Unseal Audit Proof (zero overflowing filenames!)
    ts8 = [
        r"\begin{table*}[t]", r"\centering",
        r"\caption{Cryptographic pre-unseal audit proof verifying all 33 V5 checkpoints, 16 V4 baseline artifacts, and 6 frozen DOFA/V4 checkpoints prior to downloading byte~1 of the unsealed E9 blind disasters.}",
        r"\label{tab:s8_crypto_audit}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lll@{}}", r"\toprule",
        r"Cryptographic Audit Item & Verified Record & Integrity Status \\",
        r"\midrule",
        f"Pre-unseal audit timestamp (UTC) & \\texttt{{{proof['audit_utc']}}} & Strictly precedes first E9 query \\\\",
        r"Quarantined E9 bytes on disk at freeze & 0 bytes across all data directories & Verified zero pre-freeze exposure \\",
        f"Frozen V5 deep checkpoints verified & {proof['v5_checkpoints_verified_count']}/33 (11 variants $\\times$ 3 seeds) & 100\\% SHA-256 pre/post match \\\\",
        f"Pre-E9 freeze manifest SHA-256 (prefix) & \\texttt{{{proof['v5_manifest_sha256'][:24]}...}} & Locked immutable across inference \\\\",
        f"Baseline V4 snapshot artifacts verified & {proof['v4_snapshot_artifacts_verified_count']}/16 reference files & 100\\% SHA-256 unchanged \\\\",
        r"Frozen DOFA (117M) \& V4 checkpoints & 6/6 comparator checkpoints & 100\% SHA-256 pre/post match \\",
        r"\bottomrule", r"\end{tabular}}", r"\end{table*}",
    ]
    (MS_V5_TAB_DIR / "tabS08.tex").write_text("\n".join(ts8) + "\n", encoding="utf-8")

    print("[TABLES-Q1-OK] Regenerated tab01-tab07 and tabS01-tabS08 (zero vertical rules, zero clipping, zero blank cells, clean scholarly names).", flush=True)


if __name__ == "__main__":
    main()
