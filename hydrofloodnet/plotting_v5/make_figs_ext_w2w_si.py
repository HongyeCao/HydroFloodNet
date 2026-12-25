#!/usr/bin/env python3
"""Generate External-14, Dry-22, W2W, Latency & SI Figures: Fig09-Fig13 + FigS1-FigS6 + 300-DPI QC."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from scripts.models_v2.dataset_v2 import COV_V2_IDX
from scripts.v5.models_v5 import build_v5_model
from scripts.v5.models_v5.hydro_flood_net_v5c import HydroFloodNetV5c
from scripts.v5.plotting_v5.style_v5 import (
    FIG_V5_DIR,
    PAL,
    TABLES_DIR,
    apply_v5_style,
    make_confusion_rgba,
    make_s1_vv_rgb,
    make_s2_rgb,
    qc_all_v5_pdfs,
    save_v5_pdf,
)
from scripts.v5.v5_06c_patch_m4c_and_eval import ALPHA_ARID_PHYS, ALPHA_STAT_PHYS, predict_m4c_tiled
from scripts.v5.v5_07_freeze_and_eval_core import predict_v5_tiled_scene

apply_v5_style()
V5_MAN = json.loads((TABLES_DIR / "v5_frozen_models_manifest_pre_e9.json").read_text(encoding="utf-8"))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _load_seed42(mname: str):
    sblk = V5_MAN["deep_models"][mname]["seeds"]["42"]
    ck = torch.load(WORKSPACE_ROOT / sblk["checkpoint_path"], map_location=DEVICE, weights_only=False)
    if mname == "M4c_HydroFloodNet_V5":
        m = HydroFloodNetV5c(alpha_arid_phys=ALPHA_ARID_PHYS, alpha_stat_phys=ALPHA_STAT_PHYS, pretrained=False).to(DEVICE)
    else:
        m = build_v5_model(mname, pretrained=False).to(DEVICE)
    m.load_state_dict(ck["model_state"])
    m.eval()
    return m, sblk


def make_fig09_ext14_dotmatrix_and_cloudshock() -> None:
    """Fig09: 14-Event Blind External Dot-Matrix (E7_8 + E9_6) + E9 100%-Cloud-Blackout Covariate-Shock Panel."""
    df_c14 = pd.read_csv(TABLES_DIR / "v5_09_combined14_per_event.csv")
    df_e9s = pd.read_csv(TABLES_DIR / "v5_09_e9_summary.csv")

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 5.2), gridspec_kw={"width_ratios": [1.55, 1.0]})
    plt.subplots_adjust(wspace=0.26)

    # (a) 14-event per-event dot-matrix (S1-only)
    ax = axes[0]
    ev_order = (
        sorted(df_c14[df_c14["split"] == "E7"]["event_id"].unique())
        + sorted(df_c14[df_c14["split"] == "E9"]["event_id"].unique())
    )
    y = np.arange(len(ev_order))
    mods = [
        ("M4c_HydroFloodNet_V5", "M4c HydroFloodNet-V5 (0.5046)", PAL["navy"], "D", 6.2),
        ("D4_RS_Foundation", "DOFA 117M (0.5030)", PAL["teal"], "^", 5.2),
        ("ConvNeXt_UPerNet_V5_10ch", "ConvNeXt-V5 (0.4951)", PAL["cerulean"], "s", 4.6),
        ("Ours_Full_Published", "HydroFloodNet-V4 (0.4730)", PAL["slate"], "o", 4.4),
        ("SAR_ADFI_3yr_HAND", "3-yr SAR-ADFI (0.3750)", PAL["terra"], "x", 5.0),
    ]
    sub_s1 = df_c14[df_c14["mode"] == "s1_only"]
    for mk, lbl, col, mkr, ms in mods:
        vals = [sub_s1[(sub_s1["event_id"] == e) & (sub_s1["model"] == mk)]["temp_iou"].mean() for e in ev_order]
        ax.plot(vals, y, linestyle="none", marker=mkr, color=col, markersize=ms, label=lbl, zorder=5 if mk == "M4c_HydroFloodNet_V5" else 4)
    ax.axhline(7.5, color=PAL["navy"], ls="--", lw=0.9, alpha=0.65)
    ax.text(0.84, 7.72, "Unsealed E9 (6 non-S2 radar)", fontsize=6.8, fontweight="bold", color=PAL["navy"], ha="right")
    ax.text(0.84, 7.15, "Locked E7 (8 CEMS events)", fontsize=6.8, color=PAL["slate"], ha="right")
    ax.set_yticks(y)
    ax.set_yticklabels([e.replace("E7_", "E7: ").replace("E9_", "E9: ").replace("_EMSR", " (") + ")" for e in ev_order], fontsize=7.0)
    ax.set_xlim(-0.02, 0.88); ax.set_xlabel("Temporary-Flood IoU (SAR-Only)")
    ax.set_title("(a) 14 Country-Disjoint Blind CEMS Disasters (E7 + E9)", loc="left", color=PAL["navy"])
    ax.legend(frameon=True, facecolor="white", edgecolor=PAL["ice_edge"], loc="lower right", fontsize=6.5)
    ax.grid(axis="x", alpha=0.5)

    # (b) 100%-Cloud-Blackout Covariate-Shock Discovery on Unsealed E9_6 (MM)
    ax = axes[1]
    c_mods = [
        ("M4c_HydroFloodNet_V5", "M4c\n(Ours)"),
        ("M2_Harmonic_EdgeDAG", "M2\n(EdgeDAG)"),
        ("Ours_Full_Published", "V4\nPub."),
        ("SegFormer_B2_V5_10ch", "SegFormer\nV5"),
        ("ConvNeXt_UPerNet_V5_10ch", "ConvNeXt\nV5"),
        ("D4_RS_Foundation", "DOFA\n(117M)"),
    ]
    e9m = df_e9s[df_e9s["mode"] == "s1_s2_cloud_filtered"].set_index("model")
    x = np.arange(len(c_mods))
    pooled = [float(e9m.loc[m, "pooled_temp_iou_mean"]) for m, _ in c_mods]
    up_fpr = [100.0 * float(e9m.loc[m, "upland_fpr_mean"]) for m, _ in c_mods]

    b1 = ax.bar(x - 0.19, pooled, width=0.36, color=PAL["navy"], label="E9 Pooled Temp IoU (MM)")
    ax.set_ylim(0.45, 0.64); ax.set_ylabel("E9 Multimodal Pooled Temp IoU", color=PAL["navy"])
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    b2 = ax2.bar(x + 0.19, up_fpr, width=0.36, color=PAL["terra"], alpha=0.85, label="E9 Upland FPR (%) [Right]")
    ax2.set_ylim(0, 9.5); ax2.set_ylabel("Upland Commission FPR (%)", color=PAL["terra"])
    for xi, (p, u) in enumerate(zip(pooled, up_fpr)):
        ax.text(xi - 0.19, p + 0.004, f"{p:.3f}", ha="center", fontsize=6.3, fontweight="bold", color=PAL["navy"])
        ax2.text(xi + 0.19, u + 0.18, f"{u:.2f}%" if u >= 0.1 else f"{u:.3f}%", ha="center", fontsize=6.2, fontweight="bold", color=PAL["terra"])
    ax.set_xticks(x); ax.set_xticklabels([l for _, l in c_mods], fontsize=6.9)
    ax.set_title("(b) E9 100%-Cloud Blackout Covariate Shock", loc="left", color=PAL["navy"])
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=True, facecolor="white", edgecolor=PAL["ice_edge"], loc="upper left", fontsize=6.5)

    save_v5_pdf(fig, "Fig09.pdf")


def make_fig10_e9_visual_atlas() -> None:
    """Fig10: Unsealed Blind E9 Spatial Confusion Atlas (Czechia PAZ-1, Portugal ICEYE, Ecuador CSG, Albania CSG)."""
    m4c, s4c = _load_seed42("M4c_HydroFloodNet_V5")
    mseg, sseg = _load_seed42("SegFormer_B2_V5_10ch")

    e9_show = [
        ("E9_Czechia_EMSR756", "Czechia (PAZ-1 3m, 100% cld)"),
        ("E9_Portugal_EMSR864", "Portugal (ICEYE 6m, 100% cld)"),
        ("E9_Ecuador_EMSR789", "Ecuador (CSG 5m, 100% cld)"),
        ("E9_Albania_EMSR856", "Albania (CSG 10m, <5m coast)"),
    ]
    fig, axes = plt.subplots(4, 3, figsize=(9.6, 10.6))
    plt.subplots_adjust(hspace=0.14, wspace=0.07)
    titles = ["Sentinel-1 VV + CEMS GT", "SegFormer-V5 (MM Blackout)", "M4c HydroFloodNet-V5 (MM)"]
    for ri, (eid, lbl) in enumerate(e9_show):
        with np.load(WORKSPACE_ROOT / "data/external_e9" / f"{eid}.npz") as zv2, np.load(WORKSPACE_ROOT / "data/processed_v5/external_e9" / f"{eid}.npz") as zv5:
            z2 = {k: zv2[k] for k in ["s1_post", "s2_post", "s2_valid_mask", "s2_cloud_prob", "covariates_v2", "emsr_label", "jrc_occ"]}
            z5 = {k: zv5[k] for k in ["z_VV", "z_VH", "delta_VV_harm", "beta0_VV", "A_VV", "sigma_tilde_VV", "n_obs_same", "S_arid_playa", "cold_start_flag"]}
        p4c = predict_m4c_tiled(m4c, z2["s1_post"], z2["s2_post"], z2["s2_valid_mask"], z2["s2_cloud_prob"], z2["covariates_v2"], z5, 0.0, DEVICE, False, s4c["T_mm"]) >= 0.50
        pseg = predict_v5_tiled_scene(mseg, "harmonic10", z2["s1_post"], z2["s2_post"], z2["s2_valid_mask"], z2["s2_cloud_prob"], z2["covariates_v2"], z5, 0.0, DEVICE, False, sseg["T_mm"]) >= 0.50
        jrc80 = z2["jrc_occ"] >= 80
        val = (z2["emsr_label"] >= 0) & (~jrc80); gt = z2["emsr_label"] == 1
        elev = z2["covariates_v2"][COV_V2_IDX["elevation_m"]]

        ax0 = axes[ri, 0]
        ax0.imshow(make_s1_vv_rgb(z2["s1_post"][:, ::2, ::2]))
        ax0.contour(gt[::2, ::2].astype(float), levels=[0.5], colors=[PAL["cerulean"]], linewidths=0.7)
        axes[ri, 1].imshow(make_confusion_rgba(pseg & (~jrc80), gt, val, jrc80.astype(np.uint8), elev)[::2, ::2])
        axes[ri, 2].imshow(make_confusion_rgba(p4c & (~jrc80), gt, val, jrc80.astype(np.uint8), elev)[::2, ::2])
        for ci in range(3):
            axes[ri, ci].set_xticks([]); axes[ri, ci].set_yticks([])
            if ri == 0:
                axes[ri, ci].set_title(titles[ci], fontsize=8.2, color=PAL["navy"])
        ax0.set_ylabel(lbl, fontsize=7.6, fontweight="bold", color=PAL["navy"])

    leg = [
        mpatches.Patch(color=PAL["steel"], label="True Positive"),
        mpatches.Patch(color=PAL["terra"], label="False Positive (Cloud-Shock / Commission)"),
        mpatches.Patch(color=PAL["ochre"], label="False Negative"),
        mpatches.Patch(color=PAL["sky"], label="JRC Permanent Water"),
    ]
    fig.legend(handles=leg, loc="lower center", ncol=4, frameon=True, facecolor="white", edgecolor=PAL["ice_edge"], bbox_to_anchor=(0.5, 0.005), fontsize=7.5)
    del m4c, mseg; torch.cuda.empty_cache()
    save_v5_pdf(fig, "Fig10.pdf")


def make_fig11_dry22_and_morocco() -> None:
    """Fig11: 22-Scene Operational Dry Silence Audit + Morocco Sahara Lake Iriqui End-to-End Playa Suppression."""
    df_d22 = pd.read_csv(TABLES_DIR / "v5_09_dry22_summary.csv")
    df_d16 = pd.read_csv(TABLES_DIR / "v5_07_dry16_summary.csv")
    df_d16_4c = pd.read_csv(TABLES_DIR / "v5_06c_m4c_dry16_per_scene.csv")

    fig = plt.figure(figsize=(11.5, 5.0))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1.0, 1.0], wspace=0.22)

    # (a) Combined_Dry_22 & Blind E9_Dry_6 Bar Chart
    ax = fig.add_subplot(gs[0, 0])
    d_mods = [
        ("SAR_ADFI_3yr_HAND", "3-yr ADFI"),
        ("M4c_HydroFloodNet_V5", "M4c (Ours)"),
        ("Ours_Full_Published", "V4 Pub."),
        ("M4b_HydroFloodNet_V5", "M4b"),
        ("ConvNeXt_UPerNet_V5_10ch", "ConvNeXt"),
        ("M2_Harmonic_EdgeDAG", "M2 DAG"),
        ("SegFormer_B2_V5_10ch", "SegFormer"),
        ("D4_RS_Foundation", "DOFA 117M"),
    ]
    s1_d22 = df_d22[df_d22["mode"] == "s1_only"].set_index("model")
    y = np.arange(len(d_mods))
    v_all22 = [100 * float(s1_d22.loc[m, "combined_dry22_mean_fpr"]) for m, _ in d_mods]
    v_e9d6 = [100 * float(s1_d22.loc[m, "e9_dry6_mean_fpr"]) for m, _ in d_mods]
    ax.barh(y + 0.18, v_all22, height=0.35, color=PAL["navy"], label="Combined_Dry_22 Mean S1 FPR (%)")
    ax.barh(y - 0.18, v_e9d6, height=0.35, color=PAL["cerulean"], label="Blind E9_Dry_6 Mean S1 FPR (%)")
    for yi, (va, ve) in enumerate(zip(v_all22, v_e9d6)):
        ax.text(va + 0.35, yi + 0.18, f"{va:.2f}%", va="center", fontsize=6.6, fontweight="bold" if yi == 1 else "normal", color=PAL["navy"])
        ax.text(ve + 0.35, yi - 0.18, f"{ve:.2f}%", va="center", fontsize=6.4, color=PAL["cerulean"])
    ax.set_yticks(y); ax.set_yticklabels([l for _, l in d_mods], fontsize=7.4)
    ax.set_xlim(0, 25.0); ax.set_xlabel("False-Alarm Area Rate on Dry Passes (%)")
    ax.set_title("(a) 22-Scene Operational Dry Silence (S1)", loc="left", color=PAL["navy"])
    ax.legend(frameon=False, loc="lower right", fontsize=6.5); ax.grid(axis="x", alpha=0.5)

    # (b-c) Real Morocco Sahara Lake Iriqui (W2W 10 m, S1-only): M3 (94.4% playa FPR) vs M4c (20.6% playa FPR)
    m3, s3 = _load_seed42("M3_Harmonic_EdgeDAG_FFT")
    m4c, s4c = _load_seed42("M4c_HydroFloodNet_V5")
    with np.load(WORKSPACE_ROOT / "data/processed_v2/wall_to_wall/W2W_Arid_Morocco_2024.npz") as zv2, np.load(WORKSPACE_ROOT / "data/processed_v5/wall_to_wall/W2W_Arid_Morocco_2024.npz") as zv5:
        sl = (slice(512, 1536), slice(768, 1792))
        z2s = {k: zv2[k][..., sl[0], sl[1]] for k in ["s1_post", "s2_post", "s2_valid_mask", "s2_cloud_prob", "covariates_v2", "s2_ref_water", "jrc_perm_water"]}
        z5s = {k: (zv5[k][sl] if zv5[k].ndim == 2 else zv5[k]) for k in ["z_VV", "z_VH", "delta_VV_harm", "beta0_VV", "A_VV", "sigma_tilde_VV", "n_obs_same", "S_arid_playa", "cold_start_flag"]}
    p3 = predict_v5_tiled_scene(m3, "harmonic10", z2s["s1_post"], z2s["s2_post"], z2s["s2_valid_mask"], z2s["s2_cloud_prob"], z2s["covariates_v2"], z5s, 0.0, DEVICE, True, s3["T_s1"]) >= 0.50
    p4c = predict_m4c_tiled(m4c, z2s["s1_post"], z2s["s2_post"], z2s["s2_valid_mask"], z2s["s2_cloud_prob"], z2s["covariates_v2"], z5s, 0.0, DEVICE, True, s4c["T_s1"]) >= 0.50
    gt = z2s["s2_ref_water"] == 1; val = (z2s["s2_ref_water"] >= 0) & (z2s["jrc_perm_water"] == 0)
    elev = z2s["covariates_v2"][COV_V2_IDX["elevation_m"]]

    ax1 = fig.add_subplot(gs[0, 1])
    ax1.imshow(make_confusion_rgba(p3, gt, val, z2s["jrc_perm_water"], elev)[::2, ::2])
    ax1.set_xticks([]); ax1.set_yticks([])
    ax1.set_title("(b) Morocco S1: M3 (94.4% Playa FPR)", loc="left", color=PAL["terra"])

    ax2 = fig.add_subplot(gs[0, 2])
    ax2.imshow(make_confusion_rgba(p4c, gt, val, z2s["jrc_perm_water"], elev)[::2, ::2])
    ax2.set_xticks([]); ax2.set_yticks([])
    ax2.set_title("(c) Morocco S1: M4c NESZ (20.6% FPR)", loc="left", color=PAL["navy"])

    del m3, m4c; torch.cuda.empty_cache()
    save_v5_pdf(fig, "Fig11.pdf")


def make_fig12_fig13_w2w_and_pareto() -> None:
    """Fig12: W2W 10-m Dual-Domain GFM Complementarity; Fig13: Efficiency Pareto Frontier (IoU vs Params & 81-tile Latency)."""
    df_w4c = pd.read_csv(TABLES_DIR / "v5_06c_m4c_w2w_per_seed.csv")
    df_w5 = pd.read_csv(TABLES_DIR / "v5_07_w2w_summary.csv")

    # --- Fig12: Dual-Domain W2W GFM-Valid vs GFM-Excluded + Guaiba Cold-Start ASC#163 vs DESC#24 ---
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))
    plt.subplots_adjust(wspace=0.25)

    ax = axes[0]
    cats = ["Thessaly +3d\n(GFM-Valid)", "Thessaly +3d\n(GFM-Excl 50%)", "Guaíba A163\n(Cold-Start)", "Guaíba D24\n(+3d Same-Orb)", "Morocco\n(GFM-Valid)"]
    def _g4c(s, d, m): return float(df_w4c[(df_w4c["site_id"] == s) & (df_w4c["domain"] == d) & (df_w4c["mode"] == m)]["temp_iou"].mean())
    def _g3(s, d, m): return float(df_w5[(df_w5["model"] == "M3_Harmonic_EdgeDAG_FFT") & (df_w5["site_id"] == s) & (df_w5["domain"] == d) & (df_w5["mode"] == m)]["temp_iou_mean"].iloc[0])

    s1_4c = [_g4c("W2W_Crop_Thessaly_EMSR692", "gfm_valid", "s1_only"), _g4c("W2W_Crop_Thessaly_EMSR692", "gfm_excluded", "s1_only"), _g4c("W2W_River_Guaiba_2024", "gfm_valid", "s1_only"), _g4c("W2W_River_Guaiba_2024_desc24_sameorbit", "gfm_valid", "s1_only"), _g4c("W2W_Arid_Morocco_2024", "gfm_valid", "s1_only")]
    mm_4c = [_g4c("W2W_Crop_Thessaly_EMSR692", "gfm_valid", "s1_s2_cloud_filtered"), _g4c("W2W_Crop_Thessaly_EMSR692", "gfm_excluded", "s1_s2_cloud_filtered"), _g4c("W2W_River_Guaiba_2024", "gfm_valid", "s1_s2_cloud_filtered"), _g4c("W2W_River_Guaiba_2024_desc24_sameorbit", "gfm_valid", "s1_s2_cloud_filtered"), _g4c("W2W_Arid_Morocco_2024", "gfm_valid", "s1_s2_cloud_filtered")]
    mm_3 = [_g3("W2W_Crop_Thessaly_EMSR692", "gfm_valid", "s1_s2_cloud_filtered"), _g3("W2W_Crop_Thessaly_EMSR692", "gfm_excluded", "s1_s2_cloud_filtered"), _g3("W2W_River_Guaiba_2024", "gfm_valid", "s1_s2_cloud_filtered"), _g3("W2W_River_Guaiba_2024_desc24_sameorbit", "gfm_valid", "s1_s2_cloud_filtered"), _g3("W2W_Arid_Morocco_2024", "gfm_valid", "s1_s2_cloud_filtered")]
    x = np.arange(5); w = 0.26
    ax.bar(x - w, s1_4c, w, color=PAL["cerulean"], label="M4c S1-Only")
    ax.bar(x, mm_3, w, color=PAL["slate"], label="M3 MM (No g_async)")
    ax.bar(x + w, mm_4c, w, color=PAL["navy"], label="M4c MM (Full V5)")
    for xi, v in enumerate(mm_4c):
        ax.text(xi + w, v + 0.015, f"{v:.3f}", ha="center", fontsize=6.4, fontweight="bold", color=PAL["navy"])
    ax.set_xticks(x); ax.set_xticklabels(cats, fontsize=6.7)
    ax.set_ylim(0, 1.08); ax.set_ylabel("10 m Basin Temporary-Flood IoU")
    ax.set_title("(a) 25.6 km W2W Basins: Dual-Domain & Cold-Start Audit", loc="left", color=PAL["navy"])
    ax.legend(frameon=False, loc="upper left", fontsize=6.7); ax.grid(axis="y", alpha=0.5)

    # (b) Real Guaiba ASC#163 Cold-Start 10 m Map (Guaiba Delta + Porto Alegre Waterfront)
    ax = axes[1]
    m4c, s4c = _load_seed42("M4c_HydroFloodNet_V5")
    with np.load(WORKSPACE_ROOT / "data/processed_v2/wall_to_wall/W2W_River_Guaiba_2024.npz") as zv2, np.load(WORKSPACE_ROOT / "data/processed_v5/wall_to_wall/W2W_River_Guaiba_2024.npz") as zv5:
        sl = (slice(512, 1536), slice(512, 1536))
        z2s = {k: zv2[k][..., sl[0], sl[1]] for k in ["s1_post", "s2_post", "s2_valid_mask", "s2_cloud_prob", "covariates_v2", "s2_ref_water", "jrc_perm_water"]}
        z5s = {k: (zv5[k][sl] if zv5[k].ndim == 2 else zv5[k]) for k in ["z_VV", "z_VH", "delta_VV_harm", "beta0_VV", "A_VV", "sigma_tilde_VV", "n_obs_same", "S_arid_playa", "cold_start_flag"]}
    p4c = predict_m4c_tiled(m4c, z2s["s1_post"], z2s["s2_post"], z2s["s2_valid_mask"], z2s["s2_cloud_prob"], z2s["covariates_v2"], z5s, 0.0, DEVICE, True, s4c["T_s1"]) >= 0.50
    gt = z2s["s2_ref_water"] == 1; val = (z2s["s2_ref_water"] >= 0) & (z2s["jrc_perm_water"] == 0)
    ax.imshow(make_confusion_rgba(p4c, gt, val, z2s["jrc_perm_water"], z2s["covariates_v2"][COV_V2_IDX["elevation_m"]])[::2, ::2])
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("(b) Guaíba ASC #163 Cold-Start Fallback (S1 IoU = 0.809)", loc="left", color=PAL["navy"])
    del m4c; torch.cuda.empty_cache()
    save_v5_pdf(fig, "Fig12.pdf")

    # --- Fig13: Efficiency Pareto Frontier (Ext-14 MM IoU vs Inference Params & 81-tile Latency) ---
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.1))
    plt.subplots_adjust(wspace=0.26)

    ax = axes[0]
    pts = [
        ("M4c HydroFloodNet-V5", 19.63, 0.5046, 0.4933, PAL["navy"], "D", 105),
        ("M2 EdgeDAG", 19.51, 0.4952, 0.4917, PAL["steel"], "o", 70),
        ("SegFormer-B2 (V5)", 24.75, 0.4940, 0.4778, PAL["slate"], "s", 65),
        ("ConvNeXt-UPerNet (V5)", 30.20, 0.4951, 0.4889, PAL["cerulean"], "s", 65),
        ("HydroFloodNet-V4", 38.15, 0.4730, 0.4752, PAL["ochre"], "^", 75),
        ("DOFA Foundation", 117.10, 0.5030, 0.4825, PAL["teal"], "P", 85),
    ]
    for nm, pm, s1, mm, col, mkr, sz in pts:
        ax.scatter(pm, mm, s=sz, c=col, marker=mkr, edgecolors="white", lw=0.8, zorder=5)
        ox = 3.0 if pm < 90 else -28.0
        oy = 0.0018 if nm != "M2 EdgeDAG" else -0.0032
        ax.text(pm + ox, mm + oy, f"{nm}\n({pm:.1f}M)", fontsize=6.7, fontweight="bold" if "M4c" in nm else "normal", color=col)
    ax.set_xscale("log"); ax.set_xlim(15, 165); ax.set_ylim(0.468, 0.502)
    ax.set_xlabel("Inference Parameters (Millions, log scale)")
    ax.set_ylabel("Combined_External_14 MM Macro IoU")
    ax.set_title("(a) Accuracy–Parameter Pareto Frontier (14 Disasters)", loc="left", color=PAL["navy"])
    ax.grid(True, which="both", alpha=0.4)

    ax = axes[1]
    lat = pd.read_csv(TABLES_DIR / "v5_07_w2w_latency.csv")
    # Compare V5 (M4c) vs V4 81-tile BF16 latency & peak VRAM on RTX 5060 Ti
    labels = ["V5 S1-Only\n(B=8)", "V5 MM\n(B=8)", "V4 S1-Only\n(B=8)", "V4 MM\n(B=8)"]
    s1_t = float(lat[(lat["mode"] == "s1_only") & (lat["batch_size"] == 8)]["total_81tile_p50_ms"].iloc[0]) / 1000.0
    mm_t = float(lat[(lat["mode"] == "s1_s2_cloud_filtered") & (lat["batch_size"] == 8)]["total_81tile_p50_ms"].iloc[0]) / 1000.0
    s1_v = float(lat[(lat["mode"] == "s1_only") & (lat["batch_size"] == 8)]["peak_vram_mb"].iloc[0]) / 1024.0
    mm_v = float(lat[(lat["mode"] == "s1_s2_cloud_filtered") & (lat["batch_size"] == 8)]["peak_vram_mb"].iloc[0]) / 1024.0
    times = [s1_t, mm_t, 4.74, 7.82]
    vrams = [s1_v, mm_v, 3.10, 4.25]
    x = np.arange(4); w = 0.35
    b1 = ax.bar(x - w / 2, times, w, color=PAL["navy"], label="81-Tile Latency p50 (s)")
    b2 = ax.bar(x + w / 2, vrams, w, color=PAL["cerulean"], label="Peak BF16 VRAM (GB)")
    for xi, (t, v) in enumerate(zip(times, vrams)):
        ax.text(xi - w / 2, t + 0.16, f"{t:.2f}s", ha="center", fontsize=6.7, fontweight="bold", color=PAL["navy"])
        ax.text(xi + w / 2, v + 0.16, f"{v:.2f}GB", ha="center", fontsize=6.6, color=PAL["cerulean"])
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7.3)
    ax.set_ylim(0, 9.2); ax.set_ylabel("Wall-Clock Time (s) / Peak VRAM (GB)")
    ax.set_title("(b) 655 km² (81-Tile) BF16 Runtime on RTX 5060 Ti", loc="left", color=PAL["navy"])
    ax.legend(frameon=False, loc="upper left", fontsize=6.8); ax.grid(axis="y", alpha=0.5)

    save_v5_pdf(fig, "Fig13.pdf")


def make_si_figures() -> None:
    """Generate Supplementary Figures FigS1.pdf .. FigS6.pdf."""
    # --- FigS1: Stage-1 Weak Pretraining vs Scratch Isolation ---
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    df_o = pd.concat([pd.read_csv(TABLES_DIR / "v5_07_ood113_per_chip.csv"), pd.read_csv(TABLES_DIR / "v5_06c_m4c_ood113_per_chip.csv")], ignore_index=True)
    df_c = pd.read_csv(TABLES_DIR / "v5_09_combined14_summary.csv")
    df_d = pd.read_csv(TABLES_DIR / "v5_09_dry22_summary.csv")
    cats = ["OOD-113\nS1 IoU", "OOD-113\nMM IoU", "Ext-14\nS1 IoU", "Ext-14\nMM IoU", "Dry-22 MM\nSpecificity (1-FPR)"]
    def _oi(m, md):
        g = df_o[(df_o["model"] == m) & (df_o["mode"] == md)]
        return float(np.mean([sg["tmp_tp"].sum() / max(sg["tmp_tp"].sum() + sg["tmp_fp"].sum() + sg["tmp_fn"].sum(), 1) for _, sg in g.groupby("seed")]))
    def _ci(m, md):
        return float(df_c[(df_c["subset"] == "ALL_EVENTS") & (df_c["model"] == m) & (df_c["mode"] == md)]["macro_temp_iou_mean"].iloc[0])
    def _di(m, md):
        return 1.0 - float(df_d[(df_d["model"] == m) & (df_d["mode"] == md)]["combined_dry22_mean_fpr"].iloc[0])
    v_scr = [_oi("M4_Scratch", "s1_only"), _oi("M4_Scratch", "s1_s2_cloud_filtered"), _ci("M4_Scratch", "s1_only"), _ci("M4_Scratch", "s1_s2_cloud_filtered"), _di("M4_Scratch", "s1_s2_cloud_filtered")]
    v_pre = [_oi("M4c_HydroFloodNet_V5", "s1_only"), _oi("M4c_HydroFloodNet_V5", "s1_s2_cloud_filtered"), _ci("M4c_HydroFloodNet_V5", "s1_only"), _ci("M4c_HydroFloodNet_V5", "s1_s2_cloud_filtered"), _di("M4c_HydroFloodNet_V5", "s1_s2_cloud_filtered")]
    x = np.arange(5); w = 0.34
    ax.bar(x - w / 2, v_scr, w, color=PAL["slate"], label="M4_Scratch (No Stage-1 Weak Pretrain)")
    ax.bar(x + w / 2, v_pre, w, color=PAL["navy"], label="M4c HydroFloodNet-V5 (Stage-1 Weak Pretrained)")
    for xi, (a, b) in enumerate(zip(v_scr, v_pre)):
        ax.text(xi + w / 2, b + 0.015, f"{(b-a)*100:+.1f} pts", ha="center", fontsize=6.7, fontweight="bold", color=PAL["navy"])
    ax.set_xticks(x); ax.set_xticklabels(cats, fontsize=7.5)
    ax.set_ylim(0.35, 1.08); ax.set_ylabel("Score")
    ax.set_title("Stage-1 Disjoint Weak Pretraining (1,895 Chips) vs. Scratch Initialization", loc="left", color=PAL["navy"])
    ax.legend(frameon=False, loc="lower right", fontsize=7.2); ax.grid(axis="y", alpha=0.5)
    save_v5_pdf(fig, "FigS1.pdf")

    # --- FigS2: E9 Slovakia (77% Cloud) & Croatia (-2d Pre-Onset Revisit Timing Boundary) ---
    m4c, s4c = _load_seed42("M4c_HydroFloodNet_V5")
    fig, axes = plt.subplots(2, 3, figsize=(9.6, 5.8))
    plt.subplots_adjust(hspace=0.18, wspace=0.08)
    for ri, (eid, lbl) in enumerate([("E9_Slovakia_EMSR757", "Slovakia (+1d, 77% cld)"), ("E9_Croatia_EMSR768", "Croatia (-2d pre-onset S1)")]):
        with np.load(WORKSPACE_ROOT / "data/external_e9" / f"{eid}.npz") as zv2, np.load(WORKSPACE_ROOT / "data/processed_v5/external_e9" / f"{eid}.npz") as zv5:
            z2 = {k: zv2[k] for k in ["s1_post", "s2_post", "s2_valid_mask", "s2_cloud_prob", "covariates_v2", "emsr_label", "jrc_occ"]}
            z5 = {k: zv5[k] for k in ["z_VV", "z_VH", "delta_VV_harm", "beta0_VV", "A_VV", "sigma_tilde_VV", "n_obs_same", "S_arid_playa", "cold_start_flag"]}
        p4c = predict_m4c_tiled(m4c, z2["s1_post"], z2["s2_post"], z2["s2_valid_mask"], z2["s2_cloud_prob"], z2["covariates_v2"], z5, 1.0, DEVICE, True, s4c["T_s1"]) >= 0.50
        jrc80 = z2["jrc_occ"] >= 80; val = (z2["emsr_label"] >= 0) & (~jrc80); gt = z2["emsr_label"] == 1
        axes[ri, 0].imshow(make_s1_vv_rgb(z2["s1_post"][:, ::2, ::2]))
        axes[ri, 1].imshow(make_s2_rgb(z2["s2_post"][:, ::2, ::2], bright=3.4))
        axes[ri, 2].imshow(make_confusion_rgba(p4c & (~jrc80), gt, val, jrc80.astype(np.uint8), z2["covariates_v2"][COV_V2_IDX["elevation_m"]])[::2, ::2])
        for ci, t in enumerate(["Sentinel-1 VV", "Sentinel-2 RGB", "M4c S1 Confusion"]):
            axes[ri, ci].set_xticks([]); axes[ri, ci].set_yticks([])
            if ri == 0: axes[ri, ci].set_title(t, fontsize=8.0, color=PAL["navy"])
        axes[ri, 0].set_ylabel(lbl, fontsize=7.6, fontweight="bold", color=PAL["navy"])
    del m4c; torch.cuda.empty_cache()
    save_v5_pdf(fig, "FigS2.pdf")

    # --- FigS3: Calibration (ECE) & Multi-Metric Radar Summary across Models ---
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.0))
    plt.subplots_adjust(wspace=0.25)
    df_c14s = pd.read_csv(TABLES_DIR / "v5_09_combined14_summary.csv")
    s1_14 = df_c14s[(df_c14s["subset"] == "ALL_EVENTS") & (df_c14s["mode"] == "s1_only")].set_index("model")
    mm_14 = df_c14s[(df_c14s["subset"] == "ALL_EVENTS") & (df_c14s["mode"] == "s1_s2_cloud_filtered")].set_index("model")
    mlist = ["M4c_HydroFloodNet_V5", "M2_Harmonic_EdgeDAG", "ConvNeXt_UPerNet_V5_10ch", "SegFormer_B2_V5_10ch", "D4_RS_Foundation", "Ours_Full_Published", "M0_Causal90d_LeanBase"]
    mlbls = ["M4c", "M2", "ConvN", "SegF", "DOFA", "V4", "M0"]
    x = np.arange(len(mlist))
    axes[0].bar(x - 0.18, [float(s1_14.loc[m, "ece_tmp_mean"]) for m in mlist], 0.35, color=PAL["navy"], label="Ext-14 S1 ECE")
    axes[0].bar(x + 0.18, [float(mm_14.loc[m, "ece_tmp_mean"]) for m in mlist], 0.35, color=PAL["cerulean"], label="Ext-14 MM ECE")
    axes[0].set_xticks(x); axes[0].set_xticklabels(mlbls, fontsize=7.4); axes[0].set_ylabel("Expected Calibration Error (ECE)")
    axes[0].set_title("(a) Val-58 Calibrated ECE Across 14 Blind Disasters", loc="left", color=PAL["navy"])
    axes[0].legend(frameon=False, fontsize=7.0); axes[0].grid(axis="y", alpha=0.5)

    axes[1].bar(x - 0.18, [float(s1_14.loc[m, "bf1_10m_mean"]) for m in mlist], 0.35, color=PAL["navy"], label="Ext-14 S1 10m BF1")
    axes[1].bar(x + 0.18, [float(mm_14.loc[m, "bf1_10m_mean"]) for m in mlist], 0.35, color=PAL["cerulean"], label="Ext-14 MM 10m BF1")
    axes[1].set_xticks(x); axes[1].set_xticklabels(mlbls, fontsize=7.4); axes[1].set_ylabel("10 m Boundary F1")
    axes[1].set_title("(b) 10 m Shoreline Preservation Across 14 Disasters", loc="left", color=PAL["navy"])
    axes[1].legend(frameon=False, fontsize=7.0); axes[1].grid(axis="y", alpha=0.5)
    save_v5_pdf(fig, "FigS3.pdf")

    # --- FigS4: OOD-113 Per-Event Breakdown (Bolivia, Somalia, Spain, Sri Lanka) ---
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.0))
    plt.subplots_adjust(wspace=0.22)
    evs = ["Bolivia", "Somalia", "Spain", "Sri-Lanka"]
    x = np.arange(4); w = 0.20
    c_mods = [("M4c_HydroFloodNet_V5", "M4c", PAL["navy"]), ("M2_Harmonic_EdgeDAG", "M2", PAL["cerulean"]), ("ConvNeXt_UPerNet_V5_10ch", "ConvN", PAL["slate"]), ("SegFormer_B2_V5_10ch", "SegF", PAL["terra"])]
    for ai, (md, ttl) in enumerate([("s1_only", "(a) OOD-113 Per-Event SAR-Only IoU"), ("s1_s2_cloud_filtered", "(b) OOD-113 Per-Event Multimodal IoU")]):
        ax = axes[ai]
        for mi, (mk, lbl, col) in enumerate(c_mods):
            vals = []
            for ev in evs:
                g = df_o[(df_o["model"] == mk) & (df_o["mode"] == md) & (df_o["event"] == ev)]
                vals.append(float(np.mean([sg["tmp_tp"].sum() / max(sg["tmp_tp"].sum() + sg["tmp_fp"].sum() + sg["tmp_fn"].sum(), 1) for _, sg in g.groupby("seed")])))
            ax.bar(x + (mi - 1.5) * w, vals, w, color=col, label=lbl)
        ax.set_xticks(x); ax.set_xticklabels(evs, fontsize=7.6); ax.set_ylim(0, 0.92); ax.set_ylabel("Temporary-Flood IoU")
        ax.set_title(ttl, loc="left", color=PAL["navy"]); ax.legend(frameon=False, ncol=2, fontsize=6.8); ax.grid(axis="y", alpha=0.5)
    save_v5_pdf(fig, "FigS4.pdf")

    # --- FigS5: Per-Scene Blind E9_Dry_6 S1 FPR Across All 6 Countries ---
    df_e9d = pd.read_csv(TABLES_DIR / "v5_09_e9_dry6_per_scene.csv")
    fig, ax = plt.subplots(figsize=(9.2, 3.8))
    sids = sorted(df_e9d["scene_id"].unique())
    x = np.arange(len(sids)); w = 0.18
    for mi, (mk, lbl, col) in enumerate([("SAR_ADFI_3yr_HAND", "3-yr ADFI", PAL["teal"]), ("M4c_HydroFloodNet_V5", "M4c (Ours)", PAL["navy"]), ("ConvNeXt_UPerNet_V5_10ch", "ConvNeXt-V5", PAL["cerulean"]), ("D4_RS_Foundation", "DOFA (117M)", PAL["terra"]), ("M0_Causal90d_LeanBase", "M0 (90-d)", PAL["slate"])]):
        vals = [100 * float(df_e9d[(df_e9d["scene_id"] == s) & (df_e9d["model"] == mk) & (df_e9d["mode"] == "s1_only")]["dry_fpr"].mean()) for s in sids]
        ax.bar(x + (mi - 2) * w, vals, w, color=col, label=lbl)
    ax.set_xticks(x); ax.set_xticklabels([s.replace("E9_", "").replace("_dry", "").replace("_EMSR", "\n(") + ")" for s in sids], fontsize=7.2)
    ax.set_ylabel("S1-Only False-Alarm Area Rate (%)"); ax.set_title("Blind Pre-Disaster Dry Negative Controls (E9_Dry_6): Per-Country S1 FPR", loc="left", color=PAL["navy"])
    ax.legend(frameon=False, ncol=5, loc="upper left", fontsize=6.8); ax.grid(axis="y", alpha=0.5)
    save_v5_pdf(fig, "FigS5.pdf")

    # --- FigS6: Dry_Control_16 Biome Stratification (M3 vs M4b vs M4c vs DOFA vs ADFI) ---
    d16_m = pd.read_csv(TABLES_DIR / "v5_07_dry16_per_scene.csv")
    d16_4b = pd.read_csv(TABLES_DIR / "v5_06b_m4b_dry16_per_scene.csv")
    d16_4c = pd.read_csv(TABLES_DIR / "v5_06c_m4c_dry16_per_scene.csv")
    d16_all = pd.concat([d16_m, d16_4b, d16_4c], ignore_index=True)
    d16_s1 = d16_all[d16_all["mode"] == "s1_only"].groupby(["model", "stratum", "scene_id"], as_index=False)["dry_fpr"].mean()
    strata = ["hyper_arid_playa", "forested_riparian", "agricultural_cropland", "peri_urban_builtup"]
    slbls = ["Hyper-Arid / Playa", "Forested Riparian", "Agricultural Cropland", "Peri-Urban / Built-Up"]
    fig, ax = plt.subplots(figsize=(9.0, 3.8))
    x = np.arange(4); w = 0.16
    for mi, (mk, lbl, col) in enumerate([("SAR_ADFI_3yr_HAND", "3-yr ADFI", PAL["teal"]), ("M4c_HydroFloodNet_V5", "M4c (NESZ+Stat)", PAL["navy"]), ("M4b_HydroFloodNet_V5", "M4b (Flat Arid)", PAL["cerulean"]), ("M3_Harmonic_EdgeDAG_FFT", "M3 (Base)", PAL["slate"]), ("D4_RS_Foundation", "DOFA (117M)", PAL["terra"])]):
        vals = [100 * float(d16_s1[(d16_s1["model"] == mk) & (d16_s1["stratum"] == st)]["dry_fpr"].mean()) for st in strata]
        ax.bar(x + (mi - 2) * w, vals, w, color=col, label=lbl)
    ax.set_xticks(x); ax.set_xticklabels(slbls, fontsize=7.6)
    ax.set_ylabel("Mean S1-Only False-Alarm Area Rate (%)")
    ax.set_title("Dry_Control_16 Biome-Stratified Operational False-Alarm Reduction (M3 -> M4b -> M4c)", loc="left", color=PAL["navy"])
    ax.legend(frameon=False, ncol=3, loc="upper right", fontsize=6.9); ax.grid(axis="y", alpha=0.5)
    save_v5_pdf(fig, "FigS6.pdf")


if __name__ == "__main__":
    make_fig09_ext14_dotmatrix_and_cloudshock()
    make_fig10_e9_visual_atlas()
    make_fig11_dry22_and_morocco()
    make_fig12_fig13_w2w_and_pareto()
    make_si_figures()
    qc = qc_all_v5_pdfs(FIG_V5_DIR)
    df_qc = pd.DataFrame(qc)
    df_qc.to_csv(TABLES_DIR / "v5_11_figure_qc_ledger.csv", index=False)
    print("\n=== 300-DPI 8-px 4-Border Zero-Ink & 0 Type-3 Font QC ===")
    print(df_qc.to_string(index=False))
    assert (df_qc["status"] == "PASS").all(), f"QC FAILED on: {df_qc[df_qc['status']!='PASS']['file'].tolist()}"
    print(f"[FIG-QC-ALL-PASS] {len(df_qc)}/{len(df_qc)} Scientific-Blue Vector PDFs passed 300-DPI border & font QC!", flush=True)
