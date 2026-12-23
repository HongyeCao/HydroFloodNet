#!/usr/bin/env python3
"""Stage V4-4A: Render Main Analytical Figures (Fig04, Fig09, Fig11, Fig12).

STRICTLY bans ordinary bar charts and connected-category line charts:
  - Fig04: Cleveland horizontal dot-and-interval forest plots + Paired ΔIoU 95% CI plot + Log-FPR dot-intervals
  - Fig09: Arid imagery forensics (Somalia 970508, Spain 2523247/8104659 + HAND=10 m contours) +
           2x2 Factorial Low-HAND vs High-HAND Precision–Recall & Log-FPR vs IoU quadrant scatter
  - Fig11: Uninterpolated discrete annotated 2D matrix heatmap (6 cloud x 4 NDVI + S2-Only collapse row)
  - Fig12: Disconnected point-whisker 5-axis strata (IoU separated from log-FPR, zero lines across discrete LC) +
           Continuous selective risk–coverage envelopes + Calibrated reliability & sharpness density
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

WORKSPACE_ROOT = Path("/mnt/e/rse_hydro_flood_mapping")
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from scripts.models_v2 import COV_V2_IDX
from scripts.plotting_v4.nature_style import (
    CHARCOAL,
    CMAP_HEAT_SEQ,
    CMAP_NPG_DIV,
    FIG_DIR,
    GRID_CRISP,
    INK_DARK,
    INK_MID,
    MODEL_COLORS,
    MODEL_DISPLAY,
    NPG_CERULEAN,
    NPG_DARK_BLUE,
    NPG_NAVY,
    NPG_OCHRE,
    NPG_SALMON,
    NPG_SLATE,
    NPG_TEAL,
    NPG_UMBER,
    NPG_VERMILION,
    PERM_WATER_HEX,
    TABLES_DIR,
    TP_FLOOD_HEX,
    add_geodesic_scalebar,
    add_metric_badge,
    add_panel_tag,
    compose_dual_confusion_rgb,
    confusion_legend_handles,
    despine_ax,
    format_latlon_ticks,
    get_chip_pred_prob,
    load_ood_chip,
    make_bitemp_sar_rgb,
    save_nature_pdf,
    setup_nature_style,
)


# ---------------------------------------------------------------------------
# Fig04: Cleveland Horizontal Dot-Intervals + Paired ΔIoU CIs + Log-FPR
# ---------------------------------------------------------------------------

def render_fig04() -> None:
    setup_nature_style(base_pt=8.8)
    ledger = pd.read_csv(TABLES_DIR / "v4_3_master_stats_ledger.csv")
    hyp = pd.read_csv(TABLES_DIR / "v4_3_hypothesis_tests.csv")
    e45 = pd.read_csv(TABLES_DIR / "v4_2_e4_e5_per_seed_summary.csv")
    e6o = pd.read_csv(TABLES_DIR / "v4_2_e6_optical_adfi_summary.csv")
    causal = pd.read_csv(TABLES_DIR / "v4_p0_06_causal_ablation_summary.csv")

    ood_b = ledger[(ledger["dataset"] == "Sen1Floods11_OOD113") & (ledger["family"] == "V2_Benchmark_P0_04")]
    ood_e6 = ledger[(ledger["dataset"] == "Sen1Floods11_OOD113") & (ledger["family"] == "V4_2_E6_Optical_ADFI")]
    ood_all = pd.concat([ood_b, ood_e6], ignore_index=True)

    fig = plt.figure(figsize=(8.6, 6.8))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.25, 1.0], width_ratios=[1.08, 1.0], hspace=0.40, wspace=0.64)

    # Panel (a): OOD-113 SAR-Only Cleveland Horizontal Dot-Interval Forest Plot
    ax_a = fig.add_subplot(gs[0, 0])
    despine_ax(ax_a)
    sar_order = [
        "B1_Otsu_HAND", "SAR_ADFI_CD_HAND", "D1_ResUNet_Pre", "B2_BiTemp_CD",
        "V2_M0_SAR", "D4_RS_Foundation", "D3_ConvNeXt_UPerNet", "Ours_A3",
        "D2_SegFormer_B2", "Ours_Full",
    ]
    sub_sar = ood_all[(ood_all["mode"] == "s1_only") & (ood_all["model"].isin(sar_order))].drop_duplicates("model")
    sub_sar = sub_sar.set_index("model").reindex(sar_order).dropna(subset=["temp_pooled_iou_mean"])

    ys = np.arange(len(sub_sar))
    for i, (m, r) in enumerate(sub_sar.iterrows()):
        col = MODEL_COLORS.get(m, NPG_SLATE)
        # Subtle horizontal guide stem (Cleveland dot plot)
        ax_a.hlines(i, 0.18, r["tot_pooled_iou_mean"], color=GRID_CRISP, lw=0.8, zorder=1)
        # Temporary Flood-Only Pooled (filled circle + SD whisker)
        ax_a.errorbar(
            r["temp_pooled_iou_mean"], i + 0.11, xerr=r["temp_pooled_iou_sd"],
            fmt="o", color=col, markersize=5.6, elinewidth=1.1, capsize=2.2, zorder=5,
        )
        # Temporary Flood-Only Event-Macro (diamond)
        ax_a.scatter(r["temp_evmac_iou_mean"], i - 0.12, marker="D", s=22, facecolor="#FFFFFF", edgecolor=col, lw=1.0, zorder=5)
        # Total Surface Water Pooled (hollow square, secondary)
        ax_a.errorbar(
            r["tot_pooled_iou_mean"], i, xerr=r["tot_pooled_iou_sd"],
            fmt="s", mfc="#FFFFFF", mec=col, color=col, markersize=4.6, elinewidth=0.9, capsize=1.8, alpha=0.85, zorder=4,
        )
        x_lbl = max(r["tot_pooled_iou_mean"], r["temp_pooled_iou_mean"]) + 0.022
        ax_a.text(x_lbl, i, f"{r['temp_pooled_iou_mean']:.3f} / {r['tot_pooled_iou_mean']:.3f}",
                  va="center", ha="left", fontsize=8.3, color=INK_MID)

    ax_a.set_yticks(ys)
    ax_a.set_yticklabels([MODEL_DISPLAY.get(m, m) for m in sub_sar.index], fontsize=8.3)
    ax_a.set_xlim(0.18, 0.83)
    ax_a.set_xlabel("OOD-113 IoU (Temp Flood / Total Water)", fontsize=8.6)
    ax_a.set_title("All-Weather SAR-Only (3-Seed Mean ± SD)", fontsize=9.0, fontweight="bold", pad=4)
    ax_a.grid(True, axis="x", ls=":", lw=0.45, color=GRID_CRISP, zorder=0)
    h_leg = [
        plt.Line2D([0], [0], marker="o", color=NPG_NAVY, ls="", ms=5.5, label="Temp Flood (Pooled)"),
        plt.Line2D([0], [0], marker="D", mfc="#FFFFFF", mec=NPG_NAVY, ls="", ms=4.8, label="Temp Flood (Event-Macro)"),
        plt.Line2D([0], [0], marker="s", mfc="#FFFFFF", mec=NPG_NAVY, ls="", ms=5.0, label="Total Water (Pooled)"),
    ]
    fig.legend(handles=h_leg, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.005), fontsize=8.3, frameon=True, facecolor="#FFFFFF")
    add_panel_tag(ax_a, "a", x=-0.28, y=1.03, fontsize=10.5)

    # Panel (b): OOD-113 SAR+Optical Cleveland Forest Plot
    ax_b = fig.add_subplot(gs[0, 1])
    despine_ax(ax_b)
    mm_order = [
        "D4_RS_Foundation", "Opt1_MNDWI_Thresh", "D1_ResUNet_Pre", "D3_ConvNeXt_UPerNet",
        "Opt2_S2_SegFormer_B2", "Opt2_S2_ConvNeXt_UPerNet", "D2_SegFormer_B2", "Ours_A3", "Ours_Full",
    ]
    sub_mm = ood_all[(ood_all["mode"] == "s1_s2_cloud_filtered") & (ood_all["model"].isin(mm_order))].drop_duplicates("model")
    sub_mm = sub_mm.set_index("model").reindex(mm_order).dropna(subset=["temp_pooled_iou_mean"])

    ys2 = np.arange(len(sub_mm))
    for i, (m, r) in enumerate(sub_mm.iterrows()):
        col = MODEL_COLORS.get(m, NPG_SLATE)
        ax_b.hlines(i, 0.58, r["tot_pooled_iou_mean"], color=GRID_CRISP, lw=0.8, zorder=1)
        ax_b.errorbar(r["temp_pooled_iou_mean"], i + 0.11, xerr=r["temp_pooled_iou_sd"], fmt="o", color=col, ms=5.6, elinewidth=1.1, capsize=2.2, zorder=5)
        ax_b.scatter(r["temp_evmac_iou_mean"], i - 0.12, marker="D", s=22, facecolor="#FFFFFF", edgecolor=col, lw=1.0, zorder=5)
        ax_b.errorbar(r["tot_pooled_iou_mean"], i, xerr=r["tot_pooled_iou_sd"], fmt="s", mfc="#FFFFFF", mec=col, color=col, ms=4.6, elinewidth=0.9, capsize=1.8, alpha=0.85, zorder=4)
        ax_b.text(r["tot_pooled_iou_mean"] + 0.008, i, f"{r['temp_pooled_iou_mean']:.3f} / {r['tot_pooled_iou_mean']:.3f}",
                  va="center", ha="left", fontsize=8.3, color=INK_MID)

    ax_b.set_yticks(ys2)
    ax_b.set_yticklabels([MODEL_DISPLAY.get(m, m) for m in sub_mm.index], fontsize=8.3)
    ax_b.set_xlim(0.58, 0.96)
    ax_b.set_xlabel("OOD-113 IoU (Temp Flood / Total Water)", fontsize=8.6)
    ax_b.set_title("Cloud-Filtered SAR + Optical (3-Seed Mean ± SD)", fontsize=9.0, fontweight="bold", pad=4)
    ax_b.grid(True, axis="x", ls=":", lw=0.45, color=GRID_CRISP, zorder=0)
    add_panel_tag(ax_b, "b", x=-0.30, y=1.03, fontsize=10.5)

    # Panel (c): Paired ΔIoU Zero-Line 95% Event-Stratified Bootstrap CI Plot
    ax_c = fig.add_subplot(gs[1, 0])
    despine_ax(ax_c)
    sel_hyps = [
        ("H_E6_OursFull_vs_ADFI_s1", "HFN vs. ADFI+HAND (SAR)", NPG_UMBER),
        ("H_E6_OursFull_vs_Opt2SegF_mm", "HFN vs. S2 SegFormer (MM)", NPG_OCHRE),
        ("H_E4_SandOnly_vs_NoGates_s1", "Sand Gate vs. No Gates (SAR)", NPG_NAVY),
        ("H_E6_UnfiltWeak_vs_Scratch_s1", "All-Weak vs. Scratch (SAR)", NPG_TEAL),
        ("H_E2_OursFull_vs_G0_mm", "HFN vs. No-Graph (MM)", NPG_NAVY),
        ("H_E2_OursFull_vs_G0_s1", "HFN vs. No-Graph (SAR)", NPG_CERULEAN),
        ("H_E3_G4_vs_T2PermD8_s1", "True D8 vs. Permuted D8", NPG_SLATE),
    ]
    h_sub = hyp.set_index("hypothesis_id")
    yc = np.arange(len(sel_hyps))[::-1]
    ax_c.axvline(0.0, color=CHARCOAL, lw=0.9, ls="--", zorder=2)
    for idx_pos, (hid, lbl, col) in enumerate(sel_hyps):
        if hid not in h_sub.index:
            continue
        r = h_sub.loc[hid]
        y = yc[idx_pos]
        dp = float(r["delta_pooled_point"])
        lo = float(r["delta_pooled_ci95_lo"])
        hi = float(r["delta_pooled_ci95_hi"])
        ph = float(r["p_holm"])
        pr = float(r["p_wilcoxon_raw"])
        sig = "***" if ph < 0.001 else ("**" if ph < 0.01 else ("*" if ph < 0.05 else ("†" if pr < 0.05 else "ns")))
        ax_c.plot([lo, hi], [y, y], color=col, lw=2.0, solid_capstyle="round", zorder=4)
        ax_c.scatter([dp], [y], color=col, s=36, edgecolor="#FFFFFF", lw=0.6, zorder=5)
        ax_c.text(max(hi, dp) + 0.006, y, f"{dp:+.3f} ({sig})", va="center", ha="left", fontsize=8.3, fontweight="bold" if sig != "ns" else "normal", color=INK_DARK)

    ax_c.set_yticks(yc)
    ax_c.set_yticklabels([x[1] for x in sel_hyps], fontsize=8.3)
    ax_c.set_xlim(-0.035, 0.258)
    ax_c.set_xlabel("Paired $\\Delta\\mathrm{IoU}$ (Temp Flood-Only, 95% CI)", fontsize=8.6)
    ax_c.set_title("Paired Effects (*** $p_{\\mathrm{Holm}}<0.001$, † $p<0.05$)", fontsize=8.5, fontweight="bold", pad=4)
    ax_c.grid(True, axis="x", ls=":", lw=0.45, color=GRID_CRISP, zorder=0)
    add_panel_tag(ax_c, "c", x=-0.46, y=1.03, fontsize=10.5)

    # Panel (d): Log-Scale Bare-Sand & Upland Commission FPR Dot-Intervals
    ax_d = fig.add_subplot(gs[1, 1])
    despine_ax(ax_d)
    e4_g = e45[e45["mode"] == "s1_only"].groupby("variant")[["bare_sand_v4_fpr", "upland_fpr"]].agg(["mean", "std"])
    adfi_r = e6o[e6o["model"] == "SAR_ADFI_CD_HAND"].iloc[0]
    caus_s1 = causal[(causal["mode"] == "s1_only") & (causal["variant"] == "Ours_Full_Causal_Retrained")].iloc[0]
    retr_s1 = causal[(causal["mode"] == "s1_only") & (causal["variant"] == "Ours_Full_Retrospective")].iloc[0]

    fpr_rows = [
        ("No Microwave Gates (SAR)", 100 * e4_g.loc["E4_No_Gates", ("bare_sand_v4_fpr", "mean")], 100 * e4_g.loc["E4_No_Gates", ("upland_fpr", "mean")], NPG_VERMILION),
        ("Canopy Gate Only (SAR)", 100 * e4_g.loc["E4_Canopy_Only", ("bare_sand_v4_fpr", "mean")], 100 * e4_g.loc["E4_Canopy_Only", ("upland_fpr", "mean")], NPG_OCHRE),
        ("SAR-ADFI + HAND (SAR)", 100 * float(adfi_r["bare_sand_v4_fpr"]), 100 * float(adfi_r["upland_fpr"]), NPG_UMBER),
        ("Causal HydroFloodNet (SAR)", 100 * float(caus_s1["sand_fpr_mean"]), 100 * float(caus_s1["upland_fpr_mean"]), NPG_CERULEAN),
        ("Sand Gate Only (SAR)", 100 * e4_g.loc["E4_Sand_Only", ("bare_sand_v4_fpr", "mean")], 100 * e4_g.loc["E4_Sand_Only", ("upland_fpr", "mean")], NPG_TEAL),
        ("HydroFloodNet (SAR)", 100 * float(retr_s1["sand_fpr_mean"]), 100 * float(retr_s1["upland_fpr_mean"]), NPG_NAVY),
        ("Matched Dual-Gate Base (SAR)", 100 * e4_g.loc["Ref_Matched_A3", ("bare_sand_v4_fpr", "mean")], 100 * e4_g.loc["Ref_Matched_A3", ("upland_fpr", "mean")], NPG_DARK_BLUE),
    ]
    yd = np.arange(len(fpr_rows))[::-1]
    for idx_pos, (lbl, sand_pct, up_pct, col) in enumerate(fpr_rows):
        y = yd[idx_pos]
        s_v = max(sand_pct, 0.003)
        u_v = max(up_pct, 0.003)
        ax_d.hlines(y, 0.002, max(s_v, u_v), color=GRID_CRISP, lw=0.8, zorder=1)
        ax_d.scatter([s_v], [y + 0.12], marker="o", s=40, color=col, edgecolor="#FFFFFF", lw=0.5, zorder=5)
        ax_d.scatter([u_v], [y - 0.12], marker="^", s=34, facecolor="#FFFFFF", edgecolor=col, lw=1.0, zorder=5)
        ax_d.text(s_v * 1.22, y + 0.12, f"{sand_pct:.2f}%", va="center", ha="left", fontsize=8.3, color=col, fontweight="bold")

    ax_d.set_xscale("log")
    ax_d.set_xlim(0.002, 260.0)
    ax_d.set_xticks([0.01, 0.1, 1.0, 10.0, 100.0])
    ax_d.set_xticklabels(["0.01", "0.1", "1", "10", "100"], fontsize=8.3)
    ax_d.set_yticks(yd)
    ax_d.set_yticklabels([x[0] for x in fpr_rows], fontsize=8.3)
    ax_d.set_xlabel("Commission FPR (%, Log Scale)", fontsize=8.6)
    ax_d.set_title("Arid Sand vs. Upland Commission (58× Drop)", fontsize=8.8, fontweight="bold", pad=4)
    ax_d.grid(True, axis="x", ls=":", lw=0.45, color=GRID_CRISP, zorder=0)
    h_f = [
        plt.Line2D([0], [0], marker="o", color=CHARCOAL, ls="", ms=5.5, label="Dark Bare Sand (HAND>5 m)"),
        plt.Line2D([0], [0], marker="^", mfc="#FFFFFF", mec=CHARCOAL, ls="", ms=5.5, label="Upland (HAND>15 m)"),
    ]
    ax_d.legend(handles=h_f, loc="lower right", fontsize=8.2)
    add_panel_tag(ax_d, "d", x=-0.42, y=1.03, fontsize=10.5)

    save_nature_pdf(fig, FIG_DIR / "Fig04.pdf", dpi=400)
    print("[OK] Rendered Fig04.pdf", flush=True)


# ---------------------------------------------------------------------------
# Fig09: E4 Arid Imagery Forensics + 2x2 Factorial PR / FPR-Recall Quadrant
# ---------------------------------------------------------------------------

def render_fig09() -> None:
    setup_nature_style(base_pt=8.8)
    fig = plt.figure(figsize=(8.8, 6.85))
    outer = gridspec.GridSpec(2, 1, height_ratios=[1.18, 1.0], hspace=0.34)

    # Top row: Arid Forensics on Somalia_970508 & Spain_8104659 (Bi-Temp SAR+HAND=10m | No-Gates | Sand-Only)
    top_gs = gridspec.GridSpecFromSubplotSpec(2, 3, subplot_spec=outer[0], wspace=0.10, hspace=0.28)
    arid_chips = [
        ("Somalia_970508", "Somalia Arid Basin"),
        ("Spain_8104659", "Spain Semi-Arid Plain"),
    ]
    col_titles = ["Bi-Temp SAR + HAND 10 m", "No Microwave Gates (SAR)", "Sand Gate Only (SAR)"]
    tags = [["a", "b", "c"], ["d", "e", "f"]]

    for r_i, (cid, r_lbl) in enumerate(arid_chips):
        d = load_ood_chip(cid)
        b = d["bounds"]
        hand = d["covariates_v2"][COV_V2_IDX["hand_m"]]
        elev = d["covariates_v2"][COV_V2_IDX["elevation_m"]]
        sar_rgb = make_bitemp_sar_rgb(d["covariates_v2"][COV_V2_IDX["s1_pre_vv"]], d["s1"][0])
        p_ng = get_chip_pred_prob(cid, "E4_No_Gates", "s1_only")["prob"]
        p_so = get_chip_pred_prob(cid, "E4_Sand_Only", "s1_only")["prob"]

        c_ng = compose_dual_confusion_rgb(p_ng >= 0.50, d["label"] == 1, d["label"] >= 0, elev, d["jrc_occ"] >= 80)
        c_so = compose_dual_confusion_rgb(p_so >= 0.50, d["label"] == 1, d["label"] >= 0, elev, d["jrc_occ"] >= 80)

        xs = np.linspace(b[0], b[2], 512)
        ys = np.linspace(b[3], b[1], 512)

        for c_i, img in enumerate([sar_rgb, c_ng, c_so]):
            ax = fig.add_subplot(top_gs[r_i, c_i])
            ax.imshow(img, extent=[b[0], b[2], b[1], b[3]], origin="upper", interpolation="bilinear")
            if c_i == 0:
                ax.contour(xs[::4], ys[::4], hand[::4, ::4], levels=[10.0], colors=["#F59E0B"], linewidths=0.75, alpha=0.9)
                ax.set_ylabel(r_lbl, fontsize=8.2, fontweight="bold")
                add_geodesic_scalebar(ax, b, length_km=1.0, loc="lower left", fontsize=7.3)
            if r_i == 0:
                ax.set_title(col_titles[c_i], fontsize=8.4, fontweight="bold", pad=3)
            format_latlon_ticks(ax, b, show_x=True, show_y=(c_i == 0), n_ticks=2, fontsize=7.4)
            add_panel_tag(ax, tags[r_i][c_i], inside=True, fontsize=9.5)
            if c_i > 0:
                valid_b = (d["label"] == 0) & (d["covariates_v2"][COV_V2_IDX["wc_bare_sparse"]] > 0.5) & (hand > 5.0)
                pred_cur = (p_ng if c_i == 1 else p_so) >= 0.50
                if valid_b.any():
                    bfpr = 100.0 * (pred_cur & valid_b).sum() / valid_b.sum()
                    add_metric_badge(ax, f"Bare FPR: {bfpr:.1f}%", loc="lower right", fontsize=7.2,
                                     color=NPG_VERMILION if bfpr > 10 else NPG_NAVY)

    # Bottom row: (g) Low-HAND vs High-HAND Precision–Recall Trade-Off + (h) Log Bare-Sand FPR vs Temp IoU Quadrant
    bot_gs = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], wspace=0.32)
    e4_st = pd.read_csv(TABLES_DIR / "v4_2_e4_factorial_stratified.csv")
    e4_su = pd.read_csv(TABLES_DIR / "v4_2_e4_e5_per_seed_summary.csv")
    fac_vars = ["E4_No_Gates", "E4_Canopy_Only", "E4_Sand_Only", "Ref_Matched_A3"]

    ax_g = fig.add_subplot(bot_gs[0])
    despine_ax(ax_g)
    # Draw iso-F1 curves cleanly inside x <= 0.79
    r_grid = np.linspace(0.08, 0.79, 120)
    for f1_v in [0.25, 0.40, 0.55, 0.65]:
        p_iso = (f1_v * r_grid) / np.maximum(2 * r_grid - f1_v, 1e-4)
        ok = (p_iso > 0.24) & (p_iso <= 0.71)
        ax_g.plot(r_grid[ok], p_iso[ok], color="#CBD5E1", lw=0.65, ls="--", zorder=1)
        if ok.any():
            dy_f1 = 0.024 if f1_v == 0.65 else 0.008
            ax_g.text(r_grid[ok][-1] - 0.008, p_iso[ok][-1] + dy_f1, f"F1={f1_v:.2f}", fontsize=7.4, color="#64748B", ha="right",
                      zorder=3, bbox=dict(boxstyle="round,pad=0.08", facecolor="#FFFFFF", edgecolor="none", alpha=0.86))

    s_g = e4_st[(e4_st["mode"] == "s1_only") & (e4_st["variant"].isin(fac_vars))]
    g_offsets = {
        "E4_Sand_Only":   (+0.01, +0.095),
        "Ref_Matched_A3": (-0.21, +0.015),
        "E4_No_Gates":    (+0.01, -0.095),
        "E4_Canopy_Only": (-0.25, -0.040),
    }
    for st_name, mk, st_lbl in [("LowHAND_le10m", "o", "Low-HAND (≤10 m)"), ("HighHAND_gt10m", "^", "High-HAND (>10 m)")]:
        sub = s_g[s_g["stratum"] == st_name].groupby("variant")[["temp_rec", "temp_prec", "temp_pr_auc"]].agg(["mean", "std"])
        for v in fac_vars:
            col = MODEL_COLORS[v]
            rx, ry = sub.loc[v, ("temp_rec", "mean")], sub.loc[v, ("temp_prec", "mean")]
            ex, ey = sub.loc[v, ("temp_rec", "std")], sub.loc[v, ("temp_prec", "std")]
            ax_g.errorbar(rx, ry, xerr=ex, yerr=ey, fmt=mk, color=col, ms=6.2, elinewidth=1.0, capsize=2.0,
                          mfc=col if mk == "o" else "#FFFFFF", mec=col, mew=1.2, zorder=5)
            if mk == "o":
                pr_a = sub.loc[v, ("temp_pr_auc", "mean")]
                dx_o, dy_o = g_offsets[v]
                ax_g.annotate(f"{MODEL_DISPLAY[v]}\n(PR-AUC {pr_a:.2f})", xy=(rx, ry), xytext=(rx + dx_o, ry + dy_o),
                              ha="center", va="center", fontsize=7.5, color=col, fontweight="bold", zorder=7,
                              bbox=dict(boxstyle="round,pad=0.12", facecolor="#FFFFFF", edgecolor="none", alpha=0.88),
                              arrowprops=dict(arrowstyle="-", color=col, lw=0.65, alpha=0.75))

    ax_g.set_xlim(0.10, 0.80)
    ax_g.set_ylim(0.24, 0.75)
    ax_g.set_xlabel("Temporary Flood Recall (SAR-Only)", fontsize=8.4)
    ax_g.set_ylabel("Temporary Flood Precision (SAR-Only)", fontsize=8.4)
    ax_g.set_title("2×2 Factorial Recall–Precision Trade-Off by HAND", fontsize=8.5, fontweight="bold", pad=4)
    ax_g.grid(True, ls=":", lw=0.4, color=GRID_CRISP, zorder=0)
    ax_g.legend(handles=[
        plt.Line2D([0], [0], marker="o", color=CHARCOAL, ls="", ms=5.8, label="Low-HAND ≤10 m (Floodplains)"),
        plt.Line2D([0], [0], marker="^", mfc="#FFFFFF", mec=CHARCOAL, ls="", ms=5.8, label="High-HAND >10 m (Perched)"),
    ], loc="upper left", fontsize=7.6)
    add_panel_tag(ax_g, "g", x=-0.14, y=1.03, fontsize=10.5)

    # Panel (h): Log Bare-Sand FPR vs. Pooled Temp Flood IoU Quadrant Scatter
    ax_h = fig.add_subplot(bot_gs[1])
    despine_ax(ax_h)
    su_f = e4_su[(e4_su["mode"] == "s1_only") & (e4_su["variant"].isin(fac_vars))].groupby("variant")[["bare_sand_v4_fpr", "pooled_temp_iou"]].agg(["mean", "std"])
    h_pos = {
        "E4_Sand_Only":   (1.30, +0.014, "left"),
        "Ref_Matched_A3": (1.28, -0.022, "left"),
        "E4_No_Gates":    (0.84, +0.026, "right"),
        "E4_Canopy_Only": (0.72, -0.015, "right"),
    }
    for v in fac_vars:
        col = MODEL_COLORS[v]
        x = max(0.05, 100.0 * su_f.loc[v, ("bare_sand_v4_fpr", "mean")])
        y = su_f.loc[v, ("pooled_temp_iou", "mean")]
        ey = su_f.loc[v, ("pooled_temp_iou", "std")]
        ax_h.errorbar(x, y, yerr=ey, fmt="o", color=col, ms=7.2, elinewidth=1.2, capsize=2.5, mec="#FFFFFF", mew=0.6, zorder=5)
        ox, dy, ha = h_pos[v]
        ax_h.text(x * ox, y + dy, f"{MODEL_DISPLAY[v]}\n({y:.3f}, {x:.2f}%)", ha=ha, va="center", fontsize=7.5, fontweight="bold", color=col,
                  zorder=7, bbox=dict(boxstyle="round,pad=0.10", facecolor="#FFFFFF", edgecolor="none", alpha=0.86))

    # Draw crisp vector arrow from No Gates -> Sand Gate Only cleanly below No Gates label (zero text crossing)
    x0 = 100.0 * su_f.loc["E4_No_Gates", ("bare_sand_v4_fpr", "mean")]
    y0 = su_f.loc["E4_No_Gates", ("pooled_temp_iou", "mean")]
    x1 = 100.0 * su_f.loc["E4_Sand_Only", ("bare_sand_v4_fpr", "mean")]
    y1 = su_f.loc["E4_Sand_Only", ("pooled_temp_iou", "mean")]
    ax_h.annotate("", xy=(x1 * 1.28, y1 - 0.002), xytext=(x0 * 0.80, y0 - 0.001),
                  arrowprops=dict(arrowstyle="-|>,head_width=0.32,head_length=0.5", color=NPG_NAVY, lw=1.2, ls="--", connectionstyle="arc3,rad=+0.12"), zorder=4)
    ax_h.text(5.4, 0.376, "−58× Sand FPR\n+3.66 pts IoU", ha="center", va="center", fontsize=7.6, fontweight="bold", color=NPG_NAVY,
              zorder=8, bbox=dict(boxstyle="round,pad=0.16", facecolor="#EFF6FF", edgecolor=NPG_NAVY, lw=0.5))

    ax_h.set_xscale("log")
    ax_h.set_xlim(0.10, 120.0)
    ax_h.set_xticks([0.1, 1.0, 10.0, 100.0])
    ax_h.set_xticklabels(["0.1", "1", "10", "100"], fontsize=8.0)
    ax_h.set_ylim(0.335, 0.460)
    ax_h.set_xlabel("Dark Bare-Sand Commission FPR (%, Log Scale)", fontsize=8.4)
    ax_h.set_ylabel("OOD-113 Temporary Flood IoU (SAR-Only)", fontsize=8.4)
    ax_h.set_title("Specular-Sand Dominance vs. C-Band Canopy Null Effect", fontsize=8.6, fontweight="bold", pad=4)
    ax_h.grid(True, ls=":", lw=0.4, color=GRID_CRISP, zorder=0)
    add_panel_tag(ax_h, "h", x=-0.15, y=1.03, fontsize=10.5)

    # Shared confusion legend at top margin
    fig.legend(handles=confusion_legend_handles(include_perm=True), loc="upper center", ncol=4,
               bbox_to_anchor=(0.5, 0.995), fontsize=7.6, frameon=True)
    save_nature_pdf(fig, FIG_DIR / "Fig09.pdf", dpi=400)
    print("[OK] Rendered Fig09.pdf", flush=True)


# ---------------------------------------------------------------------------
# Fig11: Discrete Annotated 2D Matrix Heatmap (6 Cloud x 4 NDVI + S2-Only Row)
# ---------------------------------------------------------------------------

def render_fig11() -> None:
    setup_nature_style(base_pt=8.8)
    cc = pd.read_csv(TABLES_DIR / "v2_cloud_canopy_surface.csv")
    sw = pd.read_csv(TABLES_DIR / "v4_2_e6_s2only_cloud_sweep.csv")

    c_levels = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    ndvi_bins = ["<0.15", "0.15-0.35", "0.35-0.55", ">=0.55"]
    ndvi_lbls = ["NDVI < 0.15\n(Open / Bare)", "0.15–0.35\n(Sparse)", "0.35–0.55\n(Moderate)", "NDVI ≥ 0.55\n(Dense Canopy)"]

    g = cc.groupby(["model", "cloud_frac", "ndvi_bin"], as_index=False).agg(iou=("iou", "mean"), px=("tp", "mean"), fp=("fp", "mean"), fn=("fn", "mean"), tn=("tn", "mean"))
    g["n_mpx"] = (g["px"] + g["fp"] + g["fn"] + g["tn"]) / 1e6

    mat_ours = np.zeros((4, 6))
    mat_segf = np.zeros((4, 6))
    mat_n = np.zeros((4, 6))
    for i, nb in enumerate(ndvi_bins):
        for j, cf in enumerate(c_levels):
            ro = g[(g["model"] == "Ours_Full") & (np.isclose(g["cloud_frac"], cf)) & (g["ndvi_bin"] == nb)]
            rs = g[(g["model"] == "D2_SegFormer_B2") & (np.isclose(g["cloud_frac"], cf)) & (g["ndvi_bin"] == nb)]
            mat_ours[i, j] = float(ro["iou"].iloc[0]) if len(ro) else np.nan
            mat_segf[i, j] = float(rs["iou"].iloc[0]) if len(rs) else np.nan
            mat_n[i, j] = float(ro["n_mpx"].iloc[0]) if len(ro) else 0.0
    mat_diff = mat_ours - mat_segf

    # S2-Only SegFormer vs HydroFloodNet Temp-Flood collapse strip (from v4_2_e6_s2only_cloud_sweep.csv)
    sw_g = sw.groupby(["model", "synth_cloud_frac"], as_index=False)["pooled_temp_iou"].mean()
    s2_row = np.array([float(sw_g[(sw_g["model"] == "Opt2_S2_SegFormer_B2") & (np.isclose(sw_g["synth_cloud_frac"], c))]["pooled_temp_iou"].iloc[0]) for c in c_levels])
    ours_tmp_row = np.array([float(sw_g[(sw_g["model"] == "Ours_Full_Published") & (np.isclose(sw_g["synth_cloud_frac"], c))]["pooled_temp_iou"].iloc[0]) for c in c_levels])

    fig = plt.figure(figsize=(8.2, 5.1))
    gs = gridspec.GridSpec(2, 2, height_ratios=[4.0, 1.35], width_ratios=[1.0, 1.0], hspace=0.26, wspace=0.22)

    # Panel (a): HydroFloodNet Discrete Cell Matrix (IoU + n)
    ax_a = fig.add_subplot(gs[0, 0])
    im_a = ax_a.imshow(mat_ours, cmap=CMAP_HEAT_SEQ, vmin=0.35, vmax=0.92, aspect="auto", interpolation="nearest")
    for i in range(4):
        for j in range(6):
            val = mat_ours[i, j]
            txt_c = "#FFFFFF" if val > 0.70 else INK_DARK
            ax_a.text(j, i - 0.13, f"{val:.3f}", ha="center", va="center", fontsize=8.0, fontweight="bold", color=txt_c)
            ax_a.text(j, i + 0.24, f"n={mat_n[i,j]:.1f}M", ha="center", va="center", fontsize=7.6, color=txt_c, alpha=0.90)
    ax_a.set_xticks(range(6))
    ax_a.set_xticklabels([f"{int(c*100)}%" for c in c_levels], fontsize=8.0)
    ax_a.set_yticks(range(4))
    ax_a.set_yticklabels(ndvi_lbls, fontsize=7.9)
    ax_a.set_title("HydroFloodNet IoU across Cloud × Canopy Strata", fontsize=8.8, fontweight="bold", pad=5)
    # Crisp white cell gridlines
    ax_a.set_xticks(np.arange(-0.5, 6, 1), minor=True)
    ax_a.set_yticks(np.arange(-0.5, 4, 1), minor=True)
    ax_a.grid(which="minor", color="#FFFFFF", linewidth=1.2)
    ax_a.tick_params(which="minor", length=0)
    cbar_a = fig.colorbar(im_a, ax=ax_a, fraction=0.045, pad=0.03)
    cbar_a.set_label("Water IoU", fontsize=8.0)
    cbar_a.ax.tick_params(labelsize=7.8)
    add_panel_tag(ax_a, "a", x=-0.16, y=1.04, fontsize=10.5)

    # Panel (b): Zero-Centered Diverging ΔIoU (HydroFloodNet - SegFormer-B2)
    ax_b = fig.add_subplot(gs[0, 1])
    vlim = max(0.08, float(np.nanmax(np.abs(mat_diff))))
    im_b = ax_b.imshow(mat_diff, cmap=CMAP_NPG_DIV, vmin=-vlim, vmax=vlim, aspect="auto", interpolation="nearest")
    for i in range(4):
        for j in range(6):
            dv = mat_diff[i, j]
            txt_c = "#FFFFFF" if abs(dv) > 0.55 * vlim else INK_DARK
            ax_b.text(j, i, f"{dv:+.3f}", ha="center", va="center", fontsize=8.0, fontweight="bold", color=txt_c)
    ax_b.set_xticks(range(6))
    ax_b.set_xticklabels([f"{int(c*100)}%" for c in c_levels], fontsize=8.0)
    ax_b.set_yticks(range(4))
    ax_b.set_yticklabels(["", "", "", ""])
    ax_b.set_title("Advantage ΔIoU: HydroFloodNet − SegFormer-B2", fontsize=8.8, fontweight="bold", pad=5)
    ax_b.set_xticks(np.arange(-0.5, 6, 1), minor=True)
    ax_b.set_yticks(np.arange(-0.5, 4, 1), minor=True)
    ax_b.grid(which="minor", color="#FFFFFF", linewidth=1.2)
    ax_b.tick_params(which="minor", length=0)
    cbar_b = fig.colorbar(im_b, ax=ax_b, fraction=0.045, pad=0.03)
    cbar_b.set_label("ΔIoU (Zero-Centered)", fontsize=8.0)
    cbar_b.ax.tick_params(labelsize=7.8)
    add_panel_tag(ax_b, "b", x=-0.06, y=1.04, fontsize=10.5)

    # Bottom Strip (c): Temporary Flood-Only All-Weather vs S2-Only Collapse Discrete Matrix
    ax_c = fig.add_subplot(gs[1, :])
    mat_bot = np.vstack([ours_tmp_row, s2_row, ours_tmp_row - s2_row])
    # Display top 2 rows in heat seq, and highlight exact values cleanly
    im_c = ax_c.imshow(mat_bot[:2, :], cmap=CMAP_HEAT_SEQ, vmin=0.0, vmax=0.80, aspect="auto", interpolation="nearest")
    for i in range(2):
        for j in range(6):
            v = mat_bot[i, j]
            txt_c = "#FFFFFF" if v > 0.45 else INK_DARK
            extra = f"\n(Δ={mat_bot[2,j]:+.3f})" if i == 0 else ("\n(Blackout)" if (i == 1 and j == 5) else "")
            ax_c.text(j, i, f"{v:.3f}{extra}", ha="center", va="center", fontsize=7.9, fontweight="bold", color=txt_c)
    ax_c.set_xticks(range(6))
    ax_c.set_xticklabels([f"{int(c*100)}% Added Cloud" for c in c_levels], fontsize=8.2)
    ax_c.set_yticks([0, 1])
    ax_c.set_yticklabels(["HydroFloodNet\n(Temp Flood IoU)", "S2-Only SegFormer\n(Temp Flood IoU)"], fontsize=8.0, fontweight="bold")
    ax_c.set_xticks(np.arange(-0.5, 6, 1), minor=True)
    ax_c.set_yticks(np.arange(-0.5, 2, 1), minor=True)
    ax_c.grid(which="minor", color="#FFFFFF", linewidth=1.4)
    ax_c.tick_params(which="minor", length=0)
    ax_c.set_title("OOD-113 Temporary Flood-Only Degradation under Synthetic Cloud Cover (n = 24.7M px, 3-Seed Mean)", fontsize=8.7, fontweight="bold", pad=4)
    add_panel_tag(ax_c, "c", x=-0.09, y=1.05, fontsize=10.5)

    save_nature_pdf(fig, FIG_DIR / "Fig11.pdf", dpi=400)
    print("[OK] Rendered Fig11.pdf", flush=True)


# ---------------------------------------------------------------------------
# Fig12: Disconnected Point-Whisker Strata + Selective Risk–Coverage + Calibration
# ---------------------------------------------------------------------------

def render_fig12() -> None:
    setup_nature_style(base_pt=8.5)
    strat = pd.read_csv(TABLES_DIR / "v2_stratified_error_curves.csv")
    rc = pd.read_csv(TABLES_DIR / "v4_2_e2_uobs_risk_coverage.csv")
    cal_j = json.loads((TABLES_DIR / "v2_reliability_raw_vs_cal.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(8.6, 6.4))
    gs = gridspec.GridSpec(2, 3, height_ratios=[1.0, 1.08], hspace=0.40, wspace=0.30)

    models_plot = [
        ("Ours_Full", "HydroFloodNet", NPG_NAVY, "o", -0.18),
        ("D2_SegFormer_B2", "SegFormer-B2", NPG_VERMILION, "s", -0.06),
        ("D3_ConvNeXt_UPerNet", "ConvNeXt-UPerNet", NPG_TEAL, "^", +0.06),
        ("D4_RS_Foundation", "DOFA (117M)", NPG_SALMON, "D", +0.18),
    ]

    # Top row (a-c): Disconnected Point-Whisker IoU Profiles across NDVI, HAND, and ΔVV (NO connecting lines!)
    dvv_pretty = {
        "<-3dB_drop": "≤−3",
        "-3..-1dB": "−3..−1",
        "-1..+1.5dB": "−1..+1.5",
        ">=+1.5dB_db": "≥+1.5",
    }
    axes_cfg = [
        ("a", "ndvi_pre", ["<0.15", "0.15-0.35", "0.35-0.55", ">=0.55"], ["<0.15", "0.15–0.35", "0.35–0.55", "≥0.55"], "Pre-Flood NDVI", "Canopy Density Strata (SAR-Only)"),
        ("b", "hand_m", ["0-2m", "2-5m", "5-15m", ">15m"], ["0–2 m", "2–5 m", "5–15 m", ">15 m"], "HAND Height Class", "Topographic Relief Strata (SAR-Only)"),
        ("c", "delta_vv", ["<-3dB_drop", "-3..-1dB", "-1..+1.5dB", ">=+1.5dB_db"], ["≤−3", "−3..−1", "−1..+1.5", "≥+1.5"], "ΔVV Stratum (dB)", "Backscatter Change Strata (SAR-Only)"),
    ]
    sub_s1 = strat[strat["mode"] == "s1_only"]
    for idx, (tag, axis_k, bins_raw, bins_lbl, xl, ttl) in enumerate(axes_cfg):
        ax = fig.add_subplot(gs[0, idx])
        despine_ax(ax)
        sa = sub_s1[sub_s1["axis"] == axis_k]
        avail_bins = [b for b in bins_raw if b in set(sa["bin"].unique())]
        if not avail_bins:
            avail_bins = sorted(sa["bin"].unique().tolist())
            bins_lbl = [dvv_pretty.get(b, b.replace("_", " ")) for b in avail_bins]
        else:
            bins_lbl = [bins_lbl[bins_raw.index(b)] for b in avail_bins]
        for m, m_lbl, col, mk, dx in models_plot:
            sm = sa[sa["model"] == m].groupby("bin")["iou"].agg(["mean", "std"]).reindex(avail_bins)
            xs = np.arange(len(avail_bins)) + dx
            ax.errorbar(xs, sm["mean"].values, yerr=sm["std"].fillna(0).values, fmt=mk, color=col, ms=5.0,
                        elinewidth=1.0, capsize=2.0, linestyle="none", label=m_lbl if idx == 0 else None, zorder=5)
        ax.set_xticks(range(len(avail_bins)))
        ax.set_xticklabels(bins_lbl, fontsize=7.9)
        ax.set_ylim(0.0, 0.85)
        ax.set_xlabel(xl, fontsize=8.2)
        if idx == 0:
            ax.set_ylabel("Pooled Water IoU (3-Seed ± SD)", fontsize=8.2)
        ax.set_title(ttl, fontsize=8.4, fontweight="bold", pad=4)
        ax.grid(True, axis="y", ls=":", lw=0.4, color=GRID_CRISP, zorder=0)
        add_panel_tag(ax, tag, x=-0.16, y=1.04, fontsize=10.2)

    # Panel (d): Discrete Land-Cover Zone Disconnected Log-FPR Point-Whiskers (ZERO connecting lines!)
    ax_d = fig.add_subplot(gs[1, 0])
    despine_ax(ax_d)
    sa_wc = sub_s1[sub_s1["axis"] == "worldcover_zone"]
    wc_bins = [b for b in ["bare_sparse", "cropland", "tree", "builtup", "other_land"] if b in set(sa_wc["bin"].unique())]
    if not wc_bins:
        wc_bins = sorted(sa_wc["bin"].unique().tolist())[:5]
    wc_names = {"bare_sparse": "All Bare/\nSparse", "cropland": "Crop-\nland", "tree": "Tree\nCanopy", "builtup": "Built-\nup", "other_land": "Other\nLand"}
    for m, _, col, mk, dx in models_plot:
        sm = sa_wc[sa_wc["model"] == m].groupby("bin")["fpr"].agg(["mean", "std"]).reindex(wc_bins)
        xs = np.arange(len(wc_bins)) + dx
        vals = np.maximum(100.0 * sm["mean"].values, 0.02)
        ax_d.scatter(xs, vals, marker=mk, s=30, color=col, edgecolor="#FFFFFF", lw=0.4, zorder=5)
    ax_d.set_yscale("log")
    ax_d.set_ylim(0.05, 115.0)
    ax_d.set_yticks([0.1, 1.0, 10.0, 100.0])
    ax_d.set_yticklabels(["0.1%", "1%", "10%", "100%"], fontsize=7.9)
    ax_d.set_xticks(range(len(wc_bins)))
    ax_d.set_xticklabels([wc_names.get(b, b.replace("_", "\n")) for b in wc_bins], fontsize=7.9)
    ax_d.set_xlabel("Discrete WorldCover Class", fontsize=8.2)
    ax_d.set_ylabel("Commission FPR (%, Log Scale)", fontsize=8.2)
    ax_d.set_title("Land-Cover Commission (No Lines)", fontsize=8.4, fontweight="bold", pad=4)
    ax_d.grid(True, axis="y", ls=":", lw=0.4, color=GRID_CRISP, zorder=0)
    add_panel_tag(ax_d, "d", x=-0.20, y=1.04, fontsize=10.2)

    # Panel (e): Continuous Selective Risk–Coverage Envelopes (G3, HydroFloodNet, G1 U=1)
    ax_e = fig.add_subplot(gs[1, 1])
    despine_ax(ax_e)
    rc_specs = [
        ("G3_VarianceOnly", "s1_only", "Variance (SAR, AUROC 0.90)", NPG_TEAL, "-"),
        ("Ours_Full_Published", "s1_only", "HydroFloodNet (SAR, 0.61)", NPG_NAVY, "-"),
        ("G1_Unconditional_U1", "s1_only", "Unconditional (SAR, 0.50)", NPG_SLATE, "--"),
        ("G3_VarianceOnly", "s1_s2_cloud_filtered", "Variance (MM, AUROC 0.93)", NPG_TEAL, ":"),
        ("Ours_Full_Published", "s1_s2_cloud_filtered", "HydroFloodNet (MM, 0.83)", NPG_NAVY, ":"),
    ]
    for v, md, lbl, col, ls in rc_specs:
        sr = rc[(rc["variant"] == v) & (rc["mode"] == md)].groupby("coverage")["selective_err_rate"].agg(["mean", "std"]).reset_index()
        ax_e.plot(sr["coverage"], 100 * sr["mean"], color=col, ls=ls, lw=1.4, label=lbl, zorder=4)
        ax_e.fill_between(sr["coverage"], 100 * (sr["mean"] - sr["std"].fillna(0)), 100 * (sr["mean"] + sr["std"].fillna(0)),
                          color=col, alpha=0.14, zorder=2)
    ax_e.set_xlim(0.10, 1.0)
    ax_e.set_ylim(0.0, 9.2)
    ax_e.set_xlabel("Coverage Retained (Low $U_{\\mathrm{obs}}$)", fontsize=8.2)
    ax_e.set_ylabel("Selective Error Rate (%)", fontsize=8.2)
    ax_e.set_title("Selective Risk–Coverage Envelopes", fontsize=8.4, fontweight="bold", pad=4)
    ax_e.grid(True, ls=":", lw=0.4, color=GRID_CRISP, zorder=0)
    ax_e.legend(loc="upper left", fontsize=7.7, handlelength=1.4)
    add_panel_tag(ax_e, "e", x=-0.18, y=1.04, fontsize=10.2)

    # Panel (f): Val-Calibrated Reliability & Confidence Sharpness Density
    ax_f = fig.add_subplot(gs[1, 2])
    despine_ax(ax_f)
    ax_f.plot([0, 1], [0, 1], color="#94A3B8", ls="--", lw=0.9, label="Perfect Calibration", zorder=1)
    for md_k, sub_k, lbl, col, ls, mk in [
        ("s1_only", "Ours_Full_raw", "SAR Raw (Tot ECE 0.039)", NPG_SALMON, "--", "^"),
        ("s1_only", "Ours_Full_cal", "SAR Cal (Tot ECE 0.028)", NPG_NAVY, "-", "o"),
        ("s1_s2_cloud_filtered", "Ours_Full_cal", "MM Cal (Tot ECE 0.007)", NPG_TEAL, "-", "s"),
        ("s1_only", "D2_SegFormer_B2", "SegFormer-B2 SAR (Cal)", NPG_VERMILION, ":", "d"),
    ]:
        blk = cal_j.get(md_k, {}).get(sub_k)
        if blk is None:
            continue
        bc = np.array(blk["count"], dtype=float)
        ok = bc > 200
        if ok.any():
            bx = np.array(blk["prob_sum"], dtype=float)[ok] / bc[ok]
            by = np.array(blk["pos_sum"], dtype=float)[ok] / bc[ok]
            ax_f.plot(bx, by, color=col, ls=ls, lw=1.3, marker=mk, ms=3.8, label=lbl, zorder=4)
    # Add subtle confidence sharpness density inset along bottom (fraction of pixels per probability bin)
    blk_mm = cal_j.get("s1_s2_cloud_filtered", {}).get("Ours_Full_cal")
    if blk_mm is not None:
        bc_m = np.array(blk_mm["count"], dtype=float)
        frac = bc_m / max(1.0, bc_m.sum())
        centers = (np.arange(len(frac)) + 0.5) / len(frac)
        ax_f.fill_between(centers, 0.0, frac * 0.35, color=NPG_TEAL, alpha=0.18, zorder=1)
        ax_f.plot(centers, frac * 0.35, color=NPG_TEAL, lw=0.7, alpha=0.55, zorder=2)
    ax_f.set_xlim(0.0, 1.0)
    ax_f.set_ylim(0.0, 1.0)
    ax_f.set_xlabel("Predicted Flood Probability", fontsize=8.2)
    ax_f.set_ylabel("Empirical Flood Frequency", fontsize=8.2)
    ax_f.set_title("Validation-Calibrated Reliability (Total Water)", fontsize=8.2, fontweight="bold", pad=4)
    ax_f.grid(True, ls=":", lw=0.4, color=GRID_CRISP, zorder=0)
    ax_f.legend(loc="upper left", fontsize=7.7)
    add_panel_tag(ax_f, "f", x=-0.18, y=1.04, fontsize=10.2)

    # Shared model legend at top for panels (a)-(d)
    h_top = [plt.Line2D([0], [0], marker=mk, color=col, ls="", ms=5.8, label=lbl) for _, lbl, col, mk, _ in models_plot]
    fig.legend(handles=h_top, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 0.995), fontsize=7.8, frameon=True)

    save_nature_pdf(fig, FIG_DIR / "Fig12.pdf", dpi=400)
    print("[OK] Rendered Fig12.pdf", flush=True)


def main() -> int:
    render_fig04()
    render_fig09()
    render_fig11()
    render_fig12()
    return 0


if __name__ == "__main__":
    sys.exit(main())
