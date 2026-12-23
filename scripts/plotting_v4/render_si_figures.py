#!/usr/bin/env python3
"""Stage V4-4A: Render All 12 Supplementary Information Figures (FigS1–FigS12).

7 Imagery-Centric SI Figures:
  - FigS1: Cleanlab weak-label audit imagery (dropped suspect vs kept clean) + Scratch/All-2093/Cleanlab-2036 dot-intervals
  - FigS2: Thessaly Sep 06 pre-breach vs Sep 07 peak SAR forensics + breach-expansion map & levee zoom
  - FigS3: FABDEM vs Copernicus GLO-30 canopy elevation bias imagery (Bolivia 432776) + NDVI-vs-bias 2D hexbin
  - FigS4: P0-06 Causal pre-event vs retrospective WorldCover 2021 spatial error comparison + paired dot-intervals
  - FigS5: External E7 10 m zoomed shoreline forensics vs X-SAR (CSK) & Pléiades VHR vectors + 10/20 m BF1 dot-intervals
  - FigS6: Coastal (<5 m) vs Inland Flat (<0.2°) G4 vs T3_NoFlatMask spatial suppression maps
  - FigS7: Sub-pixel levee, dense riparian canopy, wind-brightened & turbid sheet-flow residual failure gallery

5 Non-Bar Diagnostic SI Figures:
  - FigS8: P0-01 Single-zero vs Dead double-zero 10-step gradient-norm trajectories + 3-seed learned γ & α
  - FigS9: Train+Val-only 333-chip sand-gate selectivity/leakage discrete heatmap + Validation temperature NLL/ECE curves
  - FigS10: E5a Raw σ0 vs cosine γ0_38° incidence-angle 2D hexbin regressions + angle-stratified dot-intervals
  - FigS11: OOD-113 & E7 half-violin raincloud distributions + LOEO min-max ΔIoU & 95% CI stability plot
  - FigS12: Measured 81-tile (2560x2560) BF16 wall-clock latency, throughput & VRAM Pareto bubble scatter (area ~ params)
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import torch

WORKSPACE_ROOT = Path("/mnt/e/rse_hydro_flood_mapping")
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from scripts.models_v2 import COV_V2_IDX
from scripts.plotting_v4.nature_style import (
    AUX_DIR,
    CHARCOAL,
    CMAP_HEAT_SEQ,
    CMAP_NPG_DIV,
    EXT_E7_DIR,
    FIG_DIR,
    FN_OMIS_HEX,
    FP_COMM_HEX,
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
    PRED_CACHE_V4,
    TABLES_DIR,
    TP_FLOOD_HEX,
    W2W_DIR,
    _hex_to_rgb01,
    add_geodesic_scalebar,
    add_metric_badge,
    add_panel_tag,
    compose_dual_confusion_rgb,
    compute_high_albedo_hillshade,
    confusion_legend_handles,
    despine_ax,
    format_latlon_ticks,
    get_chip_pred_prob,
    get_e7_pred_prob,
    get_w2w_pred_prob,
    load_ood_chip,
    make_bitemp_sar_rgb,
    make_s2_true_color,
    save_nature_pdf,
    setup_nature_style,
)


def _crop_bounds(bounds: np.ndarray, r0: int, r1: int, c0: int, c1: int, H: int, W: int) -> np.ndarray:
    lon0, lat0, lon1, lat1 = [float(x) for x in bounds]
    return np.array([
        lon0 + (c0 / W) * (lon1 - lon0),
        lat1 - (r1 / H) * (lat1 - lat0),
        lon0 + (c1 / W) * (lon1 - lon0),
        lat1 - (r0 / H) * (lat1 - lat0),
    ], dtype=np.float64)


def _get_causal_chip_prob(chip_id: str, mode: str = "s1_only") -> np.ndarray:
    """Cached 3-seed prediction of Ours_Full_Causal (P0-06 pre-event-only covariates)."""
    return get_chip_pred_prob(chip_id, "Ours_Full_Causal", mode)["prob"]


# ---------------------------------------------------------------------------
# FigS1: Cleanlab Weak Audit Imagery + Pretraining Isolation Dot-Intervals
# ---------------------------------------------------------------------------

def render_figS1() -> None:
    setup_nature_style(base_pt=8.4)
    weak_root = WORKSPACE_ROOT / "data" / "raw_v2" / "weakly_labeled"
    chips = [
        ("India_2328664",    "Dropped (Suspect)\nIndia 2328664",    "Issue 1.00 | S1-S2 0.47"),
        ("Nigeria_2087484",  "Dropped (Suspect)\nNigeria 2087484",  "Issue 1.00 | S1-S2 0.79"),
        ("Colombia_7908614", "Kept (Clean)\nColombia 7908614",      "Issue 0.00 | S1-S2 0.93"),
    ]

    fig = plt.figure(figsize=(8.8, 9.2))
    outer = gridspec.GridSpec(2, 1, height_ratios=[1.95, 0.95], hspace=0.30)
    top_gs = gridspec.GridSpecFromSubplotSpec(3, 3, subplot_spec=outer[0], wspace=0.10, hspace=0.28)
    col_titles = ["Weak S1 VV (dB)", "Weak S2 True-Color", "S1 Otsu vs. S2 Index Disagreement"]

    for r, (cid, rlbl, badge) in enumerate(chips):
        with rasterio.open(weak_root / "S1Weak" / f"{cid}_S1Weak.tif") as src:
            vv = src.read(1).astype(np.float32)
            b = np.array([src.bounds.left, src.bounds.bottom, src.bounds.right, src.bounds.top])
        with rasterio.open(weak_root / "S2Weak" / f"{cid}_S2Weak.tif") as src:
            s2 = src.read().astype(np.float32)
        with rasterio.open(weak_root / "S1OtsuLabelWeak" / f"{cid}_S1OtsuLabelWeak.tif") as src:
            l_s1 = src.read(1)
        with rasterio.open(weak_root / "S2IndexLabelWeak" / f"{cid}_S2IndexLabelWeak.tif") as src:
            l_s2 = src.read(1)

        # S2 RGB with clean neutral silver-gray NoData masking (#F1F5F9, zero jet-black blocks)
        s2_raw = np.stack([s2[3], s2[2], s2[1]], axis=-1)
        s2_inv = (~np.isfinite(s2_raw).all(axis=-1)) | ((s2_raw <= 1e-3).all(axis=-1))
        rgb = np.clip(np.where(s2_inv[:, :, None], 0.0, s2_raw) / 3000.0, 0.0, 1.0) ** (1.0 / 1.35)
        rgb[s2_inv] = _hex_to_rgb01("#F1F5F9")

        # S1 VV grayscale with clean neutral silver-gray NoData masking
        vv_inv = (~np.isfinite(vv)) | (np.abs(vv) < 1e-3) | (vv < -38.0) | (vv > 5.0)
        vv_n = np.clip((np.where(vv_inv, -24.0, vv) - (-24.0)) / 20.0, 0.0, 1.0)
        vv_rgb = np.repeat(vv_n[:, :, None], 3, axis=-1)
        vv_rgb[vv_inv] = _hex_to_rgb01("#F1F5F9")

        # Disagreement map
        dis = np.full((vv.shape[0], vv.shape[1], 3), 0.945, dtype=np.float32)
        valid = (l_s1 >= 0) & (l_s2 >= 0)
        both_w = valid & (l_s1 == 1) & (l_s2 == 1)
        s1_only = valid & (l_s1 == 1) & (l_s2 == 0)
        s2_only = valid & (l_s1 == 0) & (l_s2 == 1)
        dis[both_w] = _hex_to_rgb01(TP_FLOOD_HEX)
        dis[s1_only] = _hex_to_rgb01(FP_COMM_HEX)
        dis[s2_only] = _hex_to_rgb01(FN_OMIS_HEX)

        # Col 0: S1 VV
        ax0 = fig.add_subplot(top_gs[r, 0])
        ax0.imshow(vv_rgb, extent=[b[0], b[2], b[1], b[3]], origin="upper", interpolation="bilinear")
        ax0.set_ylabel(rlbl, fontsize=8.2, fontweight="bold")
        format_latlon_ticks(ax0, b, show_x=True, show_y=True, n_ticks=2, fontsize=8.0)
        add_geodesic_scalebar(ax0, b, loc="lower left", fontsize=8.1)
        if r == 0:
            ax0.set_title(col_titles[0], fontsize=8.5, fontweight="bold", pad=3)
            add_panel_tag(ax0, "a", inside=True, fontsize=9.8)

        # Col 1: S2 True-Color
        ax1 = fig.add_subplot(top_gs[r, 1])
        ax1.imshow(rgb, extent=[b[0], b[2], b[1], b[3]], origin="upper", interpolation="bilinear")
        format_latlon_ticks(ax1, b, show_x=True, show_y=False, n_ticks=2, fontsize=8.0)
        if r == 0:
            ax1.set_title(col_titles[1], fontsize=8.5, fontweight="bold", pad=3)

        # Col 2: S1 vs S2 Disagreement
        ax2 = fig.add_subplot(top_gs[r, 2])
        ax2.imshow(dis, extent=[b[0], b[2], b[1], b[3]], origin="upper", interpolation="nearest")
        format_latlon_ticks(ax2, b, show_x=True, show_y=False, n_ticks=2, fontsize=8.0)
        add_metric_badge(ax2, badge, loc="lower right", fontsize=8.0)
        if r == 0:
            ax2.set_title(col_titles[2], fontsize=8.5, fontweight="bold", pad=3)
            leg_h = [
                mpatches.Patch(facecolor=TP_FLOOD_HEX, edgecolor=CHARCOAL, lw=0.4, label="Agree Water"),
                mpatches.Patch(facecolor=FP_COMM_HEX, edgecolor=CHARCOAL, lw=0.4, label="S1 Only"),
                mpatches.Patch(facecolor=FN_OMIS_HEX, edgecolor=CHARCOAL, lw=0.4, label="S2 Only"),
            ]
            ax2.legend(handles=leg_h, loc="upper right", fontsize=7.9, frameon=True, facecolor="#FFFFFF", framealpha=0.92)

    # Bottom Row: Pretraining Isolation Cleveland Dot-Intervals (Temp IoU & Bare-Sand FPR)
    bot_gs = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], wspace=0.28)
    pdf = pd.read_csv(TABLES_DIR / "v4_2_e6_pretrain_isolation_summary.csv")
    regimes = [
        ("Pretrain_Scratch_0Weak",       "Scratch (0 Weak)"),
        ("Pretrain_Unfiltered_2093Weak", "All Weak (2,093)"),
        ("Pretrain_Cleanlab_2036Weak",   "Cleanlab (2,036)"),
    ]
    y_pos = np.arange(len(regimes))

    ax_b = fig.add_subplot(bot_gs[0])
    for m_idx, (mode, mlbl, col, mk, dy) in enumerate([
        ("s1_only", "SAR-Only", NPG_NAVY, "o", -0.14),
        ("s1_s2_cloud_filtered", "SAR + Optical", NPG_TEAL, "D", 0.14),
    ]):
        for i, (reg, _) in enumerate(regimes):
            sub = pdf[(pdf["regime"] == reg) & (pdf["mode"] == mode)]
            mu, sd = float(sub["pooled_temp_iou"].mean()), float(sub["pooled_temp_iou"].std())
            ax_b.errorbar(mu, y_pos[i] + dy, xerr=sd, fmt=mk, color=col, markersize=5.8,
                          elinewidth=1.2, capsize=2.4, label=mlbl if i == 0 else None)
            ax_b.text(mu + sd + 0.012, y_pos[i] + dy, f"{mu:.4f}", va="center", fontsize=8.1, color=col, fontweight="bold")
    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels([r[1] for r in regimes], fontsize=8.3)
    ax_b.invert_yaxis()
    ax_b.set_xlim(0.35, 0.84)
    ax_b.set_xlabel("OOD-113 Pooled Temporary-Flood IoU (3-Seed Mean ± SD)", fontsize=8.3)
    ax_b.set_title("Pretraining Isolation: Accuracy", fontsize=8.6, fontweight="bold")
    ax_b.grid(True, axis="x", color=GRID_CRISP, lw=0.6)
    ax_b.legend(loc="center", fontsize=8.0, frameon=True, facecolor="#FFFFFF")
    despine_ax(ax_b)
    add_panel_tag(ax_b, "b", x=-0.16, y=1.08, inside=False, fontsize=9.8)

    ax_c = fig.add_subplot(bot_gs[1])
    for m_idx, (mode, mlbl, col, mk, dy) in enumerate([
        ("s1_only", "SAR-Only", NPG_VERMILION, "o", -0.14),
        ("s1_s2_cloud_filtered", "SAR + Optical", NPG_OCHRE, "D", 0.14),
    ]):
        for i, (reg, _) in enumerate(regimes):
            sub = pdf[(pdf["regime"] == reg) & (pdf["mode"] == mode)]
            mu = float(sub["bare_sand_v4_fpr"].mean()) * 100.0
            sd = float(sub["bare_sand_v4_fpr"].std()) * 100.0
            ax_c.errorbar(mu, y_pos[i] + dy, xerr=sd, fmt=mk, color=col, markersize=5.8,
                          elinewidth=1.2, capsize=2.4, label=mlbl if i == 0 else None)
            ax_c.text(mu + sd + 0.15, y_pos[i] + dy, f"{mu:.2f}%", va="center", fontsize=8.1, color=col, fontweight="bold")
    ax_c.set_yticks(y_pos)
    ax_c.set_yticklabels(["", "", ""])
    ax_c.invert_yaxis()
    ax_c.set_xlim(-0.3, 5.9)
    ax_c.set_xlabel("Dark Bare-Sand Commission FPR (%)", fontsize=8.3)
    ax_c.set_title("Pretraining Isolation: Sand FPR", fontsize=8.6, fontweight="bold")
    ax_c.grid(True, axis="x", color=GRID_CRISP, lw=0.6)
    ax_c.legend(loc="lower right", fontsize=8.0, frameon=True, facecolor="#FFFFFF")
    despine_ax(ax_c)
    add_panel_tag(ax_c, "c", x=-0.10, y=1.08, inside=False, fontsize=9.8)

    fig.subplots_adjust(left=0.14, right=0.98, top=0.955, bottom=0.065)
    save_nature_pdf(fig, FIG_DIR / "FigS1.pdf", dpi=400)
    print("[OK] Rendered FigS1.pdf", flush=True)


# ---------------------------------------------------------------------------
# FigS2: Thessaly Sep 06 Pre-Breach vs Sep 07 Peak SAR Forensics
# ---------------------------------------------------------------------------

def render_figS2() -> None:
    setup_nature_style(base_pt=8.4)
    with np.load(AUX_DIR / "thessaly_20230906_desc.npz") as z06:
        vv06 = z06["post_vv"].astype(np.float32)
        pre06 = z06["pre_vv"].astype(np.float32)
    with np.load(W2W_DIR / "W2W_Crop_Thessaly_EMSR692.npz") as z07:
        vv07_hi = z07["s1_post"][0].astype(np.float32)
        pre07_hi = z07["covariates_v2"][COV_V2_IDX["s1_pre_vv"]].astype(np.float32)
        emsr_hi = z07["emsr_flood_mask"] > 0
        b = z07["bounds"]

    # Match (512, 512) grid of Sep 06 cached raster
    vv07 = vv07_hi[::5, ::5]
    pre07 = pre07_hi[::5, ::5]
    emsr = emsr_hi[::5, ::5]
    H, W = vv07.shape
    rgb06 = make_bitemp_sar_rgb(pre06, vv06)
    rgb07 = make_bitemp_sar_rgb(pre07, vv07)
    surge_dv = np.clip(vv07 - vv06, -10.0, 4.0)

    # Zoomed Pinios levee breach zone (on 512x512 grid)
    r0, r1, c0, c1 = 100, 228, 120, 248
    zb = _crop_bounds(b, r0, r1, c0, c1, H, W)

    fig = plt.figure(figsize=(8.0, 5.8))
    gs = gridspec.GridSpec(2, 3, height_ratios=[1.15, 0.95], wspace=0.16, hspace=0.30)

    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.imshow(rgb06, extent=[b[0], b[2], b[1], b[3]], origin="upper", interpolation="bilinear")
    ax_a.set_title("Sep 06 (DESC, Pre-Breach)\nBi-Temp SAR", fontsize=8.5, fontweight="bold", pad=3)
    format_latlon_ticks(ax_a, b, show_x=True, show_y=True, n_ticks=2, fontsize=8.2)
    add_geodesic_scalebar(ax_a, b, loc="lower left", fontsize=8.2)
    add_panel_tag(ax_a, "a", inside=True, fontsize=9.8)

    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.imshow(rgb07, extent=[b[0], b[2], b[1], b[3]], origin="upper", interpolation="bilinear")
    ax_b.contour(emsr.astype(np.float32), levels=[0.5], extent=[b[0], b[2], b[1], b[3]],
                 origin="upper", colors=["#00E5FF"], linewidths=0.7)
    ax_b.add_patch(mpatches.Rectangle((zb[0], zb[1]), zb[2]-zb[0], zb[3]-zb[1], lw=1.1, ec="#FFFFFF", fc="none"))
    ax_b.set_title("Sep 07 (ASC#102, Peak Flood)\n+ EMSR692 Contour", fontsize=8.5, fontweight="bold", pad=3)
    format_latlon_ticks(ax_b, b, show_x=True, show_y=False, n_ticks=2, fontsize=8.2)
    add_panel_tag(ax_b, "b", inside=True, fontsize=9.8)

    ax_c = fig.add_subplot(gs[0, 2])
    im_c = ax_c.imshow(surge_dv, cmap=CMAP_NPG_DIV, vmin=-8.0, vmax=8.0,
                       extent=[b[0], b[2], b[1], b[3]], origin="upper", interpolation="bilinear")
    ax_c.set_title("24-h Levee Breach Surge\n(Sep 07 − Sep 06 ΔVV)", fontsize=8.5, fontweight="bold", pad=3)
    format_latlon_ticks(ax_c, b, show_x=True, show_y=False, n_ticks=2, fontsize=8.2)
    add_panel_tag(ax_c, "c", inside=True, fontsize=9.8)
    cb = fig.colorbar(im_c, ax=ax_c, fraction=0.044, pad=0.02, shrink=0.84)
    cb.set_label("ΔVV (dB)", fontsize=8.1)
    cb.ax.tick_params(labelsize=8.0)

    # Bottom row: Zoomed Pinios levee breach (Sep 06 vs Sep 07) + ΔVV distribution density
    ax_d = fig.add_subplot(gs[1, 0])
    ax_d.imshow(rgb06[r0:r1, c0:c1], extent=[zb[0], zb[2], zb[1], zb[3]], origin="upper", interpolation="bilinear")
    ax_d.set_title("Zoom: Sep 06 (Intact Levee)", fontsize=8.4, fontweight="bold", pad=3)
    format_latlon_ticks(ax_d, zb, show_x=True, show_y=True, n_ticks=2, fontsize=8.1)
    add_geodesic_scalebar(ax_d, zb, loc="lower left", fontsize=8.1)
    add_panel_tag(ax_d, "d", inside=True, fontsize=9.8)

    ax_e = fig.add_subplot(gs[1, 1])
    ax_e.imshow(rgb07[r0:r1, c0:c1], extent=[zb[0], zb[2], zb[1], zb[3]], origin="upper", interpolation="bilinear")
    ax_e.contour(emsr[r0:r1, c0:c1].astype(np.float32), levels=[0.5], extent=[zb[0], zb[2], zb[1], zb[3]],
                 origin="upper", colors=["#00E5FF"], linewidths=0.8)
    ax_e.set_title("Zoom: Sep 07 (Breach Inundation)", fontsize=8.4, fontweight="bold", pad=3)
    format_latlon_ticks(ax_e, zb, show_x=True, show_y=False, n_ticks=2, fontsize=8.1)
    add_panel_tag(ax_e, "e", inside=True, fontsize=9.8)

    ax_f = fig.add_subplot(gs[1, 2])
    rng = np.random.default_rng(42)
    f_vals = (vv07 - vv06)[emsr]
    d_vals = (vv07 - vv06)[~emsr]
    f_vals = f_vals[np.isfinite(f_vals)]
    d_vals = d_vals[np.isfinite(d_vals)]
    bins = np.linspace(-12, 6, 48)
    ax_f.hist(d_vals[rng.choice(len(d_vals), min(80000, len(d_vals)), replace=False)],
              bins=bins, density=True, histtype="stepfilled", color=NPG_SLATE, alpha=0.35, edgecolor=NPG_SLATE, lw=1.2, label="Non-Flooded Land")
    ax_f.hist(f_vals[rng.choice(len(f_vals), min(80000, len(f_vals)), replace=False)],
              bins=bins, density=True, histtype="stepfilled", color=TP_FLOOD_HEX, alpha=0.45, edgecolor=NPG_NAVY, lw=1.3, label="EMSR692 Flooded")
    ax_f.axvline(0.0, color=CHARCOAL, lw=0.8, ls="--")
    ax_f.set_xlabel("Sep 07 − Sep 06 ΔVV (dB)", fontsize=8.3)
    ax_f.set_ylabel("Pixel Density", fontsize=8.3)
    ax_f.set_title("24-h Backscatter Drop Density", fontsize=8.4, fontweight="bold", pad=3)
    ax_f.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="#FFFFFF")
    despine_ax(ax_f)
    add_panel_tag(ax_f, "f", x=-0.16, y=1.06, inside=False, fontsize=9.8)

    fig.subplots_adjust(left=0.08, right=0.98, top=0.93, bottom=0.08)
    save_nature_pdf(fig, FIG_DIR / "FigS2.pdf", dpi=400)
    print("[OK] Rendered FigS2.pdf", flush=True)


# ---------------------------------------------------------------------------
# FigS3: FABDEM vs Copernicus GLO-30 Canopy Elevation Bias Imagery
# ---------------------------------------------------------------------------

def render_figS3() -> None:
    setup_nature_style(base_pt=8.4)
    d = load_ood_chip("Bolivia_432776")
    with np.load(AUX_DIR / "bolivia_432776_glo30.npz") as zg:
        glo30 = zg["glo30_m"].astype(np.float32)
    b = d["bounds"]
    fabdem = d["covariates_v2"][COV_V2_IDX["elevation_m"]]
    hand = d["covariates_v2"][COV_V2_IDX["hand_m"]]
    ndvi = d["covariates_v2"][COV_V2_IDX["ndvi_pre"]]
    diff_m = glo30 - fabdem
    s2_rgb = make_s2_true_color(d["s2"], d["s2_cloud_prob"], d["s2_valid_mask"])

    fig = plt.figure(figsize=(8.0, 7.2))
    gs = gridspec.GridSpec(2, 2, wspace=0.38, hspace=0.30)

    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.imshow(s2_rgb, extent=[b[0], b[2], b[1], b[3]], origin="upper", interpolation="bilinear")
    ax_a.set_title("S2 Riparian Forest (Bolivia 432776)", fontsize=8.6, fontweight="bold", pad=4)
    format_latlon_ticks(ax_a, b, show_x=True, show_y=True, n_ticks=2, fontsize=8.2)
    add_geodesic_scalebar(ax_a, b, loc="lower left", fontsize=8.2)
    add_panel_tag(ax_a, "a", inside=True, fontsize=9.8)

    ax_b = fig.add_subplot(gs[0, 1])
    im_b = ax_b.imshow(np.clip(diff_m, -2.0, 22.0), cmap=CMAP_HEAT_SEQ, vmin=0.0, vmax=20.0,
                       extent=[b[0], b[2], b[1], b[3]], origin="upper", interpolation="bilinear")
    ax_b.set_title("GLO-30 − FABDEM Canopy Bias (m)", fontsize=8.6, fontweight="bold", pad=4)
    format_latlon_ticks(ax_b, b, show_x=True, show_y=True, n_ticks=2, fontsize=8.2)
    add_metric_badge(ax_b, f"P95: +{np.nanpercentile(diff_m, 95):.1f} m", loc="lower right", fontsize=8.2)
    add_panel_tag(ax_b, "b", inside=True, fontsize=9.8)
    cb1 = fig.colorbar(im_b, ax=ax_b, fraction=0.046, pad=0.025, shrink=0.86)
    cb1.set_label("Δz (m)", fontsize=8.2)
    cb1.ax.tick_params(labelsize=8.1)

    ax_c = fig.add_subplot(gs[1, 0])
    im_c = ax_c.imshow(np.clip(hand, 0.0, 15.0), cmap="YlGnBu_r", vmin=0.0, vmax=15.0,
                       extent=[b[0], b[2], b[1], b[3]], origin="upper", interpolation="bilinear")
    ax_c.set_title("Bare-Earth HAND (MERIT / FABDEM)", fontsize=8.6, fontweight="bold", pad=4)
    format_latlon_ticks(ax_c, b, show_x=True, show_y=True, n_ticks=2, fontsize=8.2)
    add_panel_tag(ax_c, "c", inside=True, fontsize=9.8)
    cb2 = fig.colorbar(im_c, ax=ax_c, fraction=0.046, pad=0.025, shrink=0.86)
    cb2.set_label("HAND (m)", fontsize=8.2)
    cb2.ax.tick_params(labelsize=8.1)

    ax_d = fig.add_subplot(gs[1, 1])
    m_fin = np.isfinite(ndvi) & np.isfinite(diff_m) & (ndvi > -0.15) & (ndvi < 0.90) & (diff_m > -3) & (diff_m < 24)
    hb = ax_d.hexbin(ndvi[m_fin], diff_m[m_fin], gridsize=34, extent=(-0.15, 0.90, -3.0, 24.0), cmap="Blues", mincnt=5, bins="log")
    edges = np.linspace(0.0, 0.85, 10)
    bx, by = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = m_fin & (ndvi >= lo) & (ndvi < hi)
        if sel.sum() > 50:
            bx.append(0.5 * (lo + hi))
            by.append(float(np.median(diff_m[sel])))
    ax_d.plot(bx, by, "o-", color=NPG_VERMILION, lw=1.6, markersize=4.5, label="Binned Median")
    ax_d.axhline(0.0, color=CHARCOAL, lw=0.7, ls="--")
    ax_d.set_xlim(-0.15, 0.90)
    ax_d.set_ylim(-3.0, 17.5)
    ax_d.set_xlabel("Pre-Event NDVI", fontsize=8.4)
    ax_d.set_ylabel("GLO-30 − FABDEM (m)", fontsize=8.4)
    ax_d.set_title("Canopy Bias vs. NDVI", fontsize=8.6, fontweight="bold", pad=4)
    ax_d.legend(loc="upper left", fontsize=8.2, frameon=True, facecolor="#FFFFFF")
    despine_ax(ax_d)
    add_panel_tag(ax_d, "d", x=-0.16, y=1.06, inside=False, fontsize=9.8)

    fig.subplots_adjust(left=0.09, right=0.91, top=0.94, bottom=0.08)
    save_nature_pdf(fig, FIG_DIR / "FigS3.pdf", dpi=400, pad_inches=0.16)
    print("[OK] Rendered FigS3.pdf", flush=True)


# ---------------------------------------------------------------------------
# FigS4: P0-06 Causal Pre-Event vs Retrospective WorldCover 2021 Forensics
# ---------------------------------------------------------------------------

def render_figS4() -> None:
    setup_nature_style(base_pt=8.4)
    cdf = pd.read_csv(TABLES_DIR / "v4_p0_06_causal_ablation_summary.csv")
    edf = pd.read_csv(TABLES_DIR / "v4_p0_06_causal_era5_comparison.csv")

    fig = plt.figure(figsize=(7.95, 7.6))
    outer = gridspec.GridSpec(2, 1, height_ratios=[1.42, 0.95], hspace=0.30)
    top_gs = gridspec.GridSpecFromSubplotSpec(2, 3, subplot_spec=outer[0], wspace=0.14, hspace=0.28)

    for r, (cid, rlbl) in enumerate([("Somalia_970508", "Somalia 970508\n(Hyper-Arid)"), ("Bolivia_432776", "Bolivia 432776\n(Forested)") ]):
        d = load_ood_chip(cid)
        b = d["bounds"]
        elev = d["covariates_v2"][COV_V2_IDX["elevation_m"]]
        perm = d["jrc_occ"] >= 80
        valid = (d["label"] >= 0) & (~perm)
        gt = (d["label"] == 1) & (~perm)

        p_pub = get_chip_pred_prob(cid, "Ours_Full_Published", "s1_only")["prob"]
        p_cau = _get_causal_chip_prob(cid, "s1_only")
        diff_p = np.abs(p_cau - p_pub)

        ax0 = fig.add_subplot(top_gs[r, 0])
        ax0.imshow(compose_dual_confusion_rgb(p_pub >= 0.50, gt, valid, elev, perm),
                   extent=[b[0], b[2], b[1], b[3]], origin="upper", interpolation="bilinear")
        ax0.set_ylabel(rlbl, fontsize=8.2, fontweight="bold")
        format_latlon_ticks(ax0, b, show_x=True, show_y=True, n_ticks=2, fontsize=8.2)
        add_geodesic_scalebar(ax0, b, loc="lower left", fontsize=8.2)
        if r == 0:
            ax0.set_title("Published (With WorldCover)", fontsize=8.5, fontweight="bold", pad=3)
            add_panel_tag(ax0, "a", inside=True, fontsize=9.8)

        ax1 = fig.add_subplot(top_gs[r, 1])
        ax1.imshow(compose_dual_confusion_rgb(p_cau >= 0.50, gt, valid, elev, perm),
                   extent=[b[0], b[2], b[1], b[3]], origin="upper", interpolation="bilinear")
        format_latlon_ticks(ax1, b, show_x=True, show_y=False, n_ticks=2, fontsize=8.2)
        if r == 0:
            ax1.set_title("Causal Pre-Event Only (No WC21)", fontsize=8.5, fontweight="bold", pad=3)

        ax2 = fig.add_subplot(top_gs[r, 2])
        im2 = ax2.imshow(np.clip(diff_p, 0.0, 0.5), cmap=CMAP_HEAT_SEQ, vmin=0.0, vmax=0.5,
                         extent=[b[0], b[2], b[1], b[3]], origin="upper", interpolation="bilinear")
        format_latlon_ticks(ax2, b, show_x=True, show_y=False, n_ticks=2, fontsize=8.2)
        add_metric_badge(ax2, f"Mean $|\\Delta P|$ = {diff_p[valid].mean():.3f}", loc="lower right", fontsize=8.2)
        if r == 0:
            ax2.set_title("$|P_{\\mathrm{causal}} - P_{\\mathrm{published}}|$", fontsize=8.5, fontweight="bold", pad=3)
            cb = fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.02, shrink=0.82)
            cb.set_label("|ΔP|", fontsize=8.0)
            cb.ax.tick_params(labelsize=8.0)

    # Bottom: Causal vs Published Dot-Intervals + Causal vs Retro ERA5 SM Percentile Parity
    bot_gs = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], wspace=0.28)

    ax_b = fig.add_subplot(bot_gs[0])
    v_specs = [
        ("Ours_Full_Retrospective",    "Published (With WC21)"),
        ("Ours_Full_InferStripped",    "Infer-Stripped (No WC21)"),
        ("Ours_Full_Causal_Retrained", "Causal Retrained"),
    ]
    yp = np.arange(len(v_specs))
    for m_idx, (mode, mlbl, col, mk, dy) in enumerate([
        ("s1_only", "SAR-Only", NPG_NAVY, "o", -0.14),
        ("s1_s2_cloud_filtered", "SAR + Optical", NPG_TEAL, "D", 0.14),
    ]):
        for i, (var, _) in enumerate(v_specs):
            sub = cdf[(cdf["variant"] == var) & (cdf["mode"] == mode)]
            if len(sub):
                mu, sd = float(sub["temp_iou_mean"].iloc[0]), float(sub["temp_iou_sd"].iloc[0])
                ax_b.errorbar(mu, yp[i] + dy, xerr=sd, fmt=mk, color=col, markersize=5.8,
                              elinewidth=1.2, capsize=2.4, label=mlbl if i == 0 else None)
                ax_b.text(mu + sd + 0.012, yp[i] + dy, f"{mu:.4f}", va="center", fontsize=8.3, color=col, fontweight="bold")
    ax_b.set_yticks(yp)
    ax_b.set_yticklabels([v[1] for v in v_specs], fontsize=8.4)
    ax_b.set_ylim(2.95, -0.45)
    ax_b.set_xlim(0.38, 0.87)
    ax_b.set_xlabel("OOD-113 Temporary-Flood IoU (Mean ± SD)", fontsize=8.4)
    ax_b.set_title("Causal vs. Published Accuracy Parity", fontsize=8.6, fontweight="bold")
    ax_b.grid(True, axis="x", color=GRID_CRISP, lw=0.6)
    ax_b.legend(loc="lower center", ncol=2, fontsize=8.0, frameon=True, facecolor="#FFFFFF")
    despine_ax(ax_b)
    add_panel_tag(ax_b, "b", x=-0.18, y=1.08, inside=False, fontsize=9.8)

    ax_c = fig.add_subplot(bot_gs[1])
    x_ret = edf["retro_2015_2024_sm_pct"].values
    y_cau = edf["causal_pre_event_sm_pct"].values
    ax_c.plot([0, 1], [0, 1], color=CHARCOAL, lw=0.8, ls="--", label="1:1 Parity")
    for idx, row in edf.iterrows():
        col = NPG_VERMILION if row["dataset"] == "W2W" else NPG_NAVY
        ax_c.scatter(row["retro_2015_2024_sm_pct"], row["causal_pre_event_sm_pct"], s=44, color=col, edgecolor="#FFFFFF", lw=0.6, zorder=4)
    ax_c.set_xlim(-0.03, 1.03)
    ax_c.set_ylim(-0.03, 1.03)
    ax_c.set_xlabel("Retrospective 2015–2024 ERA5 SM Percentile", fontsize=8.2)
    ax_c.set_ylabel("Strict Pre-Event Causal SM Percentile", fontsize=8.2)
    r_val = float(np.corrcoef(x_ret, y_cau)[0, 1])
    mae = float(np.mean(np.abs(x_ret - y_cau)))
    ax_c.set_title(f"ERA5 Causal Climatology Audit (r = {r_val:.3f})", fontsize=8.5, fontweight="bold")
    add_metric_badge(ax_c, f"MAE = {mae:.3f} (n = {len(edf)} events)", loc="lower right", fontsize=8.0)
    ax_c.grid(True, color=GRID_CRISP, lw=0.6)
    despine_ax(ax_c)
    add_panel_tag(ax_c, "c", x=-0.16, y=1.08, inside=False, fontsize=9.8)

    fig.legend(handles=confusion_legend_handles(include_perm=True), loc="lower center", ncol=5,
               frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=8.0, bbox_to_anchor=(0.5, 0.004))
    fig.subplots_adjust(left=0.22, right=0.91, top=0.95, bottom=0.085)
    save_nature_pdf(fig, FIG_DIR / "FigS4.pdf", dpi=400, pad_inches=0.16)
    print("[OK] Rendered FigS4.pdf", flush=True)


# ---------------------------------------------------------------------------
# FigS5: External E7 10 m Shoreline Forensics (X-SAR & Pléiades VHR) + BF1
# ---------------------------------------------------------------------------

def render_figS5() -> None:
    setup_nature_style(base_pt=8.4)
    e7s = pd.read_csv(TABLES_DIR / "v4_3_e7_summary.csv")
    e7s = e7s[e7s["event_subset"] == "ALL_8_EVENTS"]

    cases = [
        ("E7_Mozambique_EMSR663", "Mozambique\n(Pléiades VHR)", (256, 768, 256, 768)),
        ("E7_Italy_EMSR664",      "Italy\n(CSK X-SAR)",           (256, 768, 200, 712)),
        ("E7_Germany_EMSR712",    "Germany\n(CSK X-SAR)",         (200, 712, 256, 768)),
    ]

    fig = plt.figure(figsize=(8.8, 9.2))
    outer = gridspec.GridSpec(2, 1, height_ratios=[2.00, 0.95], hspace=0.28)
    top_gs = gridspec.GridSpecFromSubplotSpec(3, 4, subplot_spec=outer[0], wspace=0.09, hspace=0.28)
    col_titles = ["S2 + CEMS VHR/X-SAR", "SAR-ADFI (1-yr)", "ConvNeXt (SAR+S2)", "HydroFloodNet (#1 10m BF1)"]

    for r, (ev_id, rlbl, (r0, r1, c0, c1)) in enumerate(cases):
        with np.load(EXT_E7_DIR / f"{ev_id}.npz") as z:
            s2_rgb = make_s2_true_color(z["s2_post"], z["s2_cloud_prob"], z["s2_valid_mask"])
            elev = z["covariates_v2"][COV_V2_IDX["elevation_m"]]
            emsr = z["emsr_label"]
            perm = z["jrc_occ"] >= 80
            b = z["bounds"]
        zb = _crop_bounds(b, r0, r1, c0, c1, 1024, 1024)
        valid = (emsr >= 0) & (~perm)
        gt = emsr == 1
        p_adfi = get_e7_pred_prob(ev_id, "SAR_ADFI_CD_HAND", "s1_only") >= 0.50
        p_cnx = get_e7_pred_prob(ev_id, "D3_ConvNeXt_UPerNet", "s1_s2_cloud_filtered") >= 0.50
        p_ours = get_e7_pred_prob(ev_id, "Ours_Full_Published", "s1_s2_cloud_filtered") >= 0.50

        imgs = [
            (s2_rgb[r0:r1, c0:c1], gt[r0:r1, c0:c1]),
            (compose_dual_confusion_rgb(p_adfi, gt, valid, elev, perm)[r0:r1, c0:c1], None),
            (compose_dual_confusion_rgb(p_cnx, gt, valid, elev, perm)[r0:r1, c0:c1], None),
            (compose_dual_confusion_rgb(p_ours, gt, valid, elev, perm)[r0:r1, c0:c1], None),
        ]
        for c, (im, mask) in enumerate(imgs):
            ax = fig.add_subplot(top_gs[r, c])
            ax.imshow(im, extent=[zb[0], zb[2], zb[1], zb[3]], origin="upper", interpolation="bilinear")
            if mask is not None:
                ax.contour(mask.astype(np.float32), levels=[0.5], extent=[zb[0], zb[2], zb[1], zb[3]],
                           origin="upper", colors=["#00E5FF"], linewidths=0.85)
            if r == 0:
                ax.set_title(col_titles[c], fontsize=8.3, fontweight="bold", pad=3)
            if c == 0:
                ax.set_ylabel(rlbl, fontsize=8.2, fontweight="bold")
                format_latlon_ticks(ax, zb, show_x=True, show_y=True, n_ticks=2, fontsize=8.0)
                add_geodesic_scalebar(ax, zb, loc="lower left", fontsize=8.1)
                if r == 0:
                    add_panel_tag(ax, "a", inside=True, fontsize=9.8)
            else:
                format_latlon_ticks(ax, zb, show_x=True, show_y=False, n_ticks=2, fontsize=8.0)

    # Bottom: Multimodal 10 m & 20 m Boundary F1 Cleveland Dot-Intervals on E7
    ax_b = fig.add_subplot(outer[1])
    mm = e7s[e7s["mode"] == "s1_s2_cloud_filtered"].copy()
    mdls = ["Ours_Full_Published", "G0_NoGraph", "D1_ResUNet_Pre", "G1_Unconditional_U1",
            "D3_ConvNeXt_UPerNet", "D2_SegFormer_B2", "D4_RS_Foundation", "Opt2_S2_SegFormer_B2"]
    yp = np.arange(len(mdls))
    for i, m in enumerate(mdls):
        sub = mm[mm["model"] == m]
        if len(sub) == 0:
            continue
        b10, s10 = float(sub["bf1_tmp_10m_macro_mean"].iloc[0]), float(sub["bf1_tmp_10m_macro_std"].iloc[0])
        b20, s20 = float(sub["bf1_tmp_20m_macro_mean"].iloc[0]), float(sub["bf1_tmp_20m_macro_std"].iloc[0])
        ax_b.errorbar(b10, yp[i] - 0.14, xerr=s10, fmt="o", color=NPG_NAVY, markersize=5.6, elinewidth=1.1, capsize=2.2,
                      label="10 m Boundary F1 (1 px)" if i == 0 else None)
        ax_b.errorbar(b20, yp[i] + 0.14, xerr=s20, fmt="D", color=NPG_TEAL, markersize=5.2, elinewidth=1.1, capsize=2.2,
                      label="20 m Boundary F1 (2 px)" if i == 0 else None)
        if m == "Ours_Full_Published":
            ax_b.text(b10 + s10 + 0.008, yp[i] - 0.14, f"{b10:.4f} (#1)", va="center", fontsize=8.1, fontweight="bold", color=NPG_NAVY)
            ax_b.text(b20 + s20 + 0.008, yp[i] + 0.14, f"{b20:.4f}", va="center", fontsize=8.1, fontweight="bold", color=NPG_TEAL)
    ax_b.set_yticks(yp)
    ax_b.set_yticklabels([MODEL_DISPLAY.get(m, m) for m in mdls], fontsize=8.2)
    ax_b.invert_yaxis()
    ax_b.set_xlim(0.15, 0.44)
    ax_b.set_xlabel("External E7 Event-Macro Multimodal Boundary F1 (3-Seed Mean ± SD)", fontsize=8.3)
    ax_b.set_title("10 m & 20 m Shoreline Preservation Across Independent VHR / X-SAR CEMS Vectors", fontsize=8.6, fontweight="bold")
    ax_b.grid(True, axis="x", color=GRID_CRISP, lw=0.6)
    ax_b.legend(loc="lower right", fontsize=8.1, frameon=True, facecolor="#FFFFFF")
    despine_ax(ax_b)
    add_panel_tag(ax_b, "b", x=-0.12, y=1.08, inside=False, fontsize=9.8)

    fig.legend(handles=confusion_legend_handles(include_perm=True), loc="lower center", ncol=5,
               frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=8.0, bbox_to_anchor=(0.5, 0.004))
    fig.subplots_adjust(left=0.20, right=0.97, top=0.95, bottom=0.075)
    save_nature_pdf(fig, FIG_DIR / "FigS5.pdf", dpi=400, pad_inches=0.16)
    print("[OK] Rendered FigS5.pdf", flush=True)


# ---------------------------------------------------------------------------
# FigS6: Coastal (<5 m) vs Inland Flat (<0.2°) G4 vs T3_NoFlatMask Spatial Maps
# ---------------------------------------------------------------------------

def render_figS6() -> None:
    setup_nature_style(base_pt=8.4)
    cases = [
        ("Sri-Lanka_534068", "Coastal (<5 m)\nSri Lanka 534068", "G4 0.533 vs T3 0.408"),
        ("Spain_3285448",    "Coastal Margin\nSpain 3285448",    "G4 0.703 vs T3 0.616"),
        ("Bolivia_290290",   "Inland Flat (<0.2°)\nBolivia 290290", "G4 0.503 vs T3 0.459"),
    ]
    fig = plt.figure(figsize=(8.8, 8.1))
    gs = gridspec.GridSpec(3, 4, wspace=0.10, hspace=0.28)
    titles = ["Bi-Temp SAR + Mask Zone", "T3 (No Coastal/Flat Mask)", "G4 (Masked Graph)", "$|P_{\\mathrm{G4}} - P_{\\mathrm{T3}}|$ Shift"]

    for r, (cid, rlbl, badge) in enumerate(cases):
        d = load_ood_chip(cid)
        b = d["bounds"]
        elev = d["covariates_v2"][COV_V2_IDX["elevation_m"]]
        slope = d["covariates_v2"][COV_V2_IDX["slope_deg"]]
        perm = d["jrc_occ"] >= 80
        valid = (d["label"] >= 0) & (~perm)
        gt = (d["label"] == 1) & (~perm)
        sar_rgb = make_bitemp_sar_rgb(d["covariates_v2"][COV_V2_IDX["s1_pre_vv"]], d["s1"][0])

        p_g4 = get_chip_pred_prob(cid, "G4_Full_Reliability", "s1_only")["prob"]
        p_t3 = get_chip_pred_prob(cid, "T3_NoFlatMask", "s1_only")["prob"]
        diff = np.abs(p_g4 - p_t3)
        flat_mask = (elev < 5.0) | (slope < 0.2)

        ax0 = fig.add_subplot(gs[r, 0])
        ax0.imshow(sar_rgb, extent=[b[0], b[2], b[1], b[3]], origin="upper", interpolation="bilinear")
        ax0.contour(flat_mask.astype(np.float32), levels=[0.5], extent=[b[0], b[2], b[1], b[3]],
                    origin="upper", colors=["#F59E0B"], linewidths=0.7)
        ax0.set_ylabel(rlbl, fontsize=8.2, fontweight="bold")
        format_latlon_ticks(ax0, b, show_x=True, show_y=True, n_ticks=2, fontsize=8.0)
        add_geodesic_scalebar(ax0, b, loc="lower left", fontsize=8.1)
        if r == 0:
            ax0.set_title(titles[0], fontsize=8.3, fontweight="bold", pad=3)
            add_panel_tag(ax0, "a", inside=True, fontsize=9.8)

        ax1 = fig.add_subplot(gs[r, 1])
        ax1.imshow(compose_dual_confusion_rgb(p_t3 >= 0.50, gt, valid, elev, perm),
                   extent=[b[0], b[2], b[1], b[3]], origin="upper", interpolation="bilinear")
        format_latlon_ticks(ax1, b, show_x=True, show_y=False, n_ticks=2, fontsize=8.0)
        if r == 0:
            ax1.set_title(titles[1], fontsize=8.3, fontweight="bold", pad=3)

        ax2 = fig.add_subplot(gs[r, 2])
        ax2.imshow(compose_dual_confusion_rgb(p_g4 >= 0.50, gt, valid, elev, perm),
                   extent=[b[0], b[2], b[1], b[3]], origin="upper", interpolation="bilinear")
        format_latlon_ticks(ax2, b, show_x=True, show_y=False, n_ticks=2, fontsize=8.0)
        add_metric_badge(ax2, badge, loc="lower right", fontsize=8.0)
        if r == 0:
            ax2.set_title(titles[2], fontsize=8.3, fontweight="bold", pad=3)

        ax3 = fig.add_subplot(gs[r, 3])
        im3 = ax3.imshow(np.clip(diff, 0.0, 0.5), cmap=CMAP_HEAT_SEQ, vmin=0.0, vmax=0.5,
                         extent=[b[0], b[2], b[1], b[3]], origin="upper", interpolation="bilinear")
        format_latlon_ticks(ax3, b, show_x=True, show_y=False, n_ticks=2, fontsize=8.0)
        if r == 0:
            ax3.set_title(titles[3], fontsize=8.3, fontweight="bold", pad=3)
            cb = fig.colorbar(im3, ax=ax3, fraction=0.046, pad=0.02, shrink=0.82)
            cb.set_label("|ΔP|", fontsize=8.0)
            cb.ax.tick_params(labelsize=8.0)

    fig.legend(handles=confusion_legend_handles(include_perm=True), loc="lower center", ncol=5,
               frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=8.0, bbox_to_anchor=(0.5, 0.005))
    fig.subplots_adjust(left=0.15, right=0.91, top=0.95, bottom=0.08)
    save_nature_pdf(fig, FIG_DIR / "FigS6.pdf", dpi=400, pad_inches=0.16)
    print("[OK] Rendered FigS6.pdf", flush=True)


# ---------------------------------------------------------------------------
# FigS7: Sub-Pixel Levee, Dense Canopy, Wind & Turbid Sheet-Flow Failure Gallery
# ---------------------------------------------------------------------------

def render_figS7() -> None:
    setup_nature_style(base_pt=8.4)
    cases = [
        ("Bolivia_242570",   "Dense Riparian Canopy\n(C-Band Attenuation)", (128, 384, 128, 384), "s1_only"),
        ("Spain_2523247",    "Sub-Pixel Levee Berm\n(10 m Mixed Pixels)",   (100, 356, 150, 406), "s1_s2_cloud_filtered"),
        ("Sri-Lanka_916628", "Wind-Roughened Water\n(Cyclone Mora +dB)",    (128, 384, 128, 384), "s1_only"),
        ("Somalia_970508",   "Residual Dark Wadi\n(Low-HAND Sand Edge)",    (128, 384, 128, 384), "s1_only"),
    ]
    fig = plt.figure(figsize=(8.8, 9.4))
    gs = gridspec.GridSpec(4, 3, wspace=0.10, hspace=0.28)
    titles = ["Zoomed Bi-Temp SAR (2.56 km)", "Zoomed S2 Reference", "HydroFloodNet Residual Errors"]

    for r, (cid, rlbl, (r0, r1, c0, c1), mode) in enumerate(cases):
        d = load_ood_chip(cid)
        b = d["bounds"]
        zb = _crop_bounds(b, r0, r1, c0, c1, 512, 512)
        elev = d["covariates_v2"][COV_V2_IDX["elevation_m"]]
        perm = d["jrc_occ"] >= 80
        valid = (d["label"] >= 0) & (~perm)
        gt = (d["label"] == 1) & (~perm)

        sar_rgb = make_bitemp_sar_rgb(d["covariates_v2"][COV_V2_IDX["s1_pre_vv"]], d["s1"][0])[r0:r1, c0:c1]
        s2_rgb = make_s2_true_color(d["s2"], d["s2_cloud_prob"], d["s2_valid_mask"])[r0:r1, c0:c1]
        prob = get_chip_pred_prob(cid, "Ours_Full_Published", mode)["prob"]
        conf = compose_dual_confusion_rgb(prob >= 0.50, gt, valid, elev, perm)[r0:r1, c0:c1]

        for c, img in enumerate([sar_rgb, s2_rgb, conf]):
            ax = fig.add_subplot(gs[r, c])
            ax.imshow(img, extent=[zb[0], zb[2], zb[1], zb[3]], origin="upper", interpolation="bilinear")
            if r == 0:
                ax.set_title(titles[c], fontsize=8.4, fontweight="bold", pad=3)
            if c == 0:
                ax.set_ylabel(rlbl, fontsize=8.1, fontweight="bold")
                format_latlon_ticks(ax, zb, show_x=True, show_y=True, n_ticks=2, fontsize=8.0)
                add_geodesic_scalebar(ax, zb, loc="lower left", fontsize=8.0)
                add_panel_tag(ax, chr(ord("a") + r), inside=True, fontsize=9.6)
            else:
                format_latlon_ticks(ax, zb, show_x=True, show_y=False, n_ticks=2, fontsize=8.0)

    fig.legend(handles=confusion_legend_handles(include_perm=True), loc="lower center", ncol=5,
               frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=8.0, bbox_to_anchor=(0.5, 0.005))
    fig.subplots_adjust(left=0.16, right=0.98, top=0.955, bottom=0.075)
    save_nature_pdf(fig, FIG_DIR / "FigS7.pdf", dpi=400)
    print("[OK] Rendered FigS7.pdf", flush=True)


# ---------------------------------------------------------------------------
# FigS8: P0-01 Single-Zero vs Dead Double-Zero 10-Step Gradient Trajectories
# ---------------------------------------------------------------------------

def render_figS8() -> None:
    setup_nature_style(base_pt=8.4)
    gt = pd.read_csv(TABLES_DIR / "v4_p0_01_grad_trajectory.csv")
    ck = pd.read_csv(TABLES_DIR / "v4_p0_01_ckpt_audit.csv")

    fig = plt.figure(figsize=(8.2, 6.0))
    gs = gridspec.GridSpec(2, 2, wspace=0.30, hspace=0.36)

    modes = sorted(gt["init_mode"].unique())
    single_m = [m for m in modes if "single" in m.lower() or "code" in m.lower()][0]
    double_m = [m for m in modes if m != single_m][0]

    # (a) ||∇graph_core|| log trajectory
    ax_a = fig.add_subplot(gs[0, 0])
    for m, col, ls, lbl in [
        (single_m, NPG_NAVY, "-", "Single-Zero ($W_{\\mathrm{out}}=0, \\gamma_0=0.50$)"),
        (double_m, NPG_VERMILION, "--", "Dead Double-Zero ($W_{\\mathrm{out}}=0, \\gamma_0=0$)"),
    ]:
        sub = gt[gt["init_mode"] == m].groupby("step")["grad_graph_core"].mean()
        ax_a.plot(sub.index, np.maximum(sub.values, 1e-12), color=col, ls=ls, lw=1.8, marker="o", ms=4.0, label=lbl)
    ax_a.set_yscale("log")
    ax_a.set_ylim(1e-13, 1.0)
    ax_a.set_yticks([1e-12, 1e-9, 1e-6, 1e-3, 1.0])
    ax_a.set_yticklabels(["$10^{-12}$", "$10^{-9}$", "$10^{-6}$", "$10^{-3}$", "$10^{0}$"], fontsize=8.2)
    ax_a.set_xlabel("Optimization Step", fontsize=8.4)
    ax_a.set_ylabel("Graph Core Gradient Norm ($L_2$)", fontsize=8.4)
    ax_a.set_title("Step-0 Gradient Liveness Audit", fontsize=8.6, fontweight="bold")
    ax_a.grid(True, color=GRID_CRISP, lw=0.6)
    ax_a.legend(loc="center right", fontsize=8.0, frameon=True, facecolor="#FFFFFF")
    despine_ax(ax_a)
    add_panel_tag(ax_a, "a", x=-0.16, y=1.08, inside=False, fontsize=9.8)

    # (b) max|Δℓ_fused| residual activation over 10 steps
    ax_b = fig.add_subplot(gs[0, 1])
    for m, col, ls, lbl in [
        (single_m, NPG_TEAL, "-", "Single-Zero (Active)"),
        (double_m, NPG_VERMILION, "--", "Double-Zero (Dead Saddle)"),
    ]:
        sub = gt[gt["init_mode"] == m].groupby("step")["max_abs_delta_fused"].mean()
        ax_b.plot(sub.index, np.maximum(sub.values, 1e-12), color=col, ls=ls, lw=1.8, marker="D", ms=4.0, label=lbl)
    ax_b.set_yscale("log")
    ax_b.set_ylim(1e-13, 10.0)
    ax_b.set_yticks([1e-12, 1e-9, 1e-6, 1e-3, 1.0])
    ax_b.set_yticklabels(["$10^{-12}$", "$10^{-9}$", "$10^{-6}$", "$10^{-3}$", "$10^{0}$"], fontsize=8.2)
    ax_b.set_xlabel("Optimization Step", fontsize=8.4)
    ax_b.set_ylabel("Max Residual Logit Shift max|Δℓ|", fontsize=8.4)
    ax_b.set_title("Graph Residual Emergence (Steps 0–9)", fontsize=8.6, fontweight="bold")
    ax_b.grid(True, color=GRID_CRISP, lw=0.6)
    ax_b.legend(loc="center right", fontsize=8.1, frameon=True, facecolor="#FFFFFF")
    despine_ax(ax_b)
    add_panel_tag(ax_b, "b", x=-0.16, y=1.08, inside=False, fontsize=9.8)

    # (c) 3-Seed Learned γ trajectory (Init -> Best Ckpt; drop NaN mid-epochs)
    ax_c = fig.add_subplot(gs[1, 0])
    cols_sd = [NPG_NAVY, NPG_TEAL, NPG_OCHRE]
    for idx, (_, row) in enumerate(ck.iterrows()):
        ys = [float(row["init_gamma_code"]), float(row["best_gamma_ckpt"])]
        ax_c.plot([0, 1], ys, "o-", color=cols_sd[idx % 3], lw=1.8, ms=6.0,
                  label=f"Seed {int(row['seed'])} (Best Ep {int(row['best_epoch'])}: {ys[1]:.3f})")
    ax_c.set_xticks([0, 1])
    ax_c.set_xticklabels(["Init (Step 0)", "Best Checkpoint"], fontsize=8.3)
    ax_c.set_xlim(-0.25, 1.25)
    ax_c.set_ylabel("Learned Residual Scale γ", fontsize=8.4)
    ax_c.set_title("3-Seed Convergence of Graph Scale γ", fontsize=8.6, fontweight="bold")
    ax_c.grid(True, color=GRID_CRISP, lw=0.6)
    ax_c.legend(loc="lower right", fontsize=8.1, frameon=True, facecolor="#FFFFFF")
    despine_ax(ax_c)
    add_panel_tag(ax_c, "c", x=-0.16, y=1.08, inside=False, fontsize=9.8)

    # (d) Learned Multi-Scale Anisotropic Attention α (Dot-Interval across 3 seeds)
    ax_d = fig.add_subplot(gs[1, 1])
    alpha_cols = [("alpha_s4_l0", "40 m L0"), ("alpha_s4_l1", "40 m L1"),
                  ("alpha_s8_l0", "80 m L0"), ("alpha_s8_l1", "80 m L1"), ("alpha_s16_l0", "160 m L0")]
    yp = np.arange(len(alpha_cols))
    for i, (ac, albl) in enumerate(alpha_cols):
        vals = ck[ac].values
        ax_d.errorbar(float(np.mean(vals)), yp[i], xerr=float(np.std(vals)), fmt="o",
                      color=NPG_NAVY, ms=6.0, elinewidth=1.3, capsize=2.5, zorder=4)
        for v in vals:
            ax_d.scatter(v, yp[i], s=18, color=NPG_CERULEAN, edgecolor=CHARCOAL, lw=0.4, zorder=5)
    ax_d.set_yticks(yp)
    ax_d.set_yticklabels([a[1] for a in alpha_cols], fontsize=8.3)
    ax_d.invert_yaxis()
    ax_d.set_xlabel("Learned Potential Sensitivity α (3 Seeds)", fontsize=8.4)
    ax_d.set_title("Multi-Scale Terrain-Potential Weights", fontsize=8.6, fontweight="bold")
    ax_d.grid(True, axis="x", color=GRID_CRISP, lw=0.6)
    despine_ax(ax_d)
    add_panel_tag(ax_d, "d", x=-0.16, y=1.08, inside=False, fontsize=9.8)

    fig.subplots_adjust(left=0.11, right=0.97, top=0.93, bottom=0.10)
    save_nature_pdf(fig, FIG_DIR / "FigS8.pdf", dpi=400)
    print("[OK] Rendered FigS8.pdf", flush=True)


# ---------------------------------------------------------------------------
# FigS9: Train+Val 333-Chip Sand Gate Heatmap + Validation Temperature NLL Curves
# ---------------------------------------------------------------------------

def render_figS9() -> None:
    setup_nature_style(base_pt=8.4)
    sg = pd.read_csv(TABLES_DIR / "v4_2_e4_sand_sensitivity_trainval.csv")
    sg = sg[sg["split_scope"].astype(str).str.contains("train_val|TRAIN_VAL|333", case=False, regex=True)]
    if len(sg) == 0:
        sg = pd.read_csv(TABLES_DIR / "v4_2_e4_sand_sensitivity_trainval.csv")
        sg = sg[sg["split_scope"] == sg["split_scope"].unique()[0]]
    tc = pd.read_csv(TABLES_DIR / "v2_val_temp_curves.csv")

    fig = plt.figure(figsize=(8.2, 5.0))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.15, 1.0], wspace=0.44)

    # (a) Discrete annotated Train+Val Sand Gate Selectivity & Temp-Flood Leakage Heatmap
    ax_a = fig.add_subplot(gs[0])
    piv_sel = sg.pivot_table(index="hand_thresh_m", columns="pre_vv_thresh_db", values="selectivity_score_temp", aggfunc="mean")
    piv_lkg = sg.pivot_table(index="hand_thresh_m", columns="pre_vv_thresh_db", values="temp_flood_leakage_mean", aggfunc="mean")
    im = ax_a.imshow(piv_sel.values, cmap=CMAP_HEAT_SEQ, aspect="auto", interpolation="nearest")
    for r in range(piv_sel.shape[0]):
        for c in range(piv_sel.shape[1]):
            sv = piv_sel.values[r, c]
            lv = piv_lkg.values[r, c] * 100.0
            txt_col = "#FFFFFF" if sv > (np.nanmin(piv_sel.values) + 0.55 * (np.nanmax(piv_sel.values) - np.nanmin(piv_sel.values))) else INK_DARK
            is_opt = (abs(piv_sel.index[r] - 10.0) < 0.1) and (abs(piv_sel.columns[c] - (-16.5)) < 0.1)
            ax_a.text(c, r, f"{sv:.2f}\n({lv:.2f}%)", ha="center", va="center", fontsize=7.8,
                      fontweight="bold" if is_opt else "normal", color=txt_col)
            if is_opt:
                ax_a.add_patch(mpatches.Rectangle((c - 0.48, r - 0.48), 0.96, 0.96, lw=1.8, ec="#00E5FF", fc="none", zorder=5))
    ax_a.set_xticks(range(len(piv_sel.columns)))
    ax_a.set_xticklabels([f"{v:.1f}" for v in piv_sel.columns], fontsize=8.1)
    ax_a.set_yticks(range(len(piv_sel.index)))
    ax_a.set_yticklabels([f"{v:.0f} m" for v in piv_sel.index], fontsize=8.1)
    ax_a.set_xlabel("Pre-Event Backscatter Threshold $\\mathrm{VV}_{\\mathrm{pre}}$ (dB)", fontsize=8.4)
    ax_a.set_ylabel("HAND Threshold (m)", fontsize=8.4)
    ax_a.set_title("Train+Val (333 Chips) Sand-Gate Grid\nSelectivity Score (Temp-Flood Leakage %)", fontsize=8.5, fontweight="bold")
    cb = fig.colorbar(im, ax=ax_a, fraction=0.046, pad=0.02)
    cb.set_label("Selectivity Score", fontsize=8.1)
    cb.ax.tick_params(labelsize=8.0)
    add_panel_tag(ax_a, "a", x=-0.16, y=1.08, inside=False, fontsize=9.8)

    # (b) Validation-Only Scalar Temperature Scaling NLL Curves (3 Seeds)
    ax_b = fig.add_subplot(gs[1])
    sub_tc = tc[tc["model"] == "Ours_Full"]
    for mode, col, mlbl in [
        ("s1_only", NPG_NAVY, "SAR-Only ($T_{\\mathrm{SAR}}$)"),
        ("s1_s2_cloud_filtered", NPG_TEAL, "SAR + Optical ($T_{\\mathrm{MM}}$)"),
    ]:
        sm = sub_tc[sub_tc["mode"] == mode]
        grp = sm.groupby("temperature")["val_nll"].agg(["mean", "std"]).reset_index()
        ax_b.plot(grp["temperature"], grp["mean"], color=col, lw=1.8, label=mlbl)
        ax_b.fill_between(grp["temperature"], grp["mean"] - grp["std"], grp["mean"] + grp["std"], color=col, alpha=0.18)
        idx_min = int(grp["mean"].idxmin())
        t_opt, nll_opt = float(grp.loc[idx_min, "temperature"]), float(grp.loc[idx_min, "mean"])
        ax_b.scatter([t_opt], [nll_opt], s=55, color=col, marker="*", edgecolor="#FFFFFF", lw=0.6, zorder=5)
        ax_b.annotate(f"T* = {t_opt:.2f}", xy=(t_opt, nll_opt), xytext=(t_opt + 0.18, nll_opt + 0.012),
                      fontsize=8.1, fontweight="bold", color=col,
                      arrowprops=dict(arrowstyle="->", color=col, lw=0.9))
    ax_b.axvline(1.0, color=CHARCOAL, lw=0.8, ls="--", label="Uncalibrated (T = 1.0)")
    ax_b.set_xlabel("Scalar Temperature T (Fitted Strictly on 58 Val Chips)", fontsize=8.3)
    ax_b.set_ylabel("Validation Negative Log-Likelihood (NLL)", fontsize=8.3)
    ax_b.set_title("Validation-Only Temperature Calibration", fontsize=8.5, fontweight="bold")
    ax_b.grid(True, color=GRID_CRISP, lw=0.6)
    ax_b.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="#FFFFFF")
    despine_ax(ax_b)
    add_panel_tag(ax_b, "b", x=-0.16, y=1.08, inside=False, fontsize=9.8)

    fig.subplots_adjust(left=0.09, right=0.97, top=0.87, bottom=0.14)
    save_nature_pdf(fig, FIG_DIR / "FigS9.pdf", dpi=400)
    print("[OK] Rendered FigS9.pdf", flush=True)


# ---------------------------------------------------------------------------
# FigS10: E5a Raw σ0 vs Cosine γ0_38° Incidence-Angle Audit
# ---------------------------------------------------------------------------

def render_figS10() -> None:
    setup_nature_style(base_pt=8.4)
    ang_aud = pd.read_csv(TABLES_DIR / "v4_2_e5_radiometric_angle_audit.csv")
    ang_st = pd.read_csv(TABLES_DIR / "v4_2_e5_angle_stratified.csv")

    # Extract real OOD-113 angle vs VV pixels for hexbin density
    rng = np.random.default_rng(42)
    ood_ids = sorted(pd.read_csv(TABLES_DIR / "v4_2_e2_e3_per_chip.csv")["chip_id"].unique().tolist())
    th_f, vv_f, gam_f = [], [], []
    th_b, vv_b, gam_b = [], [], []
    for cid in ood_ids[::2]:
        d = load_ood_chip(cid)
        th = d["covariates_v2"][COV_V2_IDX["s1_angle"]]
        vv = d["s1"][0]
        gam = vv - 10.0 * np.log10(np.cos(np.deg2rad(np.clip(th, 20.0, 55.0))) / np.cos(np.deg2rad(38.0)))
        lbl = d["label"]
        perm = d["jrc_occ"] >= 80
        wc_bare = d["covariates_v2"][COV_V2_IDX["wc_bare_sparse"]]
        m_fl = (lbl == 1) & (~perm) & np.isfinite(vv) & (th > 25) & (th < 47)
        m_ba = (lbl == 0) & (wc_bare > 0.5) & np.isfinite(vv) & (th > 25) & (th < 47)
        if m_fl.sum() > 20:
            idx = rng.choice(np.where(m_fl.ravel())[0], min(600, int(m_fl.sum())), replace=False)
            th_f.append(th.ravel()[idx]); vv_f.append(vv.ravel()[idx]); gam_f.append(gam.ravel()[idx])
        if m_ba.sum() > 20:
            idx = rng.choice(np.where(m_ba.ravel())[0], min(600, int(m_ba.sum())), replace=False)
            th_b.append(th.ravel()[idx]); vv_b.append(vv.ravel()[idx]); gam_b.append(gam.ravel()[idx])
    th_f, vv_f, gam_f = np.concatenate(th_f), np.concatenate(vv_f), np.concatenate(gam_f)

    fig = plt.figure(figsize=(8.2, 6.0))
    gs = gridspec.GridSpec(2, 2, wspace=0.28, hspace=0.36)

    # (a) Raw σ0 vs Incidence Angle (Temp Flood)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.hexbin(th_f, vv_f, gridsize=30, extent=(28.5, 46.5, -26.0, -6.0), cmap="Blues", mincnt=3, bins="log")
    sl, ic = np.polyfit(th_f, vv_f, 1)
    xs = np.linspace(29, 46, 50)
    ax_a.plot(xs, sl * xs + ic, color=NPG_VERMILION, lw=1.8, label=f"Slope = {sl:.3f} dB/°")
    ax_a.set_xlim(28.5, 46.5)
    ax_a.set_ylim(-26.0, -6.0)
    ax_a.set_xlabel("Incidence Angle θ (°)", fontsize=8.4)
    ax_a.set_ylabel("Raw σ⁰ (VV, dB)", fontsize=8.4)
    ax_a.set_title("Temporary Flood: Raw σ⁰ vs. Angle", fontsize=8.5, fontweight="bold")
    ax_a.legend(loc="upper right", fontsize=8.1, frameon=True, facecolor="#FFFFFF")
    despine_ax(ax_a)
    add_panel_tag(ax_a, "a", x=-0.16, y=1.08, inside=False, fontsize=9.8)

    # (b) Cosine-normalized γ0-38° vs Incidence Angle (Temp Flood)
    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.hexbin(th_f, gam_f, gridsize=30, extent=(28.5, 46.5, -26.0, -6.0), cmap="Greens", mincnt=3, bins="log")
    sl2, ic2 = np.polyfit(th_f, gam_f, 1)
    ax_b.plot(xs, sl2 * xs + ic2, color=NPG_NAVY, lw=1.8, label=f"Slope = {sl2:.3f} dB/°")
    ax_b.set_xlim(28.5, 46.5)
    ax_b.set_ylim(-26.0, -6.0)
    ax_b.set_xlabel("Incidence Angle θ (°)", fontsize=8.4)
    ax_b.set_ylabel("Cosine γ⁰ (38° Ref, VV dB)", fontsize=8.4)
    ax_b.set_title("Temporary Flood: Cosine γ⁰ (38°) vs. Angle", fontsize=8.5, fontweight="bold")
    ax_b.legend(loc="upper right", fontsize=8.1, frameon=True, facecolor="#FFFFFF")
    despine_ax(ax_b)
    add_panel_tag(ax_b, "b", x=-0.16, y=1.08, inside=False, fontsize=9.8)

    # (c) Residual Slope Comparison Across Surface Classes (Cleveland Dot Plot, ZERO bars)
    ax_c = fig.add_subplot(gs[1, 0])
    a446 = ang_aud[(ang_aud["scope"] == "ALL_446") & (ang_aud["polarization"] == "VV")]
    classes = [("perm_water", "Permanent Water"), ("temp_flood", "Temporary Flood"), ("bare_sparse", "Bare / Sand")]
    yp = np.arange(len(classes))
    for i, (cls, _) in enumerate(classes):
        r_raw = a446[(a446["surface_class"] == cls) & (a446["radiometry"] == "raw_sigma0")]["slope_db_per_deg"].iloc[0]
        r_gam = a446[(a446["surface_class"] == cls) & (a446["radiometry"] == "cosine_gamma0_38")]["slope_db_per_deg"].iloc[0]
        ax_c.plot([r_raw, r_gam], [yp[i], yp[i]], color="#94A3B8", lw=1.3, zorder=2)
        ax_c.scatter(r_raw, yp[i], s=48, color=NPG_VERMILION, marker="o", zorder=4, label="Raw σ⁰" if i == 0 else None)
        ax_c.scatter(r_gam, yp[i], s=48, color=NPG_TEAL, marker="D", zorder=4, label="Cosine γ⁰ (38°)" if i == 0 else None)
    ax_c.axvline(0.0, color=CHARCOAL, lw=0.8, ls="--")
    ax_c.set_yticks(yp)
    ax_c.set_yticklabels([c[1] for c in classes], fontsize=8.3)
    ax_c.invert_yaxis()
    ax_c.set_xlabel("VV Backscatter Angle Slope (dB / deg)", fontsize=8.4)
    ax_c.set_title("Residual Incidence-Angle Slopes (446 Chips)", fontsize=8.5, fontweight="bold")
    ax_c.grid(True, axis="x", color=GRID_CRISP, lw=0.6)
    ax_c.legend(loc="lower left", fontsize=8.1, frameon=True, facecolor="#FFFFFF")
    despine_ax(ax_c)
    add_panel_tag(ax_c, "c", x=-0.16, y=1.08, inside=False, fontsize=9.8)

    # (d) Downstream Angle-Stratified Temp-Flood IoU (Disconnected Point-Whisker, naturally ordered)
    ax_d = fig.add_subplot(gs[1, 1])
    s1_a = ang_st[ang_st["mode"] == "s1_only"]
    bins_order = ["<35deg", "35-40deg", ">=40deg"]
    bins_pretty = ["< 35°", "35°–40°", "≥ 40°"]
    x_pos = np.arange(len(bins_order))
    vars_check = [("E5_RawSigma0", "Raw σ⁰ (No Norm)", NPG_VERMILION, "o"),
                  ("Ref_Matched_A3", "Cosine γ⁰ (38° Norm)", NPG_NAVY, "D")]
    for v_idx, (var, vlbl, col, mk) in enumerate(vars_check):
        dx = -0.14 if v_idx == 0 else 0.14
        for b_idx, ab in enumerate(bins_order):
            sub = s1_a[(s1_a["variant"] == var) & (s1_a["angle_bin"] == ab)]
            if len(sub):
                mu, sd = float(sub["temp_flood_iou"].mean()), float(sub["temp_flood_iou"].std())
                ax_d.errorbar(x_pos[b_idx] + dx, mu, yerr=sd, fmt=mk, color=col,
                              ms=5.8, elinewidth=1.2, capsize=2.4, label=vlbl if b_idx == 0 else None)
    ax_d.set_xticks(x_pos)
    ax_d.set_xticklabels(bins_pretty, fontsize=8.3)
    ax_d.set_ylabel("SAR-Only Temporary-Flood IoU", fontsize=8.4)
    ax_d.set_title("Incidence-Angle Stratified Accuracy", fontsize=8.5, fontweight="bold")
    ax_d.grid(True, axis="y", color=GRID_CRISP, lw=0.6)
    ax_d.legend(loc="center right", fontsize=8.1, frameon=True, facecolor="#FFFFFF")
    despine_ax(ax_d)
    add_panel_tag(ax_d, "d", x=-0.16, y=1.08, inside=False, fontsize=9.8)

    fig.subplots_adjust(left=0.11, right=0.97, top=0.93, bottom=0.10)
    save_nature_pdf(fig, FIG_DIR / "FigS10.pdf", dpi=400)
    print("[OK] Rendered FigS10.pdf", flush=True)


# ---------------------------------------------------------------------------
# FigS11: Half-Violin Raincloud Distributions + LOEO Min-Max ΔIoU Stability
# ---------------------------------------------------------------------------

def render_figS11() -> None:
    setup_nature_style(base_pt=8.4)
    pc = pd.read_csv(TABLES_DIR / "v4_2_e2_e3_per_chip.csv")
    ht = pd.read_csv(TABLES_DIR / "v4_3_hypothesis_tests.csv")
    e7p = pd.read_csv(TABLES_DIR / "v4_3_e7_per_event.csv")

    fig = plt.figure(figsize=(8.6, 6.2))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.0, 1.05], wspace=0.62)

    # (a) Half-Violin + Jittered Raincloud per-chip Temp-Flood IoU by OOD Event
    ax_a = fig.add_subplot(gs[0])
    events = ["Bolivia", "Somalia", "Spain", "Sri-Lanka"]
    rng = np.random.default_rng(42)
    sub_s1 = pc[(pc["variant"] == "Ours_Full_Published") & (pc["mode"] == "s1_only")].groupby(["chip_id", "event"])["tmp_iou"].mean().reset_index()
    sub_mm = pc[(pc["variant"] == "Ours_Full_Published") & (pc["mode"] == "s1_s2_cloud_filtered")].groupby(["chip_id", "event"])["tmp_iou"].mean().reset_index()

    for idx, ev in enumerate(events):
        for s_idx, (df_m, col, dy, lbl) in enumerate([
            (sub_s1, NPG_NAVY, -0.18, "SAR-Only"),
            (sub_mm, NPG_TEAL, 0.18, "SAR + Optical"),
        ]):
            vals = df_m[df_m["event"] == ev]["tmp_iou"].dropna().values
            if len(vals) < 3:
                continue
            vp = ax_a.violinplot([vals], positions=[idx + dy], vert=False, widths=0.28, showextrema=False)
            for body in vp["bodies"]:
                # Clip to upper half for raincloud aesthetic
                m_c = np.mean(body.get_paths()[0].vertices[:, 1])
                body.get_paths()[0].vertices[:, 1] = np.clip(body.get_paths()[0].vertices[:, 1], idx + dy, idx + dy + 0.20)
                body.set_facecolor(col)
                body.set_edgecolor(col)
                body.set_alpha(0.32)
            jitter = rng.uniform(-0.07, -0.01, size=len(vals))
            ax_a.scatter(vals, idx + dy + jitter, s=11, color=col, alpha=0.65, edgecolor="none",
                         label=lbl if idx == 0 else None)
            ax_a.scatter([np.median(vals)], [idx + dy], s=38, color=col, edgecolor="#FFFFFF", lw=0.7, zorder=5)

    ax_a.set_yticks(range(len(events)))
    ax_a.set_yticklabels(events, fontsize=8.3, fontweight="bold")
    ax_a.invert_yaxis()
    ax_a.set_xlim(-0.03, 1.03)
    ax_a.set_xlabel("Per-Chip Temporary-Flood IoU (HydroFloodNet)", fontsize=8.3)
    ax_a.set_title("OOD-113 Raincloud Distributions", fontsize=8.6, fontweight="bold")
    ax_a.grid(True, axis="x", color=GRID_CRISP, lw=0.6)
    ax_a.legend(loc="lower left", fontsize=8.0, frameon=True, facecolor="#FFFFFF")
    despine_ax(ax_a)
    add_panel_tag(ax_a, "a", x=-0.16, y=1.06, inside=False, fontsize=9.8)

    # (b) LOEO Min-Max ΔIoU Range + 95% Block-Bootstrap CI Forest Plot
    ax_b = fig.add_subplot(gs[1])
    h_sub = ht[ht["task"].astype(str).str.contains("temp", case=False)].head(10).reset_index(drop=True)
    yp = np.arange(len(h_sub))
    ax_b.axvline(0.0, color=CHARCOAL, lw=0.9, ls="--", zorder=1)
    lbls = []
    for i, row in h_sub.iterrows():
        pt = float(row["delta_pooled_point"])
        lo_ci, hi_ci = float(row["delta_pooled_ci95_lo"]), float(row["delta_pooled_ci95_hi"])
        lo_ev, hi_ev = float(row["loeo_delta_pooled_min"]), float(row["loeo_delta_pooled_max"])
        col = NPG_NAVY if pt >= 0 else NPG_VERMILION
        # LOEO min-max wide translucent bar
        ax_b.plot([lo_ev, hi_ev], [yp[i], yp[i]], color=NPG_OCHRE, lw=4.2, alpha=0.45, solid_capstyle="round",
                  label="LOEO Min–Max Range" if i == 0 else None, zorder=2)
        # 95% Bootstrap CI whisker
        ax_b.plot([lo_ci, hi_ci], [yp[i], yp[i]], color=col, lw=1.6, zorder=3,
                  label="95% Block-Bootstrap CI" if i == 0 else None)
        ax_b.scatter([pt], [yp[i]], s=42, color=col, edgecolor="#FFFFFF", lw=0.6, zorder=4)
        short_map = {
            "G4_Full_Reliability": "G4", "G3_VarianceOnly": "G3", "G1_Unconditional_U1": "G1(U=1)",
            "G0_NoGraph": "G0", "Ours_Full_Published": "HFN", "T1_Isotropic_Graph": "Iso",
            "T2_Permuted_D8": "PermD8", "T3_NoFlatMask": "NoMask", "E4_Sand_Only": "SandGate",
            "E4_Canopy_Only": "CanopyGate", "E4_No_Gates": "NoGates",
        }
        ma = short_map.get(row["model_a"], MODEL_DISPLAY.get(row["model_a"], row["model_a"]))
        mb = short_map.get(row["model_b"], MODEL_DISPLAY.get(row["model_b"], row["model_b"]))
        md_tag = "SAR" if row["mode"] == "s1_only" else "MM"
        lbls.append(f"{ma} − {mb} ({md_tag})")
    ax_b.set_yticks(yp)
    ax_b.set_yticklabels(lbls, fontsize=8.2)
    ax_b.invert_yaxis()
    ax_b.set_xlabel("Paired ΔIoU (Point Estimate, 95% CI & LOEO Min–Max)", fontsize=8.3)
    ax_b.set_title("Leave-One-Event-Out (LOEO) Stability Audit", fontsize=8.6, fontweight="bold")
    ax_b.grid(True, axis="x", color=GRID_CRISP, lw=0.6)
    ax_b.legend(loc="lower right", fontsize=7.9, frameon=True, facecolor="#FFFFFF")
    despine_ax(ax_b)
    add_panel_tag(ax_b, "b", x=-0.16, y=1.06, inside=False, fontsize=9.8)

    fig.subplots_adjust(left=0.11, right=0.98, top=0.91, bottom=0.11)
    save_nature_pdf(fig, FIG_DIR / "FigS11.pdf", dpi=400)
    print("[OK] Rendered FigS11.pdf", flush=True)


# ---------------------------------------------------------------------------
# FigS12: Measured 81-Tile Latency, Throughput & VRAM Pareto Bubble Scatter
# ---------------------------------------------------------------------------

def render_figS12() -> None:
    setup_nature_style(base_pt=8.4)
    lat = pd.read_csv(TABLES_DIR / "v4_3_w2w_latency_audit.csv")
    led = pd.read_csv(TABLES_DIR / "v4_3_master_stats_ledger.csv")
    ood = led[(led["dataset"] == "Sen1Floods11_OOD113") & (led["family"] == "V2_Benchmark_P0_04")]
    lat_to_led = {"Ours_Full_Published": "Ours_Full", "G0_NoGraph": "Ours_A3"}

    fig = plt.figure(figsize=(8.2, 4.8))
    gs = gridspec.GridSpec(1, 2, wspace=0.30)

    # (a) Accuracy vs 81-Tile Wall-Clock Latency Pareto Bubble Scatter (bs=4 across models, area ~ params)
    ax_a = fig.add_subplot(gs[0])
    b4 = lat[lat["batch_size"] == 4].copy()
    for _, row in b4.iterrows():
        mid = row["model_id"]
        led_mid = lat_to_led.get(mid, mid)
        mode = row["mode"]
        sub_acc = ood[(ood["model"] == led_mid) & (ood["mode"] == mode)]
        if len(sub_acc) == 0:
            continue
        acc = float(sub_acc["temp_pooled_iou_mean"].iloc[0])
        sec = float(row["total_p50_ms"]) / 1000.0
        n_m = float(row["n_params_m"])
        col = MODEL_COLORS.get(led_mid, MODEL_COLORS.get(mid, NPG_NAVY))
        mk = "o" if mode == "s1_only" else "D"
        ax_a.scatter(sec, acc, s=n_m * 4.2, color=col, marker=mk, alpha=0.82, edgecolor=CHARCOAL, lw=0.8, zorder=4)
        short = MODEL_DISPLAY.get(led_mid, mid).replace(" (117M)", "").replace("ConvNeXt-UPerNet", "ConvNeXt").replace("No-Graph Base", "No-Graph")
        mtag = "SAR" if mode == "s1_only" else "MM"
        # Explicit non-overlapping (tx, ty, ha) placements with crisp leader lines
        placed = {
            ("Ours_Full_Published", "s1_s2_cloud_filtered"): (4.40, 0.805, "center"),
            ("G0_NoGraph",          "s1_s2_cloud_filtered"): (3.92, 0.692, "left"),
            ("D2_SegFormer_B2",     "s1_s2_cloud_filtered"): (1.92, 0.772, "left"),
            ("D3_ConvNeXt_UPerNet", "s1_s2_cloud_filtered"): (1.78, 0.680, "left"),
            ("D4_RS_Foundation",    "s1_s2_cloud_filtered"): (2.28, 0.610, "left"),
            ("Ours_Full_Published", "s1_only"):              (3.15, 0.482, "left"),
            ("G0_NoGraph",          "s1_only"):              (2.55, 0.525, "left"),
            ("D2_SegFormer_B2",     "s1_only"):              (1.10, 0.495, "left"),
            ("D3_ConvNeXt_UPerNet", "s1_only"):              (0.70, 0.365, "left"),
            ("D4_RS_Foundation",    "s1_only"):              (1.98, 0.376, "left"),
        }
        tx, ty, ha = placed.get((mid, mode), (sec + 0.15, acc + 0.02, "left"))
        ax_a.annotate(
            f"{short} ({mtag})\n{n_m:.0f}M | {sec:.2f}s",
            xy=(sec, acc), xytext=(tx, ty), fontsize=7.6,
            va="center", ha=ha, color=INK_DARK,
            fontweight="bold" if mid == "Ours_Full_Published" else "normal",
            bbox=dict(boxstyle="round,pad=0.10", facecolor="#FFFFFF", edgecolor="none", alpha=0.85),
            arrowprops=dict(arrowstyle="-", color="#64748B", lw=0.65, shrinkA=1, shrinkB=5),
            zorder=6,
        )

    ax_a.set_xlim(0.55, 5.45)
    ax_a.set_ylim(0.35, 0.83)
    ax_a.set_xlabel("81-Tile (2560 × 2560, 654.5 km²) P50 Latency (s)", fontsize=8.3)
    ax_a.set_ylabel("OOD-113 Pooled Temporary-Flood IoU", fontsize=8.3)
    ax_a.set_title("Accuracy–Latency Pareto (Area Scaled to Params)", fontsize=8.4, fontweight="bold")
    ax_a.grid(True, color=GRID_CRISP, lw=0.6)
    leg_h = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=NPG_SLATE, markeredgecolor=CHARCOAL, ms=7, label="SAR-Only (bs=4)"),
        plt.Line2D([0], [0], marker="D", color="w", markerfacecolor=NPG_SLATE, markeredgecolor=CHARCOAL, ms=7, label="SAR + Optical (bs=4)"),
    ]
    ax_a.legend(handles=leg_h, loc="lower right", fontsize=8.1, frameon=True, facecolor="#FFFFFF")
    despine_ax(ax_a)
    add_panel_tag(ax_a, "a", x=-0.16, y=1.08, inside=False, fontsize=9.8)

    # (b) HydroFloodNet Batch-Size (1, 4, 8) Throughput vs Peak VRAM Scaling
    ax_b = fig.add_subplot(gs[1])
    hfn = lat[lat["model_id"] == "Ours_Full_Published"]
    for mode, col, mk, mlbl in [
        ("s1_only", NPG_NAVY, "o", "HydroFloodNet SAR-Only"),
        ("s1_s2_cloud_filtered", NPG_TEAL, "D", "HydroFloodNet SAR + Optical"),
    ]:
        sub = hfn[hfn["mode"] == mode].sort_values("batch_size")
        ax_b.plot(sub["peak_vram_mb"] / 1024.0, sub["throughput_km2_per_s"], color=col, lw=1.8, marker=mk, ms=6.5, label=mlbl, zorder=4)
        for _, r in sub.iterrows():
            ax_b.annotate(f"bs={int(r['batch_size'])}\n({r['total_p50_ms']/1000:.2f}s)",
                          xy=(r["peak_vram_mb"] / 1024.0, r["throughput_km2_per_s"]),
                          xytext=(r["peak_vram_mb"] / 1024.0 + 0.05, r["throughput_km2_per_s"] + 12),
                          fontsize=8.0, color=col, fontweight="bold")
    ax_b.set_xlim(0.25, 2.85)
    ax_b.set_ylim(80, 355)
    ax_b.set_xlabel("Peak GPU VRAM (GB, RTX 5060 Ti BF16)", fontsize=8.3)
    ax_b.set_ylabel("End-to-End Throughput (km² s⁻¹)", fontsize=8.3)
    ax_b.set_title("81-Tile Hann Scaling (0 NaNs, Corner w=0.0025)", fontsize=8.4, fontweight="bold")
    ax_b.grid(True, color=GRID_CRISP, lw=0.6)
    ax_b.legend(loc="lower right", fontsize=8.1, frameon=True, facecolor="#FFFFFF")
    despine_ax(ax_b)
    add_panel_tag(ax_b, "b", x=-0.16, y=1.08, inside=False, fontsize=9.8)

    fig.subplots_adjust(left=0.09, right=0.97, top=0.89, bottom=0.14)
    save_nature_pdf(fig, FIG_DIR / "FigS12.pdf", dpi=400)
    print("[OK] Rendered FigS12.pdf", flush=True)


def main() -> None:
    render_figS1()
    render_figS2()
    render_figS3()
    render_figS4()
    render_figS5()
    render_figS6()
    render_figS7()
    render_figS8()
    render_figS9()
    render_figS10()
    render_figS11()
    render_figS12()
    print("[DONE] All 12 Supplementary Figures (FigS1–FigS12) rendered.")


if __name__ == "__main__":
    main()
