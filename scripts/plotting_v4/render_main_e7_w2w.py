#!/usr/bin/env python3
"""Stage V4-4A: Render External Blind E7 & W2W Cartographic Figures (Fig13–Fig16).

  - Fig13: External Blind E7 8-Event CEMS Multi-Biome Satellite Imagery Atlas + 8x8 Model Dot-Matrix
  - Fig14: W2W Cartography I — Storm Daniel Thessaly Dual-Domain & 50% GFM Blind Spot + EMSR692 vs S2 (+3d) Lag
  - Fig15: W2W Cartography II — Guaíba River Same-Orbit DESC#24 vs ASC#163 Recession/Timing & 0.945 MM Forensics
  - Fig16: Hyper-Arid Failure Boundary & 3-Year Harmonic SAR Resolution Atlas (Morocco Sahara & Cameroon Sahel)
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
import torch

WORKSPACE_ROOT = Path("/mnt/e/rse_hydro_flood_mapping")
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from scripts.models_v2 import COV_V2_IDX
from scripts.plotting_v4.nature_style import (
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
    add_geodesic_scalebar,
    add_metric_badge,
    add_panel_tag,
    compose_dual_confusion_rgb,
    confusion_legend_handles,
    despine_ax,
    format_latlon_ticks,
    get_e7_pred_prob,
    get_manifest,
    get_w2w_pred_prob,
    load_frozen_model,
    make_bitemp_sar_rgb,
    make_s2_true_color,
    overlay_gfm_exclusion_hatch,
    save_nature_pdf,
    setup_nature_style,
)
from scripts.v4_3_03_eval_external_e7 import predict_e7_scene_prob


def _crop_bounds(bounds: np.ndarray, r0: int, r1: int, c0: int, c1: int, H: int, W: int) -> np.ndarray:
    lon0, lat0, lon1, lat1 = [float(x) for x in bounds]
    x0 = lon0 + (c0 / W) * (lon1 - lon0)
    x1 = lon0 + (c1 / W) * (lon1 - lon0)
    y1 = lat1 - (r0 / H) * (lat1 - lat0)
    y0 = lat1 - (r1 / H) * (lat1 - lat0)
    return np.array([x0, y0, x1, y1], dtype=np.float64)


def _draw_zoom_box(ax: plt.Axes, zb: np.ndarray, label: str, color: str = "#FFFFFF") -> None:
    rect = mpatches.Rectangle(
        (zb[0], zb[1]), zb[2] - zb[0], zb[3] - zb[1],
        linewidth=1.15, edgecolor=color, facecolor="none", zorder=6,
    )
    ax.add_patch(rect)
    ax.text(
        zb[0] + 0.04 * (zb[2] - zb[0]), zb[3] - 0.05 * (zb[3] - zb[1]),
        label, color="#FFFFFF", fontsize=8.4, fontweight="bold", ha="left", va="top",
        bbox=dict(facecolor="#0F172A", alpha=0.80, edgecolor=color, linewidth=0.6, pad=1.2),
        zorder=7,
    )


def _get_cameroon_harm3yr_pred() -> np.ndarray:
    """Cached 3-seed zero-retrain 3-yr harmonic plug-in prediction for Cameroon E7."""
    PRED_CACHE_V4.mkdir(parents=True, exist_ok=True)
    cp = PRED_CACHE_V4 / "e7__E7_Cameroon_EMSR772__Ours_Full_Published__harm3yr_s1.npy"
    if cp.exists():
        return np.load(cp)
    with np.load(EXT_E7_DIR / "E7_Cameroon_EMSR772.npz") as z:
        d = {k: z[k] for k in z.files if k != "meta_json"}
    with np.load(EXT_E7_DIR / "E7_Cameroon_EMSR772_harm3yr.npz") as hz:
        mu_vv = hz["mu_harm_vv"].astype(np.float32)
        mu_vh = hz["mu_harm_vh"].astype(np.float32)
    cov = d["covariates_v2"].copy()
    valid_h = np.isfinite(mu_vv) & np.isfinite(mu_vh)
    cov[COV_V2_IDX["s1_pre_vv"]] = np.where(valid_h, mu_vv, cov[COV_V2_IDX["s1_pre_vv"]])
    cov[COV_V2_IDX["s1_pre_vh"]] = np.where(valid_h, mu_vh, cov[COV_V2_IDX["s1_pre_vh"]])
    cov[COV_V2_IDX["delta_vv"]] = d["s1_post"][0] - cov[COV_V2_IDX["s1_pre_vv"]]
    cov[COV_V2_IDX["delta_vh"]] = d["s1_post"][1] - cov[COV_V2_IDX["s1_pre_vh"]]
    d["covariates_v2"] = cov

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifest = get_manifest()
    acc = np.zeros((1024, 1024), dtype=np.float32)
    for sd in (42, 43, 44):
        mdl, sblk = load_frozen_model("Ours_Full_Published", sd, manifest, device)
        acc += predict_e7_scene_prob(mdl, d, device, force_s1_only=True, temperature=float(sblk["T_s1"])) / 3.0
        del mdl
        torch.cuda.empty_cache()
    np.save(cp, acc)
    return acc


def _get_morocco_harm3yr_pred() -> np.ndarray:
    """Cached 3-seed zero-retrain 3-yr harmonic plug-in prediction for Morocco W2W."""
    npz_path = W2W_DIR / "W2W_Arid_Morocco_2024.npz"
    with np.load(npz_path) as z:
        cov = z["covariates_v2"].copy()
        s1_post = z["s1_post"]
    with np.load(W2W_DIR / "W2W_Arid_Morocco_2024_harm3yr.npz") as hz:
        mu_vv = hz["mu_harm_vv"].astype(np.float32)
        mu_vh = hz["mu_harm_vh"].astype(np.float32)
    valid_h = np.isfinite(mu_vv) & np.isfinite(mu_vh)
    cov[COV_V2_IDX["s1_pre_vv"]] = np.where(valid_h, mu_vv, cov[COV_V2_IDX["s1_pre_vv"]])
    cov[COV_V2_IDX["s1_pre_vh"]] = np.where(valid_h, mu_vh, cov[COV_V2_IDX["s1_pre_vh"]])
    cov[COV_V2_IDX["delta_vv"]] = s1_post[0] - cov[COV_V2_IDX["s1_pre_vv"]]
    cov[COV_V2_IDX["delta_vh"]] = s1_post[1] - cov[COV_V2_IDX["s1_pre_vh"]]
    return get_w2w_pred_prob(npz_path, "W2W_Arid_Morocco_2024_harm3yr", "Ours_Full_Published", "s1_only", override_cov=cov)


# ---------------------------------------------------------------------------
# Fig13: External Blind E7 8-Event CEMS Satellite Imagery Atlas + Dot-Matrix
# ---------------------------------------------------------------------------

def render_fig13() -> None:
    setup_nature_style(base_pt=8.4)
    per_ev = pd.read_csv(TABLES_DIR / "v4_3_e7_per_event.csv")
    lin = pd.read_csv(TABLES_DIR / "v4_3_e7_lineage.csv")

    events_meta = [
        ("E7_Cameroon_EMSR772",   "Cameroon\n(Sahel, S2)"),
        ("E7_Mozambique_EMSR663", "Mozambique\n(Pléiades VHR)"),
        ("E7_Italy_EMSR664",      "Italy\n(CSK X-SAR)"),
        ("E7_Romania_EMSR758",    "Romania\n(PAZ, Cloudy)"),
        ("E7_France_EMSR706",     "France\n(Crop, S1/S2)"),
        ("E7_Germany_EMSR712",    "Germany\n(CSK X-SAR)"),
        ("E7_Poland_EMSR756",     "Poland\n(PAZ X-SAR)"),
        ("E7_Mexico_EMSR774",     "Mexico\n(CSK X-SAR)"),
    ]

    fig = plt.figure(figsize=(8.8, 12.1))
    outer = gridspec.GridSpec(2, 1, height_ratios=[2.95, 1.55], hspace=0.14)
    atlas_gs = gridspec.GridSpecFromSubplotSpec(8, 6, subplot_spec=outer[0], wspace=0.05, hspace=0.09)

    col_titles = [
        "Bi-Temp SAR\n(R:Post, GB:Pre)",
        "S2 + CEMS Ref\n(Cyan Contour)",
        "SAR-ADFI (1-yr)\n[SAR-Only]",
        "DOFA (117M)\n[SAR-Only]",
        "ConvNeXt-UPerNet\n[SAR + Optical]",
        "HydroFloodNet\n[SAR + Optical]",
    ]

    def _ev_iou(ev_id: str, mdl: str, mode: str) -> float:
        sub = per_ev[(per_ev["event_id"] == ev_id) & (per_ev["model"] == mdl) & (per_ev["mode"] == mode)]
        return float(sub["tmp_iou"].mean()) if len(sub) else float("nan")

    for r, (ev_id, row_lbl) in enumerate(events_meta):
        with np.load(EXT_E7_DIR / f"{ev_id}.npz") as z:
            s1_post = z["s1_post"]
            s1_valid = z["s1_valid_mask"]
            s2_post = z["s2_post"]
            s2_valid = z["s2_valid_mask"]
            s2_cld = z["s2_cloud_prob"]
            cov = z["covariates_v2"]
            emsr = z["emsr_label"]
            jrc_occ = z["jrc_occ"]
            b = z["bounds"]
        elev = cov[COV_V2_IDX["elevation_m"]]
        perm = jrc_occ >= 80
        valid_tmp = (emsr >= 0) & (~perm)
        gt_tmp = emsr == 1

        sar_rgb = make_bitemp_sar_rgb(cov[COV_V2_IDX["s1_pre_vv"]], s1_post[0], valid_mask=s1_valid)
        s2_rgb = make_s2_true_color(s2_post, s2_cld, s2_valid)

        p_adfi = get_e7_pred_prob(ev_id, "SAR_ADFI_CD_HAND", "s1_only") >= 0.50
        p_dofa = get_e7_pred_prob(ev_id, "D4_RS_Foundation", "s1_only") >= 0.50
        p_cnx = get_e7_pred_prob(ev_id, "D3_ConvNeXt_UPerNet", "s1_s2_cloud_filtered") >= 0.50
        p_ours = get_e7_pred_prob(ev_id, "Ours_Full_Published", "s1_s2_cloud_filtered") >= 0.50

        panels = [
            (sar_rgb, None, None),
            (s2_rgb, gt_tmp, None),
            (compose_dual_confusion_rgb(p_adfi, gt_tmp, valid_tmp, elev, perm), None, f"{_ev_iou(ev_id, 'SAR_ADFI_CD_HAND', 's1_only'):.3f}"),
            (compose_dual_confusion_rgb(p_dofa, gt_tmp, valid_tmp, elev, perm), None, f"{_ev_iou(ev_id, 'D4_RS_Foundation', 's1_only'):.3f}"),
            (compose_dual_confusion_rgb(p_cnx, gt_tmp, valid_tmp, elev, perm), None, f"{_ev_iou(ev_id, 'D3_ConvNeXt_UPerNet', 's1_s2_cloud_filtered'):.3f}"),
            (compose_dual_confusion_rgb(p_ours, gt_tmp, valid_tmp, elev, perm), None, f"{_ev_iou(ev_id, 'Ours_Full_Published', 's1_s2_cloud_filtered'):.3f}"),
        ]

        # Downsample 2x for crisp fast embedding (512x512 in 1.15" tile = 445 DPI > 400 DPI)
        for c, (img, cems_mask, badge) in enumerate(panels):
            ax = fig.add_subplot(atlas_gs[r, c])
            ax.imshow(img[::2, ::2], extent=[b[0], b[2], b[1], b[3]], origin="upper", interpolation="bilinear")
            if cems_mask is not None:
                ax.contour(cems_mask[::2, ::2].astype(np.float32), levels=[0.5],
                           extent=[b[0], b[2], b[1], b[3]], origin="upper",
                           colors=["#00E5FF"], linewidths=0.75)
            if r == 0:
                ax.set_title(col_titles[c], fontsize=8.3, fontweight="bold", pad=3)
            if c == 0:
                ax.set_ylabel(row_lbl, fontsize=8.2, fontweight="bold", labelpad=3)
                format_latlon_ticks(ax, b, show_x=False, show_y=True, n_ticks=2, fontsize=8.1)
                add_geodesic_scalebar(ax, b, loc="lower left", fontsize=8.1)
            else:
                ax.set_xticks([])
                ax.set_yticks([])
            if badge is not None:
                add_metric_badge(ax, badge, loc="lower right", fontsize=8.1)
            if r == 0 and c == 0:
                add_panel_tag(ax, "a", inside=True, fontsize=9.8)

    # Bottom Panel (b): 8-Event x 8-Model Annotated Dot-Matrix (Temp-Flood IoU)
    ax_dm = fig.add_subplot(outer[1])
    ev_ids = [e[0] for e in events_meta]
    ev_short = ["Cameroon\n(Sahel)", "Mozambique\n(VHR)", "Italy\n(CSK)", "Romania\n(Cloudy)",
                "France\n(Crop)", "Germany\n(CSK)", "Poland\n(PAZ)", "Mexico\n(CSK)", "Event-Macro\nMean"]
    mdl_specs = [
        ("SAR_ADFI_CD_HAND",     "s1_only",              "SAR-ADFI (1-yr)"),
        ("D4_RS_Foundation",     "s1_only",              "DOFA (SAR)"),
        ("D2_SegFormer_B2",      "s1_only",              "SegFormer (SAR)"),
        ("Ours_Full_Published",  "s1_only",              "HydroFloodNet (SAR)"),
        ("D3_ConvNeXt_UPerNet",  "s1_s2_cloud_filtered", "ConvNeXt (MM)"),
        ("D1_ResUNet_Pre",       "s1_s2_cloud_filtered", "ResUNet (MM)"),
        ("Ours_Full_Published",  "s1_s2_cloud_filtered", "HydroFloodNet (MM)"),
        ("Opt2_S2_SegFormer_B2", "s1_s2_cloud_filtered", "S2-Only SegFormer"),
    ]

    mat = np.zeros((len(mdl_specs), len(ev_ids) + 1), dtype=float)
    for i, (m, md, _) in enumerate(mdl_specs):
        vals = [_ev_iou(eid, m, md) for eid in ev_ids]
        mat[i, :8] = vals
        mat[i, 8] = float(np.nanmean(vals))

    # Plot scaled colored dots + exact text annotations
    norm = plt.Normalize(vmin=0.0, vmax=0.80)
    cmap = CMAP_HEAT_SEQ
    for i in range(len(mdl_specs)):
        for j in range(9):
            val = mat[i, j]
            sz = 260.0 + 135.0 * np.clip(val / 0.85, 0.0, 1.0)
            col = cmap(norm(val))
            edge = NPG_NAVY if j == 8 else CHARCOAL
            lw = 1.1 if j == 8 else 0.5
            ax_dm.scatter(j, i, s=sz, color=col, edgecolor=edge, linewidth=lw, zorder=3)
            txt_col = "#FFFFFF" if val >= 0.44 else INK_DARK
            ax_dm.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7.8,
                       fontweight="bold" if (j == 8 or val == np.nanmax(mat[:, j])) else "normal",
                       color=txt_col, zorder=4)

    ax_dm.axvline(7.5, color=CHARCOAL, lw=1.0, ls="--", zorder=2)
    ax_dm.set_xticks(range(9))
    ax_dm.set_xticklabels(ev_short, fontsize=8.2, fontweight="bold")
    ax_dm.set_yticks(range(len(mdl_specs)))
    ax_dm.set_yticklabels([s[2] for s in mdl_specs], fontsize=8.2)
    ax_dm.set_xlim(-0.6, 8.6)
    ax_dm.set_ylim(len(mdl_specs) - 0.42, -0.58)
    ax_dm.grid(True, color="#E2E8F0", lw=0.4, ls=":")
    ax_dm.set_title("Locked-Model Blind Temporary-Flood IoU Matrix Across All 8 External CEMS Events (Zero Retraining / Zero Threshold Tuning)",
                    fontsize=8.8, fontweight="bold", pad=5)
    despine_ax(ax_dm)
    add_panel_tag(ax_dm, "b", x=-0.18, y=1.05, inside=False, fontsize=9.8)

    fig.legend(handles=confusion_legend_handles(include_perm=True), loc="lower center", ncol=5,
               frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=8.2, bbox_to_anchor=(0.54, 0.002))
    fig.subplots_adjust(left=0.195, right=0.985, top=0.962, bottom=0.055)
    save_nature_pdf(fig, FIG_DIR / "Fig13.pdf", dpi=400)
    print("[OK] Rendered Fig13.pdf", flush=True)


# ---------------------------------------------------------------------------
# Fig14: W2W Cartography I — Storm Daniel Thessaly Dual-Domain & 50% GFM Blind Spot
# ---------------------------------------------------------------------------

def render_fig14() -> None:
    setup_nature_style(base_pt=8.4)
    npz_path = W2W_DIR / "W2W_Crop_Thessaly_EMSR692.npz"
    with np.load(npz_path) as z:
        s1_post = z["s1_post"]
        cov = z["covariates_v2"]
        elev = cov[COV_V2_IDX["elevation_m"]]
        s2_ref = z["s2_ref_water"]
        emsr = z["emsr_flood_mask"] > 0
        gfm_flood = z["gfm_flood_mask"] > 0
        gfm_excl = z["gfm_exclusion_mask"] > 0
        jrc_perm = z["jrc_perm_water"] > 0
        b = z["bounds"]
    H, W = s1_post.shape[1], s1_post.shape[2]
    p_ours_s1 = get_w2w_pred_prob(npz_path, "W2W_Crop_Thessaly_EMSR692", "Ours_Full_Published", "s1_only") >= 0.50

    sar_rgb = make_bitemp_sar_rgb(cov[COV_V2_IDX["s1_pre_vv"]], s1_post[0])
    valid_s2 = (s2_ref >= 0) & (~jrc_perm)
    gt_tmp = (s2_ref == 1) & (~jrc_perm)

    # Full scene confusion over high-albedo relief
    conf_ours = compose_dual_confusion_rgb(p_ours_s1, gt_tmp, valid_s2, elev, jrc_perm)
    conf_gfm = compose_dual_confusion_rgb(gfm_flood, gt_tmp, valid_s2, elev, jrc_perm)

    # EMSR692 vs S2 (+3d) lag difference RGB over crisp high-albedo hillshade
    from scripts.plotting_v4.nature_style import compute_high_albedo_hillshade, _hex_to_rgb01
    hs = compute_high_albedo_hillshade(elev)
    lag_rgb = hs.copy()
    both = emsr & gt_tmp
    emsr_only = emsr & (~gt_tmp)
    s2_only = (~emsr) & gt_tmp
    lag_rgb[both] = _hex_to_rgb01(TP_FLOOD_HEX)
    lag_rgb[emsr_only] = _hex_to_rgb01(FN_OMIS_HEX)
    lag_rgb[s2_only] = _hex_to_rgb01(NPG_TEAL)

    # 3 zoomed levee/cropland windows (512x512 crops)
    zooms = [
        ("Z1", (480, 992, 620, 1132), "Z1: Pinios Levee"),
        ("Z2", (1020, 1532, 1180, 1692), "Z2: GFM-Excl. Crop"),
        ("Z3", (1420, 1932, 540, 1052), "Z3: Basin Margin"),
    ]

    fig = plt.figure(figsize=(8.6, 6.75))
    outer = gridspec.GridSpec(2, 1, height_ratios=[1.02, 0.96], hspace=0.22)
    top_gs = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[0], wspace=0.14)

    # (a) Contiguous 25.6 km Bi-Temp SAR + EMSR692 contour + 3 zoom boxes
    ax_a = fig.add_subplot(top_gs[0])
    ax_a.imshow(sar_rgb[::4, ::4], extent=[b[0], b[2], b[1], b[3]], origin="upper", interpolation="bilinear")
    ax_a.contour(emsr[::4, ::4].astype(np.float32), levels=[0.5], extent=[b[0], b[2], b[1], b[3]],
                 origin="upper", colors=["#00E5FF"], linewidths=0.75)
    for zlbl, (r0, r1, c0, c1), _ in zooms:
        _draw_zoom_box(ax_a, _crop_bounds(b, r0, r1, c0, c1, H, W), zlbl)
    ax_a.set_title("Bi-Temp SAR (Sep 07 ASC#102)\n+ EMSR692 Contour", fontsize=8.5, fontweight="bold", pad=3)
    format_latlon_ticks(ax_a, b, show_x=True, show_y=True, n_ticks=2, fontsize=8.2)
    add_geodesic_scalebar(ax_a, b, loc="lower left", fontsize=8.2)
    add_metric_badge(ax_a, "25.6 × 25.6 km", loc="lower right", fontsize=8.1)
    add_panel_tag(ax_a, "a", inside=True, fontsize=9.8)

    # (b) HydroFloodNet SAR-Only + GFM 50% Excluded Hatch
    ax_b = fig.add_subplot(top_gs[1])
    ax_b.imshow(conf_ours[::4, ::4], extent=[b[0], b[2], b[1], b[3]], origin="upper", interpolation="bilinear")
    overlay_gfm_exclusion_hatch(ax_b, gfm_excl[::4, ::4], extent=[b[0], b[2], b[1], b[3]], alpha=0.22)
    ax_b.set_title("HydroFloodNet (SAR-Only)\n+ GFM 50.0% Blind-Spot Hatch", fontsize=8.5, fontweight="bold", pad=3)
    format_latlon_ticks(ax_b, b, show_x=True, show_y=False, n_ticks=2, fontsize=8.2)
    add_metric_badge(ax_b, "Common 0.673 | Excl #1 0.400", loc="lower right", fontsize=8.1)
    add_panel_tag(ax_b, "b", inside=True, fontsize=9.8)

    # (c) EMSR692 vs S2 (+3d) Lag Difference Map
    ax_c = fig.add_subplot(top_gs[2])
    ax_c.imshow(lag_rgb[::4, ::4], extent=[b[0], b[2], b[1], b[3]], origin="upper", interpolation="bilinear")
    ax_c.set_title("EMSR692 vs. S2 (+3 d, Sep 10)\nTemporal-Lag Diagnostics", fontsize=8.5, fontweight="bold", pad=3)
    format_latlon_ticks(ax_c, b, show_x=True, show_y=False, n_ticks=2, fontsize=8.2)
    add_metric_badge(ax_c, "IoU 0.518 | 97.3% S2 in EMSR", loc="lower right", fontsize=8.1)
    add_panel_tag(ax_c, "c", inside=True, fontsize=9.8)
    lag_handles = [
        mpatches.Patch(facecolor=TP_FLOOD_HEX, edgecolor=CHARCOAL, lw=0.4, label="Both"),
        mpatches.Patch(facecolor=FN_OMIS_HEX, edgecolor=CHARCOAL, lw=0.4, label="EMSR Only (Drained)"),
        mpatches.Patch(facecolor=NPG_TEAL, edgecolor=CHARCOAL, lw=0.4, label="S2 Only (+3 d)"),
    ]
    ax_c.legend(handles=lag_handles, loc="upper right", fontsize=8.2, frameon=True, facecolor="#FFFFFF", framealpha=0.92)

    # Bottom Row: 3 zoomed pairs (GFM vs HydroFloodNet) + Cleveland Dot-Interval Dual-Domain Comparison
    bot_gs = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], width_ratios=[1.30, 1.08], wspace=0.54)
    z_gs = gridspec.GridSpecFromSubplotSpec(2, 3, subplot_spec=bot_gs[0], wspace=0.06, hspace=0.12)

    for z_idx, (zlbl, (r0, r1, c0, c1), ztitle) in enumerate(zooms):
        zb = _crop_bounds(b, r0, r1, c0, c1, H, W)
        # Top row of zooms: Copernicus GFM (with hatched blind spot)
        ax_g = fig.add_subplot(z_gs[0, z_idx])
        ax_g.imshow(conf_gfm[r0:r1:2, c0:c1:2], extent=[zb[0], zb[2], zb[1], zb[3]], origin="upper", interpolation="bilinear")
        overlay_gfm_exclusion_hatch(ax_g, gfm_excl[r0:r1:2, c0:c1:2], extent=[zb[0], zb[2], zb[1], zb[3]], alpha=0.28)
        ax_g.set_title(ztitle, fontsize=8.2, fontweight="bold", pad=2)
        ax_g.set_xticks([])
        ax_g.set_yticks([])
        if z_idx == 0:
            ax_g.set_ylabel("Copernicus\nGFM (Ref)", fontsize=8.2, fontweight="bold")
            add_panel_tag(ax_g, "d", inside=True, fontsize=9.6)
            add_geodesic_scalebar(ax_g, zb, loc="lower left", fontsize=8.1)

        # Bottom row of zooms: HydroFloodNet SAR-Only
        ax_h = fig.add_subplot(z_gs[1, z_idx])
        ax_h.imshow(conf_ours[r0:r1:2, c0:c1:2], extent=[zb[0], zb[2], zb[1], zb[3]], origin="upper", interpolation="bilinear")
        overlay_gfm_exclusion_hatch(ax_h, gfm_excl[r0:r1:2, c0:c1:2], extent=[zb[0], zb[2], zb[1], zb[3]], alpha=0.18)
        ax_h.set_xticks([])
        ax_h.set_yticks([])
        if z_idx == 0:
            ax_h.set_ylabel("HydroFloodNet\n(SAR-Only)", fontsize=8.2, fontweight="bold")
            add_panel_tag(ax_h, "e", inside=True, fontsize=9.6)

    # Panel (f): Cleveland Dot-Interval Comparison across GFM-Valid vs GFM-Excluded 50% Blind Spot
    ax_f = fig.add_subplot(bot_gs[1])
    wdf = pd.read_csv(TABLES_DIR / "v4_3_e8_w2w_rectified_summary.csv")
    ts = wdf[(wdf["site_id"] == "W2W_Crop_Thessaly_EMSR692") & (wdf["mode"] == "s1_only")]
    mdl_list = ["Ours_Full_Published", "D3_ConvNeXt_UPerNet", "D2_SegFormer_B2", "D4_RS_Foundation", "B2_BiTemp_CD", "B3_CEMS_GFM"]
    dom_specs = [
        ("strict_gfm_common_temp", "GFM-Valid Domain (50%)", NPG_NAVY, "o"),
        ("gfm_excluded_only_temp", "GFM-Excluded Blind Spot (50%)", NPG_VERMILION, "D"),
        ("full_scene_emsr",        "Full Scene vs. EMSR692", NPG_TEAL, "s"),
    ]
    y_pos = np.arange(len(mdl_list))
    offsets = [-0.20, 0.0, 0.20]
    for d_idx, (dt, dlbl, col, mk) in enumerate(dom_specs):
        for i, m in enumerate(mdl_list):
            sub = ts[(ts["model"] == m) & (ts["domain_task"] == dt)]
            if len(sub) == 0:
                continue
            mu = float(sub["iou_mean"].iloc[0])
            sd = float(sub["iou_sd"].iloc[0]) if pd.notna(sub["iou_sd"].iloc[0]) else 0.0
            yy = y_pos[i] + offsets[d_idx]
            ax_f.errorbar(mu, yy, xerr=sd, fmt=mk, color=col, markersize=5.2, elinewidth=1.1, capsize=2.0,
                          label=dlbl if i == 0 else None, zorder=4)
            if m in ("Ours_Full_Published", "B3_CEMS_GFM") and d_idx in (0, 1):
                ax_f.text(mu + 0.025, yy, f"{mu:.3f}", va="center", ha="left", fontsize=8.2,
                          fontweight="bold" if m == "Ours_Full_Published" else "normal", color=col)
    ax_f.set_yticks(y_pos)
    ax_f.set_yticklabels([MODEL_DISPLAY.get(m, m) for m in mdl_list], fontsize=8.3)
    ax_f.invert_yaxis()
    ax_f.set_xlim(-0.04, 0.86)
    ax_f.set_xlabel("Thessaly SAR-Only Temporary-Flood IoU", fontsize=8.4)
    ax_f.set_title("Dual-Domain Evaluation:\n50.0% GFM Blind Spot", fontsize=8.6, fontweight="bold", pad=4)
    ax_f.grid(True, axis="x", color=GRID_CRISP, lw=0.6)
    ax_f.legend(loc="lower right", fontsize=8.2, frameon=True, facecolor="#FFFFFF", framealpha=0.95)
    despine_ax(ax_f)
    add_panel_tag(ax_f, "f", x=-0.18, y=1.06, inside=False, fontsize=9.8)

    fig.legend(handles=confusion_legend_handles(include_perm=True, include_gfm_excl=True),
               loc="lower center", ncol=5, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1",
               fontsize=8.2, bbox_to_anchor=(0.5, 0.008))
    fig.subplots_adjust(left=0.075, right=0.98, top=0.94, bottom=0.135)
    save_nature_pdf(fig, FIG_DIR / "Fig14.pdf", dpi=400)
    print("[OK] Rendered Fig14.pdf", flush=True)


# ---------------------------------------------------------------------------
# Fig15: W2W Cartography II — Guaíba River Same-Orbit Recession & Timing Forensics
# ---------------------------------------------------------------------------

def render_fig15() -> None:
    setup_nature_style(base_pt=8.4)
    npz_asc = W2W_DIR / "W2W_River_Guaiba_2024.npz"
    npz_desc = W2W_DIR / "W2W_River_Guaiba_2024_desc24_sameorbit.npz"

    with np.load(npz_asc) as za:
        vv_asc = za["s1_post"][0]
        b = za["bounds"]
    with np.load(npz_desc) as zd:
        s1_desc = zd["s1_post"]
        cov_desc = zd["covariates_v2"]
        elev = cov_desc[COV_V2_IDX["elevation_m"]]
        s2_ref = zd["s2_ref_water"]
        gfm_excl = zd["gfm_exclusion_mask"] > 0
        jrc_perm = zd["jrc_perm_water"] > 0

    H, W = s1_desc.shape[1], s1_desc.shape[2]
    valid_tmp = (s2_ref >= 0) & (~jrc_perm)
    gt_tmp = (s2_ref == 1) & (~jrc_perm)

    p_s1_desc = get_w2w_pred_prob(npz_desc, "W2W_River_Guaiba_2024_desc24_sameorbit", "Ours_Full_Published", "s1_only") >= 0.50
    p_mm_desc = get_w2w_pred_prob(npz_desc, "W2W_River_Guaiba_2024_desc24_sameorbit", "Ours_Full_Published", "s1_s2_cloud_filtered") >= 0.50

    conf_s1 = compose_dual_confusion_rgb(p_s1_desc, gt_tmp, valid_tmp, elev, jrc_perm)
    conf_mm = compose_dual_confusion_rgb(p_mm_desc, gt_tmp, valid_tmp, elev, jrc_perm)
    # 3-day backscatter change (May 11 DESC - May 08 ASC) showing wind/recession brightening
    dvv_recess = np.clip(s1_desc[0] - vv_asc, -8.0, 8.0)

    zooms = [
        ("Z1", (700, 1212, 1250, 1762), "Z1: Porto Alegre Waterfront"),
        ("Z2", (1100, 1612, 520, 1032), "Z2: Jacuí Delta Islands"),
    ]

    fig = plt.figure(figsize=(8.6, 6.75))
    outer = gridspec.GridSpec(2, 1, height_ratios=[1.02, 0.96], hspace=0.22)
    top_gs = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[0], wspace=0.18)

    # (a) May 11 DESC#24 minus May 08 ASC#163 wind/recession brightening map
    ax_a = fig.add_subplot(top_gs[0])
    im_a = ax_a.imshow(dvv_recess[::4, ::4], cmap=CMAP_NPG_DIV, vmin=-6.0, vmax=6.0,
                       extent=[b[0], b[2], b[1], b[3]], origin="upper", interpolation="bilinear")
    for zlbl, (r0, r1, c0, c1), _ in zooms:
        _draw_zoom_box(ax_a, _crop_bounds(b, r0, r1, c0, c1, H, W), zlbl, color="#0F172A")
    ax_a.set_title("3-Day SAR Shift (May 11 − May 08)\nWind & Recession Brightening", fontsize=8.4, fontweight="bold", pad=3)
    format_latlon_ticks(ax_a, b, show_x=True, show_y=True, n_ticks=2, fontsize=8.2)
    add_geodesic_scalebar(ax_a, b, loc="lower left", fontsize=8.2)
    add_metric_badge(ax_a, "VV>−15 dB: 23.3% → 33.4%", loc="lower right", fontsize=8.1)
    add_panel_tag(ax_a, "a", inside=True, fontsize=9.8)
    cb = fig.colorbar(im_a, ax=ax_a, fraction=0.042, pad=0.02, shrink=0.82)
    cb.set_label("ΔVV (dB)", fontsize=8.1)
    cb.ax.tick_params(labelsize=8.0)

    # (b) HydroFloodNet SAR-Only (Same-Orbit DESC#24)
    ax_b = fig.add_subplot(top_gs[1])
    ax_b.imshow(conf_s1[::4, ::4], extent=[b[0], b[2], b[1], b[3]], origin="upper", interpolation="bilinear")
    overlay_gfm_exclusion_hatch(ax_b, gfm_excl[::4, ::4], extent=[b[0], b[2], b[1], b[3]], alpha=0.22)
    ax_b.set_title("HydroFloodNet (SAR-Only)\nSame-Orbit DESC#24 (May 11)", fontsize=8.4, fontweight="bold", pad=3)
    format_latlon_ticks(ax_b, b, show_x=True, show_y=False, n_ticks=2, fontsize=8.2)
    add_metric_badge(ax_b, "Full 0.528 | Excl 0.579", loc="lower right", fontsize=8.1)
    add_panel_tag(ax_b, "b", inside=True, fontsize=9.8)

    # (c) HydroFloodNet SAR+S2 Multimodal
    ax_c = fig.add_subplot(top_gs[2])
    ax_c.imshow(conf_mm[::4, ::4], extent=[b[0], b[2], b[1], b[3]], origin="upper", interpolation="bilinear")
    overlay_gfm_exclusion_hatch(ax_c, gfm_excl[::4, ::4], extent=[b[0], b[2], b[1], b[3]], alpha=0.18)
    ax_c.set_title("HydroFloodNet (SAR + Optical)\nMultimodal High-Res Recovery", fontsize=8.4, fontweight="bold", pad=3)
    format_latlon_ticks(ax_c, b, show_x=True, show_y=False, n_ticks=2, fontsize=8.2)
    add_metric_badge(ax_c, "Common 0.945 | Full 0.928", loc="lower right", fontsize=8.1)
    add_panel_tag(ax_c, "c", inside=True, fontsize=9.8)

    # Bottom Row: 2 zoomed urban/island insets (SAR-Only vs SAR+S2) + Orbit & Domain Dot-Interval Comparison
    bot_gs = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], width_ratios=[1.15, 1.08], wspace=0.54)
    z_gs = gridspec.GridSpecFromSubplotSpec(2, 2, subplot_spec=bot_gs[0], wspace=0.12, hspace=0.12)
    for z_idx, (zlbl, (r0, r1, c0, c1), ztitle) in enumerate(zooms):
        zb = _crop_bounds(b, r0, r1, c0, c1, H, W)
        ax_t = fig.add_subplot(z_gs[0, z_idx])
        ax_t.imshow(conf_s1[r0:r1:2, c0:c1:2], extent=[zb[0], zb[2], zb[1], zb[3]], origin="upper", interpolation="bilinear")
        overlay_gfm_exclusion_hatch(ax_t, gfm_excl[r0:r1:2, c0:c1:2], extent=[zb[0], zb[2], zb[1], zb[3]], alpha=0.24)
        ax_t.set_title(ztitle, fontsize=8.2, fontweight="bold", pad=2)
        ax_t.set_xticks([])
        ax_t.set_yticks([])
        if z_idx == 0:
            ax_t.set_ylabel("SAR-Only\n(DESC#24)", fontsize=8.2, fontweight="bold")
            add_panel_tag(ax_t, "d", inside=True, fontsize=9.6)
            add_geodesic_scalebar(ax_t, zb, loc="lower left", fontsize=8.1)

        ax_m = fig.add_subplot(z_gs[1, z_idx])
        ax_m.imshow(conf_mm[r0:r1:2, c0:c1:2], extent=[zb[0], zb[2], zb[1], zb[3]], origin="upper", interpolation="bilinear")
        overlay_gfm_exclusion_hatch(ax_m, gfm_excl[r0:r1:2, c0:c1:2], extent=[zb[0], zb[2], zb[1], zb[3]], alpha=0.16)
        ax_m.set_xticks([])
        ax_m.set_yticks([])
        if z_idx == 0:
            ax_m.set_ylabel("SAR + S2\n(Multimodal)", fontsize=8.2, fontweight="bold")
            add_panel_tag(ax_m, "e", inside=True, fontsize=9.6)

    # Panel (f): Cleveland Dot-Interval Comparison (May 08 ASC#163 vs May 11 DESC#24 Same-Orbit & Multimodal)
    ax_f = fig.add_subplot(bot_gs[1])
    wdf = pd.read_csv(TABLES_DIR / "v4_3_e8_w2w_rectified_summary.csv")
    gw = wdf[(wdf["site_id"] == "W2W_River_Guaiba_2024") & (wdf["domain_task"] == "strict_gfm_common_temp")]
    mdls = ["Ours_Full_Published", "D2_SegFormer_B2", "D3_ConvNeXt_UPerNet", "D4_RS_Foundation", "B3_CEMS_GFM"]
    series = [
        ("ASC_163_crosspass_fallback", "s1_only",              "May 08 ASC#163 (SAR)",  NPG_SALMON,   "s"),
        ("DESC_24_sameorbit_365d",     "s1_only",              "May 11 DESC#24 (SAR)",  NPG_TEAL,     "D"),
        ("DESC_24_sameorbit_365d",     "s1_s2_cloud_filtered", "May 11 DESC#24 (S1+S2)", NPG_NAVY,    "o"),
    ]
    y_pos = np.arange(len(mdls))
    offs = [-0.20, 0.0, 0.20]
    for s_idx, (otag, mode, slbl, col, mk) in enumerate(series):
        for i, m in enumerate(mdls):
            sub = gw[(gw["orbit_tag"] == otag) & (gw["mode"] == mode) & (gw["model"] == m)]
            if len(sub) == 0:
                continue
            mu = float(sub["iou_mean"].iloc[0])
            sd = float(sub["iou_sd"].iloc[0]) if pd.notna(sub["iou_sd"].iloc[0]) else 0.0
            yy = y_pos[i] + offs[s_idx]
            ax_f.errorbar(mu, yy, xerr=sd, fmt=mk, color=col, markersize=5.2, elinewidth=1.1, capsize=2.0,
                          label=slbl if i == 0 else None, zorder=4)
            if m == "Ours_Full_Published" or (m == "B3_CEMS_GFM" and s_idx == 1):
                if m == "Ours_Full_Published" and s_idx == 1:
                    ax_f.text(mu, yy + 0.22, f"{mu:.3f}", va="top", ha="center", fontsize=8.2, fontweight="bold", color=col)
                else:
                    ax_f.text(mu + sd + 0.016, yy, f"{mu:.3f}", va="center", ha="left", fontsize=8.2,
                              fontweight="bold" if m == "Ours_Full_Published" else "normal", color=col)
    ax_f.set_yticks(y_pos)
    ax_f.set_yticklabels([MODEL_DISPLAY.get(m, m) for m in mdls], fontsize=8.3)
    ax_f.set_ylim(5.85, -0.55)
    ax_f.set_xlim(0.38, 1.07)
    ax_f.set_xlabel("Guaíba Strict-Common Temp-Flood IoU", fontsize=8.4)
    ax_f.set_title("Orbit-Matched Recession vs.\nMultimodal Delineation", fontsize=8.6, fontweight="bold", pad=4)
    ax_f.grid(True, axis="x", color=GRID_CRISP, lw=0.6)
    ax_f.legend(loc="lower left", fontsize=7.9, frameon=True, facecolor="#FFFFFF", framealpha=0.95)
    despine_ax(ax_f)
    add_panel_tag(ax_f, "f", x=-0.18, y=1.06, inside=False, fontsize=9.8)

    fig.legend(handles=confusion_legend_handles(include_perm=True, include_gfm_excl=True),
               loc="lower center", ncol=5, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1",
               fontsize=8.2, bbox_to_anchor=(0.5, 0.008))
    fig.subplots_adjust(left=0.075, right=0.98, top=0.94, bottom=0.135)
    save_nature_pdf(fig, FIG_DIR / "Fig15.pdf", dpi=400)
    print("[OK] Rendered Fig15.pdf", flush=True)


# ---------------------------------------------------------------------------
# Fig16: Hyper-Arid Failure Boundary & 3-Year Harmonic SAR Resolution Atlas
# ---------------------------------------------------------------------------

def render_fig16() -> None:
    setup_nature_style(base_pt=8.4)
    hdf = pd.read_csv(TABLES_DIR / "v4_3_e8_harmonic_arid.csv")

    # 1. Load Morocco Sahara W2W + 3-yr harmonic
    mor_npz = W2W_DIR / "W2W_Arid_Morocco_2024.npz"
    with np.load(mor_npz) as zm:
        m_s1 = zm["s1_post"]
        m_cov = zm["covariates_v2"]
        m_elev = m_cov[COV_V2_IDX["elevation_m"]]
        m_hand = m_cov[COV_V2_IDX["hand_m"]]
        m_s2ref = zm["s2_ref_water"]
        m_perm = zm["jrc_perm_water"] > 0
        m_excl = zm["gfm_exclusion_mask"] > 0
        m_b = zm["bounds"]
    with np.load(W2W_DIR / "W2W_Arid_Morocco_2024_harm3yr.npz") as hzm:
        m_zvv = (m_s1[0] - hzm["mu_harm_vv"]) / np.maximum(hzm["sigma_harm_vv"], 0.75)

    m_valid = (m_s2ref >= 0) & (~m_perm)
    m_gt = (m_s2ref == 1) & (~m_perm)
    m_p90 = get_w2w_pred_prob(mor_npz, "W2W_Arid_Morocco_2024", "Ours_Full_Published", "s1_only") >= 0.50
    m_p3yr = (_get_morocco_harm3yr_pred() >= 0.50) & (m_zvv < -2.5)

    # 2. Load Cameroon Sahel E7 + 3-yr harmonic
    cam_npz = EXT_E7_DIR / "E7_Cameroon_EMSR772.npz"
    with np.load(cam_npz) as zc:
        c_s1 = zc["s1_post"]
        c_s1_valid = zc["s1_valid_mask"] > 0
        c_cov = zc["covariates_v2"]
        c_elev = c_cov[COV_V2_IDX["elevation_m"]]
        c_hand = c_cov[COV_V2_IDX["hand_m"]]
        c_emsr = zc["emsr_label"]
        c_perm = zc["jrc_occ"] >= 80
        c_b = zc["bounds"]
    with np.load(EXT_E7_DIR / "E7_Cameroon_EMSR772_harm3yr.npz") as hzc:
        c_zvv = (c_s1[0] - hzc["mu_harm_vv"]) / np.maximum(hzc["sigma_harm_vv"], 0.75)
        c_zvv_plot = np.where(c_s1_valid, np.clip(c_zvv, -5.0, 2.0), np.nan)

    c_valid = (c_emsr >= 0) & (~c_perm)
    c_gt = c_emsr == 1
    c_p90 = get_e7_pred_prob("E7_Cameroon_EMSR772", "Ours_Full_Published", "s1_only") >= 0.50
    c_p3yr = (_get_cameroon_harm3yr_pred() >= 0.50) & (c_zvv < -2.5)

    fig = plt.figure(figsize=(8.4, 8.35))
    outer = gridspec.GridSpec(3, 1, height_ratios=[1.02, 1.02, 0.96], hspace=0.24)
    row1 = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[0], wspace=0.22)
    row2 = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[1], wspace=0.22)
    row3 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[2], wspace=0.28)

    # --- Row 1: Morocco Sahara (89 3-yr scenes) ---
    ax_a = fig.add_subplot(row1[0])
    im_ma = ax_a.imshow(np.clip(m_zvv[::4, ::4], -5.0, 2.0), cmap="RdBu_r", vmin=-5.0, vmax=2.0,
                        extent=[m_b[0], m_b[2], m_b[1], m_b[3]], origin="upper", interpolation="bilinear")
    ax_a.contour((m_hand[::4, ::4] <= 10.0).astype(np.float32), levels=[0.5],
                 extent=[m_b[0], m_b[2], m_b[1], m_b[3]], origin="upper", colors=["#0F172A"], linewidths=0.7)
    ax_a.set_title("Morocco Sahara: 3-yr $z_{\\mathrm{VV}}$\n(89 Scenes; HAND = 10 m)", fontsize=8.4, fontweight="bold", pad=3)
    format_latlon_ticks(ax_a, m_b, show_x=True, show_y=True, n_ticks=2, fontsize=8.2)
    add_geodesic_scalebar(ax_a, m_b, loc="lower left", fontsize=8.2)
    add_panel_tag(ax_a, "a", inside=True, fontsize=9.8)
    cb1 = fig.colorbar(im_ma, ax=ax_a, fraction=0.044, pad=0.025, shrink=0.80)
    cb1.set_label("$z_{\\mathrm{VV}}$ ($\\sigma$)", fontsize=8.1)
    cb1.ax.tick_params(labelsize=8.0)

    ax_b = fig.add_subplot(row1[1])
    ax_b.imshow(compose_dual_confusion_rgb(m_p90, m_gt, m_valid, m_elev, m_perm)[::4, ::4],
                extent=[m_b[0], m_b[2], m_b[1], m_b[3]], origin="upper", interpolation="bilinear")
    overlay_gfm_exclusion_hatch(ax_b, m_excl[::4, ::4], extent=[m_b[0], m_b[2], m_b[1], m_b[3]], alpha=0.18)
    ax_b.set_title("HydroFloodNet (90-d Baseline)\nLow-HAND Playa False Alarms", fontsize=8.4, fontweight="bold", pad=3)
    format_latlon_ticks(ax_b, m_b, show_x=True, show_y=False, n_ticks=2, fontsize=8.2)
    add_metric_badge(ax_b, "Playa FPR 93.3% | Common 0.171", loc="lower right", fontsize=8.1)
    add_panel_tag(ax_b, "b", inside=True, fontsize=9.8)

    ax_c = fig.add_subplot(row1[2])
    ax_c.imshow(compose_dual_confusion_rgb(m_p3yr, m_gt, m_valid, m_elev, m_perm)[::4, ::4],
                extent=[m_b[0], m_b[2], m_b[1], m_b[3]], origin="upper", interpolation="bilinear")
    overlay_gfm_exclusion_hatch(ax_c, m_excl[::4, ::4], extent=[m_b[0], m_b[2], m_b[1], m_b[3]], alpha=0.18)
    ax_c.set_title("Zero-Retrain 3-yr Harmonic\n+ $z_{\\mathrm{VV}} < -2.5$ Gate", fontsize=8.4, fontweight="bold", pad=3)
    format_latlon_ticks(ax_c, m_b, show_x=True, show_y=False, n_ticks=2, fontsize=8.2)
    add_metric_badge(ax_c, "FPR 29.5% (3.2×↓) | #1 0.256", loc="lower right", fontsize=8.1)
    add_panel_tag(ax_c, "c", inside=True, fontsize=9.8)

    # --- Row 2: Cameroon Sahel (74 3-yr scenes) ---
    ax_d = fig.add_subplot(row2[0])
    cmap_rdbu = plt.get_cmap("RdBu_r").copy()
    cmap_rdbu.set_bad("#F1F5F9")
    im_cd = ax_d.imshow(c_zvv_plot[::2, ::2], cmap=cmap_rdbu, vmin=-5.0, vmax=2.0,
                        extent=[c_b[0], c_b[2], c_b[1], c_b[3]], origin="upper", interpolation="bilinear")
    ax_d.contour(c_gt[::2, ::2].astype(np.float32), levels=[0.5],
                 extent=[c_b[0], c_b[2], c_b[1], c_b[3]], origin="upper", colors=["#00E5FF"], linewidths=0.75)
    ax_d.set_title("Cameroon Sahel: 3-yr $z_{\\mathrm{VV}}$\n(74 Scenes; CEMS Vector)", fontsize=8.4, fontweight="bold", pad=3)
    format_latlon_ticks(ax_d, c_b, show_x=True, show_y=True, n_ticks=2, fontsize=8.2)
    add_geodesic_scalebar(ax_d, c_b, loc="lower left", fontsize=8.2)
    add_panel_tag(ax_d, "d", inside=True, fontsize=9.8)
    cb2 = fig.colorbar(im_cd, ax=ax_d, fraction=0.044, pad=0.025, shrink=0.80)
    cb2.set_label("$z_{\\mathrm{VV}}$ ($\\sigma$)", fontsize=8.1)
    cb2.ax.tick_params(labelsize=8.0)

    ax_e = fig.add_subplot(row2[1])
    ax_e.imshow(compose_dual_confusion_rgb(c_p90, c_gt, c_valid, c_elev, c_perm)[::2, ::2],
                extent=[c_b[0], c_b[2], c_b[1], c_b[3]], origin="upper", interpolation="bilinear")
    ax_e.set_title("HydroFloodNet (90-d Baseline)\nSahel Low-HAND Spillover", fontsize=8.4, fontweight="bold", pad=3)
    format_latlon_ticks(ax_e, c_b, show_x=True, show_y=False, n_ticks=2, fontsize=8.2)
    add_metric_badge(ax_e, "Playa FPR 89.8% | IoU 0.535", loc="lower right", fontsize=8.1)
    add_panel_tag(ax_e, "e", inside=True, fontsize=9.8)

    ax_f = fig.add_subplot(row2[2])
    ax_f.imshow(compose_dual_confusion_rgb(c_p3yr, c_gt, c_valid, c_elev, c_perm)[::2, ::2],
                extent=[c_b[0], c_b[2], c_b[1], c_b[3]], origin="upper", interpolation="bilinear")
    ax_f.set_title("Zero-Retrain 3-yr Harmonic\n+ $z_{\\mathrm{VV}} < -2.5$ Gate", fontsize=8.4, fontweight="bold", pad=3)
    format_latlon_ticks(ax_f, c_b, show_x=True, show_y=False, n_ticks=2, fontsize=8.2)
    add_metric_badge(ax_f, "FPR 7.7% (11.6×↓) | IoU 0.601", loc="lower right", fontsize=8.1)
    add_panel_tag(ax_f, "f", inside=True, fontsize=9.8)

    # --- Row 3: Quantitative FPR vs Temp-Flood IoU Trajectory Scatters (Zero Bar Charts!) ---
    def _plot_traj(ax: plt.Axes, site_id: str, domain: str, title: str, tag: str) -> None:
        sub = hdf[(hdf["site_id"] == site_id) & (hdf["domain"] == domain)]
        grp = sub.groupby(["model", "baseline_mode"])[["low_hand_bare_playa_fpr", "temp_flood_iou"]].mean().reset_index()

        seq = [
            ("90d_original_baseline",         "90-d"),
            ("3yr_harmonic_plugin",           "3-yr"),
            ("3yr_harmonic_plugin_zgate_m15", "z<−1.5"),
            ("3yr_harmonic_plugin_zgate_m20", "z<−2.0"),
            ("3yr_harmonic_plugin_zgate_m25", "z<−2.5"),
        ]
        xs, ys, lbls = [], [], []
        for bm, lb in seq:
            row = grp[(grp["model"] == "Ours_Full_Published") & (grp["baseline_mode"] == bm)]
            if len(row):
                xs.append(float(row["low_hand_bare_playa_fpr"].iloc[0]) * 100.0)
                ys.append(float(row["temp_flood_iou"].iloc[0]))
                lbls.append(lb)
        ax.plot(xs, ys, color=NPG_NAVY, lw=1.6, zorder=3, label="HydroFloodNet Trajectory")
        is_mor = "Morocco" in title
        # Explicit clean offsets per point to guarantee zero label overlap
        offsets_pts = (
            [(-0.2, +0.017, "right"), (-2.2, -0.005, "right"), (+1.8, +0.007, "left"), (+1.8, -0.006, "left"), (+1.6, +0.003, "left")]
            if is_mor else
            [(-2.5, +0.022, "right"), (+2.0, -0.028, "left"), (+2.2, +0.024, "left"), (+2.0, -0.032, "left"), (+2.2, -0.060, "left")]
        )
        for k in range(len(xs)):
            mk = "o" if k == 0 else ("*" if k == len(xs) - 1 else "o")
            ms = 9.0 if k == len(xs) - 1 else 6.0
            ax.scatter(xs[k], ys[k], s=ms**2, color=NPG_NAVY if k > 0 else NPG_VERMILION,
                       marker=mk, edgecolor="#FFFFFF", linewidth=0.7, zorder=5)
            dx, dy, ha = offsets_pts[k]
            if not (is_mor and k == 1):  # In Morocco, 90-d and 3-yr overlap at (74.9%, 0.171) -> label as 90-d/3-yr once
                txt_k = "90-d / 3-yr" if (is_mor and k == 0) else lbls[k]
                ax.text(xs[k] + dx, ys[k] + dy, txt_k, fontsize=8.0, fontweight="bold" if k in (0, len(xs)-1) else "normal",
                        ha=ha, va="center", color=NPG_NAVY if k > 0 else NPG_VERMILION, zorder=7,
                        bbox=dict(boxstyle="round,pad=0.10", facecolor="#FFFFFF", edgecolor="none", alpha=0.88))
        if len(xs) >= 2:
            ax.annotate("", xy=(xs[-1], ys[-1]), xytext=(xs[0], ys[0]),
                        arrowprops=dict(arrowstyle="->", color=NPG_NAVY, lw=1.0, ls="--", connectionstyle="arc3,rad=0.18", alpha=0.55))

        refs = [
            ("B2_BiTemp_CD", "90d_same_pass_baseline", "Bi-Temp CD (90-d)", NPG_SLATE, "s"),
            ("B2_BiTemp_CD", "3yr_harmonic_z_lt_m25",  "Bi-Temp CD (3-yr z<−2.5)", NPG_CERULEAN, "s"),
            ("SAR_ADFI_CD_HAND", "3yr_harmonic_ADFI",  "SAR-ADFI (3-yr Harm)", NPG_UMBER, "D"),
            ("SAR_ADFI_CD_HAND", "3yr_median_ADFI",    "SAR-ADFI (3-yr Med)", NPG_TEAL, "^"),
        ]
        for mdl, bm, rlbl, col, mk in refs:
            row = grp[(grp["model"] == mdl) & (grp["baseline_mode"] == bm)]
            if len(row):
                rx = float(row["low_hand_bare_playa_fpr"].iloc[0]) * 100.0
                ry = float(row["temp_flood_iou"].iloc[0])
                ax.scatter(rx, ry, s=46, color=col, marker=mk, edgecolor="#FFFFFF", lw=0.6, label=rlbl, zorder=4)

        if is_mor:
            ax.set_ylim(0.158, 0.270)
        else:
            ax.set_ylim(0.36, 0.72)
        ax.set_xlabel("Low-HAND (≤10 m) Bare-Playa FPR (%)", fontsize=8.4)
        ax.set_ylabel("Temporary-Flood IoU", fontsize=8.4)
        ax.set_title(title, fontsize=8.5, fontweight="bold", pad=4)
        ax.grid(True, color=GRID_CRISP, lw=0.6)
        ax.legend(loc="lower left" if is_mor else "lower right", fontsize=8.0,
                  frameon=True, facecolor="#FFFFFF", framealpha=0.95)
        despine_ax(ax)
        add_panel_tag(ax, tag, x=-0.14, y=1.06, inside=False, fontsize=9.8)

    _plot_traj(fig.add_subplot(row3[0]), "W2W_Arid_Morocco_2024", "gfm_common_valid",
               "Morocco Sahara (GFM-Common): Harmonic Resolution", "g")
    _plot_traj(fig.add_subplot(row3[1]), "E7_Cameroon_EMSR772", "emsr_valid",
               "Cameroon Sahel (CEMS): 11.6× Playa FPR Collapse", "h")

    fig.legend(handles=confusion_legend_handles(include_perm=True, include_gfm_excl=True),
               loc="lower center", ncol=5, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1",
               fontsize=8.2, bbox_to_anchor=(0.5, 0.008))
    fig.subplots_adjust(left=0.075, right=0.98, top=0.955, bottom=0.112)
    save_nature_pdf(fig, FIG_DIR / "Fig16.pdf", dpi=400)
    print("[OK] Rendered Fig16.pdf", flush=True)


def main() -> None:
    render_fig13()
    render_fig14()
    render_fig15()
    render_fig16()
    print("[DONE] All External E7 & W2W Main Figures (Fig13–Fig16) rendered.")


if __name__ == "__main__":
    main()
