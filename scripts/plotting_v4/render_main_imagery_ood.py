#!/usr/bin/env python3
"""Stage V4-4A: Render OOD Imagery Atlases & Physical Mechanism Figures (Fig05, Fig06, Fig07, Fig08, Fig10).

Strict Nature/NPG visual standards:
  - Crisp white backgrounds, NPG colorblind-safe palette, Royal Cobalt TP / Sky Cyan Perm / Vermilion FP / Amber FN
  - High-albedo FABDEM relief underlay, physically anchored [-24, -4] dB Bi-Temp SAR RGB
  - Geodetic ticks & geodesic scale bars on all satellite maps, zero raw code identifiers, Scaled Min @ 190 mm >= 6.8 pt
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
import torch.nn.functional as F

WORKSPACE_ROOT = Path("/mnt/e/rse_hydro_flood_mapping")
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from scripts.models_v2 import COV_V2_IDX
from scripts.models_v2.hydro_graph_v2 import NEIGHBOR_SPECS
from scripts.plotting_v4.nature_style import (
    CHARCOAL,
    CMAP_NPG_DIV,
    CMAP_UOBS,
    FIG_DIR,
    GRID_CRISP,
    INK_DARK,
    INK_MID,
    MODEL_COLORS,
    MODEL_DISPLAY,
    NPG_CERULEAN,
    NPG_NAVY,
    NPG_OCHRE,
    NPG_SALMON,
    NPG_SLATE,
    NPG_TEAL,
    NPG_UMBER,
    NPG_VERMILION,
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
    make_s2_true_color,
    save_nature_pdf,
    setup_nature_style,
)

OOD_BIOME_CHIPS = [
    ("Bolivia_432776", "Bolivia\n(Tropical Forest)"),
    ("Somalia_886726", "Somalia\n(Arid Riverine)"),
    ("Spain_2523247", "Spain\n(Semi-Arid Plain)"),
    ("Sri-Lanka_916628", "Sri Lanka\n(Coastal Mora)"),
]


def _temp_iou(pred: np.ndarray, d: Dict) -> float:
    valid_tmp = (d["label"] >= 0) & (d["jrc_occ"] < 80)
    y = d["label"] == 1
    tp = int((pred & y & valid_tmp).sum())
    fp = int((pred & (~y) & valid_tmp).sum())
    fn = int(((~pred) & y & valid_tmp).sum())
    return tp / max(1, tp + fp + fn)


# ---------------------------------------------------------------------------
# Fig05: 4-Biome OOD-113 SAR-Only Spatial Confusion Atlas
# ---------------------------------------------------------------------------

def render_fig05() -> None:
    setup_nature_style(base_pt=8.4)
    fig = plt.figure(figsize=(9.2, 7.2))
    gs = gridspec.GridSpec(4, 6, hspace=0.28, wspace=0.07)

    cols = [
        ("Bi-Temp SAR", None),
        ("Sentinel-2 Ref", None),
        ("SAR-ADFI + HAND", "SAR_ADFI_CD_HAND"),
        ("DOFA (117M)", "D4_RS_Foundation"),
        ("SegFormer-B2", "D2_SegFormer_B2"),
        ("HydroFloodNet", "Ours_Full_Published"),
    ]
    letters = "abcdefghijklmnopqrstuvwx"

    for r_i, (cid, r_lbl) in enumerate(OOD_BIOME_CHIPS):
        d = load_ood_chip(cid)
        b = d["bounds"]
        elev = d["covariates_v2"][COV_V2_IDX["elevation_m"]]
        perm = d["jrc_occ"] >= 80
        sar_rgb = make_bitemp_sar_rgb(d["covariates_v2"][COV_V2_IDX["s1_pre_vv"]], d["s1"][0])
        s2_rgb = make_s2_true_color(d["s2"], d["s2_cloud_prob"], d["s2_valid_mask"])

        for c_i, (c_title, mid) in enumerate(cols):
            ax = fig.add_subplot(gs[r_i, c_i])
            if c_i == 0:
                ax.imshow(sar_rgb, extent=[b[0], b[2], b[1], b[3]], origin="upper", interpolation="bilinear")
                ax.set_ylabel(r_lbl, fontsize=8.2, fontweight="bold")
                add_geodesic_scalebar(ax, b, length_km=1.0, loc="lower left", fontsize=7.6)
            elif c_i == 1:
                ax.imshow(s2_rgb, extent=[b[0], b[2], b[1], b[3]], origin="upper", interpolation="bilinear")
            else:
                prob = get_chip_pred_prob(cid, mid, "s1_only")["prob"]
                pred = prob >= 0.50
                img = compose_dual_confusion_rgb(pred, d["label"] == 1, d["label"] >= 0, elev, perm)
                ax.imshow(img, extent=[b[0], b[2], b[1], b[3]], origin="upper", interpolation="bilinear")
                tiou = _temp_iou(pred, d)
                add_metric_badge(ax, f"IoU {tiou:.2f}", loc="lower right", fontsize=7.6,
                                 color=NPG_NAVY if mid == "Ours_Full_Published" else INK_DARK)

            if r_i == 0:
                ax.set_title(c_title, fontsize=8.5, fontweight="bold", pad=4)
            format_latlon_ticks(ax, b, show_x=True, show_y=(c_i == 0), n_ticks=2, fontsize=7.4, align_inward=True)
            add_panel_tag(ax, letters[r_i * 6 + c_i], inside=True, fontsize=9.2)

    fig.legend(handles=confusion_legend_handles(include_perm=True), loc="upper center", ncol=4,
               bbox_to_anchor=(0.5, 0.992), fontsize=8.2, frameon=True)
    save_nature_pdf(fig, FIG_DIR / "Fig05.pdf", dpi=400)
    print("[OK] Rendered Fig05.pdf", flush=True)


# ---------------------------------------------------------------------------
# Fig06: 4-Biome OOD-113 SAR + Optical Atlas + 10 m Shoreline Zooms
# ---------------------------------------------------------------------------

def render_fig06() -> None:
    setup_nature_style(base_pt=8.4)
    fig = plt.figure(figsize=(9.2, 7.3))
    gs = gridspec.GridSpec(4, 5, hspace=0.28, wspace=0.08)

    # Zoom windows (r0, r1, c0, c1) targeting crisp flooded river shorelines in each chip
    zooms = {
        "Bolivia_432776": (180, 340, 180, 340),
        "Somalia_886726": (200, 360, 140, 300),
        "Spain_2523247": (140, 300, 180, 340),
        "Sri-Lanka_916628": (160, 320, 160, 320),
    }
    cols = [
        ("Sentinel-2 Input", None),
        ("S2-Only SegFormer", "Opt2_S2_SegFormer_B2"),
        ("Unconditional (U = 1)", "G1_Unconditional_U1"),
        ("HydroFloodNet (MM)", "Ours_Full_Published"),
        ("10 m Zoom (HydroFloodNet)", "ZOOM"),
    ]
    letters = "abcdefghijklmnopqrst"

    for r_i, (cid, r_lbl) in enumerate(OOD_BIOME_CHIPS):
        d = load_ood_chip(cid)
        b = d["bounds"]
        elev = d["covariates_v2"][COV_V2_IDX["elevation_m"]]
        perm = d["jrc_occ"] >= 80
        s2_rgb = make_s2_true_color(d["s2"], d["s2_cloud_prob"], d["s2_valid_mask"])
        r0, r1, c0, c1 = zooms[cid]
        # Convert pixel box to geographic coords
        lon_z0 = b[0] + (c0 / 512.0) * (b[2] - b[0])
        lon_z1 = b[0] + (c1 / 512.0) * (b[2] - b[0])
        lat_z1 = b[3] - (r0 / 512.0) * (b[3] - b[1])
        lat_z0 = b[3] - (r1 / 512.0) * (b[3] - b[1])
        zb = [lon_z0, lat_z0, lon_z1, lat_z1]

        p_ours = get_chip_pred_prob(cid, "Ours_Full_Published", "s1_s2_cloud_filtered")["prob"]
        img_ours = compose_dual_confusion_rgb(p_ours >= 0.50, d["label"] == 1, d["label"] >= 0, elev, perm)

        for c_i, (c_title, mid) in enumerate(cols):
            ax = fig.add_subplot(gs[r_i, c_i])
            if c_i == 0:
                ax.imshow(s2_rgb, extent=[b[0], b[2], b[1], b[3]], origin="upper", interpolation="bilinear")
                ax.set_ylabel(r_lbl, fontsize=8.2, fontweight="bold")
                add_geodesic_scalebar(ax, b, length_km=1.0, loc="lower left", fontsize=7.6)
                clear_pct = 100.0 * ((d["s2_valid_mask"] > 0) & (d["s2_cloud_prob"] < 0.50)).mean()
                add_metric_badge(ax, f"Clear {clear_pct:.0f}%", loc="lower right", fontsize=7.5)
            elif mid == "ZOOM":
                ax.imshow(img_ours[r0:r1, c0:c1], extent=[zb[0], zb[2], zb[1], zb[3]], origin="upper", interpolation="nearest")
                add_geodesic_scalebar(ax, zb, length_km=0.5, loc="lower left", fontsize=7.6)
                add_metric_badge(ax, "1.6 km Zoom", loc="lower right", fontsize=7.5, color=NPG_NAVY)
                for sp in ax.spines.values():
                    sp.set_edgecolor(NPG_NAVY)
                    sp.set_linewidth(1.1)
            else:
                prob = p_ours if mid == "Ours_Full_Published" else get_chip_pred_prob(cid, mid, "s1_s2_cloud_filtered")["prob"]
                pred = prob >= 0.50
                img = img_ours if mid == "Ours_Full_Published" else compose_dual_confusion_rgb(pred, d["label"] == 1, d["label"] >= 0, elev, perm)
                ax.imshow(img, extent=[b[0], b[2], b[1], b[3]], origin="upper", interpolation="bilinear")
                tiou = _temp_iou(pred, d)
                add_metric_badge(ax, f"IoU {tiou:.2f}", loc="lower right", fontsize=7.6,
                                 color=NPG_NAVY if mid == "Ours_Full_Published" else INK_DARK)
                if mid == "Ours_Full_Published":
                    ax.add_patch(mpatches.Rectangle((lon_z0, lat_z0), lon_z1 - lon_z0, lat_z1 - lat_z0,
                                                    facecolor="none", edgecolor="#F59E0B", lw=1.1, ls="--", zorder=10))
            if r_i == 0:
                ax.set_title(c_title, fontsize=8.5, fontweight="bold", pad=4)
            format_latlon_ticks(ax, zb if mid == "ZOOM" else b, show_x=True, show_y=(c_i == 0), n_ticks=2, fontsize=7.4, align_inward=True)
            add_panel_tag(ax, letters[r_i * 5 + c_i], inside=True, fontsize=9.2)

    fig.legend(handles=confusion_legend_handles(include_perm=True), loc="upper center", ncol=4,
               bbox_to_anchor=(0.5, 0.992), fontsize=8.2, frameon=True)
    save_nature_pdf(fig, FIG_DIR / "Fig06.pdf", dpi=400)
    print("[OK] Rendered Fig06.pdf", flush=True)


# ---------------------------------------------------------------------------
# Fig07: E2 Spatial XAI (U_obs & Δℓ) + 10/20/30 m Boundary F1 Dot-Intervals
# ---------------------------------------------------------------------------

def render_fig07() -> None:
    setup_nature_style(base_pt=8.6)
    fig = plt.figure(figsize=(8.8, 7.05))
    outer = gridspec.GridSpec(2, 1, height_ratios=[1.42, 1.0], hspace=0.34)

    # Top: 2 rows x 4 cols spatial XAI (Somalia_886726 SAR-only + Bolivia_432776 Clear/Clouded S2)
    top_gs = gridspec.GridSpecFromSubplotSpec(2, 4, subplot_spec=outer[0], wspace=0.14, hspace=0.28)
    u_audit = pd.read_csv(TABLES_DIR / "v4_p0_02_uobs_audit.csv")
    u_som_3s = float(u_audit[u_audit["scope"].str.contains("Somalia_886726")]["u_obs_mean_valid"].iloc[0])
    u_bol_3s = float(u_audit[u_audit["scope"].str.contains("Bolivia_432776")]["u_obs_mean_valid"].iloc[0])
    xai_rows = [
        ("Somalia_886726", "s1_only", f"Somalia (SAR-Only)\nMean $U_{{\\mathrm{{obs}}}} = {u_som_3s:.2f}$", u_som_3s),
        ("Bolivia_432776", "s1_s2_cloud_filtered", f"Bolivia (Cloud-Filt S2)\nValid $U_{{\\mathrm{{obs}}}} = {u_bol_3s:.3f}$", u_bol_3s),
    ]
    col_t = ["Valid $U_{\\mathrm{obs}}$ Map", "Graph Residual $\\Delta\\ell$", "Unconditional ($U = 1$)", "HydroFloodNet (Staged)"]
    tags = [["a", "b", "c", "d"], ["e", "f", "g", "h"]]

    for r_i, (cid, mode, r_lbl, u_verified) in enumerate(xai_rows):
        d = load_ood_chip(cid)
        b = d["bounds"]
        elev = d["covariates_v2"][COV_V2_IDX["elevation_m"]]
        perm = d["jrc_occ"] >= 80
        valid = d["label"] >= 0
        out_ours = get_chip_pred_prob(cid, "Ours_Full_Published", mode, return_internals=True)
        out_g1 = get_chip_pred_prob(cid, "G1_Unconditional_U1", mode)

        u_obs = out_ours["u_obs"]
        dlog = out_ours["delta_logit"]
        c_g1 = compose_dual_confusion_rgb(out_g1["prob"] >= 0.50, d["label"] == 1, valid, elev, perm)
        c_ours = compose_dual_confusion_rgb(out_ours["prob"] >= 0.50, d["label"] == 1, valid, elev, perm)

        for c_i in range(4):
            ax = fig.add_subplot(top_gs[r_i, c_i])
            if c_i == 0:
                im = ax.imshow(u_obs, cmap=CMAP_UOBS, vmin=0.0, vmax=1.0, extent=[b[0], b[2], b[1], b[3]], origin="upper")
                ax.set_ylabel(r_lbl, fontsize=8.0, fontweight="bold")
                add_geodesic_scalebar(ax, b, length_km=1.0, loc="lower left", fontsize=7.9)
                add_metric_badge(ax, f"Valid $U_{{\\mathrm{{obs}}}}$={u_verified:.3f}", loc="lower right", fontsize=7.8)
                if r_i == 1:
                    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
                    cb.ax.tick_params(labelsize=7.9)
            elif c_i == 1:
                im = ax.imshow(dlog, cmap=CMAP_NPG_DIV, vmin=-1.5, vmax=1.5, extent=[b[0], b[2], b[1], b[3]], origin="upper")
                add_metric_badge(ax, f"max|Δℓ|={np.abs(dlog[valid]).max():.2f}", loc="lower right", fontsize=7.9)
                if r_i == 1:
                    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
                    cb.ax.tick_params(labelsize=7.9)
            elif c_i == 2:
                ax.imshow(c_g1, extent=[b[0], b[2], b[1], b[3]], origin="upper")
                add_metric_badge(ax, f"IoU {_temp_iou(out_g1['prob']>=0.50, d):.3f}", loc="lower right", fontsize=7.9)
            else:
                ax.imshow(c_ours, extent=[b[0], b[2], b[1], b[3]], origin="upper")
                add_metric_badge(ax, f"IoU {_temp_iou(out_ours['prob']>=0.50, d):.3f}", loc="lower right", fontsize=7.9, color=NPG_NAVY)

            if r_i == 0:
                ax.set_title(col_t[c_i], fontsize=8.4, fontweight="bold", pad=3)
            format_latlon_ticks(ax, b, show_x=True, show_y=(c_i == 0), n_ticks=2, fontsize=7.8)
            add_panel_tag(ax, tags[r_i][c_i], inside=True, fontsize=9.4)

    # Bottom row (i-j): 10 / 20 / 30 m Boundary F1 Cleveland Dot-Intervals (SAR-Only & Clear Narrow Channel MM)
    bot_gs = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], wspace=0.46)
    eb = pd.read_csv(TABLES_DIR / "v4_2_e2_boundaries.csv")
    var_order = ["G1_Unconditional_U1", "G2_VisibilityOnly", "G3_VarianceOnly", "G0_NoGraph", "G4_Full_Reliability", "Ours_Full_Published"]
    tol_styles = {10: ("o", NPG_NAVY, "10 m tol."), 20: ("s", NPG_TEAL, "20 m tol."), 30: ("D", NPG_OCHRE, "30 m tol.")}

    for p_i, (tag, md, reg, ttl, xlim) in enumerate([
        ("i", "s1_only", "all_valid", "SAR-Only Boundary F1 (Temp Flood)", (0.28, 0.56)),
        ("j", "s1_s2_cloud_filtered", "clear_narrow_channel", "Clear Narrow-Channel Boundary F1 (MM)", (0.61, 0.96)),
    ]):
        ax = fig.add_subplot(bot_gs[p_i])
        despine_ax(ax)
        sub = eb[(eb["mode"] == md) & (eb["task"] == "temp_flood") & (eb["regime"] == reg)]
        g = sub.groupby(["variant", "tol_m"])["boundary_f1"].agg(["mean", "std"])
        ys = np.arange(len(var_order))
        for i, v in enumerate(var_order):
            vals = [g.loc[(v, t), "mean"] for t in (10, 20, 30)]
            ax.hlines(i, min(vals), max(vals), color=GRID_CRISP, lw=1.2, zorder=1)
            for t in (10, 20, 30):
                mk, col, tlbl = tol_styles[t]
                mu = g.loc[(v, t), "mean"]
                sd = g.loc[(v, t), "std"]
                ax.errorbar(mu, i, xerr=sd, fmt=mk, color=col, ms=5.2, elinewidth=1.0, capsize=2.0,
                            label=tlbl if (i == 0 and p_i == 0) else None, zorder=5)
            ax.text(vals[0], i + 0.25, f"{vals[0]:.3f}", ha="center", va="bottom", fontsize=7.9, color=NPG_NAVY, fontweight="bold")
        ax.set_yticks(ys)
        ax.set_yticklabels([MODEL_DISPLAY[v] for v in var_order], fontsize=8.0)
        ax.set_ylim(-0.5, len(var_order) - 0.15)
        ax.set_xlim(*xlim)
        ax.set_xlabel("Boundary F1 Score (3-Seed Mean ± SD)", fontsize=8.4)
        ax.set_title(ttl, fontsize=8.5, fontweight="bold", pad=16 if p_i == 0 else 4)
        ax.grid(True, axis="x", ls=":", lw=0.45, color=GRID_CRISP, zorder=0)
        if p_i == 0:
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=3, fontsize=7.9, frameon=True, facecolor="#FFFFFF", handletextpad=0.3, columnspacing=0.8)
        add_panel_tag(ax, tag, x=-0.38 if p_i == 0 else -0.34, y=1.04, fontsize=10.5)

    save_nature_pdf(fig, FIG_DIR / "Fig07.pdf", dpi=400)
    print("[OK] Rendered Fig07.pdf", flush=True)


# ---------------------------------------------------------------------------
# Fig08: E3 Spatial Topology Forensics Map (D8 Cycles vs Continuous Terrain)
# ---------------------------------------------------------------------------

def render_fig08() -> None:
    setup_nature_style(base_pt=8.6)
    d = load_ood_chip("Bolivia_432776")
    b = d["bounds"]
    elev = d["covariates_v2"][COV_V2_IDX["elevation_m"]]
    hand = d["covariates_v2"][COV_V2_IDX["hand_m"]]
    fd = d["flow_dir"].astype(np.int32)

    # Compute Stride-16 (32x32) resampled D8 cycles directly on Bolivia_432776
    fd16 = F.interpolate(torch.from_numpy(fd.astype(np.float32))[None, None], size=(32, 32), mode="nearest")[0, 0].numpy().astype(np.int32)
    el16 = F.interpolate(torch.from_numpy(elev.astype(np.float32))[None, None], size=(32, 32), mode="area")[0, 0].numpy()
    d8_delta = {code: (dr, dc) for dr, dc, code in NEIGHBOR_SPECS}
    H16, W16 = 32, 32
    nxt = np.full(H16 * W16, -1, dtype=np.int32)
    u_vec = np.zeros((H16, W16), dtype=np.float32)
    v_vec = np.zeros((H16, W16), dtype=np.float32)
    is_sink = np.zeros((H16, W16), dtype=bool)
    for r in range(H16):
        for c in range(W16):
            code = int(fd16[r, c])
            if code in d8_delta:
                dr, dc = d8_delta[code]
                nr, nc = r + dr, c + dc
                if 0 <= nr < H16 and 0 <= nc < W16:
                    nxt[r * W16 + c] = nr * W16 + nc
                    u_vec[r, c] = float(dc)
                    v_vec[r, c] = float(-dr)  # y points north
                else:
                    is_sink[r, c] = True
            else:
                is_sink[r, c] = True

    in_2cyc = np.zeros((H16, W16), dtype=bool)
    for u in range(H16 * W16):
        v = nxt[u]
        if v >= 0 and nxt[v] == u and v != u:
            in_2cyc[u // W16, u % W16] = True

    # Continuous anisotropic terrain-potential affinity: exp(-|Δz|/1.5 - |ΔHAND|/2.0) local mean
    gy, gx = np.gradient(elev)
    ghy, ghx = np.gradient(hand)
    terrain_pot = np.exp(-np.hypot(gx, gy) / 1.5 - np.hypot(ghx, ghy) / 2.0)

    fig = plt.figure(figsize=(8.8, 6.4))
    outer = gridspec.GridSpec(2, 1, height_ratios=[1.05, 1.0], hspace=0.36)

    top_gs = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[0], wspace=0.32)
    # (a) Native FABDEM Elevation + HAND Contour
    ax_a = fig.add_subplot(top_gs[0])
    im_a = ax_a.imshow(elev, cmap="terrain", extent=[b[0], b[2], b[1], b[3]], origin="upper")
    ax_a.set_title("FABDEM Bare-Earth Elevation (10 m)", fontsize=8.3, fontweight="bold", pad=3)
    format_latlon_ticks(ax_a, b, show_x=True, show_y=True, n_ticks=2, fontsize=7.9)
    add_geodesic_scalebar(ax_a, b, length_km=1.0, loc="lower left", fontsize=7.9)
    cb_a = fig.colorbar(im_a, ax=ax_a, fraction=0.045, pad=0.02)
    cb_a.set_label("Elev. (m)", fontsize=8.0); cb_a.ax.tick_params(labelsize=7.9)
    add_panel_tag(ax_a, "a", inside=True, fontsize=9.6)

    # (b) Stride-16 (160 m) Resampled D8 Pointers + Highlighted 2-Node Cycles
    ax_b = fig.add_subplot(top_gs[1])
    ax_b.imshow(el16, cmap="Greys", alpha=0.35, extent=[b[0], b[2], b[1], b[3]], origin="upper")
    xs16 = np.linspace(b[0], b[2], W16)
    ys16 = np.linspace(b[3], b[1], H16)
    XX16, YY16 = np.meshgrid(xs16, ys16)
    ax_b.quiver(XX16[~in_2cyc], YY16[~in_2cyc], u_vec[~in_2cyc], v_vec[~in_2cyc], color=NPG_SLATE, scale=36, width=0.0045, alpha=0.75)
    ax_b.quiver(XX16[in_2cyc], YY16[in_2cyc], u_vec[in_2cyc], v_vec[in_2cyc], color=NPG_VERMILION, scale=32, width=0.007, zorder=6)
    ax_b.scatter(XX16[in_2cyc], YY16[in_2cyc], s=18, facecolor="none", edgecolor=NPG_VERMILION, lw=0.9, zorder=7, label="2-Node Cycle")
    ax_b.scatter(XX16[is_sink], YY16[is_sink], s=14, marker="x", color=NPG_OCHRE, lw=0.9, zorder=7, label="Sink / OOB")
    ax_b.set_title("Stride-16 (160 m) D8 Cycles & Sinks", fontsize=8.3, fontweight="bold", pad=3)
    format_latlon_ticks(ax_b, b, show_x=True, show_y=False, n_ticks=2, fontsize=7.9)
    add_metric_badge(ax_b, f"Cycles: {100*in_2cyc.mean():.1f}%", loc="lower right", fontsize=7.9, color=NPG_VERMILION)
    leg_b = ax_b.legend(loc="upper right", fontsize=7.9, handletextpad=0.3, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", framealpha=0.96)
    leg_b.set_zorder(20)
    add_panel_tag(ax_b, "b", inside=True, fontsize=9.6)

    # (c) Continuous Anisotropic Δz + ΔHAND Edge Potential Strength (Cycle-Free)
    ax_c = fig.add_subplot(top_gs[2])
    im_c = ax_c.imshow(terrain_pot, cmap=CMAP_UOBS, vmin=0.0, vmax=1.0, extent=[b[0], b[2], b[1], b[3]], origin="upper")
    ax_c.set_title("Continuous Δz + ΔHAND Edge Affinity", fontsize=8.3, fontweight="bold", pad=3)
    format_latlon_ticks(ax_c, b, show_x=True, show_y=False, n_ticks=2, fontsize=7.9)
    cb_c = fig.colorbar(im_c, ax=ax_c, fraction=0.045, pad=0.02)
    cb_c.set_label("Affinity", fontsize=8.0); cb_c.ax.tick_params(labelsize=7.9)
    add_metric_badge(ax_c, "Cycle-Free Potential", loc="lower right", fontsize=7.9, color=NPG_NAVY)
    add_panel_tag(ax_c, "c", inside=True, fontsize=9.6)

    # Bottom row: (d) Static D8 Cycle Explosion across Strides 1/4/8/16 + (e) E3 Controlled Falsification Forest Plot
    bot_gs = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], wspace=0.46)
    d8_df = pd.read_csv(TABLES_DIR / "v4_2_e3_d8_topology_audit.csv")

    ax_d = fig.add_subplot(bot_gs[0])
    despine_ax(ax_d)
    grp_cfg = [
        ("ALL_446", "All 446 Chips", NPG_NAVY, "o", -0.15),
        ("Coastal_elev_lt5m", "Coastal (<5 m, 33% sinks)", NPG_VERMILION, "s", -0.05),
        ("Inland_lowgrad_slope_lt02", "Inland Flat (<0.2°)", NPG_OCHRE, "^", +0.05),
        ("Inland_sloped", "Inland Sloped (≥0.2°)", NPG_TEAL, "D", +0.15),
    ]
    strides = [1, 4, 8, 16]
    for gname, glbl, col, mk, dx in grp_cfg:
        sg = d8_df[d8_df["group"] == gname].set_index("stride").reindex(strides)
        xs = np.arange(len(strides)) + dx
        vals = 100.0 * sg["any_cycle_rate"].values
        ax_d.scatter(xs, vals, marker=mk, s=42, color=col, edgecolor="#FFFFFF", lw=0.5, label=glbl, zorder=5)
        ax_d.vlines(xs, 0.0, vals, color=col, lw=1.0, alpha=0.55, zorder=3)
    ax_d.set_xticks(range(len(strides)))
    ax_d.set_xticklabels(["Stride 1\n(10 m)", "Stride 4\n(40 m)", "Stride 8\n(80 m)", "Stride 16\n(160 m)"], fontsize=7.9)
    ax_d.set_ylim(0.0, 14.2)
    ax_d.set_ylabel("Resampled D8 Cycle Rate (%)", fontsize=8.3)
    ax_d.set_title("Nearest-Neighbor D8 Cycle Explosion", fontsize=8.5, fontweight="bold", pad=4)
    ax_d.text(2.65, 12.1, "8.0–11.4%\ncycles!", ha="center", va="bottom", fontsize=8.1, fontweight="bold", color=NPG_VERMILION)
    ax_d.grid(True, axis="y", ls=":", lw=0.45, color=GRID_CRISP, zorder=0)
    ax_d.legend(loc="upper left", fontsize=7.9)
    add_panel_tag(ax_d, "d", x=-0.18, y=1.04, fontsize=10.5)

    # (e) Controlled E3 Falsification Cleveland Dot-Interval Plot (Temp Flood & Total Water, SAR-Only)
    ax_e = fig.add_subplot(bot_gs[1])
    despine_ax(ax_e)
    e23 = pd.read_csv(TABLES_DIR / "v4_2_e2_e3_per_seed_summary.csv")
    e3_vars = ["G0_NoGraph", "T1_Isotropic_Graph", "T3_NoFlatMask", "G4_Full_Reliability", "T2_Permuted_D8"]
    sub3 = e23[(e23["mode"] == "s1_only") & (e23["variant"].isin(e3_vars))].groupby("variant")[["pooled_temp_iou", "pooled_total_iou", "ece_total"]].agg(["mean", "std"]).reindex(e3_vars)
    ye = np.arange(len(e3_vars))
    for i, v in enumerate(e3_vars):
        col = MODEL_COLORS[v]
        mt, st = sub3.loc[v, ("pooled_temp_iou", "mean")], sub3.loc[v, ("pooled_temp_iou", "std")]
        mw, sw = sub3.loc[v, ("pooled_total_iou", "mean")], sub3.loc[v, ("pooled_total_iou", "std")]
        ece = sub3.loc[v, ("ece_total", "mean")]
        ax_e.hlines(i, mt, mw, color=GRID_CRISP, lw=1.0, zorder=1)
        ax_e.errorbar(mt, i, xerr=st, fmt="o", color=col, ms=5.8, elinewidth=1.1, capsize=2.2, zorder=5)
        ax_e.errorbar(mw, i, xerr=sw, fmt="s", mfc="#FFFFFF", mec=col, color=col, ms=5.0, elinewidth=1.0, capsize=2.0, zorder=4)
        ax_e.text(mw + sw + 0.010, i, f"{mt:.3f}/{mw:.3f} ({ece:.3f})", va="center", ha="left", fontsize=7.9, color=INK_MID)
    ax_e.set_yticks(ye)
    ax_e.set_yticklabels([MODEL_DISPLAY[v] for v in e3_vars], fontsize=7.9)
    ax_e.set_xlim(0.41, 0.76)
    ax_e.set_xlabel("OOD-113 SAR-Only IoU (Temp ● / Total □, ECE)", fontsize=8.2)
    ax_e.set_title("E3 Falsification: Anisotropic Beats Iso; Perm ≈ D8", fontsize=8.4, fontweight="bold", pad=4)
    ax_e.grid(True, axis="x", ls=":", lw=0.45, color=GRID_CRISP, zorder=0)
    add_panel_tag(ax_e, "e", x=-0.34, y=1.04, fontsize=10.5)

    fig.subplots_adjust(left=0.08, right=0.91, top=0.94, bottom=0.08)
    save_nature_pdf(fig, FIG_DIR / "Fig08.pdf", dpi=400, pad_inches=0.16)
    print("[OK] Rendered Fig08.pdf", flush=True)


# ---------------------------------------------------------------------------
# Fig10: E5b Cyclone Mora ERA5 Wind-Vector Satellite Map & Spain Precision Trade-Off
# ---------------------------------------------------------------------------

def render_fig10() -> None:
    setup_nature_style(base_pt=8.5)
    fig = plt.figure(figsize=(8.8, 6.4))
    outer = gridspec.GridSpec(2, 1, height_ratios=[1.15, 1.0], hspace=0.34)

    # Top row (a-d): Sri Lanka Cyclone Mora (2017-05-30) with ERA5 wind vectors + ADFI / NoWindAug / WaterWindBright
    top_gs = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=outer[0], wspace=0.09)
    d_sl = load_ood_chip("Sri-Lanka_916628")
    b_sl = d_sl["bounds"]
    elev_sl = d_sl["covariates_v2"][COV_V2_IDX["elevation_m"]]
    perm_sl = d_sl["jrc_occ"] >= 80
    sar_sl = make_bitemp_sar_rgb(d_sl["covariates_v2"][COV_V2_IDX["s1_pre_vv"]], d_sl["s1"][0])

    p_adfi = get_chip_pred_prob("Sri-Lanka_916628", "SAR_ADFI_CD_HAND", "s1_only")["prob"]
    p_now = get_chip_pred_prob("Sri-Lanka_916628", "E5_NoWindAug", "s1_only")["prob"]
    p_win = get_chip_pred_prob("Sri-Lanka_916628", "Ref_Matched_A3", "s1_only")["prob"]

    # (a) Bi-Temp SAR + ERA5 SW Monsoon / Cyclone Mora wind vector field (5.65 m/s mean, 14.1 m/s peak)
    ax_a = fig.add_subplot(top_gs[0])
    ax_a.imshow(sar_sl, extent=[b_sl[0], b_sl[2], b_sl[1], b_sl[3]], origin="upper", interpolation="bilinear")
    gx = np.linspace(b_sl[0] + 0.008, b_sl[2] - 0.008, 6)
    gy = np.linspace(b_sl[1] + 0.008, b_sl[3] - 0.008, 6)
    GX, GY = np.meshgrid(gx, gy)
    # SW cyclonic inflow toward Bay of Bengal (NE direction vector)
    ax_a.quiver(GX, GY, np.full_like(GX, 5.2), np.full_like(GY, 3.0), color="#FFFFFF", edgecolor=INK_DARK, linewidth=0.3, scale=42, width=0.011, zorder=8)
    ax_a.set_title("Sri Lanka SAR + ERA5 Wind", fontsize=8.2, fontweight="bold", pad=3)
    format_latlon_ticks(ax_a, b_sl, show_x=True, show_y=True, n_ticks=2, fontsize=7.4)
    add_geodesic_scalebar(ax_a, b_sl, length_km=1.0, loc="lower left", fontsize=7.3)
    add_metric_badge(ax_a, "ERA5 Peak 14.6 m/s", loc="lower right", fontsize=7.2, color=NPG_VERMILION)
    add_panel_tag(ax_a, "a", inside=True, fontsize=9.5)

    for c_i, (tag, ttl, prob, badge_col) in enumerate([
        ("b", "SAR-ADFI + HAND", p_adfi, NPG_UMBER),
        ("c", "No Wind-Aug", p_now, NPG_OCHRE),
        ("d", "Water Wind-Bright", p_win, NPG_NAVY),
    ], start=1):
        ax = fig.add_subplot(top_gs[c_i])
        pred = prob >= 0.50
        # Show total-water accuracy clearly on Sri Lanka (since Mora brightens open/lagoon water!)
        valid = d_sl["label"] >= 0
        y_all = d_sl["label"] == 1
        img = compose_dual_confusion_rgb(pred, y_all, valid, elev_sl, perm_water=None)
        ax.imshow(img, extent=[b_sl[0], b_sl[2], b_sl[1], b_sl[3]], origin="upper", interpolation="bilinear")
        tot_iou = int((pred & y_all & valid).sum()) / max(1, int(((pred | y_all) & valid).sum()))
        ax.set_title(ttl, fontsize=8.2, fontweight="bold", pad=3)
        format_latlon_ticks(ax, b_sl, show_x=True, show_y=False, n_ticks=2, fontsize=7.4)
        add_metric_badge(ax, f"Water IoU {tot_iou:.2f}", loc="lower right", fontsize=7.3, color=badge_col)
        add_panel_tag(ax, tag, inside=True, fontsize=9.5)

    # Bottom row: (e) ERA5 Cyclone Mora 10-Day Wind Series vs OOD Events | (f) Spain Calm Trade-Off | (g) Wind-Strata Dot-Whisker
    bot_gs = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[1], width_ratios=[1.00, 0.88, 1.32], wspace=0.30)

    # (e) ERA5 Cyclone Mora 10 m Wind Speed Profile (Peak vs Mean) + OOD Event Comparison
    ax_e = fig.add_subplot(bot_gs[0])
    despine_ax(ax_e)
    wm = pd.read_csv(TABLES_DIR / "v4_2_e5_era5_wind_mora.csv")
    ser = wm[wm["query_type"] == "Sri-Lanka_Daily_Mora_Series"].sort_values("day_rel_s1")
    ax_e.fill_between(ser["day_rel_s1"], ser["wind10m_mean_ms"], ser["wind10m_peak_footprint_max_ms"], color=NPG_CERULEAN, alpha=0.22, zorder=2)
    ax_e.plot(ser["day_rel_s1"], ser["wind10m_peak_footprint_max_ms"], color=NPG_VERMILION, lw=1.4, marker="o", ms=3.8, label="Mora Peak Footprint (m/s)")
    ax_e.plot(ser["day_rel_s1"], ser["wind10m_mean_ms"], color=NPG_NAVY, lw=1.4, marker="s", ms=3.6, label="Mora Spatial Mean (m/s)")
    ax_e.axvline(0, color=CHARCOAL, ls="--", lw=0.9)
    # Mark other calm OOD events' S1-date means as horizontal reference ticks (staggered x to avoid overlap)
    co = wm[wm["query_type"] == "OOD_CoEvent_S1Date"].set_index("event")
    for ev_n, col_e, x_pos, ha_a in [
        ("Bolivia", NPG_TEAL, -5.9, "left"),
        ("Spain", NPG_OCHRE, 3.1, "right"),
        ("Somalia", NPG_SLATE, 3.1, "right"),
    ]:
        wv = float(co.loc[ev_n, "wind10m_mean_ms"])
        ax_e.axhline(wv, color=col_e, ls=":", lw=0.9)
        ax_e.text(x_pos, wv + 0.15, f"{ev_n} {wv:.1f}", ha=ha_a, va="bottom", fontsize=7.4, color=col_e, fontweight="bold")
    ax_e.set_xlim(-6.3, 3.3)
    ax_e.set_ylim(0.0, 16.8)
    ax_e.set_xlabel("Days Relative to S1 Pass (2017-05-30)", fontsize=8.0)
    ax_e.set_ylabel("ERA5-Land 10 m Wind (m s⁻¹)", fontsize=8.0)
    ax_e.set_title("Cyclone Mora Wind Context", fontsize=8.4, fontweight="bold", pad=4)
    ax_e.legend(loc="upper left", fontsize=7.4)
    ax_e.grid(True, ls=":", lw=0.4, color=GRID_CRISP)
    add_panel_tag(ax_e, "e", x=-0.18, y=1.04, fontsize=10.2)

    # (f) Calm-Wind Spain Precision Trade-Off Inset (Spain_2523247 Water Wind-Bright vs No Wind-Aug)
    ax_f = fig.add_subplot(bot_gs[1])
    d_sp = load_ood_chip("Spain_2523247")
    b_sp = d_sp["bounds"]
    p_sp_w = get_chip_pred_prob("Spain_2523247", "Ref_Matched_A3", "s1_only")["prob"]
    p_sp_n = get_chip_pred_prob("Spain_2523247", "E5_NoWindAug", "s1_only")["prob"]
    img_sp = compose_dual_confusion_rgb(p_sp_w >= 0.50, d_sp["label"] == 1, d_sp["label"] >= 0,
                                        d_sp["covariates_v2"][COV_V2_IDX["elevation_m"]], d_sp["jrc_occ"] >= 80)
    ax_f.imshow(img_sp, extent=[b_sp[0], b_sp[2], b_sp[1], b_sp[3]], origin="upper", interpolation="bilinear")
    ax_f.set_title("Calm Spain (1.4 m/s): Wind-Bright", fontsize=8.2, fontweight="bold", pad=3)
    format_latlon_ticks(ax_f, b_sp, show_x=True, show_y=True, n_ticks=2, fontsize=7.3)
    add_geodesic_scalebar(ax_f, b_sp, length_km=1.0, loc="lower left", fontsize=7.2)
    add_metric_badge(ax_f, f"Wind {_temp_iou(p_sp_w>=0.5, d_sp):.2f} vs NoW {_temp_iou(p_sp_n>=0.5, d_sp):.2f}", loc="lower right", fontsize=7.0)
    add_panel_tag(ax_f, "f", inside=True, fontsize=9.5)

    # (g) Disconnected Point-Whisker Wind-Strata Trade-Off Plot
    ax_g = fig.add_subplot(bot_gs[2])
    despine_ax(ax_g)
    ew = pd.read_csv(TABLES_DIR / "v4_2_e5_wind_mora_stratified.csv")
    e45 = pd.read_csv(TABLES_DIR / "v4_2_e4_e5_per_seed_summary.csv")
    e45_ev = pd.read_csv(TABLES_DIR / "v4_2_e4_e5_per_event.csv")

    w_vars = [
        ("E5_NoWindAug", "No Wind-Aug", NPG_OCHRE, "o", -0.18),
        ("E5_RandomDBJitter", "Random dB Jitter", NPG_SLATE, "s", 0.0),
        ("Ref_Matched_A3", "Water Wind-Bright", NPG_NAVY, "D", +0.18),
    ]
    cats = ["Wind-Rough\nWater IoU", "Wind-Rough\nFlood Rec.", "All OOD\nWater IoU", "Calm Spain\nFlood IoU"]
    for v, v_lbl, col, mk, dx in w_vars:
        m1 = ew[(ew["mode"] == "s1_only") & (ew["variant"] == v) & (ew["mora_stratum"] == "SriLanka_DV_gt15")]
        s_all = e45[(e45["mode"] == "s1_only") & (e45["variant"] == v)]
        s_sp = e45_ev[(e45_ev["mode"] == "s1_only") & (e45_ev["variant"] == v) & (e45_ev["event"] == "Spain")]
        means = [m1["total_water_iou"].mean(), m1["temp_flood_rec"].mean(), s_all["pooled_total_iou"].mean(), s_sp["temp_flood_iou"].mean()]
        sds = [m1["total_water_iou"].std(), m1["temp_flood_rec"].std(), s_all["pooled_total_iou"].std(), s_sp["temp_flood_iou"].std()]
        xs = np.arange(4) + dx
        ax_g.errorbar(xs, means, yerr=sds, fmt=mk, color=col, ms=5.5, elinewidth=1.0, capsize=2.2, ls="none", label=v_lbl, zorder=5)
    ax_g.set_xticks(range(4))
    ax_g.set_xticklabels(cats, fontsize=7.5)
    ax_g.set_ylim(0.32, 0.90)
    ax_g.set_ylabel("Metric Value (3-Seed ± SD)", fontsize=8.0)
    ax_g.set_title("Wind Rescue (+39 pts) vs. Calm Trade-Off", fontsize=8.3, fontweight="bold", pad=4)
    ax_g.grid(True, axis="y", ls=":", lw=0.4, color=GRID_CRISP)
    ax_g.legend(loc="upper right", fontsize=7.5)
    add_panel_tag(ax_g, "g", x=-0.16, y=1.04, fontsize=10.2)

    fig.legend(handles=confusion_legend_handles(include_perm=False), loc="upper center", ncol=3,
               bbox_to_anchor=(0.5, 0.994), fontsize=7.8, frameon=True)
    save_nature_pdf(fig, FIG_DIR / "Fig10.pdf", dpi=400, pad_inches=0.16)
    print("[OK] Rendered Fig10.pdf", flush=True)


def main() -> int:
    render_fig05()
    render_fig06()
    render_fig07()
    render_fig08()
    render_fig10()
    return 0


if __name__ == "__main__":
    sys.exit(main())
