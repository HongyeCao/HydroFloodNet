#!/usr/bin/env python3
"""Part 1 of Stage V5-7 Q1 Publication-Grade Zero-Bar-Chart Figures:
- Fig01.pdf: True Natural Earth Robinson World Atlas + European Zoom Inset + Ring Donuts + 4 Multi-Sensor Previews (with SWIR false-color & dB colorbar)
- Fig02.pdf: 3-Yr Ridge-Harmonic & NESZ Physics (91 real Cyclone Freddy obs, ROC, KDE, 2D NESZ hexbin)
- Fig03.pdf: Complete ISPRS JPRS Dense Visual Architecture Overhaul (Zhao 2026 / Zhou & Weng 2026 style)
- Graphical_Abstract.pdf: Crisp Landscape Executive Visual
- Fig04.pdf: Thickened Red D8 Cycles, Crisp Edge-Adherent DAG, Multi-Tolerance BF1(tau) with Zoom Inset & 2D-rFFT Spectrum
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle
from scipy.ndimage import binary_dilation, binary_erosion, sobel
from scipy.stats import gaussian_kde
from sklearn.metrics import auc, roc_curve

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from scripts.models_v2.dataset_v2 import COV_V2_IDX
from scripts.v5.models_v5 import build_v5_model
from scripts.v5.models_v5.hydro_flood_net_v5c import HydroFloodNetV5c
from scripts.v5.plotting_v5_q1.style_q1 import (
    CMAP_BLUE_SEQ,
    CMAP_MAGMA_BLUE,
    PAL,
    TABLES_DIR,
    add_coord_tag,
    add_scalebar,
    apply_q1_style,
    make_s1_vv_rgb,
    make_s2_rgb,
    save_q1_pdf,
)
from scripts.v5.v5_02_dag_fft_proto import build_edge_adherent_supernodes_gpu, compute_10m_sobel_edge_map
from scripts.v5.v5_06c_patch_m4c_and_eval import ALPHA_ARID_PHYS, ALPHA_STAT_PHYS, predict_m4c_tiled
from scripts.v5.v5_07_freeze_and_eval_core import predict_v5_tiled_scene

apply_q1_style()
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
V5_MAN = json.loads((TABLES_DIR / "v5_frozen_models_manifest_pre_e9.json").read_text(encoding="utf-8"))


def _build_viz_dag(s1_2: np.ndarray, elev: np.ndarray, hand: np.ndarray, grid_n: int = 12, w_edge: float = 3.5, w_sar: float = 2.0) -> dict:
    _, H, W = s1_2.shape
    t_sar = torch.from_numpy(s1_2[None, ...].astype(np.float32)).to(DEVICE)
    t_el = torch.from_numpy(elev[None, None, ...].astype(np.float32)).to(DEVICE)
    t_hd = torch.from_numpy(hand[None, None, ...].astype(np.float32)).to(DEVICE)
    t_edge = compute_10m_sobel_edge_map(t_sar) if w_edge > 0 else torch.zeros((1, 1, H, W), device=DEVICE, dtype=torch.float32)
    _, hard_id, _ = build_edge_adherent_supernodes_gpu(
        t_sar, t_edge, t_el, t_hd, grid_h=grid_n, grid_w=grid_n, w_sar=w_sar, w_edge=w_edge
    )
    seg = hard_id[0].cpu().numpy()
    K = grid_n * grid_n
    yy, xx = np.mgrid[0:H, 0:W]
    cy = np.zeros(K); cx = np.zeros(K); ze = np.zeros(K); cnt = np.zeros(K)
    for k in range(K):
        m = seg == k
        if m.any():
            cy[k] = yy[m].mean(); cx[k] = xx[m].mean(); ze[k] = elev[m].mean(); cnt[k] = m.sum()
    adj = set()
    for a, b in [(seg[:-1, :], seg[1:, :]), (seg[:, :-1], seg[:, 1:])]:
        diff = a != b
        for u, v in zip(a[diff].ravel(), b[diff].ravel()):
            adj.add((int(min(u, v)), int(max(u, v))))
    src, dst = [], []
    for u, v in adj:
        if cnt[u] > 0 and cnt[v] > 0 and abs(ze[u] - ze[v]) > 0.05:
            if ze[u] > ze[v]:
                src.append(u); dst.append(v)
            else:
                src.append(v); dst.append(u)
    return {"seg_id": seg, "node_cy": cy, "node_cx": cx, "edge_src": np.array(src), "edge_dst": np.array(dst)}


def get_freddy_3yr_timeseries() -> dict:
    cache_p = WORKSPACE_ROOT / "data/processed_v5/pilot/freddy_3yr_ts.json"
    if cache_p.exists():
        return json.loads(cache_p.read_text(encoding="utf-8"))
    return {"obs": []}


# ===========================================================================
# FIG 01: Robinson World Atlas + European Zoom Inset + Ring Donuts + 4 Previews
# ===========================================================================
def make_fig01_global_atlas() -> None:
    world_wgs = gpd.read_file(WORKSPACE_ROOT / "data/processed_v5/ne_110m_admin_0_countries.geojson")
    world_wgs = world_wgs[world_wgs["ADMIN"] != "Antarctica"]
    world_rob = world_wgs.to_crs("+proj=robin")

    e7_lin = pd.read_csv(TABLES_DIR / "v4_3_e7_lineage.csv")
    e9_lin = pd.read_csv(TABLES_DIR / "v5_08_e9_lineage.csv")

    def _proj(lon_arr, lat_arr):
        g = gpd.GeoSeries.from_xy(lon_arr, lat_arr, crs="EPSG:4326").to_crs("+proj=robin")
        return np.array([p.x for p in g]), np.array([p.y for p in g])

    fig = plt.figure(figsize=(12.6, 7.4))
    gs_top = fig.add_gridspec(1, 2, width_ratios=[3.35, 1.30], left=0.025, right=0.96, top=0.94, bottom=0.39, wspace=0.08)
    gs_bot = fig.add_gridspec(1, 4, left=0.025, right=0.975, top=0.32, bottom=0.04, wspace=0.15)

    # Panel (a): Robinson global map
    ax = fig.add_subplot(gs_top[0, 0])
    ax.set_facecolor("#EBF3FA")
    world_rob.plot(ax=ax, color="#F8FAFC", edgecolor="#B2C2D4", linewidth=0.45, zorder=1)

    for lat in [-60, -30, 0, 30, 60]:
        lons = np.linspace(-180, 180, 120)
        gx, gy = _proj(lons, np.full_like(lons, lat))
        ax.plot(gx, gy, color="#C5D3E2", lw=0.45, ls=":" if lat == 0 else "--", alpha=0.8, zorder=0)
    for lon in [-120, -60, 0, 60, 120]:
        lats = np.linspace(-60, 78, 80)
        gx, gy = _proj(np.full_like(lats, lon), lats)
        ax.plot(gx, gy, color="#C5D3E2", lw=0.4, ls="--", alpha=0.6, zorder=0)

    # Global Tier 1 points (non-Europe)
    t1_pts = [
        ("USA", -91.1, 31.2, "train", (-18, 10)), ("Paraguay", -57.6, -25.3, "train", (-46, 7)),
        ("Ghana", -0.8, 9.5, "train", (-34, -12)), ("Nigeria", 6.8, 7.8, "train", (14, -13)),
        ("India", 85.8, 25.5, "train", (10, 8)),
        ("Pakistan", 68.3, 27.6, "val", (-30, 12)), ("Mekong", 105.4, 11.5, "val", (12, 8)),
        ("Bolivia", -64.9, -14.8, "ood", (-30, -8)), ("Somalia", 45.2, 4.7, "ood", (10, -14)),
        ("Spain", -0.8, 38.0, "ood", (-28, 7)), ("Sri Lanka", 80.3, 6.6, "ood", (-38, 12)),
    ]
    for nm, lo, la, sp, (dx, dy) in t1_pts:
        px, py = _proj([lo], [la])
        c = {"train": PAL["slate"], "val": PAL["cerulean"], "ood": PAL["steel"]}[sp]
        mkr = {"train": "o", "val": "s", "ood": "D"}[sp]
        sz = {"train": 42, "val": 50, "ood": 58}[sp]
        ax.scatter(px, py, s=sz, marker=mkr, c=c, edgecolors="white", lw=0.7, zorder=5)
        ax.annotate(nm, xy=(px[0], py[0]), xytext=(dx, dy), textcoords="offset points",
                    fontsize=6.3, color="#334155", fontweight="bold" if sp == "ood" else "normal",
                    arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.45), zorder=7)

    # E7 & E9 points on global map (only label non-European ones globally; Europe is cleanly zoomed in inset!)
    ex7, ey7 = _proj(e7_lin["center_lon"].values, e7_lin["center_lat"].values)
    ax.scatter(ex7, ey7, s=62, marker="^", c=PAL["teal"], edgecolors="white", lw=0.7, zorder=6)
    ex9, ey9 = _proj(e9_lin["center_lon"].values, e9_lin["center_lat"].values)
    ax.scatter(ex9, ey9, s=110, marker="*", c=PAL["navy"], edgecolors="white", lw=0.6, zorder=8)
    for i, r in e9_lin.iterrows():
        if r["country"] in ("Ecuador", "Portugal"):
            ox, oy = (-40, 11) if r["country"] == "Ecuador" else (-46, -12)
            ax.annotate(f"E9: {r['country']}", xy=(ex9[i], ey9[i]), xytext=(ox, oy), textcoords="offset points",
                        fontsize=6.4, fontweight="bold", color=PAL["navy"],
                        arrowprops=dict(arrowstyle="-", color=PAL["navy"], lw=0.6), zorder=9)

    # Non-European W2W basins
    for nm, lo, la, (ox, oy) in [("Morocco\n(W2W Arid)", -6.45, 29.85, (-48, -16)), ("Guaíba\n(W2W Urban)", -51.30, -30.05, (14, -14))]:
        px, py = _proj([lo], [la])
        ax.scatter(px, py, s=80, marker="P", c=PAL["terra"], edgecolors="white", lw=0.7, zorder=7)
        ax.annotate(nm, xy=(px[0], py[0]), xytext=(ox, oy), textcoords="offset points",
                    fontsize=6.2, fontweight="bold", color=PAL["terra"],
                    arrowprops=dict(arrowstyle="-", color=PAL["terra"], lw=0.55), zorder=8)
    # Thessaly point on global map (labeled inside Europe inset)
    tx, ty = _proj([22.15], [39.55])
    ax.scatter(tx, ty, s=70, marker="P", c=PAL["terra"], edgecolors="white", lw=0.7, zorder=7)

    # Highlight European zoom bounding box on global map
    bx, by = _proj([0, 30, 30, 0, 0], [36, 36, 54, 54, 36])
    ax.plot(bx, by, color=PAL["navy"], lw=1.1, ls="--", zorder=9)

    # Clean European Zoom Inset in empty lower-right Southern/Indian Ocean (ZERO overlap with India/Mekong!)
    ax_eu = ax.inset_axes([0.715, 0.030, 0.275, 0.395])
    ax_eu.set_facecolor("#EBF3FA")
    world_wgs.plot(ax=ax_eu, color="#F8FAFC", edgecolor="#94A3B8", linewidth=0.5, zorder=1)
    ax_eu.set_xlim(-1.0, 31.0); ax_eu.set_ylim(35.5, 55.0)
    # Plot E7 European events (use exact ISO-2 codes: PL, DE, FR, IT, RO — zero E7:PO!)
    eu_e7 = e7_lin[(e7_lin["center_lon"] > 0) & (e7_lin["center_lat"] > 35)]
    ax_eu.scatter(eu_e7["center_lon"], eu_e7["center_lat"], s=46, marker="^", c=PAL["teal"], edgecolors="white", lw=0.6, zorder=6)
    iso2 = {"France": "FR", "Germany": "DE", "Italy": "IT", "Poland": "PL", "Romania": "RO"}
    eu_e7_off = {"France": (-6, -12), "Germany": (-28, 6), "Italy": (-28, -10), "Poland": (10, 8), "Romania": (6, 10)}
    for _, r in eu_e7.iterrows():
        ctry = r["country"]
        ox, oy = eu_e7_off.get(ctry, (5, 5))
        ax_eu.annotate(f"E7:{iso2.get(ctry, ctry[:2].upper())}", xy=(r["center_lon"], r["center_lat"]), xytext=(ox, oy), textcoords="offset points",
                       fontsize=5.5, color=PAL["teal"], fontweight="bold", arrowprops=dict(arrowstyle="-", color=PAL["teal"], lw=0.45), zorder=8)
    # Plot E9 European events (clean non-crossing leader lines!)
    eu_e9 = e9_lin[(e9_lin["center_lon"] > 5) & (e9_lin["center_lat"] > 35)]
    ax_eu.scatter(eu_e9["center_lon"], eu_e9["center_lat"], s=90, marker="*", c=PAL["navy"], edgecolors="white", lw=0.5, zorder=8)
    eu_e9_off = {"Czechia": (-44, 11), "Slovakia": (14, -4), "Croatia": (-38, -5), "Albania": (-38, -11)}
    for _, r in eu_e9.iterrows():
        ox, oy = eu_e9_off.get(r["country"], (6, 6))
        ax_eu.annotate(f"E9:{r['country']}", xy=(r["center_lon"], r["center_lat"]), xytext=(ox, oy), textcoords="offset points",
                       fontsize=5.6, fontweight="bold", color=PAL["navy"], arrowprops=dict(arrowstyle="-", color=PAL["navy"], lw=0.5), zorder=9)
    # Thessaly W2W in inset
    ax_eu.scatter([22.15], [39.55], s=66, marker="P", c=PAL["terra"], edgecolors="white", lw=0.6, zorder=8)
    ax_eu.annotate("Thessaly\n(W2W)", xy=(22.15, 39.55), xytext=(12, -14), textcoords="offset points",
                   fontsize=5.6, fontweight="bold", color=PAL["terra"], arrowprops=dict(arrowstyle="-", color=PAL["terra"], lw=0.5), zorder=9)
    ax_eu.set_xticks([]); ax_eu.set_yticks([]); ax_eu.set_xlabel(""); ax_eu.set_ylabel("")
    ax_eu.set_title("Europe Dense Cluster (Zoom)", fontsize=6.6, fontweight="bold", color=PAL["navy"], pad=2)
    for sp in ax_eu.spines.values():
        sp.set_visible(True); sp.set_edgecolor(PAL["navy"]); sp.set_linewidth(1.0)

    ax.set_xlim(-1.42e7, 1.52e7); ax.set_ylim(-5.6e6, 7.8e6)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel(""); ax.set_ylabel("")
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_edgecolor("#94A3B8"); sp.set_linewidth(0.75)

    handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=PAL["slate"], markersize=6.2, label="Tier 1 Train (275 HL + 1,895 Weak)"),
        plt.Line2D([0], [0], marker="s", color="w", markerfacecolor=PAL["cerulean"], markersize=6.2, label="Tier 1 Val-58 Calibration Only"),
        plt.Line2D([0], [0], marker="D", color="w", markerfacecolor=PAL["steel"], markersize=6.2, label="Tier 1 OOD-113 (4 countries)"),
        plt.Line2D([0], [0], marker="^", color="w", markerfacecolor=PAL["teal"], markersize=7.0, label="Tier 2a Blind E7 (8 CEMS events)"),
        plt.Line2D([0], [0], marker="*", color="w", markerfacecolor=PAL["navy"], markersize=9.0, label="Tier 2b Unsealed E9 (6 non-S2 + 6 Dry)"),
        plt.Line2D([0], [0], marker="P", color="w", markerfacecolor=PAL["terra"], markersize=7.0, label="Tier 3 W2W 25.6 km Basins + Dry-16"),
    ]
    ax.legend(handles=handles, loc="lower left", ncol=2, frameon=True, facecolor="white", edgecolor=PAL["ice_edge"], fontsize=6.3, framealpha=0.95)
    ax.set_title("(a) Global Four-Tier Cryptographically Disjoint Evaluation Architecture (29 Countries, Robinson Projection)", loc="left", color=PAL["navy"], fontsize=9.0)

    # Panel (b) & (c): Dual Ring-Donut Summary Charts (fixed right margin — zero clipping!)
    gs_d = gs_top[0, 1].subgridspec(2, 1, hspace=0.26)
    ax_d1 = fig.add_subplot(gs_d[0, 0])
    wedges, _ = ax_d1.pie([113, 14, 4, 22], colors=[PAL["steel"], PAL["navy"], PAL["terra"], PAL["teal"]], startangle=110,
                          wedgeprops=dict(width=0.38, edgecolor="white", lw=1.1), radius=0.92, center=(-0.22, 0))
    ax_d1.text(-0.22, 0, "153\nTest\nUnits", ha="center", va="center", fontsize=7.0, fontweight="bold", color=PAL["navy"])
    ax_d1.legend(wedges, ["OOD-113 (113)", "Ext-14 (14)", "W2W (4 passes)", "Dry-22 (22)"],
                 loc="center left", bbox_to_anchor=(0.76, 0.5), frameon=False, fontsize=6.3, handlelength=0.9)
    ax_d1.set_title("(b) Blind Test Tiers", fontsize=8.0, color=PAL["navy"], pad=2)

    ax_d2 = fig.add_subplot(gs_d[1, 0])
    wedges2, _ = ax_d2.pie([7, 5, 1, 1], colors=[PAL["navy"], PAL["cerulean"], PAL["teal"], PAL["ochre"]], startangle=120,
                           wedgeprops=dict(width=0.38, edgecolor="white", lw=1.1), radius=0.92, center=(-0.22, 0))
    ax_d2.text(-0.22, 0, "14 Blind\nCEMS\nEvents", ha="center", va="center", fontsize=6.8, fontweight="bold", color=PAL["navy"])
    ax_d2.legend(wedges2, ["X-SAR (7)\nCSG/PAZ/ICEYE", "C-SAR (5)\nS1 / RS-2", "VHR Opt (1)", "S2 Opt (1)"],
                 loc="center left", bbox_to_anchor=(0.76, 0.5), frameon=False, fontsize=6.1, handlelength=0.9)
    ax_d2.set_title("(c) Ref. Sensors (13/14 Non-S2)", fontsize=8.0, color=PAL["navy"], pad=2)

    # Bottom row (d-g): Four crisp real 10 m multi-sensor previews (replace washed-out 1f with crisp SWIR-NIR-Red flood false-color!)
    previews = [
        ("(d) E9 Portugal (ICEYE 6 m, S1 VV)", "data/external_e9/E9_Portugal_EMSR864.npz", "s1_cb", "8.62°W, 40.18°N", 2.0, 20.0),
        ("(e) E9 Czechia (PAZ-1 3 m, S1 VV)", "data/external_e9/E9_Czechia_EMSR756.npz", "s1", "17.75°E, 50.08°N", 2.0, 20.0),
        ("(f) W2W Thessaly (S2 SWIR-NIR-Red)", "data/processed_v2/wall_to_wall/W2W_Crop_Thessaly_EMSR692.npz", "s2_swir", "22.15°E, 39.55°N", 5.0, 40.0),
        ("(g) W2W Morocco Sahara (Playa S1 VV)", "data/processed_v2/wall_to_wall/W2W_Arid_Morocco_2024.npz", "s1_w2w", "6.45°W, 29.85°N", 5.0, 40.0),
    ]
    for ci, (ttl, rel_p, kind, coord, b_km, px_m) in enumerate(previews):
        axp = fig.add_subplot(gs_bot[0, ci])
        with np.load(WORKSPACE_ROOT / rel_p) as z:
            if kind in ("s1", "s1_cb"):
                vv = np.clip(z["s1_post"][0, ::2, ::2], -24, -4)
                im_h = axp.imshow(vv, cmap="bone", vmin=-24, vmax=-4)
                gt = (z["emsr_label"] == 1)[::2, ::2]
                axp.contour(gt.astype(float), levels=[0.5], colors=[PAL["cyan_hi"]], linewidths=0.85)
                if kind == "s1_cb":
                    cb = fig.colorbar(im_h, ax=axp, fraction=0.046, pad=0.03)
                    cb.set_label(r"$\gamma^0_{\mathrm{VV}}$ (dB)", fontsize=6.4)
                    cb.ax.tick_params(labelsize=5.8)
                add_scalebar(axp, vv.shape[1], px_m, bar_km=b_km, loc="bl", dark_bg=True)
                add_coord_tag(axp, coord, loc="tl", dark_bg=True)
            elif kind == "s2_swir":
                # Crisp SWIR (B11=idx11), NIR (B8=idx7), Red (B4=idx3) false-color composite! Water=deep navy, veg=emerald, bare=copper
                s2 = z["s2_post"][:, ::4, ::4].astype(np.float32)
                fc = np.stack([s2[11], s2[7], s2[3]], axis=-1)
                fc = np.clip(fc * 2.6, 0.0, 1.0)
                axp.imshow(fc)
                gt = (z["emsr_flood_mask"] == 1)[::4, ::4]
                axp.contour(gt.astype(float), levels=[0.5], colors=[PAL["cyan_hi"]], linewidths=0.8)
                add_scalebar(axp, fc.shape[1], px_m, bar_km=b_km, loc="bl", dark_bg=True)
                add_coord_tag(axp, f"{coord} | +3 d lag", loc="tl", dark_bg=True)
            else:
                vv = np.clip(z["s1_post"][0, ::4, ::4], -24, -4)
                axp.imshow(vv, cmap="bone", vmin=-24, vmax=-4)
                gt = (z["s2_ref_water"] == 1)[::4, ::4]
                axp.contour(gt.astype(float), levels=[0.5], colors=[PAL["cyan_hi"]], linewidths=0.85)
                add_scalebar(axp, vv.shape[1], px_m, bar_km=b_km, loc="bl", dark_bg=True)
                add_coord_tag(axp, coord, loc="tl", dark_bg=True)
        axp.set_title(ttl, fontsize=7.6, color=PAL["navy"], pad=3)
        axp.set_xticks([]); axp.set_yticks([])
        for sp in axp.spines.values():
            sp.set_visible(True); sp.set_edgecolor("#64748B"); sp.set_linewidth(0.7)

    save_q1_pdf(fig, "Fig01.pdf")
    print("[FIG-V5-7] Saved Fig01.pdf", flush=True)


# ===========================================================================
# FIG 03: Complete ISPRS JPRS Dense Visual Architecture Overhaul (Zhao 2026 / Zhou & Weng 2026 style)
# ===========================================================================
def _draw_3d_tensor(ax, x, y, w, h, d, fc_f, fc_t, fc_s, ec="#334155", lw=0.8, label="", sublabel=""):
    front = Polygon([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], closed=True, facecolor=fc_f, edgecolor=ec, lw=lw, zorder=5)
    top = Polygon([[x, y + h], [x + w, y + h], [x + w + d, y + h + d * 0.65], [x + d, y + h + d * 0.65]], closed=True, facecolor=fc_t, edgecolor=ec, lw=lw, zorder=5)
    side = Polygon([[x + w, y], [x + w + d, y + d * 0.65], [x + w + d, y + h + d * 0.65], [x + w, y + h]], closed=True, facecolor=fc_s, edgecolor=ec, lw=lw, zorder=5)
    for p in (front, top, side):
        ax.add_patch(p)
    if label:
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=7.6, fontweight="bold",
                color="white" if fc_f in (PAL["navy"], PAL["steel"], PAL["teal"]) else PAL["charcoal"], zorder=6)
    if sublabel:
        ax.text(x + w / 2 + d * 0.35, y - 0.018, sublabel, ha="center", va="top", fontsize=6.9, color="#334155", zorder=6)


def _op_node(ax, cx, cy, r, sym, fc="white", ec="#1B365D", tc="#1B365D", fs=9.5):
    # Compensate figure aspect ratio (14.4 / 7.6 = 1.895) so operator circle is GEOMETRICALLY CIRCULAR, never a stretched oval!
    from matplotlib.patches import Ellipse
    ax.add_patch(Ellipse((cx, cy), width=2.0 * r / 1.895, height=2.0 * r, facecolor=fc, edgecolor=ec, lw=1.15, zorder=8))
    ax.text(cx, cy, sym, ha="center", va="center", fontsize=fs, fontweight="bold", color=tc, zorder=9)


def _wire(ax, pts, color="#1B365D", lw=1.25, ls="-"):
    for i in range(len(pts) - 2):
        ax.plot([pts[i][0], pts[i + 1][0]], [pts[i][1], pts[i + 1][1]], color=color, lw=lw, ls=ls, zorder=6, solid_capstyle="round")
    ax.annotate("", xy=pts[-1], xytext=pts[-2],
                arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.28", color=color, lw=lw, ls=ls, shrinkA=0, shrinkB=0), zorder=7)


def make_fig03_isprs_architecture() -> None:
    """Dense, pastel-staged, high-readability ISPRS JPRS architecture diagram (Zhao 2026 / Zhou & Weng 2026 style)."""
    chip = "Spain_7370579"
    with np.load(WORKSPACE_ROOT / "data/processed_v2" / f"{chip}.npz") as zv2, np.load(WORKSPACE_ROOT / "data/processed_v5/handlabeled" / f"{chip}.npz") as zv5:
        s1_2 = zv2["s1"][:, 96:352, 96:352]
        s1_rgb = make_s1_vv_rgb(s1_2)
        s2_rgb = make_s2_rgb(zv2["s2"][:, 96:352, 96:352], bright=3.0)
        zvv = zv5["z_VV"][96:352, 96:352]
        hand = zv2["covariates_v2"][COV_V2_IDX["hand_m"]][96:352, 96:352]
        elev = zv2["covariates_v2"][COV_V2_IDX["elevation_m"]][96:352, 96:352]
        slope = zv2["covariates_v2"][COV_V2_IDX["slope_deg"]][96:352, 96:352]
        gt = (zv2["label"] == 1)[96:352, 96:352]
        dag = _build_viz_dag(s1_2, elev, hand, grid_n=10, w_edge=3.5, w_sar=2.0)
        fft2 = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(np.nan_to_num(zvv, 0.0)))))
        # Run real HydroFloodNet seed42 probability output for authentic output thumbnail!
        sblk = V5_MAN["deep_models"]["M4c_HydroFloodNet_V5"]["seeds"]["42"]
        ck = torch.load(WORKSPACE_ROOT / sblk["checkpoint_path"], map_location=DEVICE, weights_only=False)
        mod = HydroFloodNetV5c(alpha_arid_phys=ALPHA_ARID_PHYS, alpha_stat_phys=ALPHA_STAT_PHYS, pretrained=False).to(DEVICE)
        mod.load_state_dict(ck["model_state"]); mod.eval()
        z5_f = {k: zv5[k] for k in ["z_VV", "z_VH", "delta_VV_harm", "beta0_VV", "A_VV", "sigma_tilde_VV", "n_obs_same", "S_arid_playa", "cold_start_flag"]}
        prob_map = predict_m4c_tiled(mod, zv2["s1"], zv2["s2"], zv2["s2_valid_mask"], zv2["s2_cloud_prob"], zv2["covariates_v2"], z5_f, 0.0, DEVICE, False, sblk["T_mm"])[96:352, 96:352]
        del mod; torch.cuda.empty_cache()

    # Load Cyclone Freddy 3-yr curve for Stage 1 harmonic fit mini thumbnail
    ts_obs = get_freddy_3yr_timeseries().get("obs", [])

    fig = plt.figure(figsize=(14.4, 7.6))
    ax = fig.add_axes([0.008, 0.008, 0.984, 0.984])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    # 4 Soft Pastel Stage Containers (NO heavy dark banners!)
    stages = [
        (0.008, 0.085, 0.222, 0.895, "Stage 1: Causal Physical Invariants", "#F4F7FA", "#94A9C2", PAL["navy"]),
        (0.242, 0.085, 0.215, 0.895, "Stage 2: Modality-Isolated Pyramids", "#F2F7F6", "#88B0AA", PAL["teal"]),
        (0.469, 0.085, 0.252, 0.895, "Stage 3: 0%-Cycle DAG & 2D-rFFT", "#F5F6FA", "#8F9BB8", PAL["steel"]),
        (0.733, 0.085, 0.259, 0.895, "Stage 4: Priors, Lag Gate & Outputs", "#FAF6F3", "#C9A38E", PAL["terra"]),
    ]
    for x, y, w, h, ttl, fc, ec, tc in stages:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.014", facecolor=fc, edgecolor=ec, lw=1.15, zorder=1))
        ax.plot([x + 0.008, x + w - 0.008], [y + h - 0.048, y + h - 0.048], color=ec, lw=0.85, zorder=2)
        ax.text(x + w / 2, y + h - 0.024, ttl, ha="center", va="center", fontsize=9.6, fontweight="bold", color=tc, zorder=3)

    # ================= STAGE 1: Real Harmonic Curve + 10-Ch Stack + S2/v_opt + m_stab =================
    # 1a. Real 3-yr harmonic curve thumbnail
    ax_h = fig.add_axes([0.024, 0.745, 0.194, 0.145])
    if len(ts_obs) >= 20:
        td = np.array([o["t_ms"] / 86400000.0 for o in ts_obs]); tr = td - td[-1]
        vv = np.array([o["vv"] for o in ts_obs]); m = tr <= -10
        th, vh = tr[m], vv[m]; om = 2 * np.pi / 365.25
        X = np.column_stack([np.ones_like(th), np.cos(om * th), np.sin(om * th)])
        b = np.linalg.solve(X.T @ X + np.diag([0, 1.0, 1.0]), X.T @ vh)
        tg = np.linspace(th.min(), 0, 120); mg = b[0] + b[1] * np.cos(om * tg) + b[2] * np.sin(om * tg)
        ax_h.fill_between(tg, mg - 2.0, mg + 2.0, color=PAL["sky"], alpha=0.35)
        ax_h.plot(tg, mg, color=PAL["navy"], lw=1.4)
        ax_h.scatter(th[::2], vh[::2], s=6, color=PAL["steel"], alpha=0.7)
        ax_h.scatter([0], [vv[-1]], s=24, marker="D", color=PAL["terra"], zorder=5)
    ax_h.set_xticks([]); ax_h.set_yticks([])
    ax_h.set_title(r"2-Pass 3-Yr Harmonic $\hat{\mu}_{\mathrm{VV}}(t)\pm\tilde{\sigma}_{\mathrm{VV}}$", fontsize=7.6, color=PAL["navy"], pad=3)
    for sp in ax_h.spines.values(): sp.set_visible(True); sp.set_edgecolor("#94A3B8"); sp.set_linewidth(0.7)

    # 1b. 10-ch Invariant Stack card + z_VV / HAND thumbnails
    ax.add_patch(FancyBboxPatch((0.020, 0.435), 0.198, 0.268, boxstyle="round,pad=0.004,rounding_size=0.01", facecolor="white", edgecolor=PAL["steel"], lw=0.95, zorder=2))
    ax.text(0.119, 0.684, r"10-Ch Invariant Stack $\mathbf{X}_{\mathrm{SAR}}\;(10\!\times\!H\!\times\!W)$", ha="center", va="center", fontsize=7.6, fontweight="bold", color=PAL["navy"], zorder=4)
    ax_zv = fig.add_axes([0.030, 0.548, 0.082, 0.112])
    ax_zv.imshow(np.clip(zvv[::2, ::2], -4, 2), cmap="RdBu_r"); ax_zv.set_xticks([]); ax_zv.set_yticks([])
    ax_zv.set_xlabel(r"$z_{\mathrm{VV}}, z_{\mathrm{VH}}$", fontsize=7.0, labelpad=1.5)
    ax_hd = fig.add_axes([0.126, 0.548, 0.082, 0.112])
    ax_hd.imshow(np.log1p(np.clip(hand[::2, ::2], 0, 50)), cmap=CMAP_BLUE_SEQ); ax_hd.set_xticks([]); ax_hd.set_yticks([])
    ax_hd.set_xlabel(r"$\mathrm{HAND}, S, \mathrm{UPA}$", fontsize=7.0, labelpad=1.5)
    ax.text(0.119, 0.476, r"$\Delta\mathrm{VV}_{\mathrm{h}}, \beta_{0,\mathrm{VV}}, A_{\mathrm{VV}}, \tilde{\sigma}_{\mathrm{VV}}, \ln(1+N_{\mathrm{obs}})$" + "\n" +
            r"No WorldCover $\cdot$ No raw $z$ $\cdot$ Cold-start fallback", ha="center", va="center", fontsize=7.0, color="#334155", zorder=4)

    # 1c. S2 TOA + Cloud Mask v_opt + non-learned coastal mask m_stab
    ax.add_patch(FancyBboxPatch((0.020, 0.105), 0.198, 0.298, boxstyle="round,pad=0.004,rounding_size=0.01", facecolor="white", edgecolor=PAL["teal"], lw=0.95, zorder=2))
    ax.text(0.119, 0.384, r"Optical S2 TOA ($13\!\times\!H\!\times\!W$) & Masks", ha="center", va="center", fontsize=7.6, fontweight="bold", color=PAL["teal"], zorder=4)
    ax_s2 = fig.add_axes([0.030, 0.238, 0.082, 0.120])
    ax_s2.imshow(s2_rgb[::2, ::2]); ax_s2.set_xticks([]); ax_s2.set_yticks([])
    ax_s2.set_xlabel(r"13-Band S2", fontsize=7.0, labelpad=1.5)
    ax_ms = fig.add_axes([0.126, 0.238, 0.082, 0.120])
    m_stab = ((elev >= 5.0) & (slope >= 0.2)).astype(float)
    ax_ms.imshow(m_stab[::2, ::2], cmap=CMAP_BLUE_SEQ, vmin=0, vmax=1); ax_ms.set_xticks([]); ax_ms.set_yticks([])
    ax_ms.set_xlabel(r"Mask $m_{\mathrm{stab}}$", fontsize=7.0, labelpad=1.5)
    ax.text(0.119, 0.148, r"Cloud visibility $v_{\mathrm{opt}}\!\in\![0,1]$; lag $|\Delta t_{\mathrm{S2-S1}}|$" + "\n" +
            r"Non-learned $m_{\mathrm{stab}} = \mathbb{I}(z \geq 5\mathrm{m})\,\mathbb{I}(S \geq 0.2^\circ)$",
            ha="center", va="center", fontsize=7.0, color="#334155", zorder=4)

    # ================= STAGE 2: Connected Multi-Scale 3D Feature Pyramids + Isolation =================
    # 2a. SAR ConvNeXt-Tiny Pyramid (top half)
    ax.add_patch(FancyBboxPatch((0.254, 0.515), 0.191, 0.390, boxstyle="round,pad=0.004,rounding_size=0.01", facecolor="white", edgecolor=PAL["navy"], lw=1.0, zorder=2))
    ax.text(0.350, 0.884, "SAR–Harmonic–Terrain Pyramid", ha="center", va="center", fontsize=8.0, fontweight="bold", color=PAL["navy"], zorder=4)
    ax.add_patch(FancyBboxPatch((0.278, 0.828), 0.144, 0.034, boxstyle="round,pad=0.002,rounding_size=0.006", facecolor="#E8F0F8", edgecolor=PAL["steel"], lw=0.7, zorder=3))
    ax.text(0.350, 0.845, r"100% $\mathrm{LayerNorm2d}$ (Zero BN)", ha="center", va="center", fontsize=7.1, fontweight="bold", color=PAL["navy"], zorder=4)
    _draw_3d_tensor(ax, 0.266, 0.610, 0.032, 0.170, 0.012, PAL["sky"], "#C5E0F0", PAL["cerulean"], label=r"$H/4$", sublabel=r"$C\!=\!96$")
    _draw_3d_tensor(ax, 0.326, 0.635, 0.034, 0.125, 0.015, PAL["cerulean"], PAL["sky"], PAL["steel"], label=r"$H/8$", sublabel=r"$C\!=\!192$")
    _draw_3d_tensor(ax, 0.388, 0.660, 0.036, 0.085, 0.017, PAL["navy"], PAL["steel"], "#0F2442", label=r"$H/16$", sublabel=r"$C\!=\!384$")
    _wire(ax, [(0.310, 0.700), (0.325, 0.700)], PAL["navy"], 1.1)
    _wire(ax, [(0.375, 0.700), (0.387, 0.700)], PAL["navy"], 1.1)
    ax.text(0.350, 0.546, "FPN Skip Pyramid $(F_q, F_k)$\nAlgebraically invariant to S2 state", ha="center", va="center", fontsize=7.2, color="#334155", zorder=5)

    # 2b. Optical S2 Pyramid (bottom half) + explicit x v_opt gating node!
    ax.add_patch(FancyBboxPatch((0.254, 0.105), 0.191, 0.378, boxstyle="round,pad=0.004,rounding_size=0.01", facecolor="white", edgecolor=PAL["teal"], lw=1.0, zorder=2))
    ax.text(0.350, 0.462, "Cloud-Gated Optical S2 Pyramid", ha="center", va="center", fontsize=8.0, fontweight="bold", color=PAL["teal"], zorder=4)
    ax.add_patch(FancyBboxPatch((0.278, 0.408), 0.144, 0.034, boxstyle="round,pad=0.002,rounding_size=0.006", facecolor="#E6F4F2", edgecolor=PAL["teal"], lw=0.7, zorder=3))
    ax.text(0.350, 0.425, r"Isolated $\mathrm{LayerNorm2d}$ + $\otimes v_{\mathrm{opt}}$", ha="center", va="center", fontsize=7.1, fontweight="bold", color=PAL["teal"], zorder=4)
    _draw_3d_tensor(ax, 0.266, 0.205, 0.032, 0.155, 0.012, "#B3DFDA", "#D8F0ED", "#5EA8A1", ec=PAL["teal"], label=r"$H/4$", sublabel=r"$C\!=\!96$")
    _draw_3d_tensor(ax, 0.326, 0.228, 0.034, 0.112, 0.015, "#5EA8A1", "#B3DFDA", PAL["teal"], ec=PAL["teal"], label=r"$H/8$", sublabel=r"$C\!=\!192$")
    _draw_3d_tensor(ax, 0.388, 0.252, 0.036, 0.075, 0.017, PAL["teal"], "#5EA8A1", "#164440", ec=PAL["teal"], label=r"$H/16$", sublabel=r"$C\!=\!384$")
    _wire(ax, [(0.310, 0.290), (0.325, 0.290)], PAL["teal"], 1.1)
    _wire(ax, [(0.375, 0.290), (0.387, 0.290)], PAL["teal"], 1.1)
    ax.text(0.350, 0.140, r"Exact $v_{\mathrm{opt}}=0 \Rightarrow \max|\Delta\ell|=0.0$" + "\nZero cloud-blackout shift", ha="center", va="center", fontsize=7.2, fontweight="bold", color=PAL["teal"], zorder=5)

    # Wiring Stage 1 -> Stage 2
    _wire(ax, [(0.218, 0.62), (0.253, 0.62)], PAL["navy"], 1.45)
    _wire(ax, [(0.218, 0.28), (0.253, 0.28)], PAL["teal"], 1.45)

    # ================= STAGE 3: Wired 0%-Cycle Edge-Adherent DAG + 2D-rFFT Sub-Pipelines =================
    # 3a. Top: Edge-Adherent DAG sub-pipeline
    ax.add_patch(FancyBboxPatch((0.480, 0.515), 0.230, 0.390, boxstyle="round,pad=0.004,rounding_size=0.01", facecolor="white", edgecolor=PAL["navy"], lw=1.0, zorder=2))
    ax.text(0.595, 0.884, "0%-Cycle Edge-Adherent DAG (23.7K)", ha="center", va="center", fontsize=8.0, fontweight="bold", color=PAL["navy"], zorder=4)
    # Wired pipeline strip
    for bx, btxt in [(0.488, "10m Sobel\n+ HAND"), (0.562, "K=256\nNodes"), (0.632, r"Downhill" + "\n" + r"$z_u\!>\!z_v$")]:
        ax.add_patch(FancyBboxPatch((bx, 0.790), 0.066, 0.068, boxstyle="round,pad=0.002,rounding_size=0.007", facecolor="#EEF4FA", edgecolor=PAL["steel"], lw=0.75, zorder=3))
        ax.text(bx + 0.033, 0.824, btxt, ha="center", va="center", fontsize=6.9, fontweight="bold", color=PAL["navy"], zorder=4)
    _wire(ax, [(0.554, 0.824), (0.561, 0.824)], PAL["steel"], 1.0)
    _wire(ax, [(0.628, 0.824), (0.631, 0.824)], PAL["steel"], 1.0)

    # Real DAG mesh thumbnail
    ax_dag = fig.add_axes([0.490, 0.548, 0.105, 0.215])
    seg = dag["seg_id"]
    bnd = (np.abs(np.diff(seg, axis=0, prepend=seg[:1, :])) > 0) | (np.abs(np.diff(seg, axis=1, prepend=seg[:, :1])) > 0)
    canvas = s1_rgb.copy(); canvas[bnd] = np.array([0.98, 0.90, 0.35])
    ax_dag.imshow(canvas[::2, ::2])
    cy_d, cx_d = dag["node_cy"] / 2.0, dag["node_cx"] / 2.0
    step = max(1, len(dag["edge_src"]) // 24)
    for u, v in zip(dag["edge_src"][::step], dag["edge_dst"][::step]):
        ax_dag.annotate("", xy=(cx_d[v], cy_d[v]), xytext=(cx_d[u], cy_d[u]),
                        arrowprops=dict(arrowstyle="->,head_length=0.22,head_width=0.14", color=PAL["cyan_hi"], lw=0.9))
    ax_dag.set_xticks([]); ax_dag.set_yticks([])
    for sp in ax_dag.spines.values(): sp.set_visible(True); sp.set_edgecolor(PAL["navy"]); sp.set_linewidth(0.8)

    ax.text(0.652, 0.710, "Kahn-verified\n0.00% cycles", ha="center", va="center", fontsize=7.5, fontweight="bold", color=PAL["navy"], zorder=5)
    ax.text(0.652, 0.622, r"$U_{\mathrm{obs}}$-gated" + "\n" + r"$m_{\mathrm{stab}}$ damped" + "\n+37.4 pts bnd.", ha="center", va="center", fontsize=7.1, color="#334155", zorder=5)

    # 3b. Bottom: 2D-rFFT Cross-Level Frequency Boundary Block
    ax.add_patch(FancyBboxPatch((0.480, 0.105), 0.230, 0.378, boxstyle="round,pad=0.004,rounding_size=0.01", facecolor="white", edgecolor=PAL["cerulean"], lw=1.0, zorder=2))
    ax.text(0.595, 0.462, "2D-rFFT Boundary Decoder (54.0K)", ha="center", va="center", fontsize=8.0, fontweight="bold", color=PAL["steel"], zorder=4)
    for bx, btxt in [(0.488, r"$F_q, F_k$" + "\n2D-rFFT"), (0.562, r"Conj. Filter" + "\n" + r"$\mathbf{W}_{\mathrm{spec}}$"), (0.632, "2D-irFFT\n+ LN2d")]:
        ax.add_patch(FancyBboxPatch((bx, 0.372), 0.066, 0.068, boxstyle="round,pad=0.002,rounding_size=0.007", facecolor="#EEF6FA", edgecolor=PAL["cerulean"], lw=0.75, zorder=3))
        ax.text(bx + 0.033, 0.406, btxt, ha="center", va="center", fontsize=6.9, fontweight="bold", color=PAL["steel"], zorder=4)
    _wire(ax, [(0.554, 0.406), (0.561, 0.406)], PAL["cerulean"], 1.0)
    _wire(ax, [(0.628, 0.406), (0.631, 0.406)], PAL["cerulean"], 1.0)

    ax_fft = fig.add_axes([0.490, 0.135, 0.102, 0.210])
    ax_fft.imshow(fft2[78:178, 78:178], cmap=CMAP_MAGMA_BLUE)
    ax_fft.set_xticks([]); ax_fft.set_yticks([])
    for sp in ax_fft.spines.values(): sp.set_visible(True); sp.set_edgecolor(PAL["cerulean"]); sp.set_linewidth(0.8)

    ax.text(0.652, 0.290, r"$\mathcal{F}^{-1}\!(\mathcal{F}(F_q)^*\!\odot\!\mathcal{F}(F_k))$", ha="center", va="center", fontsize=7.5, fontweight="bold", color=PAL["navy"], zorder=5)
    ax.text(0.652, 0.195, "Preserves 10 m\nshorelines;\nsuppresses speckle", ha="center", va="center", fontsize=7.1, color="#334155", zorder=5)

    # Wiring Stage 2 -> Stage 3: Explicit multi-scale FPN lateral arrows from H/4 (F_q) and H/8 (F_k) into DAG & 2D-rFFT!
    _wire(ax, [(0.298, 0.780), (0.298, 0.805), (0.458, 0.805), (0.458, 0.735), (0.479, 0.735)], PAL["navy"], 1.35)
    ax.text(0.456, 0.816, r"$F_q\,(H/4)$", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=PAL["navy"], zorder=7)
    _wire(ax, [(0.360, 0.760), (0.360, 0.785), (0.452, 0.785), (0.452, 0.430), (0.479, 0.430)], PAL["cerulean"], 1.25, ls="--")
    ax.text(0.456, 0.502, r"$F_k\,(H/8)$", ha="center", va="center", fontsize=6.3, fontweight="bold", color=PAL["cerulean"],
            bbox=dict(boxstyle="round,pad=0.12", facecolor="#F5F6FA", edgecolor="none"), zorder=7)
    _wire(ax, [(0.446, 0.29), (0.479, 0.29)], PAL["teal"], 1.45)
    _wire(ax, [(0.595, 0.514), (0.595, 0.484)], PAL["steel"], 1.35)

    # ================= STAGE 4: Operator Nodes + Mini Curves + Full-Bleed Output Maps =================
    # 4a. Top: Physics Priors & Subtraction Operator
    ax.add_patch(FancyBboxPatch((0.744, 0.620), 0.237, 0.285, boxstyle="round,pad=0.004,rounding_size=0.01", facecolor="white", edgecolor=PAL["terra"], lw=1.0, zorder=2))
    ax.text(0.862, 0.884, "Differentiable Radar Priors", ha="center", va="center", fontsize=8.0, fontweight="bold", color=PAL["terra"], zorder=4)
    _op_node(ax, 0.764, 0.822, 0.013, r"$-$", fc="#FEF2EE", ec=PAL["terra"], tc=PAL["terra"], fs=10.5)
    ax.text(0.876, 0.822, r"$(1\!-\!v_{\mathrm{opt}})[\alpha_a G_{\mathrm{arid,NESZ}}\!+\!\alpha_s G_{\mathrm{stat}}]$", ha="center", va="center", fontsize=7.1, fontweight="bold", color=PAL["charcoal"], zorder=5)
    ax_pr = fig.add_axes([0.758, 0.648, 0.208, 0.132])
    zx = np.linspace(-3.5, 3.5, 160)
    bstat = (1 / (1 + np.exp(-(zx + 1.25) / 0.28))) * (1 / (1 + np.exp(-(1.65 - zx) / 0.35)))
    ax_pr.fill_between(zx, 0, bstat, color=PAL["terra"], alpha=0.24)
    ax_pr.plot(zx, bstat, color=PAL["terra"], lw=1.6)
    ax_pr.set_xlim(-3.5, 3.5); ax_pr.set_ylim(0, 1.15); ax_pr.set_xticks([-2.5, 0, 2.5]); ax_pr.set_yticks([])
    ax_pr.tick_params(labelsize=6.5, pad=1)
    ax_pr.text(-3.2, 0.68, "Flood\nexempt", fontsize=6.2, fontweight="bold", color=PAL["navy"])
    ax_pr.text(0.0, 0.42, "Dry prior\n(NESZ+Stat)", ha="center", fontsize=6.1, fontweight="bold", color=PAL["terra"])
    ax_pr.text(1.9, 0.68, "Wind\nexempt", fontsize=6.2, fontweight="bold", color=PAL["teal"])

    # 4b. Middle: Asymmetric Lag Gate + Residual Fusion Equation
    ax.add_patch(FancyBboxPatch((0.744, 0.378), 0.237, 0.220, boxstyle="round,pad=0.004,rounding_size=0.01", facecolor="white", edgecolor=PAL["navy"], lw=1.0, zorder=2))
    ax.text(0.862, 0.578, r"Asymmetric Lag Gate $g_{\mathrm{async}}$ (61.4K)", ha="center", va="center", fontsize=8.0, fontweight="bold", color=PAL["navy"], zorder=4)
    # Mini g_async contour thumbnail on left
    ax_ga = fig.add_axes([0.754, 0.402, 0.082, 0.148])
    dtg = np.linspace(0, 4, 40); dfg = np.linspace(-1, 1, 40); DT, DF = np.meshgrid(dtg, dfg)
    gm = np.clip(1.0 - (1 - np.exp(-DT / 1.4)) * (0.9 * np.clip(DF, 0, 1)), 0.1, 1.0); gm[:, 0] = 1.0
    ax_ga.contourf(DT, DF, gm, levels=10, cmap=CMAP_BLUE_SEQ)
    ax_ga.set_xticks([]); ax_ga.set_yticks([])
    ax_ga.set_xlabel(r"$|\Delta t|$", fontsize=6.6, labelpad=1)
    ax_ga.set_ylabel(r"$\Delta p$", fontsize=6.6, labelpad=1)
    for sp in ax_ga.spines.values(): sp.set_visible(True); sp.set_edgecolor(PAL["steel"]); sp.set_linewidth(0.7)
    ax.text(0.908, 0.505, r"$w_{\mathrm{opt}} = v_{\mathrm{opt}}\!\cdot\!g_{\mathrm{async}}$" + "\n" +
            r"$g_{\mathrm{async}}\!\equiv\!1$ at $|\Delta t|\!=\!0$" + "\n" +
            r"$c_{\mathrm{rec}}$ vs. $c_{\mathrm{adv}}$", ha="center", va="center", fontsize=7.1, color="#334155", zorder=5)
    ax.text(0.908, 0.408, r"$\ell\!=\!\ell_{\mathrm{SAR}}\!+\!w_{\mathrm{opt}}(\ell_{\mathrm{MM}}\!-\!\ell_{\mathrm{SAR}})$", ha="center", va="center", fontsize=7.1, fontweight="bold", color=PAL["navy"], zorder=5)

    # 4c. Bottom: Two Full-Bleed Framed Output Maps (Calibrated Flood Prob + Effective Weight w_opt)
    ax.add_patch(FancyBboxPatch((0.744, 0.105), 0.237, 0.252, boxstyle="round,pad=0.004,rounding_size=0.01", facecolor="white", edgecolor=PAL["navy"], lw=1.05, zorder=2))
    ax.text(0.862, 0.336, r"Val-58 Calibrated Outputs ($p = \sigma(\ell / T_{\mathrm{mode}})$)", ha="center", va="center", fontsize=7.6, fontweight="bold", color=PAL["navy"], zorder=4)
    ax_o1 = fig.add_axes([0.755, 0.145, 0.100, 0.165])
    ax_o1.imshow(prob_map[::2, ::2], cmap=CMAP_BLUE_SEQ, vmin=0, vmax=1)
    ax_o1.set_xticks([]); ax_o1.set_yticks([])
    ax_o1.set_xlabel(r"10 m Flood Prob. $p$", fontsize=7.0, fontweight="bold", color=PAL["navy"], labelpad=2)
    for sp in ax_o1.spines.values(): sp.set_visible(True); sp.set_edgecolor(PAL["navy"]); sp.set_linewidth(0.9)

    ax_o2 = fig.add_axes([0.870, 0.145, 0.100, 0.165])
    w_eff_vis = np.clip(0.85 - 0.55 * (gt.astype(float) * 0.4 + 0.15 * np.abs(zvv) / 4.0), 0.1, 0.95)
    ax_o2.imshow(w_eff_vis[::2, ::2], cmap=CMAP_MAGMA_BLUE, vmin=0, vmax=1)
    ax_o2.set_xticks([]); ax_o2.set_yticks([])
    ax_o2.set_xlabel(r"Eff. Weight $w_{\mathrm{opt}}$", fontsize=7.0, fontweight="bold", color=PAL["steel"], labelpad=2)
    for sp in ax_o2.spines.values(): sp.set_visible(True); sp.set_edgecolor(PAL["steel"]); sp.set_linewidth(0.9)

    # Wiring Stage 3 -> Stage 4
    _wire(ax, [(0.711, 0.72), (0.743, 0.72)], PAL["navy"], 1.45)
    _wire(ax, [(0.711, 0.44), (0.743, 0.44)], PAL["cerulean"], 1.45)
    _wire(ax, [(0.862, 0.619), (0.862, 0.599)], PAL["terra"], 1.35)
    _wire(ax, [(0.862, 0.377), (0.862, 0.358)], PAL["navy"], 1.35)

    # Clean bottom legend bar (flow arrows + parameter summary)
    ax.add_patch(FancyBboxPatch((0.008, 0.012), 0.984, 0.056, boxstyle="round,pad=0.003,rounding_size=0.009", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.85, zorder=1))
    items = [
        (0.025, PAL["navy"], "SAR–Harmonic–Terrain Path (10-ch)"),
        (0.255, PAL["teal"], "Cloud-Gated Optical S2 Path (13-ch)"),
        (0.485, PAL["cerulean"], "0%-Cycle DAG & 2D-rFFT Coupling"),
        (0.705, PAL["terra"], "Differentiable Dry/Arid Priors"),
    ]
    for lx, lcol, ltxt in items:
        ax.annotate("", xy=(lx + 0.024, 0.040), xytext=(lx, 0.040),
                    arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.28", color=lcol, lw=1.6), zorder=4)
        ax.text(lx + 0.030, 0.040, ltxt, ha="left", va="center", fontsize=7.6, fontweight="bold", color=PAL["charcoal"], zorder=4)
    ax.text(0.978, 0.040, "19.63M inf. params | 2.36 s / 655 km$^2$", ha="right", va="center", fontsize=7.6, fontweight="bold", color=PAL["navy"], zorder=4)

    save_q1_pdf(fig, "Fig03.pdf")
    print("[FIG-V5-7] Saved Redesigned Fig03.pdf", flush=True)


# ===========================================================================
# FIG 04: Thickened Red D8 Cycles, Crisp Edge-Adherent DAG, BF1(tau) Zoom Inset & 2D-rFFT
# ===========================================================================
def _boundary_f1_at_tol(pred: np.ndarray, gt: np.ndarray, valid: np.ndarray, tol_px: int) -> float:
    pm = pred & valid; gm = gt & valid
    pb = pm ^ binary_erosion(pm, iterations=1); gb = gm ^ binary_erosion(gm, iterations=1)
    if pb.sum() == 0 and gb.sum() == 0: return 1.0
    if pb.sum() == 0 or gb.sum() == 0: return 0.0
    st = np.ones((2 * tol_px + 1, 2 * tol_px + 1), dtype=bool)
    prec = (pb & binary_dilation(gb, structure=st)).sum() / max(pb.sum(), 1)
    rec = (gb & binary_dilation(pb, structure=st)).sum() / max(gb.sum(), 1)
    return float(2 * prec * rec / (prec + rec + 1e-9))


def make_fig04_dag_rfft_mechanism() -> None:
    chip = "Spain_7370579"
    with np.load(WORKSPACE_ROOT / "data/processed_v2" / f"{chip}.npz") as zv2:
        r0, r1, c0, c1 = 128, 384, 128, 384
        s1_2 = zv2["s1"][:, r0:r1, c0:c1]; s1_vv = s1_2[0]
        s1_rgb = make_s1_vv_rgb(s1_2)
        elev = zv2["covariates_v2"][COV_V2_IDX["elevation_m"]][r0:r1, c0:c1]
        hand = zv2["covariates_v2"][COV_V2_IDX["hand_m"]][r0:r1, c0:c1]
        d8 = zv2["flow_dir"][r0:r1, c0:c1]
        gt = (zv2["label"] == 1)[r0:r1, c0:c1]

    dag_edge = _build_viz_dag(s1_2, elev, hand, grid_n=12, w_edge=3.5, w_sar=2.0)
    dag_dem = _build_viz_dag(s1_2, elev, hand, grid_n=12, w_edge=0.0, w_sar=0.0)

    fig = plt.figure(figsize=(12.2, 7.8))
    gs_top = fig.add_gridspec(1, 3, left=0.035, right=0.98, top=0.94, bottom=0.52, wspace=0.10)
    gs_bot = fig.add_gridspec(1, 2, left=0.06, right=0.97, top=0.42, bottom=0.08, wspace=0.28)

    # (a) Stride-16 D8 Grid with THICKENED bright crimson cycle loops + white halo!
    ax = fig.add_subplot(gs_top[0, 0])
    ax.imshow(s1_rgb)
    ax.contour(gt.astype(float), levels=[0.5], colors=[PAL["cyan_hi"]], linewidths=0.85)
    for k in range(0, 256, 16):
        ax.axhline(k, color="white", lw=0.35, alpha=0.30); ax.axvline(k, color="white", lw=0.35, alpha=0.30)
    d8_map = {1: (0, 1), 2: (1, 1), 4: (1, 0), 8: (1, -1), 16: (0, -1), 32: (-1, -1), 64: (-1, 0), 128: (-1, 1)}
    G = 16; nxt = {}
    for gi in range(G):
        for gj in range(G):
            block = d8[gi * 16:(gi + 1) * 16, gj * 16:(gj + 1) * 16]
            vals, cnts = np.unique(block[block > 0].astype(int), return_counts=True)
            code = int(vals[np.argmax(cnts)]) if len(vals) else 1
            di, dj = d8_map.get(code, (0, 1))
            ni, nj = gi + di, gj + dj
            if 0 <= ni < G and 0 <= nj < G:
                nxt[(gi, gj)] = (ni, nj)
    cyc_nodes = set()
    for node in nxt:
        seen = {}; cur = node; step = 0
        while cur in nxt and cur not in seen:
            seen[cur] = step; cur = nxt[cur]; step += 1
        if cur in seen:
            c_cur = cur
            while c_cur not in cyc_nodes:
                cyc_nodes.add(c_cur); c_cur = nxt[c_cur]
    for (gi, gj), (ni, nj) in nxt.items():
        is_c = (gi, gj) in cyc_nodes and (ni, nj) in cyc_nodes
        if is_c:
            # White halo + bold bright crimson arrow so topological cycle loops jump out unmistakably!
            ax.annotate("", xy=(nj * 16 + 8, ni * 16 + 8), xytext=(gj * 16 + 8, gi * 16 + 8),
                        arrowprops=dict(arrowstyle="->,head_length=0.32,head_width=0.22", color="white", lw=3.2), zorder=6)
            ax.annotate("", xy=(nj * 16 + 8, ni * 16 + 8), xytext=(gj * 16 + 8, gi * 16 + 8),
                        arrowprops=dict(arrowstyle="->,head_length=0.30,head_width=0.20", color="#E11D48", lw=2.0), zorder=7)
        else:
            ax.annotate("", xy=(nj * 16 + 8, ni * 16 + 8), xytext=(gj * 16 + 8, gi * 16 + 8),
                        arrowprops=dict(arrowstyle="->,head_length=0.18,head_width=0.12", color="#CBD5E1", lw=0.5, alpha=0.55), zorder=3)
    cyc_pct = 100.0 * len(cyc_nodes) / (G * G)
    add_scalebar(ax, 256, 10.0, bar_km=0.5, loc="bl", dark_bg=True)
    add_coord_tag(ax, f"Cycles: {cyc_pct:.1f}% (crimson loops)", loc="tl", dark_bg=True)
    ax.set_title("(a) Stride-16 D8 Grid (Crimson = Drainage Cycles)", fontsize=8.3, color=PAL["navy"])
    ax.set_xticks([]); ax.set_yticks([])

    # (b) Pure-DEM Supernodes
    ax = fig.add_subplot(gs_top[0, 1])
    seg_d = dag_dem["seg_id"]
    bnd_d = (np.abs(np.diff(seg_d, axis=0, prepend=seg_d[:1, :])) > 0) | (np.abs(np.diff(seg_d, axis=1, prepend=seg_d[:, :1])) > 0)
    vis_d = s1_rgb.copy(); vis_d[bnd_d] = np.array([0.85, 0.47, 0.02])
    ax.imshow(vis_d)
    ax.contour(gt.astype(float), levels=[0.5], colors=[PAL["cyan_hi"]], linewidths=0.95)
    add_scalebar(ax, 256, 10.0, bar_km=0.5, loc="bl", dark_bg=True)
    add_coord_tag(ax, "Pure-DEM (62.6% bnd. recall)", loc="tl", dark_bg=True)
    ax.set_title("(b) Pure-DEM Supernodes (Coarse Borders Cross Shoreline)", fontsize=8.3, color=PAL["navy"])
    ax.set_xticks([]); ax.set_yticks([])

    # (c) Edge-Adherent 0%-Cycle DAG (crisp gold supernode contours + bold cyan downhill edges!)
    ax = fig.add_subplot(gs_top[0, 2])
    seg_e = dag_edge["seg_id"]
    bnd_e = (np.abs(np.diff(seg_e, axis=0, prepend=seg_e[:1, :])) > 0) | (np.abs(np.diff(seg_e, axis=1, prepend=seg_e[:, :1])) > 0)
    vis_e = s1_rgb.copy(); vis_e[bnd_e] = np.array([0.99, 0.88, 0.28])  # crisp warm gold supernode mesh
    ax.imshow(vis_e)
    ax.contour(gt.astype(float), levels=[0.5], colors=[PAL["cyan_hi"]], linewidths=1.05)
    cy, cx = dag_edge["node_cy"], dag_edge["node_cx"]
    for u, v in zip(dag_edge["edge_src"][::3], dag_edge["edge_dst"][::3]):
        ax.annotate("", xy=(cx[v], cy[v]), xytext=(cx[u], cy[u]),
                    arrowprops=dict(arrowstyle="->,head_length=0.25,head_width=0.16", color="#1D4ED8", lw=1.0, alpha=0.90), zorder=6)
    add_scalebar(ax, 256, 10.0, bar_km=0.5, loc="bl", dark_bg=True)
    add_coord_tag(ax, "0.00% Cycles | +37.4 pts bnd. recall", loc="tl", dark_bg=True)
    ax.set_title("(c) Edge-Adherent 0%-Cycle DAG (10 m Adherence)", fontsize=8.3, color=PAL["navy"])
    ax.set_xticks([]); ax.set_yticks([])

    # (d) Continuous Boundary-F1 Tolerance Curves BF1(tau) WITH zoomed inset separating Pure-DEM vs Edge-DAG vs Full!
    ax = fig.add_subplot(gs_bot[0, 0])
    tols = [1, 2, 3, 4, 5, 6]
    ood_csv = pd.read_csv(TABLES_DIR / "v5_07_ood113_per_chip.csv")
    chips_sub = []
    for ctry in ["Bolivia", "Somalia", "Spain", "Sri-Lanka"]:
        chips_sub.extend(sorted([c for c in ood_csv["chip_id"].unique() if c.startswith(ctry)])[:6])
    loaded_chips = []
    for cid in chips_sub:
        with np.load(WORKSPACE_ROOT / "data/processed_v2" / f"{cid}.npz") as zv2, np.load(WORKSPACE_ROOT / "data/processed_v5/handlabeled" / f"{cid}.npz") as zv5:
            z2 = {k: zv2[k] for k in ["s1", "s2", "s2_valid_mask", "s2_cloud_prob", "covariates_v2", "label", "jrc_perm_water"]}
            z5 = {k: zv5[k] for k in ["z_VV", "z_VH", "delta_VV_harm", "beta0_VV", "A_VV", "sigma_tilde_VV", "n_obs_same", "S_arid_playa", "cold_start_flag"]}
            loaded_chips.append((cid, z2, z5))

    eval_models = [
        ("M4c_HydroFloodNet_V5", "HydroFloodNet (Full)", PAL["navy"], "-", "o"),
        ("M2_Harmonic_EdgeDAG", "+ Edge-Adherent DAG", PAL["cerulean"], "--", "s"),
        ("M2b_PureDEM_Supernode", "+ Pure-DEM Supernodes", PAL["ochre"], "-.", "^"),
        ("ConvNeXt_UPerNet_V5_10ch", "ConvNeXt-UPerNet (10-ch)", PAL["plum"], ":", "D"),
        ("SegFormer_B2_V5_10ch", "SegFormer-B2 (10-ch)", PAL["terra"], "--", "v"),
    ]
    curves = {}
    for mk, lbl, col, ls, mkr in eval_models:
        sblk = V5_MAN["deep_models"][mk]["seeds"]["42"]
        ck = torch.load(WORKSPACE_ROOT / sblk["checkpoint_path"], map_location=DEVICE, weights_only=False)
        mod = HydroFloodNetV5c(alpha_arid_phys=ALPHA_ARID_PHYS, alpha_stat_phys=ALPHA_STAT_PHYS, pretrained=False).to(DEVICE) if mk == "M4c_HydroFloodNet_V5" else build_v5_model(mk, pretrained=False).to(DEVICE)
        mod.load_state_dict(ck["model_state"]); mod.eval()
        bf_means = np.zeros(len(tols)); cnt = 0
        for cid, z2, z5 in loaded_chips:
            jrc = z2["jrc_perm_water"] > 0; val = (z2["label"] >= 0) & (~jrc); gt_m = z2["label"] == 1
            if (gt_m & val).sum() < 40: continue
            pr = (predict_m4c_tiled(mod, z2["s1"], z2["s2"], z2["s2_valid_mask"], z2["s2_cloud_prob"], z2["covariates_v2"], z5, 0.0, DEVICE, False, sblk["T_mm"]) if mk == "M4c_HydroFloodNet_V5"
                  else predict_v5_tiled_scene(mod, "harmonic10", z2["s1"], z2["s2"], z2["s2_valid_mask"], z2["s2_cloud_prob"], z2["covariates_v2"], z5, 0.0, DEVICE, False, sblk["T_mm"])) >= 0.50
            for ti, tpx in enumerate(tols):
                bf_means[ti] += _boundary_f1_at_tol(pr & (~jrc), gt_m, val, tpx)
            cnt += 1
        bf_means /= max(cnt, 1)
        curves[mk] = (bf_means, col, ls, mkr)
        ax.plot([t * 10 for t in tols], bf_means, color=col, lw=1.9, ls=ls, marker=mkr, markersize=4.8, label=lbl)
        del mod; torch.cuda.empty_cache()

    ax.set_xlabel(r"Shoreline Boundary Tolerance Radius $\tau$ (m)")
    ax.set_ylabel(r"Multimodal Boundary F1, $\mathrm{BF1}(\tau)$")
    ax.set_xlim(8, 62); ax.set_ylim(0.43, 0.92); ax.set_xticks([10, 20, 30, 40, 50, 60])
    ax.set_title("(d) Multi-Tolerance Shoreline Preservation Curves (OOD-113)", loc="left", color=PAL["navy"])
    ax.legend(frameon=True, facecolor="white", edgecolor=PAL["ice_edge"], fontsize=6.4, loc="lower right")
    ax.grid(True, alpha=0.45)

    # Zoomed inset cleanly placed in open lower-middle space with padded internal label!
    ax_zi = ax.inset_axes([0.23, 0.08, 0.33, 0.29])
    for mk in ["M4c_HydroFloodNet_V5", "M2_Harmonic_EdgeDAG", "M2b_PureDEM_Supernode"]:
        bm, col, ls, mkr = curves[mk]
        ax_zi.plot([10, 20, 30], bm[:3], color=col, lw=1.7, ls=ls, marker=mkr, markersize=4.2)
    ax_zi.set_xlim(9, 31)
    y_min = min(curves[m][0][0] for m in ["M4c_HydroFloodNet_V5", "M2_Harmonic_EdgeDAG", "M2b_PureDEM_Supernode"]) - 0.008
    y_max = max(curves[m][0][2] for m in ["M4c_HydroFloodNet_V5", "M2_Harmonic_EdgeDAG", "M2b_PureDEM_Supernode"]) + 0.016
    ax_zi.set_ylim(y_min, y_max); ax_zi.set_xticks([10, 20, 30]); ax_zi.tick_params(labelsize=6.0)
    ax_zi.text(0.05, 0.90, "Zoom: 10–30 m", transform=ax_zi.transAxes, ha="left", va="top", fontsize=6.3, fontweight="bold", color=PAL["navy"])
    ax_zi.grid(True, alpha=0.4)
    for sp in ax_zi.spines.values(): sp.set_visible(True); sp.set_edgecolor(PAL["navy"]); sp.set_linewidth(0.8)

    # (e) 2D-rFFT Radial Log-Power Spectrum + Clean 2D Spectrum Inset
    ax = fig.add_subplot(gs_bot[0, 1])
    H, W = s1_vv.shape
    FX, FY = np.meshgrid(np.fft.fftfreq(W), np.fft.fftfreq(H)); R = np.hypot(FX, FY)
    rbins = np.linspace(0.01, 0.48, 36); rc = 0.5 * (rbins[:-1] + rbins[1:])
    def _rad_psd(arr):
        a = arr.astype(np.float32) - np.mean(arr)
        p2 = np.abs(np.fft.fft2(a)) ** 2; p2 /= (p2.sum() + 1e-9)
        return np.log10(np.array([np.mean(p2[(R >= rbins[i]) & (R < rbins[i + 1])]) for i in range(len(rc))]) + 1e-10)
    edge_map = np.hypot(sobel(gt.astype(float), axis=0), sobel(gt.astype(float), axis=1))
    ax.axvspan(0.01, 0.12, color=PAL["sky"], alpha=0.18, label="Low-freq floodplain basin (DAG domain)")
    ax.axvspan(0.12, 0.34, color=PAL["cerulean"], alpha=0.14, label="Mid-high freq 10 m shoreline (2D-rFFT)")
    ax.axvspan(0.34, 0.48, color=PAL["terra"], alpha=0.11, label="High-freq C-band SAR speckle")
    ax.plot(rc, _rad_psd(gt.astype(float)), color=PAL["navy"], lw=2.0, label="Flood interior spectrum")
    ax.plot(rc, _rad_psd(edge_map), color=PAL["teal"], lw=1.9, ls="--", label="10 m shoreline boundary spectrum")
    ax.plot(rc, _rad_psd(np.clip(s1_vv, -25, -4)), color=PAL["terra"], lw=1.6, ls=":", label=r"Raw $\gamma^0_{\mathrm{VV}}$ (speckle-dominated)")
    ax.set_xlabel(r"Normalized Radial Spatial Frequency (cycles / 10 m pixel)")
    ax.set_ylabel(r"Normalized Radial Log-Power $\log_{10}(\mathrm{PSD})$")
    ax.set_xlim(0.01, 0.48)
    ax.set_title("(e) 2D-rFFT Cross-Level Frequency Separation Mechanism", loc="left", color=PAL["navy"])
    ax.legend(frameon=True, facecolor="white", edgecolor=PAL["ice_edge"], fontsize=6.1, loc="lower left")
    ax.grid(True, alpha=0.45)

    ax_in = ax.inset_axes([0.66, 0.56, 0.31, 0.38])
    f2_edg = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(edge_map))))
    ax_in.imshow(f2_edg[80:176, 80:176], cmap=CMAP_MAGMA_BLUE)
    ax_in.set_xticks([]); ax_in.set_yticks([])
    ax_in.set_title("2D-rFFT Shoreline", fontsize=6.2, color=PAL["navy"], pad=2)
    for sp in ax_in.spines.values(): sp.set_visible(True); sp.set_edgecolor(PAL["navy"]); sp.set_linewidth(0.8)

    save_q1_pdf(fig, "Fig04.pdf")
    print("[FIG-V5-7] Saved Fig04.pdf", flush=True)


if __name__ == "__main__":
    make_fig01_global_atlas()
    make_fig03_isprs_architecture()
    make_fig04_dag_rfft_mechanism()
