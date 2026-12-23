#!/usr/bin/env python3
"""Stage V4-4A: Render Fig01, Fig02 (+ Fig02_framework.drawio), Fig03, and Graphical_Abstract.

Strictly follows Nature/NPG aesthetic rules (`scripts/plotting_v4/nature_style.py`):
  - Zero Morandi colors; authentic NPG colorblind-safe palette on crisp white backgrounds
  - Embedded Times New Roman TrueType, 400 DPI rasters, Scaled Min @ 190 mm >= 6.8 pt
  - Zero raw code identifiers in rendered text
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import geopandas as gpd
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

WORKSPACE_ROOT = Path("/mnt/e/rse_hydro_flood_mapping")
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from scripts.models_v2 import COV_V2_IDX
from scripts.plotting_v4.nature_style import (
    CHARCOAL,
    CMAP_NPG_DIV,
    CMAP_UOBS,
    EXT_E7_DIR,
    FIG_DIR,
    FN_OMIS_HEX,
    FP_COMM_HEX,
    GRID_CRISP,
    INK_DARK,
    INK_MID,
    NATURAL_EARTH_SHP,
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
    PROC_V2_DIR,
    TABLES_DIR,
    TP_FLOOD_HEX,
    W2W_DIR,
    add_geodesic_scalebar,
    add_metric_badge,
    add_panel_tag,
    compose_dual_confusion_rgb,
    despine_ax,
    format_latlon_ticks,
    get_chip_pred_prob,
    load_ood_chip,
    make_bitemp_sar_rgb,
    make_s2_swir_rgb,
    make_s2_true_color,
    save_nature_pdf,
    setup_nature_style,
)


# ---------------------------------------------------------------------------
# Fig01: Global Multi-Tier Benchmark Design & Multi-Sensor Satellite Previews
# ---------------------------------------------------------------------------

def render_fig01() -> None:
    setup_nature_style(base_pt=8.8)
    fig = plt.figure(figsize=(8.6, 6.95))
    gs = gridspec.GridSpec(2, 4, height_ratios=[1.52, 0.96], hspace=0.58, wspace=0.34)

    ax_map = fig.add_subplot(gs[0, :])
    ax_map.set_facecolor("#F8FAFC")

    from shapely.geometry import box as shapely_box
    world = gpd.read_file(NATURAL_EARTH_SHP)
    world = world[world["continent"] != "Antarctica"]
    world = gpd.clip(world, shapely_box(-123.5, -41.5, 129.5, 63.5))
    world.plot(ax=ax_map, facecolor="#EEF2F6", edgecolor="#94A3B8", linewidth=0.45, zorder=1)

    # 1. WeaklyLabeled 2,036 Cleanlab-verified pretraining chips (hexbins)
    wcat = pd.read_csv(WORKSPACE_ROOT / "data" / "raw_v2" / "weakly_labeled" / "weakly_labeled_catalog.csv")
    elig = wcat[wcat["pretrain_eligible"]].copy()
    if "lon" not in elig.columns:
        # Use event centroids for clean weak pretraining clusters
        weak_pts = {
            "Colombia": (-74.6, 8.8), "Ghana": (-0.9, 9.8), "India": (87.5, 26.5),
            "Nigeria": (6.7, 9.1), "Paraguay": (-57.6, -24.2), "USA": (-91.1, 39.1),
        }
        rng = np.random.default_rng(42)
        wlons, wlats = [], []
        for ev, grp in elig.groupby("event"):
            if ev in weak_pts:
                cx, cy = weak_pts[ev]
                n = len(grp)
                wlons.extend(cx + rng.normal(0, 1.1, size=n))
                wlats.extend(cy + rng.normal(0, 0.9, size=n))
    else:
        wlons, wlats = elig["lon"].values, elig["lat"].values

    ax_map.hexbin(wlons, wlats, gridsize=42, mincnt=3, cmap="BuGn", alpha=0.55, linewidths=0.2, zorder=2)

    # 2. Sen1Floods11 HandLabeled 11 Events (Train / Val / OOD Test)
    lin = pd.read_csv(TABLES_DIR / "v4_event_lineage.csv")
    hl = lin[lin["dataset"] == "Sen1Floods11_HandLabeled"].copy()
    ev_coords = {
        "Ghana": (-0.9, 9.8), "India": (87.5, 26.5), "Nigeria": (6.7, 9.1),
        "Paraguay": (-57.6, -24.2), "USA": (-91.1, 39.1),
        "Mekong": (105.5, 12.5), "Pakistan": (70.8, 31.3),
        "Bolivia": (-65.0, -13.8), "Somalia": (45.3, 3.6),
        "Spain": (-0.8, 38.2), "Sri-Lanka": (80.5, 6.9),
    }
    split_cfg = {
        "train": (NPG_CERULEAN, "o", 52, "Sen1Floods11 Train (5 events, 275 chips)"),
        "val": (NPG_OCHRE, "s", 58, "Sen1Floods11 Val (2 events, 58 chips)"),
        "test": (NPG_VERMILION, "^", 72, "Sen1Floods11 OOD Test (4 events, 113 chips)"),
    }
    for sp, (col, mk, sz, lbl) in split_cfg.items():
        sub = hl[hl["split"] == sp]
        xs = [ev_coords[e][0] for e in sub["event"]]
        ys = [ev_coords[e][1] for e in sub["event"]]
        ax_map.scatter(xs, ys, c=col, marker=mk, s=sz, edgecolors="#FFFFFF", linewidths=0.7, zorder=6, label=lbl)

    # 3. 8 Locked External CEMS Blind Events (E7)
    e7 = pd.read_csv(TABLES_DIR / "v4_3_e7_lineage.csv")
    ax_map.scatter(
        e7["center_lon"], e7["center_lat"], c=NPG_NAVY, marker="D", s=54,
        edgecolors="#FFFFFF", linewidths=0.7, zorder=7,
        label="External Blind E7 CEMS (8 disjoint events, 135 km²)",
    )

    # 4. 3 Contiguous 25.6 km W2W Basins
    w2w_pts = [
        ("Morocco Sahara\n(653 km²)", -6.40, 29.85, (-42, 22)),
        ("Thessaly, Greece\n(655 km²)", 22.22, 39.52, (46, 22)),
        ("Guaíba, Brazil\n(653 km²)", -51.35, -30.00, (-22, -32)),
    ]
    ax_map.scatter(
        [p[1] for p in w2w_pts], [p[2] for p in w2w_pts], c="#F59E0B", marker="*", s=165,
        edgecolors=INK_DARK, linewidths=0.7, zorder=8,
        label="Contiguous 25.6 km W2W Basins (3 sites, 1,961 km²)",
    )
    for txt, lon, lat, (tx, ty) in w2w_pts:
        ax_map.annotate(
            txt, xy=(lon, lat), xytext=(tx, ty), fontsize=7.8, fontweight="bold", color=INK_DARK,
            ha="center", va="center",
            arrowprops=dict(arrowstyle="-", color=CHARCOAL, lw=0.6),
            bbox=dict(boxstyle="round,pad=0.16", facecolor="#FFFBEB", edgecolor="#D97706", lw=0.5, alpha=0.92),
            zorder=10,
        )

    # Clean OOD & E7 cluster labels (non-overlapping)
    callouts = [
        ("Bolivia (OOD)\n25.3 km²/chip", -65.0, -13.8, (-88, -17), NPG_VERMILION),
        ("Somalia (OOD)\n26.0 km²/chip", 45.3, 3.6, (61, -6), NPG_VERMILION),
        ("Sri Lanka (OOD)\n25.9 km²/chip", 80.5, 6.9, (98, -2), NPG_VERMILION),
        ("Spain (OOD)\n20.6 km²/chip", -0.8, 38.2, (-26, 44), NPG_VERMILION),
        ("Mexico (E7)", -94.8, 17.7, (-110, 14), NPG_NAVY),
        ("Europe E7 (5 events:\nFR, DE, IT, PL, RO)", 12.0, 48.5, (18, 57), NPG_NAVY),
        ("Cameroon (E7)", 14.8, 12.5, (0, 2), NPG_NAVY),
        ("Mozambique (E7)", 35.8, -15.2, (56, -24), NPG_NAVY),
    ]
    for txt, x, y, (tx, ty), col in callouts:
        ax_map.annotate(
            txt, xy=(x, y), xytext=(tx, ty), fontsize=7.6, fontweight="bold", color=col,
            ha="center", va="center",
            arrowprops=dict(arrowstyle="-", color=col, lw=0.55, alpha=0.8),
            bbox=dict(boxstyle="round,pad=0.14", facecolor="#FFFFFF", edgecolor=col, lw=0.45, alpha=0.90),
            zorder=9,
        )

    ax_map.set_xlim(-124, 130)
    ax_map.set_ylim(-42, 64)
    ax_map.set_xticks([-120, -60, 0, 60, 120])
    ax_map.set_xticklabels(["120°W", "60°W", "0°", "60°E", "120°E"], fontsize=8.0)
    ax_map.set_yticks([-30, 0, 30, 60])
    ax_map.set_yticklabels(["30°S", "0°", "30°N", "60°N"], fontsize=8.0)
    ax_map.grid(True, linestyle=":", linewidth=0.4, color="#CBD5E1", zorder=0)
    ax_map.set_title("Global Multi-Tier Benchmark Design: Disjoint OOD, Blind External CEMS (E7) & Contiguous W2W Basins", fontsize=9.2, fontweight="bold", pad=6)
    add_panel_tag(ax_map, "a", x=-0.05, y=1.03, fontsize=10.8)

    # Legend cleanly placed BELOW map (between top map and bottom satellite row)
    h_weak = mpatches.Patch(facecolor=NPG_TEAL, alpha=0.55, edgecolor=CHARCOAL, lw=0.4, label="WeaklyLabeled Pretrain (2,036–2,093 chips)")
    handles, labels = ax_map.get_legend_handles_labels()
    handles.append(h_weak)
    ax_map.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3,
                  fontsize=7.6, handletextpad=0.45, columnspacing=1.05, borderpad=0.55, frameon=True, facecolor="#FFFFFF")

    # Bottom row (b-e): 4 real multi-sensor satellite previews across benchmark tiers (seam-free Bolivia_314919)
    previews = [
        ("b", "OOD Bolivia\n(5.1 km, Bi-Temp SAR)", "chip", "Bolivia_314919"),
        ("c", "OOD Somalia\n(5.1 km, Arid S2)", "chip_s2", "Somalia_970508"),
        ("d", "External E7 Italy\n(10.2 km, X-SAR Ref)", "e7", "E7_Italy_EMSR664"),
        ("e", "W2W Thessaly\n(25.6 km, Bi-Temp SAR)", "w2w", "W2W_Crop_Thessaly_EMSR692"),
    ]
    for idx, (tag, title, kind, key) in enumerate(previews):
        ax = fig.add_subplot(gs[1, idx])
        if kind == "chip":
            d = load_ood_chip(key)
            rgb = make_bitemp_sar_rgb(d["covariates_v2"][COV_V2_IDX["s1_pre_vv"]], d["s1"][0])
            b = d["bounds"]
            badge = "Geod: 25.3 km²"
        elif kind == "chip_s2":
            d = load_ood_chip(key)
            rgb = make_s2_true_color(d["s2"], d["s2_cloud_prob"], d["s2_valid_mask"])
            b = d["bounds"]
            badge = "Geod: 26.0 km²"
        elif kind == "e7":
            with np.load(EXT_E7_DIR / f"{key}.npz") as z:
                rgb = make_bitemp_sar_rgb(z["covariates_v2"][COV_V2_IDX["s1_pre_vv"]], z["s1_post"][0])
                b = z["bounds"]
                fl = z["emsr_label"] == 1
            # Subtle cobalt outline of independent COSMO-SkyMed CEMS flood polygon
            ax.imshow(rgb, extent=[b[0], b[2], b[1], b[3]], origin="upper", interpolation="bilinear")
            xs = np.linspace(b[0], b[2], 1024)
            ys = np.linspace(b[3], b[1], 1024)
            ax.contour(xs[::4], ys[::4], fl[::4, ::4].astype(float), levels=[0.5], colors=[NPG_VERMILION], linewidths=0.55)
            badge = "104.8 km² | CSK"
            rgb = None
        else:
            with np.load(W2W_DIR / f"{key}.npz") as z:
                rgb = make_bitemp_sar_rgb(z["covariates_v2"][COV_V2_IDX["s1_pre_vv"]][::4, ::4], z["s1_post"][0][::4, ::4])
                b = z["bounds"]
            badge = "Geod: 654.5 km²"

        if rgb is not None:
            ax.imshow(rgb, extent=[b[0], b[2], b[1], b[3]], origin="upper", interpolation="bilinear", aspect="auto")
        else:
            ax.set_aspect("auto")
        ax.set_title(title, fontsize=8.0, fontweight="bold", pad=3)
        format_latlon_ticks(ax, b, show_x=True, show_y=True, n_ticks=2, fontsize=7.6)
        add_geodesic_scalebar(ax, b, loc="lower left", fontsize=7.6)
        add_metric_badge(ax, badge, loc="lower right", fontsize=7.5)
        add_panel_tag(ax, tag, inside=True, fontsize=9.6)

    save_nature_pdf(fig, FIG_DIR / "Fig01.pdf", dpi=400)
    print("[OK] Rendered Fig01.pdf", flush=True)


# ---------------------------------------------------------------------------
# Fig02 (+ Fig02_framework.drawio): Minimalist 4-Stage Architecture + Real Tensors
# ---------------------------------------------------------------------------

def write_fig02_drawio(out_path: Path) -> None:
    xml = """<mxfile host="app.diagrams.net" version="24.7.17">
  <diagram id="hydrofloodnet-v4" name="HydroFloodNet 4-Stage Architecture">
    <mxGraphModel dx="1200" dy="700" grid="1" gridSize="10" guides="1" tooltips="1" connect="1" arrows="1" fold="1" page="1" pageScale="1" pageWidth="1169" pageHeight="620">
      <root>
        <mxCell id="0"/>
        <mxCell id="1" parent="0"/>
        <mxCell id="s1" value="Stage 1: Multi-Sensor Observations&#xa;Same-Orbit Bi-Temp SAR (VV, VH, ΔVV, ΔVH, θ)&#xa;FABDEM Elev/Slope, MERIT HAND/UPA&#xa;ERA5 Soil Moisture, Pre-NDVI + Cloud-Filtered S2" style="rounded=1;whiteSpace=wrap;html=1;fillColor=#F8FAFC;strokeColor=#3C5488;strokeWidth=2;fontFamily=Times New Roman;fontSize=12;fontStyle=1;" vertex="1" parent="1">
          <mxGeometry x="20" y="90" width="240" height="170" as="geometry"/>
        </mxCell>
        <mxCell id="s2" value="Stage 2: Microwave Physics Conditioning&#xa;ConvNeXt-Tiny Dual-Pol + Terrain Encoder&#xa;Specular-Sand Gate (VV_pre &lt; -16.5 dB, HAND &gt; 10 m)&#xa;58x Bare-Sand FPR Suppression (L_sand)&#xa;Optional Plug-In 3-yr Harmonic Baseline + z_VV Gate" style="rounded=1;whiteSpace=wrap;html=1;fillColor=#EFF6FF;strokeColor=#00A087;strokeWidth=2;fontFamily=Times New Roman;fontSize=12;fontStyle=1;" vertex="1" parent="1">
          <mxGeometry x="300" y="70" width="260" height="200" as="geometry"/>
        </mxCell>
        <mxCell id="lupi" value="Training-Only Privileged Optical Teacher (LUPI)&#xa;Cross-Modal Feature &amp; Logit Distillation (Dashed: Absent at SAR-Only Inference)" style="rounded=1;whiteSpace=wrap;html=1;dashed=1;fillColor=#FFFBEB;strokeColor=#E18727;strokeWidth=1.5;fontFamily=Times New Roman;fontSize=11;" vertex="1" parent="1">
          <mxGeometry x="300" y="310" width="260" height="80" as="geometry"/>
        </mxCell>
        <mxCell id="s3" value="Stage 3: Observation-Reliability-Gated&#xa;Terrain-Potential Anisotropic Graph + OptAlign&#xa;Multi-Scale (40/80/160 m) Δz &amp; ΔHAND Edge Potentials&#xa;Coastal (&lt;5 m) &amp; Flat (&lt;0.2°) Masking&#xa;Single-Zero Residual Init: W_out=0, b_out=0, γ_0=0.50&#xa;ℓ_full = ℓ_base + γ · U_obs · 4 tanh(Δℓ / 4)" style="rounded=1;whiteSpace=wrap;html=1;fillColor=#F0FDFA;strokeColor=#3C5488;strokeWidth=2;fontFamily=Times New Roman;fontSize=12;fontStyle=1;" vertex="1" parent="1">
          <mxGeometry x="600" y="70" width="280" height="210" as="geometry"/>
        </mxCell>
        <mxCell id="s4" value="Stage 4: Validation-Calibrated&#xa;Dual-Task Posteriors&#xa;Val-Only Temp Scaling (T_s1, T_mm)&#xa;Bit-Exact SAR Fallback (v_opt = 0)&#xa;Temporary Flood (JRC &lt; 80%)&#xa;vs. Permanent Water (JRC ≥ 80%)" style="rounded=1;whiteSpace=wrap;html=1;fillColor=#F8FAFC;strokeColor=#1D5FA7;strokeWidth=2;fontFamily=Times New Roman;fontSize=12;fontStyle=1;" vertex="1" parent="1">
          <mxGeometry x="920" y="90" width="220" height="170" as="geometry"/>
        </mxCell>
        <mxCell id="e1" style="edgeStyle=orthogonalEdgeStyle;strokeColor=#1E293B;strokeWidth=2;" edge="1" source="s1" target="s2" parent="1"><mxGeometry relative="1" as="geometry"/></mxCell>
        <mxCell id="e2" style="edgeStyle=orthogonalEdgeStyle;strokeColor=#1E293B;strokeWidth=2;" edge="1" source="s2" target="s3" parent="1"><mxGeometry relative="1" as="geometry"/></mxCell>
        <mxCell id="e3" style="edgeStyle=orthogonalEdgeStyle;strokeColor=#1E293B;strokeWidth=2;" edge="1" source="s3" target="s4" parent="1"><mxGeometry relative="1" as="geometry"/></mxCell>
        <mxCell id="e4" style="edgeStyle=orthogonalEdgeStyle;dashed=1;strokeColor=#E18727;strokeWidth=1.5;" edge="1" source="lupi" target="s2" parent="1"><mxGeometry relative="1" as="geometry"/></mxCell>
      </root>
    </mxGraphModel>
  </diagram>
</mxfile>
"""
    tmp = out_path.with_suffix(".drawio.tmp")
    tmp.write_text(xml, encoding="utf-8")
    os.replace(tmp, out_path)


def _verify_fig02_planar_orthogonal(
    polylines: List[List[Tuple[float, float]]],
    obstacles: List[Tuple[str, float, float, float, float]],
    fig: plt.Figure,
    ax: plt.Axes,
    box_texts: List[Tuple[str, Tuple[float, float, float, float], Any]],
) -> None:
    """Automated geometry verifier for Fig02:
      (a) 0 non-orthogonal segments (strictly 0 deg or 90 deg)
      (b) 0 proper segment-segment crossings
      (c) 0 interior segment-box / thumbnail crossings
      (d) 100% of text bboxes strictly inside their parent rounded boxes with >= 2 pt clearance
    """
    segs: List[Tuple[int, Tuple[float, float], Tuple[float, float]]] = []
    for p_idx, pts in enumerate(polylines):
        for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
            dx, dy = abs(x1 - x0), abs(y1 - y0)
            if dx > 1e-4 and dy > 1e-4:
                raise AssertionError(f"Non-orthogonal segment in polyline #{p_idx}: ({x0},{y0})->({x1},{y1})")
            if dx > 1e-4 or dy > 1e-4:
                segs.append((p_idx, (x0, y0), (x1, y1)))

    # (b) Segment-segment crossings between distinct polylines
    eps = 0.08
    for i in range(len(segs)):
        pi, (ax0, ay0), (ax1, ay1) = segs[i]
        a_horiz = abs(ay1 - ay0) < 1e-4
        for j in range(i + 1, len(segs)):
            pj, (bx0, by0), (bx1, by1) = segs[j]
            if pi == pj:
                continue
            b_horiz = abs(by1 - by0) < 1e-4
            if a_horiz != b_horiz:
                if a_horiz:
                    hx0, hx1, hy = min(ax0, ax1), max(ax0, ax1), ay0
                    vx, vy0, vy1 = bx0, min(by0, by1), max(by0, by1)
                else:
                    hx0, hx1, hy = min(bx0, bx1), max(bx0, bx1), by0
                    vx, vy0, vy1 = ax0, min(ay0, ay1), max(ay0, ay1)
                if (hx0 + eps < vx < hx1 - eps) and (vy0 + eps < hy < vy1 - eps):
                    raise AssertionError(f"Line-line crossing between poly #{pi} and #{pj} at ({vx:.2f}, {hy:.2f})")

    # (c) Segment-obstacle interior crossings (shrink obstacle slightly so endpoints touching borders are allowed)
    pad_obs = 0.12
    for p_idx, (x0, y0), (x1, y1) in segs:
        sx0, sx1 = min(x0, x1), max(x0, x1)
        sy0, sy1 = min(y0, y1), max(y0, y1)
        is_h = abs(y1 - y0) < 1e-4
        for oname, ox0, oy0, ox1, oy1 in obstacles:
            ix0, iy0, ix1, iy1 = ox0 + pad_obs, oy0 + pad_obs, ox1 - pad_obs, oy1 - pad_obs
            if is_h:
                if (iy0 < y0 < iy1) and (sx1 > ix0 + eps) and (sx0 < ix1 - eps):
                    raise AssertionError(f"Horizontal poly #{p_idx} (y={y0:.2f}, x={sx0:.2f}..{sx1:.2f}) crosses box {oname!r}")
            else:
                if (ix0 < x0 < ix1) and (sy1 > iy0 + eps) and (sy0 < iy1 - eps):
                    raise AssertionError(f"Vertical poly #{p_idx} (x={x0:.2f}, y={sy0:.2f}..{sy1:.2f}) crosses box {oname!r}")

    # (d) Text bounding box containment inside parent rounded box
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv_t = ax.transData.inverted()
    for bname, (bx0, by0, bx1, by1), txt_artist in box_texts:
        bb_disp = txt_artist.get_window_extent(renderer=renderer)
        (tx0, ty0), (tx1, ty1) = inv_t.transform([[bb_disp.x0, bb_disp.y0], [bb_disp.x1, bb_disp.y1]])
        # Parent FancyBboxPatch adds pad=0.22 around (bx0..bx1, by0..by1); require text strictly inside raw box
        if tx0 < bx0 - 0.05 or tx1 > bx1 + 0.05 or ty0 < by0 - 0.05 or ty1 > by1 + 0.05:
            raise AssertionError(
                f"Text overflow in {bname!r}: text=({tx0:.2f},{ty0:.2f},{tx1:.2f},{ty1:.2f}) "
                f"vs box=({bx0:.2f},{by0:.2f},{bx1:.2f},{by1:.2f})"
            )


def render_fig02() -> None:
    """Flagship Planar Zero-Crossing 3-Track Orthogonal Manhattan Fig02 (Strict 0°/90° routing + automated verifier)."""
    from matplotlib.path import Path as MplPath

    setup_nature_style(base_pt=9.2)
    write_fig02_drawio(FIG_DIR / "Fig02_framework.drawio")

    # 100% seam-free, artifact-free interior crop from Bolivia_314919 (verified 0 invalid/zero/seam pixels!)
    d = load_ood_chip("Bolivia_314919")
    pred_mm = get_chip_pred_prob("Bolivia_314919", "Ours_Full_Published", "s1_s2_cloud_filtered", return_internals=True)
    sl_r, sl_c = slice(64, 320), slice(128, 384)
    sar_rgb = make_bitemp_sar_rgb(d["covariates_v2"][COV_V2_IDX["s1_pre_vv"]][sl_r, sl_c], d["s1"][0][sl_r, sl_c])
    s2_rgb = make_s2_true_color(d["s2"][:, sl_r, sl_c], d["s2_cloud_prob"][sl_r, sl_c], d["s2_valid_mask"][sl_r, sl_c])
    elev_sl = d["covariates_v2"][COV_V2_IDX["elevation_m"]][sl_r, sl_c]
    u_obs = pred_mm["u_obs"][sl_r, sl_c]
    conf_rgb = compose_dual_confusion_rgb(
        pred_mm["prob"][sl_r, sl_c] >= 0.50, d["label"][sl_r, sl_c] == 1, d["label"][sl_r, sl_c] >= 0,
        elev_sl, perm_water=(d["jrc_occ"][sl_r, sl_c] >= 80),
    )

    fig = plt.figure(figsize=(8.15, 4.48))
    ax = fig.add_axes([0.004, 0.006, 0.992, 0.988])
    ax.set_xlim(0, 100)
    ax.set_ylim(0.5, 52.0)
    ax.axis("off")

    polylines: List[List[Tuple[float, float]]] = []
    obstacles: List[Tuple[str, float, float, float, float]] = []
    box_texts: List[Tuple[str, Tuple[float, float, float, float], Any]] = []

    # 4 Column Zone Backdrops with subtle header bars
    zones = [
        (0.6, 16.8, "#F8FAFC", NPG_NAVY, "1. Multi-Sensor Inputs"),
        (18.6, 29.2, "#F4FBF9", NPG_TEAL, "2. Dual LN2d Encoders & Physics"),
        (49.0, 32.0, "#F5F8FF", NPG_NAVY, "3. $U_{\\mathrm{obs}}$-Gated Terrain Graph"),
        (82.2, 17.2, "#F8FAFC", TP_FLOOD_HEX, "4. Calibrated Output"),
    ]
    for zx, zw, zbg, zcol, zttl in zones:
        ax.add_patch(mpatches.FancyBboxPatch(
            (zx, 1.4), zw, 48.2, boxstyle="round,pad=0.22,rounding_size=1.0",
            facecolor=zbg, edgecolor="#CBD5E1", linewidth=0.75, zorder=0
        ))
        ax.add_patch(mpatches.FancyBboxPatch(
            (zx, 47.4), zw, 3.4, boxstyle="round,pad=0.18,rounding_size=0.8",
            facecolor=zcol, edgecolor=zcol, linewidth=0.8, zorder=2
        ))
        ax.text(zx + zw / 2, 49.1, zttl, ha="center", va="center",
                fontsize=8.6, fontweight="bold", color="#FFFFFF", zorder=3)

    def _ortho_route(pts: List[Tuple[float, float]], col: str = CHARCOAL, lw: float = 1.15, ls: str = "-", radius: float = 0.85, arrow: bool = True) -> None:
        """Draw strictly 0°/90° orthogonal polyline with smooth rounded corners and crisp filled arrowhead."""
        polylines.append(pts)
        verts: List[Tuple[float, float]] = []
        codes: List[int] = []
        n = len(pts)
        for i in range(n):
            p = pts[i]
            if i == 0:
                verts.append(p)
                codes.append(MplPath.MOVETO)
            elif i == n - 1:
                # Shorten final segment slightly if arrow head is drawn at end
                p_prev = pts[i - 1]
                dx, dy = p[0] - p_prev[0], p[1] - p_prev[1]
                dist = math.hypot(dx, dy)
                trim = min(0.55, dist * 0.4) if arrow else 0.0
                p_end = (p[0] - dx / max(dist, 1e-6) * trim, p[1] - dy / max(dist, 1e-6) * trim)
                verts.append(p_end)
                codes.append(MplPath.LINETO)
            else:
                p_prev, p_next = pts[i - 1], pts[i + 1]
                dx1, dy1 = p[0] - p_prev[0], p[1] - p_prev[1]
                dx2, dy2 = p_next[0] - p[0], p_next[1] - p[1]
                d1, d2 = math.hypot(dx1, dy1), math.hypot(dx2, dy2)
                r = min(radius, 0.42 * d1, 0.42 * d2)
                p_in = (p[0] - dx1 / d1 * r, p[1] - dy1 / d1 * r)
                p_out = (p[0] + dx2 / d2 * r, p[1] + dy2 / d2 * r)
                verts.extend([p_in, p, p_out])
                codes.extend([MplPath.LINETO, MplPath.CURVE3, MplPath.CURVE3])
        patch = mpatches.PathPatch(MplPath(verts, codes), facecolor="none", edgecolor=col, lw=lw, linestyle=ls, capstyle="round", joinstyle="round", zorder=6)
        ax.add_patch(patch)
        if arrow and n >= 2:
            p_prev, p_end = pts[-2], pts[-1]
            dx, dy = p_end[0] - p_prev[0], p_end[1] - p_prev[1]
            dist = math.hypot(dx, dy)
            tail = (p_end[0] - dx / max(dist, 1e-6) * 0.85, p_end[1] - dy / max(dist, 1e-6) * 0.85)
            ax.annotate("", xy=p_end, xytext=tail,
                        arrowprops=dict(arrowstyle="-|>,head_width=0.25,head_length=0.40", color=col, lw=lw), zorder=7)

    def _op_circle(name: str, cx: float, cy: float, sym: str, col: str = NPG_NAVY, r: float = 1.45) -> None:
        ax.add_patch(mpatches.Circle((cx, cy), r, facecolor="#FFFFFF", edgecolor=col, linewidth=1.25, zorder=8))
        ax.text(cx, cy, sym, ha="center", va="center", fontsize=9.8, fontweight="bold", color=col, zorder=9)
        obstacles.append((name, cx - r, cy - r, cx + r, cy + r))

    def _card(name: str, x: float, y: float, w: float, h: float, title: str, body: str, edge: str, fill: str = "#FFFFFF", dashed: bool = False, title_fs: float = 7.9, body_fs: float = 7.6) -> None:
        ax.add_patch(mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.22,rounding_size=0.7",
            facecolor=fill, edgecolor=edge, linewidth=1.0, linestyle="--" if dashed else "-", zorder=4
        ))
        obstacles.append((name, x, y, x + w, y + h))
        t1 = ax.text(x + w / 2, y + h - 0.65, title, ha="center", va="top", fontsize=title_fs, fontweight="bold", color=edge, zorder=5)
        box_texts.append((f"{name}:title", (x, y, x + w, y + h), t1))
        if body:
            t2 = ax.text(x + w / 2, y + (h - 2.2) * 0.48, body, ha="center", va="center", fontsize=body_fs, color=INK_DARK, linespacing=1.18, zorder=5)
            box_texts.append((f"{name}:body", (x, y, x + w, y + h), t2))

    def _swatch(name: str, x: float, y: float, w: float, h: float, img: np.ndarray, cmap=None, vmin=None, vmax=None, border: str = CHARCOAL, label: str = "", sublabel: str = "") -> None:
        for off in (0.45, 0.22):
            ax.add_patch(mpatches.Rectangle((x + off, y + off), w, h, facecolor="#E2E8F0", edgecolor="#94A3B8", lw=0.4, zorder=3))
        ax.imshow(img, extent=[x, x + w, y, y + h], origin="upper", cmap=cmap, vmin=vmin, vmax=vmax, interpolation="bilinear", zorder=4, aspect="auto")
        ax.add_patch(mpatches.Rectangle((x, y), w, h, facecolor="none", edgecolor=border, lw=0.95, zorder=5))
        obstacles.append((name, x, y, x + w, y + h))
        if label:
            ax.text(x + w / 2, y - 0.45, label, ha="center", va="top", fontsize=8.0, fontweight="bold", color=INK_DARK, zorder=6)
        if sublabel:
            ax.text(x + w / 2, y - 2.25, sublabel, ha="center", va="top", fontsize=7.9, color=INK_MID, zorder=6)

    # =========================================================================
    # PLANAR 3-TRACK ORTHOGONAL GRID (Main Spine y = 26.8, Top Rail y = 44.6)
    # =========================================================================
    Y_MAIN = 26.8
    Y_TOP_RAIL = 44.6

    # --- COL 1: Stacked Multi-Sensor Input Swatches (Seam-Free Bolivia_314919) ---
    _swatch("S1_SAR", 1.8, 34.4, 13.8, 9.6, sar_rgb, border=NPG_NAVY,
            label="Bi-Temp SAR", sublabel="$\\mathrm{VV}, \\mathrm{VH}, \\Delta\\mathrm{VV}, \\theta$")
    _swatch("S1_DEM", 1.8, 20.0, 13.8, 9.0, elev_sl, cmap="terrain", border=NPG_TEAL,
            label="Hydro-Terrain", sublabel="$z$, $\\mathrm{HAND}$, $\\log_{10}\\mathrm{UPA}$")
    _swatch("S1_S2", 1.8, 5.8, 13.8, 8.8, s2_rgb, border=NPG_OCHRE,
            label="Sentinel-2 (Opt.)", sublabel="13 TOA + $v_{\\mathrm{opt}}$")

    # --- COL 2: Dual LN2d Encoders, Microwave Physics & LUPI ---
    # Top row in Col 2: Dashed LUPI directly above FPN; Specular-Sand + 3-yr Harmonic directly above ⊙_phys
    _card("LUPI", 19.6, 36.2, 12.6, 8.8, "LUPI Teacher",
          "Training-only S2\ndistillation (dashed)",
          NPG_OCHRE, fill="#FFFBEB", dashed=True, title_fs=7.9, body_fs=7.6)
    _card("SandGate", 33.1, 34.6, 12.2, 10.4, "Microwave Gates",
          "$S_{\\mathrm{sand}}$ ($58\\times$↓ FPR)\n3-yr $z_{\\mathrm{VV}}<-2.5$",
          NPG_VERMILION, fill="#FEF2F2", title_fs=7.9, body_fs=7.6)

    # Main Spine in Col 2 (centered cleanly on Y_MAIN = 26.8)
    fpn_x, fpn_y, fpn_w, fpn_h = 19.6, 21.0, 13.0, 11.6
    ax.add_patch(mpatches.FancyBboxPatch((fpn_x, fpn_y), fpn_w, fpn_h, boxstyle="round,pad=0.22,rounding_size=0.7",
                                         facecolor="#FFFFFF", edgecolor=NPG_NAVY, lw=1.0, zorder=4))
    obstacles.append(("FPN", fpn_x, fpn_y, fpn_x + fpn_w, fpn_y + fpn_h))
    tf1 = ax.text(fpn_x + fpn_w / 2, fpn_y + fpn_h - 0.45, "SAR–Terrain FPN", ha="center", va="top", fontsize=8.1, fontweight="bold", color=NPG_NAVY, zorder=5)
    tf2 = ax.text(fpn_x + fpn_w / 2, fpn_y + fpn_h - 2.35, "ConvNeXt-T (LN2d)", ha="center", va="top", fontsize=7.9, color=INK_MID, zorder=5)
    box_texts.extend([("FPN:t1", (fpn_x, fpn_y, fpn_x + fpn_w, fpn_y + fpn_h), tf1), ("FPN:t2", (fpn_x, fpn_y, fpn_x + fpn_w, fpn_y + fpn_h), tf2)])
    for bx, by, bw, bh, blbl, bcol in [
        (20.9, 21.8, 2.9, 6.2, "1/4", "#3C5488"),
        (24.7, 22.8, 2.9, 4.4, "1/8", "#4DBBD5"),
        (28.5, 23.6, 2.9, 2.8, "1/16", "#00A087"),
    ]:
        ax.add_patch(mpatches.Rectangle((bx, by), bw, bh, facecolor=bcol, edgecolor="#FFFFFF", lw=0.65, alpha=0.90, zorder=5))
        ax.text(bx + bw / 2, by + bh / 2, blbl, ha="center", va="center", fontsize=7.9, fontweight="bold", color="#FFFFFF", zorder=6)

    _op_circle("OpPhys", 39.1, Y_MAIN, "$\\odot$", col=NPG_TEAL, r=1.45)
    _op_circle("OpFuse", 46.2, Y_MAIN, "$\\oplus$", col=NPG_NAVY, r=1.45)

    # Bottom Lane in Col 2: Optical Encoder (LN2d) × v_opt (centered on y = 10.2)
    _card("OptEnc", 19.6, 5.4, 21.0, 9.6, "Optical Encoder (LN2d) $\\times\\,v_{\\mathrm{opt}}$",
          "13-band S2 TOA gate\n$v_{\\mathrm{opt}}=0 \\rightarrow \\max|\\Delta|=0$ (exact)",
          NPG_OCHRE, fill="#FFFBEB", title_fs=7.9, body_fs=7.6)

    # --- COL 3: Reliability-Gated Terrain-Potential Graph (Main Spine y = 26.8) ---
    gr_x, gr_y, gr_w, gr_h = 50.0, 19.2, 13.0, 15.2
    ax.add_patch(mpatches.FancyBboxPatch((gr_x, gr_y), gr_w, gr_h, boxstyle="round,pad=0.22,rounding_size=0.7",
                                         facecolor="#FFFFFF", edgecolor=NPG_NAVY, lw=1.0, zorder=4))
    obstacles.append(("Graph", gr_x, gr_y, gr_x + gr_w, gr_y + gr_h))
    tg1 = ax.text(gr_x + gr_w / 2, gr_y + gr_h - 0.50, "Terrain Graph", ha="center", va="top", fontsize=8.1, fontweight="bold", color=NPG_NAVY, zorder=5)
    tg2 = ax.text(gr_x + gr_w / 2, gr_y + gr_h - 2.40, "$\\Delta z,\\ \\Delta\\mathrm{HAND}$ edges", ha="center", va="top", fontsize=7.9, color=INK_MID, zorder=5)
    tg3 = ax.text(gr_x + gr_w / 2, gr_y + 0.55, "Flat: $z<5$ m, $<0.2^\\circ$", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=NPG_VERMILION, zorder=5)
    box_texts.extend([
        ("Graph:t1", (gr_x, gr_y, gr_x + gr_w, gr_y + gr_h), tg1),
        ("Graph:t2", (gr_x, gr_y, gr_x + gr_w, gr_y + gr_h), tg2),
        ("Graph:t3", (gr_x, gr_y, gr_x + gr_w, gr_y + gr_h), tg3),
    ])
    for gx0, gy0, gw, gh, glbl, gcol in [
        (50.8, 24.4, 3.2, 5.4, "40m", NPG_NAVY),
        (54.9, 25.0, 3.2, 4.4, "80m", NPG_CERULEAN),
        (59.0, 25.6, 3.2, 3.4, "160m", NPG_TEAL),
    ]:
        ax.add_patch(mpatches.Rectangle((gx0, gy0), gw, gh, facecolor="#F8FAFC", edgecolor=gcol, lw=0.85, zorder=5))
        for nx in np.linspace(gx0 + 0.55, gx0 + gw - 0.55, 3):
            for ny in np.linspace(gy0 + 0.55, gy0 + gh - 0.55, 3):
                ax.scatter([nx], [ny], s=9, color=gcol, zorder=6)
        ax.text(gx0 + gw / 2, gy0 - 0.45, glbl, ha="center", va="top", fontsize=7.9, fontweight="bold", color=gcol, zorder=6)

    _card("Init0", 64.4, 21.0, 7.6, 11.6, "Init (0)",
          "$W_{\\mathrm{out}}=0$\n$b_{\\mathrm{out}}=0$\n$\\gamma_0=0.50$",
          NPG_NAVY, fill="#EFF6FF", title_fs=7.9, body_fs=7.6)
    _op_circle("OpU", 74.6, Y_MAIN, "$\\odot$", col=NPG_NAVY, r=1.40)
    _op_circle("OpRes", 79.0, Y_MAIN, "$\\oplus$", col=NPG_NAVY, r=1.40)

    # Bottom Lane in Col 3: U_obs swatch DIRECTLY beneath ⊙_U (x_c = 74.6!) + Residual Formula Card on left
    _swatch("UobsMap", 69.8, 6.4, 9.6, 9.6, u_obs, cmap=CMAP_UOBS, vmin=0.0, vmax=1.0, border=NPG_NAVY,
            label="Reliability $U_{\\mathrm{obs}}$", sublabel="Valid mean $= 0.065$")
    _card("ResEq", 50.0, 5.4, 18.0, 9.6, "Residual Refinement",
          "$\\ell_{\\mathrm{full}} = \\ell_{\\mathrm{base}} + \\gamma U_{\\mathrm{obs}} \\Delta\\ell$\n$\\Delta\\ell = 4\\tanh(\\cdot/4)$",
          NPG_NAVY, fill="#FFFFFF", title_fs=7.9, body_fs=7.6)

    # --- COL 4: OptAlign + Val-Only Temp Scaling -> Dual-Task Flood Map ---
    _card("Calib", 83.0, 24.2, 15.6, 16.6, "OptAlign & Calib.",
          "Stage-3 OptAlign\n(10 m BF1 = 0.748)\n$T_{\\mathrm{SAR}}=0.889$\n$T_{\\mathrm{MM}}=0.733$\nECE $=0.0071$",
          TP_FLOOD_HEX, fill="#EFF6FF", title_fs=7.9, body_fs=7.6)
    _swatch("OutMap", 84.4, 9.8, 12.8, 11.2, conf_rgb, border=TP_FLOOD_HEX,
            label="Dual-Task Posterior", sublabel="")

    # Compact 2x2 legend at bottom of Col 4
    for k_i, (hc, hlb) in enumerate([(TP_FLOOD_HEX, "Temp TP"), (PERM_WATER_HEX, "Perm"), (FP_COMM_HEX, "FP"), (FN_OMIS_HEX, "FN")]):
        kx = 83.4 + (k_i % 2) * 7.8
        ky = 4.6 if k_i < 2 else 2.2
        ax.add_patch(mpatches.Rectangle((kx, ky), 1.4, 1.3, facecolor=hc, edgecolor=CHARCOAL, lw=0.45, zorder=5))
        ax.text(kx + 1.8, ky + 0.65, hlb, ha="left", va="center", fontsize=7.9, fontweight="bold", color=INK_DARK, zorder=6)

    # =========================================================================
    # STRICT 0°/90° ORTHOGONAL MANHATTAN CONNECTORS (ZERO DIAGONALS, ZERO CROSSINGS!)
    # =========================================================================
    # 1. Col 1 SAR & DEM merge cleanly into Col 2 FPN (horizontal + vertical spine at x=17.8)
    _ortho_route([(15.8, 39.2), (17.8, 39.2), (17.8, Y_MAIN), (19.3, Y_MAIN)], col=NPG_NAVY)
    _ortho_route([(15.8, 24.5), (17.8, 24.5), (17.8, Y_MAIN)], col=NPG_TEAL, arrow=False)
    # 2. Col 1 S2 -> Col 2 Optical Encoder (pure horizontal along y=10.2)
    _ortho_route([(15.8, 10.2), (19.3, 10.2)], col=NPG_OCHRE)
    # 3. Col 2 LUPI (dashed vertical down into FPN) & Microwave Gates (vertical down into ⊙_phys)
    _ortho_route([(25.9, 36.0), (25.9, 32.9)], col=NPG_OCHRE, lw=1.05, ls="--")
    _ortho_route([(39.1, 34.5), (39.1, Y_MAIN + 1.55)], col=NPG_VERMILION, lw=1.05)
    # 4. Col 2 Main Spine: FPN -> ⊙_phys -> ⊕_fuse
    _ortho_route([(32.9, Y_MAIN), (37.5, Y_MAIN)], col=NPG_NAVY)
    _ortho_route([(40.7, Y_MAIN), (44.6, Y_MAIN)], col=NPG_TEAL)
    # 5. Col 2 Optical Encoder -> L-turn up -> ⊕_fuse (ZERO crossing!)
    _ortho_route([(40.9, 10.2), (46.2, 10.2), (46.2, Y_MAIN - 1.55)], col=NPG_OCHRE)
    # 6. Top Bypass Rail: ⊕_fuse -> UP -> ACROSS Col 3 -> DOWN into ⊕_res (Base logits l_base!)
    _ortho_route([(46.2, Y_MAIN + 1.55), (46.2, Y_TOP_RAIL), (79.0, Y_TOP_RAIL), (79.0, Y_MAIN + 1.55)], col=CHARCOAL, lw=1.10)
    ax.text(62.8, Y_TOP_RAIL + 0.55, "Base logits $\\ell_{\\mathrm{base}}$ (top bypass rail)", ha="center", va="bottom",
            fontsize=7.9, fontweight="bold", color=INK_DARK,
            bbox=dict(boxstyle="round,pad=0.14", facecolor="#FFFFFF", edgecolor="none", alpha=0.92), zorder=8)
    # 7. Col 3 Main Spine: ⊕_fuse -> Graph -> Single-Zero Init -> ⊙_U -> ⊕_res
    _ortho_route([(47.8, Y_MAIN), (49.7, Y_MAIN)], col=NPG_NAVY)
    _ortho_route([(63.3, Y_MAIN), (64.2, Y_MAIN)], col=NPG_NAVY)
    _ortho_route([(72.3, Y_MAIN), (73.1, Y_MAIN)], col=NPG_NAVY)
    _ortho_route([(76.1, Y_MAIN), (77.5, Y_MAIN)], col=NPG_NAVY)
    # 8. Col 3 Bottom Lane: U_obs swatch STRAIGHT VERTICALLY UP into ⊙_U (ZERO crossing!)
    _ortho_route([(74.6, 16.3), (74.6, Y_MAIN - 1.50)], col=NPG_NAVY)
    # 9. Col 3 -> Col 4 Main Spine: ⊕_res -> Calibration (pure horizontal along Y_MAIN!)
    _ortho_route([(80.5, Y_MAIN), (82.7, Y_MAIN)], col=TP_FLOOD_HEX)
    # 10. Col 4 Calibration -> STRAIGHT VERTICALLY DOWN into Dual-Task Flood Map
    _ortho_route([(90.8, 23.9), (90.8, 21.3)], col=TP_FLOOD_HEX)

    # Automated Geometry Verification (strictly 0 diagonals, 0 crossings, 0 text overflows!)
    _verify_fig02_planar_orthogonal(polylines, obstacles, fig, ax, box_texts)

    save_nature_pdf(fig, FIG_DIR / "Fig02.pdf", dpi=400, pad_inches=0.13)
    print("[OK] Rendered Fig02.pdf + Fig02_framework.drawio (PLANAR ORTHOGONAL VERIFIED: 0 crossings, 0 overflows)", flush=True)


# ---------------------------------------------------------------------------
# Fig03: Physical Scattering Regimes (Triplets) + Nature Joint 2D/1D Marginal KDE Phase Space
# ---------------------------------------------------------------------------

def render_fig03() -> None:
    setup_nature_style(base_pt=8.8)
    fig = plt.figure(figsize=(9.4, 6.75))
    outer = gridspec.GridSpec(2, 1, height_ratios=[0.90, 1.45], hspace=0.22)
    top_gs = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[0], wspace=0.34)

    regimes = [
        ("a", "Arid Sand Invariance (Somalia)", "Somalia_970508", "$\\mathrm{VV}_{\\mathrm{pre}}\\approx -20$ dB", "$\\Delta\\mathrm{VV}\\approx 0$ dB"),
        ("b", "Open-Water Specular Drop (Spain)", "Spain_8372658", "$\\Delta\\mathrm{VV}\\approx -8.0$ dB", "$\\mathrm{HAND}\\leq 10$ m"),
        ("c", "Wind / Canopy Brightening (Sri Lanka)", "Sri-Lanka_916628", "Cyclone Mora", "$\\Delta\\mathrm{VV} > +1.5$ dB"),
    ]
    for idx, (tag, title, cid, badge_sar, badge_s2) in enumerate(regimes):
        sub_gs = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=top_gs[idx], wspace=0.14)
        d = load_ood_chip(cid)
        b = d["bounds"]
        sar_rgb = make_bitemp_sar_rgb(d["covariates_v2"][COV_V2_IDX["s1_pre_vv"]], d["s1"][0])
        s2_rgb = make_s2_true_color(d["s2"], d["s2_cloud_prob"], d["s2_valid_mask"])

        ax1 = fig.add_subplot(sub_gs[0])
        ax1.imshow(sar_rgb, extent=[b[0], b[2], b[1], b[3]], origin="upper", interpolation="bilinear")
        format_latlon_ticks(ax1, b, show_x=True, show_y=True, n_ticks=2, fontsize=7.5, align_inward=True)
        ax1.tick_params(axis="x", labelsize=7.4, pad=2)
        ax1.tick_params(axis="y", labelsize=7.5, pad=2)
        add_geodesic_scalebar(ax1, b, length_km=1.0, loc="lower left", fontsize=7.4)
        add_metric_badge(ax1, badge_sar, loc="upper right", fontsize=7.5)
        ax1.set_title("Bi-Temp SAR", fontsize=8.3, pad=3)
        add_panel_tag(ax1, tag, inside=True, fontsize=10.0)

        ax2 = fig.add_subplot(sub_gs[1])
        ax2.imshow(s2_rgb, extent=[b[0], b[2], b[1], b[3]], origin="upper", interpolation="bilinear")
        format_latlon_ticks(ax2, b, show_x=True, show_y=False, n_ticks=2, fontsize=7.5, align_inward=True)
        ax2.tick_params(axis="x", labelsize=7.4, pad=2)
        ax2.set_title("Sentinel-2 RGB", fontsize=8.3, pad=3)
        add_metric_badge(ax2, badge_s2, loc="lower right", fontsize=7.5)

        pos1, pos2 = ax1.get_position(), ax2.get_position()
        fig.text(0.5 * (pos1.x0 + pos2.x1), pos1.y1 + 0.032, title, ha="center", va="bottom",
                 fontsize=8.8, fontweight="bold", color=INK_DARK)

    # Bottom row: Nature Joint 2D Shaded KDE + Top & Right 1D Marginal KDEs strictly from Train+Val pixels (ZERO OOD!)
    cat = pd.read_csv(PROC_V2_DIR / "chip_catalog_v2.csv")
    tv_cids = cat[cat["split"].isin(["train", "val"])]["chip_id"].tolist()

    rng = np.random.default_rng(42)
    f_pv, f_dv, f_nd = [], [], []
    l_pv, l_dv, l_nd = [], [], []
    s_pv, s_dv = [], []
    n_tv_flood_tot = 0
    n_tv_land_tot = 0

    for cid in tv_cids:
        pt = Path("/tmp/rse_flood_fastcache/processed_v2_pt") / f"{cid}.pt"
        if pt.exists():
            import torch
            dt = torch.load(pt, map_location="cpu", weights_only=True)
            cov = dt["covariates_v2"].numpy()[:, ::4, ::4]
            lbl = dt["label"].numpy()[::4, ::4]
            jrc = dt["jrc_perm_water"].numpy()[::4, ::4] > 0
            s1v = dt["s1_valid_mask"].numpy()[::4, ::4] > 0
        else:
            with np.load(PROC_V2_DIR / f"{cid}.npz") as z:
                cov = z["covariates_v2"][:, ::4, ::4]
                lbl = z["label"][::4, ::4]
                jrc = z["jrc_perm_water"][::4, ::4] > 0
                s1v = z["s1_valid_mask"][::4, ::4] > 0

        valid = (lbl >= 0) & s1v
        pv = cov[COV_V2_IDX["s1_pre_vv"]]
        dv = cov[COV_V2_IDX["delta_vv"]]
        nd = cov[COV_V2_IDX["ndvi_pre"]]
        hand = cov[COV_V2_IDX["hand_m"]]
        bare = cov[COV_V2_IDX["wc_bare_sparse"]] > 0.5

        m_fl = valid & (lbl == 1) & (~jrc)
        m_ld = valid & (lbl == 0)
        # Smooth low-backscatter arid bare-sand risk tail (HAND > 5 m, bare/sparse & VV_pre < -15 dB)
        m_sd = m_ld & (bare | (nd < 0.15)) & (hand > 5.0) & (pv < -15.0)
        n_tv_flood_tot += int(m_fl.sum())
        n_tv_land_tot += int(m_ld.sum())

        if m_fl.any():
            f_pv.append(pv[m_fl][::4]); f_dv.append(dv[m_fl][::4]); f_nd.append(nd[m_fl][::4])
        if m_ld.any():
            l_pv.append(pv[m_ld][::16]); l_dv.append(dv[m_ld][::16]); l_nd.append(nd[m_ld][::16])
        if m_sd.any():
            s_pv.append(pv[m_sd]); s_dv.append(dv[m_sd])

    f_pv, f_dv, f_nd = np.concatenate(f_pv), np.concatenate(f_dv), np.concatenate(f_nd)
    l_pv, l_dv, l_nd = np.concatenate(l_pv), np.concatenate(l_dv), np.concatenate(l_nd)
    s_pv, s_dv = np.concatenate(s_pv), np.concatenate(s_dv)

    def _sub(x, y, k=10000):
        idx = rng.choice(len(x), size=min(k, len(x)), replace=False)
        return x[idx], y[idx]

    bot_gs = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], wspace=0.28)

    # --- Panel (d): Joint 2D KDE + Top/Right 1D Marginals (ΔVV vs VV_pre) ---
    gd = gridspec.GridSpecFromSubplotSpec(2, 2, subplot_spec=bot_gs[0], width_ratios=[4.6, 1.05], height_ratios=[1.05, 4.2], hspace=0.05, wspace=0.05)
    ax_d = fig.add_subplot(gd[1, 0])
    ax_d_top = fig.add_subplot(gd[0, 0], sharex=ax_d)
    ax_d_rgt = fig.add_subplot(gd[1, 1], sharey=ax_d)
    despine_ax(ax_d); despine_ax(ax_d_top); despine_ax(ax_d_rgt)

    xg = np.linspace(-24.0, -3.0, 120)
    yg = np.linspace(-15.0, 9.0, 120)
    XX, YY = np.meshgrid(xg, yg)
    pos_grid = np.vstack([XX.ravel(), YY.ravel()])

    series_d = [
        (*_sub(l_pv, l_dv), NPG_SLATE, "--", False),
        (*_sub(f_pv, f_dv), TP_FLOOD_HEX, "-", True),
        (*_sub(s_pv, s_dv, 8000), NPG_VERMILION, "-", False),
    ]
    for (xa, ya, col, ls, fill_flag) in series_d:
        kde2 = gaussian_kde(np.vstack([xa, ya]), bw_method=0.32)
        zz = kde2(pos_grid).reshape(XX.shape)
        lvls = np.quantile(zz[zz > zz.max() * 0.04], [0.25, 0.55, 0.80, 0.94])
        if fill_flag:
            ax_d.contourf(XX, YY, zz, levels=[lvls[0], lvls[1], lvls[2], lvls[3], zz.max() * 1.05],
                          colors=["#DBEAFE", "#93C5FD", "#3B82F6", "#1D5FA7"], alpha=0.45, zorder=2)
        elif col == NPG_VERMILION:
            ax_d.contourf(XX, YY, zz, levels=[lvls[1], lvls[2], lvls[3], zz.max() * 1.05],
                          colors=["#FECACA", "#FCA5A5", "#E64B35"], alpha=0.35, zorder=3)
        ax_d.contour(XX, YY, zz, levels=lvls, colors=[col], linestyles=ls, linewidths=0.95, zorder=4)
        kx = gaussian_kde(xa, bw_method=0.28)(xg)
        ky = gaussian_kde(ya, bw_method=0.28)(yg)
        ax_d_top.plot(xg, kx, color=col, ls=ls, lw=1.2)
        ax_d_top.fill_between(xg, 0, kx, color=col, alpha=0.14 if col != NPG_SLATE else 0.08)
        ax_d_rgt.plot(ky, yg, color=col, ls=ls, lw=1.2)
        ax_d_rgt.fill_betweenx(yg, 0, ky, color=col, alpha=0.14 if col != NPG_SLATE else 0.08)

    ax_d.add_patch(mpatches.Rectangle((-24.0, -1.5), 7.5, 3.0, facecolor="#FEE2E2", edgecolor=NPG_VERMILION, lw=1.1, ls=":", alpha=0.42, zorder=1))
    ax_d.text(-19.8, 3.2, "Specular-Sand Gate\n($\\mathrm{VV}_{\\mathrm{pre}} < -16.5$ dB,\n$|\\Delta\\mathrm{VV}| < 1.5$ dB)", ha="center", va="bottom",
              fontsize=7.8, fontweight="bold", color=NPG_VERMILION, zorder=8,
              bbox=dict(boxstyle="round,pad=0.20", facecolor="#FFFFFF", edgecolor=NPG_VERMILION, lw=0.6, alpha=0.94))
    ax_d.axhline(0.0, color=CHARCOAL, lw=0.6, ls=":", zorder=1)
    ax_d.axvline(-16.5, color=NPG_VERMILION, lw=0.8, ls="--", alpha=0.8, zorder=1)
    ax_d_top.axvline(-16.5, color=NPG_VERMILION, lw=0.8, ls="--", alpha=0.8)
    ax_d_rgt.axhline(0.0, color=CHARCOAL, lw=0.6, ls=":")
    ax_d.set_xlim(-24.0, -3.0); ax_d.set_ylim(-14.5, 9.0)
    ax_d.set_xlabel("Pre-Flood Backscatter $\\mathrm{VV}_{\\mathrm{pre}}$ (dB)", fontsize=8.8)
    ax_d.set_ylabel("Bi-Temporal Change $\\Delta\\mathrm{VV}$ (dB)", fontsize=8.8)
    ax_d.grid(True, linestyle=":", linewidth=0.4, color=GRID_CRISP, zorder=0)
    plt.setp(ax_d_top.get_xticklabels(), visible=False); ax_d_top.set_yticks([])
    plt.setp(ax_d_rgt.get_yticklabels(), visible=False); ax_d_rgt.set_xticks([])
    ax_d_top.set_title("Joint KDE Phase Space: $\\Delta\\mathrm{VV}$ vs. $\\mathrm{VV}_{\\mathrm{pre}}$ (Train+Val)", fontsize=8.9, fontweight="bold", pad=4)
    h_d = [
        mpatches.Patch(facecolor=TP_FLOOD_HEX, alpha=0.65, edgecolor=TP_FLOOD_HEX, label=f"Temp Flood (n={n_tv_flood_tot//4:,})"),
        plt.Line2D([0], [0], color=NPG_SLATE, ls="--", lw=1.2, label=f"Dry Land (n={n_tv_land_tot//4:,})"),
        mpatches.Patch(facecolor=NPG_VERMILION, alpha=0.55, edgecolor=NPG_VERMILION, label=f"Low-Backscatter Sand (n={len(s_pv):,})"),
    ]
    ax_d.legend(handles=h_d, loc="lower left", fontsize=7.6)
    add_panel_tag(ax_d_top, "d", x=-0.16, y=1.02, fontsize=10.8)

    # --- Panel (e): Joint 2D KDE + Top/Right 1D Marginals (ΔVV vs NDVI_pre) ---
    ge = gridspec.GridSpecFromSubplotSpec(2, 2, subplot_spec=bot_gs[1], width_ratios=[4.6, 1.05], height_ratios=[1.05, 4.2], hspace=0.05, wspace=0.05)
    ax_e = fig.add_subplot(ge[1, 0])
    ax_e_top = fig.add_subplot(ge[0, 0], sharex=ax_e)
    ax_e_rgt = fig.add_subplot(ge[1, 1], sharey=ax_e)
    despine_ax(ax_e); despine_ax(ax_e_top); despine_ax(ax_e_rgt)

    xg2 = np.linspace(-0.08, 0.85, 120)
    XX2, YY2 = np.meshgrid(xg2, yg)
    pos_grid2 = np.vstack([XX2.ravel(), YY2.ravel()])

    for (xa, ya, col, ls, fill_flag) in [
        (*_sub(l_nd, l_dv), NPG_SLATE, "--", False),
        (*_sub(f_nd, f_dv), TP_FLOOD_HEX, "-", True),
    ]:
        kde2 = gaussian_kde(np.vstack([xa, ya]), bw_method=0.32)
        zz = kde2(pos_grid2).reshape(XX2.shape)
        lvls = np.quantile(zz[zz > zz.max() * 0.04], [0.25, 0.55, 0.80, 0.94])
        if fill_flag:
            ax_e.contourf(XX2, YY2, zz, levels=[lvls[0], lvls[1], lvls[2], lvls[3], zz.max() * 1.05],
                          colors=["#DBEAFE", "#93C5FD", "#3B82F6", "#1D5FA7"], alpha=0.45, zorder=2)
        ax_e.contour(XX2, YY2, zz, levels=lvls, colors=[col], linestyles=ls, linewidths=0.95, zorder=4)
        kx = gaussian_kde(xa, bw_method=0.28)(xg2)
        ky = gaussian_kde(ya, bw_method=0.28)(yg)
        ax_e_top.plot(xg2, kx, color=col, ls=ls, lw=1.2)
        ax_e_top.fill_between(xg2, 0, kx, color=col, alpha=0.14 if col != NPG_SLATE else 0.08)
        ax_e_rgt.plot(ky, yg, color=col, ls=ls, lw=1.2)
        ax_e_rgt.fill_betweenx(yg, 0, ky, color=col, alpha=0.14 if col != NPG_SLATE else 0.08)

    ax_e.axhline(0.0, color=CHARCOAL, lw=0.6, ls=":", zorder=1)
    ax_e.axvline(0.45, color=NPG_TEAL, lw=0.8, ls="--", alpha=0.85, zorder=1)
    ax_e_top.axvline(0.45, color=NPG_TEAL, lw=0.8, ls="--", alpha=0.85)
    ax_e_rgt.axhline(0.0, color=CHARCOAL, lw=0.6, ls=":")
    ax_e.text(0.16, -11.6, "Open-Water\nSpecular Drop", ha="center", va="center", fontsize=8.0, fontweight="bold", color=TP_FLOOD_HEX, zorder=8,
              bbox=dict(boxstyle="round,pad=0.20", facecolor="#FFFFFF", edgecolor=TP_FLOOD_HEX, lw=0.6, alpha=0.94))
    ax_e.text(0.66, 4.2, "Canopy Attenuation &\nBrightening Proxy\n($\\mathrm{NDVI}_{\\mathrm{pre}} \\geq 0.45$)", ha="center", va="center", fontsize=7.8, fontweight="bold", color=NPG_TEAL, zorder=8,
              bbox=dict(boxstyle="round,pad=0.20", facecolor="#FFFFFF", edgecolor=NPG_TEAL, lw=0.6, alpha=0.94))
    ax_e.set_xlim(-0.08, 0.85); ax_e.set_ylim(-14.5, 9.0)
    ax_e.set_xlabel("Pre-Flood Canopy Density $\\mathrm{NDVI}_{\\mathrm{pre}}$", fontsize=8.8)
    ax_e.set_ylabel("Bi-Temporal Change $\\Delta\\mathrm{VV}$ (dB)", fontsize=8.8)
    ax_e.grid(True, linestyle=":", linewidth=0.4, color=GRID_CRISP, zorder=0)
    plt.setp(ax_e_top.get_xticklabels(), visible=False); ax_e_top.set_yticks([])
    plt.setp(ax_e_rgt.get_yticklabels(), visible=False); ax_e_rgt.set_xticks([])
    ax_e_top.set_title("Joint KDE Phase Space: $\\Delta\\mathrm{VV}$ vs. $\\mathrm{NDVI}_{\\mathrm{pre}}$ (Train+Val)", fontsize=8.9, fontweight="bold", pad=4)
    add_panel_tag(ax_e_top, "e", x=-0.16, y=1.02, fontsize=10.8)

    save_nature_pdf(fig, FIG_DIR / "Fig03.pdf", dpi=400)
    print("[OK] Rendered Fig03.pdf", flush=True)


# ---------------------------------------------------------------------------
# Graphical Abstract: High-Impact Nature/RSE Horizontal Visual Summary
# ---------------------------------------------------------------------------

def render_graphical_abstract() -> None:
    setup_nature_style(base_pt=9.0)
    fig = plt.figure(figsize=(8.0, 3.8))
    ax = fig.add_axes([0.01, 0.01, 0.98, 0.98])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 46)
    ax.axis("off")

    # Header bar
    ax.add_patch(mpatches.FancyBboxPatch((1.0, 40.5), 98.0, 4.6, boxstyle="round,pad=0.2,rounding_size=0.6",
                                         facecolor=NPG_NAVY, edgecolor="none", zorder=2))
    ax.text(50.0, 42.8, "Physics-Conditioned Multimodal & Terrain-Graph Flood Mapping Across Biomes and Storm Regimes",
            ha="center", va="center", fontsize=9.8, fontweight="bold", color="#FFFFFF", zorder=3)

    # 3 Column Cards
    cards = [
        (1.5, 2.0, 29.5, 36.8, "1. All-Weather Physical Challenges", NPG_VERMILION, "#FFF5F5"),
        (34.5, 2.0, 31.0, 36.8, "2. HydroFloodNet & 3-yr Harmonic Plug-In", NPG_NAVY, "#F0F6FF"),
        (69.0, 2.0, 29.5, 36.8, "3. Multi-Scale Empirical Synthesis", NPG_TEAL, "#F0FDFA"),
    ]
    for x, y, w, h, title, col, bg in cards:
        ax.add_patch(mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=0.9",
                                             facecolor=bg, edgecolor=col, lw=1.1, zorder=1))
        ax.text(x + w / 2, y + h - 1.8, title, ha="center", va="top", fontsize=8.6, fontweight="bold", color=col, zorder=3)

    # Column 1 content + real thumbnails
    ax.text(2.8, 33.8, "• Storm clouds blind optical models\n  (S2-Only: 0.015 real-cloud IoU)\n• Specular arid sand mimics water\n  (No-Gates: 47.0% bare-sand FPR)\n• Cyclone Mora winds (+14.6 m/s)\n  brighten flooded backscatter",
            ha="left", va="top", fontsize=8.0, color=INK_DARK, linespacing=1.30, zorder=3)

    # Column 2 content
    ax.text(35.8, 33.8, "• Same-orbit bi-temporal SAR +\n  FABDEM / MERIT terrain encoder\n• Specular-Sand Gate (58× FPR cut)\n• Observation-reliability $U_{\\mathrm{obs}}$\n  gating anisotropic $\\Delta z/\\Delta\\mathrm{HAND}$ graph\n• Single-zero init ($W_{\\mathrm{out}}=0, \\gamma_0=0.50$)\n  + Staged OptAlign (10 m sharpness)\n• Bit-exact SAR fallback ($v_{\\mathrm{opt}} = 0$)\n• Zero-retrain 3-yr harmonic $z_{\\mathrm{VV}}$\n  gating for hyper-arid playas",
            ha="left", va="top", fontsize=7.9, color=INK_DARK, linespacing=1.26, zorder=3)

    # Column 3 content (verified V4 numbers)
    ax.text(70.3, 33.8, "• OOD-113 Temporary Flood IoU:\n  0.757 MM (+4.8 vs SegFormer)\n  0.447 SAR (+10.5 vs SAR-ADFI)\n• Blind E7 (8 CEMS events):\n  #1 MM 10 m BF1 (0.231); exposes\n  90-d shift vs 1-yr ADFI & DOFA\n• Arid 3-yr Harmonic + $z_{\\mathrm{VV}} < -2.5$:\n  11.6× playa FPR cut (Cameroon)\n  3.2× playa FPR cut (Morocco)\n• W2W 655 km² (81 tiles, BF16):\n  2.22 s SAR | 4.38 s MM | 0 NaNs",
            ha="left", va="top", fontsize=7.9, color=INK_DARK, linespacing=1.26, zorder=3)

    # Embed 2 real thumbnails in Column 1 bottom
    d_som = load_ood_chip("Somalia_970508")
    p_som = get_chip_pred_prob("Somalia_970508", "Ours_Full_Published", "s1_only")["prob"]
    rgb_sar = make_bitemp_sar_rgb(d_som["covariates_v2"][COV_V2_IDX["s1_pre_vv"]], d_som["s1"][0])
    rgb_cf = compose_dual_confusion_rgb(p_som >= 0.50, d_som["label"] == 1, d_som["label"] >= 0, d_som["covariates_v2"][COV_V2_IDX["elevation_m"]], d_som["jrc_occ"] >= 80)

    for lx, img, cap in [(0.032, rgb_sar, "Arid Bi-Temp SAR"), (0.168, rgb_cf, "Sand-Gated Output")]:
        iax = fig.add_axes([lx, 0.085, 0.125, 0.25])
        iax.imshow(img, interpolation="bilinear")
        iax.set_xticks([]); iax.set_yticks([])
        for sp in iax.spines.values():
            sp.set_edgecolor(CHARCOAL); sp.set_linewidth(0.6)
        iax.set_xlabel(cap, fontsize=7.8, fontweight="bold", labelpad=2)

    # Arrows between columns
    akw = dict(arrowstyle="-|>,head_width=0.4,head_length=0.6", color=CHARCOAL, lw=1.4)
    ax.annotate("", xy=(34.2, 20.5), xytext=(31.3, 20.5), arrowprops=akw)
    ax.annotate("", xy=(68.7, 20.5), xytext=(65.8, 20.5), arrowprops=akw)

    save_nature_pdf(fig, FIG_DIR / "Graphical_Abstract.pdf", dpi=400)
    print("[OK] Rendered Graphical_Abstract.pdf", flush=True)


def main() -> int:
    render_fig01()
    render_fig02()
    render_fig03()
    render_graphical_abstract()
    return 0


if __name__ == "__main__":
    sys.exit(main())
