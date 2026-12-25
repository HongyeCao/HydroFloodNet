#!/usr/bin/env python3
"""Stage V5-8 Flagship Visual-First Graphical Abstract (16:7.2 Landscape, >=75% Graphics, ZERO Text Bullet Boxes!)."""

from __future__ import annotations

import gc
import json
import sys
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Circle, FancyBboxPatch, Polygon

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from scripts.models_v2.dataset_v2 import COV_V2_IDX
from scripts.v5.models_v5 import build_v5_model
from scripts.v5.models_v5.hydro_flood_net_v5c import HydroFloodNetV5c
from scripts.v5.plotting_v5_q1.make_q1_figs_part1 import _build_viz_dag, get_freddy_3yr_timeseries
from scripts.v5.plotting_v5_q1.style_q1 import (
    CMAP_BLUE_SEQ,
    CMAP_MAGMA_BLUE,
    PAL,
    TABLES_DIR,
    apply_q1_style,
    make_confusion_rgba,
    make_s1_vv_rgb,
    make_s2_rgb,
    save_q1_pdf,
)
from scripts.v5.v5_06c_patch_m4c_and_eval import ALPHA_ARID_PHYS, ALPHA_STAT_PHYS, predict_m4c_tiled
from scripts.v5.v5_07_freeze_and_eval_core import predict_v5_tiled_scene
from scripts.v5.v5_09_eval_e9_and_unified_stats import load_v4_frozen_model, predict_v4_tiled_scene

apply_q1_style()
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
V5_MAN = json.loads((TABLES_DIR / "v5_frozen_models_manifest_pre_e9.json").read_text(encoding="utf-8"))
V4_MAN = json.loads((TABLES_DIR / "v4_3_frozen_models_manifest.json").read_text(encoding="utf-8"))


def _cube(ax, x, y, w, h, d, fc_f, fc_t, fc_s, ec="#334155", lbl=""):
    for pts, fc in [
        ([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], fc_f),
        ([[x, y + h], [x + w, y + h], [x + w + d, y + h + d * 0.6], [x + d, y + h + d * 0.6]], fc_t),
        ([[x + w, y], [x + w + d, y + d * 0.6], [x + w + d, y + h + d * 0.6], [x + w, y + h]], fc_s),
    ]:
        ax.add_patch(Polygon(pts, closed=True, facecolor=fc, edgecolor=ec, lw=0.65, zorder=5))
    if lbl:
        ax.text(x + w / 2, y + h / 2, lbl, ha="center", va="center", fontsize=6.4, fontweight="bold",
                color="white" if fc_f in (PAL["navy"], PAL["steel"], PAL["teal"]) else PAL["charcoal"], zorder=6)


def _arr(ax, p0, p1, col=PAL["navy"], lw=1.35):
    ax.annotate("", xy=p1, xytext=p0,
                arrowprops=dict(arrowstyle="-|>,head_length=0.42,head_width=0.26", color=col, lw=lw, shrinkA=0, shrinkB=0), zorder=8)


def _load_v5(mk):
    sb = V5_MAN["deep_models"][mk]["seeds"]["42"]
    ck = torch.load(WORKSPACE_ROOT / sb["checkpoint_path"], map_location=DEVICE, weights_only=False)
    m = HydroFloodNetV5c(alpha_arid_phys=ALPHA_ARID_PHYS, alpha_stat_phys=ALPHA_STAT_PHYS, pretrained=False).to(DEVICE) if mk == "M4c_HydroFloodNet_V5" else build_v5_model(mk, pretrained=False).to(DEVICE)
    m.load_state_dict(ck["model_state"]); m.eval()
    return m, sb


def make_visual_graphical_abstract() -> None:
    # 1. Load real visual assets across all 3 columns (100% genuine data!)
    ts_obs = get_freddy_3yr_timeseries().get("obs", [])

    # Spain chip for Col 1 2x2 input grid + Col 2 DAG mesh & 2D-rFFT
    with np.load(WORKSPACE_ROOT / "data/processed_v2/Spain_7370579.npz") as zv2, np.load(WORKSPACE_ROOT / "data/processed_v5/handlabeled/Spain_7370579.npz") as zv5:
        sp_s1_2 = zv2["s1"][:, 96:352, 96:352]
        sp_s1_rgb = make_s1_vv_rgb(sp_s1_2)
        sp_s2_rgb = make_s2_rgb(zv2["s2"][:, 96:352, 96:352], bright=3.0)
        sp_zvv = zv5["z_VV"][96:352, 96:352]
        sp_hand = zv2["covariates_v2"][COV_V2_IDX["hand_m"]][96:352, 96:352]
        sp_elev = zv2["covariates_v2"][COV_V2_IDX["elevation_m"]][96:352, 96:352]
        dag = _build_viz_dag(sp_s1_2, sp_elev, sp_hand, grid_n=10, w_edge=3.5, w_sar=2.0)
        fft2 = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(np.nan_to_num(sp_zvv, 0.0)))))

    # Col 3 Row 1: Portugal 100% Cloud-Blackout (DOFA vs HydroFloodNet)
    with np.load(WORKSPACE_ROOT / "data/external_e9/E9_Portugal_EMSR864.npz") as zv2, np.load(WORKSPACE_ROOT / "data/processed_v5/external_e9/E9_Portugal_EMSR864.npz") as zv5:
        pt_z2 = {k: zv2[k] for k in zv2.files}
        pt_z5 = {k: zv5[k] for k in ["z_VV", "z_VH", "delta_VV_harm", "beta0_VV", "A_VV", "sigma_tilde_VV", "n_obs_same", "S_arid_playa", "cold_start_flag"]}
    dofa, sdofa = load_v4_frozen_model("D4_RS_Foundation", 42, V4_MAN, DEVICE)
    pt_dofa = predict_v4_tiled_scene(dofa, pt_z2, DEVICE, False, sdofa["T_mm"]) >= 0.50
    del dofa; gc.collect(); torch.cuda.empty_cache()

    m4c, s4c = _load_v5("M4c_HydroFloodNet_V5")
    m3, s3 = _load_v5("M3_Harmonic_EdgeDAG_FFT")
    pt_4c = predict_m4c_tiled(m4c, pt_z2["s1_post"], pt_z2["s2_post"], pt_z2["s2_valid_mask"], pt_z2["s2_cloud_prob"], pt_z2["covariates_v2"], pt_z5, 0.0, DEVICE, False, s4c["T_mm"]) >= 0.50
    pt_jrc = pt_z2["jrc_occ"] >= 80; pt_val = (pt_z2["emsr_label"] >= 0) & (~pt_jrc); pt_gt = pt_z2["emsr_label"] == 1
    pt_el = pt_z2["covariates_v2"][COV_V2_IDX["elevation_m"]]
    pt_before = make_confusion_rgba(pt_dofa & (~pt_jrc), pt_gt, pt_val, pt_jrc.astype(np.uint8), pt_el)[::2, ::2]
    pt_after = make_confusion_rgba(pt_4c & (~pt_jrc), pt_gt, pt_val, pt_jrc.astype(np.uint8), pt_el)[::2, ::2]

    # Col 3 Row 2: Sahara Lake Iriqui Playa (Unanchored M3 vs NESZ Prior M4c)
    with np.load(WORKSPACE_ROOT / "data/processed_v2/wall_to_wall/W2W_Arid_Morocco_2024.npz") as zv2, np.load(WORKSPACE_ROOT / "data/processed_v5/wall_to_wall/W2W_Arid_Morocco_2024.npz") as zv5:
        ma_z2 = {k: zv2[k] for k in ["s1_post", "s2_post", "s2_valid_mask", "s2_cloud_prob", "covariates_v2", "s2_ref_water", "jrc_perm_water"]}
        ma_z5 = {k: zv5[k] for k in ["z_VV", "z_VH", "delta_VV_harm", "beta0_VV", "A_VV", "sigma_tilde_VV", "n_obs_same", "S_arid_playa", "cold_start_flag"]}
    ma_m3 = predict_v5_tiled_scene(m3, "harmonic10", ma_z2["s1_post"], ma_z2["s2_post"], ma_z2["s2_valid_mask"], ma_z2["s2_cloud_prob"], ma_z2["covariates_v2"], ma_z5, 0.0, DEVICE, True, s3["T_s1"]) >= 0.50
    ma_4c = predict_m4c_tiled(m4c, ma_z2["s1_post"], ma_z2["s2_post"], ma_z2["s2_valid_mask"], ma_z2["s2_cloud_prob"], ma_z2["covariates_v2"], ma_z5, 0.0, DEVICE, True, s4c["T_s1"]) >= 0.50
    ma_gt = ma_z2["s2_ref_water"] == 1; ma_val = np.ones_like(ma_gt, dtype=bool)
    ma_el = ma_z2["covariates_v2"][COV_V2_IDX["elevation_m"]]; ma_jrc = (ma_z2["jrc_perm_water"] > 0).astype(np.uint8)
    ma_before = make_confusion_rgba(ma_m3, ma_gt, ma_val, ma_jrc, ma_el)[::5, ::5]
    ma_after = make_confusion_rgba(ma_4c, ma_gt, ma_val, ma_jrc, ma_el)[::5, ::5]

    # Col 3 Row 3: Thessaly +3 d Receded Optical Flood (Lag-Blind M3 vs Asymmetric g_async M4c)
    with np.load(WORKSPACE_ROOT / "data/processed_v2/wall_to_wall/W2W_Crop_Thessaly_EMSR692.npz") as zv2, np.load(WORKSPACE_ROOT / "data/processed_v5/wall_to_wall/W2W_Crop_Thessaly_EMSR692.npz") as zv5:
        r0, r1, c0, c1 = 861, 1373, 1593, 2105
        pr0, pr1, pc0, pc1 = r0 - 128, r1 + 128, c0 - 128, c1 + 128
        th_z5 = {k: (zv5[k][pr0:pr1, pc0:pc1] if zv5[k].ndim == 2 else zv5[k]) for k in ["z_VV", "z_VH", "delta_VV_harm", "beta0_VV", "A_VV", "sigma_tilde_VV", "n_obs_same", "S_arid_playa", "cold_start_flag"]}
        p_m3 = predict_v5_tiled_scene(m3, "harmonic10", zv2["s1_post"][:, pr0:pr1, pc0:pc1], zv2["s2_post"][:, pr0:pr1, pc0:pc1],
                                      zv2["s2_valid_mask"][pr0:pr1, pc0:pc1], zv2["s2_cloud_prob"][pr0:pr1, pc0:pc1],
                                      zv2["covariates_v2"][:, pr0:pr1, pc0:pc1], th_z5, 3.0, DEVICE, False, s3["T_mm"])[128:640, 128:640] >= 0.50
        p_4c = predict_m4c_tiled(m4c, zv2["s1_post"][:, pr0:pr1, pc0:pc1], zv2["s2_post"][:, pr0:pr1, pc0:pc1],
                                 zv2["s2_valid_mask"][pr0:pr1, pc0:pc1], zv2["s2_cloud_prob"][pr0:pr1, pc0:pc1],
                                 zv2["covariates_v2"][:, pr0:pr1, pc0:pc1], th_z5, 3.0, DEVICE, False, s4c["T_mm"])[128:640, 128:640] >= 0.50
        th_jrc = zv2["jrc_perm_water"][r0:r1, c0:c1] > 0; th_gt = zv2["emsr_flood_mask"][r0:r1, c0:c1] == 1
        th_el = zv2["covariates_v2"][COV_V2_IDX["elevation_m"]][r0:r1, c0:c1]
    th_before = make_confusion_rgba(p_m3 & (~th_jrc), th_gt, ~th_jrc, th_jrc.astype(np.uint8), th_el)[::2, ::2]
    th_after = make_confusion_rgba(p_4c & (~th_jrc), th_gt, ~th_jrc, th_jrc.astype(np.uint8), th_el)[::2, ::2]
    recov = (p_4c & (~p_m3) & th_gt & (~th_jrc))[::2, ::2]
    th_after[recov] = np.array([0.0, 0.71, 0.85], dtype=np.float32)

    del m4c, m3; gc.collect(); torch.cuda.empty_cache()

    # ================= BUILD 16:7.2 LANDSCAPE STORYBOARD (>=75% GRAPHICS!) =================
    fig = plt.figure(figsize=(16.0, 7.2))
    ax = fig.add_axes([0.005, 0.005, 0.990, 0.990])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    # Compact Header Strip (clean navy accent rule, NOT oversized banner)
    ax.add_patch(FancyBboxPatch((0.008, 0.918), 0.984, 0.072, boxstyle="round,pad=0.003,rounding_size=0.010", facecolor=PAL["navy"], edgecolor=PAL["navy"], zorder=2))
    ax.text(0.50, 0.964, "HydroFloodNet: Physics-Guided Sentinel-1/2 Fusion for Cross-Disaster Flood Mapping",
            ha="center", va="center", fontsize=12.4, fontweight="bold", color="white", zorder=3)
    ax.text(0.50, 0.933, "Harmonic Radar Invariants, Cycle-Free Terrain Graphs, Cloud-Blackout Safety & Asymmetric Lag Gating  |  29-Country Pre-Frozen Audit",
            ha="center", va="center", fontsize=8.4, color="#DCE8F5", zorder=3)

    # 3 Soft Pastel Visual Columns
    cols = [
        (0.008, 0.088, 0.294, 0.816, "1. Multi-Year Harmonic Physics & 10-Ch Invariants", "#F4F7FA", "#94A9C2", PAL["navy"]),
        (0.314, 0.088, 0.366, 0.816, "2. HydroFloodNet Core Architecture (19.63M Params)", "#F2F7F6", "#88B0AA", PAL["teal"]),
        (0.692, 0.088, 0.300, 0.816, "3. Pre-Frozen Blind Spatial Proof (29 Countries)", "#FAF6F3", "#C9A38E", PAL["terra"]),
    ]
    for x, y, w, h, ttl, fc, ec, tc in cols:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.003,rounding_size=0.012", facecolor=fc, edgecolor=ec, lw=1.15, zorder=1))
        ax.plot([x + 0.008, x + w - 0.008], [y + h - 0.044, y + h - 0.044], color=ec, lw=0.85, zorder=2)
        ax.text(x + w / 2, y + h - 0.022, ttl, ha="center", va="center", fontsize=9.4, fontweight="bold", color=tc, zorder=3)

    # ---------------- COL 1: Real 3-yr Freddy Curve + 2x2 Framed Multi-Sensor Input Grid ----------------
    ax_ts = fig.add_axes([0.036, 0.625, 0.252, 0.215])
    if len(ts_obs) >= 20:
        td = np.array([o["t_ms"] / 86400000.0 for o in ts_obs]); tr = td - td[-1]
        vv = np.array([o["vv"] for o in ts_obs]); m = tr <= -10
        th, vh = tr[m], vv[m]; om = 2 * np.pi / 365.25
        X = np.column_stack([np.ones_like(th), np.cos(om * th), np.sin(om * th)])
        b = np.linalg.solve(X.T @ X + np.diag([0, 1.0, 1.0]), X.T @ vh)
        tg = np.linspace(th.min(), 0, 180); mg = b[0] + b[1] * np.cos(om * tg) + b[2] * np.sin(om * tg)
        ax_ts.axvspan(-100, -10, color=PAL["terra"], alpha=0.18, label="90-d window (biased)")
        ax_ts.fill_between(tg, mg - 2.0, mg + 2.0, color=PAL["cerulean"], alpha=0.20)
        ax_ts.plot(tg, mg, color=PAL["navy"], lw=1.7, label=r"2-pass $\hat{\mu}_{\mathrm{VV}}(t)\pm 2\tilde{\sigma}$")
        ax_ts.scatter(th, vh, s=9, color=PAL["steel"], alpha=0.72)
        ax_ts.scatter([0], [vv[-1]], s=36, marker="D", color=PAL["cyan_hi"], edgecolor=PAL["navy"], lw=0.8, zorder=6)
    ax_ts.set_ylabel(r"$\gamma^0_{\mathrm{VV}}$ (dB)", fontsize=7.2, labelpad=1)
    ax_ts.set_xlabel("Days before event (Mozambique Freddy)", fontsize=6.9, labelpad=1)
    ax_ts.tick_params(labelsize=6.4)
    ax_ts.legend(frameon=True, facecolor="white", edgecolor=PAL["ice_edge"], fontsize=6.0, loc="lower left")
    ax_ts.set_title("Outlier-Resistant 3-Yr Same-Orbit Baseline", fontsize=7.8, fontweight="bold", color=PAL["navy"], pad=3)
    ax_ts.grid(True, alpha=0.4)

    # 2x2 Framed Multi-Sensor Input Grid (bottom of Col 1)
    in_cards = [
        (0.024, 0.345, sp_s1_rgb[::2, ::2], None, r"Post-Event $\gamma^0_{\mathrm{VV}}$"),
        (0.162, 0.345, np.clip(sp_zvv[::2, ::2], -4, 2), "RdBu_r", r"3-Yr Anomaly $z_{\mathrm{VV}}$"),
        (0.024, 0.148, sp_s2_rgb[::2, ::2], None, r"Clouded/Lagged S2 ($v_{\mathrm{opt}}$)"),
        (0.162, 0.148, np.log1p(np.clip(sp_hand[::2, ::2], 0, 50)), CMAP_BLUE_SEQ, r"30 m FABDEM $\mathrm{HAND}$"),
    ]
    for ix, iy, img, cm, lbl in in_cards:
        ai = fig.add_axes([ix, iy, 0.125, 0.172])
        if cm: ai.imshow(img, cmap=cm)
        else: ai.imshow(img)
        ai.set_xticks([]); ai.set_yticks([])
        ai.set_title(lbl, fontsize=7.0, fontweight="bold", color=PAL["navy"], pad=2)
        for sp in ai.spines.values(): sp.set_visible(True); sp.set_edgecolor(PAL["steel"]); sp.set_linewidth(0.8)

    ax.add_patch(FancyBboxPatch((0.020, 0.098), 0.270, 0.036, boxstyle="round,pad=0.002,rounding_size=0.007", facecolor="white", edgecolor=PAL["navy"], lw=0.85, zorder=3))
    ax.text(0.155, 0.116, "10 Dimensionless Invariants (No WorldCover / No Raw z)", ha="center", va="center", fontsize=7.3, fontweight="bold", color=PAL["navy"], zorder=4)

    # ---------------- COL 2: 100% Graphical Engine Schematic (3 Visual Rows!) ----------------
    # Row 2A (top): Modality-Isolated Dual 3D Pyramids + v_opt=0 Short-Circuit Switch!
    ax.add_patch(FancyBboxPatch((0.326, 0.625), 0.342, 0.222, boxstyle="round,pad=0.003,rounding_size=0.009", facecolor="white", edgecolor=PAL["teal"], lw=0.95, zorder=2))
    ax.text(0.497, 0.830, r"Modality-Isolated Dual $\mathrm{LayerNorm2d}$ Pyramids (Zero BN)", ha="center", va="center", fontsize=8.0, fontweight="bold", color=PAL["navy"], zorder=4)
    # SAR 3D blocks (top row inside box)
    ax.text(0.352, 0.770, "SAR\n10-ch", ha="center", va="center", fontsize=7.0, fontweight="bold", color=PAL["navy"], zorder=5)
    _cube(ax, 0.380, 0.735, 0.026, 0.072, 0.009, PAL["sky"], "#CBE3F2", PAL["cerulean"], lbl="1/4")
    _cube(ax, 0.425, 0.745, 0.028, 0.056, 0.011, PAL["cerulean"], PAL["sky"], PAL["steel"], lbl="1/8")
    _cube(ax, 0.474, 0.755, 0.030, 0.040, 0.012, PAL["navy"], PAL["steel"], "#0F2442", lbl="1/16")
    _arr(ax, (0.415, 0.770), (0.424, 0.770), PAL["navy"], 1.0)
    _arr(ax, (0.464, 0.770), (0.473, 0.770), PAL["navy"], 1.0)
    # Optical 3D blocks (bottom row inside box)
    ax.text(0.352, 0.672, "Opt S2\n13-ch", ha="center", va="center", fontsize=7.0, fontweight="bold", color=PAL["teal"], zorder=5)
    _cube(ax, 0.380, 0.642, 0.026, 0.064, 0.009, "#B3DFDA", "#D8F0ED", "#5EA8A1", ec=PAL["teal"], lbl="1/4")
    _cube(ax, 0.425, 0.650, 0.028, 0.050, 0.011, "#5EA8A1", "#B3DFDA", PAL["teal"], ec=PAL["teal"], lbl="1/8")
    _cube(ax, 0.474, 0.658, 0.030, 0.036, 0.012, PAL["teal"], "#5EA8A1", "#164440", ec=PAL["teal"], lbl="1/16")
    _arr(ax, (0.415, 0.672), (0.424, 0.672), PAL["teal"], 1.0)
    _arr(ax, (0.464, 0.672), (0.473, 0.672), PAL["teal"], 1.0)
    # Explicit Cloud-Blackout Short-Circuit Switch graphic on right side of Row 2A!
    ax.add_patch(FancyBboxPatch((0.528, 0.644), 0.130, 0.165, boxstyle="round,pad=0.003,rounding_size=0.008", facecolor="#EDF6F5", edgecolor=PAL["teal"], lw=0.9, zorder=3))
    ax.text(0.593, 0.784, "Cloud-Blackout Switch", ha="center", va="center", fontsize=7.2, fontweight="bold", color=PAL["teal"], zorder=4)
    # Draw crisp electrical switch symbol (open when v_opt=0!)
    ax.plot([0.544, 0.572], [0.730, 0.730], color=PAL["teal"], lw=1.6, zorder=5)
    ax.plot([0.572, 0.610], [0.730, 0.752], color=PAL["terra"], lw=1.8, zorder=5)  # open switch arm
    ax.plot([0.614, 0.642], [0.730, 0.730], color=PAL["teal"], lw=1.6, zorder=5)
    ax.scatter([0.572, 0.614], [0.730, 0.730], s=18, color=PAL["navy"], zorder=6)
    ax.text(0.593, 0.684, r"$v_{\mathrm{opt}}\!=\!0 \Rightarrow \max|\Delta\ell|\!=\!0.0$" + "\nBit-exact SAR fallback",
            ha="center", va="center", fontsize=6.8, fontweight="bold", color=PAL["navy"], zorder=5)
    _arr(ax, (0.515, 0.770), (0.527, 0.750), PAL["navy"], 1.1)
    _arr(ax, (0.515, 0.672), (0.527, 0.700), PAL["teal"], 1.1)

    # Row 2B (middle pair): Left = Real 10m Edge-Adherent 0%-Cycle DAG mesh | Right = Real 2D-rFFT Spectrum
    ax_dag = fig.add_axes([0.332, 0.365, 0.158, 0.228])
    seg = dag["seg_id"]
    bnd = (np.abs(np.diff(seg, axis=0, prepend=seg[:1, :])) > 0) | (np.abs(np.diff(seg, axis=1, prepend=seg[:, :1])) > 0)
    vis = sp_s1_rgb.copy(); vis[bnd] = np.array([0.99, 0.88, 0.28])
    ax_dag.imshow(vis[::2, ::2])
    cy_d, cx_d = dag["node_cy"] / 2.0, dag["node_cx"] / 2.0
    for u, v in zip(dag["edge_src"][::3], dag["edge_dst"][::3]):
        ax_dag.annotate("", xy=(cx_d[v], cy_d[v]), xytext=(cx_d[u], cy_d[u]),
                        arrowprops=dict(arrowstyle="->,head_length=0.22,head_width=0.14", color=PAL["cyan_hi"], lw=0.9))
    ax_dag.set_xticks([]); ax_dag.set_yticks([])
    ax_dag.set_title(r"0.00%-Cycle DAG ($z_u\!>\!z_v$)", fontsize=7.6, fontweight="bold", color=PAL["navy"], pad=3)
    for sp in ax_dag.spines.values(): sp.set_visible(True); sp.set_edgecolor(PAL["navy"]); sp.set_linewidth(0.95)

    ax_fft = fig.add_axes([0.506, 0.365, 0.158, 0.228])
    ax_fft.imshow(fft2[78:178, 78:178], cmap=CMAP_MAGMA_BLUE)
    ax_fft.set_xticks([]); ax_fft.set_yticks([])
    ax_fft.set_title(r"2D-rFFT Shoreline Filter", fontsize=7.6, fontweight="bold", color=PAL["steel"], pad=3)
    for sp in ax_fft.spines.values(): sp.set_visible(True); sp.set_edgecolor(PAL["cerulean"]); sp.set_linewidth(0.95)

    # Row 2C (bottom pair): Left = -22 dB NESZ & Two-Sided Stationary Prior Curve | Right = Asymmetric g_async Phase Heatmap
    ax_pr = fig.add_axes([0.338, 0.125, 0.150, 0.195])
    zx = np.linspace(-3.5, 3.5, 160)
    bs = (1 / (1 + np.exp(-(zx + 1.25) / 0.28))) * (1 / (1 + np.exp(-(1.65 - zx) / 0.35)))
    ax_pr.fill_between(zx, 0, bs, color=PAL["terra"], alpha=0.26)
    ax_pr.plot(zx, bs, color=PAL["terra"], lw=1.7)
    ax_pr.set_xlim(-3.5, 3.5); ax_pr.set_ylim(0, 1.18); ax_pr.set_xticks([-2.5, 0, 2.5]); ax_pr.set_yticks([])
    ax_pr.tick_params(labelsize=6.2, pad=1)
    ax_pr.text(-3.2, 0.72, "Flood\nOK", fontsize=6.0, fontweight="bold", color=PAL["navy"])
    ax_pr.text(0.0, 0.42, "Suppressed\nDry/NESZ", ha="center", fontsize=5.9, fontweight="bold", color=PAL["terra"])
    ax_pr.text(1.9, 0.72, "Wind\nOK", fontsize=6.0, fontweight="bold", color=PAL["teal"])
    ax_pr.set_xlabel(r"$3\times 3\;\bar{z}_{\mathrm{VV}}$", fontsize=6.6, labelpad=1)
    ax_pr.set_title("NESZ & Stationary Priors", fontsize=7.5, fontweight="bold", color=PAL["terra"], pad=3)

    ax_ga = fig.add_axes([0.514, 0.125, 0.150, 0.195])
    dtg = np.linspace(0, 4, 50); dfg = np.linspace(-1, 1, 50); DT, DF = np.meshgrid(dtg, dfg)
    gm = np.clip(1.0 - (1 - np.exp(-DT / 1.4)) * (0.9 * np.clip(DF, 0, 1)), 0.1, 1.0); gm[:, 0] = 1.0
    ax_ga.contourf(DT, DF, gm, levels=12, cmap=CMAP_BLUE_SEQ)
    ax_ga.axhline(0, color="white", ls="--", lw=0.7)
    ax_ga.text(2.4, 0.55, r"$c_{\mathrm{rec}}$", color="white", fontsize=7.2, fontweight="bold", ha="center")
    ax_ga.text(2.4, -0.55, r"$c_{\mathrm{adv}}$", color="white", fontsize=7.2, fontweight="bold", ha="center")
    ax_ga.set_xticks([0, 2, 4]); ax_ga.set_yticks([-1, 0, 1]); ax_ga.tick_params(labelsize=6.1, pad=1)
    ax_ga.set_xlabel(r"Lag $|\Delta t|$ (d)", fontsize=6.5, labelpad=1)
    ax_ga.set_ylabel(r"$\Delta p$", fontsize=6.5, labelpad=0.5)
    ax_ga.set_title(r"Asymmetric Lag Gate $g_{\mathrm{async}}$", fontsize=7.5, fontweight="bold", color=PAL["navy"], pad=3)

    # ---------------- COL 3: 3-Row Before-vs-After Real Spatial Proof Matrix ----------------
    proof_rows = [
        (0.618, "100% Cloud Blackout (Portugal ICEYE 6 m)", pt_before, "DOFA: 7.62% Up. FP", pt_after, "Ours: 0.025% (>200x)"),
        (0.365, "Hyper-Arid Sahara Playa (Lake Iriqui)", ma_before, "Unanchored: 94.4% FPR", ma_after, "NESZ Prior: 20.6% FPR"),
        (0.112, "+3 d Receded Optical Flood (Thessaly)", th_before, "Lag-Blind: 0.540 IoU", th_after, "g_async: 0.652 (+11.1)"),
    ]
    for ry, rtitle, img_b, tag_b, img_a, tag_a in proof_rows:
        ax.text(0.842, ry + 0.214, rtitle, ha="center", va="center", fontsize=7.6, fontweight="bold", color=PAL["navy"], zorder=5)
        ab = fig.add_axes([0.706, ry, 0.122, 0.200])
        ab.imshow(img_b); ab.set_xticks([]); ab.set_yticks([])
        ab.text(0.5, 0.04, tag_b, transform=ab.transAxes, ha="center", va="bottom", fontsize=6.0, fontweight="bold", color=PAL["terra"],
                bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor=PAL["terra"], lw=0.6, alpha=0.92))
        for sp in ab.spines.values(): sp.set_visible(True); sp.set_edgecolor(PAL["terra"]); sp.set_linewidth(0.9)

        aa = fig.add_axes([0.858, ry, 0.122, 0.200])
        aa.imshow(img_a); aa.set_xticks([]); aa.set_yticks([])
        aa.text(0.5, 0.04, tag_a, transform=aa.transAxes, ha="center", va="bottom", fontsize=6.0, fontweight="bold", color=PAL["navy"],
                bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor=PAL["navy"], lw=0.6, alpha=0.92))
        for sp in aa.spines.values(): sp.set_visible(True); sp.set_edgecolor(PAL["navy"]); sp.set_linewidth(1.1)

        # Clean horizontal arrow between Before -> After maps!
        _arr(ax, (0.831, ry + 0.100), (0.855, ry + 0.100), PAL["navy"], 1.5)

    # Inter-column arrows
    _arr(ax, (0.303, 0.50), (0.313, 0.50), PAL["navy"], 2.0)
    _arr(ax, (0.681, 0.50), (0.691, 0.50), PAL["navy"], 2.0)

    # Bottom Compact Visual Metric Strip (4 crisp metric pills!)
    ax.add_patch(FancyBboxPatch((0.008, 0.012), 0.984, 0.060, boxstyle="round,pad=0.003,rounding_size=0.009", facecolor="#EEF4FA", edgecolor=PAL["navy"], lw=1.0, zorder=2))
    metrics_bar = [
        (0.135, "#1 Across 14 Blind Disasters", "0.5046 SAR / 0.4933 MM IoU", PAL["navy"]),
        (0.385, "6x Leaner Than DOFA (117M)", "19.63M Inference Parameters", PAL["steel"]),
        (0.635, "Silent Dry-Season Operation", "2.08% Blind Dry FPR (22-Scene Audit)", PAL["teal"]),
        (0.875, "Wall-to-Wall 10 m Runtime", "2.36 s / 655 km2 (1.35 GB VRAM)", PAL["terra"]),
    ]
    for mx, mt, mv, mc in metrics_bar:
        ax.text(mx, 0.052, mt, ha="center", va="center", fontsize=8.0, fontweight="bold", color=mc, zorder=4)
        ax.text(mx, 0.026, mv, ha="center", va="center", fontsize=7.4, color=PAL["charcoal"], zorder=4)
    for vx in [0.260, 0.510, 0.760]:
        ax.plot([vx, vx], [0.020, 0.064], color="#94A9C2", lw=0.9, zorder=3)

    save_q1_pdf(fig, "Graphical_Abstract.pdf")
    print("[FIG-V5-8] Saved Flagship Visual-First Graphical_Abstract.pdf!", flush=True)


if __name__ == "__main__":
    make_visual_graphical_abstract()
