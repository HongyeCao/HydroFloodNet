#!/usr/bin/env python3
"""Part 2 of Stage V5-7 Q1 Publication-Grade Zero-Bar-Chart Figures:
- Fig05.pdf: OOD-113 Ablation Raincloud-Forest, Multimodal Dumbbell, Calibration & Zero-Collision Dark-FPR/ECE Trajectory
- Fig06.pdf: OOD-113 6-Column Multi-Biome Qualitative Matrix (adds Sentinel-2 RGB/SWIR reference + VV dB colorbar!)
- Fig07.pdf: Zero-Drift 14-Disaster Cleveland Dumbbell (exact 0.4889 ConvNeXt!) + Empirical 3-Regime Real-Disaster Cloud-Shock Progression
"""

from __future__ import annotations

import gc
import json
import sys
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.patches import Rectangle
from scipy.ndimage import uniform_filter

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from scripts.models_v2.dataset_v2 import COV_V2_IDX
from scripts.v5.models_v5 import build_v5_model
from scripts.v5.models_v5.hydro_flood_net_v5c import HydroFloodNetV5c
from scripts.v5.plotting_v5_q1.style_q1 import (
    PAL,
    TABLES_DIR,
    add_coord_tag,
    add_scalebar,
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


def _load_v5_s42(mname: str):
    sblk = V5_MAN["deep_models"][mname]["seeds"]["42"]
    ck = torch.load(WORKSPACE_ROOT / sblk["checkpoint_path"], map_location=DEVICE, weights_only=False)
    if mname == "M4c_HydroFloodNet_V5":
        m = HydroFloodNetV5c(alpha_arid_phys=ALPHA_ARID_PHYS, alpha_stat_phys=ALPHA_STAT_PHYS, pretrained=False).to(DEVICE)
    else:
        m = build_v5_model(mname, pretrained=False).to(DEVICE)
    m.load_state_dict(ck["model_state"])
    m.eval()
    return m, sblk


# ===========================================================================
# FIG 05: OOD-113 Ablation + Zero-Collision Leader-Line Dark-FPR vs ECE Trajectory
# ===========================================================================
def make_fig05_ood113_ablation_and_calib() -> None:
    df_4b = pd.read_csv(TABLES_DIR / "v5_06b_m4b_ood113_per_chip.csv")
    df_4c = pd.read_csv(TABLES_DIR / "v5_06c_m4c_ood113_per_chip.csv")
    df_pc = pd.read_csv(TABLES_DIR / "v5_07_ood113_per_chip.csv")
    df_all_pc = pd.concat([df_pc, df_4b, df_4c], ignore_index=True)

    def _pooled(mkey, mode):
        g = df_all_pc[(df_all_pc["model"] == mkey) & (df_all_pc["mode"] == mode)]
        seed_ious, seed_bf10, seed_ece, seed_dfpr = [], [], [], []
        for s, gs in g.groupby("seed"):
            tp, fp, fn = gs["tmp_tp"].sum(), gs["tmp_fp"].sum(), gs["tmp_fn"].sum()
            seed_ious.append(tp / max(tp + fp + fn, 1))
            prec = gs["b10_bp_hit"].sum() / max(gs["b10_bp_tot"].sum(), 1)
            rec = gs["b10_bg_hit"].sum() / max(gs["b10_bg_tot"].sum(), 1)
            seed_bf10.append(2 * prec * rec / (prec + rec + 1e-9))
            seed_ece.append(gs["ece_tmp"].mean())
            seed_dfpr.append(gs["dark_fp"].sum() / max(gs["dark_tot"].sum(), 1))
        return float(np.mean(seed_ious)), float(np.std(seed_ious)), float(np.mean(seed_bf10)), float(np.mean(seed_ece)), 100.0 * float(np.mean(seed_dfpr))

    ladder = [
        ("M0_Causal90d_LeanBase", "90-d Median Base", PAL["slate"]),
        ("M1_Harmonic10ch_Base", "+ 3-yr Ridge-Harmonic", PAL["cerulean"]),
        ("M2b_PureDEM_Supernode", "+ Pure-DEM Supernodes", PAL["ochre"]),
        ("M2_Harmonic_EdgeDAG", "+ Edge-Adherent DAG", PAL["steel"]),
        ("M3_Harmonic_EdgeDAG_FFT", "+ 2D-rFFT Decoder", PAL["steel"]),
        ("M4b_HydroFloodNet_V5", "w/o NESZ & Stat. Priors", PAL["navy"]),
        ("M4c_HydroFloodNet_V5", "HydroFloodNet (Full)", PAL["navy"]),
        ("ConvNeXt_UPerNet_V5_10ch", "ConvNeXt-UPerNet (10-ch)", PAL["plum"]),
        ("SegFormer_B2_V5_10ch", "SegFormer-B2 (10-ch)", PAL["terra"]),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.0))
    plt.subplots_adjust(hspace=0.33, wspace=0.34)

    # (a) SAR-Only Raincloud / Per-Chip Jitter + Pooled Mean +/- SD
    ax = axes[0, 0]
    y_pos = np.arange(len(ladder))[::-1]
    rng = np.random.default_rng(42)
    for yi, (mk, lbl, col) in zip(y_pos, ladder):
        g = df_all_pc[(df_all_pc["model"] == mk) & (df_all_pc["mode"] == "s1_only") & (df_all_pc["seed"] == 42)]
        chip_iou = (g["tmp_tp"] / np.maximum(g["tmp_tp"] + g["tmp_fp"] + g["tmp_fn"], 1)).values
        chip_iou = chip_iou[(g["tmp_tp"] + g["tmp_fn"]).values > 50]
        ax.scatter(chip_iou, yi + rng.uniform(-0.18, 0.18, size=len(chip_iou)), s=6.5, color=col, alpha=0.22, edgecolors="none", zorder=2)
        mu, sd, bf, ece, dfpr = _pooled(mk, "s1_only")
        ax.errorbar(mu, yi, xerr=max(sd, 0.002), fmt="D" if "Full" in lbl else "o", color=col,
                    markersize=6.2 if "Full" in lbl else 5.0, elinewidth=1.6, capsize=3, zorder=5)
        ax.text(mu + max(sd, 0.002) + 0.015, yi + 0.18, f"{mu:.4f}", fontsize=6.4, fontweight="bold" if "Full" in lbl else "normal", color=col, va="center")
    ax.axhline(1.5, color="#94A3B8", ls="--", lw=0.8)
    ax.set_yticks(y_pos); ax.set_yticklabels([l for _, l, _ in ladder], fontsize=7.2)
    ax.set_xlim(0.0, 0.92); ax.set_xlabel("SAR-Only Temporary-Flood IoU (Per-Chip Dots & Pooled Mean)")
    ax.set_title("(a) OOD-113 SAR-Only Ablation Progression", loc="left", color=PAL["navy"])
    ax.grid(axis="x", alpha=0.45)

    # (b) Multimodal Connected Dumbbell
    ax = axes[0, 1]
    for yi, (mk, lbl, col) in zip(y_pos, ladder):
        mu, sd, bf, ece, dfpr = _pooled(mk, "s1_s2_cloud_filtered")
        ax.plot([bf, mu], [yi, yi], color=col, lw=1.8, alpha=0.75, zorder=3)
        ax.scatter([bf], [yi], s=36, marker="s", color="white", edgecolors=col, lw=1.4, zorder=4)
        ax.scatter([mu], [yi], s=48 if "Full" in lbl else 38, marker="D" if "Full" in lbl else "o", color=col, edgecolors="white", lw=0.6, zorder=5)
        ax.text(mu + 0.008, yi, f"{mu:.4f}", fontsize=6.4, fontweight="bold" if "Full" in lbl else "normal", color=col, va="center")
        ax.text(bf - 0.008, yi, f"{bf:.3f}", fontsize=6.1, color="#475569", va="center", ha="right")
    ax.axhline(1.5, color="#94A3B8", ls="--", lw=0.8)
    ax.set_yticks(y_pos); ax.set_yticklabels([l for _, l, _ in ladder], fontsize=7.2)
    ax.set_xlim(0.42, 0.84); ax.set_xlabel("Multimodal Score (Square = 10 m BF1, Circle/Diamond = Temp IoU)")
    ax.set_title("(b) OOD-113 Multimodal IoU & 10 m Boundary F1 Dumbbell", loc="left", color=PAL["navy"])
    h_leg = [
        plt.Line2D([0], [0], marker="s", color="w", markerfacecolor="white", markeredgecolor=PAL["navy"], markersize=6, label="10 m Boundary F1"),
        plt.Line2D([0], [0], marker="D", color="w", markerfacecolor=PAL["navy"], markersize=6, label="Pooled Temp. Flood IoU"),
    ]
    ax.legend(handles=h_leg, frameon=True, facecolor="white", edgecolor=PAL["ice_edge"], loc="upper left", fontsize=6.5)
    ax.grid(axis="x", alpha=0.45)

    # (c) Reliability Calibration Curves
    ax = axes[1, 0]
    ood_chips = sorted(df_pc["chip_id"].unique())[::3]
    bins = np.linspace(0.0, 1.0, 11); bc = 0.5 * (bins[:-1] + bins[1:])
    ax.plot([0, 1], [0, 1], color="#94A3B8", lw=1.1, ls="--", label="Perfect calibration ($y=x$)")
    for mk, mode, fs1, tkey, lbl, col, ls, mkr in [
        ("M4c_HydroFloodNet_V5", "MM", False, "T_mm", "HydroFloodNet MM (Val-58 Cal., ECE=0.0129)", PAL["navy"], "-", "o"),
        ("M4c_HydroFloodNet_V5", "SAR", True, "T_s1", "HydroFloodNet SAR (Val-58 Cal., ECE=0.0432)", PAL["cerulean"], "-", "s"),
        ("M4c_HydroFloodNet_V5", "SAR_uncal", True, None, "HydroFloodNet SAR (Uncalibrated, T=1.0)", PAL["ochre"], ":", "^"),
        ("SegFormer_B2_V5_10ch", "SAR", True, "T_s1", "SegFormer-B2 SAR (ECE=0.0551)", PAL["terra"], "--", "v"),
    ]:
        mod, sblk = _load_v5_s42(mk)
        temp = float(sblk[tkey]) if tkey else 1.0
        b_conf = np.zeros(len(bc)); b_acc = np.zeros(len(bc)); b_cnt = np.zeros(len(bc))
        for cid in ood_chips:
            with np.load(WORKSPACE_ROOT / "data/processed_v2" / f"{cid}.npz") as zv2, np.load(WORKSPACE_ROOT / "data/processed_v5/handlabeled" / f"{cid}.npz") as zv5:
                jrc = zv2["jrc_perm_water"] > 0; val = (zv2["label"] >= 0) & (~jrc); gt = zv2["label"] == 1
                z5 = {k: zv5[k] for k in ["z_VV", "z_VH", "delta_VV_harm", "beta0_VV", "A_VV", "sigma_tilde_VV", "n_obs_same", "S_arid_playa", "cold_start_flag"]}
                pr = (predict_m4c_tiled(mod, zv2["s1"], zv2["s2"], zv2["s2_valid_mask"], zv2["s2_cloud_prob"], zv2["covariates_v2"], z5, 0.0, DEVICE, fs1, temp)
                      if mk == "M4c_HydroFloodNet_V5"
                      else predict_v5_tiled_scene(mod, "harmonic10", zv2["s1"], zv2["s2"], zv2["s2_valid_mask"], zv2["s2_cloud_prob"], zv2["covariates_v2"], z5, 0.0, DEVICE, fs1, temp))
            pv = pr[val][::4]; gv = gt[val][::4].astype(float)
            bi = np.clip(np.digitize(pv, bins) - 1, 0, len(bc) - 1)
            for k in range(len(bc)):
                mk_b = bi == k
                if mk_b.any():
                    b_conf[k] += pv[mk_b].sum(); b_acc[k] += gv[mk_b].sum(); b_cnt[k] += mk_b.sum()
        ok = b_cnt > 50
        ax.plot(b_conf[ok] / b_cnt[ok], b_acc[ok] / b_cnt[ok], color=col, lw=1.8, ls=ls, marker=mkr, markersize=4.5, label=lbl)
        del mod; torch.cuda.empty_cache()
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xlabel("Predicted Flood Probability (10-Bin Mean)"); ax.set_ylabel("Observed Temporary-Flood Fraction")
    ax.set_title("(c) OOD-113 Probability Reliability Curves (Val-58 Calibrated)", loc="left", color=PAL["navy"])
    ax.legend(frameon=True, facecolor="white", edgecolor=PAL["ice_edge"], fontsize=6.2, loc="upper left")
    ax.grid(True, alpha=0.45)

    # (d) ZERO-COLLISION Dark-Sand FPR vs ECE Trajectory (clean explicit data-coordinate callouts + leader arrows!)
    ax = axes[1, 1]
    traj = [
        ("M0_Causal90d_LeanBase", "90-d Base\n(54.4%, 0.095)", (43.5, 0.096)),
        ("M1_Harmonic10ch_Base", "+3-yr Harmonic\n(27.4%, 0.052)", (22.0, 0.072)),
        ("M2_Harmonic_EdgeDAG", "+Edge-DAG\n(24.0%, 0.048)", (32.5, 0.041)),
        ("M4b_HydroFloodNet_V5", "w/o NESZ & Stat.\n(10.3%, 0.047)", (13.0, 0.062)),
        ("M4c_HydroFloodNet_V5", "HydroFloodNet (Full)\n(3.85%, 0.0432)", (1.8, 0.082)),
    ]
    xs, ys = [], []
    for mk, lbl, xy_txt in traj:
        _, _, _, ece, dfpr = _pooled(mk, "s1_only")
        xs.append(dfpr); ys.append(ece)
    for i in range(len(xs) - 1):
        ax.annotate("", xy=(xs[i + 1], ys[i + 1]), xytext=(xs[i], ys[i]),
                    arrowprops=dict(arrowstyle="-|>,head_length=0.5,head_width=0.3", color=PAL["steel"], lw=1.6, shrinkA=5, shrinkB=5), zorder=3)
    for i, ((mk, lbl, (tx, ty)), x0, y0) in enumerate(zip(traj, xs, ys)):
        is_full = (i == len(traj) - 1)
        ax.scatter([x0], [y0], s=90 if is_full else 50, marker="D" if is_full else "o",
                   color=PAL["navy"] if is_full else PAL["cerulean"], edgecolors="white", lw=0.8, zorder=5)
        ax.annotate(lbl, xy=(x0, y0), xytext=(tx, ty), fontsize=6.5, fontweight="bold" if is_full else "normal",
                    color=PAL["navy"] if is_full else "#334155",
                    arrowprops=dict(arrowstyle="-", color=PAL["navy"] if is_full else "#94A3B8", lw=0.65), zorder=6)

    for mk, lbl, col, mkr, (tx, ty) in [
        ("SegFormer_B2_V5_10ch", "SegFormer-B2\n(34.4%, 0.055)", PAL["terra"], "v", (40.5, 0.060)),
        ("ConvNeXt_UPerNet_V5_10ch", "ConvNeXt-UPerNet\n(15.8%, 0.045)", PAL["plum"], "s", (24.0, 0.0355)),
    ]:
        _, _, _, ece, dfpr = _pooled(mk, "s1_only")
        ax.scatter([dfpr], [ece], s=58, marker=mkr, color=col, edgecolors="white", lw=0.7, zorder=5)
        ax.annotate(lbl, xy=(dfpr, ece), xytext=(tx, ty), fontsize=6.5, color=col, fontweight="bold",
                    arrowprops=dict(arrowstyle="-", color=col, lw=0.65), zorder=6)

    ax.annotate("Ideal corner", xy=(1.2, 0.036), xytext=(4.5, 0.034),
                fontsize=6.6, fontweight="bold", color=PAL["teal"],
                arrowprops=dict(arrowstyle="->", color=PAL["teal"], lw=1.0))
    ax.set_xlim(0, 60); ax.set_ylim(0.032, 0.104)
    ax.set_xlabel("OOD-113 Dark-Sand / Arid Commission FPR (%, SAR-Only)")
    ax.set_ylabel("Validation-Calibrated ECE (SAR-Only)")
    ax.set_title("(d) Joint Arid-False-Alarm & Calibration Trajectory", loc="left", color=PAL["navy"])
    ax.grid(True, alpha=0.45)

    save_q1_pdf(fig, "Fig05.pdf")
    print("[FIG-V5-7] Saved Fig05.pdf", flush=True)


# ===========================================================================
# FIG 06: 6-Column OOD-113 Multi-Biome Matrix (Adds S2 RGB/SWIR + VV dB Colorbar!)
# ===========================================================================
def make_fig06_ood113_multibiome_zooms() -> None:
    raw_cases = [
        ("Bolivia_23014", "Bolivia (Flat Tropical)", "64.92°W, 14.84°S | 2018-02-15"),
        ("Somalia_886726", "Somalia (Semi-Arid)", "45.22°E, 4.71°N | 2018-05-07"),
        ("Spain_7370579", "Spain (Coastal Delta)", "0.81°W, 38.05°N | 2019-09-18"),
        ("Sri-Lanka_916628", "Sri Lanka (Wind / Mora)", "80.28°E, 6.62°N | 2017-05-30"),
    ]
    cases, chip_data = [], {}
    for cid, lbl, meta in raw_cases:
        with np.load(WORKSPACE_ROOT / "data/processed_v2" / f"{cid}.npz") as zv2, np.load(WORKSPACE_ROOT / "data/processed_v5/handlabeled" / f"{cid}.npz") as zv5:
            z2 = {k: zv2[k] for k in ["s1", "s2", "s2_valid_mask", "s2_cloud_prob", "covariates_v2", "label", "jrc_perm_water", "flow_dir", "hydro_scalars"]}
            z2["s1_post"] = z2["s1"]; z2["s2_post"] = z2["s2"]
            z5 = {k: zv5[k] for k in ["z_VV", "z_VH", "delta_VV_harm", "beta0_VV", "A_VV", "sigma_tilde_VV", "n_obs_same", "S_arid_playa", "cold_start_flag"]}
            chip_data[cid] = (z2, z5)
            gt_tmp = ((z2["label"] == 1) & (z2["jrc_perm_water"] == 0)).astype(np.float32)
            dens = uniform_filter(gt_tmp, size=160)
            score = dens * (1.0 - dens) * (dens > 0.08)
            score[:85, :] = 0; score[-85:, :] = 0; score[:, :85] = 0; score[:, -85:] = 0
            cy, cx = np.unravel_index(int(np.argmax(score)), score.shape)
            if score[cy, cx] <= 0:
                cy, cx = np.unravel_index(int(np.argmax(dens[85:-85, 85:-85])), (342, 342))
                cy += 85; cx += 85
            cy = int(np.clip(cy, 85, 427)); cx = int(np.clip(cx, 85, 427))
            cases.append((cid, lbl, meta, (cy - 80, cy + 80, cx - 80, cx + 80)))

    preds = {cid: {} for cid, _, _, _ in cases}
    for mk in ["D4_RS_Foundation", "SegFormer_B2_V5_10ch", "M2b_PureDEM_Supernode", "M4c_HydroFloodNet_V5"]:
        if mk == "D4_RS_Foundation":
            mod, sblk = load_v4_frozen_model(mk, 42, V4_MAN, DEVICE)
            for cid, (z2, z5) in chip_data.items():
                preds[cid][mk] = predict_v4_tiled_scene(mod, z2, DEVICE, False, sblk["T_mm"]) >= 0.50
        else:
            mod, sblk = _load_v5_s42(mk)
            for cid, (z2, z5) in chip_data.items():
                preds[cid][mk] = (predict_m4c_tiled(mod, z2["s1"], z2["s2"], z2["s2_valid_mask"], z2["s2_cloud_prob"], z2["covariates_v2"], z5, 0.0, DEVICE, False, sblk["T_mm"])
                                  if mk == "M4c_HydroFloodNet_V5"
                                  else predict_v5_tiled_scene(mod, "harmonic10", z2["s1"], z2["s2"], z2["s2_valid_mask"], z2["s2_cloud_prob"], z2["covariates_v2"], z5, 0.0, DEVICE, False, sblk["T_mm"])) >= 0.50
        del mod; gc.collect(); torch.cuda.empty_cache()

    fig, axes = plt.subplots(4, 6, figsize=(13.6, 9.6))
    plt.subplots_adjust(hspace=0.13, wspace=0.06, bottom=0.09)
    col_titles = [
        "Sentinel-1 VV + Zoom",
        "Sentinel-2 SWIR/RGB Ref.",
        "DOFA (117M) [1.6 km]",
        "SegFormer-B2 [1.6 km]",
        "+ Pure-DEM [1.6 km]",
        "HydroFloodNet [1.6 km]",
    ]
    im_vv_ref = None
    for ri, (cid, lbl, meta, (r0, r1, c0, c1)) in enumerate(cases):
        z2, _ = chip_data[cid]
        jrc = z2["jrc_perm_water"] > 0; val = (z2["label"] >= 0) & (~jrc); gt = z2["label"] == 1
        elev = z2["covariates_v2"][COV_V2_IDX["elevation_m"]]

        # Col 0: Full S1 VV (bone colormap with shared dB colorbar) + red zoom box
        ax0 = axes[ri, 0]
        im_vv_ref = ax0.imshow(np.clip(z2["s1"][0], -24, -4), cmap="bone", vmin=-24, vmax=-4)
        ax0.contour(gt.astype(float), levels=[0.5], colors=[PAL["cyan_hi"]], linewidths=0.7)
        ax0.add_patch(Rectangle((c0, r0), c1 - c0, r1 - r0, fill=False, edgecolor=PAL["terra"], lw=1.4, zorder=6))
        add_scalebar(ax0, 512, 10.0, bar_km=1.0, loc="bl", dark_bg=True)
        add_coord_tag(ax0, meta.split("|")[0].strip(), loc="tl", dark_bg=True)
        ax0.set_ylabel(f"{lbl}\n{meta.split('|')[1].strip()}", fontsize=7.0, fontweight="bold", color=PAL["navy"])

        # Col 1: Full Sentinel-2 SWIR-NIR-Red false-color reference + red zoom box!
        ax1 = axes[ri, 1]
        s2 = z2["s2"].astype(np.float32)
        fc = np.clip(np.stack([s2[11], s2[7], s2[3]], axis=-1) * 2.8, 0.0, 1.0)
        ax1.imshow(fc)
        ax1.add_patch(Rectangle((c0, r0), c1 - c0, r1 - r0, fill=False, edgecolor=PAL["terra"], lw=1.4, zorder=6))
        cld_p = 100.0 * float((z2["s2_cloud_prob"] > 0.4).mean())
        add_coord_tag(ax1, f"SWIR-NIR-R | {cld_p:.0f}% cld", loc="tl", dark_bg=True)

        # Cols 2-5: 1.6x1.6 km 10 m zooms
        for ci, mk in enumerate(["D4_RS_Foundation", "SegFormer_B2_V5_10ch", "M2b_PureDEM_Supernode", "M4c_HydroFloodNet_V5"], start=2):
            rgba = make_confusion_rgba(preds[cid][mk] & (~jrc), gt, val, jrc.astype(np.uint8), elev)
            ax = axes[ri, ci]
            ax.imshow(rgba[r0:r1, c0:c1])
            for sp in ax.spines.values():
                sp.set_visible(True); sp.set_edgecolor(PAL["navy"] if ci == 5 else (PAL["terra"] if ci == 2 else "#64748B")); sp.set_linewidth(0.95 if ci == 5 else 0.75)
            if ci == 5:
                add_scalebar(ax, c1 - c0, 10.0, bar_km=0.5, loc="bl", dark_bg=False)
            pr_z = (preds[cid][mk] & (~jrc))[r0:r1, c0:c1]; gt_z = gt[r0:r1, c0:c1]; vz = val[r0:r1, c0:c1]
            tp = (pr_z & gt_z & vz).sum(); fp = (pr_z & (~gt_z) & vz).sum(); fn = ((~pr_z) & gt_z & vz).sum()
            add_coord_tag(ax, f"IoU={tp / max(tp + fp + fn, 1):.2f}", loc="tr", dark_bg=False)

        for ci in range(6):
            axes[ri, ci].set_xticks([]); axes[ri, ci].set_yticks([])
            if ri == 0:
                axes[ri, ci].set_title(col_titles[ci], fontsize=7.8, color=PAL["navy"], pad=4)

    # Shared compact VV dB colorbar beneath Col 0
    cax = fig.add_axes([0.125, 0.045, 0.125, 0.014])
    cb = fig.colorbar(im_vv_ref, cax=cax, orientation="horizontal")
    cb.set_label(r"Sentinel-1 $\gamma^0_{\mathrm{VV}}$ (dB)", fontsize=6.6, labelpad=1.5)
    cb.ax.tick_params(labelsize=6.0)

    leg = [
        mpatches.Patch(color=PAL["steel"], label="True Positive Flood"),
        mpatches.Patch(color=PAL["terra"], label="False Positive"),
        mpatches.Patch(color=PAL["ochre"], label="False Negative"),
        mpatches.Patch(color=PAL["sky"], label="JRC Permanent Water"),
        plt.Line2D([0], [0], color=PAL["terra"], lw=1.4, label="1.6 x 1.6 km Zoom"),
    ]
    fig.legend(handles=leg, loc="lower center", ncol=5, frameon=True, facecolor="white", edgecolor=PAL["ice_edge"], bbox_to_anchor=(0.61, 0.018), fontsize=7.1)
    save_q1_pdf(fig, "Fig06.pdf")
    print("[FIG-V5-7] Saved Fig06.pdf", flush=True)


# ===========================================================================
# FIG 07: ZERO-DRIFT 14-Disaster Cleveland Dumbbell + Empirical 3-Regime Real-Disaster Cloud-Shock Progression
# ===========================================================================
def make_fig07_ext14_dumbbell_and_cloud_curve() -> None:
    df_c14 = pd.read_csv(TABLES_DIR / "v5_09_combined14_per_event.csv")
    df_c14s = pd.read_csv(TABLES_DIR / "v5_09_combined14_summary.csv")
    df_e9s = pd.read_csv(TABLES_DIR / "v5_09_e9_summary.csv")
    e7_lin = pd.read_csv(TABLES_DIR / "v4_3_e7_lineage.csv").set_index("event_id")
    e9_lin = pd.read_csv(TABLES_DIR / "v5_08_e9_lineage.csv").set_index("event_id")

    # Canonical exact All-14 event-macro numbers directly from CSV (ZERO DRIFT!)
    c14_all = df_c14s[df_c14s["subset"] == "ALL_EVENTS"]
    def _c14_val(mk, mode):
        return float(c14_all[(c14_all["model"] == mk) & (c14_all["mode"] == mode)]["macro_temp_iou_mean"].iloc[0])

    fig, axes = plt.subplots(1, 2, figsize=(12.4, 6.2), gridspec_kw={"width_ratios": [1.42, 1.05]})
    plt.subplots_adjust(wspace=0.28)

    # (a) Ranked 14-Disaster Cleveland Connected Dumbbell
    ax = axes[0]
    sub_s1 = df_c14[df_c14["mode"] == "s1_only"]
    sub_mm = df_c14[df_c14["mode"] == "s1_s2_cloud_filtered"]
    ev_ranked = sorted(df_c14["event_id"].unique(), key=lambda e: sub_s1[(sub_s1["event_id"] == e) & (sub_s1["model"] == "M4c_HydroFloodNet_V5")]["temp_iou"].mean())
    y = np.arange(len(ev_ranked))

    for yi, eid in enumerate(ev_ranked):
        v_full_s1 = sub_s1[(sub_s1["event_id"] == eid) & (sub_s1["model"] == "M4c_HydroFloodNet_V5")]["temp_iou"].mean()
        v_full_mm = sub_mm[(sub_mm["event_id"] == eid) & (sub_mm["model"] == "M4c_HydroFloodNet_V5")]["temp_iou"].mean()
        v_dofa = sub_mm[(sub_mm["event_id"] == eid) & (sub_mm["model"] == "D4_RS_Foundation")]["temp_iou"].mean()
        v_conv = sub_mm[(sub_mm["event_id"] == eid) & (sub_mm["model"] == "ConvNeXt_UPerNet_V5_10ch")]["temp_iou"].mean()
        v_adfi = sub_s1[(sub_s1["event_id"] == eid) & (sub_s1["model"] == "SAR_ADFI_3yr_HAND")]["temp_iou"].mean()
        ax.plot([min(v_full_s1, v_full_mm, v_dofa, v_conv), max(v_full_s1, v_full_mm, v_dofa, v_conv)], [yi, yi], color="#CBD5E1", lw=1.8, zorder=2)
        ax.plot([v_full_s1, v_full_mm], [yi, yi], color=PAL["navy"], lw=2.2, alpha=0.85, zorder=3)
        ax.scatter([v_adfi], [yi], s=26, marker="x", color=PAL["terra"], lw=1.2, zorder=4)
        ax.scatter([v_conv], [yi], s=30, marker="s", color=PAL["plum"], edgecolors="white", lw=0.4, zorder=4)
        ax.scatter([v_dofa], [yi], s=34, marker="^", color=PAL["teal"], edgecolors="white", lw=0.4, zorder=5)
        ax.scatter([v_full_s1], [yi], s=42, marker="o", color="white", edgecolors=PAL["navy"], lw=1.4, zorder=6)
        ax.scatter([v_full_mm], [yi], s=46, marker="D", color=PAL["navy"], edgecolors="white", lw=0.5, zorder=7)

    ylabels = []
    for eid in ev_ranked:
        if eid in e9_lin.index:
            r = e9_lin.loc[eid]
            rs = str(r["ref_sensor"])
            sens = "PAZ-1" if "PAZ" in rs else ("RS-2" if "RADARSAT" in rs else ("ICEYE" if "ICEYE" in rs else ("CSG" if "SG" in rs else "CSK")))
            ylabels.append(f"E9 {r['country']} ({sens}, {r['cloud_pct']:.0f}% cld)")
        else:
            r = e7_lin.loc[eid]
            ylabels.append(f"E7 {eid.split('_')[1]} ({int(r['s2_minus_s1_days']):+d}d)")

    ax.set_yticks(y); ax.set_yticklabels(ylabels, fontsize=7.0)
    ax.set_xlim(-0.02, 0.90)
    ax.set_xlabel("Temporary-Flood IoU Across 14 Country-Disjoint CEMS Disasters")
    ax.set_title("(a) Ranked 14-Disaster Cleveland Connected Dumbbell Matrix", loc="left", color=PAL["navy"])
    h_a = [
        plt.Line2D([0], [0], marker="D", color="w", markerfacecolor=PAL["navy"], markersize=6.5, label=f"HydroFloodNet MM ({_c14_val('M4c_HydroFloodNet_V5','s1_s2_cloud_filtered'):.4f})"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="white", markeredgecolor=PAL["navy"], markeredgewidth=1.4, markersize=6, label=f"HydroFloodNet SAR ({_c14_val('M4c_HydroFloodNet_V5','s1_only'):.4f})"),
        plt.Line2D([0], [0], marker="^", color="w", markerfacecolor=PAL["teal"], markersize=6.5, label=f"DOFA 117M MM ({_c14_val('D4_RS_Foundation','s1_s2_cloud_filtered'):.4f})"),
        plt.Line2D([0], [0], marker="s", color="w", markerfacecolor=PAL["plum"], markersize=6, label=f"ConvNeXt-UPerNet MM ({_c14_val('ConvNeXt_UPerNet_V5_10ch','s1_s2_cloud_filtered'):.4f})"),
        plt.Line2D([0], [0], marker="x", color=PAL["terra"], lw=0, markersize=6, label=f"3-yr SAR-ADFI ({_c14_val('SAR_ADFI_3yr_HAND','s1_only'):.4f})"),
    ]
    ax.legend(handles=h_a, frameon=True, facecolor="white", edgecolor=PAL["ice_edge"], loc="lower right", fontsize=6.4)
    ax.grid(axis="x", alpha=0.45)

    # (b) UNCONFOUNDED WITHIN-COHORT PAIRED MODALITY-SHOCK AUDIT ON UNSEALED E9 ALL-6 (SAR-Only vs Cloud-Occluded MM!)
    pos = axes[1].get_position(); axes[1].remove()
    ax_c1 = fig.add_axes([pos.x0, pos.y0 + pos.height * 0.54, pos.width, pos.height * 0.46])
    ax_c2 = fig.add_axes([pos.x0, pos.y0, pos.width, pos.height * 0.44])

    e9_s1 = df_e9s[df_e9s["mode"] == "s1_only"].set_index("model")
    e9_mm = df_e9s[df_e9s["mode"] == "s1_s2_cloud_filtered"].set_index("model")

    c_models = [
        ("M4c_HydroFloodNet_V5", "HydroFloodNet (Full)", PAL["navy"], "-", "D", +0.004, +0.005),
        ("M2_Harmonic_EdgeDAG", "+ Edge-Adherent DAG", PAL["cerulean"], "--", "o", -0.005, -0.005),
        ("SegFormer_B2_V5_10ch", "SegFormer-B2 (10-ch)", PAL["terra"], ":", "v", +0.006, +0.004),
        ("ConvNeXt_UPerNet_V5_10ch", "ConvNeXt-UPerNet", PAL["plum"], "-.", "s", -0.004, -0.006),
        ("D4_RS_Foundation", "DOFA (117M)", PAL["teal"], "--", "^", -0.006, +0.001),
    ]
    for mk, lbl, col, ls, mkr, dy_l, dy_r in c_models:
        iou_s1 = float(e9_s1.loc[mk, "pooled_temp_iou_mean"])
        iou_mm = float(e9_mm.loc[mk, "pooled_temp_iou_mean"])
        u_s1 = 100.0 * float(e9_s1.loc[mk, "upland_fpr_mean"])
        u_mm = 100.0 * float(e9_mm.loc[mk, "upland_fpr_mean"])
        lw = 2.3 if "Full" in lbl else 1.7
        # Top: Paired slope SAR-Only -> Cloud-Occluded MM Pooled IoU (exact same 6 E9 disasters!)
        ax_c1.plot([0, 1], [iou_s1, iou_mm], color=col, lw=lw, ls=ls, marker=mkr, markersize=5.8, label=f"{lbl} ({iou_mm - iou_s1:+.3f})", zorder=6 if "Full" in lbl else 4)
        # Bottom: Paired slope SAR-Only -> Cloud-Occluded MM Upland Commission FPR (%)
        u_lbl = f"{u_mm:.3f}%" if u_mm < 0.1 else f"{u_mm:.2f}%"
        ax_c2.plot([0, 1], [u_s1, u_mm], color=col, lw=lw, ls=ls, marker=mkr, markersize=5.8, label=f"{lbl} ({u_lbl})", zorder=6 if "Full" in lbl else 4)

    # Clean direct endpoint annotations on right edge
    ax_c1.annotate("0.5912\n(invariant)", xy=(1.0, 0.5912), xytext=(1.07, 0.594), fontsize=6.4, fontweight="bold", color=PAL["navy"], va="center")
    ax_c1.annotate("0.531–0.537\n(-4.7 to -5.8 pts)", xy=(1.0, 0.533), xytext=(1.07, 0.533), fontsize=6.2, fontweight="bold", color=PAL["terra"], va="center")
    ax_c1.set_xlim(-0.12, 1.48); ax_c1.set_ylim(0.515, 0.612)
    ax_c1.set_xticks([0, 1]); ax_c1.set_xticklabels([])
    ax_c1.set_ylabel("E9 Pooled Temp. IoU")
    ax_c1.set_title("(b) Within-Cohort E9 Cloud-Shock Audit (80.6% Cloud)", loc="left", color=PAL["navy"])
    ax_c1.legend(frameon=True, facecolor="white", edgecolor=PAL["ice_edge"], fontsize=5.9, loc="lower left")
    ax_c1.grid(True, alpha=0.45)

    ax_c2.annotate("7.62% DOFA", xy=(1.0, 7.62), xytext=(1.07, 7.62), fontsize=6.2, fontweight="bold", color=PAL["teal"], va="center")
    ax_c2.annotate("5.18–5.35%\nConvNeXt/SegF", xy=(1.0, 5.26), xytext=(1.07, 5.26), fontsize=6.1, fontweight="bold", color=PAL["terra"], va="center")
    ax_c2.annotate("0.025% (>200x)", xy=(1.0, 0.025), xytext=(1.07, 0.45), fontsize=6.3, fontweight="bold", color=PAL["navy"], va="center")
    ax_c2.set_xlim(-0.12, 1.48); ax_c2.set_ylim(-0.4, 8.8)
    ax_c2.set_xticks([0, 1]); ax_c2.set_xticklabels(["Same-Cohort\nSAR-Only (E9)", "Cloud-Occluded\nMultimodal (E9)"], fontsize=7.2, fontweight="bold")
    ax_c2.set_ylabel("E9 Upland Commission FPR (%)")
    ax_c2.grid(True, alpha=0.45)

    save_q1_pdf(fig, "Fig07.pdf")
    print("[FIG-V5-7] Saved Zero-Drift Fig07.pdf", flush=True)


if __name__ == "__main__":
    make_fig05_ood113_ablation_and_calib()
    make_fig06_ood113_multibiome_zooms()
    make_fig07_ext14_dumbbell_and_cloud_curve()
