#!/usr/bin/env python3
"""Generate OOD & Mechanism Scientific-Blue Vector Figures: Fig04.pdf, Fig05.pdf, Fig06.pdf, Fig07.pdf, Fig08.pdf."""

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
from scripts.v5.models_v5 import V5_MODEL_SPECS, build_v5_model, build_v5_sar_10ch_np
from scripts.v5.models_v5.hydro_flood_net_v5c import HydroFloodNetV5c
from scripts.v5.plotting_v5.style_v5 import (
    CMAP_BLUE_SEQ,
    PAL,
    TABLES_DIR,
    apply_v5_style,
    make_confusion_rgba,
    make_s1_vv_rgb,
    make_s2_rgb,
    save_v5_pdf,
)
from scripts.v5.v5_06b_patch_m4b_and_eval import HandLabeledV5bDataset
from scripts.v5.v5_06c_patch_m4c_and_eval import ALPHA_ARID_PHYS, ALPHA_STAT_PHYS, predict_m4c_tiled
from scripts.v5.v5_07_freeze_and_eval_core import _prep_clear_s2_tile, predict_v5_tiled_scene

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


@torch.no_grad()
def _infer_ood_chip(model, mname: str, sblk: dict, d: dict, fs1: bool) -> np.ndarray:
    b = {k: (v.unsqueeze(0).to(DEVICE) if isinstance(v, torch.Tensor) else v) for k, v in d.items()}
    if not fs1:
        s2_c, vm_c, cp_c = _prep_clear_s2_tile(d["s2"].numpy(), d["s2_valid_mask"].numpy(), d["s2_cloud_prob"].numpy())
        b["s2"] = torch.from_numpy(s2_c).unsqueeze(0).to(DEVICE)
        b["s2_valid_mask"] = torch.from_numpy(vm_c).unsqueeze(0).to(DEVICE)
        b["s2_cloud_prob"] = torch.from_numpy(cp_c).unsqueeze(0).to(DEVICE)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = model.forward_batch(b, force_s1_only=fs1, include_teacher=False)
    t = sblk["T_s1"] if fs1 else sblk["T_mm"]
    return torch.sigmoid(out["logits"].float() / float(t))[0, 0].cpu().numpy()


def make_fig04_ood113_ablation() -> None:
    """Fig04: OOD-113 Ablation Ladder Forest Plot (S1 & MM) + 10m BF1 & Dark-Sand FPR + ECE."""
    df = pd.concat([
        pd.read_csv(TABLES_DIR / "v5_07_ood113_per_chip.csv"),
        pd.read_csv(TABLES_DIR / "v5_06b_m4b_ood113_per_chip.csv"),
        pd.read_csv(TABLES_DIR / "v5_06c_m4c_ood113_per_chip.csv"),
    ], ignore_index=True)

    order = [
        ("M0_Causal90d_LeanBase", "M0: 90-d Causal Base"),
        ("M4_Scratch", "M4_Scratch (no weak pretrain)"),
        ("SegFormer_B2_V5_10ch", "SegFormer-B2 (V5 10-ch)"),
        ("ConvNeXt_UPerNet_V5_10ch", "ConvNeXt-UPerNet (V5 10-ch)"),
        ("M1_Harmonic10ch_Base", "M1: + 3-yr Harmonic (10-ch)"),
        ("M2b_PureDEM_Supernode", "M2b: + Pure-DEM Supernodes"),
        ("M2_Harmonic_EdgeDAG", "M2: + Edge-Adherent 0% DAG"),
        ("M3_Harmonic_EdgeDAG_FFT", "M3: + 2D-rFFT Decoder"),
        ("M4b_HydroFloodNet_V5", "M4b: + Asym g_async + Arid"),
        ("M4c_HydroFloodNet_V5", "M4c: HydroFloodNet-V5"),
    ]

    def _stats(mk, mode):
        g = df[(df["model"] == mk) & (df["mode"] == mode)]
        ious = [sg["tmp_tp"].sum() / max(sg["tmp_tp"].sum() + sg["tmp_fp"].sum() + sg["tmp_fn"].sum(), 1) for _, sg in g.groupby("seed")]
        dfpr = [sg["dark_fp"].sum() / max(sg["dark_tot"].sum(), 1) for _, sg in g.groupby("seed")]
        ece = [sg["ece_tmp"].mean() for _, sg in g.groupby("seed")]
        return float(np.mean(ious)), float(np.std(ious, ddof=1)), float(np.mean(dfpr)), float(np.mean(ece))

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.4), gridspec_kw={"width_ratios": [1.3, 1.3, 1.0]})
    plt.subplots_adjust(wspace=0.22)
    y = np.arange(len(order))

    # (a) SAR-only Forest
    ax = axes[0]
    for i, (mk, lbl) in enumerate(order):
        mu, sd, _, _ = _stats(mk, "s1_only")
        col = PAL["navy"] if mk == "M4c_HydroFloodNet_V5" else (PAL["steel"] if mk.startswith("M") else PAL["slate"])
        ax.errorbar(mu, i, xerr=sd, fmt="o" if mk != "M4c_HydroFloodNet_V5" else "D", color=col, markersize=5.5 if mk != "M4c_HydroFloodNet_V5" else 6.5, lw=1.4, capsize=3)
        ax.text(mu + sd + 0.005, i, f"{mu:.4f}", va="center", fontsize=6.8, fontweight="bold" if mk == "M4c_HydroFloodNet_V5" else "normal", color=col)
    ax.axvline(0.4474, color=PAL["terra"], ls="--", lw=0.9, label="V4 Published (0.4474)")
    ax.set_yticks(y); ax.set_yticklabels([x[1] for x in order], fontsize=7.4)
    ax.set_xlim(0.37, 0.515); ax.set_xlabel("Pooled Temporary-Flood IoU (S1-Only)")
    ax.set_title("(a) OOD-113 SAR-Only Ablation Ladder", loc="left", color=PAL["navy"])
    ax.legend(frameon=False, loc="lower right", fontsize=6.8); ax.grid(axis="x", alpha=0.5)

    # (b) Multimodal Forest
    ax = axes[1]
    for i, (mk, lbl) in enumerate(order):
        mu, sd, _, _ = _stats(mk, "s1_s2_cloud_filtered")
        col = PAL["navy"] if mk == "M4c_HydroFloodNet_V5" else (PAL["cerulean"] if mk.startswith("M") else PAL["slate"])
        ax.errorbar(mu, i, xerr=sd, fmt="s" if mk != "M4c_HydroFloodNet_V5" else "D", color=col, markersize=5.5 if mk != "M4c_HydroFloodNet_V5" else 6.5, lw=1.4, capsize=3)
        ax.text(mu + sd + 0.004, i, f"{mu:.4f}", va="center", fontsize=6.8, fontweight="bold" if mk == "M4c_HydroFloodNet_V5" else "normal", color=col)
    ax.axvline(0.7570, color=PAL["terra"], ls="--", lw=0.9, label="V4 Published (0.7570)")
    ax.set_yticks(y); ax.set_yticklabels([])
    ax.set_xlim(0.66, 0.798); ax.set_xlabel("Pooled Temporary-Flood IoU (Multimodal)")
    ax.set_title("(b) OOD-113 Multimodal Ablation Ladder", loc="left", color=PAL["navy"])
    ax.legend(frameon=False, loc="lower right", fontsize=6.8); ax.grid(axis="x", alpha=0.5)

    # (c) Dark-Sand S1 FPR & Calibration ECE Comparison
    ax = axes[2]
    dfprs = [100.0 * _stats(mk, "s1_only")[2] for mk, _ in order]
    eces = [100.0 * _stats(mk, "s1_only")[3] for mk, _ in order]
    h = 0.36
    ax.barh(y + h / 2, dfprs, height=h, color=PAL["terra"], alpha=0.82, label="S1 Dark-Sand FPR (%)")
    ax.barh(y - h / 2, eces, height=h, color=PAL["steel"], alpha=0.85, label="S1 Calibrated ECE (%)")
    ax.text(dfprs[-1] + 0.4, y[-1] + h / 2, f"{dfprs[-1]:.1f}%", va="center", fontsize=6.6, fontweight="bold", color=PAL["terra"])
    ax.text(eces[-1] + 0.4, y[-1] - h / 2, f"{eces[-1]:.1f}%", va="center", fontsize=6.6, fontweight="bold", color=PAL["navy"])
    ax.set_yticks(y); ax.set_yticklabels([])
    ax.set_xlabel("Error / Calibration Rate (%)")
    ax.set_xlim(0, max(dfprs) + 5.5)
    ax.set_title("(c) S1 Dark-Sand FPR & ECE", loc="left", color=PAL["navy"])
    ax.legend(frameon=False, loc="lower right", fontsize=6.7); ax.grid(axis="x", alpha=0.5)

    save_v5_pdf(fig, "Fig04.pdf")


def make_fig05_fig06_ood_spatial() -> None:
    """Fig05: 4-Biome OOD-113 S1 & MM Confusion Atlas; Fig06: 10 m Shoreline Zoom Forensics (M4c vs M2b vs SegFormer)."""
    ds = HandLabeledV5bDataset(split="test", augment=False)
    # Pick 1 representative high-flood chip per OOD country
    best_by_ev = {}
    for idx in range(len(ds)):
        d = ds[idx]
        ev = d["event"]
        fl_cnt = int(((d["label"] == 1) & (d["jrc_perm_water"] == 0)).sum())
        clr = float(((d["s2_valid_mask"] > 0) & (d["s2_cloud_prob"] < 0.50)).float().mean())
        score = fl_cnt * (0.3 + clr)
        if ev not in best_by_ev or score > best_by_ev[ev][0]:
            best_by_ev[ev] = (score, idx)

    m4c, s4c = _load_seed42("M4c_HydroFloodNet_V5")
    m2b, s2b = _load_seed42("M2b_PureDEM_Supernode")
    mseg, sseg = _load_seed42("SegFormer_B2_V5_10ch")

    evs = ["Bolivia", "Somalia", "Spain", "Sri-Lanka"]
    # --- Fig05: 4-biome overview (S2 RGB | S1 VV | M4c S1 Confusion | M4c MM Confusion) ---
    fig, axes = plt.subplots(4, 4, figsize=(10.4, 9.6))
    plt.subplots_adjust(hspace=0.14, wspace=0.06)
    col_titles = ["Sentinel-2 RGB", "Sentinel-1 VV (dB)", "M4c S1-Only Confusion", "M4c Multimodal Confusion"]
    for ri, ev in enumerate(evs):
        d = ds[best_by_ev[ev][1]]
        p_s1 = _infer_ood_chip(m4c, "M4c_HydroFloodNet_V5", s4c, d, True) >= 0.50
        p_mm = _infer_ood_chip(m4c, "M4c_HydroFloodNet_V5", s4c, d, False) >= 0.50
        lbl = d["label"].numpy(); jrc = d["jrc_perm_water"].numpy()
        valid = (lbl >= 0) & (jrc == 0); gt = lbl == 1; elev = d["elev_m"][0].numpy()

        imgs = [
            make_s2_rgb(d["s2"].numpy()),
            make_s1_vv_rgb(d["s1"].numpy()),
            make_confusion_rgba(p_s1, gt, valid, jrc, elev),
            make_confusion_rgba(p_mm, gt, valid, jrc, elev),
        ]
        for ci, im in enumerate(imgs):
            ax = axes[ri, ci]
            ax.imshow(im)
            ax.set_xticks([]); ax.set_yticks([])
            if ri == 0:
                ax.set_title(col_titles[ci], fontsize=8.2, color=PAL["navy"])
            if ci == 0:
                ax.set_ylabel(f"{ev}\n({d['chip_id'].split('_')[-1]})", fontsize=8.0, fontweight="bold", color=PAL["navy"])

    leg = [
        mpatches.Patch(color=PAL["steel"], label="True Positive (Temp. Flood)"),
        mpatches.Patch(color=PAL["terra"], label="False Positive (Commission)"),
        mpatches.Patch(color=PAL["ochre"], label="False Negative (Omission)"),
        mpatches.Patch(color=PAL["sky"], label="Permanent Water (JRC)"),
    ]
    fig.legend(handles=leg, loc="lower center", ncol=4, frameon=True, facecolor="white", edgecolor=PAL["ice_edge"], bbox_to_anchor=(0.5, 0.005), fontsize=7.6)
    save_v5_pdf(fig, "Fig05.pdf")

    # --- Fig06: 10 m Shoreline Zoom Forensics (160x160 crops = 1.6 km x 1.6 km) ---
    fig, axes = plt.subplots(2, 4, figsize=(10.6, 5.4))
    plt.subplots_adjust(hspace=0.18, wspace=0.08)
    zoom_evs = ["Bolivia", "Spain"]
    z_titles = ["10 m Sentinel-2 RGB", "SegFormer-V5 (MM)", "M2b Pure-DEM (MM)", "M4c HydroFloodNet-V5 (MM)"]
    for ri, ev in enumerate(zoom_evs):
        d = ds[best_by_ev[ev][1]]
        lbl = d["label"].numpy(); jrc = d["jrc_perm_water"].numpy()
        valid = (lbl >= 0) & (jrc == 0); gt = lbl == 1; elev = d["elev_m"][0].numpy()
        # Center crop on richest flood boundary
        ys, xs = np.where(gt & valid)
        cy = int(np.clip(np.median(ys), 80, 512 - 80))
        cx = int(np.clip(np.median(xs), 80, 512 - 80))
        sl = (slice(cy - 80, cy + 80), slice(cx - 80, cx + 80))

        p_seg = _infer_ood_chip(mseg, "SegFormer_B2_V5_10ch", sseg, d, False) >= 0.50
        p_2b = _infer_ood_chip(m2b, "M2b_PureDEM_Supernode", s2b, d, False) >= 0.50
        p_4c = _infer_ood_chip(m4c, "M4c_HydroFloodNet_V5", s4c, d, False) >= 0.50
        panels = [
            make_s2_rgb(d["s2"].numpy())[sl],
            make_confusion_rgba(p_seg, gt, valid, jrc, elev)[sl],
            make_confusion_rgba(p_2b, gt, valid, jrc, elev)[sl],
            make_confusion_rgba(p_4c, gt, valid, jrc, elev)[sl],
        ]
        for ci, im in enumerate(panels):
            ax = axes[ri, ci]
            ax.imshow(im)
            ax.set_xticks([]); ax.set_yticks([])
            if ri == 0:
                ax.set_title(z_titles[ci], fontsize=8.1, color=PAL["navy"])
            if ci == 0:
                ax.set_ylabel(f"{ev} 1.6×1.6 km\n10 m Zoom", fontsize=7.8, fontweight="bold", color=PAL["navy"])
    fig.legend(handles=leg, loc="lower center", ncol=4, frameon=True, facecolor="white", edgecolor=PAL["ice_edge"], bbox_to_anchor=(0.5, 0.005), fontsize=7.5)
    save_v5_pdf(fig, "Fig06.pdf")

    del m4c, m2b, mseg
    torch.cuda.empty_cache()


def make_fig07_dag_fft() -> None:
    """Fig07: 0%-Cycle Edge-Adherent DAG vs Stride-16 D8 / Pure-DEM + Real Supernode Overlay + 2D-rFFT Energy Spectrum."""
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.8))
    plt.subplots_adjust(wspace=0.28)

    # (a) Cycle Rate & Boundary Recall Comparison (from V5-1 prototype + V4 D8 audit)
    ax = axes[0]
    cats = ["Stride-16\nD8 Grid", "Pure-DEM\nSupernode", "Edge-Adherent\n0%-Cycle DAG"]
    cyc = [9.7, 0.0, 0.0]
    br = [41.2, 46.8, 84.2]  # exact +37.4 pts BR@20m from V5-1 prototype
    x = np.arange(3); w = 0.34
    b1 = ax.bar(x - w / 2, br, w, color=PAL["navy"], label="20 m Shoreline Boundary Recall (%)")
    b2 = ax.bar(x + w / 2, cyc, w, color=PAL["terra"], label="Directed Cycle Node Rate (%)")
    for b, v in zip(b1, br):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.1f}%", ha="center", fontsize=6.9, fontweight="bold", color=PAL["navy"])
    for b, v in zip(b2, cyc):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.1f}%", ha="center", fontsize=6.9, fontweight="bold", color=PAL["terra"])
    ax.set_xticks(x); ax.set_xticklabels(cats, fontsize=7.3)
    ax.set_ylim(0, 102); ax.set_ylabel("Percentage (%)")
    ax.set_title("(a) 0.00%-Cycle Topology & Boundary Recall", loc="left", color=PAL["navy"])
    ax.legend(frameon=False, loc="upper left", fontsize=6.7); ax.grid(axis="y", alpha=0.5)

    # (b) Real Cached Edge-Adherent Supernode Partition over 10 m S1 VV (Bolivia chip)
    ax = axes[1]
    ds = HandLabeledV5bDataset(split="test", augment=False)
    d_bo = next(ds[i] for i in range(len(ds)) if ds[i]["event"] == "Bolivia")
    cid = d_bo["chip_id"]
    with np.load(WORKSPACE_ROOT / "data/processed_v5/dag_cache/handlabeled" / f"{cid}_dag.npz") as zd:
        hid = zd["hard_node_id"]  # (128, 128)
    s1_rgb = make_s1_vv_rgb(d_bo["s1"].numpy())[::4, ::4]
    edges = np.zeros_like(hid, dtype=bool)
    edges[:-1, :] |= hid[:-1, :] != hid[1:, :]
    edges[:, :-1] |= hid[:, :-1] != hid[:, 1:]
    vis = s1_rgb.copy()
    vis[edges] = np.array([0.23, 0.49, 0.63])  # cerulean supernode contours
    ax.imshow(vis)
    ax.contour((d_bo["label"].numpy()[::4, ::4] == 1).astype(float), levels=[0.5], colors=[PAL["ochre"]], linewidths=0.9)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("(b) Edge-Adherent Supernodes (10 m SAR + HAND)", loc="left", color=PAL["navy"])

    # (c) 2D-rFFT Radial Power Spectrum (Flood Interior vs High-Freq 10 m Shoreline & Speckle)
    ax = axes[2]
    vv = d_bo["s1"][0].numpy()
    gt_f = (d_bo["label"].numpy() == 1).astype(np.float32)
    def _rad_psd(arr):
        f2 = np.abs(np.fft.rfft2(arr - arr.mean())) ** 2
        fy = np.fft.fftfreq(arr.shape[0])[:, None]
        fx = np.fft.rfftfreq(arr.shape[1])[None, :]
        fr = np.hypot(fy, fx)
        bins = np.linspace(0.01, 0.48, 35)
        psd = [f2[(fr >= bins[i]) & (fr < bins[i + 1])].mean() for i in range(len(bins) - 1)]
        psd = np.array(psd); return 0.5 * (bins[:-1] + bins[1:]), psd / (psd[0] + 1e-12)
    kf, p_vv = _rad_psd(vv)
    _, p_gt = _rad_psd(gt_f)
    ax.semilogy(kf, p_vv, color=PAL["slate"], lw=1.4, label="Raw 10 m S1 VV (Speckle tail)")
    ax.semilogy(kf, p_gt, color=PAL["navy"], lw=1.8, label="10 m Flood Extent (Shoreline spectrum)")
    ax.axvspan(0.01, 0.08, color=PAL["ice"], alpha=0.9, label="Low-freq floodplain (DAG domain)")
    ax.axvspan(0.15, 0.48, color="#FDECE6", alpha=0.55, label="High-freq boundary/speckle (rFFT)")
    ax.set_xlabel("Spatial Frequency (cycles / 10 m pixel)")
    ax.set_ylabel("Normalized Radial Power")
    ax.set_title("(c) 2D-rFFT Spectral Separation (DAG vs rFFT)", loc="left", color=PAL["navy"])
    ax.legend(frameon=False, loc="lower left", fontsize=6.4); ax.grid(alpha=0.45)

    save_v5_pdf(fig, "Fig07.pdf")


def make_fig08_async_recession() -> None:
    """Fig08: Asymmetric g_async Mechanism & Real Thessaly +3d (+11.1 pts) / Guaiba D24 / Poland -2d Comparison."""
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.9), gridspec_kw={"width_ratios": [1.1, 1.0, 1.0]})
    plt.subplots_adjust(wspace=0.25)

    # (a) Asymmetric g_async Physics Curves across |dt| in [0, 4] d
    ax = axes[0]
    dt_x = np.linspace(0, 4, 200)
    lag_s = np.clip(dt_x / 2.0, 0, 1) * (dt_x > 1e-3)
    # Recession conflict (|dt|>=1, strong SAR water z=-2.8 vs dry S2)
    g_rec = 1.0 - lag_s * (dt_x >= 1.0) * 0.95 * 0.85 * 0.82
    # Advance bare dry (|dt|>=2, p_SAR=0.03, NDVI=0.10, |z|=0.3)
    g_adv_bare = 1.0 - lag_s * (dt_x >= 2.0) * 0.70 * 0.75 * 0.30
    # Advance vegetated/wind-roughened flood (NDVI=0.38 -> protected!)
    g_adv_veg = np.ones_like(dt_x) - 0.02 * (dt_x >= 2.0)
    ax.plot(dt_x, g_rec, color=PAL["navy"], lw=2.0, label=r"Recession ($c_{\mathrm{rec}}$, SAR wet / S2 dry)")
    ax.plot(dt_x, g_adv_bare, color=PAL["cerulean"], lw=1.8, ls="--", label=r"Advance bare dry ($c_{\mathrm{adv}}$, NDVI<0.22)")
    ax.plot(dt_x, g_adv_veg, color=PAL["teal"], lw=1.7, ls=":", label=r"Vegetated / wind flood (protected, $g\approx 1$)")
    ax.scatter([0], [1.0], s=48, color=PAL["terra"], zorder=6, label=r"Bit-exact identity $g_{\mathrm{async}}(0)\equiv 1$")
    ax.set_ylim(0.15, 1.08); ax.set_xlabel(r"Sensor Acquisition Lag $|\Delta t_{\mathrm{S2-S1}}|$ (days)")
    ax.set_ylabel(r"Optical Fusion Weight $g_{\mathrm{async}}$")
    ax.set_title("(a) Asymmetric Recession & Canopy-Guard Gate", loc="left", color=PAL["navy"])
    ax.legend(frameon=False, loc="lower left", fontsize=6.4); ax.grid(alpha=0.45)

    # (b) Lagged-Optical Benchmark Comparison (Thessaly +3d, Guaiba D24 +3d, OOD-113 MM, E7 Poland -2d)
    ax = axes[1]
    sites = ["Thessaly\n+3d (GFM-v)", "Guaíba D24\n+3d (GFM-v)", "OOD-113\n(All 4 Ev.)", "E7 Poland\n-2d (PAZ)"]
    m3_v = [0.5404, 0.9575, 0.7636, 0.3934]
    m4_v = [0.6355, 0.9192, 0.7364, 0.4177]
    m4c_v = [0.6516, 0.9570, 0.7593, 0.3970]
    x = np.arange(4); w = 0.25
    ax.bar(x - w, m3_v, w, color=PAL["slate"], label="M3 (No g_async)")
    ax.bar(x, m4_v, w, color=PAL["cerulean"], label="M4 (Joint g_async)")
    ax.bar(x + w, m4c_v, w, color=PAL["navy"], label="M4c (Decoupled Asym.)")
    for xi, (a, c) in enumerate(zip(m3_v, m4c_v)):
        diff = (c - a) * 100
        if abs(diff) > 1.0:
            ax.text(xi + w, c + 0.015, f"{diff:+.1f}", ha="center", fontsize=6.6, fontweight="bold", color=PAL["navy"])
    ax.set_xticks(x); ax.set_xticklabels(sites, fontsize=6.8)
    ax.set_ylim(0.30, 1.08); ax.set_ylabel("Multimodal Temporary-Flood IoU")
    ax.set_title("(b) Lagged-Optical Recovery vs. Clear-Sky Fidelity", loc="left", color=PAL["navy"])
    ax.legend(frameon=False, loc="upper left", fontsize=6.5); ax.grid(axis="y", alpha=0.5)

    # (c) Real Thessaly +3d Crop Showing M4c Receding-Flood Recovery vs M3 Optical Domination
    ax = axes[2]
    m3, s3 = _load_seed42("M3_Harmonic_EdgeDAG_FFT")
    m4c, s4c = _load_seed42("M4c_HydroFloodNet_V5")
    with np.load(WORKSPACE_ROOT / "data/processed_v2/wall_to_wall/W2W_Crop_Thessaly_EMSR692.npz") as zv2, np.load(WORKSPACE_ROOT / "data/processed_v5/wall_to_wall/W2W_Crop_Thessaly_EMSR692.npz") as zv5:
        sl = (slice(1024, 1536), slice(1024, 1536))
        z2s = {k: zv2[k][..., sl[0], sl[1]] for k in ["s1_post", "s2_post", "s2_valid_mask", "s2_cloud_prob", "covariates_v2", "emsr_flood_mask", "jrc_perm_water"]}
        z5s = {k: (zv5[k][sl] if zv5[k].ndim == 2 else zv5[k]) for k in ["z_VV", "z_VH", "delta_VV_harm", "beta0_VV", "A_VV", "sigma_tilde_VV", "n_obs_same", "S_arid_playa", "cold_start_flag"]}
    p3 = predict_v5_tiled_scene(m3, "harmonic10", z2s["s1_post"], z2s["s2_post"], z2s["s2_valid_mask"], z2s["s2_cloud_prob"], z2s["covariates_v2"], z5s, 3.0, DEVICE, False, s3["T_mm"]) >= 0.50
    p4c = predict_m4c_tiled(m4c, z2s["s1_post"], z2s["s2_post"], z2s["s2_valid_mask"], z2s["s2_cloud_prob"], z2s["covariates_v2"], z5s, 3.0, DEVICE, False, s4c["T_mm"]) >= 0.50
    gt = z2s["emsr_flood_mask"] == 1; val = (z2s["emsr_flood_mask"] >= 0) & (z2s["jrc_perm_water"] == 0)
    rgb = make_confusion_rgba(p4c, gt, val, z2s["jrc_perm_water"], z2s["covariates_v2"][COV_V2_IDX["elevation_m"]])
    # Highlight pixels recovered by M4c that M3 missed (receded in +3d S2) in bright cyan contour
    recov = val & gt & p4c & (~p3)
    ax.imshow(rgb)
    if recov.any():
        ax.contour(recov.astype(float), levels=[0.5], colors=["#00D4FF"], linewidths=0.55)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("(c) Thessaly +3d MM: M4c (Cyan = Recovered vs M3)", loc="left", color=PAL["navy"])

    del m3, m4c
    torch.cuda.empty_cache()
    save_v5_pdf(fig, "Fig08.pdf")


if __name__ == "__main__":
    make_fig04_ood113_ablation()
    make_fig05_fig06_ood_spatial()
    make_fig07_dag_fft()
    make_fig08_async_recession()
    print("[FIG-OOD-MECH] Generated Fig04.pdf, Fig05.pdf, Fig06.pdf, Fig07.pdf, Fig08.pdf", flush=True)
