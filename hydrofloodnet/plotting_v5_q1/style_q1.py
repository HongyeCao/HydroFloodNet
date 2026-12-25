"""Publication-Grade Q1 Visual Style, Cartography Helpers, Seamless Tiled Inference & 300-DPI QC."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Tuple

import fitz  # PyMuPDF
import matplotlib as mpl
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, ListedColormap

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
FIG_V5_DIR = WORKSPACE_ROOT / "outputs" / "figures_v5"
TABLES_DIR = WORKSPACE_ROOT / "outputs" / "tables"

# Cohesive low-fatigue Scientific-Blue / NPG palette
PAL = {
    "navy": "#1B365D",       # primary flagship (HydroFloodNet Full)
    "steel": "#2B5B84",      # secondary proposed (DAG / rFFT / M4b)
    "cerulean": "#3B7EA1",   # accent / harmonic physics / TP flood
    "sky": "#7FB3D5",        # light accent / permanent water
    "ice": "#F4F7FB",        # subtle card background
    "ice_edge": "#C5D5E6",   # card border
    "slate": "#64748B",      # neutral comparator
    "slate_lt": "#CBD5E1",   # gridline / muted axis
    "charcoal": "#1E293B",   # text
    "terra": "#C85A32",      # commission FP / cloud shock / arid failure
    "ochre": "#D97706",      # omission FN / warning
    "teal": "#2A7B76",       # foundation model (DOFA) / ADFI
    "plum": "#6B4C7A",       # secondary baseline (ConvNeXt)
    "cyan_hi": "#00B4D8",    # high-contrast recovered floodwater contour
    "white": "#FFFFFF",
}

CMAP_BLUE_SEQ = LinearSegmentedColormap.from_list("sci_blue", ["#F4F7FB", "#A6CBE3", "#3B7EA1", "#1B365D"])
CMAP_DIV_BLUE_TERRA = LinearSegmentedColormap.from_list("sci_div", ["#1B365D", "#3B7EA1", "#F8FAFC", "#E39B7E", "#C85A32"])
CMAP_MAGMA_BLUE = LinearSegmentedColormap.from_list("sci_heat", ["#F8FAFC", "#C9DFEE", "#4F8FBA", "#1B365D", "#C85A32"])


def apply_q1_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8.5,
        "axes.titlesize": 9.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.4,
        "xtick.labelsize": 7.6,
        "ytick.labelsize": 7.6,
        "legend.fontsize": 7.3,
        "axes.edgecolor": "#475569",
        "axes.linewidth": 0.75,
        "axes.facecolor": "white",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "grid.color": "#DCE4EE",
        "grid.linewidth": 0.55,
        "grid.linestyle": "--",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def save_q1_pdf(fig: plt.Figure, filename: str, dpi: int = 330) -> Path:
    FIG_V5_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_V5_DIR / filename
    tmp = out.with_suffix(".tmp.pdf")
    fig.savefig(tmp, format="pdf", dpi=dpi, bbox_inches="tight", pad_inches=0.14, facecolor="white")
    plt.close(fig)
    os.replace(tmp, out)
    return out


def compute_hillshade(elev_m: np.ndarray, azimuth_deg: float = 315.0, altitude_deg: float = 45.0, z_factor: float = 2.6) -> np.ndarray:
    dy, dx = np.gradient(elev_m.astype(np.float32) * z_factor, 10.0)
    slope = np.pi / 2.0 - np.arctan(np.hypot(dx, dy))
    aspect = np.arctan2(-dx, dy)
    az = np.deg2rad(azimuth_deg)
    alt = np.deg2rad(altitude_deg)
    hs = np.sin(alt) * np.sin(slope) + np.cos(alt) * np.cos(slope) * np.cos(az - aspect)
    return np.clip(0.56 + 0.44 * hs, 0.0, 1.0)


def make_s2_rgb(s2_13: np.ndarray, bright: float = 3.1) -> np.ndarray:
    rgb = np.stack([s2_13[3], s2_13[2], s2_13[1]], axis=-1).astype(np.float32)
    return np.clip(rgb * bright, 0.0, 1.0)


def make_s2_rgb_adaptive(s2_13: np.ndarray, cloud_prob: np.ndarray | None = None) -> np.ndarray:
    """Natural-color Sentinel-2 RGB preserving cloud texture (never blank white or color-cast!)."""
    rgb = np.stack([s2_13[3], s2_13[2], s2_13[1]], axis=-1).astype(np.float32)
    finite = np.isfinite(rgb)
    if not finite.any():
        return np.full(rgb.shape, 0.85, dtype=np.float32)
    # Use a physically anchored reflectance ceiling so thick clouds remain neutral cool-gray/white
    p99 = float(np.percentile(rgb[finite], 99.0))
    hi = max(0.38, min(1.05, p99 * 1.04))
    out = np.clip((rgb - 0.02) / (hi - 0.02 + 1e-6), 0.0, 1.0)
    out = np.power(out, 0.85)
    # Desaturate bright clouds gently toward soft silver-gray so they never look magenta or pure page-white
    lum = out.mean(axis=-1, keepdims=True)
    if cloud_prob is not None:
        cld = np.clip(cloud_prob.astype(np.float32), 0.0, 1.0)[..., None]
        gray_cld = np.clip(lum * 0.88 + 0.04, 0.0, 0.94)
        out = (1.0 - 0.65 * cld) * out + (0.65 * cld) * gray_cld
    return np.clip(out, 0.0, 1.0)


def make_s1_vv_rgb(s1_2: np.ndarray, vmin: float = -24.0, vmax: float = -4.0) -> np.ndarray:
    vv = np.clip((s1_2[0].astype(np.float32) - vmin) / (vmax - vmin), 0.0, 1.0)
    return np.stack([vv * 0.90, vv * 0.95, np.clip(vv * 1.04, 0.0, 1.0)], axis=-1)


def make_confusion_rgba(pred: np.ndarray, gt: np.ndarray, valid: np.ndarray, jrc: np.ndarray, elev: np.ndarray) -> np.ndarray:
    hs = compute_hillshade(elev)
    base = np.stack([hs * 0.94, hs * 0.96, hs * 0.98], axis=-1)
    tp = valid & pred & gt
    fp = valid & pred & (~gt)
    fn = valid & (~pred) & gt
    pw = jrc > 0

    def _blend(mask: np.ndarray, hex_col: str, alpha: float = 0.84) -> None:
        rgb = np.array(mpl.colors.to_rgb(hex_col), dtype=np.float32)
        base[mask] = (1.0 - alpha) * base[mask] + alpha * rgb

    _blend(pw, PAL["sky"], 0.72)
    _blend(tp, PAL["steel"], 0.87)
    _blend(fn, PAL["ochre"], 0.88)
    _blend(fp, PAL["terra"], 0.90)
    return np.clip(base, 0.0, 1.0)


def add_scalebar(ax: plt.Axes, img_w_px: int, px_size_m: float, bar_km: float = 1.0, loc: str = "bl", dark_bg: bool = False) -> None:
    """Draw a clean cartographic scalebar on an image axis."""
    bar_px = (bar_km * 1000.0) / px_size_m
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    h_px = abs(ylim[0] - ylim[1])
    w_px = abs(xlim[1] - xlim[0])
    pad_x = w_px * 0.05
    pad_y = h_px * 0.07
    if loc == "bl":
        x0 = xlim[0] + pad_x
        y0 = max(ylim) - pad_y
    else:
        x0 = xlim[1] - pad_x - bar_px
        y0 = max(ylim) - pad_y
    fg = "white" if dark_bg else "#1E293B"
    bg = "#0F172A" if dark_bg else "white"
    # Backing pill
    rect = mpatches.FancyBboxPatch(
        (x0 - w_px * 0.02, y0 - h_px * 0.055),
        bar_px + w_px * 0.04,
        h_px * 0.08,
        boxstyle="round,pad=0.0,rounding_size=2",
        facecolor=bg,
        edgecolor="none",
        alpha=0.78,
        zorder=8,
    )
    ax.add_patch(rect)
    ax.plot([x0, x0 + bar_px], [y0, y0], color=fg, lw=2.0, solid_capstyle="butt", zorder=9)
    lbl = f"{bar_km:g} km" if bar_km >= 1.0 else f"{int(bar_km * 1000)} m"
    ax.text(x0 + bar_px / 2.0, y0 - h_px * 0.015, lbl, ha="center", va="bottom", fontsize=6.2, fontweight="bold", color=fg, zorder=10)


def add_coord_tag(ax: plt.Axes, text: str, loc: str = "tl", dark_bg: bool = False) -> None:
    fg = "white" if dark_bg else "#1E293B"
    bg = "#0F172A" if dark_bg else "white"
    x = 0.03 if "l" in loc else 0.97
    y = 0.96 if "t" in loc else 0.04
    ha = "left" if "l" in loc else "right"
    va = "top" if "t" in loc else "bottom"
    ax.text(
        x, y, text, transform=ax.transAxes, ha=ha, va=va, fontsize=6.0, fontweight="bold", color=fg,
        bbox=dict(boxstyle="round,pad=0.22", facecolor=bg, edgecolor="none", alpha=0.78), zorder=10,
    )


def qc_all_v5_pdfs(pdf_dir: Path = FIG_V5_DIR) -> List[Dict[str, object]]:
    results = []
    for p in sorted(pdf_dir.glob("*.pdf")):
        doc = fitz.open(p)
        page = doc[0]
        fonts = page.get_fonts(full=True)
        type3 = [f for f in fonts if "Type3" in str(f[2]) or "type3" in str(f[2]).lower()]
        pix = page.get_pixmap(dpi=300, alpha=False)
        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
        b_top = int((img[:8, :, :] < 248).any(axis=-1).sum())
        b_bot = int((img[-8:, :, :] < 248).any(axis=-1).sum())
        b_lft = int((img[:, :8, :] < 248).any(axis=-1).sum())
        b_rgt = int((img[:, -8:, :] < 248).any(axis=-1).sum())
        border_ink = b_top + b_bot + b_lft + b_rgt
        w_in, h_in = page.rect.width / 72.0, page.rect.height / 72.0
        doc.close()
        ok = (len(type3) == 0) and (border_ink == 0)
        results.append({
            "file": p.name, "size_kb": round(p.stat().st_size / 1024.0, 1),
            "width_in": round(w_in, 2), "height_in": round(h_in, 2),
            "n_fonts": len(fonts), "type3_fonts": len(type3),
            "border_ink_px": border_ink, "status": "PASS" if ok else "FAIL",
        })
    return results
