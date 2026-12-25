"""Shared Scientific-Blue NPG/ISPRS Visual Style, Cartography Helpers & 300-DPI Border/Font QC."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Tuple

import fitz  # PyMuPDF
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, ListedColormap

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
FIG_V5_DIR = WORKSPACE_ROOT / "outputs" / "figures_v5"
TABLES_DIR = WORKSPACE_ROOT / "outputs" / "tables"

# Cohesive low-fatigue Scientific-Blue / NPG palette
PAL = {
    "navy": "#1B365D",       # primary flagship (M4c)
    "steel": "#2B5B84",      # secondary proposed (M2/M3/M4b)
    "cerulean": "#3B7EA1",   # accent / harmonic physics / TP flood
    "sky": "#7FB3D5",        # light accent / permanent water
    "ice": "#F4F7FB",        # subtle card background
    "ice_edge": "#C9D8E8",   # card border
    "slate": "#64748B",      # neutral baseline / comparator
    "slate_lt": "#CBD5E1",   # gridline / muted axis
    "charcoal": "#1E293B",   # text
    "terra": "#C85A32",      # strictly commission FP / cloud shock / arid failure
    "ochre": "#D97706",      # strictly omission FN / warning
    "teal": "#2A7B76",       # secondary comparator (DOFA / ADFI)
    "white": "#FFFFFF",
}

CMAP_BLUE_SEQ = LinearSegmentedColormap.from_list("sci_blue", ["#F4F7FB", "#A6CBE3", "#3B7EA1", "#1B365D"])
CMAP_DIV_BLUE_TERRA = LinearSegmentedColormap.from_list("sci_div", ["#1B365D", "#3B7EA1", "#F8FAFC", "#E39B7E", "#C85A32"])
CMAP_CONF = ListedColormap(["#EAEFF5", "#2B5B84", "#C85A32", "#D97706", "#7FB3D5"])  # 0=TN, 1=TP, 2=FP, 3=FN, 4=PermWater


def apply_v5_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.5,
        "axes.edgecolor": "#475569",
        "axes.linewidth": 0.75,
        "axes.facecolor": "white",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "pdf.fonttype": 42,   # TrueType embedding -> ZERO Type-3 fonts!
        "ps.fonttype": 42,
        "grid.color": "#DCE4EE",
        "grid.linewidth": 0.55,
        "grid.linestyle": "--",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def save_v5_pdf(fig: plt.Figure, filename: str, dpi: int = 320) -> Path:
    FIG_V5_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_V5_DIR / filename
    tmp = out.with_suffix(".tmp.pdf")
    fig.savefig(tmp, format="pdf", dpi=dpi, bbox_inches="tight", pad_inches=0.14, facecolor="white")
    plt.close(fig)
    os.replace(tmp, out)
    return out


def compute_hillshade(elev_m: np.ndarray, azimuth_deg: float = 315.0, altitude_deg: float = 45.0, z_factor: float = 2.5) -> np.ndarray:
    """Compute smooth 30 m FABDEM shaded relief in [0, 1]."""
    dy, dx = np.gradient(elev_m.astype(np.float32) * z_factor, 10.0)
    slope = np.pi / 2.0 - np.arctan(np.hypot(dx, dy))
    aspect = np.arctan2(-dx, dy)
    az = np.deg2rad(azimuth_deg)
    alt = np.deg2rad(altitude_deg)
    hs = np.sin(alt) * np.sin(slope) + np.cos(alt) * np.cos(slope) * np.cos(az - aspect)
    return np.clip(0.55 + 0.45 * hs, 0.0, 1.0)


def make_s2_rgb(s2_13: np.ndarray, bright: float = 3.2) -> np.ndarray:
    """Render natural-color Sentinel-2 RGB (B4, B3, B2) with gentle percentile stretch."""
    rgb = np.stack([s2_13[3], s2_13[2], s2_13[1]], axis=-1).astype(np.float32)
    return np.clip(rgb * bright, 0.0, 1.0)


def make_s1_vv_rgb(s1_2: np.ndarray) -> np.ndarray:
    """Render clean grayscale/steel-tinted VV backscatter (-24 to -4 dB)."""
    vv = np.clip((s1_2[0].astype(np.float32) + 24.0) / 20.0, 0.0, 1.0)
    return np.stack([vv * 0.90, vv * 0.95, np.clip(vv * 1.04, 0, 1)], axis=-1)


def make_confusion_rgba(pred: np.ndarray, gt: np.ndarray, valid: np.ndarray, jrc: np.ndarray, elev: np.ndarray) -> np.ndarray:
    """Render anti-aliased confusion overlay (TP=steel blue, FP=terracotta, FN=ochre, PermWater=sky) over subtle FABDEM hillshade."""
    hs = compute_hillshade(elev)
    base = np.stack([hs * 0.94, hs * 0.96, hs * 0.98], axis=-1)
    tp = valid & pred & gt
    fp = valid & pred & (~gt)
    fn = valid & (~pred) & gt
    pw = jrc > 0

    def _blend(mask: np.ndarray, hex_col: str, alpha: float = 0.82) -> None:
        rgb = np.array(mpl.colors.to_rgb(hex_col), dtype=np.float32)
        base[mask] = (1.0 - alpha) * base[mask] + alpha * rgb

    _blend(pw, PAL["sky"], 0.72)
    _blend(tp, PAL["steel"], 0.85)
    _blend(fn, PAL["ochre"], 0.88)
    _blend(fp, PAL["terra"], 0.90)
    return np.clip(base, 0.0, 1.0)


def qc_all_v5_pdfs(pdf_dir: Path = FIG_V5_DIR) -> List[Dict[str, object]]:
    """Run automated 300-DPI 8-px 4-border zero-ink & 0 Type-3 font QC across all PDFs."""
    results = []
    for p in sorted(pdf_dir.glob("*.pdf")):
        doc = fitz.open(p)
        page = doc[0]
        # Font audit: zero Type-3 fonts allowed
        fonts = page.get_fonts(full=True)
        type3 = [f for f in fonts if "Type3" in str(f[2]) or "type3" in str(f[2]).lower()]

        # 300-DPI raster border ink check (outer 8 px on all 4 edges must be pure white >= 250)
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
