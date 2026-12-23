"""Nature / NPG High-Impact Scientific Visual Engine (Stage V4-4A).

Strict Aesthetic & Print Rules:
  - NO Morandi colors! Authentic Nature Publishing Group (NPG) colorblind-safe palette
    on pure crisp white (#FFFFFF) backgrounds.
  - Embedded TrueType Times New Roman (`pdf.fonttype = 42`, zero Type 3 fonts),
    400 DPI embedded rasters, thin 0.6 pt charcoal axes (#1E293B), despined analytical
    panels, bold panel tags, and guaranteed Scaled Min @ 190 mm >= 6.8 pt.
  - Authoritative spatial confusion palette over high-albedo (#F6F8FA–#D5DCE6)
    multi-azimuth FABDEM relief:
      Temporary Flood TP = Deep Royal Cobalt (#1D5FA7)
      Permanent Water (JRC >= 80%) = Crisp Sky Cyan (#38BDF8)
      Commission FP = Vivid NPG Vermilion (#E64B35)
      Omission FN = High-Contrast Amber (#F59E0B)
      GFM Excluded Blind-Spot = Crisp Slate Diagonal Hatch (#64748B, alpha 0.25)
  - Physically anchored [-24, -4] dB Bi-Temporal SAR RGB (R = Post, G = B = Pre).
  - Fast cached 3-seed frozen model inference across OOD-113 chips, External E7, and W2W.
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.font_manager as fm
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap
from scipy.ndimage import binary_dilation, binary_erosion, gaussian_filter, median_filter

WORKSPACE_ROOT = Path("/mnt/e/rse_hydro_flood_mapping")
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from scripts.models_v2 import COV_V2_IDX
from scripts.v2_08_train_benchmark import apply_cloud_filter
from scripts.v4_3_03_eval_external_e7 import load_frozen_model, predict_e7_scene_prob
from scripts.v4_3_05_w2w_latency_audit import run_batched_81tile_inference

FIG_DIR = WORKSPACE_ROOT / "outputs" / "figures"
TABLES_DIR = WORKSPACE_ROOT / "outputs" / "tables"
PROC_V2_DIR = WORKSPACE_ROOT / "data" / "processed_v2"
W2W_DIR = PROC_V2_DIR / "wall_to_wall"
EXT_E7_DIR = WORKSPACE_ROOT / "data" / "external_e7"
JRC_CACHE_DIR = PROC_V2_DIR / "jrc_occurrence_cache"
ADFI_CACHE_DIR = PROC_V2_DIR / "adfi_s1_stats_cache"
AUX_DIR = PROC_V2_DIR / "fig_aux"
MANIFEST_JSON = TABLES_DIR / "v4_3_frozen_models_manifest.json"
PRED_CACHE_V4 = Path(os.environ.get("FAST_CACHE_DIR", "/tmp/rse_flood_fastcache")) / "v4_4a_preds"

NATURAL_EARTH_SHP = Path(
    "/home/hong1233718/miniconda3/envs/rse_flood/lib/python3.11/site-packages/"
    "pyogrio/tests/fixtures/naturalearth_lowres/naturalearth_lowres.shp"
)

# ---------------------------------------------------------------------------
# Authentic Nature Publishing Group (NPG) Colorblind-Safe Palette (ZERO Morandi)
# ---------------------------------------------------------------------------
NPG_NAVY = "#3C5488"       # HydroFloodNet (Primary)
NPG_VERMILION = "#E64B35"  # SegFormer-B2 / Commission FP
NPG_TEAL = "#00A087"       # ConvNeXt-UPerNet
NPG_CERULEAN = "#4DBBD5"   # Ablation / G0-G3 / ResUNet-34
NPG_SALMON = "#F39B7F"     # DOFA (117M)
NPG_OCHRE = "#E18727"      # Optical-Only (S2-Only / MNDWI)
NPG_UMBER = "#7E6148"      # SAR-ADFI+HAND / Classical
NPG_SLATE = "#8491B4"      # Unconditional / Secondary
NPG_DARK_BLUE = "#1D3557"  # Deep accent
NPG_GREEN_DARK = "#00796B" # Secondary teal accent

# Spatial Satellite Confusion Colors (over high-albedo #F6F8FA-#D5DCE6 FABDEM relief)
TP_FLOOD_HEX = "#1D5FA7"     # Deep Royal Cobalt — Temporary Flood TP
PERM_WATER_HEX = "#38BDF8"   # Crisp Sky Cyan — Reference Permanent Water (JRC >= 80%)
FP_COMM_HEX = "#E64B35"      # Vivid NPG Vermilion — Commission FP
FN_OMIS_HEX = "#F59E0B"      # High-Contrast Amber — Omission FN
GFM_EXCL_HEX = "#64748B"     # Slate — GFM Excluded Blind-Spot Hatch & Contour
CLOUD_MASK_HEX = "#FFFFFF"   # Crisp translucent white for clouds
NODATA_HEX = "#F1F5F9"       # Neutral light silver-gray for NoData / out-of-swath wedges

CHARCOAL = "#1E293B"
INK_DARK = "#0F172A"
INK_MID = "#334155"
GRID_CRISP = "#E2E8F0"


def _hex_to_rgb01(hex_str: str) -> np.ndarray:
    return np.array(mcolors.to_rgb(hex_str), dtype=np.float32)

# Clean Academic Display Names (ZERO raw code identifiers!)
MODEL_DISPLAY: Dict[str, str] = {
    "Ours_Full": "HydroFloodNet",
    "Ours_Full_Published": "HydroFloodNet",
    "Ours_A3": "No-Graph Base",
    "G0_NoGraph": "No-Graph Base",
    "G1_Unconditional_U1": "Unconditional (U = 1)",
    "G2_VisibilityOnly": "Visibility-Only Gate",
    "G3_VarianceOnly": "Variance-Only Gate",
    "G4_Full_Reliability": "Reliability-Gated Graph",
    "T1_Isotropic_Graph": "Isotropic Graph",
    "T2_Permuted_D8": "Permuted D8 Control",
    "T3_NoFlatMask": "No Flat/Coastal Mask",
    "Ref_Matched_A3": "Matched Dual-Gate Base",
    "E4_No_Gates": "No Microwave Gates",
    "E4_Sand_Only": "Sand Gate Only",
    "E4_Canopy_Only": "Canopy Gate Only",
    "E5_RawSigma0": "Raw Sigma-0",
    "E5_NoWindAug": "No Wind-Aug",
    "E5_RandomDBJitter": "Random dB Jitter",
    "D2_SegFormer_B2": "SegFormer-B2",
    "D3_ConvNeXt_UPerNet": "ConvNeXt-UPerNet",
    "D1_ResUNet_Pre": "ResUNet-34",
    "D4_RS_Foundation": "DOFA (117M)",
    "V2_M0_SAR": "SAR-Only UNet",
    "Opt2_S2_SegFormer_B2": "S2-Only SegFormer",
    "Opt2_S2_ConvNeXt_UPerNet": "S2-Only ConvNeXt",
    "Opt1_MNDWI_Thresh": "S2 MNDWI Threshold",
    "SAR_ADFI_CD_HAND": "SAR-ADFI + HAND",
    "SAR_ADFI_CD": "SAR-ADFI",
    "SAR_ADFI_PublishedDefault": "SAR-ADFI (Default)",
    "B2_BiTemp_CD": "Bi-Temp SAR CD",
    "B1_Otsu_HAND": "Otsu + HAND",
    "B3_CEMS_GFM": "Copernicus GFM",
    "Pretrain_Scratch_0Weak": "Scratch (0 Weak)",
    "Pretrain_Unfiltered_2093Weak": "All-Weak (2,093)",
    "Pretrain_Cleanlab_2036Weak": "Cleanlab-Weak (2,036)",
}

MODEL_COLORS: Dict[str, str] = {
    "HydroFloodNet": NPG_NAVY,
    "Ours_Full": NPG_NAVY,
    "Ours_Full_Published": NPG_NAVY,
    "SegFormer-B2": NPG_VERMILION,
    "D2_SegFormer_B2": NPG_VERMILION,
    "ConvNeXt-UPerNet": NPG_TEAL,
    "D3_ConvNeXt_UPerNet": NPG_TEAL,
    "ResUNet-34": NPG_CERULEAN,
    "D1_ResUNet_Pre": NPG_CERULEAN,
    "No-Graph Base": NPG_CERULEAN,
    "G0_NoGraph": NPG_CERULEAN,
    "Ours_A3": NPG_CERULEAN,
    "Variance-Only Gate": NPG_TEAL,
    "G3_VarianceOnly": NPG_TEAL,
    "Reliability-Gated Graph": NPG_NAVY,
    "G4_Full_Reliability": NPG_NAVY,
    "Visibility-Only Gate": NPG_CERULEAN,
    "G2_VisibilityOnly": NPG_CERULEAN,
    "Unconditional (U = 1)": NPG_SLATE,
    "G1_Unconditional_U1": NPG_SLATE,
    "DOFA (117M)": NPG_SALMON,
    "D4_RS_Foundation": NPG_SALMON,
    "S2-Only SegFormer": NPG_OCHRE,
    "Opt2_S2_SegFormer_B2": NPG_OCHRE,
    "S2-Only ConvNeXt": "#C96A1B",
    "Opt2_S2_ConvNeXt_UPerNet": "#C96A1B",
    "S2 MNDWI Threshold": "#B45309",
    "Opt1_MNDWI_Thresh": "#B45309",
    "SAR-ADFI + HAND": NPG_UMBER,
    "SAR_ADFI_CD_HAND": NPG_UMBER,
    "Bi-Temp SAR CD": "#9A7B5C",
    "B2_BiTemp_CD": "#9A7B5C",
    "Otsu + HAND": "#A8A29E",
    "B1_Otsu_HAND": "#A8A29E",
    "Copernicus GFM": "#1E293B",
    "B3_CEMS_GFM": "#1E293B",
    "Sand Gate Only": NPG_NAVY,
    "E4_Sand_Only": NPG_NAVY,
    "No Microwave Gates": NPG_VERMILION,
    "E4_No_Gates": NPG_VERMILION,
    "Canopy Gate Only": NPG_OCHRE,
    "E4_Canopy_Only": NPG_OCHRE,
    "Matched Dual-Gate Base": NPG_TEAL,
    "Ref_Matched_A3": NPG_TEAL,
    "Isotropic Graph": NPG_SLATE,
    "T1_Isotropic_Graph": NPG_SLATE,
    "Permuted D8 Control": NPG_OCHRE,
    "T2_Permuted_D8": NPG_OCHRE,
    "No Flat/Coastal Mask": NPG_VERMILION,
    "T3_NoFlatMask": NPG_VERMILION,
    "SAR-Only UNet": NPG_SLATE,
    "SAR-Only ConvNeXt": NPG_SLATE,
    "V2_M0_SAR": NPG_SLATE,
}

# Crisp NPG-aligned perceptual colormaps
CMAP_NPG_DIV = LinearSegmentedColormap.from_list(
    "npg_div", ["#E64B35", "#F7A593", "#FFFFFF", "#7DC4D9", "#3C5488"]
)
CMAP_UOBS = LinearSegmentedColormap.from_list(
    "npg_uobs", ["#F8FAFC", "#B8E1EE", "#4DBBD5", "#3C5488", "#1B2A4A"]
)
CMAP_ZSCORE = LinearSegmentedColormap.from_list(
    "npg_zscore", ["#1D5FA7", "#4DBBD5", "#F8FAFC", "#F39B7F", "#E64B35"]
)
CMAP_HEAT_SEQ = LinearSegmentedColormap.from_list(
    "npg_seq", ["#F8FAFC", "#CBE9F0", "#4DBBD5", "#00A087", "#1D4E56"]
)

_FONTS_INIT = False


def setup_nature_style(base_pt: float = 8.5) -> None:
    """Register Times New Roman TrueType and configure strict Nature / NPG matplotlib rcParams."""
    global _FONTS_INIT
    if not _FONTS_INIT:
        win_fonts = Path("/mnt/c/Windows/Fonts")
        for fname in ("times.ttf", "timesbd.ttf", "timesi.ttf", "timesbi.ttf"):
            fpath = win_fonts / fname
            if fpath.exists():
                fm.fontManager.addfont(str(fpath))
        _FONTS_INIT = True

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.edgecolor": CHARCOAL,
            "axes.linewidth": 0.6,
            "axes.labelcolor": INK_DARK,
            "axes.titlesize": base_pt + 0.6,
            "axes.labelsize": base_pt,
            "xtick.labelsize": base_pt - 0.6,
            "ytick.labelsize": base_pt - 0.6,
            "xtick.color": CHARCOAL,
            "ytick.color": CHARCOAL,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 2.8,
            "ytick.major.size": 2.8,
            "legend.fontsize": base_pt - 0.6,
            "legend.frameon": True,
            "legend.facecolor": "#FFFFFF",
            "legend.edgecolor": "#CBD5E1",
            "legend.framealpha": 0.94,
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "savefig.facecolor": "#FFFFFF",
            "savefig.dpi": 400,
        }
    )


def despine_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.6)
    ax.spines["bottom"].set_linewidth(0.6)
    ax.spines["left"].set_color(CHARCOAL)
    ax.spines["bottom"].set_color(CHARCOAL)


def add_panel_tag(ax: plt.Axes, tag: str, x: float = -0.02, y: float = 1.04, fontsize: float = 10.5, inside: bool = False) -> None:
    """Add bold Nature-style panel tag ('a', 'b', ...)."""
    if inside:
        ax.text(
            0.025, 0.97, tag, transform=ax.transAxes, ha="left", va="top",
            fontsize=fontsize, fontweight="bold", color=INK_DARK,
            bbox=dict(boxstyle="round,pad=0.18", facecolor="#FFFFFF", edgecolor="#CBD5E1", linewidth=0.5, alpha=0.92),
            zorder=20,
        )
    else:
        ax.text(x, y, tag, transform=ax.transAxes, ha="left", va="bottom", fontsize=fontsize, fontweight="bold", color=INK_DARK)


def save_nature_pdf(fig: plt.Figure, out_path: Path, dpi: int = 400, pad_inches: float = 0.13) -> Path:
    """Atomic crisp vector PDF export with >=400 DPI embedded rasters and guaranteed white outer margins."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.stem + ".tmp.pdf")
    fig.savefig(tmp, format="pdf", dpi=dpi, bbox_inches="tight", pad_inches=max(float(pad_inches), 0.10), facecolor="white")
    os.replace(tmp, out_path)
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Crisp High-Albedo Relief, Physically Anchored SAR & Dual-Task Confusion Maps
# ---------------------------------------------------------------------------

def compute_high_albedo_hillshade(elev_m: np.ndarray, pixel_m: float = 10.0) -> np.ndarray:
    """Crisp high-albedo (#D5DCE6 to #F6F8FA) multi-azimuth FABDEM relief underlay."""
    z = np.asarray(elev_m, dtype=np.float32)
    z = np.where(np.isfinite(z), z, np.nanmedian(z) if np.isfinite(z).any() else 0.0)
    zs = gaussian_filter(z, sigma=1.1)
    iqr = float(np.percentile(zs, 95) - np.percentile(zs, 5))
    zf = 7.5 if iqr < 4.0 else (4.0 if iqr < 15.0 else (2.0 if iqr < 60.0 else 1.0))
    dy, dx = np.gradient(zs * zf, float(pixel_m))
    slope = np.arctan(np.hypot(dx, dy))
    aspect = np.arctan2(-dx, dy)
    alt = math.radians(40.0)
    hs = np.zeros_like(zs, dtype=np.float32)
    for az_d, w in [(315.0, 0.45), (270.0, 0.25), (45.0, 0.20), (135.0, 0.10)]:
        az = math.radians(az_d)
        hs += w * np.clip(np.sin(alt) * np.cos(slope) + np.cos(alt) * np.sin(slope) * np.cos(az - aspect), 0.0, 1.0)
    p2, p98 = np.percentile(hs, [2, 98])
    hsn = np.clip((hs - p2) / max(p98 - p2, 1e-4), 0.0, 1.0)
    # Map strictly to #D5DCE6 (0.835, 0.863, 0.902) .. #F6F8FA (0.965, 0.973, 0.980)
    lo = np.array([0.835, 0.863, 0.902], dtype=np.float32)
    hi = np.array([0.965, 0.973, 0.980], dtype=np.float32)
    return (lo[None, None, :] + hsn[:, :, None] * (hi - lo)[None, None, :]).astype(np.float32)


def make_bitemp_sar_rgb(
    vv_pre: np.ndarray,
    vv_post: np.ndarray,
    vmin: float = -24.0,
    vmax: float = -4.0,
    valid_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Physically anchored [-24, -4] dB composite: R = Post, G = B = Pre.
    Dry invariant land -> neutral silver-gray; flood drop -> crisp cyan-blue; brightening -> coral-red.
    Out-of-swath / invalid SAR pixels render cleanly as neutral silver-gray (#F1F5F9)."""
    pre = np.asarray(vv_pre, dtype=np.float32)
    post = np.asarray(vv_post, dtype=np.float32)
    inv = (
        (~np.isfinite(pre))
        | (~np.isfinite(post))
        | (np.abs(pre) < 1e-3)
        | (np.abs(post) < 1e-3)
        | (pre < -38.0)
        | (post < -38.0)
        | (pre > 5.0)
        | (post > 5.0)
    )
    if valid_mask is not None:
        inv = inv | (np.asarray(valid_mask) <= 0)
    r = np.clip((np.where(inv, vmin, post) - vmin) / (vmax - vmin), 0.0, 1.0)
    gb = np.clip((np.where(inv, vmin, pre) - vmin) / (vmax - vmin), 0.0, 1.0)
    rgb = np.power(np.stack([r, gb, gb], axis=-1), 0.96)
    rgb[inv] = _hex_to_rgb01(NODATA_HEX)
    return np.clip(rgb, 0.0, 1.0).astype(np.float32)


def make_s2_true_color(s2: np.ndarray, cloud_prob: Optional[np.ndarray] = None, valid_mask: Optional[np.ndarray] = None) -> np.ndarray:
    """Clean Sentinel-2 True-Color (B4, B3, B2) reflectance stretch with clean NoData silver masking."""
    rgb = np.stack([s2[3], s2[2], s2[1]], axis=-1).astype(np.float32)
    finite_nz = np.isfinite(rgb).all(axis=-1) & ((rgb > 1e-4).any(axis=-1))
    m = finite_nz & ((valid_mask > 0) if valid_mask is not None else True)
    ref_m = (m & (cloud_prob < 0.45)) if (cloud_prob is not None and (m & (cloud_prob < 0.45)).sum() > 200) else m
    if ref_m.any():
        lo = np.minimum(np.percentile(rgb[ref_m], 2.0, axis=0), 0.04)
        hi = np.maximum(np.percentile(rgb[ref_m], 98.5, axis=0), 0.25)
    else:
        lo, hi = np.array([0.02, 0.02, 0.02]), np.array([0.30, 0.30, 0.30])
    out = np.power(np.clip((np.where(m[:, :, None], rgb, lo) - lo) / np.maximum(hi - lo, 1e-4), 0.0, 1.0), 0.82)
    out[~m] = _hex_to_rgb01(NODATA_HEX)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def make_s2_swir_rgb(s2: np.ndarray, valid_mask: Optional[np.ndarray] = None) -> np.ndarray:
    """SWIR-NIR-Red (B11, B8, B4) false color: water is crisp deep navy, vegetation bright emerald."""
    rgb = np.stack([s2[11], s2[7], s2[3]], axis=-1).astype(np.float32)
    m = np.isfinite(rgb).all(axis=-1) & ((valid_mask > 0) if valid_mask is not None else True)
    if m.any():
        lo = np.minimum(np.percentile(rgb[m], 2.0, axis=0), 0.03)
        hi = np.maximum(np.percentile(rgb[m], 98.5, axis=0), 0.32)
    else:
        lo, hi = np.array([0.02, 0.02, 0.02]), np.array([0.35, 0.35, 0.35])
    out = np.power(np.clip((rgb - lo) / np.maximum(hi - lo, 1e-4), 0.0, 1.0), 0.86)
    if valid_mask is not None:
        out[valid_mask <= 0] = np.array(mcolors.to_rgb(NODATA_HEX), dtype=np.float32)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def compose_dual_confusion_rgb(
    pred: np.ndarray,
    gt_water: np.ndarray,
    valid_mask: np.ndarray,
    elev_m: np.ndarray,
    perm_water: Optional[np.ndarray] = None,
    cloud_mask: Optional[np.ndarray] = None,
    pixel_m: float = 10.0,
) -> np.ndarray:
    """Render Nature/NPG Dual-Task Spatial Confusion Map over high-albedo FABDEM relief:
      - Temporary Flood TP: Deep Royal Cobalt (#1D5FA7)
      - Reference Permanent Water (JRC >= 80%): Crisp Sky Cyan (#38BDF8)
      - Commission FP (on temporary domain): Vivid NPG Vermilion (#E64B35)
      - Omission FN (on temporary domain): High-Contrast Amber (#F59E0B)
      - Invalid / NoData: Neutral Light Silver (#EEF2F6)
    """
    base = compute_high_albedo_hillshade(elev_m, pixel_m=pixel_m)
    rgb = base.copy()

    c_tp = np.array(mcolors.to_rgb(TP_FLOOD_HEX), dtype=np.float32)
    c_pm = np.array(mcolors.to_rgb(PERM_WATER_HEX), dtype=np.float32)
    c_fp = np.array(mcolors.to_rgb(FP_COMM_HEX), dtype=np.float32)
    c_fn = np.array(mcolors.to_rgb(FN_OMIS_HEX), dtype=np.float32)
    c_nd = np.array(mcolors.to_rgb(NODATA_HEX), dtype=np.float32)

    v = valid_mask.astype(bool)
    p = pred.astype(bool)
    y = gt_water.astype(bool)
    pm = (perm_water.astype(bool) & v) if perm_water is not None else np.zeros_like(v)
    vt = v & (~pm)

    tp = vt & p & y
    fp = vt & p & (~y)
    fn = vt & (~p) & y

    # Subtle 12% hillshade modulation on colored fills preserves micro-topographic texture
    shade = np.mean(base, axis=-1, keepdims=True)
    mod = np.clip(0.88 + 0.14 * (shade - 0.84) / 0.14, 0.86, 1.04)

    rgb[pm] = np.clip((c_pm * mod)[pm], 0.0, 1.0)
    rgb[tp] = np.clip((c_tp * mod)[tp], 0.0, 1.0)
    rgb[fn] = np.clip((c_fn * mod)[fn], 0.0, 1.0)
    rgb[fp] = np.clip((c_fp * mod)[fp], 0.0, 1.0)
    rgb[~v] = c_nd

    if cloud_mask is not None:
        cm = cloud_mask.astype(bool) & v
        if cm.any():
            rgb[cm] = 0.55 * rgb[cm] + 0.45 * np.array([1.0, 1.0, 1.0], dtype=np.float32)
    return np.clip(rgb, 0.0, 1.0).astype(np.float32)


def overlay_gfm_exclusion_hatch(
    ax: plt.Axes,
    excl_mask: np.ndarray,
    extent: Sequence[float],
    step: int = 4,
    alpha: float = 0.25,
) -> None:
    """Overlay crisp slate diagonal hatch (#64748B) as an exact in-bounds RGBA raster + thin vector boundary."""
    em = excl_mask.astype(bool)
    h, w = em.shape
    # Build crisp 45-degree diagonal stripes purely inside excl_mask (zero oversized PDF hatch tiles!)
    yy, xx = np.indices((h, w))
    period = max(8, h // 45)
    stripe = ((xx + yy) % period) < max(2, period // 4)
    rgba = np.zeros((h, w, 4), dtype=np.float32)
    r_c, g_c, b_c = mcolors.to_rgb(GFM_EXCL_HEX)
    rgba[em, 0] = r_c
    rgba[em, 1] = g_c
    rgba[em, 2] = b_c
    rgba[em, 3] = alpha * 0.45
    rgba[em & stripe, 3] = min(0.85, alpha * 1.95)
    ax.imshow(rgba, extent=extent, origin="upper", interpolation="nearest", zorder=6)

    # Subtle crisp boundary contour strictly inside bounds
    s = max(1, step if h > 800 else 2)
    em_s = em[::s, ::s].astype(np.float32)
    x0, x1, y0, y1 = extent
    xs = np.linspace(x0, x1, em_s.shape[1])
    ys = np.linspace(y1, y0, em_s.shape[0])
    ax.contour(xs, ys, em_s, levels=[0.5], colors=[GFM_EXCL_HEX], linewidths=0.55, alpha=0.72, zorder=7)


# ---------------------------------------------------------------------------
# Geographic Framing: Lat/Lon Ticks, Geodesic Scale Bars & Badges
# ---------------------------------------------------------------------------

def format_latlon_ticks(
    ax: plt.Axes,
    bounds: Sequence[float],
    show_x: bool = True,
    show_y: bool = True,
    n_ticks: int = 2,
    fontsize: float = 7.6,
    align_inward: bool = False,
) -> None:
    """Format crisp geographic coordinate ticks ('39.45°N', '22.10°E') cleanly."""
    west, south, east, north = [float(b) for b in bounds]
    if show_x:
        pad = 0.03 if align_inward else 0.18
        xs = np.linspace(west + pad * (east - west), east - pad * (east - west), n_ticks)
        ax.set_xticks(xs)
        ax.set_xticklabels([f"{abs(x):.2f}°{'E' if x >= 0 else 'W'}" for x in xs], fontsize=fontsize)
        if align_inward and n_ticks >= 2:
            xtls = ax.get_xticklabels()
            xtls[0].set_ha("left")
            xtls[-1].set_ha("right")
    else:
        ax.set_xticks([])
    if show_y:
        ys = np.linspace(south + 0.18 * (north - south), north - 0.18 * (north - south), n_ticks)
        ax.set_yticks(ys)
        ax.set_yticklabels([f"{abs(y):.2f}°{'N' if y >= 0 else 'S'}" for y in ys], fontsize=fontsize)
    else:
        ax.set_yticks([])


def add_geodesic_scalebar(
    ax: plt.Axes,
    bounds: Sequence[float],
    length_km: Optional[float] = None,
    loc: str = "lower left",
    fontsize: float = 7.4,
) -> None:
    """Draw a true WGS84 cosine-latitude geodesic scale bar."""
    west, south, east, north = [float(b) for b in bounds]
    lat_c = 0.5 * (south + north)
    width_km = abs(east - west) * 111.32 * math.cos(math.radians(lat_c))
    if length_km is None:
        raw = width_km * 0.24
        for cand in [0.5, 1.0, 2.0, 5.0, 10.0, 20.0]:
            if cand >= raw * 0.75:
                length_km = cand
                break
        else:
            length_km = 5.0
    dlon = length_km / (111.32 * max(0.1, math.cos(math.radians(lat_c))))
    dx = east - west
    dy = north - south
    if "left" in loc:
        x0 = west + 0.05 * dx
    else:
        x0 = east - 0.05 * dx - dlon
    y0 = south + (0.07 * dy if "lower" in loc else 0.88 * dy)
    bh = 0.022 * dy

    # Subtle crisp white pill backdrop
    pad_x = 0.025 * dx
    pad_y = 0.025 * dy
    ax.add_patch(
        mpatches.FancyBboxPatch(
            (x0 - pad_x, y0 - pad_y), dlon + 2 * pad_x, bh + 0.075 * dy + pad_y,
            boxstyle="round,pad=0.0", facecolor="#FFFFFF", edgecolor="#CBD5E1", linewidth=0.45, alpha=0.88, zorder=15
        )
    )
    ax.add_patch(mpatches.Rectangle((x0, y0), dlon * 0.5, bh, facecolor=INK_DARK, edgecolor=INK_DARK, linewidth=0.5, zorder=16))
    ax.add_patch(mpatches.Rectangle((x0 + dlon * 0.5, y0), dlon * 0.5, bh, facecolor="#FFFFFF", edgecolor=INK_DARK, linewidth=0.5, zorder=16))
    lbl = f"{length_km:g} km" if length_km >= 1.0 else f"{int(length_km*1000)} m"
    ax.text(x0 + 0.5 * dlon, y0 + bh + 0.015 * dy, lbl, ha="center", va="bottom", fontsize=fontsize, fontweight="bold", color=INK_DARK, zorder=17)


def add_metric_badge(ax: plt.Axes, text: str, loc: str = "lower right", fontsize: float = 7.4, color: str = INK_DARK) -> None:
    pos = {
        "lower right": (0.97, 0.035, "right", "bottom"),
        "lower left": (0.03, 0.035, "left", "bottom"),
        "upper right": (0.97, 0.965, "right", "top"),
        "upper left": (0.03, 0.965, "left", "top"),
    }[loc]
    ax.text(
        pos[0], pos[1], text, transform=ax.transAxes, ha=pos[2], va=pos[3],
        fontsize=fontsize, fontweight="bold", color=color,
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#FFFFFF", edgecolor="#CBD5E1", linewidth=0.45, alpha=0.92),
        zorder=18,
    )


def confusion_legend_handles(include_perm: bool = True, include_gfm_excl: bool = False) -> List[mpatches.Patch]:
    handles = [
        mpatches.Patch(facecolor=TP_FLOOD_HEX, edgecolor=CHARCOAL, linewidth=0.4, label="Temporary Flood TP"),
    ]
    if include_perm:
        handles.append(mpatches.Patch(facecolor=PERM_WATER_HEX, edgecolor=CHARCOAL, linewidth=0.4, label="Permanent Water (JRC ≥ 80%)"))
    handles.extend([
        mpatches.Patch(facecolor=FP_COMM_HEX, edgecolor=CHARCOAL, linewidth=0.4, label="Commission FP"),
        mpatches.Patch(facecolor=FN_OMIS_HEX, edgecolor=CHARCOAL, linewidth=0.4, label="Omission FN"),
    ])
    if include_gfm_excl:
        handles.append(mpatches.Patch(facecolor="#CBD5E1", edgecolor=GFM_EXCL_HEX, linestyle="--", linewidth=0.9, label="GFM Excluded Blind Spot (Hatched)"))
    return handles


# ---------------------------------------------------------------------------
# Fast Cached Frozen-Model Inference Helpers (3-Seed Ensemble & Internals)
# ---------------------------------------------------------------------------

_MANIFEST_CACHE: Optional[Dict[str, Any]] = None


def get_manifest() -> Dict[str, Any]:
    global _MANIFEST_CACHE
    if _MANIFEST_CACHE is None:
        _MANIFEST_CACHE = json.loads(MANIFEST_JSON.read_text(encoding="utf-8"))
    return _MANIFEST_CACHE


def load_ood_chip(chip_id: str) -> Dict[str, Any]:
    with np.load(PROC_V2_DIR / f"{chip_id}.npz") as z:
        d = {k: z[k] for k in z.files}
    occ_p = JRC_CACHE_DIR / f"{chip_id}_jrc_occ.npy"
    d["jrc_occ"] = np.load(occ_p) if occ_p.exists() else (d["jrc_perm_water"] * 80).astype(np.uint8)
    adfi_p = ADFI_CACHE_DIR / f"{chip_id}_adfi.npz"
    if adfi_p.exists():
        with np.load(adfi_p) as az:
            for k in ("vv_ref_med", "vv_ref_std", "vv_ref_cnt"):
                t = torch.from_numpy(az[k].astype(np.float32)).unsqueeze(0).unsqueeze(0)
                d[f"adfi_{k}"] = torch.nn.functional.interpolate(t, size=(512, 512), mode="bilinear", align_corners=False)[0, 0].numpy()
    return d


@torch.no_grad()
def get_chip_pred_prob(
    chip_id: str,
    model_id: str,
    mode: str = "s1_only",
    device: Optional[torch.device] = None,
    return_internals: bool = False,
) -> Dict[str, np.ndarray]:
    """Run (and cache on NVMe) locked-model inference on a 512x512 Sen1Floods11 chip (3-seed mean)."""
    PRED_CACHE_V4.mkdir(parents=True, exist_ok=True)
    tag = f"{chip_id}__{model_id}__{mode}" + ("__int" if return_internals else "")
    cp = PRED_CACHE_V4 / f"{tag}.npz"
    if cp.exists():
        with np.load(cp) as z:
            return {k: z[k] for k in z.files}

    d = load_ood_chip(chip_id)
    manifest = get_manifest()

    if model_id == "SAR_ADFI_CD_HAND":
        vv = d["s1"][0]
        med = d["adfi_vv_ref_med"]
        std_pre = d["adfi_vv_ref_std"]
        cnt = np.clip(d["adfi_vv_ref_cnt"], 2.0, 200.0)
        diff = vv - med
        std_incl = np.sqrt(np.maximum(0.01, (cnt * (std_pre ** 2) + (cnt / (cnt + 1.0)) * (diff ** 2)) / (cnt + 1.0)))
        adfi = std_incl * diff
        pred = (adfi < -2.0) & (vv < -16.0) & (d["covariates_v2"][COV_V2_IDX["hand_m"]] <= 15.0)
        pred = median_filter(pred.astype(np.uint8), size=3) > 0
        out = {"prob": pred.astype(np.float32)}
        np.savez_compressed(cp, **out)
        return out

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    force_s1 = mode == "s1_only"
    b: Dict[str, Any] = {
        "s1": torch.from_numpy(d["s1"].astype(np.float32)).unsqueeze(0).to(device),
        "covariates_v2": torch.from_numpy(d["covariates_v2"].astype(np.float32)).unsqueeze(0).to(device),
        "hydro_scalars": torch.from_numpy(d["hydro_scalars"].astype(np.float32)).unsqueeze(0).to(device),
        "flow_dir": torch.from_numpy(d["flow_dir"].astype(np.uint8)).unsqueeze(0).to(device),
        "jrc_perm_water": torch.from_numpy(d["jrc_perm_water"].astype(np.uint8)).unsqueeze(0).to(device),
        "s2": torch.from_numpy(d["s2"].astype(np.float32)).unsqueeze(0).to(device),
        "s2_valid_mask": torch.from_numpy(d["s2_valid_mask"].astype(np.uint8)).unsqueeze(0).to(device),
        "s2_cloud_prob": torch.from_numpy(d["s2_cloud_prob"].astype(np.float32)).unsqueeze(0).to(device),
    }
    if not force_s1:
        b = apply_cloud_filter(b)

    # Support both frozen manifest models and extra V4-2 models (G4, T1, T2, T3, E4_No_Gates, E5_NoWindAug, Causal)
    probs_acc = np.zeros((512, 512), dtype=np.float32)
    uobs_acc = np.zeros((512, 512), dtype=np.float32)
    dlog_acc = np.zeros((512, 512), dtype=np.float32)
    has_uobs = False
    seeds = [42, 43, 44]

    for sd in seeds:
        if model_id in manifest["deep_models"]:
            mdl, sblk = load_frozen_model(model_id, sd, manifest, device)
            temp = float(sblk["T_s1"] if force_s1 else sblk["T_mm"])
        elif model_id in ("G4_Full_Reliability", "T1_Isotropic_Graph", "T2_Permuted_D8", "T3_NoFlatMask"):
            from scripts.v4_2_common import build_controlled_graph_model
            mdl = build_controlled_graph_model(model_id, a3_ckpt=None).to(device)
            ck = torch.load(WORKSPACE_ROOT / "outputs" / "checkpoints_v4_2" / f"{model_id}_seed{sd}.pt", map_location=device, weights_only=True)
            mdl.load_state_dict(ck["model_state"])
            temp = float(ck["T_s1"] if force_s1 else ck["T_mm"])
        elif model_id in ("E4_No_Gates", "E4_Canopy_Only", "E5_NoWindAug", "Ref_Matched_A3"):
            from scripts.v4_2_03_e4_e5_gates_rad_wind import VARIANT_SPECS, build_e4_e5_model
            mdl = build_e4_e5_model(VARIANT_SPECS[model_id], load_stageA=False, pretrained=False).to(device)
            ck = torch.load(WORKSPACE_ROOT / "outputs" / "checkpoints_v4_2" / f"{model_id}_seed{sd}.pt", map_location=device, weights_only=True)
            mdl.load_state_dict(ck["model_state"])
            temp = float(ck["T_s1"] if force_s1 else ck["T_mm"])
        elif model_id == "Ours_Full_Causal":
            from scripts.models_v2 import build_v2_model
            mdl = build_v2_model(mode="OURS_FULL", pretrained=False, dec_dim=128, graph_layers=2, dropout=0.10).to(device)
            ck = torch.load(WORKSPACE_ROOT / "outputs" / "checkpoints_v2_causal" / f"Ours_Full_Causal_seed{sd}.pt", map_location=device, weights_only=True)
            mdl.load_state_dict(ck["model_state"])
            temp = float(ck.get("T_s1", 1.0) if force_s1 else ck.get("T_mm", 1.0))
            # Zero WorldCover 2021 channels for causal inference
            b_c = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in b.items()}
            for wc_k in ("wc_bare_sparse", "wc_perm_water", "wc_tree", "wc_cropland", "wc_builtup"):
                b_c["covariates_v2"][:, COV_V2_IDX[wc_k]] = 0.0
            b_c["jrc_perm_water"].zero_()
            b_use = b_c
        else:
            raise ValueError(f"Unsupported model_id for chip inference: {model_id}")

        if model_id != "Ours_Full_Causal":
            b_use = b
        mdl.eval()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            res = mdl.forward_batch(b_use, force_s1_only=force_s1, include_teacher=False)
        probs_acc += torch.sigmoid(res["logits"].float() / temp).squeeze().cpu().numpy() / len(seeds)
        if return_internals:
            u_t = res.get("u_obs_sar" if force_s1 else "u_obs_fused")
            if u_t is None:
                u_t = res.get("u_obs_fused") if res.get("u_obs_fused") is not None else res.get("u_obs_sar")
            b_t = res.get("sar_logits_base" if force_s1 else "fused_logits_base")
            if b_t is None:
                b_t = res.get("fused_logits_base") if res.get("fused_logits_base") is not None else res.get("sar_logits_base")
            if u_t is not None:
                has_uobs = True
                uobs_acc += u_t.float().squeeze().cpu().numpy() / len(seeds)
            if b_t is not None:
                dlog_acc += (res["logits"].float() - b_t.float()).squeeze().cpu().numpy() / len(seeds)
        del mdl
        torch.cuda.empty_cache()

    out = {"prob": probs_acc}
    if return_internals and has_uobs:
        out["u_obs"] = uobs_acc
        out["delta_logit"] = dlog_acc
    np.savez_compressed(cp, **out)
    return out


@torch.no_grad()
def get_e7_pred_prob(event_id: str, model_id: str, mode: str = "s1_only", device: Optional[torch.device] = None) -> np.ndarray:
    """Cached 3-seed frozen prediction on an External E7 1024x1024 scene."""
    PRED_CACHE_V4.mkdir(parents=True, exist_ok=True)
    cp = PRED_CACHE_V4 / f"e7__{event_id}__{model_id}__{mode}.npy"
    if cp.exists():
        return np.load(cp)
    with np.load(EXT_E7_DIR / f"{event_id}.npz") as z:
        d = {k: z[k] for k in z.files if k != "meta_json"}
    if model_id == "SAR_ADFI_CD_HAND":
        vv = d["s1_post"][0]
        med, std_pre, cnt = d["adfi_vv_med"], d["adfi_vv_std"], np.clip(d["adfi_vv_cnt"], 2.0, 200.0)
        diff = vv - med
        std_incl = np.sqrt(np.maximum(0.01, (cnt * (std_pre ** 2) + (cnt / (cnt + 1.0)) * (diff ** 2)) / (cnt + 1.0)))
        pred = (std_incl * diff < -2.0) & (vv < -16.0) & (d["covariates_v2"][COV_V2_IDX["hand_m"]] <= 15.0)
        prob = (median_filter(pred.astype(np.uint8), size=3) > 0).astype(np.float32)
        np.save(cp, prob)
        return prob

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifest = get_manifest()
    force_s1 = mode == "s1_only"
    acc = np.zeros((1024, 1024), dtype=np.float32)
    for sd in (42, 43, 44):
        mdl, sblk = load_frozen_model(model_id, sd, manifest, device)
        temp = float(sblk["T_s1"] if force_s1 else sblk["T_mm"])
        acc += predict_e7_scene_prob(mdl, d, device, force_s1_only=force_s1, temperature=temp) / 3.0
        del mdl
        torch.cuda.empty_cache()
    np.save(cp, acc)
    return acc


@torch.no_grad()
def get_w2w_pred_prob(
    npz_path: Path,
    tag: str,
    model_id: str,
    mode: str = "s1_only",
    device: Optional[torch.device] = None,
    override_cov: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Cached 3-seed frozen 81-tile BF16 prediction on a 2560x2560 W2W scene."""
    PRED_CACHE_V4.mkdir(parents=True, exist_ok=True)
    cp = PRED_CACHE_V4 / f"w2w__{tag}__{model_id}__{mode}.npy"
    if cp.exists():
        return np.load(cp)
    with np.load(npz_path) as z:
        d = {k: z[k] for k in z.files if k not in ("meta_json", "orbit_meta_json")}
    if override_cov is not None:
        d["covariates_v2"] = override_cov
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifest = get_manifest()
    force_s1 = mode == "s1_only"
    H, W = d["s1_post"].shape[1], d["s1_post"].shape[2]
    acc = np.zeros((H, W), dtype=np.float32)
    for sd in (42, 43, 44):
        mdl, sblk = load_frozen_model(model_id, sd, manifest, device)
        temp = float(sblk["T_s1"] if force_s1 else sblk["T_mm"])
        acc += run_batched_81tile_inference(mdl, d, device, force_s1_only=force_s1, batch_size=4, temperature=temp)["prob_full"] / 3.0
        del mdl
        torch.cuda.empty_cache()
    np.save(cp, acc)
    return acc
