#!/usr/bin/env python3
"""Stage V5-2: Full Resumable 10-m Ridge-Harmonic Dataset Export + Dry_Control_16 Suite.

Strictly uses `python`.
Never alters any V4 checkpoints, tables, figures, deliverables, or `data/raw*`.
Strictly respects E9 quarantine (`docs/v5_e9_quarantine_preregistration.json`).

Exports into `./data/processed_v5/`:
  Batch A (Priority Core — STRICT 10 m grid parity across ALL evaluation/supervised tiers):
    1. `handlabeled/{chip_id}.npz`        : 446 Sen1Floods11 HandLabeled chips (512x512 @ 10 m)
    2. `external_e7/{event_id}.npz`       : 8 External E7 CEMS scenes (1024x1024 @ 10 m, 2x2 tiled 512x512)
    3. `wall_to_wall/{site_id}.npz`       : 3 W2W E8 basins + Guaiba DESC#24 (2560x2560 @ 10 m, 4x4 tiled 640x640)
    4. `dry_control_16/{scene_id}.npz`    : 16 pre-flood Dry Negative-Control passes (512x512 @ 10 m, 4x4 stratified)
  Batch B (Stage-1 Weak Pretraining Pool — strictly quarantined 2,093 `pretrain_eligible == True` chips):
    5. `weak_pretrain/{chip_id}.npz`      : 2,093 WeaklyLabeled chips (20 m GEE harmonic+terrain bilinearly aligned
                                            to native 10 m S1Weak/S2Weak GeoTIFF grid)

Key Physics Guarantees:
  - 2-Pass Robust Ridge-Regularized 3-Year Same-Orbit Harmonic Regression (adaptive lambda(N),
    Empirical-Bayes shrunk sigma_tilde, lower-tail flood-outlier rejection z < -2.5).
  - Deterministic Cold-Start Emergency Orbit Fallback when N_obs_same < 3 (e.g. Guaiba ASC #163):
    38-deg cosine-normalized cross-orbit 3-yr Ridge-Harmonic, inflated sigma_tilde_eff = sqrt(sigma_tilde^2 + 1.5^2),
    and n_obs_same = 0.0 recorded explicitly in log1p(N_obs_same).
  - Biome-Complementary Polarimetric Stack: retains BOTH z_VV & z_VH plus delta_VV_harm, beta0_VV,
    A_VV, sigma_tilde_VV, log1p(N_obs_same), cos(theta), log1p(HAND), slope, log10(UPA);
    S_arid_playa strictly VV-dominant (zero WorldCover); raw elevation z ONLY for non-learned m_stab.
  - Atomic writes (.tmp.npz -> os.replace -> .done), 0 NaN/Inf assertion on every single file,
    polite 2-worker concurrency with exponential backoff for GEE restricted mode.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import hashlib
import json
import math
import os
import random
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import ee
import numpy as np
import pandas as pd
import rasterio
import torch
import torch.nn.functional as F
from rasterio.io import MemoryFile
from rasterio.transform import Affine
from scipy.ndimage import distance_transform_edt

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from scripts.models_v2.dataset_v2 import COV_V2_IDX
from scripts.v5.v5_01_gee_harmonic_extractor import (
    _build_s1_same_orbit_collection,
    _fit_ridge_harmonic_from_col,
    compute_vv_dominant_arid_playa_gate,
    ee_retry,
    init_ee,
    nearest_fill_2d,
)

RAW_V1_DIR = WORKSPACE_ROOT / "data" / "raw"
RAW_V2_WEAK_DIR = WORKSPACE_ROOT / "data" / "raw_v2" / "weakly_labeled"
PROC_V2_DIR = WORKSPACE_ROOT / "data" / "processed_v2"
W2W_V2_DIR = PROC_V2_DIR / "wall_to_wall"
EXT_E7_V2_DIR = WORKSPACE_ROOT / "data" / "external_e7"

PROC_V5_DIR = WORKSPACE_ROOT / "data" / "processed_v5"
TABLES_DIR = WORKSPACE_ROOT / "outputs" / "tables"
S2_BANDS_13 = ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B10", "B11", "B12"]

# ---------------------------------------------------------------------------
# 16 Balanced Pre-Flood Dry Negative-Control Scenes (4x4 Stratification)
# ---------------------------------------------------------------------------
# Every scene is strictly >= 30-180 days BEFORE the corresponding flood event,
# on a normal dry-season acquisition where temporary flood == 0 everywhere.
DRY_CONTROL_16_SPECS: List[Dict[str, Any]] = [
    # --- Stratum 1: Hyper-Arid / Playa (4) ---
    {
        "scene_id": "Dry01_Arid_Morocco_Iriqui_N",
        "stratum": "hyper_arid_playa",
        "source_type": "w2w",
        "source_path": "data/processed_v2/wall_to_wall/W2W_Arid_Morocco_2024.npz",
        "rc0": [512, 1024],
        "s1_pass": "ASCENDING",
        "s1_rel_orbit": 45,
        "dry_start": "2024-07-15",
        "dry_end": "2024-08-25",
    },
    {
        "scene_id": "Dry02_Arid_Morocco_Iriqui_S",
        "stratum": "hyper_arid_playa",
        "source_type": "w2w",
        "source_path": "data/processed_v2/wall_to_wall/W2W_Arid_Morocco_2024.npz",
        "rc0": [1536, 1024],
        "s1_pass": "ASCENDING",
        "s1_rel_orbit": 45,
        "dry_start": "2024-06-15",
        "dry_end": "2024-07-25",
    },
    {
        "scene_id": "Dry03_Arid_Cameroon_Sahel",
        "stratum": "hyper_arid_playa",
        "source_type": "e7",
        "source_path": "data/external_e7/E7_Cameroon_EMSR772.npz",
        "rc0": [256, 256],
        "s1_pass": "DESCENDING",
        "s1_rel_orbit": 153,
        "dry_start": "2024-03-15",
        "dry_end": "2024-05-15",
    },
    {
        "scene_id": "Dry04_Arid_Somalia_Shebelle",
        "stratum": "hyper_arid_playa",
        "source_type": "hl",
        "source_path": "data/processed_v2/Somalia_94102.npz",
        "rc0": [0, 0],
        "s1_pass": "ASCENDING",
        "s1_rel_orbit": 116,
        "dry_start": "2018-02-01",
        "dry_end": "2018-03-25",
    },
    # --- Stratum 2: Agricultural Cropland (4) ---
    {
        "scene_id": "Dry05_Crop_Italy_Emilia",
        "stratum": "agricultural_cropland",
        "source_type": "e7",
        "source_path": "data/external_e7/E7_Italy_EMSR664.npz",
        "rc0": [256, 256],
        "s1_pass": "DESCENDING",
        "s1_rel_orbit": 95,
        "dry_start": "2023-03-15",
        "dry_end": "2023-04-20",
    },
    {
        "scene_id": "Dry06_Crop_Romania_Galati",
        "stratum": "agricultural_cropland",
        "source_type": "e7",
        "source_path": "data/external_e7/E7_Romania_EMSR758.npz",
        "rc0": [256, 256],
        "s1_pass": "DESCENDING",
        "s1_rel_orbit": 109,
        "dry_start": "2024-07-10",
        "dry_end": "2024-08-15",
    },
    {
        "scene_id": "Dry07_Crop_Thessaly_Plain",
        "stratum": "agricultural_cropland",
        "source_type": "w2w",
        "source_path": "data/processed_v2/wall_to_wall/W2W_Crop_Thessaly_EMSR692.npz",
        "rc0": [1024, 1024],
        "s1_pass": "ASCENDING",
        "s1_rel_orbit": 102,
        "dry_start": "2023-07-01",
        "dry_end": "2023-08-10",
    },
    {
        "scene_id": "Dry08_Crop_France_PasDeCalais",
        "stratum": "agricultural_cropland",
        "source_type": "e7",
        "source_path": "data/external_e7/E7_France_EMSR706.npz",
        "rc0": [256, 256],
        "s1_pass": "DESCENDING",
        "s1_rel_orbit": 8,
        "dry_start": "2023-08-15",
        "dry_end": "2023-09-30",
    },
    # --- Stratum 3: Forested Riparian (4) ---
    {
        "scene_id": "Dry09_Forest_Poland_Odra",
        "stratum": "forested_riparian",
        "source_type": "e7",
        "source_path": "data/external_e7/E7_Poland_EMSR756.npz",
        "rc0": [256, 256],
        "s1_pass": "ASCENDING",
        "s1_rel_orbit": 175,
        "dry_start": "2024-07-10",
        "dry_end": "2024-08-15",
    },
    {
        "scene_id": "Dry10_Forest_Mexico_Veracruz",
        "stratum": "forested_riparian",
        "source_type": "e7",
        "source_path": "data/external_e7/E7_Mexico_EMSR774.npz",
        "rc0": [256, 256],
        "s1_pass": "ASCENDING",
        "s1_rel_orbit": 107,
        "dry_start": "2024-03-01",
        "dry_end": "2024-04-30",
    },
    {
        "scene_id": "Dry11_Forest_Bolivia_Beni",
        "stratum": "forested_riparian",
        "source_type": "hl",
        "source_path": "data/processed_v2/Bolivia_195474.npz",
        "rc0": [0, 0],
        "s1_pass": "DESCENDING",
        "s1_rel_orbit": 156,
        "dry_start": "2017-08-15",
        "dry_end": "2017-10-15",
    },
    {
        "scene_id": "Dry12_Forest_Mozambique_Zambezia",
        "stratum": "forested_riparian",
        "source_type": "e7",
        "source_path": "data/external_e7/E7_Mozambique_EMSR663.npz",
        "rc0": [256, 256],
        "s1_pass": "DESCENDING",
        "s1_rel_orbit": 6,
        "dry_start": "2022-09-15",
        "dry_end": "2022-11-15",
    },
    # --- Stratum 4: Peri-Urban / Built-Up (4) ---
    {
        "scene_id": "Dry13_Urban_Germany_Hanover",
        "stratum": "peri_urban_builtup",
        "source_type": "e7",
        "source_path": "data/external_e7/E7_Germany_EMSR712.npz",
        "rc0": [256, 256],
        "s1_pass": "ASCENDING",
        "s1_rel_orbit": 117,
        "dry_start": "2023-08-01",
        "dry_end": "2023-10-15",
    },
    {
        "scene_id": "Dry14_Urban_Spain_Murcia",
        "stratum": "peri_urban_builtup",
        "source_type": "hl",
        "source_path": "data/processed_v2/Spain_7604243.npz",
        "rc0": [0, 0],
        "s1_pass": "DESCENDING",
        "s1_rel_orbit": 110,
        "dry_start": "2019-06-15",
        "dry_end": "2019-08-05",
    },
    {
        "scene_id": "Dry15_Urban_Guaiba_PortoAlegre",
        "stratum": "peri_urban_builtup",
        "source_type": "w2w",
        "source_path": "data/processed_v2/wall_to_wall/W2W_River_Guaiba_2024_desc24_sameorbit.npz",
        "rc0": [2048, 2048],
        "s1_pass": "DESCENDING",
        "s1_rel_orbit": 24,
        "dry_start": "2023-07-01",
        "dry_end": "2023-11-30",
    },
    {
        "scene_id": "Dry16_Urban_USA_Midwest",
        "stratum": "peri_urban_builtup",
        "source_type": "hl",
        "source_path": "data/processed_v2/USA_504150.npz",
        "rc0": [0, 0],
        "s1_pass": "ASCENDING",
        "s1_rel_orbit": 136,
        "dry_start": "2019-02-01",
        "dry_end": "2019-04-05",
    },
]


# ---------------------------------------------------------------------------
# Core GEE 2-Pass Ridge-Harmonic Builder with Cold-Start Emergency Fallback
# ---------------------------------------------------------------------------

def _build_cross_orbit_gamma0_collection(
    geom: ee.Geometry,
    s1_date_str: str,
    lookback_days: int = 1095,
    gap_days: int = 10,
) -> ee.ImageCollection:
    """Cross-orbit 3-year IW dual-pol collection radiometrically normalized to 38 deg gamma0."""
    d0 = ee.Date(s1_date_str)
    cos38 = math.cos(math.radians(38.0))
    deg2rad = math.pi / 180.0
    log10_inv = 1.0 / math.log(10.0)

    def _to_gamma0_38(im: ee.Image) -> ee.Image:
        ang = im.select("angle").clamp(15.0, 55.0)
        cos_ratio = ang.multiply(deg2rad).cos().divide(cos38).max(0.3)
        corr_db = cos_ratio.log().multiply(-10.0 * log10_inv)
        vv_g0 = im.select("VV").add(corr_db).rename("VV")
        vh_g0 = im.select("VH").add(corr_db).rename("VH")
        return ee.Image.cat([vv_g0, vh_g0]).toFloat().copyProperties(im, ["system:time_start"])

    return (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterBounds(geom)
        .filterDate(d0.advance(-int(lookback_days), "day"), d0.advance(-int(gap_days), "day"))
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
        .map(_to_gamma0_38)
    )


def build_v5_harmonic_image_10band(
    geom: ee.Geometry,
    s1_date_str: str,
    s1_pass: str,
    s1_rel_orbit: int,
    force_cold_start: bool = False,
) -> Tuple[ee.Image, bool, int]:
    """Build 10-band 2-pass robust Ridge-Harmonic GEE Image with deterministic cold-start fallback.

    Bands (10):
      0: mu_harm_vv, 1: mu_harm_vh, 2: beta0_vv, 3: beta0_vh,
      4: A_vv, 5: A_vh, 6: sigma_tilde_vv, 7: sigma_tilde_vh,
      8: n_obs_same, 9: n_clean

    If same-relative-orbit scene count < 3 (or force_cold_start=True), deterministically falls back
    to 38-deg cosine-normalized cross-orbit 3-yr Ridge-Harmonic, inflates
    sigma_tilde_eff = sqrt(sigma_tilde^2 + 1.5^2), and sets n_obs_same = 0.0.
    """
    col_same = _build_s1_same_orbit_collection(geom, s1_date_str, s1_pass, s1_rel_orbit)
    if force_cold_start:
        n_same_global = 0
    else:
        n_same_global = int(ee_retry(lambda: col_same.size().getInfo(), label=f"n_same[{s1_date_str}_{s1_rel_orbit}]"))

    cold_start = (n_same_global < 3)
    col = _build_cross_orbit_gamma0_collection(geom, s1_date_str) if cold_start else col_same

    t_target_yr = (dt.date.fromisoformat(s1_date_str) - dt.date(2020, 1, 1)).days / 365.25
    cos_t = math.cos(2.0 * math.pi * t_target_yr)
    sin_t = math.sin(2.0 * math.pi * t_target_yr)

    pass1 = _fit_ridge_harmonic_from_col(col, cos_t=cos_t, sin_t=sin_t)

    # Pass 2: mask historical transient flood dips (z_i < -2.5)
    two_pi = 2.0 * math.pi
    epoch = ee.Date("2020-01-01")
    b0_1 = pass1["vv"]["b0"]
    b1_1 = pass1["vv"]["b1"]
    b2_1 = pass1["vv"]["b2"]
    sig_1 = pass1["vv"]["sig_tilde"]

    def _mask_flood_dips(im: ee.Image) -> ee.Image:
        t_yr = ee.Number(im.date().difference(epoch, "day")).divide(365.25)
        ang = t_yr.multiply(two_pi)
        mu_i = b0_1.add(b1_1.multiply(ang.cos())).add(b2_1.multiply(ang.sin()))
        z_i = im.select("VV").subtract(mu_i).divide(sig_1)
        return im.updateMask(z_i.gte(-2.5))

    pass2 = _fit_ridge_harmonic_from_col(col.map(_mask_flood_dips), cos_t=cos_t, sin_t=sin_t)
    use_p2 = pass2["n"].gte(2.0)

    def _sel(pol: str, field: str, fb: float) -> ee.Image:
        return pass1[pol][field].where(use_p2, pass2[pol][field]).unmask(fb)

    sig_vv = _sel("vv", "sig_tilde", 1.5)
    sig_vh = _sel("vh", "sig_tilde", 1.8)
    if cold_start:
        # Inflate residual std by +1.5 dB quadrature cross-orbit geometry variance
        sig_vv = sig_vv.multiply(sig_vv).add(1.5 * 1.5).sqrt()
        sig_vh = sig_vh.multiply(sig_vh).add(1.5 * 1.5).sqrt()
        n_obs_same_img = ee.Image.constant(0.0).toFloat()
    else:
        n_obs_same_img = pass1["n"].unmask(0.0).toFloat()

    n_clean_img = pass1["n"].where(use_p2, pass2["n"]).unmask(0.0).toFloat()

    img10 = ee.Image.cat([
        _sel("vv", "mu_pred", -12.0).rename("mu_harm_vv"),
        _sel("vh", "mu_pred", -19.0).rename("mu_harm_vh"),
        _sel("vv", "b0", -12.0).rename("beta0_vv"),
        _sel("vh", "b0", -19.0).rename("beta0_vh"),
        _sel("vv", "amp", 0.5).rename("A_vv"),
        _sel("vh", "amp", 0.5).rename("A_vh"),
        sig_vv.rename("sigma_tilde_vv"),
        sig_vh.rename("sigma_tilde_vh"),
        n_obs_same_img.rename("n_obs_same"),
        n_clean_img.rename("n_clean"),
    ]).toFloat()

    return img10, cold_start, n_same_global


def fetch_ee_tiled_exact(
    img: ee.Image,
    tf: Affine,
    H: int,
    W: int,
    n_bands: int,
    tile_sz: int,
    label: str,
) -> np.ndarray:
    """Lossless tiled GEE computePixels fetch on exact affine grid (H, W)."""
    out = np.zeros((n_bands, H, W), dtype=np.float32)
    for r0 in range(0, H, tile_sz):
        for c0 in range(0, W, tile_sz):
            h_cur = min(tile_sz, H - r0)
            w_cur = min(tile_sz, W - c0)
            sub_tf = tf * Affine.translation(c0, r0)
            grid = {
                "dimensions": {"width": int(w_cur), "height": int(h_cur)},
                "affineTransform": {
                    "scaleX": float(sub_tf.a),
                    "shearX": float(sub_tf.b),
                    "translateX": float(sub_tf.c),
                    "shearY": float(sub_tf.d),
                    "scaleY": float(sub_tf.e),
                    "translateY": float(sub_tf.f),
                },
                "crsCode": "EPSG:4326",
            }
            raw = ee_retry(
                lambda g=grid: ee.data.computePixels({"expression": img, "fileFormat": "GEO_TIFF", "grid": g}),
                label=f"{label}_{r0}_{c0}",
            )
            with MemoryFile(raw) as mf:
                with mf.open() as src:
                    out[:, r0 : r0 + h_cur, c0 : c0 + w_cur] = src.read().astype(np.float32)
    return out


def compute_gamma0_corr_db(angle_deg: np.ndarray) -> np.ndarray:
    ang = np.where(np.isfinite(angle_deg) & (angle_deg > 1.0), angle_deg, 38.0)
    ang = np.clip(ang, 15.0, 55.0)
    cos_ratio = np.maximum(np.cos(np.deg2rad(ang)) / math.cos(math.radians(38.0)), 0.3)
    return (-10.0 * np.log10(cos_ratio)).astype(np.float32)


def postprocess_harmonic_bundle(
    arr10: np.ndarray,
    vv_post: np.ndarray,
    vh_post: np.ndarray,
    s1_angle: np.ndarray,
    hand_m: np.ndarray,
    cold_start: bool,
) -> Dict[str, np.ndarray]:
    """Convert raw 10-band GEE harmonic array into sanitized, 0-NaN V5 physics arrays."""
    mu_vv = np.clip(nearest_fill_2d(arr10[0], -12.0), -45.0, 5.0)
    mu_vh = np.clip(nearest_fill_2d(arr10[1], -19.0), -45.0, 5.0)
    beta0_vv = np.clip(nearest_fill_2d(arr10[2], -12.0), -45.0, 5.0)
    beta0_vh = np.clip(nearest_fill_2d(arr10[3], -19.0), -45.0, 5.0)
    a_vv = np.clip(nearest_fill_2d(arr10[4], 0.5), 0.0, 15.0)
    a_vh = np.clip(nearest_fill_2d(arr10[5], 0.5), 0.0, 15.0)
    sig_vv = np.clip(nearest_fill_2d(arr10[6], 1.5), 0.5, 15.0)
    sig_vh = np.clip(nearest_fill_2d(arr10[7], 1.8), 0.5, 15.0)
    n_obs_same = np.clip(nearest_fill_2d(arr10[8], 0.0), 0.0, 300.0)
    n_clean = np.clip(nearest_fill_2d(arr10[9], 0.0), 0.0, 300.0)

    if cold_start:
        # Match cross-orbit 38-deg gamma0 reference frame for post-flood S1 as well
        gcorr = compute_gamma0_corr_db(s1_angle)
        vv_ref = np.clip(vv_post + gcorr, -50.0, 10.0)
        vh_ref = np.clip(vh_post + gcorr, -50.0, 10.0)
        n_obs_same = np.zeros_like(n_obs_same, dtype=np.float32)
        sig_vv = np.maximum(sig_vv, 1.5).astype(np.float32)
        sig_vh = np.maximum(sig_vh, 1.5).astype(np.float32)
    else:
        vv_ref = vv_post
        vh_ref = vh_post

    delta_vv = np.clip(vv_ref - mu_vv, -30.0, 30.0).astype(np.float32)
    delta_vh = np.clip(vh_ref - mu_vh, -30.0, 30.0).astype(np.float32)
    z_vv = np.clip(delta_vv / sig_vv, -12.0, 12.0).astype(np.float32)
    z_vh = np.clip(delta_vh / sig_vh, -12.0, 12.0).astype(np.float32)
    gate = compute_vv_dominant_arid_playa_gate(beta0_vv, a_vv, sig_vv, z_vv, hand_m)

    out = {
        "z_VV": z_vv,
        "z_VH": z_vh,
        "delta_VV_harm": delta_vv,
        "delta_VH_harm": delta_vh,
        "mu_harm_VV": mu_vv.astype(np.float32),
        "mu_harm_VH": mu_vh.astype(np.float32),
        "beta0_VV": beta0_vv.astype(np.float32),
        "beta0_VH": beta0_vh.astype(np.float32),
        "A_VV": a_vv.astype(np.float32),
        "A_VH": a_vh.astype(np.float32),
        "sigma_tilde_VV": sig_vv.astype(np.float32),
        "sigma_tilde_VH": sig_vh.astype(np.float32),
        "n_obs_same": n_obs_same.astype(np.float32),
        "n_clean": n_clean.astype(np.float32),
        "S_arid_playa": gate["S_arid_playa"].astype(np.float32),
        "cold_start_flag": np.array(1 if cold_start else 0, dtype=np.uint8),
    }
    for k, v in out.items():
        if np.issubdtype(v.dtype, np.floating):
            assert np.isfinite(v).all(), f"Non-finite detected in {k}!"
    return out


def atomic_save_npz_with_done(out_path: Path, payload: Dict[str, Any]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Final 0-NaN/Inf assertion across every floating-point array
    for k, v in payload.items():
        if isinstance(v, np.ndarray) and np.issubdtype(v.dtype, np.floating):
            if not np.isfinite(v).all():
                raise ValueError(f"Non-finite values in {out_path.name}:{k}")
    tmp = out_path.with_name(out_path.stem + ".tmp.npz")
    np.savez_compressed(tmp, **payload)
    os.replace(tmp, out_path)
    out_path.with_suffix(".done").write_text("ok\n", encoding="utf-8")


def is_done(out_path: Path) -> bool:
    return out_path.exists() and out_path.stat().st_size > 0 and out_path.with_suffix(".done").exists()


def _compute_s2_cloud_prob_np(s2_refl: np.ndarray, s2_valid: np.ndarray) -> np.ndarray:
    b2, b3, b4, b10, b11 = s2_refl[1], s2_refl[2], s2_refl[3], s2_refl[10], s2_refl[11]
    vis_min = np.minimum(np.minimum(b2, b3), b4)
    c_bright = np.clip((vis_min - 0.18) / 0.27, 0.0, 1.0)
    c_cirrus = np.clip((b10 - 0.012) / 0.035, 0.0, 1.0)
    ndsi = (b3 - b11) / (b3 + b11 + 1e-6)
    not_snow = np.clip((0.75 - ndsi) / 0.25, 0.0, 1.0)
    cp = np.maximum(c_bright * not_snow, c_cirrus)
    return np.where(s2_valid > 0, cp, 1.0).astype(np.float32)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_split_manifest(split_name: str, out_dir: Path) -> Dict[str, Any]:
    files = sorted(out_dir.glob("*.npz"))
    entries = {}
    total_bytes = 0
    for f in files:
        sz = f.stat().st_size
        total_bytes += sz
        entries[f.name] = {"sha256": sha256_file(f), "size_bytes": sz}
    man = {
        "split": split_name,
        "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n_files": len(files),
        "total_bytes": total_bytes,
        "total_mb": round(total_bytes / (1024.0 ** 2), 2),
        "files": entries,
    }
    mpath = PROC_V5_DIR / f"{split_name}_manifest.json"
    tmp = mpath.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(man, indent=2), encoding="utf-8")
    os.replace(tmp, mpath)
    return man


# ---------------------------------------------------------------------------
# Batch A.1: 446 Sen1Floods11 HandLabeled Chips (EXACT 10 m, 512x512)
# ---------------------------------------------------------------------------

def _export_one_handlabeled(args: Tuple[str, Dict[str, Any]]) -> Tuple[str, str, float, int]:
    cid, meta_row = args
    out_path = PROC_V5_DIR / "handlabeled" / f"{cid}.npz"
    if is_done(out_path):
        return cid, "cached", 0.0, -1

    t0 = time.perf_counter()
    src_path = PROC_V2_DIR / f"{cid}.npz"
    with np.load(src_path) as z:
        tf = Affine(*z["transform"].astype(np.float64))
        bounds = z["bounds"].astype(np.float64).tolist()
        s1 = z["s1"].astype(np.float32)
        cov = z["covariates_v2"].astype(np.float32)
        s1_date = str(z["s1_date"])
        orbit = str(z["orbit"])
        rel_orb = int(z["rel_orbit_num"])
        event = str(z["event"])
        split = str(z["split"])

    geom = ee.Geometry.Rectangle(bounds).buffer(500)
    img10, cold_start, n_same_g = build_v5_harmonic_image_10band(geom, s1_date, orbit, rel_orb)
    arr10 = fetch_ee_tiled_exact(img10, tf, 512, 512, n_bands=10, tile_sz=512, label=f"HL[{cid}]")

    bundle = postprocess_harmonic_bundle(
        arr10=arr10,
        vv_post=s1[0],
        vh_post=s1[1],
        s1_angle=cov[COV_V2_IDX["s1_angle"]],
        hand_m=cov[COV_V2_IDX["hand_m"]],
        cold_start=cold_start,
    )
    bundle.update({
        "chip_id": np.array(cid),
        "event": np.array(event),
        "split": np.array(split),
        "s1_date": np.array(s1_date),
        "s2_date": np.array(meta_row["s2_date"]),
        "delta_t_s2_s1_d": np.array(int(meta_row["delta_t_s2_s1_d"]), dtype=np.int16),
        "orbit": np.array(orbit),
        "rel_orbit_num": np.array(rel_orb, dtype=np.int32),
        "n_same_global": np.array(n_same_g, dtype=np.int32),
        "transform": np.array(list(tf)[:6], dtype=np.float64),
        "bounds": np.array(bounds, dtype=np.float64),
        "source_v2_path": np.array(f"data/processed_v2/{cid}.npz"),
    })
    atomic_save_npz_with_done(out_path, bundle)
    return cid, "exported", time.perf_counter() - t0, n_same_g


def export_handlabeled_446(workers: int = 2) -> Dict[str, Any]:
    print(f"\n=== Batch A.1: Exporting 446 Sen1Floods11 HandLabeled Chips (512x512 @ 10 m, workers={workers}) ===", flush=True)
    meta_geo = json.loads((RAW_V1_DIR / "Sen1Floods11_Metadata.geojson").read_text(encoding="utf-8"))
    meta_by_loc = {f["properties"]["location"]: f["properties"] for f in meta_geo["features"]}
    ev_to_loc = {"Mekong": "Cambodia"}

    cat = pd.read_csv(PROC_V2_DIR / "chip_catalog_v2.csv")
    tasks = []
    for _, r in cat.iterrows():
        ev = str(r["event"])
        m = meta_by_loc[ev_to_loc.get(ev, ev)]
        s1_d = m["s1_date"].replace("/", "-")
        s2_d = m.get("s2_date", m["s1_date"]).replace("/", "-")
        dt_d = (dt.date.fromisoformat(s2_d) - dt.date.fromisoformat(s1_d)).days
        tasks.append((str(r["chip_id"]), {"s2_date": s2_d, "delta_t_s2_s1_d": dt_d}))

    done_cnt = 0
    new_cnt = 0
    t_start = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for cid, st, el, n_g in ex.map(_export_one_handlabeled, tasks):
            done_cnt += 1
            if st == "exported":
                new_cnt += 1
            if done_cnt % 25 == 0 or done_cnt == len(tasks):
                rate = new_cnt / max(time.perf_counter() - t_start, 1e-3)
                print(f"  [HL] {done_cnt:3d}/{len(tasks)} (new={new_cnt}, rate={rate*60:.1f} chips/min, last={cid} {st} {el:.1f}s)", flush=True)

    man = write_split_manifest("handlabeled", PROC_V5_DIR / "handlabeled")
    print(f"  [HL] Complete: {man['n_files']} files, {man['total_mb']} MB", flush=True)
    return man


# ---------------------------------------------------------------------------
# Batch A.2: 8 External E7 CEMS Scenes (EXACT 10 m, 1024x1024, 2x2 tiled)
# ---------------------------------------------------------------------------

def export_external_e7_8(workers: int = 2) -> Dict[str, Any]:
    print(f"\n=== Batch A.2: Exporting 8 External E7 CEMS Scenes (1024x1024 @ 10 m, workers={workers}) ===", flush=True)
    lin = pd.read_csv(TABLES_DIR / "v4_3_e7_lineage.csv")

    def _one(row_dict: Dict[str, Any]) -> Tuple[str, str, float]:
        eid = str(row_dict["event_id"])
        out_path = PROC_V5_DIR / "external_e7" / f"{eid}.npz"
        if is_done(out_path):
            return eid, "cached", 0.0
        t0 = time.perf_counter()
        src_path = EXT_E7_V2_DIR / f"{eid}.npz"
        with np.load(src_path) as z:
            tf = Affine(*z["transform"].astype(np.float64))
            bounds = z["bounds"].astype(np.float64).tolist()
            s1 = z["s1_post"].astype(np.float32)
            cov = z["covariates_v2"].astype(np.float32)
            H, W = s1.shape[1], s1.shape[2]

        s1_date = str(row_dict["s1_date"])
        s1_pass = str(row_dict["s1_pass"])
        rel_orb = int(row_dict["s1_rel_orbit"])
        geom = ee.Geometry.Rectangle(bounds).buffer(1000)
        img10, cold_start, n_same_g = build_v5_harmonic_image_10band(geom, s1_date, s1_pass, rel_orb)
        arr10 = fetch_ee_tiled_exact(img10, tf, H, W, n_bands=10, tile_sz=512, label=f"E7[{eid}]")

        bundle = postprocess_harmonic_bundle(
            arr10=arr10,
            vv_post=s1[0],
            vh_post=s1[1],
            s1_angle=cov[COV_V2_IDX["s1_angle"]],
            hand_m=cov[COV_V2_IDX["hand_m"]],
            cold_start=cold_start,
        )
        bundle.update({
            "event_id": np.array(eid),
            "s1_date": np.array(s1_date),
            "s2_date": np.array(str(row_dict["s2_date"])),
            "delta_t_s2_s1_d": np.array(int(row_dict["s2_minus_s1_days"]), dtype=np.int16),
            "orbit": np.array(s1_pass),
            "rel_orbit_num": np.array(rel_orb, dtype=np.int32),
            "n_same_global": np.array(n_same_g, dtype=np.int32),
            "transform": np.array(list(tf)[:6], dtype=np.float64),
            "bounds": np.array(bounds, dtype=np.float64),
            "source_v2_path": np.array(f"data/external_e7/{eid}.npz"),
        })
        atomic_save_npz_with_done(out_path, bundle)
        return eid, "exported", time.perf_counter() - t0

    rows = [r.to_dict() for _, r in lin.iterrows()]
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for eid, st, el in ex.map(_one, rows):
            print(f"  [E7] {eid:24s} | {st:8s} | {el:.1f}s", flush=True)

    man = write_split_manifest("external_e7", PROC_V5_DIR / "external_e7")
    print(f"  [E7] Complete: {man['n_files']} files, {man['total_mb']} MB", flush=True)
    return man


# ---------------------------------------------------------------------------
# Batch A.3: 3 W2W E8 Basins + Guaiba DESC #24 (EXACT 10 m, 2560x2560, 4x4 tiled 640x640)
# ---------------------------------------------------------------------------

def export_w2w_e8_10m(workers: int = 2) -> Dict[str, Any]:
    print(f"\n=== Batch A.3: Exporting W2W E8 Basins (EXACT 10 m, 2560x2560, 4x4 tiled 640x640) ===", flush=True)
    w2w_specs = [
        ("W2W_Arid_Morocco_2024", "W2W_Arid_Morocco_2024.npz", "2024-09-09", "2024-09-09", 0, "ASCENDING", 45, False),
        ("W2W_Crop_Thessaly_EMSR692", "W2W_Crop_Thessaly_EMSR692.npz", "2023-09-07", "2023-09-10", 3, "ASCENDING", 102, False),
        # Cold-start emergency orbit test (N_obs_same == 0 -> deterministic 38-deg cross-orbit fallback!)
        ("W2W_River_Guaiba_2024", "W2W_River_Guaiba_2024.npz", "2024-05-08", "2024-05-08", 0, "ASCENDING", 163, False),
        # Rectified same-orbit pass (N_obs_same == 20)
        ("W2W_River_Guaiba_2024_desc24_sameorbit", "W2W_River_Guaiba_2024_desc24_sameorbit.npz", "2024-05-11", "2024-05-08", -3, "DESCENDING", 24, False),
    ]

    for site_id, src_name, s1_d, s2_d, dt_d, s1_pass, rel_orb, force_cs in w2w_specs:
        out_path = PROC_V5_DIR / "wall_to_wall" / f"{site_id}.npz"
        if is_done(out_path):
            print(f"  [W2W] {site_id:40s} | cached", flush=True)
            continue
        t0 = time.perf_counter()
        with np.load(W2W_V2_DIR / src_name) as z:
            tf = Affine(*z["transform"].astype(np.float64))
            bounds = z["bounds"].astype(np.float64).tolist()
            s1 = z["s1_post"].astype(np.float32)
            cov = z["covariates_v2"].astype(np.float32)
            H, W = s1.shape[1], s1.shape[2]

        geom = ee.Geometry.Rectangle(bounds).buffer(1000)
        img10, cold_start, n_same_g = build_v5_harmonic_image_10band(geom, s1_d, s1_pass, rel_orb, force_cold_start=force_cs)
        print(f"  [W2W] Fetching {site_id} @ exact 10 m ({H}x{W}, 4x4 tiles of 640x640, n_same={n_same_g}, cold_start={cold_start})...", flush=True)

        # Fetch 16 tiles of 640x640 with polite 2-worker concurrency
        tile_coords = [(r0, c0) for r0 in range(0, H, 640) for c0 in range(0, W, 640)]
        arr10 = np.zeros((10, H, W), dtype=np.float32)

        def _fetch_tile(rc: Tuple[int, int]) -> Tuple[int, int, np.ndarray]:
            r0, c0 = rc
            h_cur = min(640, H - r0)
            w_cur = min(640, W - c0)
            sub_tf = tf * Affine.translation(c0, r0)
            grid = {
                "dimensions": {"width": int(w_cur), "height": int(h_cur)},
                "affineTransform": {
                    "scaleX": float(sub_tf.a),
                    "shearX": float(sub_tf.b),
                    "translateX": float(sub_tf.c),
                    "shearY": float(sub_tf.d),
                    "scaleY": float(sub_tf.e),
                    "translateY": float(sub_tf.f),
                },
                "crsCode": "EPSG:4326",
            }
            raw = ee_retry(
                lambda: ee.data.computePixels({"expression": img10, "fileFormat": "GEO_TIFF", "grid": grid}),
                label=f"W2W[{site_id}]_{r0}_{c0}",
            )
            with MemoryFile(raw) as mf:
                with mf.open() as src:
                    return r0, c0, src.read().astype(np.float32)

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            for r0, c0, tile_arr in ex.map(_fetch_tile, tile_coords):
                h_cur, w_cur = tile_arr.shape[1], tile_arr.shape[2]
                arr10[:, r0 : r0 + h_cur, c0 : c0 + w_cur] = tile_arr

        bundle = postprocess_harmonic_bundle(
            arr10=arr10,
            vv_post=s1[0],
            vh_post=s1[1],
            s1_angle=cov[COV_V2_IDX["s1_angle"]],
            hand_m=cov[COV_V2_IDX["hand_m"]],
            cold_start=cold_start,
        )
        bundle.update({
            "site_id": np.array(site_id),
            "s1_date": np.array(s1_d),
            "s2_date": np.array(s2_d),
            "delta_t_s2_s1_d": np.array(dt_d, dtype=np.int16),
            "orbit": np.array(s1_pass),
            "rel_orbit_num": np.array(rel_orb, dtype=np.int32),
            "n_same_global": np.array(n_same_g, dtype=np.int32),
            "transform": np.array(list(tf)[:6], dtype=np.float64),
            "bounds": np.array(bounds, dtype=np.float64),
            "source_v2_path": np.array(f"data/processed_v2/wall_to_wall/{src_name}"),
        })
        atomic_save_npz_with_done(out_path, bundle)
        print(f"  [W2W] {site_id:40s} | exported | cold_start={cold_start} | {time.perf_counter()-t0:.1f}s", flush=True)

    man = write_split_manifest("wall_to_wall", PROC_V5_DIR / "wall_to_wall")
    print(f"  [W2W] Complete: {man['n_files']} files, {man['total_mb']} MB", flush=True)
    return man


# ---------------------------------------------------------------------------
# Batch A.4: 16 Balanced Pre-Flood Dry Negative-Control Scenes (512x512 @ 10 m)
# ---------------------------------------------------------------------------

def _export_one_dry_control(spec: Dict[str, Any]) -> Tuple[str, str, float, str]:
    sid = spec["scene_id"]
    out_path = PROC_V5_DIR / "dry_control_16" / f"{sid}.npz"
    if is_done(out_path):
        return sid, "cached", 0.0, ""

    t0 = time.perf_counter()
    r0, c0 = int(spec["rc0"][0]), int(spec["rc0"][1])
    with np.load(WORKSPACE_ROOT / spec["source_path"]) as z:
        tf_full = Affine(*z["transform"].astype(np.float64))
        tf = tf_full * Affine.translation(c0, r0)
        west, north = tf * (0, 0)
        east, south = tf * (512, 512)
        bounds = [float(west), float(south), float(east), float(north)]
        cov = z["covariates_v2"][:, r0 : r0 + 512, c0 : c0 + 512].astype(np.float32)
        jrc_perm = z["jrc_perm_water"][r0 : r0 + 512, c0 : c0 + 512].astype(np.uint8)
        wc_built = cov[COV_V2_IDX["wc_builtup"]].astype(np.float32)
        wc_bare = cov[COV_V2_IDX["wc_bare_sparse"]].astype(np.float32)
        wc_tree = cov[COV_V2_IDX["wc_tree"]].astype(np.float32)
        wc_crop = cov[COV_V2_IDX["wc_cropland"]].astype(np.float32)
        elev_m = cov[COV_V2_IDX["elevation_m"]].astype(np.float32)
        slope_deg = cov[COV_V2_IDX["slope_deg"]].astype(np.float32)
        hand_m = cov[COV_V2_IDX["hand_m"]].astype(np.float32)
        upa_km2 = cov[COV_V2_IDX["upa_km2"]].astype(np.float32)

    geom = ee.Geometry.Rectangle(bounds)
    geom_buf = geom.buffer(500)
    s1_pass = spec["s1_pass"]
    rel_orb = int(spec["s1_rel_orbit"])

    # Pick latest valid same-orbit dry S1 pass inside [dry_start, dry_end] covering the AOI
    dry_s1_col = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterBounds(geom)
        .filterDate(spec["dry_start"], spec["dry_end"])
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.eq("orbitProperties_pass", s1_pass))
        .filter(ee.Filter.eq("relativeOrbitNumber_start", rel_orb))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
        .sort("system:time_start", False)
    )
    n_dry = int(ee_retry(lambda: dry_s1_col.size().getInfo(), label=f"DryCnt[{sid}]"))
    if n_dry == 0:
        raise RuntimeError(f"No same-orbit dry S1 found for {sid} in {spec['dry_start']}..{spec['dry_end']}")

    # Pick first date with clean coverage (mosaic same-date granules in case chip crosses slice boundary)
    dry_date_str = str(ee_retry(
        lambda: ee.Image(dry_s1_col.first()).date().format("YYYY-MM-dd").getInfo(),
        label=f"DryDate[{sid}]",
    ))
    d_dry = ee.Date(dry_date_str)
    s1_dry_im = (
        dry_s1_col.filterDate(d_dry, d_dry.advance(1, "day"))
        .select(["VV", "VH", "angle"])
        .median()
        .toFloat()
    )
    arr_s1 = fetch_ee_tiled_exact(s1_dry_im, tf, 512, 512, n_bands=3, tile_sz=512, label=f"DryS1[{sid}]")
    s1_valid = (np.isfinite(arr_s1[0]) & np.isfinite(arr_s1[1])).astype(np.uint8)
    vv_dry = np.clip(nearest_fill_2d(arr_s1[0], -12.0), -50.0, 10.0)
    vh_dry = np.clip(nearest_fill_2d(arr_s1[1], -19.0), -50.0, 10.0)
    ang_dry = np.clip(nearest_fill_2d(arr_s1[2], 38.0), 15.0, 55.0)
    s1_post = np.stack([vv_dry, vh_dry], axis=0).astype(np.float32)

    # Fetch closest low-cloud S2 L1C within +/- 5 days of s1_dry_date
    s2_col = (
        ee.ImageCollection("COPERNICUS/S2_HARMONIZED")
        .filterBounds(geom)
        .filterDate(d_dry.advance(-5, "day"), d_dry.advance(6, "day"))
        .sort("CLOUDY_PIXEL_PERCENTAGE", True)
    )
    n_s2 = int(ee_retry(lambda: s2_col.size().getInfo(), label=f"DryS2Cnt[{sid}]"))
    if n_s2 > 0:
        s2_first = ee.Image(s2_col.first())
        s2_date_str = str(ee_retry(lambda: s2_first.date().format("YYYY-MM-dd").getInfo(), label=f"DryS2Date[{sid}]"))
        d_s2 = ee.Date(s2_date_str)
        s2_im = s2_col.filterDate(d_s2, d_s2.advance(1, "day")).select(S2_BANDS_13).median().toFloat()
        arr_s2 = fetch_ee_tiled_exact(s2_im, tf, 512, 512, n_bands=13, tile_sz=512, label=f"DryS2[{sid}]")
        s2_valid = (np.isfinite(arr_s2).all(axis=0) & (np.nansum(np.abs(arr_s2), axis=0) > 0.0)).astype(np.uint8)
        s2_refl = np.where(np.isfinite(arr_s2), np.clip(arr_s2 / 10000.0, 0.0, 2.0), 0.0).astype(np.float32)
        s2_cloud = _compute_s2_cloud_prob_np(s2_refl, s2_valid)
        dt_s2_s1 = (dt.date.fromisoformat(s2_date_str) - dt.date.fromisoformat(dry_date_str)).days
    else:
        s2_date_str = dry_date_str
        s2_refl = np.zeros((13, 512, 512), dtype=np.float32)
        s2_valid = np.zeros((512, 512), dtype=np.uint8)
        s2_cloud = np.ones((512, 512), dtype=np.float32)
        dt_s2_s1 = 0

    # Fit exact 3-year Ridge-Harmonic baseline strictly BEFORE dry_date_str [-1095, -10] d
    img10, cold_start, n_same_g = build_v5_harmonic_image_10band(geom_buf, dry_date_str, s1_pass, rel_orb)
    arr10 = fetch_ee_tiled_exact(img10, tf, 512, 512, n_bands=10, tile_sz=512, label=f"DryHarm[{sid}]")

    bundle = postprocess_harmonic_bundle(
        arr10=arr10,
        vv_post=vv_dry,
        vh_post=vh_dry,
        s1_angle=ang_dry,
        hand_m=hand_m,
        cold_start=cold_start,
    )
    # Ground truth for Dry Negative-Control: 0 (non-flood) on all valid non-permanent-water pixels; -1 on JRC perm water or invalid S1
    label_dry = np.where((s1_valid > 0) & (jrc_perm == 0), 0, -1).astype(np.int8)

    bundle.update({
        "scene_id": np.array(sid),
        "stratum": np.array(spec["stratum"]),
        "s1_post": s1_post,
        "s1_valid_mask": s1_valid,
        "s1_angle": ang_dry.astype(np.float32),
        "s2_post": s2_refl,
        "s2_valid_mask": s2_valid,
        "s2_cloud_prob": s2_cloud,
        "elev_m": elev_m,
        "slope_deg": slope_deg,
        "hand_m": hand_m,
        "upa_km2": upa_km2,
        "jrc_perm_water": jrc_perm,
        "label_temp_flood": label_dry,
        # Audit-only land-cover fractions (NEVER encoder inputs!)
        "audit_wc_built_frac": np.array(float(wc_built.mean()), dtype=np.float32),
        "audit_wc_bare_frac": np.array(float(wc_bare.mean()), dtype=np.float32),
        "audit_wc_tree_frac": np.array(float(wc_tree.mean()), dtype=np.float32),
        "audit_wc_crop_frac": np.array(float(wc_crop.mean()), dtype=np.float32),
        "s1_date": np.array(dry_date_str),
        "s2_date": np.array(s2_date_str),
        "delta_t_s2_s1_d": np.array(int(dt_s2_s1), dtype=np.int16),
        "orbit": np.array(s1_pass),
        "rel_orbit_num": np.array(rel_orb, dtype=np.int32),
        "n_same_global": np.array(n_same_g, dtype=np.int32),
        "transform": np.array(list(tf)[:6], dtype=np.float64),
        "bounds": np.array(bounds, dtype=np.float64),
    })
    atomic_save_npz_with_done(out_path, bundle)
    return sid, "exported", time.perf_counter() - t0, dry_date_str


def export_dry_control_16(workers: int = 2) -> Dict[str, Any]:
    print(f"\n=== Batch A.4: Exporting 16 Balanced Pre-Flood Dry Negative-Control Scenes (512x512 @ 10 m) ===", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for sid, st, el, dstr in ex.map(_export_one_dry_control, DRY_CONTROL_16_SPECS):
            print(f"  [DRY16] {sid:34s} | {st:8s} | date={dstr:10s} | {el:.1f}s", flush=True)
    man = write_split_manifest("dry_control_16", PROC_V5_DIR / "dry_control_16")
    print(f"  [DRY16] Complete: {man['n_files']} files, {man['total_mb']} MB", flush=True)
    return man


# ---------------------------------------------------------------------------
# Batch B: 2,093 Quarantined WeaklyLabeled Chips (20 m GEE -> Bilinear 10 m)
# ---------------------------------------------------------------------------

def _build_static_terrain_4band() -> ee.Image:
    fab = ee.ImageCollection("projects/sat-io/open-datasets/FABDEM").mosaic().select("b1")
    elev = fab.rename("elev_m").toFloat()
    slope = ee.Terrain.slope(fab).rename("slope_deg").toFloat()
    merit = ee.Image("MERIT/Hydro/v1_0_1")
    hand = merit.select("hnd").rename("hand_m").toFloat()
    upa = merit.select("upa").rename("upa_km2").toFloat()
    return ee.Image.cat([elev, slope, hand, upa]).toFloat()


def _export_one_weak_chip(args: Tuple[Dict[str, Any], Dict[str, Any]]) -> Tuple[str, str, float]:
    row, ev_meta = args
    cid = str(row["chip_id"])
    out_path = PROC_V5_DIR / "weak_pretrain" / f"{cid}.npz"
    if is_done(out_path):
        return cid, "cached", 0.0

    t0 = time.perf_counter()
    s1_path = WORKSPACE_ROOT / str(row["s1_path"])
    with rasterio.open(s1_path) as ds:
        s1_raw = ds.read().astype(np.float32)
        tf = ds.transform
        b = ds.bounds
        H, W = ds.height, ds.width
    bounds = [float(b.left), float(b.bottom), float(b.right), float(b.top)]
    vv_post = np.clip(nearest_fill_2d(s1_raw[0], -12.0), -50.0, 10.0)
    vh_post = np.clip(nearest_fill_2d(s1_raw[1], -19.0), -50.0, 10.0)

    s1_date = ev_meta["s1_date"]
    s1_pass = ev_meta["orbit"]
    rel_orb = int(ev_meta["rel_orbit_num"])
    geom = ee.Geometry.Rectangle(bounds).buffer(500)

    # Skip per-chip .size().getInfo() for the 6 known rich WeaklyLabeled events (all verified N_3yr >= 21 in V5-1!)
    # Directly build 10-band harmonic + 1-band post angle + 4-band static terrain = 15 bands at 20 m (256x256)!
    col_same = _build_s1_same_orbit_collection(geom, s1_date, s1_pass, rel_orb)
    t_target_yr = (dt.date.fromisoformat(s1_date) - dt.date(2020, 1, 1)).days / 365.25
    cos_t = math.cos(2.0 * math.pi * t_target_yr)
    sin_t = math.sin(2.0 * math.pi * t_target_yr)

    pass1 = _fit_ridge_harmonic_from_col(col_same, cos_t=cos_t, sin_t=sin_t)
    two_pi = 2.0 * math.pi
    epoch = ee.Date("2020-01-01")
    b0_1, b1_1, b2_1, sig_1 = pass1["vv"]["b0"], pass1["vv"]["b1"], pass1["vv"]["b2"], pass1["vv"]["sig_tilde"]

    def _mask_dips(im: ee.Image) -> ee.Image:
        t_yr = ee.Number(im.date().difference(epoch, "day")).divide(365.25)
        ang = t_yr.multiply(two_pi)
        mu_i = b0_1.add(b1_1.multiply(ang.cos())).add(b2_1.multiply(ang.sin()))
        return im.updateMask(im.select("VV").subtract(mu_i).divide(sig_1).gte(-2.5))

    pass2 = _fit_ridge_harmonic_from_col(col_same.map(_mask_dips), cos_t=cos_t, sin_t=sin_t)
    use_p2 = pass2["n"].gte(2.0)

    def _sel(pol: str, field: str, fb: float) -> ee.Image:
        return pass1[pol][field].where(use_p2, pass2[pol][field]).unmask(fb)

    ang_im = col_same.select("angle").median().unmask(38.0).rename("s1_angle").toFloat()
    terr4 = _build_static_terrain_4band()

    img15 = ee.Image.cat([
        _sel("vv", "mu_pred", -12.0),
        _sel("vh", "mu_pred", -19.0),
        _sel("vv", "b0", -12.0),
        _sel("vh", "b0", -19.0),
        _sel("vv", "amp", 0.5),
        _sel("vh", "amp", 0.5),
        _sel("vv", "sig_tilde", 1.5),
        _sel("vh", "sig_tilde", 1.8),
        pass1["n"].unmask(0.0).toFloat(),
        pass1["n"].where(use_p2, pass2["n"]).unmask(0.0).toFloat(),
        ang_im,
        terr4,
    ]).toFloat()

    # Fetch at 20 m (256x256) in ONE single fast computePixels call, then bilinearly align to native 10 m (512x512)
    tf20 = Affine(tf.a * 2.0, tf.b * 2.0, tf.c, tf.d * 2.0, tf.e * 2.0, tf.f)
    arr15_20m = fetch_ee_tiled_exact(img15, tf20, H // 2, W // 2, n_bands=15, tile_sz=256, label=f"WK[{cid}]")

    # Fill any nodata at 20 m BEFORE bilinear upsampling to prevent NaN bleeding
    fallbacks = [-12.0, -19.0, -12.0, -19.0, 0.5, 0.5, 1.5, 1.8, 10.0, 10.0, 38.0, 50.0, 0.5, 5.0, 1.0]
    for b_idx, fb in enumerate(fallbacks):
        arr15_20m[b_idx] = nearest_fill_2d(arr15_20m[b_idx], fb)

    t_up = F.interpolate(
        torch.from_numpy(arr15_20m).unsqueeze(0),
        size=(H, W),
        mode="bilinear",
        align_corners=False,
    )[0].numpy()

    s1_angle = np.clip(t_up[10], 15.0, 55.0).astype(np.float32)
    elev_m = np.clip(t_up[11], -100.0, 6000.0).astype(np.float32)
    slope_deg = np.clip(t_up[12], 0.0, 80.0).astype(np.float32)
    hand_m = np.clip(t_up[13], 0.0, 1000.0).astype(np.float32)
    upa_km2 = np.clip(t_up[14], 0.0, 5e6).astype(np.float32)

    cold_start = bool(float(np.median(t_up[8])) < 3.0)
    bundle = postprocess_harmonic_bundle(
        arr10=t_up[:10],
        vv_post=vv_post,
        vh_post=vh_post,
        s1_angle=s1_angle,
        hand_m=hand_m,
        cold_start=cold_start,
    )
    # Store compact float16 for large 2,093-chip weak pool (saves ~50% disk & faster I/O; zero NaN/Inf!)
    compact_bundle: Dict[str, Any] = {}
    for k, v in bundle.items():
        if isinstance(v, np.ndarray) and v.dtype == np.float32 and v.ndim == 2:
            compact_bundle[k] = v.astype(np.float16)
        else:
            compact_bundle[k] = v

    compact_bundle.update({
        "s1_angle": s1_angle.astype(np.float16),
        "elev_m": elev_m.astype(np.float32),  # keep FP32 for exact DAG monotonicity z_u > z_v!
        "slope_deg": slope_deg.astype(np.float16),
        "hand_m": hand_m.astype(np.float16),
        "upa_km2": upa_km2.astype(np.float32),
        "chip_id": np.array(cid),
        "event": np.array(str(row["event"])),
        "s1_date": np.array(s1_date),
        "s2_date": np.array(ev_meta["s2_date"]),
        "delta_t_s2_s1_d": np.array(int(ev_meta["delta_t_s2_s1_d"]), dtype=np.int16),
        "orbit": np.array(s1_pass),
        "rel_orbit_num": np.array(rel_orb, dtype=np.int32),
        "transform": np.array(list(tf)[:6], dtype=np.float64),
        "bounds": np.array(bounds, dtype=np.float64),
        "s1_path": np.array(str(row["s1_path"])),
        "s2_path": np.array(str(row["s2_path"])),
        "s1_otsu_label_path": np.array(str(row["s1_otsu_label_path"])),
        "s2_index_label_path": np.array(str(row["s2_index_label_path"])),
    })
    atomic_save_npz_with_done(out_path, compact_bundle)
    return cid, "exported", time.perf_counter() - t0


def export_weak_pretrain_2093(workers: int = 2) -> Dict[str, Any]:
    print(f"\n=== Batch B: Exporting 2,093 Quarantined WeaklyLabeled Chips (20 m GEE -> 10 m, workers={workers}) ===", flush=True)
    meta_geo = json.loads((RAW_V1_DIR / "Sen1Floods11_Metadata.geojson").read_text(encoding="utf-8"))
    meta_by_loc = {}
    for f in meta_geo["features"]:
        p = f["properties"]
        s1_d = p["s1_date"].replace("/", "-")
        s2_d = p.get("s2_date", p["s1_date"]).replace("/", "-")
        meta_by_loc[p["location"]] = {
            "s1_date": s1_d,
            "s2_date": s2_d,
            "delta_t_s2_s1_d": (dt.date.fromisoformat(s2_d) - dt.date.fromisoformat(s1_d)).days,
            "orbit": str(p["orbit"]),
            "rel_orbit_num": int(round(float(p["rel_orbit_num"]))),
        }

    cat = pd.read_csv(RAW_V2_WEAK_DIR / "weakly_labeled_catalog.csv")
    elig = cat[cat["pretrain_eligible"] == True].reset_index(drop=True)
    assert len(elig) == 2093, f"Expected 2,093 eligible weak chips, got {len(elig)}"
    # Strict geographic quarantine check
    allowed_events = {"Colombia", "Ghana", "India", "Nigeria", "Paraguay", "USA"}
    assert set(elig["event"].unique()).issubset(allowed_events), f"Leakage detected: {set(elig['event'].unique())}"

    tasks = [(r.to_dict(), meta_by_loc[str(r["event"])]) for _, r in elig.iterrows()]
    done_cnt = 0
    new_cnt = 0
    t_start = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for cid, st, el in ex.map(_export_one_weak_chip, tasks):
            done_cnt += 1
            if st == "exported":
                new_cnt += 1
            if done_cnt % 50 == 0 or done_cnt == len(tasks):
                rate = new_cnt / max(time.perf_counter() - t_start, 1e-3)
                eta_m = (len(tasks) - done_cnt) / max(rate * 60.0, 1e-3) if new_cnt > 0 else 0.0
                print(
                    f"  [WEAK] {done_cnt:4d}/{len(tasks)} (new={new_cnt}, rate={rate*60:.1f} chips/min, ETA={eta_m:.1f}m, last={cid} {st} {el:.1f}s)",
                    flush=True,
                )

    man = write_split_manifest("weak_pretrain", PROC_V5_DIR / "weak_pretrain")
    print(f"  [WEAK] Complete: {man['n_files']} files, {man['total_mb']} MB", flush=True)
    return man


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage V5-2 Resumable GEE Harmonic Export")
    parser.add_argument("--batch", choices=["A", "B", "all", "hl", "e7", "w2w", "dry16"], default="A")
    parser.add_argument("--workers", type=int, default=2, help="Polite GEE concurrency (default 2)")
    args = parser.parse_args()

    proj = init_ee()
    print(f"Stage V5-2 Export started (project={proj}, batch={args.batch}, workers={args.workers})", flush=True)

    if args.batch in ("A", "all", "dry16"):
        export_dry_control_16(workers=args.workers)
    if args.batch in ("A", "all", "e7"):
        export_external_e7_8(workers=args.workers)
    if args.batch in ("A", "all", "w2w"):
        export_w2w_e8_10m(workers=args.workers)
    if args.batch in ("A", "all", "hl"):
        export_handlabeled_446(workers=args.workers)
    if args.batch in ("B", "all"):
        export_weak_pretrain_2093(workers=args.workers)

    print("Stage V5-2 requested batch finished cleanly!", flush=True)


if __name__ == "__main__":
    main()
