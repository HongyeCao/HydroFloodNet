"""Stage V5-3 Datasets, Fast SSD Cache, 10-ch Invariant Feature Builders & Physical Recession-Lag Augmentation.

Strictly uses `python`.
Never alters any V4 data or raw files.

Canonical 10-Channel Invariant Harmonic-Terrain Stack (`V5_SAR_10CH_NAMES`):
  0: z_VV_n          = clip(z_VV / 4.0, -3.0, 3.0)
  1: z_VH_n          = clip(z_VH / 4.0, -3.0, 3.0)        # retains full cross-pol vegetated wetland signal
  2: gamma0_VV_n     = clip((VV_post + d_gamma(theta) + 12.0) / 6.0, -6.0, 4.0)
  3: dVV_harm_n      = clip(delta_VV_harm / 5.0, -6.0, 6.0)
  4: beta0_VV_g0_n   = clip((beta0_VV + d_gamma(theta) + 12.0) / 6.0, -6.0, 4.0)
  5: A_VV_n          = clip(A_VV / 3.0, 0.0, 4.0)
  6: sigma_VV_n      = clip(sigma_tilde_VV / 3.0, 0.0, 4.0)
  7: hand_n          = clip(log1p(max(HAND, 0)) / 4.0, 0.0, 2.5)
  8: slope_n         = clip(log1p(max(slope, 0)) / 3.5, 0.0, 2.0)
  9: upa_n           = clip(log10(1.0 + max(UPA, 0)) / 5.0, 0.0, 1.5)

BANNED from neural encoder weights:
  - Raw elevation z (m) [saved strictly separately for non-learned coastal stability mask m_stab!]
  - Retrospective ESA WorldCover 2021
  - Coarse 500 m MODIS LAI
  - Raw s1_angle (used strictly via physical 38-deg cosine gamma0 normalization)
"""

from __future__ import annotations

import concurrent.futures
import math
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import rasterio
import torch
import torch.nn.functional as F
from scipy.ndimage import binary_dilation, binary_erosion, gaussian_filter
from torch.utils.data import Dataset

from scripts.models_v2.dataset_v2 import COV_V2_IDX

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
PROC_V2_DIR = WORKSPACE_ROOT / "data" / "processed_v2"
PROC_V5_DIR = WORKSPACE_ROOT / "data" / "processed_v5"
DAG_CACHE_DIR = PROC_V5_DIR / "dag_cache"
RAW_V2_WEAK_DIR = WORKSPACE_ROOT / "data" / "raw_v2" / "weakly_labeled"
FASTCACHE_V5_DIR = Path(os.environ.get("V5_FASTCACHE_DIR", "/tmp/hydrofloodnet_v5_fastcache"))

V5_SAR_10CH_NAMES: List[str] = [
    "z_VV_n",
    "z_VH_n",
    "gamma0_VV_n",
    "dVV_harm_n",
    "beta0_VV_g0_n",
    "A_VV_n",
    "sigma_VV_n",
    "hand_n",
    "slope_n",
    "upa_n",
]

V5_CAUSAL90D_10CH_NAMES: List[str] = [
    "gamma0_VV_post_n",
    "gamma0_VH_post_n",
    "pol_diff_n",
    "gamma0_pre90_VV_n",
    "gamma0_pre90_VH_n",
    "dVV_90d_n",
    "dVH_90d_n",
    "hand_n",
    "slope_n",
    "upa_n",
]


def _gamma0_corr_db_np(angle_deg: np.ndarray) -> np.ndarray:
    ang = np.where(np.isfinite(angle_deg) & (angle_deg > 1.0), angle_deg, 38.0).astype(np.float32)
    ang = np.clip(ang, 15.0, 55.0)
    cos_ratio = np.maximum(np.cos(np.deg2rad(ang)) / math.cos(math.radians(38.0)), 0.3)
    return (-10.0 * np.log10(cos_ratio)).astype(np.float32)


def build_v5_sar_10ch_np(
    s1_post: np.ndarray,
    z_vv: np.ndarray,
    z_vh: np.ndarray,
    delta_vv_harm: np.ndarray,
    beta0_vv: np.ndarray,
    a_vv: np.ndarray,
    sigma_tilde_vv: np.ndarray,
    s1_angle: np.ndarray,
    hand_m: np.ndarray,
    slope_deg: np.ndarray,
    upa_km2: np.ndarray,
    cold_start: bool = False,
) -> np.ndarray:
    """Build exact 10-channel invariant harmonic-terrain stack (10, H, W) float32."""
    gcorr = _gamma0_corr_db_np(s1_angle)
    vv_g0 = s1_post[0].astype(np.float32) + gcorr
    # If cold_start==True, beta0_vv was already fit in 38-deg gamma0 space!
    b0_g0 = beta0_vv.astype(np.float32) if cold_start else (beta0_vv.astype(np.float32) + gcorr)

    c0 = np.clip(z_vv.astype(np.float32) / 4.0, -3.0, 3.0)
    c1 = np.clip(z_vh.astype(np.float32) / 4.0, -3.0, 3.0)
    c2 = np.clip((vv_g0 + 12.0) / 6.0, -6.0, 4.0)
    c3 = np.clip(delta_vv_harm.astype(np.float32) / 5.0, -6.0, 6.0)
    c4 = np.clip((b0_g0 + 12.0) / 6.0, -6.0, 4.0)
    c5 = np.clip(a_vv.astype(np.float32) / 3.0, 0.0, 4.0)
    c6 = np.clip(sigma_tilde_vv.astype(np.float32) / 3.0, 0.0, 4.0)
    c7 = np.clip(np.log1p(np.maximum(hand_m.astype(np.float32), 0.0)) / 4.0, 0.0, 2.5)
    c8 = np.clip(np.log1p(np.maximum(slope_deg.astype(np.float32), 0.0)) / 3.5, 0.0, 2.0)
    c9 = np.clip(np.log10(1.0 + np.maximum(upa_km2.astype(np.float32), 0.0)) / 5.0, 0.0, 1.5)

    out = np.stack([c0, c1, c2, c3, c4, c5, c6, c7, c8, c9], axis=0).astype(np.float32)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def build_v5_causal90d_10ch_np(
    s1_post: np.ndarray,
    s1_pre_vv: np.ndarray,
    s1_pre_vh: np.ndarray,
    delta_vv_90d: np.ndarray,
    delta_vh_90d: np.ndarray,
    s1_angle: np.ndarray,
    hand_m: np.ndarray,
    slope_deg: np.ndarray,
    upa_km2: np.ndarray,
) -> np.ndarray:
    """Build matched 10-channel 90-day causal SAR+terrain stack for M0_Causal90d_LeanBase (ZERO WorldCover/raw z)."""
    gcorr = _gamma0_corr_db_np(s1_angle)
    vv_g0 = s1_post[0].astype(np.float32) + gcorr
    vh_g0 = s1_post[1].astype(np.float32) + gcorr
    pre_vv_g0 = s1_pre_vv.astype(np.float32) + gcorr
    pre_vh_g0 = s1_pre_vh.astype(np.float32) + gcorr

    c0 = np.clip((vv_g0 + 12.0) / 6.0, -6.0, 4.0)
    c1 = np.clip((vh_g0 + 19.0) / 6.0, -6.0, 4.0)
    c2 = np.clip(((s1_post[1] - s1_post[0]) + 7.0) / 4.0, -5.0, 5.0)
    c3 = np.clip((pre_vv_g0 + 12.0) / 6.0, -6.0, 4.0)
    c4 = np.clip((pre_vh_g0 + 19.0) / 6.0, -6.0, 4.0)
    c5 = np.clip(delta_vv_90d.astype(np.float32) / 5.0, -6.0, 6.0)
    c6 = np.clip(delta_vh_90d.astype(np.float32) / 5.0, -6.0, 6.0)
    c7 = np.clip(np.log1p(np.maximum(hand_m.astype(np.float32), 0.0)) / 4.0, 0.0, 2.5)
    c8 = np.clip(np.log1p(np.maximum(slope_deg.astype(np.float32), 0.0)) / 3.5, 0.0, 2.0)
    c9 = np.clip(np.log10(1.0 + np.maximum(upa_km2.astype(np.float32), 0.0)) / 5.0, 0.0, 1.5)

    out = np.stack([c0, c1, c2, c3, c4, c5, c6, c7, c8, c9], axis=0).astype(np.float32)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def prepare_v5_optical_inputs(
    s2: torch.Tensor,
    s2_cloud_prob: Optional[torch.Tensor] = None,
    s2_valid_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build deterministic 16-ch optical tensor + clear visibility mask in [0, 1].
    Guarantees opt_in == 0 and clear_vis == 0 wherever masked."""
    dtype = s2.dtype
    if s2_valid_mask is None:
        valid = (s2.abs().sum(dim=1, keepdim=True) > 1e-6).to(dtype)
    else:
        valid = s2_valid_mask.to(dtype)
        if valid.ndim == 3:
            valid = valid.unsqueeze(1)

    if s2_cloud_prob is None:
        cloud = (1.0 - valid).clamp(0.0, 1.0)
    else:
        cloud = s2_cloud_prob.to(dtype)
        if cloud.ndim == 3:
            cloud = cloud.unsqueeze(1)
        cloud = cloud.clamp(0.0, 1.0)

    clear_vis = (valid * (1.0 - cloud)).clamp(0.0, 1.0)
    # Zero out non-clear optical pixels cleanly so occluded reflectance cannot leak
    s2_masked = s2 * valid
    b3 = s2_masked[:, 2:3]
    b8 = s2_masked[:, 7:8]
    b11 = s2_masked[:, 11:12]
    mndwi = ((b3 - b11) / (b3 + b11 + 1e-4)).clamp(-1.0, 1.0) * valid
    ndwi = ((b3 - b8) / (b3 + b8 + 1e-4)).clamp(-1.0, 1.0) * valid
    s2_scaled = (s2_masked * 3.0).clamp(0.0, 4.0)
    opt_in = torch.cat([s2_scaled, mndwi, ndwi, clear_vis], dim=1)
    return opt_in, clear_vis


def generate_synthetic_cloud_mask(H: int, W: int, rng: np.random.Generator) -> np.ndarray:
    """Realistic multi-scale smooth spatial cloud occlusion probability map in [0, 1]."""
    grid = rng.standard_normal((max(8, H // 32), max(8, W // 32))).astype(np.float32)
    t = F.interpolate(torch.from_numpy(grid).view(1, 1, *grid.shape), size=(H, W), mode="bilinear", align_corners=False)[0, 0].numpy()
    t = gaussian_filter(t, sigma=float(rng.uniform(4.0, 10.0)))
    t = (t - t.mean()) / (t.std() + 1e-5)
    cov_frac = float(rng.uniform(0.25, 0.85))
    thresh = np.quantile(t, 1.0 - cov_frac)
    cloud = np.clip((t - thresh) / 0.65, 0.0, 1.0).astype(np.float32)
    return cloud


def apply_physical_recession_lag_aug(
    s2: np.ndarray,
    s2_valid: np.ndarray,
    s2_cloud: np.ndarray,
    label: np.ndarray,
    hand_m: np.ndarray,
    slope_deg: np.ndarray,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Physical Recession-Lag Augmentation for M4 training (keeps S1 & GT label fixed at t_S1!).

    Samples synthetic lag |dt_syn| in [1.0, 4.0] days and applies HAND/slope-ordered
    morphological flood shoreline recession (positive lag: S2 sees drained margins) or
    advance (negative lag: S2 sees expanded low-HAND water) to S2 reflectance only.
    """
    clear = (s2_valid > 0) & (s2_cloud < 0.45)
    water = (label == 1) & clear
    dry = (label == 0) & clear
    if water.sum() < 200 or dry.sum() < 500:
        return s2, s2_valid, s2_cloud, 0.0

    dt_syn = float(rng.uniform(1.0, 4.0))
    rad = int(np.clip(round(dt_syn * 2.2), 2, 9))
    drain_score = hand_m + 2.5 * slope_deg
    s2_out = s2.copy()

    if rng.random() < 0.70:
        # Post-crest recession: S2 arrives AFTER floodwaters drained from higher-HAND/sloped fringes
        eroded = binary_erosion(water, iterations=rad)
        fringe = water & (~eroded)
        if fringe.sum() > 50:
            # Preferentially drain the upper 75% highest-drainage fringe pixels
            q_thr = float(np.quantile(drain_score[fringe], 0.25))
            receded = fringe & (drain_score >= q_thr)
            dry_med = np.median(s2[:, dry], axis=1).astype(np.float32)
            dry_std = np.clip(np.std(s2[:, dry], axis=1).astype(np.float32), 0.003, 0.04)
            n_rec = int(receded.sum())
            synth_dry = dry_med[:, None] + rng.normal(0.0, 0.5, size=(s2.shape[0], n_rec)).astype(np.float32) * dry_std[:, None]
            s2_out[:, receded] = np.clip(synth_dry, 0.0, 1.5)
    else:
        # Pre-crest advance / shifted inundation: S2 sees water expanded onto lowest-HAND adjacent dry margins
        dilated = binary_dilation(water, iterations=max(2, rad // 2))
        margin = dilated & dry
        if margin.sum() > 50:
            q_thr = float(np.quantile(drain_score[margin], 0.65))
            expanded = margin & (drain_score <= q_thr)
            wat_med = np.median(s2[:, water], axis=1).astype(np.float32)
            wat_std = np.clip(np.std(s2[:, water], axis=1).astype(np.float32), 0.002, 0.03)
            n_exp = int(expanded.sum())
            synth_wat = wat_med[:, None] + rng.normal(0.0, 0.5, size=(s2.shape[0], n_exp)).astype(np.float32) * wat_std[:, None]
            s2_out[:, expanded] = np.clip(synth_wat, 0.0, 1.5)

    # Mild accompanying cloud perturbation (30% of lagged scenes)
    s2_cloud_out = s2_cloud.copy()
    if rng.random() < 0.30:
        cm = generate_synthetic_cloud_mask(s2.shape[1], s2.shape[2], rng)
        s2_cloud_out = np.maximum(s2_cloud_out, cm * 0.7)

    return s2_out, s2_valid, s2_cloud_out, dt_syn


# ---------------------------------------------------------------------------
# Fast Unpackers to Native Linux SSD (/tmp/hydrofloodnet_v5_fastcache/)
# ---------------------------------------------------------------------------

def _unpack_one_hl(cid: str) -> str:
    dst = FASTCACHE_V5_DIR / "handlabeled" / f"{cid}.pt"
    if dst.exists() and dst.stat().st_size > 0:
        return cid

    with np.load(PROC_V2_DIR / f"{cid}.npz") as zv2, \
         np.load(PROC_V5_DIR / "handlabeled" / f"{cid}.npz") as zv5, \
         np.load(DAG_CACHE_DIR / "handlabeled" / f"{cid}_dag.npz") as zd:
        s1 = zv2["s1"].astype(np.float32)
        s2 = zv2["s2"].astype(np.float32)
        cov = zv2["covariates_v2"].astype(np.float32)
        s1_angle = cov[COV_V2_IDX["s1_angle"]]
        elev_m = cov[COV_V2_IDX["elevation_m"]]
        slope_deg = cov[COV_V2_IDX["slope_deg"]]
        hand_m = cov[COV_V2_IDX["hand_m"]]
        upa_km2 = cov[COV_V2_IDX["upa_km2"]]

        cold_start = bool(int(zv5["cold_start_flag"]))
        x_harm10 = build_v5_sar_10ch_np(
            s1_post=s1,
            z_vv=zv5["z_VV"],
            z_vh=zv5["z_VH"],
            delta_vv_harm=zv5["delta_VV_harm"],
            beta0_vv=zv5["beta0_VV"],
            a_vv=zv5["A_VV"],
            sigma_tilde_vv=zv5["sigma_tilde_VV"],
            s1_angle=s1_angle,
            hand_m=hand_m,
            slope_deg=slope_deg,
            upa_km2=upa_km2,
            cold_start=cold_start,
        )
        x_c90d10 = build_v5_causal90d_10ch_np(
            s1_post=s1,
            s1_pre_vv=cov[COV_V2_IDX["s1_pre_vv"]],
            s1_pre_vh=cov[COV_V2_IDX["s1_pre_vh"]],
            delta_vv_90d=cov[COV_V2_IDX["delta_vv"]],
            delta_vh_90d=cov[COV_V2_IDX["delta_vh"]],
            s1_angle=s1_angle,
            hand_m=hand_m,
            slope_deg=slope_deg,
            upa_km2=upa_km2,
        )

        # Clean S1 valid mask applied to label
        lbl = zv2["label"].astype(np.int8).copy()
        lbl[zv2["s1_valid_mask"] == 0] = -1

        obj = {
            "chip_id": cid,
            "event": str(zv5["event"]),
            "split": str(zv5["split"]),
            "delta_t_s2_s1_d": float(zv5["delta_t_s2_s1_d"]),
            "s1": torch.from_numpy(s1.astype(np.float16)),
            "x_harm10": torch.from_numpy(x_harm10.astype(np.float16)),
            "x_c90d10": torch.from_numpy(x_c90d10.astype(np.float16)),
            "s2": torch.from_numpy(s2.astype(np.float16)),
            "s2_valid_mask": torch.from_numpy(zv2["s2_valid_mask"].astype(np.uint8)),
            "s2_cloud_prob": torch.from_numpy(zv2["s2_cloud_prob"].astype(np.float16)),
            "label": torch.from_numpy(lbl),
            "jrc_perm_water": torch.from_numpy(zv2["jrc_perm_water"].astype(np.uint8)),
            "S_arid_playa": torch.from_numpy(zv5["S_arid_playa"].astype(np.float16)),
            "log1p_n_obs": torch.from_numpy(np.log1p(zv5["n_obs_same"].astype(np.float32)).astype(np.float16)),
            "sigma_tilde_VV": torch.from_numpy(zv5["sigma_tilde_VV"].astype(np.float16)),
            "z_VV": torch.from_numpy(zv5["z_VV"].astype(np.float16)),
            "elev_m": torch.from_numpy(elev_m.astype(np.float32)),
            "hand_m": torch.from_numpy(hand_m.astype(np.float16)),
            "slope_deg": torch.from_numpy(slope_deg.astype(np.float16)),
            # Precomputed verified 0.00%-cycle DAG cache
            "dag_soft_assign_9": torch.from_numpy(zd["soft_assign_9"].astype(np.float16)),
            "dag_mask": torch.from_numpy(zd["dag_mask"].astype(np.bool_)),
            "dag_m_stab": torch.from_numpy(zd["m_stab"].astype(np.float16)),
            "dag_node_z": torch.from_numpy(zd["node_z"].astype(np.float32)),
            "dag_node_hand": torch.from_numpy(zd["node_hand"].astype(np.float16)),
        }

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".pt.tmp")
    torch.save(obj, tmp)
    os.replace(tmp, dst)
    return cid


def unpack_v5_handlabeled_fastcache(workers: int = 8) -> Path:
    cat = pd.read_csv(PROC_V2_DIR / "chip_catalog_v2.csv")
    cids = cat["chip_id"].astype(str).tolist()
    out_dir = FASTCACHE_V5_DIR / "handlabeled"
    out_dir.mkdir(parents=True, exist_ok=True)
    missing = [c for c in cids if not (out_dir / f"{c}.pt").exists()]
    if missing:
        print(f"[V5-CACHE] Unpacking {len(missing)}/446 HandLabeled chips to {out_dir}...", flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            list(ex.map(_unpack_one_hl, missing))
        print(f"[V5-CACHE] HandLabeled fastcache ready ({len(cids)} files).", flush=True)
    return out_dir


def _compute_s2_cloud_np(s2_refl: np.ndarray, s2_valid: np.ndarray) -> np.ndarray:
    b2, b3, b4, b10, b11 = s2_refl[1], s2_refl[2], s2_refl[3], s2_refl[10], s2_refl[11]
    vis_min = np.minimum(np.minimum(b2, b3), b4)
    c_bright = np.clip((vis_min - 0.18) / 0.27, 0.0, 1.0)
    c_cirrus = np.clip((b10 - 0.012) / 0.035, 0.0, 1.0)
    ndsi = (b3 - b11) / (b3 + b11 + 1e-6)
    not_snow = np.clip((0.75 - ndsi) / 0.25, 0.0, 1.0)
    cp = np.maximum(c_bright * not_snow, c_cirrus)
    return np.where(s2_valid > 0, cp, 1.0).astype(np.float32)


def _unpack_one_weak(cid: str) -> Tuple[str, float, float]:
    dst = FASTCACHE_V5_DIR / "weak_pretrain" / f"{cid}.pt"
    if dst.exists() and dst.stat().st_size > 0:
        d = torch.load(dst, map_location="cpu", weights_only=False)
        return cid, float(d["agree_frac"]), float(d["water_frac"])

    with np.load(PROC_V5_DIR / "weak_pretrain" / f"{cid}.npz") as zv5:
        with rasterio.open(WORKSPACE_ROOT / str(zv5["s1_path"])) as ds:
            s1_raw = ds.read().astype(np.float32)
        with rasterio.open(WORKSPACE_ROOT / str(zv5["s2_path"])) as ds:
            s2_raw = ds.read().astype(np.float32)
        with rasterio.open(WORKSPACE_ROOT / str(zv5["s1_otsu_label_path"])) as ds:
            otsu_raw = ds.read(1).astype(np.int16)
        with rasterio.open(WORKSPACE_ROOT / str(zv5["s2_index_label_path"])) as ds:
            s2l_raw = ds.read(1).astype(np.int16)

        s1_valid = (np.isfinite(s1_raw[0]) & np.isfinite(s1_raw[1])).astype(np.uint8)
        s1 = np.where(np.isfinite(s1_raw), np.clip(s1_raw, -50.0, 10.0), -12.0).astype(np.float32)

        s2_fin = np.isfinite(s2_raw).all(axis=0)
        s2_nz = np.nansum(np.abs(s2_raw), axis=0) > 0.0
        s2_valid = (s2_fin & s2_nz).astype(np.uint8)
        s2 = np.where(np.isfinite(s2_raw), np.clip(s2_raw / 10000.0, 0.0, 2.0), 0.0).astype(np.float32)
        s2_cloud = _compute_s2_cloud_np(s2, s2_valid)

        s2l_ok = np.isin(s2l_raw, [0, 1]) & (s2_valid > 0) & (s2_cloud < 0.50)
        otsu_ok = np.isin(otsu_raw, [0, 1]) & (s1_valid > 0)
        y_weak = np.full(otsu_raw.shape, -1, dtype=np.int8)
        y_weak[otsu_ok] = otsu_raw[otsu_ok].astype(np.int8)
        y_weak[s2l_ok] = s2l_raw[s2l_ok].astype(np.int8)
        y_weak[s1_valid == 0] = -1

        both = s2l_ok & otsu_ok
        agree_frac = float((s2l_raw[both] == otsu_raw[both]).mean()) if both.any() else 0.70
        v_y = y_weak >= 0
        water_frac = float((y_weak[v_y] == 1).mean()) if v_y.any() else 0.0

        s1_angle = zv5["s1_angle"].astype(np.float32)
        hand_m = zv5["hand_m"].astype(np.float32)
        slope_deg = zv5["slope_deg"].astype(np.float32)
        upa_km2 = zv5["upa_km2"].astype(np.float32)
        elev_m = zv5["elev_m"].astype(np.float32)
        cold_start = bool(int(zv5["cold_start_flag"]))

        x_harm10 = build_v5_sar_10ch_np(
            s1_post=s1,
            z_vv=zv5["z_VV"].astype(np.float32),
            z_vh=zv5["z_VH"].astype(np.float32),
            delta_vv_harm=zv5["delta_VV_harm"].astype(np.float32),
            beta0_vv=zv5["beta0_VV"].astype(np.float32),
            a_vv=zv5["A_VV"].astype(np.float32),
            sigma_tilde_vv=zv5["sigma_tilde_VV"].astype(np.float32),
            s1_angle=s1_angle,
            hand_m=hand_m,
            slope_deg=slope_deg,
            upa_km2=upa_km2,
            cold_start=cold_start,
        )

        # Downsample 512 -> 384 for ultra-fast Stage-1 weak pretraining I/O & VRAM (or keep 384x384!)
        # Keeping native 512x512 in float16 is only ~14 MB/chip -> 2093 * 14 MB = 29 GB (plenty on 557 GB /tmp!)
        obj = {
            "chip_id": cid,
            "event": str(zv5["event"]),
            "agree_frac": agree_frac,
            "water_frac": water_frac,
            "delta_t_s2_s1_d": float(zv5["delta_t_s2_s1_d"]),
            "s1": torch.from_numpy(s1.astype(np.float16)),
            "x_harm10": torch.from_numpy(x_harm10.astype(np.float16)),
            "s2": torch.from_numpy(s2.astype(np.float16)),
            "s2_valid_mask": torch.from_numpy(s2_valid),
            "s2_cloud_prob": torch.from_numpy(s2_cloud.astype(np.float16)),
            "label": torch.from_numpy(y_weak),
            "S_arid_playa": torch.from_numpy(zv5["S_arid_playa"].astype(np.float16)),
            "log1p_n_obs": torch.from_numpy(np.log1p(zv5["n_obs_same"].astype(np.float32)).astype(np.float16)),
            "sigma_tilde_VV": torch.from_numpy(zv5["sigma_tilde_VV"].astype(np.float16)),
            "z_VV": torch.from_numpy(zv5["z_VV"].astype(np.float16)),
            "elev_m": torch.from_numpy(elev_m.astype(np.float32)),
            "hand_m": torch.from_numpy(hand_m.astype(np.float16)),
            "slope_deg": torch.from_numpy(slope_deg.astype(np.float16)),
        }

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".pt.tmp")
    torch.save(obj, tmp)
    os.replace(tmp, dst)
    return cid, agree_frac, water_frac


def unpack_v5_weak_fastcache(workers: int = 8) -> Tuple[Path, pd.DataFrame]:
    cat = pd.read_csv(RAW_V2_WEAK_DIR / "weakly_labeled_catalog.csv")
    elig = cat[cat["pretrain_eligible"] == True].reset_index(drop=True)
    cids = elig["chip_id"].astype(str).tolist()
    out_dir = FASTCACHE_V5_DIR / "weak_pretrain"
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_csv = out_dir / "weak_quality_index.csv"

    missing = [c for c in cids if not (out_dir / f"{c}.pt").exists()]
    if missing or not meta_csv.exists():
        print(f"[V5-CACHE] Unpacking {len(missing)}/2093 WeakPretrain chips to {out_dir}...", flush=True)
        rows = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            for cid, agr, wf in ex.map(_unpack_one_weak, cids):
                rows.append({"chip_id": cid, "agree_frac": agr, "water_frac": wf})
        df = pd.DataFrame(rows)
        df.to_csv(meta_csv, index=False)
        print(f"[V5-CACHE] WeakPretrain fastcache ready ({len(df)} files).", flush=True)
        return out_dir, df
    return out_dir, pd.read_csv(meta_csv)


# ---------------------------------------------------------------------------
# PyTorch Datasets
# ---------------------------------------------------------------------------

class Sen1Floods11V5Dataset(Dataset):
    """Unified V5 HandLabeled Dataset (`train` 275 / `val` 58 / `test` 113) at native 512x512.

    Supports:
      - `sar_mode="harmonic10"` (M1-M4 & fair-input baselines) or `"causal90d"` (M0)
      - Structured modality dropout (`full_s2_drop_prob`, `cloud_occlude_prob`)
      - Physical Recession-Lag Augmentation (`recession_lag_prob`, enabled ONLY for M4!)
      - Preserves clean un-dropped `s2_teacher` for LUPI privileged distillation
      - Directly returns verified precomputed 0%-cycle DAG cache when `augment=False`!
    """

    def __init__(
        self,
        split: str = "train",
        sar_mode: str = "harmonic10",
        augment: bool = False,
        full_s2_drop_prob: float = 0.50,
        cloud_occlude_prob: float = 0.30,
        recession_lag_prob: float = 0.0,
        seed: int = 42,
    ):
        self.split = split
        self.sar_mode = sar_mode
        self.augment = augment
        self.full_s2_drop_prob = full_s2_drop_prob
        self.cloud_occlude_prob = cloud_occlude_prob
        self.recession_lag_prob = recession_lag_prob
        self.base_seed = seed

        cat = pd.read_csv(PROC_V2_DIR / "chip_catalog_v2.csv")
        sub = cat[cat["split"] == split].reset_index(drop=True)
        self.chip_ids: List[str] = sub["chip_id"].astype(str).tolist()
        self.cache_dir = FASTCACHE_V5_DIR / "handlabeled"
        if not (self.cache_dir / f"{self.chip_ids[0]}.pt").exists():
            unpack_v5_handlabeled_fastcache()

    def __len__(self) -> int:
        return len(self.chip_ids)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        cid = self.chip_ids[idx]
        d = torch.load(self.cache_dir / f"{cid}.pt", map_location="cpu", weights_only=False)

        x_sar = (d["x_c90d10"] if self.sar_mode == "causal90d" else d["x_harm10"]).float()
        s1 = d["s1"].float()
        s2 = d["s2"].float()
        s2_vm = d["s2_valid_mask"].clone()
        s2_cp = d["s2_cloud_prob"].float()
        lbl = d["label"].long()
        jrc = d["jrc_perm_water"].clone()
        s_arid = d["S_arid_playa"].float()
        log1p_n = d["log1p_n_obs"].float()
        sig_vv = d["sigma_tilde_VV"].float()
        z_vv = d["z_VV"].float()
        elev = d["elev_m"].float()
        hand = d["hand_m"].float()
        slope = d["slope_deg"].float()
        abs_dt = abs(float(d["delta_t_s2_s1_d"]))

        # Keep clean teacher optical copy BEFORE dropout/recession lag
        s2_teacher = s2.clone()
        s2_teacher_vm = s2_vm.clone()
        s2_teacher_cp = s2_cp.clone()

        use_precomp_dag = not self.augment
        if self.augment:
            rng = np.random.default_rng()
            # Geometric 90-deg dihedral augmentations (exact pixel alignment across all tensors)
            k_rot = int(rng.integers(0, 4))
            do_hf = bool(rng.random() < 0.5)
            do_vf = bool(rng.random() < 0.5)

            def _geom(t: torch.Tensor) -> torch.Tensor:
                if k_rot > 0:
                    t = torch.rot90(t, k=k_rot, dims=(-2, -1))
                if do_hf:
                    t = torch.flip(t, dims=(-1,))
                if do_vf:
                    t = torch.flip(t, dims=(-2,))
                return t.contiguous()

            x_sar, s1 = _geom(x_sar), _geom(s1)
            s2, s2_vm, s2_cp = _geom(s2), _geom(s2_vm), _geom(s2_cp)
            s2_teacher, s2_teacher_vm, s2_teacher_cp = _geom(s2_teacher), _geom(s2_teacher_vm), _geom(s2_teacher_cp)
            lbl, jrc = _geom(lbl), _geom(jrc)
            s_arid, log1p_n, sig_vv, z_vv = _geom(s_arid), _geom(log1p_n), _geom(sig_vv), _geom(z_vv)
            elev, hand, slope = _geom(elev), _geom(hand), _geom(slope)

            # Structured modality dropout & physical recession-lag augmentation
            u = float(rng.random())
            if u < self.full_s2_drop_prob:
                s2 = torch.zeros_like(s2)
                s2_vm = torch.zeros_like(s2_vm)
                s2_cp = torch.ones_like(s2_cp)
            else:
                # Clear or partially clouded multimodal sample
                if self.recession_lag_prob > 0.0 and float(rng.random()) < self.recession_lag_prob:
                    s2_np, vm_np, cp_np, dt_syn = apply_physical_recession_lag_aug(
                        s2.numpy(), s2_vm.numpy(), s2_cp.numpy(), lbl.numpy(), hand.numpy(), slope.numpy(), rng
                    )
                    if dt_syn > 0.0:
                        s2 = torch.from_numpy(s2_np)
                        s2_vm = torch.from_numpy(vm_np)
                        s2_cp = torch.from_numpy(cp_np)
                        abs_dt = dt_syn
                elif float(rng.random()) < self.cloud_occlude_prob:
                    cm = generate_synthetic_cloud_mask(s2.shape[1], s2.shape[2], rng)
                    s2_cp = torch.maximum(s2_cp, torch.from_numpy(cm))

            # Mild radiometric SAR speckle jitter (10% chance, preserves zero-mean)
            if float(rng.random()) < 0.20:
                noise = torch.randn_like(x_sar[:4]) * 0.06
                x_sar[:4] = x_sar[:4] + noise

        item: Dict[str, Any] = {
            "chip_id": cid,
            "event": d["event"],
            "x_sar": x_sar,
            "s1": s1,
            "s2": s2,
            "s2_valid_mask": s2_vm,
            "s2_cloud_prob": s2_cp,
            "s2_teacher": s2_teacher,
            "s2_teacher_valid": s2_teacher_vm,
            "s2_teacher_cloud": s2_teacher_cp,
            "label": lbl,
            "jrc_perm_water": jrc,
            "S_arid_playa": s_arid.unsqueeze(0),
            "log1p_n_obs": log1p_n.unsqueeze(0),
            "sigma_tilde_VV": sig_vv.unsqueeze(0),
            "z_VV": z_vv.unsqueeze(0),
            "elev_m": elev.unsqueeze(0),
            "hand_m": hand.unsqueeze(0),
            "slope_deg": slope.unsqueeze(0),
            "abs_dt_days": torch.tensor(abs_dt, dtype=torch.float32),
        }
        if use_precomp_dag:
            item["dag_soft_assign_9"] = d["dag_soft_assign_9"].float()
            item["dag_mask"] = d["dag_mask"]
            item["dag_m_stab"] = d["dag_m_stab"].float()
            item["dag_node_z"] = d["dag_node_z"].float()
            item["dag_node_hand"] = d["dag_node_hand"].float()
        return item


class WeakPretrainV5Dataset(Dataset):
    """Quarantined 2,093 WeaklyLabeled pretraining dataset (50% optical dropout, random 384x384 crops)."""

    def __init__(
        self,
        chip_ids: List[str],
        crop_size: int = 384,
        full_s2_drop_prob: float = 0.50,
        cloud_occlude_prob: float = 0.30,
    ):
        self.chip_ids = chip_ids
        self.crop_size = int(crop_size)
        self.full_s2_drop_prob = full_s2_drop_prob
        self.cloud_occlude_prob = cloud_occlude_prob
        self.cache_dir = FASTCACHE_V5_DIR / "weak_pretrain"

    def __len__(self) -> int:
        return len(self.chip_ids)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        cid = self.chip_ids[idx]
        d = torch.load(self.cache_dir / f"{cid}.pt", map_location="cpu", weights_only=False)
        rng = np.random.default_rng()

        H, W = d["label"].shape
        cs = self.crop_size
        r0 = int(rng.integers(0, H - cs + 1)) if H > cs else 0
        c0 = int(rng.integers(0, W - cs + 1)) if W > cs else 0

        def _sl(t: torch.Tensor) -> torch.Tensor:
            return t[..., r0 : r0 + cs, c0 : c0 + cs].contiguous()

        x_sar = _sl(d["x_harm10"]).float()
        s1 = _sl(d["s1"]).float()
        s2 = _sl(d["s2"]).float()
        s2_vm = _sl(d["s2_valid_mask"])
        s2_cp = _sl(d["s2_cloud_prob"]).float()
        lbl = _sl(d["label"]).long()
        s_arid = _sl(d["S_arid_playa"]).float()
        log1p_n = _sl(d["log1p_n_obs"]).float()
        sig_vv = _sl(d["sigma_tilde_VV"]).float()
        z_vv = _sl(d["z_VV"]).float()
        elev = _sl(d["elev_m"]).float()
        hand = _sl(d["hand_m"]).float()
        slope = _sl(d["slope_deg"]).float()

        # Dihedral augmentation
        k_rot = int(rng.integers(0, 4))
        do_hf = bool(rng.random() < 0.5)

        def _g(t: torch.Tensor) -> torch.Tensor:
            if k_rot > 0:
                t = torch.rot90(t, k=k_rot, dims=(-2, -1))
            if do_hf:
                t = torch.flip(t, dims=(-1,))
            return t.contiguous()

        x_sar, s1 = _g(x_sar), _g(s1)
        s2, s2_vm, s2_cp = _g(s2), _g(s2_vm), _g(s2_cp)
        lbl = _g(lbl)
        s_arid, log1p_n, sig_vv, z_vv = _g(s_arid), _g(log1p_n), _g(sig_vv), _g(z_vv)
        elev, hand, slope = _g(elev), _g(hand), _g(slope)

        s2_t, s2_tvm, s2_tcp = s2.clone(), s2_vm.clone(), s2_cp.clone()

        if float(rng.random()) < self.full_s2_drop_prob:
            s2 = torch.zeros_like(s2)
            s2_vm = torch.zeros_like(s2_vm)
            s2_cp = torch.ones_like(s2_cp)
        elif float(rng.random()) < self.cloud_occlude_prob:
            cm = generate_synthetic_cloud_mask(cs, cs, rng)
            s2_cp = torch.maximum(s2_cp, torch.from_numpy(cm))

        return {
            "chip_id": cid,
            "x_sar": x_sar,
            "s1": s1,
            "s2": s2,
            "s2_valid_mask": s2_vm,
            "s2_cloud_prob": s2_cp,
            "s2_teacher": s2_t,
            "s2_teacher_valid": s2_tvm,
            "s2_teacher_cloud": s2_tcp,
            "label": lbl,
            "S_arid_playa": s_arid.unsqueeze(0),
            "log1p_n_obs": log1p_n.unsqueeze(0),
            "sigma_tilde_VV": sig_vv.unsqueeze(0),
            "z_VV": z_vv.unsqueeze(0),
            "elev_m": elev.unsqueeze(0),
            "hand_m": hand.unsqueeze(0),
            "slope_deg": slope.unsqueeze(0),
            "abs_dt_days": torch.tensor(abs(float(d["delta_t_s2_s1_d"])), dtype=torch.float32),
        }
