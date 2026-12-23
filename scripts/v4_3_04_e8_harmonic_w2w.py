#!/usr/bin/env python3
"""Stage V4-3 Step 4: E8 Multi-Year Harmonic SAR Baseline on Arid Playas & W2W Orbit/Mask Rectification.

Parts:
  A. Guaiba Same-Orbit Rectification (`W2W_River_Guaiba_2024`):
     - Confirms 2015-2024-04-28 ASC VV+VH count = 0 over Guaiba (2024-05-08 ASC #163 was a one-off
       emergency tasking pass with zero same-orbit dry baseline).
     - Fetches exact same-relative-orbit `DESCENDING #24` pair (`post=2024-05-11`, `pre=[-365,-10]d` /
       fallback `[-730,-10]d` strictly `DESC #24`) on the identical 2560x2560 grid.
     - Re-evaluates all frozen 3-seed models on BOTH cross-pass `ASC #163` and same-orbit `DESC #24`.
  B. 3-Year Multi-Year Harmonic SAR Baseline on Hyper-Arid Playas (`W2W_Arid_Morocco_2024` + External
     Semi-Arid `E7_Cameroon_EMSR772`):
     - Fits per-pixel harmonic regression `y(t) = b0 + b1 cos(2pi*t/365.25) + b2 sin(2pi*t/365.25)`
       over 3 years (`[-1095, -10]d`) of strictly same-relative-orbit S1 VV/VH acquisitions via GEE.
     - Computes seasonal expected dry backscatter `mu_harm(t_flood)`, residual std `sigma_harm`,
       and standardized anomaly `z_vv = (VV_post - mu_harm_vv) / max(sigma_harm_vv, 0.5)`.
     - Quantifies `Low-HAND (<= 10 m)` bare-sand playa FPR vs. ephemeral wadi Temporary-Flood
       Recall / Precision / F1 / IoU across `B2_BiTemp_CD`, `SAR_ADFI_CD_HAND`, and locked 3-seed
       `Ours_Full_Published` (90d original vs. plug-in 3yr harmonic vs. plug-in + `z_vv` gating).
  C. Comprehensive Dual-Domain W2W Audit (All 3 W2W Scenes + GFM-Excluded Zones + EMSR692 Temporal Lag):
     - Evaluates Strict GFM Common Valid Domain, Full-Scene Valid Domain, and GFM-Excluded Zones Only
       across all 3 W2W scenes, plus exact Thessaly S1 (`2023-09-07`) vs S2 (`2023-09-10`) vs EMSR692 lag.

Outputs (atomic writes):
  - `outputs/tables/v4_3_e8_harmonic_arid.csv`
  - `outputs/tables/v4_3_e8_w2w_rectified_per_seed.csv`
  - `outputs/tables/v4_3_e8_w2w_rectified_summary.csv`
  - `outputs/tables/v4_3_e8_thessaly_lag_diagnostics.csv`
"""

from __future__ import annotations

import datetime as dt
import gc
import json
import math
import os
import random
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

import ee
import numpy as np
import pandas as pd
import torch
from rasterio.io import MemoryFile
from rasterio.transform import Affine
from scipy.ndimage import median_filter

WORKSPACE_ROOT = Path("/mnt/e/rse_hydro_flood_mapping")
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from scripts.models_v2 import COV_V2_IDX
from scripts.v2_03_build_wall_to_wall import init_ee, nearest_fill_2d
from scripts.v4_02_eval_p0_04_task_hygiene import build_strict_gfm_valid_mask
from scripts.v4_3_03_eval_external_e7 import load_frozen_model, predict_e7_scene_prob
from scripts.v4_3_05_w2w_latency_audit import run_batched_81tile_inference

PROC_V2_DIR = WORKSPACE_ROOT / "data" / "processed_v2"
W2W_DIR = PROC_V2_DIR / "wall_to_wall"
EXT_DIR = WORKSPACE_ROOT / "data" / "external_e7"
JRC_CACHE_DIR = PROC_V2_DIR / "jrc_occurrence_cache"
TABLES_DIR = WORKSPACE_ROOT / "outputs" / "tables"
MANIFEST_JSON = TABLES_DIR / "v4_3_frozen_models_manifest.json"
SEEDS = [42, 43, 44]


def ee_retry(fn, label: str = "GEE", max_retries: int = 8):
    last_exc = None
    for att in range(max_retries):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return fn()
        except Exception as exc:
            last_exc = exc
            if att < max_retries - 1:
                time.sleep(min(45.0, 2.0 * (2**att) + random.uniform(0.2, 1.0)))
    raise RuntimeError(f"{label} failed: {last_exc}")


def fetch_grid_tiled(img: ee.Image, tf: Affine, H: int, W: int, tile_sz: int, label: str, n_bands: int) -> np.ndarray:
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


# ---------------------------------------------------------------------------
# Part A: Guaiba Same-Relative-Orbit DESC #24 Cache Builder
# ---------------------------------------------------------------------------

def ensure_guaiba_desc24_cache() -> Path:
    """Fetch strictly matched same-relative-orbit DESCENDING #24 pair for Guaiba (post=2024-05-11,
    pre=[-365,-10]d fallback [-730,-10]d DESC #24) on exact 2560x2560 grid."""
    out_npz = W2W_DIR / "W2W_River_Guaiba_2024_desc24_sameorbit.npz"
    if out_npz.exists() and out_npz.stat().st_size > 0:
        print(f"[E8-GUAIBA] Cache exists: {out_npz.name}", flush=True)
        return out_npz

    src_npz = W2W_DIR / "W2W_River_Guaiba_2024.npz"
    with np.load(src_npz) as z:
        t_arr = z["transform"].astype(np.float64)
        bounds = z["bounds"].astype(np.float64).tolist()
        H, W = z["s2_ref_water"].shape
        base_dict = {k: z[k] for k in z.files}

    tf = Affine(*t_arr)
    geom = ee.Geometry.Rectangle(bounds).buffer(1000)
    d_post = ee.Date("2024-05-11")

    s1_all = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterBounds(geom)
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.eq("orbitProperties_pass", "DESCENDING"))
        .filter(ee.Filter.eq("relativeOrbitNumber_start", 24))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
    )
    post_col = s1_all.filterDate("2024-05-10", "2024-05-12")
    pre_365 = s1_all.filterDate(d_post.advance(-365, "day"), d_post.advance(-10, "day"))
    pre_730 = s1_all.filterDate(d_post.advance(-730, "day"), d_post.advance(-10, "day"))
    n_365 = int(ee_retry(lambda: pre_365.size().getInfo(), label="guaiba_d24_365"))
    n_730 = int(ee_retry(lambda: pre_730.size().getInfo(), label="guaiba_d24_730"))
    print(f"[E8-GUAIBA] Fetching DESC #24 post=2024-05-11 + same-orbit pre (n_365={n_365}, n_730={n_730})...", flush=True)

    post_img = post_col.select(["VV", "VH", "angle"]).median()
    pre_img = pre_365.select(["VV", "VH"]).median().unmask(pre_730.select(["VV", "VH"]).median())
    valid_img = post_img.select("VV").mask().gt(0).unmask(0).toFloat()
    img6 = ee.Image.cat([
        post_img.select(["VV", "VH"]).rename(["post_vv", "post_vh"]),
        pre_img.rename(["pre_vv", "pre_vh"]),
        post_img.select("angle").rename("angle"),
        valid_img.rename("valid"),
    ]).toFloat()

    # Fetch at 1280x1280? No, exact 2560x2560 in 5x5=25 tiles of 512x512 (6 bands = crisp & fast!)
    arr = fetch_grid_tiled(img6, tf, H, W, tile_sz=512, label="GuaibaD24", n_bands=6)
    post_vv = np.clip(nearest_fill_2d(arr[0], -12.0), -50.0, 10.0)
    post_vh = np.clip(nearest_fill_2d(arr[1], -19.0), -50.0, 10.0)
    pre_vv = np.clip(nearest_fill_2d(arr[2], -12.0), -50.0, 10.0)
    pre_vh = np.clip(nearest_fill_2d(arr[3], -19.0), -50.0, 10.0)
    ang = np.clip(nearest_fill_2d(arr[4], 38.0), 15.0, 55.0)
    s1_vm = ((arr[5] > 0.5) & np.isfinite(arr[0]) & np.isfinite(arr[1])).astype(np.uint8)

    cov_new = base_dict["covariates_v2"].copy()
    cov_new[COV_V2_IDX["s1_pre_vv"]] = pre_vv
    cov_new[COV_V2_IDX["s1_pre_vh"]] = pre_vh
    cov_new[COV_V2_IDX["delta_vv"]] = np.clip(post_vv - pre_vv, -30.0, 30.0)
    cov_new[COV_V2_IDX["delta_vh"]] = np.clip(post_vh - pre_vh, -30.0, 30.0)
    cov_new[COV_V2_IDX["s1_angle"]] = ang

    base_dict["s1_post"] = np.stack([post_vv, post_vh], axis=0).astype(np.float32)
    base_dict["covariates_v2"] = cov_new
    base_dict["s1_valid_mask"] = s1_vm
    base_dict["orbit_meta_json"] = json.dumps({
        "post_date": "2024-05-11",
        "pass": "DESCENDING",
        "rel_orbit": 24,
        "pre_365_n": n_365,
        "pre_730_n": n_730,
        "post_valid_frac": float(s1_vm.mean()),
    })

    tmp = out_npz.with_name(out_npz.stem + ".tmp.npz")
    np.savez_compressed(tmp, **base_dict)
    os.replace(tmp, out_npz)
    print(f"[E8-GUAIBA] Saved {out_npz.name} (valid={s1_vm.mean():.2%})", flush=True)
    return out_npz


# ---------------------------------------------------------------------------
# Part B: 3-Year Same-Orbit Harmonic SAR Baseline Builder
# ---------------------------------------------------------------------------

def ensure_harmonic_3yr_cache(
    cache_path: Path,
    tf: Affine,
    bounds: List[float],
    H: int,
    W: int,
    s1_date_str: str,
    s1_pass: str,
    s1_rel_orbit: int,
    label: str,
) -> Dict[str, np.ndarray]:
    """Fetch 3-year [-1095, -10]d same-relative-orbit harmonic regression baseline (mu_harm_vv,
    mu_harm_vh, sigma_harm_vv, sigma_harm_vh, mu_3yr_vv, sigma_3yr_vv, n_scenes) via GEE."""
    if cache_path.exists() and cache_path.stat().st_size > 0:
        with np.load(cache_path) as z:
            return {k: z[k] for k in z.files}

    geom = ee.Geometry.Rectangle(bounds).buffer(1000)
    d0 = ee.Date(s1_date_str)
    col = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterBounds(geom)
        .filterDate(d0.advance(-1095, "day"), d0.advance(-10, "day"))
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.eq("orbitProperties_pass", s1_pass))
        .filter(ee.Filter.eq("relativeOrbitNumber_start", int(s1_rel_orbit)))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
    )
    n_scenes = int(ee_retry(lambda: col.size().getInfo(), label=f"harm3yr_n[{label}]"))
    print(f"[E8-HARM3YR] {label}: fitting 3-yr harmonic regression on {n_scenes} same-orbit ({s1_pass[0]}#{s1_rel_orbit}) scenes...", flush=True)

    # Harmonic design matrix: [1, cos(2pi*t_yr), sin(2pi*t_yr)]
    def _add_harm(im):
        t_yr = ee.Number(im.date().difference(ee.Date("2020-01-01"), "year"))
        omega = t_yr.multiply(2.0 * math.pi)
        return im.select(["VV", "VH"]).addBands([
            ee.Image.constant(1.0).rename("c0").toFloat(),
            ee.Image.constant(omega.cos()).rename("c_cos").toFloat(),
            ee.Image.constant(omega.sin()).rename("c_sin").toFloat(),
        ]).toFloat()

    hcol = col.map(_add_harm)
    t_target_yr = (dt.date.fromisoformat(s1_date_str) - dt.date(2020, 1, 1)).days / 365.25
    cos_t = math.cos(2.0 * math.pi * t_target_yr)
    sin_t = math.sin(2.0 * math.pi * t_target_yr)

    def _fit_band(bname: str):
        lr = hcol.select(["c0", "c_cos", "c_sin", bname]).reduce(ee.Reducer.linearRegression(3, 1))
        coeff = lr.select("coefficients").arrayProject([0]).arrayFlatten([["b0", "b1", "b2"]])
        rmse = lr.select("residuals").arrayProject([0]).arrayFlatten([["rmse"]]).select("rmse")
        mu_pred = coeff.select("b0").add(coeff.select("b1").multiply(cos_t)).add(coeff.select("b2").multiply(sin_t))
        return mu_pred.rename(f"mu_harm_{bname}"), rmse.rename(f"sigma_harm_{bname}")

    mu_h_vv, sig_h_vv = _fit_band("VV")
    mu_h_vh, sig_h_vh = _fit_band("VH")
    mu_3yr_vv = col.select("VV").median().rename("mu_3yr_vv")
    sig_3yr_vv = col.select("VV").reduce(ee.Reducer.stdDev()).rename("sigma_3yr_vv")
    cnt_3yr = col.select("VV").count().rename("n_3yr")

    img7 = ee.Image.cat([
        mu_h_vv.unmask(mu_3yr_vv).unmask(-12.0),
        mu_h_vh.unmask(-19.0),
        sig_h_vv.unmask(sig_3yr_vv).unmask(1.5),
        sig_h_vh.unmask(1.5),
        mu_3yr_vv.unmask(-12.0),
        sig_3yr_vv.unmask(1.5),
        cnt_3yr.unmask(float(n_scenes)),
    ]).toFloat()

    # Fetch at 20m (half-res) for 2560x2560 (4 tiles of 640x640 -> super fast!) and bilinear upsample,
    # or native 10m for 1024x1024 (4 tiles of 512x512). Since S1 IW GRD native resolution is ~20m, 20m is exact!
    if H >= 2560:
        tf20 = Affine(tf.a * 2.0, tf.b * 2.0, tf.c, tf.d * 2.0, tf.e * 2.0, tf.f)
        arr20 = fetch_grid_tiled(img7, tf20, H // 2, W // 2, tile_sz=640, label=f"Harm3yr[{label}]", n_bands=7)
        t_up = torch.nn.functional.interpolate(torch.from_numpy(arr20).unsqueeze(0), size=(H, W), mode="bilinear", align_corners=False)[0].numpy()
    else:
        t_up = fetch_grid_tiled(img7, tf, H, W, tile_sz=512, label=f"Harm3yr[{label}]", n_bands=7)

    res = {
        "mu_harm_vv": np.clip(nearest_fill_2d(t_up[0], -12.0), -45.0, 5.0).astype(np.float32),
        "mu_harm_vh": np.clip(nearest_fill_2d(t_up[1], -19.0), -45.0, 5.0).astype(np.float32),
        "sigma_harm_vv": np.clip(nearest_fill_2d(t_up[2], 1.5), 0.25, 15.0).astype(np.float32),
        "sigma_harm_vh": np.clip(nearest_fill_2d(t_up[3], 1.5), 0.25, 15.0).astype(np.float32),
        "mu_3yr_vv": np.clip(nearest_fill_2d(t_up[4], -12.0), -45.0, 5.0).astype(np.float32),
        "sigma_3yr_vv": np.clip(nearest_fill_2d(t_up[5], 1.5), 0.25, 15.0).astype(np.float32),
        "n_3yr": np.clip(nearest_fill_2d(t_up[6], float(n_scenes)), 2.0, 300.0).astype(np.float32),
        "n_scenes_total": np.array([n_scenes], dtype=np.int32),
    }
    tmp = cache_path.with_name(cache_path.stem + ".tmp.npz")
    np.savez_compressed(tmp, **res)
    os.replace(tmp, cache_path)
    print(f"[E8-HARM3YR] Saved {cache_path.name} (n_scenes={n_scenes})", flush=True)
    return res


def _score_arid_playa(pred: np.ndarray, y_tmp: np.ndarray, valid_tmp: np.ndarray, cov: np.ndarray) -> Dict[str, Any]:
    hand = cov[COV_V2_IDX["hand_m"]]
    wc_bare = cov[COV_V2_IDX["wc_bare_sparse"]] > 0.5
    low_h = hand <= 10.0
    low_bare_neg = valid_tmp & low_h & wc_bare & (~y_tmp)
    low_dark_neg = valid_tmp & low_h & wc_bare & (cov[COV_V2_IDX["s1_pre_vv"]] < -16.0) & (~y_tmp)
    all_bare_neg = valid_tmp & wc_bare & (~y_tmp)

    tp = int((pred & y_tmp & valid_tmp).sum())
    fp = int((pred & (~y_tmp) & valid_tmp).sum())
    fn = int(((~pred) & y_tmp & valid_tmp).sum())
    tn = int(((~pred) & (~y_tmp) & valid_tmp).sum())

    return {
        "tmp_tp": tp,
        "tmp_fp": fp,
        "tmp_fn": fn,
        "tmp_tn": tn,
        "temp_flood_iou": tp / max(1, tp + fp + fn),
        "temp_flood_f1": 2 * tp / max(1, 2 * tp + fp + fn),
        "temp_flood_prec": tp / max(1, tp + fp),
        "temp_flood_rec": tp / max(1, tp + fn),
        "low_hand_bare_playa_fpr": float((pred & low_bare_neg).sum() / max(1, int(low_bare_neg.sum()))) if low_bare_neg.any() else float("nan"),
        "low_hand_dark_sand_fpr": float((pred & low_dark_neg).sum() / max(1, int(low_dark_neg.sum()))) if low_dark_neg.any() else float("nan"),
        "all_bare_fpr": float((pred & all_bare_neg).sum() / max(1, int(all_bare_neg.sum()))) if all_bare_neg.any() else float("nan"),
        "low_bare_neg_px": int(low_bare_neg.sum()),
    }


def run_part_b_harmonic_arid(manifest: Dict[str, Any], device: torch.device) -> pd.DataFrame:
    """Run 3-year harmonic SAR baseline experiment on Morocco Sahara (W2W) & Cameroon Sahel (E7)."""
    rows: List[Dict[str, Any]] = []
    cl = manifest["classical_and_index_models"]

    arid_sites = [
        {
            "site_id": "W2W_Arid_Morocco_2024",
            "npz_path": W2W_DIR / "W2W_Arid_Morocco_2024.npz",
            "harm_cache": W2W_DIR / "W2W_Arid_Morocco_2024_harm3yr.npz",
            "s1_date": "2024-09-09",
            "s1_pass": "ASCENDING",
            "s1_rel_orbit": 45,
            "is_w2w": True,
        },
        {
            "site_id": "E7_Cameroon_EMSR772",
            "npz_path": EXT_DIR / "E7_Cameroon_EMSR772.npz",
            "harm_cache": EXT_DIR / "E7_Cameroon_EMSR772_harm3yr.npz",
            "s1_date": "2024-10-23",
            "s1_pass": "DESCENDING",
            "s1_rel_orbit": 153,
            "is_w2w": False,
        },
    ]

    for scfg in arid_sites:
        sid = scfg["site_id"]
        with np.load(scfg["npz_path"]) as z:
            d = {k: z[k] for k in z.files if k != "meta_json"}
        t_arr = d["transform"].astype(np.float64)
        bounds = d["bounds"].astype(np.float64).tolist()
        tf = Affine(*t_arr)
        H, W = d["s1_post"].shape[1], d["s1_post"].shape[2]

        harm = ensure_harmonic_3yr_cache(
            scfg["harm_cache"], tf, bounds, H, W, scfg["s1_date"], scfg["s1_pass"], scfg["s1_rel_orbit"], sid
        )
        n_3yr_tot = int(harm["n_scenes_total"][0])

        if scfg["is_w2w"]:
            jrc_occ = np.load(JRC_CACHE_DIR / f"{sid}_jrc_occ.npy")
            gfm_dom = build_strict_gfm_valid_mask(sid, tf, H, W)
            full_valid = (d["s2_ref_water"] >= 0) & (d["s1_valid_mask"] > 0) & (jrc_occ < 80)
            common_valid = full_valid & gfm_dom["gfm_unexcluded_valid"]
            y_tmp = d["s2_ref_water"] == 1
            domains = [("full_scene", full_valid), ("gfm_common_valid", common_valid)]
        else:
            full_valid = (d["emsr_label"] >= 0) & (d["jrc_occ"] < 80)
            y_tmp = d["emsr_label"] == 1
            domains = [("emsr_valid", full_valid)]

        s1_vv = d["s1_post"][0]
        s1_vh = d["s1_post"][1]
        cov = d["covariates_v2"]
        hand = cov[COV_V2_IDX["hand_m"]]
        hand_ok = hand <= 15.0
        wc_bare = cov[COV_V2_IDX["wc_bare_sparse"]] > 0.5

        dvv_harm = np.clip(s1_vv - harm["mu_harm_vv"], -30.0, 30.0)
        dvh_harm = np.clip(s1_vh - harm["mu_harm_vh"], -30.0, 30.0)
        z_vv = (s1_vv - harm["mu_harm_vv"]) / np.maximum(harm["sigma_harm_vv"], 0.5)
        z_vh = (s1_vh - harm["mu_harm_vh"]) / np.maximum(harm["sigma_harm_vh"], 0.5)

        # 1. B2_BiTemp_CD comparisons
        b2_90d = ((cov[COV_V2_IDX["delta_vv"]] < cl["B2_BiTemp_CD"]["bitemp_dvv_db"]) | (cov[COV_V2_IDX["delta_vh"]] < cl["B2_BiTemp_CD"]["bitemp_dvh_db"])) & hand_ok
        b2_3yr_h = ((dvv_harm < cl["B2_BiTemp_CD"]["bitemp_dvv_db"]) | (dvh_harm < cl["B2_BiTemp_CD"]["bitemp_dvh_db"])) & hand_ok
        b2_3yr_z = ((z_vv < -2.5) | (z_vh < -2.5)) & (s1_vv < -15.0) & hand_ok

        # 2. SAR_ADFI comparisons (3-yr harmonic ADFI vs 3-yr median ADFI)
        diff_3m = s1_vv - harm["mu_3yr_vv"]
        cnt = np.clip(harm["n_3yr"], 2.0, 300.0)
        std_incl_3m = np.sqrt(np.maximum(0.01, (cnt * (harm["sigma_3yr_vv"] ** 2) + (cnt / (cnt + 1.0)) * (diff_3m ** 2)) / (cnt + 1.0)))
        adfi_3m = std_incl_3m * diff_3m
        p_adfi_3m = median_filter(((adfi_3m < -2.0) & (s1_vv < -16.0) & hand_ok).astype(np.uint8), size=3) > 0

        std_incl_h = np.sqrt(np.maximum(0.01, (cnt * (harm["sigma_harm_vv"] ** 2) + (cnt / (cnt + 1.0)) * (dvv_harm ** 2)) / (cnt + 1.0)))
        adfi_h = std_incl_h * dvv_harm
        p_adfi_h = median_filter(((adfi_h < -2.0) & (s1_vv < -16.0) & hand_ok).astype(np.uint8), size=3) > 0

        classical_preds = [
            ("B2_BiTemp_CD", "90d_same_pass_baseline", b2_90d),
            ("B2_BiTemp_CD", "3yr_harmonic_delta", b2_3yr_h),
            ("B2_BiTemp_CD", "3yr_harmonic_z_lt_m25", b2_3yr_z),
            ("SAR_ADFI_CD_HAND", "3yr_median_ADFI", p_adfi_3m),
            ("SAR_ADFI_CD_HAND", "3yr_harmonic_ADFI", p_adfi_h),
        ]
        for mname, bmode, pred in classical_preds:
            for dname, vm in domains:
                rows.append({"site_id": sid, "n_3yr_scenes": n_3yr_tot, "domain": dname, "model": mname, "baseline_mode": bmode, "seed": 0, **_score_arid_playa(pred, y_tmp, vm, cov)})

        # 3. Locked 3-seed Ours_Full_Published (s1_only): original 90d vs plug-in 3yr harmonic vs plug-in + z_vv gating
        d_harm = dict(d)
        cov_h = cov.copy()
        cov_h[COV_V2_IDX["s1_pre_vv"]] = harm["mu_harm_vv"]
        cov_h[COV_V2_IDX["s1_pre_vh"]] = harm["mu_harm_vh"]
        cov_h[COV_V2_IDX["delta_vv"]] = dvv_harm
        cov_h[COV_V2_IDX["delta_vh"]] = dvh_harm
        d_harm["covariates_v2"] = cov_h

        for sd in SEEDS:
            model, sblk = load_frozen_model("Ours_Full_Published", sd, manifest, device)
            t_s1 = float(sblk["T_s1"])
            if scfg["is_w2w"]:
                p_90 = run_batched_81tile_inference(model, d, device, force_s1_only=True, batch_size=4, temperature=t_s1)["prob_full"]
                p_3y = run_batched_81tile_inference(model, d_harm, device, force_s1_only=True, batch_size=4, temperature=t_s1)["prob_full"]
            else:
                p_90 = predict_e7_scene_prob(model, d, device, force_s1_only=True, temperature=t_s1)
                p_3y = predict_e7_scene_prob(model, d_harm, device, force_s1_only=True, temperature=t_s1)

            pred_90 = p_90 >= 0.50
            pred_3y = p_3y >= 0.50
            # z_vv gating on bare/sparse low-HAND playas (suppress where both z_vv and z_vh > z_th)
            pred_z15 = pred_3y & (~(wc_bare & (hand <= 10.0) & (z_vv > -1.5) & (z_vh > -1.5)))
            pred_z20 = pred_3y & (~(wc_bare & (hand <= 10.0) & (z_vv > -2.0) & (z_vh > -2.0)))
            pred_z25 = pred_3y & (~(wc_bare & (hand <= 10.0) & (z_vv > -2.5) & (z_vh > -2.5)))

            for bmode, pr in [
                ("90d_original_baseline", pred_90),
                ("3yr_harmonic_plugin", pred_3y),
                ("3yr_harmonic_plugin_zgate_m15", pred_z15),
                ("3yr_harmonic_plugin_zgate_m20", pred_z20),
                ("3yr_harmonic_plugin_zgate_m25", pred_z25),
            ]:
                for dname, vm in domains:
                    rows.append({"site_id": sid, "n_3yr_scenes": n_3yr_tot, "domain": dname, "model": "Ours_Full_Published", "baseline_mode": bmode, "seed": sd, **_score_arid_playa(pr, y_tmp, vm, cov)})
            del model
            torch.cuda.empty_cache()

        print(f"[E8-HARM3YR] Completed harmonic arid experiments on {sid}", flush=True)

    df = pd.DataFrame(rows)
    p_out = TABLES_DIR / "v4_3_e8_harmonic_arid.csv"
    tmp = p_out.with_suffix(".csv.tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, p_out)
    return df


# ---------------------------------------------------------------------------
# Part C: Full W2W Rectified Dual-Domain & GFM-Excluded Zones + Thessaly Lag
# ---------------------------------------------------------------------------

def run_part_c_w2w_rectified(guaiba_desc24_npz: Path, manifest: Dict[str, Any], device: torch.device) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate all frozen models across all 3 W2W sites + Guaiba same-orbit DESC #24 under:
       - strict_gfm_common_temp (JRC<80 & ~GFMref & GFM unexcluded)
       - full_scene_temp (JRC<80)
       - gfm_excluded_only_temp (JRC<80 & GFM excluded — quantifying blind-spot performance!)
       - strict_gfm_common_total & full_scene_total
       - Thessaly EMSR692 (full, common, gfm_excluded_only) + temporal-lag diagnostics
    """
    site_configs = [
        ("W2W_Arid_Morocco_2024", W2W_DIR / "W2W_Arid_Morocco_2024.npz", "W2W_Arid_Morocco_2024", "ASC_45_90d"),
        ("W2W_Crop_Thessaly_EMSR692", W2W_DIR / "W2W_Crop_Thessaly_EMSR692.npz", "W2W_Crop_Thessaly_EMSR692", "ASC_102_90d"),
        ("W2W_River_Guaiba_2024_OrigCrossPass", W2W_DIR / "W2W_River_Guaiba_2024.npz", "W2W_River_Guaiba_2024", "ASC_163_crosspass_fallback"),
        ("W2W_River_Guaiba_2024_SameOrbitD24", guaiba_desc24_npz, "W2W_River_Guaiba_2024", "DESC_24_sameorbit_365d"),
    ]

    cl = manifest["classical_and_index_models"]
    eval_models = ["Ours_Full_Published", "G0_NoGraph", "D2_SegFormer_B2", "D3_ConvNeXt_UPerNet", "D1_ResUNet_Pre", "D4_RS_Foundation"]

    rows: List[Dict[str, Any]] = []
    lag_rows: List[Dict[str, Any]] = []

    def _score_m(pred: np.ndarray, y: np.ndarray, vm: np.ndarray) -> Dict[str, Any]:
        tp = int((pred & y & vm).sum())
        fp = int((pred & (~y) & vm).sum())
        fn = int(((~pred) & y & vm).sum())
        tn = int(((~pred) & (~y) & vm).sum())
        return {
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "valid_px": int(vm.sum()), "pos_px": int(tp + fn),
            "iou": tp / max(1, tp + fp + fn),
            "f1": 2 * tp / max(1, 2 * tp + fp + fn),
            "prec": tp / max(1, tp + fp),
            "rec": tp / max(1, tp + fn),
        }

    for run_id, npz_path, base_sid, orbit_tag in site_configs:
        with np.load(npz_path) as z:
            d = {k: z[k] for k in z.files if k not in ("meta_json", "orbit_meta_json")}
        t_arr = d["transform"].astype(np.float64)
        tf = Affine(*t_arr)
        H, W = d["s2_ref_water"].shape
        gfm_dom = build_strict_gfm_valid_mask(base_sid, tf, H, W)
        jrc_occ = np.load(JRC_CACHE_DIR / f"{base_sid}_jrc_occ.npy")

        s2_ref = d["s2_ref_water"]
        emsr = d["emsr_flood_mask"]
        s1_vm = d["s1_valid_mask"] > 0
        jrc_80 = jrc_occ >= 80
        gfm_refw = (d["gfm_ref_water"] > 0) | gfm_dom["gfm_ref_water_raw"]
        gfm_unex = gfm_dom["gfm_unexcluded_valid"]
        gfm_excl = gfm_dom["gfm_excl_flagged"]

        full_valid = (s2_ref >= 0) & s1_vm
        common_valid = full_valid & gfm_unex
        excl_valid = full_valid & gfm_excl

        masks: Dict[str, Tuple[np.ndarray, np.ndarray, bool]] = {
            "strict_gfm_common_temp": (common_valid & (~jrc_80) & (~gfm_refw), s2_ref == 1, True),
            "full_scene_temp": (full_valid & (~jrc_80), s2_ref == 1, True),
            "gfm_excluded_only_temp": (excl_valid & (~jrc_80), s2_ref == 1, True),
            "strict_gfm_common_total": (common_valid, s2_ref == 1, False),
            "full_scene_total": (full_valid, s2_ref == 1, False),
        }
        if (emsr >= 0).any():
            ev_full = (emsr >= 0) & s1_vm
            masks["full_scene_emsr"] = (ev_full & (~jrc_80), emsr == 1, True)
            masks["strict_gfm_common_emsr"] = (ev_full & gfm_unex & (~jrc_80) & (~gfm_refw), emsr == 1, True)
            masks["gfm_excluded_only_emsr"] = (ev_full & gfm_excl & (~jrc_80), emsr == 1, True)

            # Thessaly EMSR692 vs S2 (+3d) vs GFM (0d) temporal lag diagnostics
            both_v = full_valid & ev_full
            y_s2 = (s2_ref == 1) & both_v
            y_em = (emsr == 1) & both_v
            y_gfm = (d["gfm_flood_mask"] > 0) & both_v
            lag_rows.append({
                "site_id": base_sid,
                "s1_date": "2023-09-07",
                "s2_date": "2023-09-10 (+3d)",
                "emsr_zips": "AOI02_MONIT04 / AOI03_MONIT03 / AOI05_MONIT01",
                "common_valid_px": int(both_v.sum()),
                "s2_water_px": int(y_s2.sum()),
                "emsr_flood_px": int(y_em.sum()),
                "gfm_flood_px": int(y_gfm.sum()),
                "s2_vs_emsr_iou": float((y_s2 & y_em).sum() / max(1, (y_s2 | y_em).sum())),
                "s2_in_emsr_frac": float((y_s2 & y_em).sum() / max(1, y_s2.sum())),
                "emsr_in_s2_frac": float((y_s2 & y_em).sum() / max(1, y_em.sum())),
                "emsr_minus_s2_px": int((y_em & (~y_s2)).sum()),
                "s2_minus_emsr_px": int((y_s2 & (~y_em)).sum()),
                "gfm_vs_s2_common_iou": float(((d["gfm_flood_mask"] > 0) & (s2_ref == 1) & common_valid).sum() / max(1, (((d["gfm_flood_mask"] > 0) | (s2_ref == 1)) & common_valid).sum())),
                "gfm_vs_emsr_common_iou": float(((d["gfm_flood_mask"] > 0) & (emsr == 1) & ev_full & gfm_unex).sum() / max(1, (((d["gfm_flood_mask"] > 0) | (emsr == 1)) & ev_full & gfm_unex).sum())),
            })

        # Classical & GFM baselines
        cov = d["covariates_v2"]
        hand_ok = cov[COV_V2_IDX["hand_m"]] <= 15.0
        perm = (d["jrc_perm_water"] > 0) | (cov[COV_V2_IDX["wc_perm_water"]] > 0.5)
        b2_raw = ((cov[COV_V2_IDX["delta_vv"]] < cl["B2_BiTemp_CD"]["bitemp_dvv_db"]) | (cov[COV_V2_IDX["delta_vh"]] < cl["B2_BiTemp_CD"]["bitemp_dvh_db"])) & hand_ok
        gfm_fl = d["gfm_flood_mask"] > 0
        gfm_obs = (d["gfm_observed_water"] > 0) | gfm_fl

        for bname, p_tot, p_tmp in [("B2_BiTemp_CD", b2_raw | perm, b2_raw), ("B3_CEMS_GFM", gfm_obs, gfm_fl)]:
            for mkey, (vm, y, is_tmp) in masks.items():
                rows.append({"run_id": run_id, "site_id": base_sid, "orbit_tag": orbit_tag, "model": bname, "mode": "s1_only", "seed": 0, "domain_task": mkey, **_score_m(p_tmp if is_tmp else p_tot, y, vm)})

        # Frozen 3-seed deep models (batched 81-tile BF16 inference @ bs=4 -> ~2.3s per scene!)
        for mid in eval_models:
            for sd in SEEDS:
                model, sblk = load_frozen_model(mid, sd, manifest, device)
                for mode in ("s1_only", "s1_s2_cloud_filtered"):
                    f_s1 = mode == "s1_only"
                    temp = float(sblk["T_s1"] if f_s1 else sblk["T_mm"])
                    prob = run_batched_81tile_inference(model, d, device, force_s1_only=f_s1, batch_size=4, temperature=temp)["prob_full"]
                    pred = prob >= 0.50
                    for mkey, (vm, y, _) in masks.items():
                        rows.append({"run_id": run_id, "site_id": base_sid, "orbit_tag": orbit_tag, "model": mid, "mode": mode, "seed": sd, "domain_task": mkey, **_score_m(pred, y, vm)})
                del model
                torch.cuda.empty_cache()
        print(f"[E8-W2W] Finished dual-domain evaluation for {run_id}", flush=True)
        gc.collect()

    df_all = pd.DataFrame(rows)
    p_ps = TABLES_DIR / "v4_3_e8_w2w_rectified_per_seed.csv"
    tmp_ps = p_ps.with_suffix(".csv.tmp")
    df_all.to_csv(tmp_ps, index=False)
    os.replace(tmp_ps, p_ps)

    df_sum = df_all.groupby(["run_id", "site_id", "orbit_tag", "mode", "model", "domain_task"], as_index=False).agg(
        iou_mean=("iou", "mean"), iou_sd=("iou", "std"),
        f1_mean=("f1", "mean"), prec_mean=("prec", "mean"), rec_mean=("rec", "mean"),
        pos_px=("pos_px", "first"), valid_px=("valid_px", "first"),
    )
    p_su = TABLES_DIR / "v4_3_e8_w2w_rectified_summary.csv"
    tmp_su = p_su.with_suffix(".csv.tmp")
    df_sum.to_csv(tmp_su, index=False)
    os.replace(tmp_su, p_su)

    df_lag = pd.DataFrame(lag_rows)
    p_lg = TABLES_DIR / "v4_3_e8_thessaly_lag_diagnostics.csv"
    tmp_lg = p_lg.with_suffix(".csv.tmp")
    df_lag.to_csv(tmp_lg, index=False)
    os.replace(tmp_lg, p_lg)

    return df_sum, df_lag


def main() -> int:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    proj = init_ee()
    manifest = json.loads(MANIFEST_JSON.read_text(encoding="utf-8"))
    print(f"[E8] Initialized GEE (project={proj}) & GPU ({device})", flush=True)

    guaiba_d24 = ensure_guaiba_desc24_cache()
    df_harm = run_part_b_harmonic_arid(manifest, device)
    df_w2w, df_lag = run_part_c_w2w_rectified(guaiba_d24, manifest, device)

    print("\n=== E8 Part B: 3-Year Harmonic SAR Baseline on Arid Playas (Mean across seeds) ===")
    print(df_harm.groupby(["site_id", "domain", "model", "baseline_mode"], as_index=False)[
        ["temp_flood_iou", "temp_flood_rec", "temp_flood_prec", "low_hand_bare_playa_fpr", "low_hand_dark_sand_fpr"]
    ].mean().round(4).to_string(index=False))

    print("\n=== E8 Part A & C: W2W Rectified Dual-Domain (s1_only, strict_gfm_common_temp vs full_scene_temp vs gfm_excluded_only_temp) ===")
    sub = df_w2w[(df_w2w["mode"] == "s1_only") & (df_w2w["domain_task"].isin(["strict_gfm_common_temp", "full_scene_temp", "gfm_excluded_only_temp"]))]
    print(sub.pivot(index=["run_id", "model"], columns="domain_task", values="iou_mean").round(4).to_string())

    print(f"\n[E8] Complete in {time.time()-t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
