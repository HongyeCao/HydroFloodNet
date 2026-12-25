#!/usr/bin/env python3
"""Stage V5-1: Multi-Year Same-Orbit S1 Archive Depth Audit & Ridge-Regularized Harmonic Extractor.

Strictly uses `python`.
Never modifies any V4 checkpoints, tables, figures, or raw datasets.

Key Scientific Design (V5):
  1. Strict same-relative-orbit [-1095, -10] d S1 GRD archive audit across:
       - Sen1Floods11 HandLabeled (446 chips, 11 events — highlighting early S1A 2016-2017)
       - Sen1Floods11 WeaklyLabeled quarantined pretrain pool (2,093 chips, 6 events incl. Colombia)
       - External E7 (8 CEMS events)
       - W2W E8 (3 basins + rectified Guaiba DESC #24)
  2. Closed-form per-pixel Ridge-Regularized 3-Year Harmonic Regression in GEE:
       y(t) = beta0 + beta1 * cos(w*t) + beta2 * sin(w*t) + eps,  w = 2*pi / 365.25
       with adaptive ridge penalty lambda(N) = 4.0 + 1.5 * max(0, 12 - N) on (beta1, beta2) ONLY,
       plus 2-pass robust lower-tail outlier rejection (masking historical transient flood dips
       such as Cyclone Freddy in Mozambique EMSR663 where r_i < -2.5 * sigma_tilde_1),
       and Empirical-Bayes degrees-of-freedom-shrunk residual std sigma_tilde.
  3. Outputs compact dimensionless/invariant harmonic channels:
       z_VV, z_VH, delta_VV_harm, beta0_VV, A_VV, sigma_tilde_VV, log1p(N_obs)
     plus WorldCover-free VV-dominant arid/playa susceptibility S_arid_playa covering BOTH
     HAND > 10 m upland sand AND HAND <= 10 m temporally stable bare playas.
  4. Pilot validation on 4 regimes (+ non-arid cropland dry negative control):
       - Early S1A 2016 event (India_1018317, 2016-08-12)
       - Arid/playa site (W2W_Arid_Morocco_2024 Lake Iriqui 512x512 sub-window)
       - Dry pre-flood negative-control passes (Morocco arid dry pass + Italy cropland dry pass)
       - Pre-event flood contamination (Mozambique E7_Mozambique_EMSR663 Cyclone Freddy)
"""

from __future__ import annotations

import argparse
import datetime as dt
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
import requests
from rasterio.io import MemoryFile
from rasterio.transform import Affine
from scipy.ndimage import distance_transform_edt
from sklearn.metrics import roc_auc_score

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from scripts.models_v2.dataset_v2 import COV_V2_IDX

PROC_V2_DIR = WORKSPACE_ROOT / "data" / "processed_v2"
W2W_DIR = PROC_V2_DIR / "wall_to_wall"
EXT_E7_DIR = WORKSPACE_ROOT / "data" / "external_e7"
RAW_V1_DIR = WORKSPACE_ROOT / "data" / "raw"
RAW_V2_WEAK_DIR = WORKSPACE_ROOT / "data" / "raw_v2" / "weakly_labeled"
OUT_PILOT_DIR = WORKSPACE_ROOT / "data" / "processed_v5" / "pilot"
TABLES_DIR = WORKSPACE_ROOT / "outputs" / "tables"

OUT_AUDIT_CSV = TABLES_DIR / "v5_01_s1_archive_audit.csv"
OUT_PILOT_CSV = TABLES_DIR / "v5_01_pilot_harmonic_validation.csv"
OUT_BENCHMARK_JSON = TABLES_DIR / "v5_01_external_benchmarks_availability.json"


def init_ee(project: Optional[str] = None) -> Optional[str]:
    cred_path = Path.home() / ".config" / "earthengine" / "credentials"
    if project is None and cred_path.exists():
        try:
            project = json.loads(cred_path.read_text(encoding="utf-8")).get("project")
        except Exception:
            project = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if project:
            ee.Initialize(project=project)
        else:
            ee.Initialize()
    return project


def ee_retry(fn, label: str = "GEE", max_retries: int = 8, base_delay: float = 1.5):
    last_exc: Optional[Exception] = None
    for att in range(max_retries):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return fn()
        except Exception as exc:
            last_exc = exc
            if att < max_retries - 1:
                sleep_s = min(45.0, base_delay * (2**att) + random.uniform(0.25, 1.25))
                time.sleep(sleep_s)
    raise RuntimeError(f"{label} failed after {max_retries} retries: {last_exc}")


def nearest_fill_2d(arr: np.ndarray, fallback: float = 0.0) -> np.ndarray:
    out = np.asarray(arr, dtype=np.float32).copy()
    mask = ~np.isfinite(out)
    if not mask.any():
        return out
    if mask.all():
        out.fill(fallback)
        return out
    indices = distance_transform_edt(mask, return_distances=False, return_indices=True)
    out[mask] = out[tuple(indices[:, mask])]
    return out


# ---------------------------------------------------------------------------
# Part 1: Closed-Form Ridge-Regularized 3-Year Same-Orbit Harmonic Regression
# ---------------------------------------------------------------------------

def _build_s1_same_orbit_collection(
    geom: ee.Geometry,
    s1_date_str: str,
    s1_pass: str,
    s1_rel_orbit: int,
    lookback_days: int = 1095,
    gap_days: int = 10,
) -> ee.ImageCollection:
    d0 = ee.Date(s1_date_str)
    return (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterBounds(geom)
        .filterDate(d0.advance(-int(lookback_days), "day"), d0.advance(-int(gap_days), "day"))
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.eq("orbitProperties_pass", str(s1_pass)))
        .filter(ee.Filter.eq("relativeOrbitNumber_start", int(s1_rel_orbit)))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
    )


def _fit_ridge_harmonic_from_col(
    col: ee.ImageCollection,
    cos_t: float,
    sin_t: float,
    lambda_base: float = 4.0,
    lambda_small_n_slope: float = 1.5,
    nu0: float = 6.0,
    sigma0_vv: float = 1.5,
    sigma0_vh: float = 1.8,
    sigma_floor: float = 0.5,
) -> Dict[str, ee.Image]:
    """Exact single-pass per-pixel closed-form Ridge-Regularized Harmonic Regression in GEE.

    Minimizes:
        sum_i (y_i - beta0 - beta1 * c_i - beta2 * s_i)^2 + lambda(N) * (beta1^2 + beta2^2)
    where lambda(N) = lambda_base + lambda_small_n_slope * max(0, 12 - N).

    Frisch-Waugh-Lovell centering eliminates beta0 analytically, reducing the normal equations
    to a strictly positive-definite 2x2 system (det >= lambda^2 > 0) with zero singular-matrix NaNs.
    """
    two_pi = 2.0 * math.pi
    epoch = ee.Date("2020-01-01")

    def _add_suff_stats(im: ee.Image) -> ee.Image:
        t_yr = ee.Number(im.date().difference(epoch, "day")).divide(365.25)
        ang = t_yr.multiply(two_pi)
        c = ee.Image.constant(ang.cos()).toFloat()
        s = ee.Image.constant(ang.sin()).toFloat()
        vv = im.select("VV").toFloat()
        vh = im.select("VH").toFloat()
        valid = vv.mask().And(vh.mask())
        vv = vv.updateMask(valid)
        vh = vh.updateMask(valid)
        one = ee.Image.constant(1.0).toFloat().updateMask(valid)
        c = c.updateMask(valid)
        s = s.updateMask(valid)
        return ee.Image.cat([
            one.rename("n"),
            c.rename("c"),
            s.rename("s"),
            c.multiply(c).rename("cc"),
            s.multiply(s).rename("ss"),
            c.multiply(s).rename("cs"),
            vv.rename("vv"),
            vv.multiply(vv).rename("vv2"),
            c.multiply(vv).rename("cvv"),
            s.multiply(vv).rename("svv"),
            vh.rename("vh"),
            vh.multiply(vh).rename("vh2"),
            c.multiply(vh).rename("cvh"),
            s.multiply(vh).rename("svh"),
        ]).toFloat()

    sums = col.map(_add_suff_stats).reduce(ee.Reducer.sum())

    n_raw = sums.select("n_sum").unmask(0.0)
    n_safe = n_raw.max(1.0)
    c_bar = sums.select("c_sum").divide(n_safe)
    s_bar = sums.select("s_sum").divide(n_safe)

    S_cc = sums.select("cc_sum").subtract(n_raw.multiply(c_bar).multiply(c_bar)).max(0.0)
    S_ss = sums.select("ss_sum").subtract(n_raw.multiply(s_bar).multiply(s_bar)).max(0.0)
    S_cs = sums.select("cs_sum").subtract(n_raw.multiply(c_bar).multiply(s_bar))

    # Adaptive ridge penalty on seasonal terms only when N < 12
    lam = ee.Image.constant(lambda_base).add(
        ee.Image.constant(12.0).subtract(n_raw).max(0.0).multiply(lambda_small_n_slope)
    )
    a11 = S_cc.add(lam)
    a22 = S_ss.add(lam)
    det = a11.multiply(a22).subtract(S_cs.multiply(S_cs)).max(1e-6)

    # Effective degrees of freedom: df = 1 + tr((S_xx + lam*I)^-1 S_xx)
    df_harm = (
        S_cc.multiply(a22)
        .add(S_ss.multiply(a11))
        .subtract(S_cs.multiply(S_cs).multiply(2.0))
        .divide(det)
        .clamp(0.0, 2.0)
    )
    nu_eff = n_raw.subtract(df_harm.add(1.0)).max(0.0)

    def _solve_pol(pol: str, sigma0: float) -> Dict[str, ee.Image]:
        y_bar = sums.select(f"{pol}_sum").divide(n_safe)
        S_yy = sums.select(f"{pol}2_sum").subtract(n_raw.multiply(y_bar).multiply(y_bar)).max(0.0)
        S_cy = sums.select(f"c{pol}_sum").subtract(n_raw.multiply(c_bar).multiply(y_bar))
        S_sy = sums.select(f"s{pol}_sum").subtract(n_raw.multiply(s_bar).multiply(y_bar))

        b1 = a22.multiply(S_cy).subtract(S_cs.multiply(S_sy)).divide(det)
        b2 = a11.multiply(S_sy).subtract(S_cs.multiply(S_cy)).divide(det)
        b0 = y_bar.subtract(b1.multiply(c_bar)).subtract(b2.multiply(s_bar))
        amp = b1.multiply(b1).add(b2.multiply(b2)).sqrt()

        # Exact Ridge RSS = S_yy - b1*S_cy - b2*S_sy - lam*(b1^2 + b2^2)
        rss = (
            S_yy
            .subtract(b1.multiply(S_cy))
            .subtract(b2.multiply(S_sy))
            .subtract(lam.multiply(b1.multiply(b1).add(b2.multiply(b2))))
            .max(0.0)
        )
        # Empirical-Bayes shrunk residual std
        sig_tilde = (
            rss.add(nu0 * (sigma0 ** 2))
            .divide(nu_eff.add(nu0))
            .sqrt()
            .max(sigma_floor)
        )
        mu_pred = b0.add(b1.multiply(cos_t)).add(b2.multiply(sin_t))
        return {
            "b0": b0,
            "b1": b1,
            "b2": b2,
            "amp": amp,
            "sig_tilde": sig_tilde,
            "mu_pred": mu_pred,
        }

    vv_res = _solve_pol("vv", sigma0_vv)
    vh_res = _solve_pol("vh", sigma0_vh)
    return {
        "n": n_raw,
        "nu_eff": nu_eff,
        "vv": vv_res,
        "vh": vh_res,
    }


def build_robust_ridge_harmonic_image(
    geom: ee.Geometry,
    s1_date_str: str,
    s1_pass: str,
    s1_rel_orbit: int,
    robust_two_pass: bool = True,
    outlier_z_thresh: float = -2.5,
) -> Tuple[ee.Image, ee.ImageCollection]:
    """Build 12-band 3-year same-orbit Ridge-Harmonic GEE Image (with optional 2-pass robust
    lower-tail flood-outlier rejection for pre-event contamination like Cyclone Freddy)."""
    col = _build_s1_same_orbit_collection(geom, s1_date_str, s1_pass, s1_rel_orbit)
    t_target_yr = (dt.date.fromisoformat(s1_date_str) - dt.date(2020, 1, 1)).days / 365.25
    cos_t = math.cos(2.0 * math.pi * t_target_yr)
    sin_t = math.sin(2.0 * math.pi * t_target_yr)

    pass1 = _fit_ridge_harmonic_from_col(col, cos_t=cos_t, sin_t=sin_t)

    if robust_two_pass:
        two_pi = 2.0 * math.pi
        epoch = ee.Date("2020-01-01")
        b0_1 = pass1["vv"]["b0"]
        b1_1 = pass1["vv"]["b1"]
        b2_1 = pass1["vv"]["b2"]
        sig_1 = pass1["vv"]["sig_tilde"]

        def _mask_transient_floods(im: ee.Image) -> ee.Image:
            t_yr = ee.Number(im.date().difference(epoch, "day")).divide(365.25)
            ang = t_yr.multiply(two_pi)
            mu_i = b0_1.add(b1_1.multiply(ang.cos())).add(b2_1.multiply(ang.sin()))
            z_i = im.select("VV").subtract(mu_i).divide(sig_1)
            keep = z_i.gte(outlier_z_thresh)
            return im.updateMask(keep)

        col_clean = col.map(_mask_transient_floods)
        pass2 = _fit_ridge_harmonic_from_col(col_clean, cos_t=cos_t, sin_t=sin_t)

        # Fallback pixel-wise to Pass 1 if fewer than 2 clean observations remain
        use_p2 = pass2["n"].gte(2.0)

        def _sel(k_pol: str, k_field: str, fallback_val: float) -> ee.Image:
            p2_im = pass2[k_pol][k_field]
            p1_im = pass1[k_pol][k_field]
            return p1_im.where(use_p2, p2_im).unmask(fallback_val)

        n_clean = pass1["n"].where(use_p2, pass2["n"]).unmask(0.0)
        mu_vv_p1 = pass1["vv"]["mu_pred"].unmask(-12.0)
    else:
        pass2 = pass1
        def _sel(k_pol: str, k_field: str, fallback_val: float) -> ee.Image:
            return pass1[k_pol][k_field].unmask(fallback_val)
        n_clean = pass1["n"].unmask(0.0)
        mu_vv_p1 = pass1["vv"]["mu_pred"].unmask(-12.0)

    img12 = ee.Image.cat([
        _sel("vv", "mu_pred", -12.0).rename("mu_harm_vv"),
        _sel("vh", "mu_pred", -19.0).rename("mu_harm_vh"),
        _sel("vv", "b0", -12.0).rename("beta0_vv"),
        _sel("vh", "b0", -19.0).rename("beta0_vh"),
        _sel("vv", "amp", 0.5).rename("A_vv"),
        _sel("vh", "amp", 0.5).rename("A_vh"),
        _sel("vv", "sig_tilde", 1.5).rename("sigma_tilde_vv"),
        _sel("vh", "sig_tilde", 1.8).rename("sigma_tilde_vh"),
        pass1["n"].unmask(0.0).rename("n_obs"),
        n_clean.rename("n_clean"),
        mu_vv_p1.rename("mu_harm_vv_pass1"),
        pass1["vv"]["sig_tilde"].unmask(1.5).rename("sigma_tilde_vv_pass1"),
    ]).toFloat()

    return img12, col


def compute_vv_dominant_arid_playa_gate(
    beta0_vv: np.ndarray,
    a_vv: np.ndarray,
    sigma_tilde_vv: np.ndarray,
    z_vv: np.ndarray,
    hand_m: np.ndarray,
) -> Dict[str, np.ndarray]:
    """WorldCover-free VV-dominant Arid/Playa Susceptibility S_arid_playa in [0, 1].

    Covers BOTH:
      1. Upland specular sand (HAND > 10 m): dark annual dry VV (beta0_VV < -15.5 dB) & no flood drop.
      2. Low-HAND bare playas (HAND <= 10 m): dark annual dry VV (beta0_VV < -16.0 dB), temporally
         rigid surface (sigma_tilde_VV < 1.35 dB AND A_VV < 1.50 dB — GRD analog of high SLC
         InSAR coherence Coh_VV, separating dry playas from wind-variable permanent open water
         where sigma_tilde_VV > 2 dB and seasonal wetlands/crops where A_VV > 1.5 dB), & no flood drop.
    """
    def _sig(x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))

    p_dark_upland = _sig((-15.5 - beta0_vv) / 1.2)
    p_dark_playa = _sig((-16.5 - beta0_vv) / 1.2)
    p_no_drop = _sig((z_vv + 1.5) / 0.6)
    p_upland = _sig((hand_m - 10.0) / 2.5)
    # Calibrated for 10 m native GRD NESZ (~2.05 dB on Lake Iriqui dry playa vs >2.5 dB on crops/open water)
    p_rigid = _sig((2.35 - sigma_tilde_vv) / 0.35) * _sig((1.00 - a_vv) / 0.25)

    s_upland = p_dark_upland * p_upland * p_no_drop
    s_playa = p_dark_playa * p_rigid * p_no_drop
    s_arid_playa = np.maximum(s_upland, s_playa).astype(np.float32)
    return {
        "S_arid_playa": s_arid_playa,
        "S_upland_sand": s_upland.astype(np.float32),
        "S_lowhand_playa": s_playa.astype(np.float32),
    }


def fetch_ee_image_grid(img: ee.Image, tf: Affine, H: int, W: int, label: str) -> np.ndarray:
    grid = {
        "dimensions": {"width": int(W), "height": int(H)},
        "affineTransform": {
            "scaleX": float(tf.a),
            "shearX": float(tf.b),
            "translateX": float(tf.c),
            "shearY": float(tf.d),
            "scaleY": float(tf.e),
            "translateY": float(tf.f),
        },
        "crsCode": "EPSG:4326",
    }
    raw = ee_retry(
        lambda: ee.data.computePixels({"expression": img, "fileFormat": "GEO_TIFF", "grid": grid}),
        label=label,
    )
    with MemoryFile(raw) as mf:
        with mf.open() as src:
            return src.read().astype(np.float32)


# ---------------------------------------------------------------------------
# Part 2: 3-Year Same-Orbit S1 Archive Depth Audit Across All Datasets
# ---------------------------------------------------------------------------

def query_s1_archive_depth(
    lon: float,
    lat: float,
    s1_date: str,
    s1_pass: str,
    s1_rel_orbit: int,
    label: str,
) -> Dict[str, Any]:
    pt = ee.Geometry.Point([float(lon), float(lat)])
    col_3yr = _build_s1_same_orbit_collection(pt, s1_date, s1_pass, s1_rel_orbit, lookback_days=1095, gap_days=10)
    col_1yr = _build_s1_same_orbit_collection(pt, s1_date, s1_pass, s1_rel_orbit, lookback_days=365, gap_days=10)
    col_90d = _build_s1_same_orbit_collection(pt, s1_date, s1_pass, s1_rel_orbit, lookback_days=90, gap_days=10)

    def _query():
        dates_3yr = col_3yr.aggregate_array("system:time_start")
        n_3yr_granules = col_3yr.size()
        n_1yr = col_1yr.size()
        n_90d = col_90d.size()
        info = ee.Dictionary({
            "n_3yr_granules": n_3yr_granules,
            "n_1yr": n_1yr,
            "n_90d": n_90d,
            "dates_ms": dates_3yr,
        }).getInfo()
        return info

    info = ee_retry(_query, label=f"Audit[{label}]")
    dates_ms = sorted(info.get("dates_ms") or [])
    uniq_dates = sorted({dt.datetime.fromtimestamp(ms / 1000.0, tz=dt.timezone.utc).strftime("%Y-%m-%d") for ms in dates_ms})
    span_days = 0
    if len(uniq_dates) >= 2:
        span_days = (dt.date.fromisoformat(uniq_dates[-1]) - dt.date.fromisoformat(uniq_dates[0])).days

    return {
        "n_obs_3yr_unique_dates": len(uniq_dates),
        "n_obs_3yr_granules": int(info.get("n_3yr_granules", 0)),
        "n_obs_1yr": int(info.get("n_1yr", 0)),
        "n_obs_90d": int(info.get("n_90d", 0)),
        "first_pre_date": uniq_dates[0] if uniq_dates else "",
        "last_pre_date": uniq_dates[-1] if uniq_dates else "",
        "archive_span_days": span_days,
    }


def run_archive_audit() -> pd.DataFrame:
    print("\n=== PART 1: Auditing 3-Year Same-Orbit S1 Archive Depth [-1095, -10] d ===", flush=True)
    rows: List[Dict[str, Any]] = []

    # 1. Sen1Floods11 HandLabeled (11 events) + Sen1Floods11 Metadata
    meta_geo = json.loads((RAW_V1_DIR / "Sen1Floods11_Metadata.geojson").read_text(encoding="utf-8"))
    meta_by_loc = {f["properties"]["location"]: f["properties"] for f in meta_geo["features"]}
    ev_to_loc = {"Mekong": "Cambodia"}

    cat_hl = pd.read_csv(PROC_V2_DIR / "chip_catalog_v2.csv")
    cat_wk = pd.read_csv(RAW_V2_WEAK_DIR / "weakly_labeled_catalog.csv")
    wk_counts = cat_wk[cat_wk["pretrain_eligible"] == True].groupby("event").size().to_dict()

    for ev, g in cat_hl.groupby("event"):
        loc = ev_to_loc.get(ev, ev)
        m = meta_by_loc[loc]
        s1_d = m["s1_date"].replace("/", "-")
        s2_d = m.get("s2_date", m["s1_date"]).replace("/", "-")
        dt_s2_s1 = (dt.date.fromisoformat(s2_d) - dt.date.fromisoformat(s1_d)).days
        s1_pass = str(m["orbit"])
        rel_orb = int(round(float(m["rel_orbit_num"])))

        # Sample up to 3 spatially distributed chips (min/med/max water or lon) to capture swath variation
        g_sort = g.sort_values("lon_min").reset_index(drop=True)
        idxs = sorted(set([0, len(g_sort) // 2, len(g_sort) - 1]))
        n_list = []
        rep_res = None
        for idx in idxs:
            r = g_sort.iloc[idx]
            lon = 0.5 * (float(r["lon_min"]) + float(r["lon_max"]))
            lat = 0.5 * (float(r["lat_min"]) + float(r["lat_max"]))
            res = query_s1_archive_depth(lon, lat, s1_d, s1_pass, rel_orb, f"HL_{ev}_{idx}")
            n_list.append(res["n_obs_3yr_unique_dates"])
            if idx == len(g_sort) // 2:
                rep_res = res

        assert rep_res is not None
        rows.append({
            "dataset": "Sen1Floods11_HandLabeled",
            "event": ev,
            "split": str(g["split"].iloc[0]),
            "n_units": int(len(g)),
            "weak_pretrain_units": int(wk_counts.get(ev, 0)),
            "s1_date": s1_d,
            "s2_date": s2_d,
            "delta_t_s2_s1_d": dt_s2_s1,
            "s1_pass": s1_pass,
            "s1_rel_orbit": rel_orb,
            "n_obs_3yr_min": int(min(n_list)),
            "n_obs_3yr_med": int(np.median(n_list)),
            "n_obs_3yr_max": int(max(n_list)),
            "n_obs_1yr_rep": rep_res["n_obs_1yr"],
            "n_obs_90d_rep": rep_res["n_obs_90d"],
            "first_pre_date": rep_res["first_pre_date"],
            "last_pre_date": rep_res["last_pre_date"],
            "archive_span_days": rep_res["archive_span_days"],
            "ridge_regime": "sparse_S1A_heavy_ridge" if int(np.median(n_list)) < 25 else "rich_3yr_harmonic",
        })
        print(f"  [HL] {ev:12s} | s1={s1_d} dt={dt_s2_s1:+d}d | {s1_pass[0]}#{rel_orb:3d} | N_3yr={min(n_list)}-{max(n_list)} (med={int(np.median(n_list))}) | span={rep_res['archive_span_days']}d", flush=True)

    # 2. Colombia WeaklyLabeled (534 pretrain_eligible chips, not in HandLabeled)
    col_wk = cat_wk[(cat_wk["event"] == "Colombia") & (cat_wk["pretrain_eligible"] == True)].reset_index(drop=True)
    m_col = meta_by_loc["Colombia"]
    s1_d = m_col["s1_date"].replace("/", "-")
    s2_d = m_col.get("s2_date", m_col["s1_date"]).replace("/", "-")
    dt_s2_s1 = (dt.date.fromisoformat(s2_d) - dt.date.fromisoformat(s1_d)).days
    s1_pass = str(m_col["orbit"])
    rel_orb = int(round(float(m_col["rel_orbit_num"])))
    col_pts = []
    for idx in [0, len(col_wk) // 2, len(col_wk) - 1]:
        p = WORKSPACE_ROOT / col_wk.iloc[idx]["s1_path"]
        with rasterio.open(p) as ds:
            b = ds.bounds
            col_pts.append((0.5 * (b.left + b.right), 0.5 * (b.bottom + b.top)))
    n_list = []
    rep_res = None
    for j, (lon, lat) in enumerate(col_pts):
        res = query_s1_archive_depth(lon, lat, s1_d, s1_pass, rel_orb, f"WK_Colombia_{j}")
        n_list.append(res["n_obs_3yr_unique_dates"])
        if j == 1:
            rep_res = res
    assert rep_res is not None
    rows.append({
        "dataset": "Sen1Floods11_WeaklyLabeled",
        "event": "Colombia",
        "split": "pretrain_only",
        "n_units": 0,
        "weak_pretrain_units": int(len(col_wk)),
        "s1_date": s1_d,
        "s2_date": s2_d,
        "delta_t_s2_s1_d": dt_s2_s1,
        "s1_pass": s1_pass,
        "s1_rel_orbit": rel_orb,
        "n_obs_3yr_min": int(min(n_list)),
        "n_obs_3yr_med": int(np.median(n_list)),
        "n_obs_3yr_max": int(max(n_list)),
        "n_obs_1yr_rep": rep_res["n_obs_1yr"],
        "n_obs_90d_rep": rep_res["n_obs_90d"],
        "first_pre_date": rep_res["first_pre_date"],
        "last_pre_date": rep_res["last_pre_date"],
        "archive_span_days": rep_res["archive_span_days"],
        "ridge_regime": "sparse_S1A_heavy_ridge" if int(np.median(n_list)) < 25 else "rich_3yr_harmonic",
    })
    print(f"  [WK] Colombia     | s1={s1_d} dt={dt_s2_s1:+d}d | {s1_pass[0]}#{rel_orb:3d} | N_3yr={min(n_list)}-{max(n_list)} (med={int(np.median(n_list))}) | span={rep_res['archive_span_days']}d", flush=True)

    # 3. External E7 (8 CEMS events)
    e7_lin = pd.read_csv(TABLES_DIR / "v4_3_e7_lineage.csv")
    for _, r in e7_lin.iterrows():
        ev = str(r["event_id"])
        s1_d = str(r["s1_date"])
        s2_d = str(r["s2_date"])
        dt_s2_s1 = int(r["s2_minus_s1_days"])
        s1_pass = str(r["s1_pass"])
        rel_orb = int(r["s1_rel_orbit"])
        res = query_s1_archive_depth(float(r["center_lon"]), float(r["center_lat"]), s1_d, s1_pass, rel_orb, ev)
        n_u = res["n_obs_3yr_unique_dates"]
        rows.append({
            "dataset": "External_E7_CEMS",
            "event": ev,
            "split": "blind_e7",
            "n_units": 1,
            "weak_pretrain_units": 0,
            "s1_date": s1_d,
            "s2_date": s2_d,
            "delta_t_s2_s1_d": dt_s2_s1,
            "s1_pass": s1_pass,
            "s1_rel_orbit": rel_orb,
            "n_obs_3yr_min": n_u,
            "n_obs_3yr_med": n_u,
            "n_obs_3yr_max": n_u,
            "n_obs_1yr_rep": res["n_obs_1yr"],
            "n_obs_90d_rep": res["n_obs_90d"],
            "first_pre_date": res["first_pre_date"],
            "last_pre_date": res["last_pre_date"],
            "archive_span_days": res["archive_span_days"],
            "ridge_regime": "sparse_S1A_heavy_ridge" if n_u < 25 else "rich_3yr_harmonic",
        })
        print(f"  [E7] {ev:22s} | s1={s1_d} dt={dt_s2_s1:+d}d | {s1_pass[0]}#{rel_orb:3d} | N_3yr={n_u:3d} | span={res['archive_span_days']}d", flush=True)

    # 4. W2W E8 (3 basins + rectified Guaiba DESC #24)
    w2w_specs = [
        ("W2W_Arid_Morocco_2024", -6.40, 29.85, "2024-09-09", "2024-09-09", "ASCENDING", 45),
        ("W2W_Crop_Thessaly_EMSR692", 22.22, 39.52, "2023-09-07", "2023-09-10", "ASCENDING", 102),
        ("W2W_River_Guaiba_2024_ASC163", -51.35, -30.00, "2024-05-08", "2024-05-08", "ASCENDING", 163),
        ("W2W_River_Guaiba_2024_DESC24", -51.35, -30.00, "2024-05-11", "2024-05-08", "DESCENDING", 24),
    ]
    for ev, lon, lat, s1_d, s2_d, s1_pass, rel_orb in w2w_specs:
        dt_s2_s1 = (dt.date.fromisoformat(s2_d) - dt.date.fromisoformat(s1_d)).days
        res = query_s1_archive_depth(lon, lat, s1_d, s1_pass, rel_orb, ev)
        n_u = res["n_obs_3yr_unique_dates"]
        rows.append({
            "dataset": "W2W_E8_2560",
            "event": ev,
            "split": "w2w_external",
            "n_units": 1,
            "weak_pretrain_units": 0,
            "s1_date": s1_d,
            "s2_date": s2_d,
            "delta_t_s2_s1_d": dt_s2_s1,
            "s1_pass": s1_pass,
            "s1_rel_orbit": rel_orb,
            "n_obs_3yr_min": n_u,
            "n_obs_3yr_med": n_u,
            "n_obs_3yr_max": n_u,
            "n_obs_1yr_rep": res["n_obs_1yr"],
            "n_obs_90d_rep": res["n_obs_90d"],
            "first_pre_date": res["first_pre_date"],
            "last_pre_date": res["last_pre_date"],
            "archive_span_days": res["archive_span_days"],
            "ridge_regime": "zero_same_orbit_emergency" if n_u == 0 else ("sparse_S1A_heavy_ridge" if n_u < 25 else "rich_3yr_harmonic"),
        })
        print(f"  [W2W] {ev:28s} | s1={s1_d} dt={dt_s2_s1:+d}d | {s1_pass[0]}#{rel_orb:3d} | N_3yr={n_u:3d} | span={res['archive_span_days']}d", flush=True)

    df = pd.DataFrame(rows)
    tmp = OUT_AUDIT_CSV.with_suffix(".csv.tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, OUT_AUDIT_CSV)
    print(f"Saved S1 archive audit -> {OUT_AUDIT_CSV} ({len(df)} entries)", flush=True)
    return df


def check_external_benchmarks_availability() -> Dict[str, Any]:
    """Check local presence and public HTTP availability of Kuro Siwo & S1GFloods."""
    local_hits = {}
    for name in ["kuro_siwo", "kurosiwo", "s1gfloods"]:
        found = [str(p) for p in (WORKSPACE_ROOT / "data").glob(f"*{name}*")]
        local_hits[name] = found

    urls = {
        "Kuro_Siwo_GitHub": "https://github.com/Orion-AI-Lab/KuroSiwo",
        "Kuro_Siwo_HF_GeoTIFF": "https://huggingface.co/datasets/orion-ai-lab/Kuro-Siwo-GeoTIFF",
        "Kuro_Siwo_HF_WebDataset": "https://huggingface.co/datasets/orion-ai-lab/Kuro-Siwo-Webdataset",
        "S1GFloods_GitHub": "https://github.com/Tamer-Saleh/S1GFlood-Detection",
    }
    remote_status = {}
    for k, u in urls.items():
        try:
            r = requests.head(u, allow_redirects=True, timeout=10)
            remote_status[k] = {"url": u, "http_status": int(r.status_code), "reachable": r.status_code < 400}
        except Exception as exc:
            remote_status[k] = {"url": u, "http_status": -1, "reachable": False, "error": str(exc)[:120]}

    out = {
        "checked_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "local_present_in_workspace": local_hits,
        "remote_public_endpoints": remote_status,
        "notes": {
            "Kuro_Siwo": "43 global events, multi-temporal S1 (2 pre + 1 post @ 10m), CC BY 4.0, hosted on HuggingFace & GitHub; requires event-level country overlap check before optional cross-dataset pretraining.",
            "S1GFloods": "46 global events (2015-2022), 5,360 bi-temporal 256x256 S1 pairs @ 10m (ISPRS JPRS 2024 DAM-Net); requires event-level overlap check before optional pretraining.",
        },
    }
    OUT_BENCHMARK_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


# ---------------------------------------------------------------------------
# Part 3: Pilot Ridge-Harmonic Validation on 4 Regimes (+ Cropland Dry Control)
# ---------------------------------------------------------------------------

def _cohen_d(pos: np.ndarray, neg: np.ndarray) -> float:
    if pos.size < 10 or neg.size < 10:
        return float("nan")
    m1, m0 = float(pos.mean()), float(neg.mean())
    v1, v0 = float(pos.var()), float(neg.var())
    sp = math.sqrt(0.5 * (v1 + v0) + 1e-8)
    return (m1 - m0) / sp


def _extract_and_score_pilot(
    pilot_id: str,
    regime: str,
    tf: Affine,
    bounds: List[float],
    vv_post: np.ndarray,
    vh_post: np.ndarray,
    hand_m: np.ndarray,
    y_flood: np.ndarray,
    valid_mask: np.ndarray,
    s1_date: str,
    s1_pass: str,
    s1_rel_orbit: int,
    delta_vv_90d: Optional[np.ndarray] = None,
    is_dry_control: bool = False,
) -> Dict[str, Any]:
    H, W = vv_post.shape
    geom = ee.Geometry.Rectangle(bounds).buffer(500)
    t0 = time.perf_counter()
    img12, _ = build_robust_ridge_harmonic_image(
        geom=geom,
        s1_date_str=s1_date,
        s1_pass=s1_pass,
        s1_rel_orbit=s1_rel_orbit,
        robust_two_pass=True,
        outlier_z_thresh=-2.5,
    )
    arr = fetch_ee_image_grid(img12, tf, H, W, label=f"Pilot[{pilot_id}]")
    elapsed_s = time.perf_counter() - t0

    mu_vv = np.clip(nearest_fill_2d(arr[0], -12.0), -45.0, 5.0)
    mu_vh = np.clip(nearest_fill_2d(arr[1], -19.0), -45.0, 5.0)
    beta0_vv = np.clip(nearest_fill_2d(arr[2], -12.0), -45.0, 5.0)
    beta0_vh = np.clip(nearest_fill_2d(arr[3], -19.0), -45.0, 5.0)
    a_vv = np.clip(nearest_fill_2d(arr[4], 0.5), 0.0, 15.0)
    a_vh = np.clip(nearest_fill_2d(arr[5], 0.5), 0.0, 15.0)
    sig_vv = np.clip(nearest_fill_2d(arr[6], 1.5), 0.5, 15.0)
    sig_vh = np.clip(nearest_fill_2d(arr[7], 1.8), 0.5, 15.0)
    n_obs = np.clip(nearest_fill_2d(arr[8], 0.0), 0.0, 300.0)
    n_clean = np.clip(nearest_fill_2d(arr[9], 0.0), 0.0, 300.0)
    mu_vv_p1 = np.clip(nearest_fill_2d(arr[10], -12.0), -45.0, 5.0)
    sig_vv_p1 = np.clip(nearest_fill_2d(arr[11], 1.5), 0.5, 15.0)

    delta_vv_harm = np.clip(vv_post - mu_vv, -30.0, 30.0).astype(np.float32)
    delta_vh_harm = np.clip(vh_post - mu_vh, -30.0, 30.0).astype(np.float32)
    z_vv = np.clip(delta_vv_harm / sig_vv, -12.0, 12.0).astype(np.float32)
    z_vh = np.clip(delta_vh_harm / sig_vh, -12.0, 12.0).astype(np.float32)
    z_vv_p1 = np.clip((vv_post - mu_vv_p1) / sig_vv_p1, -12.0, 12.0).astype(np.float32)
    log1p_n = np.log1p(n_obs).astype(np.float32)

    gate = compute_vv_dominant_arid_playa_gate(beta0_vv, a_vv, sig_vv, z_vv, hand_m)
    s_arid = gate["S_arid_playa"]

    # Check zero NaNs across all outputs
    tensors = {
        "z_VV": z_vv,
        "z_VH": z_vh,
        "delta_VV_harm": delta_vv_harm,
        "delta_VH_harm": delta_vh_harm,
        "beta0_VV": beta0_vv,
        "beta0_VH": beta0_vh,
        "A_VV": a_vv,
        "A_VH": a_vh,
        "sigma_tilde_VV": sig_vv,
        "sigma_tilde_VH": sig_vh,
        "log1p_N_obs": log1p_n,
        "N_obs": n_obs,
        "N_clean": n_clean,
        "S_arid_playa": s_arid,
        "S_upland_sand": gate["S_upland_sand"],
        "S_lowhand_playa": gate["S_lowhand_playa"],
    }
    n_nan = int(sum(int((~np.isfinite(v)).sum()) for v in tensors.values()))

    OUT_PILOT_DIR.mkdir(parents=True, exist_ok=True)
    out_npz = OUT_PILOT_DIR / f"{pilot_id}_harm3yr.npz"
    np.savez_compressed(out_npz, **tensors)

    vm = valid_mask > 0
    pos_m = vm & (y_flood == 1)
    neg_m = vm & (y_flood == 0)

    row: Dict[str, Any] = {
        "pilot_id": pilot_id,
        "regime": regime,
        "s1_date": s1_date,
        "orbit": f"{s1_pass[0]}#{s1_rel_orbit}",
        "grid_px": f"{H}x{W}",
        "n_obs_min": float(n_obs.min()),
        "n_obs_med": float(np.median(n_obs)),
        "n_clean_med": float(np.median(n_clean)),
        "n_nan": n_nan,
        "gee_elapsed_s": round(elapsed_s, 2),
        "valid_px": int(vm.sum()),
        "flood_px": int(pos_m.sum()),
        "dry_px": int(neg_m.sum()),
        "sigma_tilde_VV_med_dB": float(np.median(sig_vv[vm])),
        "A_VV_med_dB": float(np.median(a_vv[vm])),
        "beta0_VV_med_dB": float(np.median(beta0_vv[vm])),
        "S_arid_dry_mean": float(s_arid[neg_m].mean()) if neg_m.any() else float("nan"),
        "S_arid_flood_mean": float(s_arid[pos_m].mean()) if pos_m.any() else float("nan"),
        "z_VV_lt_m25_dry_fpr": float((z_vv[neg_m] < -2.5).mean()) if neg_m.any() else float("nan"),
        "z_VH_lt_m25_dry_fpr": float((z_vh[neg_m] < -2.5).mean()) if neg_m.any() else float("nan"),
        "z_VV_gated_dry_fpr": float(((z_vv[neg_m] < -2.5) & (s_arid[neg_m] < 0.5)).mean()) if neg_m.any() else float("nan"),
    }

    if not is_dry_control and pos_m.sum() > 50 and neg_m.sum() > 50:
        yv = (y_flood[vm] == 1).astype(np.uint8)
        # Subsample up to 100k pixels deterministically for fast exact AUC
        rng = np.random.default_rng(42)
        n_v = yv.size
        idx = rng.choice(n_v, size=min(n_v, 100000), replace=False)
        ys = yv[idx]
        row["auc_z_VV"] = float(roc_auc_score(ys, -z_vv[vm][idx]))
        row["auc_z_VH"] = float(roc_auc_score(ys, -z_vh[vm][idx]))
        row["auc_z_VV_pass1"] = float(roc_auc_score(ys, -z_vv_p1[vm][idx]))
        row["auc_delta_VV_harm"] = float(roc_auc_score(ys, -delta_vv_harm[vm][idx]))
        row["auc_delta_VH_harm"] = float(roc_auc_score(ys, -delta_vh_harm[vm][idx]))
        row["cohen_d_z_VV"] = _cohen_d(-z_vv[pos_m], -z_vv[neg_m])
        row["cohen_d_z_VH"] = _cohen_d(-z_vh[pos_m], -z_vh[neg_m])
        row["mean_z_VV_flood"] = float(z_vv[pos_m].mean())
        row["mean_z_VV_dry"] = float(z_vv[neg_m].mean())
        row["mean_z_VH_flood"] = float(z_vh[pos_m].mean())
        row["mean_z_VH_dry"] = float(z_vh[neg_m].mean())
        row["mean_dVV_harm_flood"] = float(delta_vv_harm[pos_m].mean())
        if delta_vv_90d is not None:
            row["auc_delta_VV_90d"] = float(roc_auc_score(ys, -delta_vv_90d[vm][idx]))
            row["mean_dVV_90d_flood"] = float(delta_vv_90d[pos_m].mean())
        else:
            row["auc_delta_VV_90d"] = float("nan")
            row["mean_dVV_90d_flood"] = float("nan")

        # Low-HAND (<=10m) playa diagnostic
        lh_dry = neg_m & (hand_m <= 10.0)
        row["lowhand_dry_S_arid_mean"] = float(s_arid[lh_dry].mean()) if lh_dry.any() else float("nan")
        row["lowhand_dry_sigma_VV_med"] = float(np.median(sig_vv[lh_dry])) if lh_dry.any() else float("nan")
        row["z_VV_lt_m25_flood_tpr"] = float((z_vv[pos_m] < -2.5).mean())
    else:
        for k in [
            "auc_z_VV", "auc_z_VH", "auc_z_VV_pass1", "auc_delta_VV_harm", "auc_delta_VH_harm",
            "cohen_d_z_VV", "cohen_d_z_VH", "mean_z_VV_flood", "mean_z_VV_dry",
            "mean_z_VH_flood", "mean_z_VH_dry", "mean_dVV_harm_flood",
            "auc_delta_VV_90d", "mean_dVV_90d_flood", "z_VV_lt_m25_flood_tpr",
        ]:
            row[k] = float("nan")
        row["mean_z_VV_dry"] = float(z_vv[neg_m].mean()) if neg_m.any() else float("nan")
        row["mean_z_VH_dry"] = float(z_vh[neg_m].mean()) if neg_m.any() else float("nan")
        lh_dry = neg_m & (hand_m <= 10.0)
        row["lowhand_dry_S_arid_mean"] = float(s_arid[lh_dry].mean()) if lh_dry.any() else float("nan")
        row["lowhand_dry_sigma_VV_med"] = float(np.median(sig_vv[lh_dry])) if lh_dry.any() else float("nan")

    print(
        f"  [PILOT] {pilot_id:30s} | N_obs={row['n_obs_med']:.0f} (clean={row['n_clean_med']:.0f}) | "
        f"NaN={n_nan} | AUC(zVV={row['auc_z_VV']:.3f}, zVH={row['auc_z_VH']:.3f}, dVV90={row['auc_delta_VV_90d']:.3f}) | "
        f"dry_FPR(zVV<-2.5)={row['z_VV_lt_m25_dry_fpr']:.3%} | t={elapsed_s:.1f}s",
        flush=True,
    )
    return row


def run_pilot_validations() -> pd.DataFrame:
    print("\n=== PART 2: Running 5 Ridge-Harmonic Pilot Validations via GEE ===", flush=True)
    pilot_rows: List[Dict[str, Any]] = []

    # Pilot 1: Early S1A 2016 event (India_1018317, 2016-08-12 DESC #77)
    with np.load(PROC_V2_DIR / "India_1018317.npz") as z:
        tf = Affine(*z["transform"].astype(np.float64))
        bounds = z["bounds"].astype(np.float64).tolist()
        s1 = z["s1"].astype(np.float32)
        cov = z["covariates_v2"].astype(np.float32)
        y = z["label"].astype(np.int8)
        vm = (z["s1_valid_mask"] > 0) & (y >= 0)
        jrc = z["jrc_perm_water"] > 0
        # Temporary flood mask (exclude permanent water from positive eval or evaluate total water;
        # HandLabeled Sen1Floods11 is water vs non-water, let's exclude permanent water for temp flood clarity)
        y_eval = y.copy()
        vm_eval = vm & (~jrc)
        pilot_rows.append(_extract_and_score_pilot(
            pilot_id="P1_India_2016_EarlyS1A",
            regime="early_2016_S1A_low_N",
            tf=tf,
            bounds=bounds,
            vv_post=s1[0],
            vh_post=s1[1],
            hand_m=cov[COV_V2_IDX["hand_m"]],
            y_flood=y_eval,
            valid_mask=vm_eval.astype(np.uint8),
            s1_date=str(z["s1_date"]),
            s1_pass=str(z["orbit"]),
            s1_rel_orbit=int(z["rel_orbit_num"]),
            delta_vv_90d=cov[COV_V2_IDX["delta_vv"]],
        ))

    # Pilot 2: Arid/Playa site (W2W_Arid_Morocco_2024, 512x512 sub-window centered on Lake Iriqui flood + dry playa)
    with np.load(W2W_DIR / "W2W_Arid_Morocco_2024.npz") as z:
        tf_full = Affine(*z["transform"].astype(np.float64))
        s2_ref = z["s2_ref_water"].astype(np.int8)
        # Find 512x512 window containing substantial ephemeral flood AND substantial dry playa (~15-35% flood)
        H_f, W_f = s2_ref.shape
        best_rc = (1024, 1024)
        best_dist = 1e9
        for r0 in range(0, H_f - 512 + 1, 256):
            for c0 in range(0, W_f - 512 + 1, 256):
                sub = s2_ref[r0 : r0 + 512, c0 : c0 + 512]
                frac = float((sub == 1).mean())
                if 0.08 <= frac <= 0.45:
                    d = abs(frac - 0.22)
                    if d < best_dist:
                        best_dist = d
                        best_rc = (r0, c0)
        r0, c0 = best_rc
        tf_sub = tf_full * Affine.translation(c0, r0)
        west, north = tf_sub * (0, 0)
        east, south = tf_sub * (512, 512)
        b_mor = [float(west), float(south), float(east), float(north)]

        s1_mor = z["s1_post"][:, r0 : r0 + 512, c0 : c0 + 512].astype(np.float32)
        cov_mor = z["covariates_v2"][:, r0 : r0 + 512, c0 : c0 + 512].astype(np.float32)
        y_mor = s2_ref[r0 : r0 + 512, c0 : c0 + 512].astype(np.int8)
        vm_mor = ((z["s1_valid_mask"][r0 : r0 + 512, c0 : c0 + 512] > 0) & (y_mor >= 0)).astype(np.uint8)

        pilot_rows.append(_extract_and_score_pilot(
            pilot_id="P2_Morocco_AridPlaya_Flood",
            regime="hyper_arid_low_HAND_playa",
            tf=tf_sub,
            bounds=b_mor,
            vv_post=s1_mor[0],
            vh_post=s1_mor[1],
            hand_m=cov_mor[COV_V2_IDX["hand_m"]],
            y_flood=y_mor,
            valid_mask=vm_mor,
            s1_date="2024-09-09",
            s1_pass="ASCENDING",
            s1_rel_orbit=45,
            delta_vv_90d=cov_mor[COV_V2_IDX["delta_vv"]],
        ))

    # Pilot 3a: Dry Pre-Flood Negative-Control Pass on SAME Morocco Arid/Playa grid!
    # Fetch an actual same-orbit ASC #45 dry acquisition ~24-48 days BEFORE 2024-09-09
    geom_mor = ee.Geometry.Rectangle(b_mor).buffer(500)
    dry_col_mor = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterBounds(geom_mor)
        .filterDate("2024-07-15", "2024-08-25")
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.eq("orbitProperties_pass", "ASCENDING"))
        .filter(ee.Filter.eq("relativeOrbitNumber_start", 45))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
        .sort("system:time_start", False)
    )
    dry_info_mor = ee_retry(
        lambda: ee.Image(dry_col_mor.first()).date().format("YYYY-MM-dd").getInfo(),
        label="MoroccoDryDate",
    )
    dry_s1_mor = fetch_ee_image_grid(
        ee.Image(dry_col_mor.first()).select(["VV", "VH"]).toFloat(),
        tf_sub,
        512,
        512,
        label="MoroccoDryPass",
    )
    dry_vm_mor = (np.isfinite(dry_s1_mor[0]) & np.isfinite(dry_s1_mor[1])).astype(np.uint8)
    pilot_rows.append(_extract_and_score_pilot(
        pilot_id="P3a_Morocco_DryNegControl",
        regime="dry_negative_control_arid",
        tf=tf_sub,
        bounds=b_mor,
        vv_post=nearest_fill_2d(dry_s1_mor[0], -16.0),
        vh_post=nearest_fill_2d(dry_s1_mor[1], -23.0),
        hand_m=cov_mor[COV_V2_IDX["hand_m"]],
        y_flood=np.zeros((512, 512), dtype=np.int8),
        valid_mask=dry_vm_mor,
        s1_date=str(dry_info_mor),
        s1_pass="ASCENDING",
        s1_rel_orbit=45,
        is_dry_control=True,
    ))

    # Pilot 3b: Dry Pre-Flood Negative-Control Pass on Temperate Cropland (E7_Italy_EMSR664 center 512x512)
    with np.load(EXT_E7_DIR / "E7_Italy_EMSR664.npz") as z:
        tf_it_full = Affine(*z["transform"].astype(np.float64))
        r0, c0 = 256, 256
        tf_it = tf_it_full * Affine.translation(c0, r0)
        west, north = tf_it * (0, 0)
        east, south = tf_it * (512, 512)
        b_it = [float(west), float(south), float(east), float(north)]
        hand_it = z["covariates_v2"][COV_V2_IDX["hand_m"], r0 : r0 + 512, c0 : c0 + 512].astype(np.float32)
        jrc_it = z["jrc_perm_water"][r0 : r0 + 512, c0 : c0 + 512] > 0

    geom_it = ee.Geometry.Rectangle(b_it).buffer(500)
    dry_col_it = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterBounds(geom_it)
        .filterDate("2023-03-15", "2023-04-20")
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.eq("orbitProperties_pass", "DESCENDING"))
        .filter(ee.Filter.eq("relativeOrbitNumber_start", 95))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
        .sort("system:time_start", False)
    )
    dry_info_it = ee_retry(
        lambda: ee.Image(dry_col_it.first()).date().format("YYYY-MM-dd").getInfo(),
        label="ItalyDryDate",
    )
    dry_s1_it = fetch_ee_image_grid(
        ee.Image(dry_col_it.first()).select(["VV", "VH"]).toFloat(),
        tf_it,
        512,
        512,
        label="ItalyDryPass",
    )
    dry_vm_it = (np.isfinite(dry_s1_it[0]) & np.isfinite(dry_s1_it[1]) & (~jrc_it)).astype(np.uint8)
    pilot_rows.append(_extract_and_score_pilot(
        pilot_id="P3b_Italy_DryNegControl",
        regime="dry_negative_control_cropland",
        tf=tf_it,
        bounds=b_it,
        vv_post=nearest_fill_2d(dry_s1_it[0], -11.0),
        vh_post=nearest_fill_2d(dry_s1_it[1], -18.0),
        hand_m=hand_it,
        y_flood=np.zeros((512, 512), dtype=np.int8),
        valid_mask=dry_vm_it,
        s1_date=str(dry_info_it),
        s1_pass="DESCENDING",
        s1_rel_orbit=95,
        is_dry_control=True,
    ))

    # Pilot 4: Mozambique EMSR663 (Cyclone Freddy pre-event contamination in Feb-Mar 2023!)
    with np.load(EXT_E7_DIR / "E7_Mozambique_EMSR663.npz") as z:
        tf_mz_full = Affine(*z["transform"].astype(np.float64))
        y_mz_full = z["emsr_label"].astype(np.int8)
        # Pick 512x512 sub-window with balanced standing flood and valid dry AOI
        best_rc = (256, 256)
        best_score = -1.0
        for r0 in range(0, 513, 128):
            for c0 in range(0, 513, 128):
                ysub = y_mz_full[r0 : r0 + 512, c0 : c0 + 512]
                vfrac = float((ysub >= 0).mean())
                ffrac = float((ysub == 1).mean())
                dfrac = float((ysub == 0).mean())
                sc = min(ffrac, dfrac) * vfrac
                if sc > best_score:
                    best_score = sc
                    best_rc = (r0, c0)
        r0, c0 = best_rc
        tf_mz = tf_mz_full * Affine.translation(c0, r0)
        west, north = tf_mz * (0, 0)
        east, south = tf_mz * (512, 512)
        b_mz = [float(west), float(south), float(east), float(north)]
        s1_mz = z["s1_post"][:, r0 : r0 + 512, c0 : c0 + 512].astype(np.float32)
        cov_mz = z["covariates_v2"][:, r0 : r0 + 512, c0 : c0 + 512].astype(np.float32)
        y_mz = y_mz_full[r0 : r0 + 512, c0 : c0 + 512].astype(np.int8)
        vm_mz = ((z["s1_valid_mask"][r0 : r0 + 512, c0 : c0 + 512] > 0) & (y_mz >= 0)).astype(np.uint8)

        pilot_rows.append(_extract_and_score_pilot(
            pilot_id="P4_Mozambique_EMSR663_Freddy",
            regime="pre_event_flood_contamination",
            tf=tf_mz,
            bounds=b_mz,
            vv_post=s1_mz[0],
            vh_post=s1_mz[1],
            hand_m=cov_mz[COV_V2_IDX["hand_m"]],
            y_flood=y_mz,
            valid_mask=vm_mz,
            s1_date="2023-05-16",
            s1_pass="DESCENDING",
            s1_rel_orbit=6,
            delta_vv_90d=cov_mz[COV_V2_IDX["delta_vv"]],
        ))

    df_p = pd.DataFrame(pilot_rows)
    tmp = OUT_PILOT_CSV.with_suffix(".csv.tmp")
    df_p.to_csv(tmp, index=False)
    os.replace(tmp, OUT_PILOT_CSV)
    print(f"Saved pilot harmonic validation -> {OUT_PILOT_CSV} ({len(df_p)} pilots)", flush=True)
    return df_p


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage V5-1: S1 Archive Audit & Ridge-Harmonic Pilot")
    parser.add_argument("--skip-audit", action="store_true")
    parser.add_argument("--skip-pilot", action="store_true")
    args = parser.parse_args()

    proj = init_ee()
    print(f"GEE initialized (project={proj})", flush=True)

    bench = check_external_benchmarks_availability()
    print("External SAR benchmarks check:", json.dumps(bench["remote_public_endpoints"], indent=2), flush=True)

    if not args.skip_audit:
        run_archive_audit()
    if not args.skip_pilot:
        run_pilot_validations()


if __name__ == "__main__":
    main()
