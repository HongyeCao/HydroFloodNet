#!/usr/bin/env python3
"""Stage V5-4 Step 1-2: Unseal & Export Exact 10-m External_E9_6 + Paired E9_Dry_6 + 0%-Cycle DAG Cache.

Strictly uses `python`.
Requires `outputs/tables/v5_08_pre_unseal_audit_proof.json` to exist BEFORE any E9 export.
NEVER modifies any V4 baseline files or V5 frozen checkpoints.

Exports at EXACT 10 m resolution (1024x1024, 2x2 tiled 512x512 stitched losslessly, 2-worker polite GEE):
  1. `data/external_e9/{event_id}.npz`                 : CEMS ground truth + S1/S2 post + 15-ch covariates_v2 + 90d/1yr S1 + JRC
  2. `data/processed_v5/external_e9/{event_id}.npz`    : 3-yr Same-Orbit Ridge-Harmonic bundle (z_VV, z_VH, dVV, beta0, A, sigma_tilde, S_arid)
  3. `data/processed_v5/e9_dry_6/{event_id}_dry.npz`   : Paired pre-disaster dry pass ([-90,-40]d) + its OWN causal 3-yr harmonic + 90d pre + S2
  4. `data/processed_v5/dag_cache/external_e9/*_dag.npz` & `dag_cache/e9_dry_6/*_dag.npz`: 0.00% Kahn cycle Edge-Adherent DAG caches

Outputs:
  - `outputs/tables/v5_08_e9_lineage.csv`
  - `outputs/tables/v5_08_e9_dry_lineage.csv`
"""

from __future__ import annotations

import concurrent.futures
import datetime as dt
import hashlib
import json
import math
import os
import shutil
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

import ee
import geopandas as gpd
import numpy as np
import pandas as pd
import requests
import torch
from pyproj import Geod
from rasterio.features import rasterize
from rasterio.io import MemoryFile
from rasterio.transform import Affine

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from scripts.models_v2.dataset_v2 import COV_V2_IDX
from scripts.v2_03_build_wall_to_wall import S2_BANDS_13, VALID_D8_CODES, compute_s2_cloud_prob
from scripts.v4_3_02_build_external_e7 import choose_optimal_1024_window, fetch_subtile_ee
from scripts.v5.v5_01_gee_harmonic_extractor import ee_retry, init_ee, nearest_fill_2d
from scripts.v5.v5_03_batch_export_datasets import (
    atomic_save_npz_with_done,
    build_v5_harmonic_image_10band,
    fetch_ee_tiled_exact,
    is_done,
    postprocess_harmonic_bundle,
)
from scripts.v5.v5_04_precompute_dag_cache import compute_and_verify_dag_on_gpu

EXT_E9_DIR = WORKSPACE_ROOT / "data" / "external_e9"
RAW_E9_EMSR_DIR = EXT_E9_DIR / "raw_emsr"
PROC_V5_DIR = WORKSPACE_ROOT / "data" / "processed_v5"
TABLES_DIR = WORKSPACE_ROOT / "outputs" / "tables"
PROOF_JSON = TABLES_DIR / "v5_08_pre_unseal_audit_proof.json"
V5_MANIFEST_JSON = TABLES_DIR / "v5_frozen_models_manifest_pre_e9.json"
V4_SNAP_JSON = WORKSPACE_ROOT / "docs" / "v4.7-rse-baseline_snapshot.json"

FORBIDDEN_COUNTRIES = {
    "Bolivia", "Cambodia", "Colombia", "Ghana", "India", "Laos", "Nigeria",
    "Pakistan", "Paraguay", "Somalia", "Spain", "Sri Lanka", "United States",
    "Vietnam", "Morocco", "Greece", "Brazil",
    "Cameroon", "Mozambique", "Italy", "Romania", "France", "Germany", "Poland", "Mexico",
}

# 6 Strictly Country-Disjoint 2024-2026 Non-S2 Independent Radar CEMS Flood Activations
# (Note: pre-registered EMSR764 Austria had 98% flood trace / 0.05 km2 standing water and
# EMSR927 Nepal was 6-Mass Movement/Landslide; transparently substituted prior to ANY inference
# with standing-flood X-SAR DEL activations EMSR856 Albania & EMSR768 Croatia.)
E9_EVENTS: List[Dict[str, Any]] = [
    {
        "event_id": "E9_Czechia_EMSR756",
        "emsr_code": "EMSR756_AOI05_DEL",
        "country": "Czechia",
        "continent": "Europe",
        "biome": "agricultural_periurban_floodplain",
        "ref_sensor": "PAZ-1_X_SAR_3m",
        "emsr_date": "2024-09-16",
        "s1_date": "2024-09-15",
        "s1_pass": "DESCENDING",
        "s1_rel_orbit": 124,
        "zip_url": "https://rapidmapping.emergency.copernicus.eu/backend/EMSR756/AOI05/DEL_PRODUCT/EMSR756_AOI05_DEL_PRODUCT_v1.zip",
        "prereg_status": "exact_preregistered_country",
    },
    {
        "event_id": "E9_Slovakia_EMSR757",
        "emsr_code": "EMSR757_AOI01_DEL_M01",
        "country": "Slovakia",
        "continent": "Europe",
        "biome": "riverine_narrow_tributaries",
        "ref_sensor": "RADARSAT-2_C_SAR_5m",
        "emsr_date": "2024-09-16",
        "s1_date": "2024-09-15",
        "s1_pass": "DESCENDING",
        "s1_rel_orbit": 124,
        "zip_url": "https://rapidmapping.emergency.copernicus.eu/backend/EMSR757/AOI01/DEL_MONIT01/EMSR757_AOI01_DEL_MONIT01_v1.zip",
        "prereg_status": "exact_preregistered_country",
    },
    {
        "event_id": "E9_Ecuador_EMSR789",
        "emsr_code": "EMSR789_AOI05_DEL_M01",
        "country": "Ecuador",
        "continent": "South America",
        "biome": "equatorial_tropical_coastal_cropland",
        "ref_sensor": "COSMO-SkyMed_SG_X_SAR_5m",
        "emsr_date": "2025-03-11",
        "s1_date": "2025-03-11",
        "s1_pass": "ASCENDING",
        "s1_rel_orbit": 91,
        "zip_url": "https://rapidmapping.emergency.copernicus.eu/backend/EMSR789/AOI05/DEL_MONIT01/EMSR789_AOI05_DEL_MONIT01_v1.zip",
        "prereg_status": "exact_preregistered_country",
    },
    {
        "event_id": "E9_Portugal_EMSR864",
        "emsr_code": "EMSR864_AOI03_DEL",
        "country": "Portugal",
        "continent": "Europe",
        "biome": "coastal_estuary_floodplain_lt5m",
        "ref_sensor": "ICEYE_X_SAR_6m",
        "emsr_date": "2026-02-06",
        "s1_date": "2026-02-07",
        "s1_pass": "ASCENDING",
        "s1_rel_orbit": 45,
        "zip_url": "https://rapidmapping.emergency.copernicus.eu/backend/EMSR864/AOI03/DEL_PRODUCT/EMSR864_AOI03_DEL_PRODUCT_v1.zip",
        "prereg_status": "exact_preregistered_country",
    },
    {
        "event_id": "E9_Albania_EMSR856",
        "emsr_code": "EMSR856_AOI01_DEL",
        "country": "Albania",
        "continent": "Europe",
        "biome": "mediterranean_coastal_delta_lt5m",
        "ref_sensor": "COSMO-SkyMed_SG_X_SAR_10m",
        "emsr_date": "2026-01-09",
        "s1_date": "2026-01-10",
        "s1_pass": "ASCENDING",
        "s1_rel_orbit": 73,
        "zip_url": "https://rapidmapping.emergency.copernicus.eu/backend/EMSR856/AOI01/DEL_PRODUCT/EMSR856_AOI01_DEL_PRODUCT_v2.zip",
        "prereg_status": "pre_inference_sub_for_receded_EMSR764_AT",
    },
    {
        "event_id": "E9_Croatia_EMSR768",
        "emsr_code": "EMSR768_AOI02_DEL",
        "country": "Croatia",
        "continent": "Europe",
        "biome": "temperate_riverine_confluence",
        "ref_sensor": "COSMO-SkyMed_X_SAR_30m",
        "emsr_date": "2024-10-04",
        "s1_date": "2024-10-02",
        "s1_pass": "DESCENDING",
        "s1_rel_orbit": 22,
        "zip_url": "https://rapidmapping.emergency.copernicus.eu/backend/EMSR768/AOI02/DEL_PRODUCT/EMSR768_AOI02_DEL_PRODUCT_v1.zip",
        "prereg_status": "pre_inference_sub_for_landslide_EMSR927_NP",
    },
]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_pre_unseal_proof() -> None:
    assert PROOF_JSON.exists(), f"Missing pre-unseal audit proof: {PROOF_JSON}!"
    proof = json.loads(PROOF_JSON.read_text(encoding="utf-8"))
    assert proof["e9_bytes_on_disk_before_unseal"] == 0
    assert proof["v5_checkpoints_verified_count"] == 33
    assert sha256_file(V5_MANIFEST_JSON) == proof["v5_manifest_sha256"], "V5 pre-E9 manifest altered!"
    snap = json.loads(V4_SNAP_JSON.read_text(encoding="utf-8"))
    for rel, info in snap["key_file_hashes"].items():
        assert sha256_file(WORKSPACE_ROOT / rel) == info["sha256"], f"V4 baseline altered: {rel}"
    print(f"[AUDIT] Pre-unseal proof verified ({proof['audit_utc']}, 33 V5 ckpts + 16 V4 artifacts intact).", flush=True)


def ensure_e9_emsr_extracted(ev: Dict[str, Any]) -> Path:
    RAW_E9_EMSR_DIR.mkdir(parents=True, exist_ok=True)
    eid = ev["event_id"]
    zp = RAW_E9_EMSR_DIR / f"{eid}.zip"
    if not zp.exists() or zp.stat().st_size == 0:
        r = requests.get(ev["zip_url"], timeout=90)
        r.raise_for_status()
        tmp = zp.with_suffix(".zip.tmp")
        tmp.write_bytes(r.content)
        os.replace(tmp, zp)
    ex = RAW_E9_EMSR_DIR / eid
    if not ex.exists() or not any(ex.rglob("*.shp")):
        ex.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zp, "r") as zf:
            zf.extractall(ex)
    return ex


def build_one_e9_flood_and_harmonic(ev: Dict[str, Any]) -> Tuple[Dict[str, Any], Affine, List[float]]:
    eid = ev["event_id"]
    assert ev["country"] not in FORBIDDEN_COUNTRIES, f"Country overlap: {ev['country']}"
    out_v2 = EXT_E9_DIR / f"{eid}.npz"
    out_v5 = PROC_V5_DIR / "external_e9" / f"{eid}.npz"
    ex_dir = ensure_e9_emsr_extracted(ev)
    tf, bounds, w_km, h_km, aoi_mask, flood_mask, trace_mask = choose_optimal_1024_window(ex_dir, size_px=1024)

    H = W = 1024
    lon_c = 0.5 * (bounds[0] + bounds[2])
    lat_c = 0.5 * (bounds[1] + bounds[3])
    area_km2 = w_km * h_km
    px_area_km2 = area_km2 / (1024.0 * 1024.0)

    if out_v2.exists() and is_done(out_v5):
        with np.load(out_v2) as z:
            meta = json.loads(str(z["meta_json"]))
        print(f"  [E9-FLOOD] {eid:24s} | cached | flood={meta['temp_flood_area_km2']:.2f} km2 | dt={meta['s2_minus_s1_days']}d", flush=True)
        return meta, tf, bounds

    t0 = time.perf_counter()
    geom = ee.Geometry.Rectangle(bounds).buffer(1000)
    s1_date = ee.Date(ev["s1_date"])
    s1_pass = ev["s1_pass"]
    s1_orb = int(ev["s1_rel_orbit"])

    s1_all = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterBounds(geom)
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
    )

    # Co-event S1 on exact relative orbit
    s1_post_col = s1_all.filterDate(s1_date, s1_date.advance(1, "day")).filter(ee.Filter.eq("orbitProperties_pass", s1_pass)).filter(ee.Filter.eq("relativeOrbitNumber_start", s1_orb))
    s1_post_fb = s1_all.filterDate(s1_date.advance(-1, "day"), s1_date.advance(2, "day")).filter(ee.Filter.eq("orbitProperties_pass", s1_pass)).filter(ee.Filter.eq("relativeOrbitNumber_start", s1_orb))
    s1_post_img = s1_post_col.select(["VV", "VH", "angle"]).median().unmask(s1_post_fb.select(["VV", "VH", "angle"]).median())
    s1_post_valid = s1_post_img.select("VV").mask().gt(0).unmask(0).rename("s1_post_valid").toFloat()

    # Same-orbit 90d & 1yr pre-flood stats (for M0_Causal90d & 1-yr SAR-ADFI)
    s1_pre90_col = s1_all.filterDate(s1_date.advance(-90, "day"), s1_date.advance(-10, "day")).filter(ee.Filter.eq("orbitProperties_pass", s1_pass)).filter(ee.Filter.eq("relativeOrbitNumber_start", s1_orb))
    s1_pre365_col = s1_all.filterDate(s1_date.advance(-365, "day"), s1_date.advance(-10, "day")).filter(ee.Filter.eq("orbitProperties_pass", s1_pass)).filter(ee.Filter.eq("relativeOrbitNumber_start", s1_orb))
    n_pre90 = int(ee_retry(lambda: s1_pre90_col.size().getInfo(), label=f"E9_pre90[{eid}]"))
    n_pre365 = int(ee_retry(lambda: s1_pre365_col.size().getInfo(), label=f"E9_pre365[{eid}]"))
    s1_pre_img = s1_pre90_col.select(["VV", "VH"]).median().unmask(s1_pre365_col.select(["VV", "VH"]).median()).rename(["s1_pre_vv", "s1_pre_vh"]).toFloat()
    adfi_med = s1_pre365_col.select(["VV"]).median().rename("adfi_vv_med").unmask(-12.0).toFloat()
    adfi_std = s1_pre365_col.select(["VV"]).reduce(ee.Reducer.stdDev()).rename("adfi_vv_std").unmask(1.5).toFloat()
    adfi_cnt = s1_pre365_col.select(["VV"]).count().rename("adfi_vv_cnt").unmask(1.0).toFloat()

    # Pre-flood S2 NDVI [-90, -5]d
    s2_pre_col = ee.ImageCollection("COPERNICUS/S2_HARMONIZED").filterBounds(geom).filterDate(s1_date.advance(-90, "day"), s1_date.advance(-5, "day"))
    cs_pre = ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED").filterBounds(geom).filterDate(s1_date.advance(-90, "day"), s1_date.advance(-5, "day"))
    ndvi_t1 = s2_pre_col.linkCollection(cs_pre, ["cs_cdf"]).map(lambda im: im.normalizedDifference(["B8", "B4"]).updateMask(im.select("cs_cdf").gte(0.50)).rename("ndvi_pre").toFloat()).median()
    ndvi_t2 = s2_pre_col.map(lambda im: im.normalizedDifference(["B8", "B4"]).rename("ndvi_pre").toFloat()).median()
    ndvi_pre = ndvi_t1.unmask(ndvi_t2).rename("ndvi_pre").toFloat()

    # Static terrain & JRC (WorldCover stored ONLY in covariates_v2 for audit/DOFA parity, NEVER fed to V5 encoders!)
    worldcover = ee.ImageCollection("ESA/WorldCover/v200").first().select("Map").rename("worldcover").toFloat()
    fabdem = ee.ImageCollection("projects/sat-io/open-datasets/FABDEM").mosaic().setDefaultProjection("EPSG:4326", None, 30).rename("elevation").toFloat()
    slope = ee.Terrain.slope(fabdem).rename("slope").toFloat()
    merit = ee.Image("MERIT/Hydro/v1_0_1").select(["dir", "upa", "hnd"]).toFloat()
    jrc_occ_img = ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("occurrence").unmask(0).rename("jrc_occ").toFloat()

    img_sar_cov = ee.Image.cat([
        s1_post_img.select(["VV", "VH"]).rename(["s1_post_vv", "s1_post_vh"]),
        s1_pre_img, s1_post_img.select("angle").rename("s1_angle"),
        ndvi_pre, worldcover, fabdem, slope, merit, jrc_occ_img, s1_post_valid,
        adfi_med, adfi_std, adfi_cnt,
    ]).toFloat()

    # Closest operational S2 L1C within [s1_date - 3d, s1_date + 4d]
    s2_post_col = ee.ImageCollection("COPERNICUS/S2_HARMONIZED").filterBounds(geom).filterDate(s1_date.advance(-3, "day"), s1_date.advance(4, "day"))
    n_s2 = int(ee_retry(lambda: s2_post_col.size().getInfo(), label=f"E9_n_s2[{eid}]"))
    if n_s2 > 0:
        s2_dates = ee_retry(lambda: s2_post_col.map(lambda i: ee.Feature(None, {"d": i.date().format("YYYY-MM-dd")})).aggregate_array("d").distinct().getInfo(), label=f"E9_s2d[{eid}]")
        t_s1 = dt.date.fromisoformat(ev["s1_date"])
        s2_best_date = min(s2_dates, key=lambda ds: abs((dt.date.fromisoformat(ds) - t_s1).days))
        img_s2_post = s2_post_col.filterDate(ee.Date(s2_best_date), ee.Date(s2_best_date).advance(1, "day")).select(S2_BANDS_13).mosaic().unmask(0.0).toFloat()
        s2_lag_d = (dt.date.fromisoformat(s2_best_date) - t_s1).days
    else:
        s2_best_date = "NONE"
        s2_lag_d = 0
        img_s2_post = None

    # Fetch 2x2 subtiles of 512x512 @ exact 10 m
    sar_full = np.zeros((17, H, W), dtype=np.float32)
    s2_full = np.zeros((13, H, W), dtype=np.float32)
    for r0 in (0, 512):
        for c0 in (0, 512):
            sar_full[:, r0 : r0 + 512, c0 : c0 + 512] = fetch_subtile_ee(img_sar_cov, tf, r0, c0, 512, f"E9_SAR[{eid}_{r0}_{c0}]")
            if img_s2_post is not None:
                s2_full[:, r0 : r0 + 512, c0 : c0 + 512] = fetch_subtile_ee(img_s2_post, tf, r0, c0, 512, f"E9_S2[{eid}_{r0}_{c0}]")

    s1_post_vv = np.clip(nearest_fill_2d(sar_full[0], -12.0), -50.0, 10.0)
    s1_post_vh = np.clip(nearest_fill_2d(sar_full[1], -19.0), -50.0, 10.0)
    s1_pre_vv = np.clip(nearest_fill_2d(sar_full[2], -12.0), -50.0, 10.0)
    s1_pre_vh = np.clip(nearest_fill_2d(sar_full[3], -19.0), -50.0, 10.0)
    s1_angle = np.clip(nearest_fill_2d(sar_full[4], 38.0), 15.0, 55.0)
    ndvi_pre_arr = np.clip(nearest_fill_2d(sar_full[5], 0.2), -1.0, 1.0)
    wc_raw = np.rint(nearest_fill_2d(sar_full[6], 30.0)).astype(np.uint8)
    elev = np.clip(nearest_fill_2d(sar_full[7], 50.0), -100.0, 8000.0)
    slope_arr = np.clip(nearest_fill_2d(sar_full[8], 0.5), 0.0, 89.0)
    fdir_raw = np.rint(nearest_fill_2d(sar_full[9], 0.0)).astype(np.uint8)
    fdir_arr = np.where(np.isin(fdir_raw, VALID_D8_CODES), fdir_raw, 0).astype(np.uint8)
    upa = np.clip(nearest_fill_2d(sar_full[10], 0.0), 0.0, 1e7)
    hand = np.clip(nearest_fill_2d(sar_full[11], 5.0), 0.0, 500.0)
    jrc_occ = np.clip(np.rint(nearest_fill_2d(sar_full[12], 0.0)), 0, 100).astype(np.uint8)
    s1_valid = (sar_full[13] > 0.5) & np.isfinite(sar_full[0]) & np.isfinite(sar_full[1])
    adfi_vv_med = np.clip(nearest_fill_2d(sar_full[14], -12.0), -50.0, 10.0)
    adfi_vv_std = np.clip(nearest_fill_2d(sar_full[15], 1.5), 0.05, 20.0)
    adfi_vv_cnt = np.clip(nearest_fill_2d(sar_full[16], float(max(n_pre365, 2))), 2.0, 200.0)

    s1_post = np.stack([s1_post_vv, s1_post_vh], axis=0).astype(np.float32)
    cov = np.stack([
        s1_pre_vv, s1_pre_vh, np.clip(s1_post_vv - s1_pre_vv, -30.0, 30.0), np.clip(s1_post_vh - s1_pre_vh, -30.0, 30.0),
        s1_angle, ndvi_pre_arr,
        (wc_raw == 60).astype(np.float32), (wc_raw == 80).astype(np.float32),
        (wc_raw == 10).astype(np.float32), (wc_raw == 40).astype(np.float32), (wc_raw == 50).astype(np.float32),
        elev, slope_arr, upa, hand,
    ], axis=0).astype(np.float32)

    if img_s2_post is not None:
        s2_finite = np.isfinite(s2_full).all(axis=0)
        s2_nonzero = np.nansum(np.abs(s2_full), axis=0) > 0.0
        s2_valid = (s2_finite & s2_nonzero).astype(np.uint8)
        s2_post = np.where(np.isfinite(s2_full), np.clip(s2_full / 10000.0, 0.0, 2.0), 0.0).astype(np.float32)
        s2_cp = compute_s2_cloud_prob(s2_post, s2_valid)
    else:
        s2_post = np.zeros((13, H, W), dtype=np.float32)
        s2_valid = np.zeros((H, W), dtype=np.uint8)
        s2_cp = np.ones((H, W), dtype=np.float32)

    s2_clear_frac = float(((s2_valid > 0) & (s2_cp < 0.50)).mean())
    jrc_perm50 = (jrc_occ >= 50).astype(np.uint8)
    jrc_occ80 = jrc_occ >= 80

    emsr_label = np.full((H, W), -1, dtype=np.int8)
    valid_aoi = (aoi_mask == 1) & s1_valid & (trace_mask == 0)
    emsr_label[valid_aoi] = 0
    emsr_label[valid_aoi & (flood_mask == 1)] = 1
    total_water_label = np.where(emsr_label >= 0, ((emsr_label == 1) | jrc_occ80).astype(np.int8), -1).astype(np.int8)
    valid_tmp = (emsr_label >= 0) & (~jrc_occ80)
    temp_flood_px = int(((emsr_label == 1) & valid_tmp).sum())
    valid_px = int((emsr_label >= 0).sum())
    valid_tmp_px = int(valid_tmp.sum())

    # 3-yr Same-Orbit Ridge-Harmonic bundle @ exact 10 m (2x2 tiled 512x512)
    img10, cold_start, n_same_g = build_v5_harmonic_image_10band(geom, ev["s1_date"], s1_pass, s1_orb)
    arr10 = fetch_ee_tiled_exact(img10, tf, H, W, n_bands=10, tile_sz=512, label=f"E9_Harm[{eid}]")
    bundle = postprocess_harmonic_bundle(arr10=arr10, vv_post=s1_post_vv, vh_post=s1_post_vh, s1_angle=s1_angle, hand_m=hand, cold_start=cold_start)

    hs = np.array([25.0, 0.5, 0.25, 0.0], dtype=np.float32)  # neutral placeholder (unused by V5 or DOFA)
    s1_lag_d = (dt.date.fromisoformat(ev["s1_date"]) - dt.date.fromisoformat(ev["emsr_date"])).days
    meta = {
        "event_id": eid, "emsr_code": ev["emsr_code"], "country": ev["country"], "continent": ev["continent"],
        "biome": ev["biome"], "ref_sensor": ev["ref_sensor"], "prereg_status": ev["prereg_status"],
        "emsr_date": ev["emsr_date"], "s1_date": ev["s1_date"], "s1_minus_emsr_days": int(s1_lag_d),
        "s2_date": s2_best_date, "s2_minus_s1_days": int(s2_lag_d), "s1_pass": s1_pass, "s1_rel_orbit": s1_orb,
        "s1_pre90_same_orbit_n": n_pre90, "s1_pre365_same_orbit_n": n_pre365, "n_same_3yr_global": int(n_same_g),
        "cold_start_flag": int(cold_start), "center_lon": round(lon_c, 5), "center_lat": round(lat_c, 5),
        "geod_area_km2": round(area_km2, 3), "px_area_km2": px_area_km2,
        "valid_px": valid_px, "valid_tmp_px": valid_tmp_px, "temp_flood_px": temp_flood_px,
        "temp_flood_area_km2": round(temp_flood_px * px_area_km2, 3),
        "s2_clear_frac": round(s2_clear_frac, 4), "cloud_pct": round(100.0 * (1.0 - s2_clear_frac), 1),
        "zip_url": ev["zip_url"],
    }

    EXT_E9_DIR.mkdir(parents=True, exist_ok=True)
    tmp_v2 = out_v2.with_name(out_v2.stem + ".tmp.npz")
    np.savez_compressed(
        tmp_v2,
        s1_post=s1_post, s2_post=s2_post, s2_valid_mask=s2_valid, s2_cloud_prob=s2_cp,
        s1_valid_mask=s1_valid.astype(np.uint8), covariates_v2=cov, hydro_scalars=hs,
        flow_dir=fdir_arr, jrc_perm_water=jrc_perm50, jrc_occ=jrc_occ,
        emsr_label=emsr_label, total_water_label=total_water_label,
        adfi_vv_med=adfi_vv_med, adfi_vv_std=adfi_vv_std, adfi_vv_cnt=adfi_vv_cnt,
        transform=np.array([tf.a, tf.b, tf.c, tf.d, tf.e, tf.f], dtype=np.float64),
        bounds=np.array(bounds, dtype=np.float64), crs="EPSG:4326", meta_json=json.dumps(meta),
    )
    os.replace(tmp_v2, out_v2)

    bundle.update({
        "event_id": np.array(eid), "s1_date": np.array(ev["s1_date"]), "s2_date": np.array(s2_best_date),
        "delta_t_s2_s1_d": np.array(int(s2_lag_d), dtype=np.int16), "orbit": np.array(s1_pass),
        "rel_orbit_num": np.array(s1_orb, dtype=np.int32), "n_same_global": np.array(int(n_same_g), dtype=np.int32),
        "transform": np.array([tf.a, tf.b, tf.c, tf.d, tf.e, tf.f], dtype=np.float64),
        "bounds": np.array(bounds, dtype=np.float64), "source_v2_path": np.array(f"data/external_e9/{eid}.npz"),
    })
    atomic_save_npz_with_done(out_v5, bundle)
    print(
        f"  [E9-FLOOD] {eid:24s} | exported {time.perf_counter()-t0:.1f}s | flood={meta['temp_flood_area_km2']:.2f} km2 | "
        f"N3yr={n_same_g} | dt={s2_lag_d}d | cloud={meta['cloud_pct']:.1f}%",
        flush=True,
    )
    return meta, tf, bounds


def build_one_e9_dry(ev: Dict[str, Any], tf: Affine, bounds: List[float]) -> Dict[str, Any]:
    eid = ev["event_id"]
    dry_id = f"{eid}_dry"
    out_dry = PROC_V5_DIR / "e9_dry_6" / f"{dry_id}.npz"
    if is_done(out_dry):
        with np.load(out_dry) as z:
            return {
                "scene_id": dry_id, "event_id": eid, "country": ev["country"], "biome": ev["biome"],
                "dry_s1_date": str(z["s1_date"]), "dry_s2_date": str(z["s2_date"]),
                "delta_t_s2_s1_d": int(z["delta_t_s2_s1_d"]), "n_same_3yr_global": int(z["n_same_global"]),
                "s2_clear_frac": round(float(((z["s2_valid_mask"] > 0) & (z["s2_cloud_prob"] < 0.50)).mean()), 4),
            }

    t0 = time.perf_counter()
    H = W = 1024
    with np.load(EXT_E9_DIR / f"{eid}.npz") as zv2:
        cov_flood = zv2["covariates_v2"].astype(np.float32)
        jrc_occ = zv2["jrc_occ"].astype(np.uint8)
        jrc_perm50 = zv2["jrc_perm_water"].astype(np.uint8)
        fdir_arr = zv2["flow_dir"].astype(np.uint8)
        elev_m = cov_flood[COV_V2_IDX["elevation_m"]]
        slope_deg = cov_flood[COV_V2_IDX["slope_deg"]]
        hand_m = cov_flood[COV_V2_IDX["hand_m"]]
        upa_km2 = cov_flood[COV_V2_IDX["upa_km2"]]

    geom = ee.Geometry.Rectangle(bounds)
    geom_buf = geom.buffer(1000)
    s1_pass = ev["s1_pass"]
    rel_orb = int(ev["s1_rel_orbit"])
    d_flood = ee.Date(ev["s1_date"])

    # Pick normal pre-disaster dry S1 pass in [-90, -40] d (fallback [-120, -35] d) on exact same relative orbit
    s1_all = (
        ee.ImageCollection("COPERNICUS/S1_GRD").filterBounds(geom)
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.eq("orbitProperties_pass", s1_pass))
        .filter(ee.Filter.eq("relativeOrbitNumber_start", rel_orb))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
    )
    dry_col = s1_all.filterDate(d_flood.advance(-90, "day"), d_flood.advance(-40, "day")).sort("system:time_start", False)
    if int(ee_retry(lambda: dry_col.size().getInfo(), label=f"E9DryCnt[{dry_id}]")) == 0:
        dry_col = s1_all.filterDate(d_flood.advance(-120, "day"), d_flood.advance(-35, "day")).sort("system:time_start", False)
    dry_date_str = str(ee_retry(lambda: ee.Image(dry_col.first()).date().format("YYYY-MM-dd").getInfo(), label=f"E9DryDate[{dry_id}]"))
    d_dry = ee.Date(dry_date_str)

    # Dry-pass S1 + causal 90d pre-median + causal 90d pre-NDVI
    s1_dry_im = dry_col.filterDate(d_dry, d_dry.advance(1, "day")).select(["VV", "VH", "angle"]).median().toFloat()
    s1_pre90_dry = s1_all.filterDate(d_dry.advance(-90, "day"), d_dry.advance(-10, "day")).select(["VV", "VH"]).median().unmask(
        s1_all.filterDate(d_dry.advance(-365, "day"), d_dry.advance(-10, "day")).select(["VV", "VH"]).median()
    ).rename(["pre_vv", "pre_vh"]).toFloat()
    s2_pre_dry = ee.ImageCollection("COPERNICUS/S2_HARMONIZED").filterBounds(geom_buf).filterDate(d_dry.advance(-90, "day"), d_dry.advance(-5, "day"))
    cs_pre_dry = ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED").filterBounds(geom_buf).filterDate(d_dry.advance(-90, "day"), d_dry.advance(-5, "day"))
    ndvi_dry = s2_pre_dry.linkCollection(cs_pre_dry, ["cs_cdf"]).map(
        lambda im: im.normalizedDifference(["B8", "B4"]).updateMask(im.select("cs_cdf").gte(0.50)).rename("ndvi").toFloat()
    ).median().unmask(s2_pre_dry.map(lambda im: im.normalizedDifference(["B8", "B4"]).rename("ndvi").toFloat()).median()).toFloat()

    img_dry6 = ee.Image.cat([s1_dry_im, s1_pre90_dry, ndvi_dry]).toFloat()
    arr6 = fetch_ee_tiled_exact(img_dry6, tf, H, W, n_bands=6, tile_sz=512, label=f"E9DryS1[{dry_id}]")
    s1_valid = (np.isfinite(arr6[0]) & np.isfinite(arr6[1])).astype(np.uint8)
    vv_dry = np.clip(nearest_fill_2d(arr6[0], -12.0), -50.0, 10.0)
    vh_dry = np.clip(nearest_fill_2d(arr6[1], -19.0), -50.0, 10.0)
    ang_dry = np.clip(nearest_fill_2d(arr6[2], 38.0), 15.0, 55.0)
    pre90_vv = np.clip(nearest_fill_2d(arr6[3], -12.0), -50.0, 10.0)
    pre90_vh = np.clip(nearest_fill_2d(arr6[4], -19.0), -50.0, 10.0)
    ndvi_dry_arr = np.clip(nearest_fill_2d(arr6[5], 0.25), -1.0, 1.0)
    s1_post = np.stack([vv_dry, vh_dry], axis=0).astype(np.float32)

    # Closest low-cloud S2 within +/- 5 d of dry_date_str
    s2_col = ee.ImageCollection("COPERNICUS/S2_HARMONIZED").filterBounds(geom).filterDate(d_dry.advance(-5, "day"), d_dry.advance(6, "day")).sort("CLOUDY_PIXEL_PERCENTAGE", True)
    if int(ee_retry(lambda: s2_col.size().getInfo(), label=f"E9DryS2Cnt[{dry_id}]")) > 0:
        s2_date_str = str(ee_retry(lambda: ee.Image(s2_col.first()).date().format("YYYY-MM-dd").getInfo(), label=f"E9DryS2Date[{dry_id}]"))
        d_s2 = ee.Date(s2_date_str)
        arr_s2 = fetch_ee_tiled_exact(s2_col.filterDate(d_s2, d_s2.advance(1, "day")).select(S2_BANDS_13).mosaic().toFloat(), tf, H, W, n_bands=13, tile_sz=512, label=f"E9DryS2[{dry_id}]")
        s2_valid = (np.isfinite(arr_s2).all(axis=0) & (np.nansum(np.abs(arr_s2), axis=0) > 0.0)).astype(np.uint8)
        s2_refl = np.where(np.isfinite(arr_s2), np.clip(arr_s2 / 10000.0, 0.0, 2.0), 0.0).astype(np.float32)
        s2_cloud = compute_s2_cloud_prob(s2_refl, s2_valid)
        dt_s2_s1 = (dt.date.fromisoformat(s2_date_str) - dt.date.fromisoformat(dry_date_str)).days
    else:
        s2_date_str = dry_date_str
        s2_refl = np.zeros((13, H, W), dtype=np.float32)
        s2_valid = np.zeros((H, W), dtype=np.uint8)
        s2_cloud = np.ones((H, W), dtype=np.float32)
        dt_s2_s1 = 0

    # Causal 3-yr Same-Orbit Ridge-Harmonic strictly BEFORE dry_date_str [-1095, -10] d!
    img10, cold_start, n_same_g = build_v5_harmonic_image_10band(geom_buf, dry_date_str, s1_pass, rel_orb)
    arr10 = fetch_ee_tiled_exact(img10, tf, H, W, n_bands=10, tile_sz=512, label=f"E9DryHarm[{dry_id}]")
    bundle = postprocess_harmonic_bundle(arr10=arr10, vv_post=vv_dry, vh_post=vh_dry, s1_angle=ang_dry, hand_m=hand_m, cold_start=cold_start)

    # Assemble covariates_v2 cleanly for M0_Causal90d & DOFA parity
    cov_dry = cov_flood.copy()
    cov_dry[COV_V2_IDX["s1_pre_vv"]] = pre90_vv
    cov_dry[COV_V2_IDX["s1_pre_vh"]] = pre90_vh
    cov_dry[COV_V2_IDX["delta_vv"]] = np.clip(vv_dry - pre90_vv, -30.0, 30.0)
    cov_dry[COV_V2_IDX["delta_vh"]] = np.clip(vh_dry - pre90_vh, -30.0, 30.0)
    cov_dry[COV_V2_IDX["s1_angle"]] = ang_dry
    cov_dry[COV_V2_IDX["ndvi_pre"]] = ndvi_dry_arr

    jrc_occ80 = jrc_occ >= 80
    label_dry = np.where((s1_valid > 0) & (~jrc_occ80), 0, -1).astype(np.int8)

    bundle.update({
        "scene_id": np.array(dry_id), "event_id": np.array(eid), "country": np.array(ev["country"]), "biome": np.array(ev["biome"]),
        "s1_post": s1_post, "s1_valid_mask": s1_valid, "s1_angle": ang_dry,
        "s2_post": s2_refl, "s2_valid_mask": s2_valid, "s2_cloud_prob": s2_cloud,
        "covariates_v2": cov_dry, "flow_dir": fdir_arr, "ndvi_pre": ndvi_dry_arr,
        "elev_m": elev_m, "slope_deg": slope_deg, "hand_m": hand_m, "upa_km2": upa_km2,
        "jrc_perm_water": jrc_perm50, "jrc_occ": jrc_occ, "label_temp_flood": label_dry,
        "s1_date": np.array(dry_date_str), "s2_date": np.array(s2_date_str),
        "delta_t_s2_s1_d": np.array(int(dt_s2_s1), dtype=np.int16),
        "orbit": np.array(s1_pass), "rel_orbit_num": np.array(rel_orb, dtype=np.int32),
        "n_same_global": np.array(int(n_same_g), dtype=np.int32),
        "transform": np.array([tf.a, tf.b, tf.c, tf.d, tf.e, tf.f], dtype=np.float64),
        "bounds": np.array(bounds, dtype=np.float64),
    })
    atomic_save_npz_with_done(out_dry, bundle)
    s2_clr = float(((s2_valid > 0) & (s2_cloud < 0.50)).mean())
    print(
        f"  [E9-DRY  ] {dry_id:24s} | exported {time.perf_counter()-t0:.1f}s | dry_date={dry_date_str} | "
        f"N3yr={n_same_g} | dt={dt_s2_s1}d | S2_clr={s2_clr:.1%}",
        flush=True,
    )
    return {
        "scene_id": dry_id, "event_id": eid, "country": ev["country"], "biome": ev["biome"],
        "dry_s1_date": dry_date_str, "dry_s2_date": s2_date_str, "delta_t_s2_s1_d": int(dt_s2_s1),
        "n_same_3yr_global": int(n_same_g), "s2_clear_frac": round(s2_clr, 4),
    }


def precompute_e9_dag_caches(device: torch.device) -> None:
    print("\n=== Precomputing & Verifying 0.00%-Cycle Edge-Adherent DAG Cache for External_E9_6 + E9_Dry_6 ===", flush=True)
    for split, src_dir, is_dry in [
        ("external_e9", PROC_V5_DIR / "external_e9", False),
        ("e9_dry_6", PROC_V5_DIR / "e9_dry_6", True),
    ]:
        out_dir = PROC_V5_DIR / "dag_cache" / split
        out_dir.mkdir(parents=True, exist_ok=True)
        for p in sorted(src_dir.glob("*.npz")):
            with np.load(p) as z:
                # Assert 0 NaNs/Infs in exported file!
                for k in z.files:
                    arr = z[k]
                    if np.issubdtype(arr.dtype, np.floating):
                        assert np.isfinite(arr).all(), f"Non-finite in {p}:{k}!"
                if is_dry:
                    s1 = z["s1_post"].astype(np.float32)
                    elev = z["elev_m"].astype(np.float32)
                    hand = z["hand_m"].astype(np.float32)
                    slope = z["slope_deg"].astype(np.float32)
                else:
                    with np.load(WORKSPACE_ROOT / str(z["source_v2_path"])) as zv2:
                        s1 = zv2["s1_post"].astype(np.float32)
                        cov = zv2["covariates_v2"].astype(np.float32)
                        elev = cov[COV_V2_IDX["elevation_m"]]
                        hand = cov[COV_V2_IDX["hand_m"]]
                        slope = cov[COV_V2_IDX["slope_deg"]]
            payload, cyc_rate, n_edges, m_stab_mean = compute_and_verify_dag_on_gpu(s1, elev, hand, slope, device)
            assert cyc_rate == 0.0, f"Cycle detected in {p.stem}!"
            out_dag = out_dir / f"{p.stem}_dag.npz"
            tmp = out_dag.with_name(out_dag.stem + ".tmp.npz")
            np.savez_compressed(tmp, **payload)
            os.replace(tmp, out_dag)
            print(f"  [DAG-OK] {split:11s} | {p.stem:28s} | 0 NaNs | cyc=0.00% | edges={n_edges:4d} | m_stab={m_stab_mean:.3f}", flush=True)


def main() -> None:
    verify_pre_unseal_proof()
    # Clean probe scratch folder if present
    probe_dir = EXT_E9_DIR / "raw_emsr_probe"
    if probe_dir.exists():
        shutil.rmtree(probe_dir)

    proj = init_ee()
    print(f"[E9-UNSEAL] GEE initialized ({proj}). Exporting 6 External_E9_6 flood passes + 6 paired E9_Dry_6 dry passes @ exact 10 m...", flush=True)

    e9_metas = []
    e9_dry_metas = []
    # Polite 2-worker concurrency for E9 flood + paired dry exports
    def _run_event(ev: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        m_fl, tf, bounds = build_one_e9_flood_and_harmonic(ev)
        m_dr = build_one_e9_dry(ev, tf, bounds)
        return m_fl, m_dr

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        for m_fl, m_dr in ex.map(_run_event, E9_EVENTS):
            e9_metas.append(m_fl)
            e9_dry_metas.append(m_dr)

    pd.DataFrame(e9_metas).to_csv(TABLES_DIR / "v5_08_e9_lineage.csv", index=False)
    pd.DataFrame(e9_dry_metas).to_csv(TABLES_DIR / "v5_08_e9_dry_lineage.csv", index=False)
    print("\n=== External_E9_6 Export Lineage ===")
    print(pd.DataFrame(e9_metas)[["event_id", "country", "ref_sensor", "s1_date", "s2_minus_s1_days", "cloud_pct", "n_same_3yr_global", "temp_flood_area_km2"]].to_string(index=False))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    precompute_e9_dag_caches(device)
    print("\n[E9-EXPORT COMPLETE] All 12 scenes verified: 0 NaNs/Infs, 0.00% Kahn DAG cycles!", flush=True)


if __name__ == "__main__":
    main()
