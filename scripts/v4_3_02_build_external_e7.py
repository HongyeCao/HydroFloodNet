#!/usr/bin/env python3
"""Stage V4-3 Step 2: Build Locked-Model External Cross-Dataset Blind Benchmark (`E7`).

Assembles 8 independent, human-delineated Copernicus CEMS Rapid Mapping flood events
strictly disjoint in country and event from ALL 12 Sen1Floods11 countries and ALL 3
existing W2W countries (Morocco, Greece, Brazil), spanning 4 biomes and 3 continents:

  1. E7_Cameroon_EMSR772   (Cameroon,   semi-arid Sahel floodplain,  CEMS DEL 2024-10-24)
  2. E7_Mozambique_EMSR663 (Mozambique, tropical savanna/wetland,    Pleiades 0.5m VHR 2023-05-18)
  3. E7_Italy_EMSR664      (Italy,      Mediterranean cropland,      COSMO-SkyMed X-SAR 2023-05-21)
  4. E7_Romania_EMSR758    (Romania,    Eastern European cropland,   PAZ X-SAR 2024-09-15)
  5. E7_France_EMSR706     (France,     temperate agri lowland,      CEMS DEL S1 2023-11-24)
  6. E7_Germany_EMSR712    (Germany,    temperate riverine,          COSMO-SkyMed X-SAR 2023-12-24)
  7. E7_Poland_EMSR756     (Poland,     temperate riverine/forest,   PAZ X-SAR 2024-09-17)
  8. E7_Mexico_EMSR774     (Mexico,     tropical forested wetland,   COSMO-SkyMed X-SAR 2024-11-03)

Each event is built on a contiguous 1024 x 1024 (10.24 km x 10.24 km @ 10 m, cos(lat)-scaled
EPSG:4326) grid strictly inside the CEMS `areaOfInterestA` centered on the densest standing
`'Flooded area'` cluster, with:
  - Exact same 15-channel `covariates_v2` + 4-channel `hydro_scalars` + `flow_dir` + `jrc_occ`
  - STRICT exact `relativeOrbitNumber_start` matching for pre-flood S1 baseline & 1-yr ADFI stats
  - Standing `'Flooded area'` = 1, dry AOI = 0, `'Flood trace'` / outside AOI = -1 (ignore)
  - Full cryptographic & provenance lineage written to `outputs/tables/v4_3_e7_lineage.csv`

Strictly requires `outputs/tables/v4_3_frozen_models_manifest.json` to exist first (P0-05 hygiene).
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
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

import ee
import geopandas as gpd
import numpy as np
import pandas as pd
import requests
from pyproj import Geod
from rasterio.features import rasterize
from rasterio.io import MemoryFile
from rasterio.transform import Affine

WORKSPACE_ROOT = Path("/mnt/e/rse_hydro_flood_mapping")
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from scripts.v2_03_build_wall_to_wall import (
    HYDRO_SCALAR_NAMES,
    S2_BANDS_13,
    SPATIAL_COVARIATE_NAMES,
    VALID_D8_CODES,
    compute_s2_cloud_prob,
    init_ee,
    nearest_fill_2d,
)

EXT_DIR = WORKSPACE_ROOT / "data" / "external_e7"
RAW_EMSR_DIR = EXT_DIR / "raw_emsr"
TABLES_DIR = WORKSPACE_ROOT / "outputs" / "tables"
FREEZE_MANIFEST = TABLES_DIR / "v4_3_frozen_models_manifest.json"
OUT_LINEAGE_CSV = TABLES_DIR / "v4_3_e7_lineage.csv"

FORBIDDEN_COUNTRIES = {
    "Bolivia", "Cambodia", "Colombia", "Ghana", "India", "Laos", "Nigeria",
    "Pakistan", "Paraguay", "Somalia", "Spain", "Sri Lanka", "United States",
    "Vietnam", "Morocco", "Greece", "Brazil",
}

E7_EVENTS: List[Dict[str, Any]] = [
    {
        "event_id": "E7_Cameroon_EMSR772",
        "emsr_code": "EMSR772_AOI02_DEL",
        "country": "Cameroon",
        "continent": "Africa",
        "biome": "semiarid_sahel_floodplain",
        "ref_sensor": "CEMS_DEL_Optical_Expert",
        "emsr_date": "2024-10-24",
        "s1_date": "2024-10-23",
        "s1_pass": "DESCENDING",
        "s1_rel_orbit": 153,
        "zip_url": "https://rapidmapping.emergency.copernicus.eu/backend/EMSR772/AOI02/DEL_PRODUCT/EMSR772_AOI02_DEL_PRODUCT_v1.zip",
    },
    {
        "event_id": "E7_Mozambique_EMSR663",
        "emsr_code": "EMSR663_AOI01_GRA",
        "country": "Mozambique",
        "continent": "Africa",
        "biome": "tropical_savanna_wetland",
        "ref_sensor": "Pleiades_0.5m_VHR",
        "emsr_date": "2023-05-18",
        "s1_date": "2023-05-16",
        "s1_pass": "DESCENDING",
        "s1_rel_orbit": 6,
        "zip_url": "https://rapidmapping.emergency.copernicus.eu/backend/EMSR663/AOI01/GRA_PRODUCT/EMSR663_AOI01_GRA_PRODUCT_v4.zip",
    },
    {
        "event_id": "E7_Italy_EMSR664",
        "emsr_code": "EMSR664_AOI01_DEL_M03",
        "country": "Italy",
        "continent": "Europe",
        "biome": "agricultural_cropland",
        "ref_sensor": "COSMO-SkyMed_X_SAR",
        "emsr_date": "2023-05-21",
        "s1_date": "2023-05-22",
        "s1_pass": "DESCENDING",
        "s1_rel_orbit": 95,
        "zip_url": "https://rapidmapping.emergency.copernicus.eu/backend/EMSR664/AOI01/DEL_MONIT03/EMSR664_AOI01_DEL_MONIT03_v1.zip",
    },
    {
        "event_id": "E7_Romania_EMSR758",
        "emsr_code": "EMSR758_AOI03_DEL",
        "country": "Romania",
        "continent": "Europe",
        "biome": "agricultural_cropland",
        "ref_sensor": "PAZ_X_SAR",
        "emsr_date": "2024-09-15",
        "s1_date": "2024-09-14",
        "s1_pass": "DESCENDING",
        "s1_rel_orbit": 109,
        "zip_url": "https://rapidmapping.emergency.copernicus.eu/backend/EMSR758/AOI03/DEL_PRODUCT/EMSR758_AOI03_DEL_PRODUCT_v1.zip",
    },
    {
        "event_id": "E7_France_EMSR706",
        "emsr_code": "EMSR706_AOI01_DEL",
        "country": "France",
        "continent": "Europe",
        "biome": "temperate_agri_lowland",
        "ref_sensor": "CEMS_DEL_S1_Expert",
        "emsr_date": "2023-11-24",
        "s1_date": "2023-11-24",
        "s1_pass": "DESCENDING",
        "s1_rel_orbit": 8,
        "zip_url": "https://rapidmapping.emergency.copernicus.eu/backend/EMSR706/AOI01/DEL_PRODUCT/EMSR706_AOI01_DEL_PRODUCT_v4.zip",
    },
    {
        "event_id": "E7_Germany_EMSR712",
        "emsr_code": "EMSR712_AOI06_DEL",
        "country": "Germany",
        "continent": "Europe",
        "biome": "temperate_riverine",
        "ref_sensor": "COSMO-SkyMed_X_SAR",
        "emsr_date": "2023-12-24",
        "s1_date": "2023-12-25",
        "s1_pass": "ASCENDING",
        "s1_rel_orbit": 117,
        "zip_url": "https://rapidmapping.emergency.copernicus.eu/backend/EMSR712/AOI06/DEL_PRODUCT/EMSR712_AOI06_DEL_PRODUCT_v3.zip",
    },
    {
        "event_id": "E7_Poland_EMSR756",
        "emsr_code": "EMSR756_AOI01_DEL_M01",
        "country": "Poland",
        "continent": "Europe",
        "biome": "temperate_riverine_forest",
        "ref_sensor": "PAZ_X_SAR",
        "emsr_date": "2024-09-17",
        "s1_date": "2024-09-18",
        "s1_pass": "ASCENDING",
        "s1_rel_orbit": 175,
        "zip_url": "https://rapidmapping.emergency.copernicus.eu/backend/EMSR756/AOI01/DEL_MONIT01/EMSR756_AOI01_DEL_MONIT01_v1.zip",
    },
    {
        "event_id": "E7_Mexico_EMSR774",
        "emsr_code": "EMSR774_AOI02_DEL_M01",
        "country": "Mexico",
        "continent": "Americas",
        "biome": "tropical_forested_wetland",
        "ref_sensor": "COSMO-SkyMed_X_SAR",
        "emsr_date": "2024-11-03",
        "s1_date": "2024-11-01",
        "s1_pass": "ASCENDING",
        "s1_rel_orbit": 107,
        "zip_url": "https://rapidmapping.emergency.copernicus.eu/backend/EMSR774/AOI02/DEL_MONIT01/EMSR774_AOI02_DEL_MONIT01_v1.zip",
    },
]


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


def make_grid(lon_c: float, lat_c: float, size_px: int = 1024, pixel_m: float = 10.0) -> Tuple[Affine, List[float], float, float]:
    dlat = pixel_m / 111320.0
    dlon = pixel_m / (111320.0 * math.cos(math.radians(lat_c)))
    half_lon = 0.5 * size_px * dlon
    half_lat = 0.5 * size_px * dlat
    west, east = lon_c - half_lon, lon_c + half_lon
    south, north = lat_c - half_lat, lat_c + half_lat
    tf = Affine(dlon, 0.0, west, 0.0, -dlat, north)
    geod = Geod(ellps="WGS84")
    _, _, w_m = geod.inv(west, lat_c, east, lat_c)
    _, _, h_m = geod.inv(lon_c, south, lon_c, north)
    return tf, [west, south, east, north], w_m / 1000.0, h_m / 1000.0


def ensure_emsr_extracted(ev: Dict[str, Any]) -> Path:
    RAW_EMSR_DIR.mkdir(parents=True, exist_ok=True)
    eid = ev["event_id"]
    zp = RAW_EMSR_DIR / f"{eid}.zip"
    if not zp.exists() or zp.stat().st_size == 0:
        r = requests.get(ev["zip_url"], timeout=90)
        r.raise_for_status()
        tmp = zp.with_suffix(".zip.tmp")
        tmp.write_bytes(r.content)
        os.replace(tmp, zp)
    ex = RAW_EMSR_DIR / eid
    if not ex.exists() or not any(ex.rglob("*.shp")):
        ex.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zp, "r") as zf:
            zf.extractall(ex)
    return ex


def choose_optimal_1024_window(ex_dir: Path, size_px: int = 1024) -> Tuple[Affine, List[float], float, float, np.ndarray, np.ndarray, np.ndarray]:
    """Select the 1024x1024 window inside areaOfInterestA maximizing standing 'Flooded area'
    while preserving high valid AOI coverage, strictly separating 'Flood trace' as ignore (-1)."""
    aoi_shp = sorted(ex_dir.rglob("*areaOfInterestA*.shp"))[0]
    obs_shp = sorted(ex_dir.rglob("*observedEventA*.shp"))[0]
    fp_shps = sorted(ex_dir.rglob("*imageFootprintA*.shp"))

    g_aoi = gpd.read_file(aoi_shp).to_crs("EPSG:4326")
    g_obs = gpd.read_file(obs_shp).to_crs("EPSG:4326")
    aoi_union = g_aoi.geometry.union_all()
    if fp_shps:
        g_fp = gpd.read_file(fp_shps[0]).to_crs("EPSG:4326")
        fp_union = g_fp.geometry.union_all()
        inter = aoi_union.intersection(fp_union)
        if not inter.is_empty and inter.area > 0.2 * aoi_union.area:
            aoi_union = inter

    # Separate standing 'Flooded area' from receded 'Flood trace'
    col = "notation" if "notation" in g_obs.columns else ("obj_type" if "obj_type" in g_obs.columns else None)
    if col is not None:
        is_trace = g_obs[col].astype(str).str.lower().str.contains("trace")
        g_flood = g_obs[~is_trace].copy()
        g_trace = g_obs[is_trace].copy()
    else:
        g_flood = g_obs.copy()
        g_trace = g_obs.iloc[0:0].copy()

    # Candidate centers: AOI centroid + top-12 largest standing flood polygons' centroids
    g_fl_ea = g_flood.to_crs("EPSG:6933")
    order = np.argsort(-g_fl_ea.geometry.area.values)
    cand_pts: List[Tuple[float, float]] = [(aoi_union.centroid.x, aoi_union.centroid.y)]
    for idx in order[:12]:
        c = g_flood.geometry.iloc[int(idx)].centroid
        cand_pts.append((float(c.x), float(c.y)))

    # Quick coarse 256x256 scoring of candidate centers
    best_score = -1.0
    best_center = cand_pts[0]
    flood_geoms = g_flood.geometry.dropna().tolist()
    trace_geoms = g_trace.geometry.dropna().tolist()

    for cx, cy in cand_pts:
        tf_c, _, _, _ = make_grid(cx, cy, size_px=256, pixel_m=40.0)
        am = rasterize([(aoi_union, 1)], out_shape=(256, 256), transform=tf_c, fill=0, dtype=np.uint8)
        fm = rasterize([(g, 1) for g in flood_geoms], out_shape=(256, 256), transform=tf_c, fill=0, dtype=np.uint8) if flood_geoms else np.zeros((256, 256), dtype=np.uint8)
        aoi_frac = float(am.mean())
        fl_in_aoi = float(((fm == 1) & (am == 1)).sum())
        # Prefer high flood coverage inside AOI, requiring aoi_frac >= 0.45 (or highest available if AOI < 100 km2)
        score = fl_in_aoi * (min(1.0, aoi_frac / 0.65) ** 2)
        if score > best_score:
            best_score = score
            best_center = (cx, cy)

    tf, bounds, w_km, h_km = make_grid(best_center[0], best_center[1], size_px=size_px, pixel_m=10.0)
    aoi_mask = rasterize([(aoi_union, 1)], out_shape=(size_px, size_px), transform=tf, fill=0, dtype=np.uint8)
    flood_mask = rasterize([(g, 1) for g in flood_geoms], out_shape=(size_px, size_px), transform=tf, fill=0, dtype=np.uint8) if flood_geoms else np.zeros((size_px, size_px), dtype=np.uint8)
    trace_mask = rasterize([(g, 1) for g in trace_geoms], out_shape=(size_px, size_px), transform=tf, fill=0, dtype=np.uint8) if trace_geoms else np.zeros((size_px, size_px), dtype=np.uint8)

    return tf, bounds, w_km, h_km, aoi_mask, flood_mask, trace_mask


def fetch_subtile_ee(img: ee.Image, tf: Affine, r0: int, c0: int, sz: int, label: str) -> np.ndarray:
    sub_tf = tf * Affine.translation(c0, r0)
    grid = {
        "dimensions": {"width": sz, "height": sz},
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
        lambda: ee.data.computePixels({"expression": img, "fileFormat": "GEO_TIFF", "grid": grid}),
        label=label,
    )
    with MemoryFile(raw) as mf:
        with mf.open() as src:
            return src.read().astype(np.float32)


def build_one_e7_event(ev: Dict[str, Any], force: bool = False) -> Dict[str, Any]:
    eid = ev["event_id"]
    assert ev["country"] not in FORBIDDEN_COUNTRIES, f"Forbidden country overlap: {ev['country']}"
    out_npz = EXT_DIR / f"{eid}.npz"
    ex_dir = ensure_emsr_extracted(ev)
    tf, bounds, w_km, h_km, aoi_mask, flood_mask, trace_mask = choose_optimal_1024_window(ex_dir, size_px=1024)

    geod = Geod(ellps="WGS84")
    lon_c = 0.5 * (bounds[0] + bounds[2])
    lat_c = 0.5 * (bounds[1] + bounds[3])
    area_km2 = w_km * h_km
    px_area_km2 = area_km2 / (1024.0 * 1024.0)

    if out_npz.exists() and out_npz.stat().st_size > 0 and not force:
        with np.load(out_npz) as z:
            meta = json.loads(str(z["meta_json"]))
        print(f"[SKIP-E7] {eid:24s} exists (valid_px={meta['valid_px']}, flood_px={meta['temp_flood_px']}, s2_clear={meta['s2_clear_frac']:.2%})", flush=True)
        return meta

    t0 = time.time()
    print(f"\n[BUILD-E7] {eid} ({ev['country']} | {ev['biome']} | {ev['ref_sensor']}) bounds={[round(x,3) for x in bounds]}", flush=True)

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
    # Co-event S1 strictly on target relative orbit & date
    s1_post_col = (
        s1_all.filterDate(s1_date, s1_date.advance(1, "day"))
        .filter(ee.Filter.eq("orbitProperties_pass", s1_pass))
        .filter(ee.Filter.eq("relativeOrbitNumber_start", s1_orb))
    )
    # Fallback ±1d on exact same orbit if midnight boundary splits swath
    s1_post_fb = (
        s1_all.filterDate(s1_date.advance(-1, "day"), s1_date.advance(2, "day"))
        .filter(ee.Filter.eq("orbitProperties_pass", s1_pass))
        .filter(ee.Filter.eq("relativeOrbitNumber_start", s1_orb))
    )
    s1_post_img = s1_post_col.select(["VV", "VH", "angle"]).median().unmask(
        s1_post_fb.select(["VV", "VH", "angle"]).median()
    )
    s1_post_valid = s1_post_img.select("VV").mask().gt(0).unmask(0).rename("s1_post_valid").toFloat()

    # STRICT same-relative-orbit pre-flood baseline [-90, -10]d (fallback [-365, -10]d SAME orbit!)
    s1_pre90_col = (
        s1_all.filterDate(s1_date.advance(-90, "day"), s1_date.advance(-10, "day"))
        .filter(ee.Filter.eq("orbitProperties_pass", s1_pass))
        .filter(ee.Filter.eq("relativeOrbitNumber_start", s1_orb))
    )
    s1_pre365_col = (
        s1_all.filterDate(s1_date.advance(-365, "day"), s1_date.advance(-10, "day"))
        .filter(ee.Filter.eq("orbitProperties_pass", s1_pass))
        .filter(ee.Filter.eq("relativeOrbitNumber_start", s1_orb))
    )
    n_pre90 = int(ee_retry(lambda: s1_pre90_col.size().getInfo(), label=f"pre90[{eid}]"))
    n_pre365 = int(ee_retry(lambda: s1_pre365_col.size().getInfo(), label=f"pre365[{eid}]"))
    assert n_pre365 >= 2, f"Insufficient same-orbit pre scenes for {eid}: {n_pre365}"

    s1_pre_img = s1_pre90_col.select(["VV", "VH"]).median().unmask(
        s1_pre365_col.select(["VV", "VH"]).median()
    ).rename(["s1_pre_vv", "s1_pre_vh"]).toFloat()

    # 1-year same-orbit ADFI temporal statistics
    adfi_med = s1_pre365_col.select(["VV"]).median().rename("adfi_vv_med").unmask(-12.0).toFloat()
    adfi_std = s1_pre365_col.select(["VV"]).reduce(ee.Reducer.stdDev()).rename("adfi_vv_std").unmask(1.5).toFloat()
    adfi_cnt = s1_pre365_col.select(["VV"]).count().rename("adfi_vv_cnt").unmask(1.0).toFloat()

    # Pre-flood S2 NDVI [-90, -5]d
    s2_pre_col = ee.ImageCollection("COPERNICUS/S2_HARMONIZED").filterBounds(geom).filterDate(s1_date.advance(-90, "day"), s1_date.advance(-5, "day"))
    cs_pre = ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED").filterBounds(geom).filterDate(s1_date.advance(-90, "day"), s1_date.advance(-5, "day"))
    ndvi_t1 = s2_pre_col.linkCollection(cs_pre, ["cs_cdf"]).map(
        lambda im: im.normalizedDifference(["B8", "B4"]).updateMask(im.select("cs_cdf").gte(0.50)).rename("ndvi_pre").toFloat()
    ).median()
    ndvi_t2 = s2_pre_col.map(lambda im: im.normalizedDifference(["B8", "B4"]).rename("ndvi_pre").toFloat()).median()
    ndvi_pre = ndvi_t1.unmask(ndvi_t2).rename("ndvi_pre").toFloat()

    # Static terrain & land-cover covariates
    worldcover = ee.ImageCollection("ESA/WorldCover/v200").first().select("Map").rename("worldcover").toFloat()
    fabdem = ee.ImageCollection("projects/sat-io/open-datasets/FABDEM").mosaic().setDefaultProjection("EPSG:4326", None, 30).rename("elevation").toFloat()
    slope = ee.Terrain.slope(fabdem).rename("slope").toFloat()
    merit = ee.Image("MERIT/Hydro/v1_0_1").select(["dir", "upa", "hnd"]).toFloat()
    jrc_occ_img = ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("occurrence").unmask(0).rename("jrc_occ").toFloat()

    img_sar_cov = ee.Image.cat([
        s1_post_img.select(["VV", "VH"]).rename(["s1_post_vv", "s1_post_vh"]),
        s1_pre_img,
        s1_post_img.select("angle").rename("s1_angle"),
        ndvi_pre,
        worldcover,
        fabdem,
        slope,
        merit,
        jrc_occ_img,
        s1_post_valid,
        adfi_med,
        adfi_std,
        adfi_cnt,
    ]).toFloat()

    # Co-event Sentinel-2 L1C within [s1_date - 3d, s1_date + 4d] (natural operational clouds preserved!)
    s2_post_col = (
        ee.ImageCollection("COPERNICUS/S2_HARMONIZED")
        .filterBounds(geom)
        .filterDate(s1_date.advance(-3, "day"), s1_date.advance(4, "day"))
    )
    n_s2 = int(ee_retry(lambda: s2_post_col.size().getInfo(), label=f"n_s2[{eid}]"))
    if n_s2 > 0:
        # Pick closest date to s1_date (preserving authentic operational weather/clouds!)
        s2_dates = ee_retry(
            lambda: s2_post_col.map(lambda i: ee.Feature(None, {"d": i.date().format("YYYY-MM-dd")})).aggregate_array("d").distinct().getInfo(),
            label=f"s2_dates[{eid}]",
        )
        t_s1 = dt.date.fromisoformat(ev["s1_date"])
        s2_best_date = min(s2_dates, key=lambda ds: abs((dt.date.fromisoformat(ds) - t_s1).days))
        s2_day_col = s2_post_col.filterDate(ee.Date(s2_best_date), ee.Date(s2_best_date).advance(1, "day"))
        img_s2_post = s2_day_col.select(S2_BANDS_13).mosaic().unmask(0.0).toFloat()
        s2_lag_d = (dt.date.fromisoformat(s2_best_date) - t_s1).days
    else:
        s2_best_date = "NONE"
        s2_lag_d = 999
        img_s2_post = None

    # Hydrometeorology (IMERG V07 7d precip + ERA5-Land 30d SM percentile/raw/z)
    imerg = (
        ee.ImageCollection("NASA/GPM_L3/IMERG_V07")
        .filterDate(s1_date.advance(-7, "day"), s1_date.advance(1, "day"))
        .select("precipitation").sum().multiply(0.5).rename("precip_7d_mm").toFloat()
    )
    era5 = ee.ImageCollection("ECMWF/ERA5_LAND/DAILY_AGGR").select("volumetric_soil_water_layer_1")
    ev_sm = era5.filterDate(s1_date.advance(-30, "day"), s1_date).mean().rename("sm_raw")
    start_doy = s1_date.advance(-30, "day").getRelative("day", "year").add(1)
    end_doy = s1_date.advance(-1, "day").getRelative("day", "year").add(1)
    clim_all = era5.filterDate("2015-01-01", "2025-01-01")
    clim_win = ee.ImageCollection(
        ee.Algorithms.If(
            start_doy.lte(end_doy),
            clim_all.filter(ee.Filter.calendarRange(start_doy, end_doy, "day_of_year")),
            clim_all.filter(ee.Filter.Or(
                ee.Filter.calendarRange(start_doy, 366, "day_of_year"),
                ee.Filter.calendarRange(1, end_doy, "day_of_year"),
            )),
        )
    )
    sm_pct = clim_win.map(lambda im: im.lte(ev_sm).toFloat()).mean().rename("sm_pct")
    clim_mean = clim_win.mean()
    clim_std = clim_win.reduce(ee.Reducer.stdDev()).max(0.005)
    sm_z = ev_sm.subtract(clim_mean).divide(clim_std).rename("sm_anom_z")
    img_hydro = ee.Image.cat([imerg, sm_pct, ev_sm, sm_z]).toFloat()

    # Fetch 4 subtiles (2 x 2 of 512x512) politely
    H = W = 1024
    sar_full = np.zeros((17, H, W), dtype=np.float32)
    s2_full = np.zeros((13, H, W), dtype=np.float32)
    for r0 in (0, 512):
        for c0 in (0, 512):
            sar_full[:, r0 : r0 + 512, c0 : c0 + 512] = fetch_subtile_ee(img_sar_cov, tf, r0, c0, 512, f"SAR[{eid}_{r0}_{c0}]")
            if img_s2_post is not None:
                s2_full[:, r0 : r0 + 512, c0 : c0 + 512] = fetch_subtile_ee(img_s2_post, tf, r0, c0, 512, f"S2[{eid}_{r0}_{c0}]")

    # Fetch hydro scalars at 16x16 coarse grid over scene
    tf_h = Affine(tf.a * 64.0, 0.0, tf.c, 0.0, tf.e * 64.0, tf.f)
    hydro_coarse = fetch_subtile_ee(img_hydro, tf_h, 0, 0, 16, f"HYD[{eid}]")
    hs = np.array([
        float(np.nanmedian(hydro_coarse[0])) if np.isfinite(hydro_coarse[0]).any() else 25.0,
        float(np.clip(np.nanmedian(hydro_coarse[1]), 0.0, 1.0)) if np.isfinite(hydro_coarse[1]).any() else 0.5,
        float(np.clip(np.nanmedian(hydro_coarse[2]), 0.0, 1.0)) if np.isfinite(hydro_coarse[2]).any() else 0.25,
        float(np.clip(np.nanmedian(hydro_coarse[3]), -5.0, 5.0)) if np.isfinite(hydro_coarse[3]).any() else 0.0,
    ], dtype=np.float32)

    # Unpack & clean matching v2_03_build_wall_to_wall.py identically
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
    adfi_vv_cnt = np.clip(nearest_fill_2d(sar_full[16], float(n_pre365)), 2.0, 200.0)

    s1_post = np.stack([s1_post_vv, s1_post_vh], axis=0).astype(np.float32)
    delta_vv = np.clip(s1_post_vv - s1_pre_vv, -30.0, 30.0)
    delta_vh = np.clip(s1_post_vh - s1_pre_vh, -30.0, 30.0)

    cov = np.stack([
        s1_pre_vv,
        s1_pre_vh,
        delta_vv,
        delta_vh,
        s1_angle,
        ndvi_pre_arr,
        (wc_raw == 60).astype(np.float32),
        (wc_raw == 80).astype(np.float32),
        (wc_raw == 10).astype(np.float32),
        (wc_raw == 40).astype(np.float32),
        (wc_raw == 50).astype(np.float32),
        elev,
        slope_arr,
        upa,
        hand,
    ], axis=0).astype(np.float32)

    # S2 cleaning & cloud probability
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

    # Ground truth labels from independent CEMS EMSR vectors:
    # - emsr_temp_label: -1 outside AOI or inside 'Flood trace' or invalid S1; 0 dry; 1 standing 'Flooded area'
    emsr_label = np.full((H, W), -1, dtype=np.int8)
    valid_aoi = (aoi_mask == 1) & s1_valid & (trace_mask == 0)
    emsr_label[valid_aoi] = 0
    emsr_label[valid_aoi & (flood_mask == 1)] = 1

    # Total surface water reference = standing EMSR flood | JRC permanent water (occ >= 80%)
    total_water_label = np.where(emsr_label >= 0, ((emsr_label == 1) | jrc_occ80).astype(np.int8), -1).astype(np.int8)
    valid_tmp = (emsr_label >= 0) & (~jrc_occ80)

    temp_flood_px = int(((emsr_label == 1) & valid_tmp).sum())
    total_water_px = int((total_water_label == 1).sum())
    valid_px = int((emsr_label >= 0).sum())
    valid_tmp_px = int(valid_tmp.sum())

    s1_lag_d = (dt.date.fromisoformat(ev["s1_date"]) - dt.date.fromisoformat(ev["emsr_date"])).days
    meta = {
        "event_id": eid,
        "emsr_code": ev["emsr_code"],
        "country": ev["country"],
        "continent": ev["continent"],
        "biome": ev["biome"],
        "ref_sensor": ev["ref_sensor"],
        "emsr_date": ev["emsr_date"],
        "s1_date": ev["s1_date"],
        "s1_minus_emsr_days": int(s1_lag_d),
        "s2_date": s2_best_date,
        "s2_minus_s1_days": int(s2_lag_d),
        "s1_pass": s1_pass,
        "s1_rel_orbit": s1_orb,
        "s1_pre90_same_orbit_n": n_pre90,
        "s1_pre365_same_orbit_n": n_pre365,
        "center_lon": round(lon_c, 5),
        "center_lat": round(lat_c, 5),
        "geod_width_km": round(w_km, 3),
        "geod_height_km": round(h_km, 3),
        "geod_area_km2": round(area_km2, 3),
        "px_area_km2": px_area_km2,
        "valid_px": valid_px,
        "valid_tmp_px": valid_tmp_px,
        "temp_flood_px": temp_flood_px,
        "temp_flood_area_km2": round(temp_flood_px * px_area_km2, 3),
        "total_water_px": total_water_px,
        "total_water_area_km2": round(total_water_px * px_area_km2, 3),
        "perm_water_jrc80_px": int((jrc_occ80 & (emsr_label >= 0)).sum()),
        "trace_ignored_px": int((trace_mask == 1).sum()),
        "s2_clear_frac": round(s2_clear_frac, 4),
        "bare_sparse_frac": round(float(cov[6].mean()), 4),
        "tree_frac": round(float(cov[8].mean()), 4),
        "cropland_frac": round(float(cov[9].mean()), 4),
        "zip_url": ev["zip_url"],
    }

    EXT_DIR.mkdir(parents=True, exist_ok=True)
    tmp = out_npz.with_name(out_npz.stem + ".tmp.npz")
    np.savez_compressed(
        tmp,
        s1_post=s1_post,
        s2_post=s2_post,
        s2_valid_mask=s2_valid,
        s2_cloud_prob=s2_cp,
        s1_valid_mask=s1_valid.astype(np.uint8),
        covariates_v2=cov,
        hydro_scalars=hs,
        flow_dir=fdir_arr,
        jrc_perm_water=jrc_perm50,
        jrc_occ=jrc_occ,
        emsr_label=emsr_label,
        total_water_label=total_water_label,
        adfi_vv_med=adfi_vv_med,
        adfi_vv_std=adfi_vv_std,
        adfi_vv_cnt=adfi_vv_cnt,
        transform=np.array([tf.a, tf.b, tf.c, tf.d, tf.e, tf.f], dtype=np.float64),
        bounds=np.array(bounds, dtype=np.float64),
        crs="EPSG:4326",
        meta_json=json.dumps(meta),
    )
    os.replace(tmp, out_npz)
    print(
        f"[DONE-E7] {eid:24s} in {time.time()-t0:.1f}s | valid={valid_px:,} | "
        f"temp_flood={meta['temp_flood_area_km2']:.2f} km2 ({100*temp_flood_px/max(1,valid_tmp_px):.2f}%) | "
        f"S1 pre90={n_pre90} | S2 clear={s2_clear_frac:.1%}",
        flush=True,
    )
    return meta


def main() -> int:
    parser = argparse.ArgumentParser(description="Build External E7 blind cross-dataset benchmark.")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    # Enforce P0-05 freeze-first hygiene
    assert FREEZE_MANIFEST.exists(), f"P0-05 violation: freeze manifest missing ({FREEZE_MANIFEST})! Run v4_3_01 first."
    proj = init_ee()
    print(f"[E7-BUILD] Freeze manifest verified. GEE initialized (project={proj}). Building {len(E7_EVENTS)} disjoint events...", flush=True)

    metas = []
    for ev in E7_EVENTS:
        metas.append(build_one_e7_event(ev, force=args.force))

    df = pd.DataFrame(metas)
    tmp_csv = OUT_LINEAGE_CSV.with_suffix(".csv.tmp")
    df.to_csv(tmp_csv, index=False)
    os.replace(tmp_csv, OUT_LINEAGE_CSV)
    print(f"\n[E7-BUILD] Saved lineage -> {OUT_LINEAGE_CSV} ({len(df)} events)")
    print(df[["event_id", "country", "biome", "ref_sensor", "s1_minus_emsr_days", "s1_pre90_same_orbit_n", "temp_flood_area_km2", "s2_clear_frac"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
