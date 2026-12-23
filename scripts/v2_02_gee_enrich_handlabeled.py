#!/usr/bin/env python3
"""Stage V2-1: Enrich all 446 Sen1Floods11 HandLabeled chips with physically scale-matched
10 m - 90 m spatial covariates and basin/event-level hydrometeorology scalars via GEE.

Strictly uses `/home/hong1233718/miniconda3/envs/rse_flood/bin/python`.
Never alters read-only `data/raw/` or frozen v1 `data/processed/`.

Outputs in `/mnt/e/rse_hydro_flood_mapping/data/processed_v2/`:
  - `{chip_id}.npz` (446 aligned v2 multimodal+physics tensor bundles, zero NaNs)
  - `hydro_event_cache/{event}_hydro.tif` (11 cached event-level IMERG V07 + ERA5-Land grids)
  - `chip_catalog_v2.csv` (complete per-chip metadata, OOD split, spatial stats, & scalars)
  - `ood_splits_v2.json` (strict event-level OOD geographic split definition)

Spatial Covariate Tensor `covariates_v2` (15, 512, 512) float32:
   0: s1_pre_vv        (10 m S1_GRD dry-baseline VV median dB, [s1_date-90d, s1_date-10d])
   1: s1_pre_vh        (10 m S1_GRD dry-baseline VH median dB, [s1_date-90d, s1_date-10d])
   2: delta_vv         (10 m explicit change: s1_post_vv - s1_pre_vv, dB)
   3: delta_vh         (10 m explicit change: s1_post_vh - s1_pre_vh, dB)
   4: s1_angle         (10 m S1_GRD radar incidence angle, deg)
   5: ndvi_pre         (10 m cloud-free S2 median NDVI, [s1_date-90d, s1_date-5d])
   6: wc_bare_sparse   (10 m ESA WorldCover v200 class 60)
   7: wc_perm_water    (10 m ESA WorldCover v200 class 80)
   8: wc_tree          (10 m ESA WorldCover v200 classes 10, 95)
   9: wc_cropland      (10 m ESA WorldCover v200 class 40)
  10: wc_builtup       (10 m ESA WorldCover v200 class 50)
  11: elevation_m      (30 m FABDEM bare-earth elevation, retained from v1)
  12: slope_deg        (30 m FABDEM slope, retained from v1)
  13: upa_km2          (90 m MERIT Hydro upstream area, retained from v1)
  14: hand_m           (90 m MERIT Hydro HAND, retained from v1)

Hydrometeorology Gating Scalars `hydro_scalars` (4,) float32 (NO fake 10 m bilinear ramps):
   0: precip_7d_mm     (NASA/GPM_L3/IMERG_V07 7-day cumulative storm precipitation, mm)
   1: sm_pct_scalar    (ERA5-Land 30-day antecedent SM percentile vs 2015-2024 climatology)
   2: sm_raw_scalar    (ERA5-Land 30-day antecedent volumetric soil water, m^3/m^3)
   3: sm_anom_z        (ERA5-Land 30-day antecedent SM standardized anomaly z-score)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import json
import os
import random
import shutil
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import ee
import numpy as np
import pandas as pd
import rasterio
from rasterio.io import MemoryFile
from rasterio.transform import Affine
from scipy.ndimage import distance_transform_edt
from tqdm import tqdm

WORKSPACE_ROOT = Path("/mnt/e/rse_hydro_flood_mapping")
RAW_V1_DIR = WORKSPACE_ROOT / "data" / "raw"
PROC_V1_DIR = WORKSPACE_ROOT / "data" / "processed"
PROC_V2_DIR = WORKSPACE_ROOT / "data" / "processed_v2"
HYDRO_CACHE_DIR = PROC_V2_DIR / "hydro_event_cache"
FAST_CACHE_V2_DIR = Path(os.environ.get("FAST_CACHE_DIR", "/tmp/rse_flood_fastcache")) / "processed_v2"

OOD_SPLIT_MAP: dict[str, str] = {
    "USA": "train",
    "India": "train",
    "Paraguay": "train",
    "Ghana": "train",
    "Nigeria": "train",
    "Pakistan": "val",
    "Mekong": "val",
    "Bolivia": "test",
    "Somalia": "test",
    "Spain": "test",
    "Sri-Lanka": "test",
}

EVENT_TO_META_LOCATION: dict[str, str] = {
    "Mekong": "Cambodia",
}

SPATIAL_COVARIATE_NAMES: list[str] = [
    "s1_pre_vv",
    "s1_pre_vh",
    "delta_vv",
    "delta_vh",
    "s1_angle",
    "ndvi_pre",
    "wc_bare_sparse",
    "wc_perm_water",
    "wc_tree",
    "wc_cropland",
    "wc_builtup",
    "elevation_m",
    "slope_deg",
    "upa_km2",
    "hand_m",
]

HYDRO_SCALAR_NAMES: list[str] = [
    "precip_7d_mm",
    "sm_pct_scalar",
    "sm_raw_scalar",
    "sm_anom_z",
]

VALID_WORLDCOVER_CLASSES = np.array([10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100], dtype=np.uint8)


def init_ee(project: str | None = None) -> str | None:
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


def ee_call_with_retry(fn, max_retries: int = 8, base_delay: float = 1.5, label: str = "GEE"):
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return fn()
        except Exception as exc:
            last_exc = exc
            if attempt < max_retries - 1:
                sleep_s = min(60.0, base_delay * (2**attempt) + random.uniform(0.25, 1.5))
                time.sleep(sleep_s)
    raise RuntimeError(f"{label} failed after {max_retries} retries: {last_exc}")


def load_event_metadata(raw_dir: Path) -> dict[str, dict[str, Any]]:
    meta_path = raw_dir / "Sen1Floods11_Metadata.geojson"
    geo = json.loads(meta_path.read_text(encoding="utf-8"))
    by_loc: dict[str, dict[str, Any]] = {}
    for feat in geo["features"]:
        props = feat["properties"]
        by_loc[props["location"]] = {
            "location": props["location"],
            "iso_cc": props.get("ISO_CC", ""),
            "s1_date": props["s1_date"].replace("/", "-"),
            "s2_date": props.get("s2_date", props["s1_date"]).replace("/", "-"),
            "orbit": str(props["orbit"]),
            "rel_orbit_num": int(round(float(props["rel_orbit_num"]))),
            "vh_thresh": float(props.get("VH_thresh", -21.0)),
        }

    event_meta: dict[str, dict[str, Any]] = {}
    for ev, sp in OOD_SPLIT_MAP.items():
        loc = EVENT_TO_META_LOCATION.get(ev, ev)
        entry = dict(by_loc[loc])
        entry["event"] = ev
        entry["split"] = sp
        event_meta[ev] = entry
    return event_meta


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


def build_event_hydro_image(s1_date_str: str) -> ee.Image:
    """Build 4-band coarse event hydrometeorology image:
      1. precip_7d_mm: NASA/GPM_L3/IMERG_V07 7-day cumulative precipitation [s1_date-7d, s1_date+1d)
      2. sm_pct:       ERA5-Land 30-day antecedent SM percentile vs 2015-2024 climatology
      3. sm_raw:       ERA5-Land 30-day antecedent volumetric soil water (m^3/m^3)
      4. sm_anom_z:    ERA5-Land 30-day antecedent standardized anomaly (z-score)
    """
    s1_date = ee.Date(s1_date_str)

    # IMERG V07 half-hourly precipitation is in mm/hr -> each granule = precipitation * 0.5 mm
    imerg = (
        ee.ImageCollection("NASA/GPM_L3/IMERG_V07")
        .filterDate(s1_date.advance(-7, "day"), s1_date.advance(1, "day"))
        .select("precipitation")
    )
    precip_7d = imerg.sum().multiply(0.5).rename("precip_7d_mm").toFloat()

    era5 = ee.ImageCollection("ECMWF/ERA5_LAND/DAILY_AGGR").select("volumetric_soil_water_layer_1")
    ev_sm = era5.filterDate(s1_date.advance(-30, "day"), s1_date).mean().rename("sm_raw")

    start_doy = s1_date.advance(-30, "day").getRelative("day", "year").add(1)
    end_doy = s1_date.advance(-1, "day").getRelative("day", "year").add(1)

    clim_all = era5.filterDate("2015-01-01", "2025-01-01")
    clim_win = ee.ImageCollection(
        ee.Algorithms.If(
            start_doy.lte(end_doy),
            clim_all.filter(ee.Filter.calendarRange(start_doy, end_doy, "day_of_year")),
            clim_all.filter(
                ee.Filter.Or(
                    ee.Filter.calendarRange(start_doy, 366, "day_of_year"),
                    ee.Filter.calendarRange(1, end_doy, "day_of_year"),
                )
            ),
        )
    )
    sm_pct = clim_win.map(lambda img: img.lte(ev_sm).toFloat()).mean().rename("sm_pct")
    clim_mean = clim_win.mean()
    clim_std = clim_win.reduce(ee.Reducer.stdDev()).max(0.005)
    sm_anom_z = ev_sm.subtract(clim_mean).divide(clim_std).rename("sm_anom_z")

    return ee.Image.cat([precip_7d, sm_pct, ev_sm, sm_anom_z]).toFloat()


def fetch_event_hydro_cache(
    event: str,
    s1_date_str: str,
    bounds: tuple[float, float, float, float],
    cache_dir: Path,
    force: bool = False,
) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_path = cache_dir / f"{event}_hydro.tif"
    if out_path.exists() and out_path.stat().st_size > 0 and not force:
        return out_path

    pad = 0.6
    lon0 = max(-180.0, bounds[0] - pad)
    lat0 = max(-90.0, bounds[1] - pad)
    lon1 = min(180.0, bounds[2] + pad)
    lat1 = min(90.0, bounds[3] + pad)

    res = 0.05
    width = max(16, int(np.ceil((lon1 - lon0) / res)))
    height = max(16, int(np.ceil((lat1 - lat0) / res)))
    scale_x = (lon1 - lon0) / width
    scale_y = (lat1 - lat0) / height

    img = build_event_hydro_image(s1_date_str)
    grid = {
        "dimensions": {"width": width, "height": height},
        "affineTransform": {
            "scaleX": scale_x,
            "shearX": 0.0,
            "translateX": lon0,
            "shearY": 0.0,
            "scaleY": -scale_y,
            "translateY": lat1,
        },
        "crsCode": "EPSG:4326",
    }

    raw_bytes = ee_call_with_retry(
        lambda: ee.data.computePixels(
            {"expression": img, "fileFormat": "GEO_TIFF", "grid": grid}
        ),
        label=f"HydroCache[{event}]",
    )

    with MemoryFile(raw_bytes) as mf:
        with mf.open() as src:
            precip = src.read(1).astype(np.float32)
            sm_pct = src.read(2).astype(np.float32)
            sm_raw = src.read(3).astype(np.float32)
            sm_z = src.read(4).astype(np.float32)
            profile = src.profile.copy()

    precip = np.clip(nearest_fill_2d(np.where(precip >= 0.0, precip, np.nan), fallback=0.0), 0.0, 3000.0)
    sm_raw = np.where((sm_raw > 0.0) & (sm_raw <= 1.0), sm_raw, np.nan)
    sm_pct = np.where(np.isfinite(sm_raw) & (sm_pct >= 0.0) & (sm_pct <= 1.0), sm_pct, np.nan)
    sm_z = np.where(np.isfinite(sm_raw) & np.isfinite(sm_z), sm_z, np.nan)

    sm_pct = np.clip(nearest_fill_2d(sm_pct, fallback=0.5), 0.0, 1.0)
    sm_raw = np.clip(nearest_fill_2d(sm_raw, fallback=0.25), 0.0, 1.0)
    sm_z = np.clip(nearest_fill_2d(sm_z, fallback=0.0), -6.0, 6.0)

    profile.update(dtype="float32", count=4, compress="deflate", nodata=None)
    tmp_path = out_path.with_suffix(".tif.part")
    with rasterio.open(tmp_path, "w", **profile) as dst:
        dst.write(precip, 1)
        dst.write(sm_pct, 2)
        dst.write(sm_raw, 3)
        dst.write(sm_z, 4)
    os.replace(tmp_path, out_path)
    return out_path


def sample_hydro_scalars_for_bbox(
    hydro_tif: Path,
    bounds: tuple[float, float, float, float],
) -> np.ndarray:
    """Extract clean basin/chip-level hydrometeorology scalars (no 10 m bilinear ramp)."""
    lon_min, lat_min, lon_max, lat_max = bounds
    with rasterio.open(hydro_tif) as src:
        window = rasterio.windows.from_bounds(lon_min, lat_min, lon_max, lat_max, transform=src.transform)
        r0 = max(0, int(np.floor(window.row_off)))
        r1 = min(src.height, max(r0 + 1, int(np.ceil(window.row_off + window.height))))
        c0 = max(0, int(np.floor(window.col_off)))
        c1 = min(src.width, max(c0 + 1, int(np.ceil(window.col_off + window.width))))
        sub = src.read(window=rasterio.windows.Window(c0, r0, c1 - c0, r1 - r0))
        vals = np.array([float(np.nanmean(sub[i])) for i in range(4)], dtype=np.float32)
    return vals


def build_chip_v2_10m_image(
    s1_date_str: str,
    orbit: str,
    rel_orbit_num: int,
    bounds: tuple[float, float, float, float],
) -> ee.Image:
    """Build 7-band native-10m GEE image for a single chip (strictly filterBounds-scoped):
      0: s1_pre_vv         (S1_GRD median over [s1_date-90d, s1_date-10d], orbit-matched)
      1: s1_pre_vh         (S1_GRD median over [s1_date-90d, s1_date-10d], orbit-matched)
      2: s1_angle          (S1_GRD post-flood incidence angle in deg)
      3: ndvi_pre          (S2_HARMONIZED + CloudScore+ median NDVI over [s1_date-90d, s1_date-5d])
      4: worldcover        (ESA/WorldCover/v200 discrete class map)
      5: s1_pre_tier1      (1 if exact rel-orbit [-90,-10]d matched, else 0)
      6: ndvi_pre_tier1    (1 if [-90,-5]d cs_cdf>=0.50 matched, else 0)
    """
    s1_date = ee.Date(s1_date_str)
    geom = ee.Geometry.Rectangle(list(bounds)).buffer(500)

    # --- 1. Bi-temporal Pre-flood Dry-Baseline Sentinel-1 (VV, VH) ---
    s1_iw = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterBounds(geom)
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
    )
    s1_pass = s1_iw.filter(ee.Filter.eq("orbitProperties_pass", orbit))

    s1_pre_t1 = (
        s1_pass.filter(ee.Filter.eq("relativeOrbitNumber_start", rel_orbit_num))
        .filterDate(s1_date.advance(-90, "day"), s1_date.advance(-10, "day"))
        .select(["VV", "VH"])
        .median()
    )
    s1_pre_t2 = (
        s1_pass.filterDate(s1_date.advance(-120, "day"), s1_date.advance(-10, "day"))
        .select(["VV", "VH"])
        .median()
    )
    s1_pre_t3 = (
        s1_iw.filterDate(s1_date.advance(-180, "day"), s1_date.advance(-10, "day"))
        .select(["VV", "VH"])
        .median()
    )

    s1_pre_tier1 = s1_pre_t1.select("VV").mask().gt(0).unmask(0).rename("s1_pre_tier1").toFloat()
    s1_pre = (
        s1_pre_t1.unmask(s1_pre_t2)
        .unmask(s1_pre_t3)
        .rename(["s1_pre_vv", "s1_pre_vh"])
        .toFloat()
    )

    # --- 2. Radar Incidence Angle matched to post-flood event ---
    s1_ang_base = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterBounds(geom)
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.eq("orbitProperties_pass", orbit))
    )
    ang_t1 = (
        s1_ang_base.filter(ee.Filter.eq("relativeOrbitNumber_start", rel_orbit_num))
        .filterDate(s1_date.advance(-2, "day"), s1_date.advance(3, "day"))
        .select("angle")
        .mean()
    )
    ang_t2 = (
        s1_ang_base.filterDate(s1_date.advance(-90, "day"), s1_date.advance(30, "day"))
        .select("angle")
        .mean()
    )
    s1_angle = ang_t1.unmask(ang_t2).rename("s1_angle").toFloat()

    # --- 3. Pre-flood Cloud-Free Sentinel-2 10 m Median NDVI ---
    s2_90 = (
        ee.ImageCollection("COPERNICUS/S2_HARMONIZED")
        .filterBounds(geom)
        .filterDate(s1_date.advance(-90, "day"), s1_date.advance(-5, "day"))
    )
    cs_plus = (
        ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED")
        .filterBounds(geom)
        .filterDate(s1_date.advance(-90, "day"), s1_date.advance(-5, "day"))
    )
    s2_linked = s2_90.linkCollection(cs_plus, ["cs_cdf"])

    ndvi_t1 = (
        s2_linked.map(
            lambda img: img.normalizedDifference(["B8", "B4"])
            .updateMask(img.select("cs_cdf").gte(0.50))
            .rename("ndvi_pre")
            .toFloat()
        ).median()
    )
    ndvi_t2 = (
        s2_linked.map(
            lambda img: img.normalizedDifference(["B8", "B4"])
            .updateMask(img.select("cs_cdf").gte(0.25))
            .rename("ndvi_pre")
            .toFloat()
        ).median()
    )
    ndvi_t3 = (
        ee.ImageCollection("COPERNICUS/S2_HARMONIZED")
        .filterBounds(geom)
        .filterDate(s1_date.advance(-180, "day"), s1_date.advance(-5, "day"))
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 70))
        .map(lambda img: img.normalizedDifference(["B8", "B4"]).rename("ndvi_pre").toFloat())
        .median()
    )

    ndvi_tier1 = ndvi_t1.mask().gt(0).unmask(0).rename("ndvi_pre_tier1").toFloat()
    ndvi_pre = ndvi_t1.unmask(ndvi_t2).unmask(ndvi_t3).rename("ndvi_pre").toFloat()

    # --- 4. ESA WorldCover v200 (10 m) ---
    worldcover = (
        ee.ImageCollection("ESA/WorldCover/v200")
        .first()
        .select("Map")
        .rename("worldcover")
        .toFloat()
    )

    return ee.Image.cat(
        [s1_pre, s1_angle, ndvi_pre, worldcover, s1_pre_tier1, ndvi_tier1]
    ).toFloat()


def process_one_chip(
    chip_id: str,
    event_meta: dict[str, Any],
    proc_v1_dir: Path,
    proc_v2_dir: Path,
    hydro_tif_path: Path,
    force: bool = False,
) -> dict[str, Any]:
    out_npz = proc_v2_dir / f"{chip_id}.npz"
    v1_npz = proc_v1_dir / f"{chip_id}.npz"

    if out_npz.exists() and out_npz.stat().st_size > 0 and not force:
        with np.load(out_npz) as z:
            cov = z["covariates_v2"]
            hs = z["hydro_scalars"]
            lbl = z["label"]
            bounds = z["bounds"]
            valid_px = int((lbl >= 0).sum())
            water_px = int((lbl == 1).sum())
            return _build_catalog_row(
                chip_id=chip_id,
                event_meta=event_meta,
                bounds=bounds,
                valid_px=valid_px,
                water_px=water_px,
                cov=cov,
                hydro_scalars=hs,
                s1_pre_tier1_frac=float(z["s1_pre_tier1_frac"]),
                ndvi_pre_tier1_frac=float(z["ndvi_pre_tier1_frac"]),
                status="skipped",
                out_npz=out_npz,
            )

    # Load verified v1 chip bundle (retaining S1, S2, label, JRC, FABDEM, MERIT Hydro)
    with np.load(v1_npz) as z1:
        s1_post = z1["s1"].astype(np.float32)              # (2, 512, 512)
        s2_post = z1["s2"].astype(np.float32)              # (13, 512, 512)
        cov_v1 = z1["covariates"].astype(np.float32)       # (7, 512, 512)
        flow_dir = z1["flow_dir"].astype(np.uint8)         # (512, 512)
        label = z1["label"].astype(np.int8)                # (512, 512)
        jrc_perm_water = z1["jrc_perm_water"].astype(np.uint8)
        s1_valid_mask = z1["s1_valid_mask"].astype(np.uint8)
        s2_valid_mask = z1["s2_valid_mask"].astype(np.uint8)
        s2_cloud_prob = z1["s2_cloud_prob"].astype(np.float32)
        ref_crs = str(z1["crs"])
        t_arr = z1["transform"].astype(np.float64)
        bounds = z1["bounds"].astype(np.float64)

    H, W = label.shape
    elev_m = cov_v1[0]
    slope_deg = cov_v1[1]
    upa_km2 = cov_v1[2]
    hand_m = cov_v1[3]

    # Request native 10 m GEE layers on the EXACT chip 512x512 affine grid
    grid = {
        "dimensions": {"width": int(W), "height": int(H)},
        "affineTransform": {
            "scaleX": float(t_arr[0]),
            "shearX": float(t_arr[1]),
            "translateX": float(t_arr[2]),
            "shearY": float(t_arr[3]),
            "scaleY": float(t_arr[4]),
            "translateY": float(t_arr[5]),
        },
        "crsCode": ref_crs,
    }

    gee_img = build_chip_v2_10m_image(
        event_meta["s1_date"],
        event_meta["orbit"],
        event_meta["rel_orbit_num"],
        (float(bounds[0]), float(bounds[1]), float(bounds[2]), float(bounds[3])),
    )
    raw_bytes = ee_call_with_retry(
        lambda: ee.data.computePixels(
            {"expression": gee_img, "fileFormat": "GEO_TIFF", "grid": grid}
        ),
        label=f"GEEv2[{chip_id}]",
    )

    with MemoryFile(raw_bytes) as mf:
        with mf.open() as src:
            arr = src.read().astype(np.float32)  # (7, 512, 512)

    if arr.shape != (7, H, W):
        raise ValueError(f"Unexpected GEE v2 tensor shape {arr.shape} for {chip_id}")

    # Sanitize bi-temporal SAR pre-flood bands
    pre_vv_raw = np.where((arr[0] >= -50.0) & (arr[0] <= 15.0) & (arr[0] != 0.0), arr[0], np.nan)
    pre_vh_raw = np.where((arr[1] >= -50.0) & (arr[1] <= 15.0) & (arr[1] != 0.0), arr[1], np.nan)
    s1_pre_vv = np.clip(nearest_fill_2d(pre_vv_raw, fallback=float(np.nanmedian(s1_post[0]))), -50.0, 10.0).astype(np.float32)
    s1_pre_vh = np.clip(nearest_fill_2d(pre_vh_raw, fallback=float(np.nanmedian(s1_post[1]))), -50.0, 10.0).astype(np.float32)

    # Explicit backscatter change (zeroed where post-flood S1 is invalid)
    delta_vv = np.where(s1_valid_mask > 0, np.clip(s1_post[0] - s1_pre_vv, -40.0, 40.0), 0.0).astype(np.float32)
    delta_vh = np.where(s1_valid_mask > 0, np.clip(s1_post[1] - s1_pre_vh, -40.0, 40.0), 0.0).astype(np.float32)

    # Radar incidence angle
    ang_raw = np.where((arr[2] >= 15.0) & (arr[2] <= 55.0), arr[2], np.nan)
    s1_angle = np.clip(nearest_fill_2d(ang_raw, fallback=37.5), 15.0, 55.0).astype(np.float32)

    # Pre-flood 10 m S2 NDVI
    ndvi_raw = np.where((arr[3] >= -1.0) & (arr[3] <= 1.0), arr[3], np.nan)
    # Fallback to post-flood S2 NDVI if a pixel somehow remained completely masked across 180d
    s2_post_ndvi = (s2_post[7] - s2_post[3]) / (s2_post[7] + s2_post[3] + 1e-6)
    ndvi_raw = np.where(np.isfinite(ndvi_raw), ndvi_raw, np.clip(s2_post_ndvi, -1.0, 1.0))
    ndvi_pre = np.clip(nearest_fill_2d(ndvi_raw, fallback=0.2), -1.0, 1.0).astype(np.float32)

    # ESA WorldCover v200 (10 m discrete classes + 5 explicit binary prior masks)
    wc_int = np.where(np.isfinite(arr[4]), np.rint(arr[4]), 0).astype(np.int32)
    worldcover = np.where(np.isin(wc_int, VALID_WORLDCOVER_CLASSES), wc_int, 0).astype(np.uint8)
    wc_bare_sparse = (worldcover == 60).astype(np.float32)
    wc_perm_water = (worldcover == 80).astype(np.float32)
    wc_tree = ((worldcover == 10) | (worldcover == 95)).astype(np.float32)
    wc_cropland = (worldcover == 40).astype(np.float32)
    wc_builtup = (worldcover == 50).astype(np.float32)

    s1_pre_tier1_frac = float(np.nanmean(np.where(np.isfinite(arr[5]), arr[5], 0.0)))
    ndvi_pre_tier1_frac = float(np.nanmean(np.where(np.isfinite(arr[6]), arr[6], 0.0)))

    # Basin/chip-level hydrometeorology scalars (IMERG V07 7d precip + ERA5-Land SM anomaly)
    hydro_scalars = sample_hydro_scalars_for_bbox(
        hydro_tif_path,
        (float(bounds[0]), float(bounds[1]), float(bounds[2]), float(bounds[3])),
    )

    covariates_v2 = np.stack(
        [
            s1_pre_vv,
            s1_pre_vh,
            delta_vv,
            delta_vh,
            s1_angle,
            ndvi_pre,
            wc_bare_sparse,
            wc_perm_water,
            wc_tree,
            wc_cropland,
            wc_builtup,
            elev_m,
            slope_deg,
            upa_km2,
            hand_m,
        ],
        axis=0,
    ).astype(np.float32)

    # Hard zero-NaN / finite-value assertion
    for name, a in [
        ("s1", s1_post),
        ("s2", s2_post),
        ("covariates_v2", covariates_v2),
        ("hydro_scalars", hydro_scalars),
        ("s2_cloud_prob", s2_cloud_prob),
    ]:
        if not np.isfinite(a).all():
            raise ValueError(f"Non-finite values detected in {name} for {chip_id}")

    proc_v2_dir.mkdir(parents=True, exist_ok=True)
    tmp_npz = proc_v2_dir / f".{chip_id}.tmp.npz"
    np.savez_compressed(
        tmp_npz,
        s1=s1_post,
        s2=s2_post,
        covariates_v2=covariates_v2,
        covariate_v2_names=np.array(SPATIAL_COVARIATE_NAMES),
        worldcover=worldcover,
        hydro_scalars=hydro_scalars,
        hydro_scalar_names=np.array(HYDRO_SCALAR_NAMES),
        flow_dir=flow_dir,
        label=label,
        jrc_perm_water=jrc_perm_water,
        s1_valid_mask=s1_valid_mask,
        s2_valid_mask=s2_valid_mask,
        s2_cloud_prob=s2_cloud_prob,
        s1_pre_tier1_frac=np.float32(s1_pre_tier1_frac),
        ndvi_pre_tier1_frac=np.float32(ndvi_pre_tier1_frac),
        crs=np.array(ref_crs),
        transform=t_arr,
        bounds=bounds,
        chip_id=np.array(chip_id),
        event=np.array(event_meta["event"]),
        split=np.array(event_meta["split"]),
        s1_date=np.array(event_meta["s1_date"]),
        orbit=np.array(event_meta["orbit"]),
        rel_orbit_num=np.int32(event_meta["rel_orbit_num"]),
    )
    os.replace(tmp_npz, out_npz)

    valid_px = int((label >= 0).sum())
    water_px = int((label == 1).sum())
    return _build_catalog_row(
        chip_id=chip_id,
        event_meta=event_meta,
        bounds=bounds,
        valid_px=valid_px,
        water_px=water_px,
        cov=covariates_v2,
        hydro_scalars=hydro_scalars,
        s1_pre_tier1_frac=s1_pre_tier1_frac,
        ndvi_pre_tier1_frac=ndvi_pre_tier1_frac,
        status="processed",
        out_npz=out_npz,
    )


def _build_catalog_row(
    chip_id: str,
    event_meta: dict[str, Any],
    bounds: np.ndarray,
    valid_px: int,
    water_px: int,
    cov: np.ndarray,
    hydro_scalars: np.ndarray,
    s1_pre_tier1_frac: float,
    ndvi_pre_tier1_frac: float,
    status: str,
    out_npz: Path,
) -> dict[str, Any]:
    return {
        "chip_id": chip_id,
        "event": event_meta["event"],
        "iso_cc": event_meta["iso_cc"],
        "split": event_meta["split"],
        "s1_date": event_meta["s1_date"],
        "orbit": event_meta["orbit"],
        "rel_orbit_num": event_meta["rel_orbit_num"],
        "lon_min": float(bounds[0]),
        "lat_min": float(bounds[1]),
        "lon_max": float(bounds[2]),
        "lat_max": float(bounds[3]),
        "valid_px": valid_px,
        "water_px": water_px,
        "water_frac": float(water_px / valid_px) if valid_px > 0 else 0.0,
        "s1_pre_vv_mean": float(cov[0].mean()),
        "s1_pre_vv_std": float(cov[0].std()),
        "s1_pre_vh_mean": float(cov[1].mean()),
        "s1_pre_vh_std": float(cov[1].std()),
        "delta_vv_mean": float(cov[2].mean()),
        "delta_vv_std": float(cov[2].std()),
        "delta_vh_mean": float(cov[3].mean()),
        "delta_vh_std": float(cov[3].std()),
        "s1_angle_mean": float(cov[4].mean()),
        "ndvi_pre_mean": float(cov[5].mean()),
        "ndvi_pre_std": float(cov[5].std()),
        "wc_bare_frac": float(cov[6].mean()),
        "wc_perm_water_frac": float(cov[7].mean()),
        "wc_tree_frac": float(cov[8].mean()),
        "wc_crop_frac": float(cov[9].mean()),
        "wc_built_frac": float(cov[10].mean()),
        "elev_mean_m": float(cov[11].mean()),
        "elev_std_m": float(cov[11].std()),
        "slope_mean_deg": float(cov[12].mean()),
        "upa_mean_km2": float(cov[13].mean()),
        "hand_mean_m": float(cov[14].mean()),
        "precip_7d_mm": float(hydro_scalars[0]),
        "sm_pct_scalar": float(hydro_scalars[1]),
        "sm_raw_scalar": float(hydro_scalars[2]),
        "sm_anom_z": float(hydro_scalars[3]),
        "s1_pre_tier1_frac": float(s1_pre_tier1_frac),
        "ndvi_pre_tier1_frac": float(ndvi_pre_tier1_frac),
        "status": status,
        "tensor_path": str(out_npz.relative_to(WORKSPACE_ROOT).as_posix()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage V2-1 GEE enrichment for 446 HandLabeled chips.")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--limit", type=int, default=0, help="Optional max chips for smoke test.")
    parser.add_argument("--events", nargs="*", default=None, help="Optional event filter.")
    args = parser.parse_args()

    t0 = time.time()
    proj = init_ee()
    print(f"[V2-GEE] Initialized GEE (project={proj})")

    event_meta_map = load_event_metadata(RAW_V1_DIR)
    v1_cat = pd.read_csv(PROC_V1_DIR / "chip_catalog.csv").sort_values("chip_id").reset_index(drop=True)
    if args.events:
        v1_cat = v1_cat[v1_cat["event"].isin(args.events)].reset_index(drop=True)
    if args.limit > 0:
        v1_cat = v1_cat.iloc[: args.limit].reset_index(drop=True)

    # Compute event union bounding boxes from full catalog (so hydro caches cover all chips)
    full_cat = pd.read_csv(PROC_V1_DIR / "chip_catalog.csv")
    event_bounds: dict[str, tuple[float, float, float, float]] = {}
    for ev, grp in full_cat.groupby("event"):
        event_bounds[str(ev)] = (
            float(grp["lon_min"].min()),
            float(grp["lat_min"].min()),
            float(grp["lon_max"].max()),
            float(grp["lat_max"].max()),
        )

    needed_events = sorted(v1_cat["event"].unique().tolist())
    print(f"[V2-GEE] Stage A: Caching IMERG V07 + ERA5-Land hydrometeorology for {len(needed_events)} events ...")
    hydro_paths: dict[str, Path] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, args.workers)) as ex:
        futs = {
            ex.submit(
                fetch_event_hydro_cache,
                ev,
                event_meta_map[ev]["s1_date"],
                event_bounds[ev],
                HYDRO_CACHE_DIR,
                args.force,
            ): ev
            for ev in needed_events
        }
        for fut in tqdm(concurrent.futures.as_completed(futs), total=len(futs), desc="Hydro caches"):
            ev = futs[fut]
            hydro_paths[ev] = fut.result()

    chip_ids = v1_cat["chip_id"].tolist()
    print(f"[V2-GEE] Stage B: Enriching {len(chip_ids)} chips at native 10 m (workers={args.workers}) ...")
    records: list[dict[str, Any]] = []
    failures: list[tuple[str, str]] = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {
            ex.submit(
                process_one_chip,
                cid,
                event_meta_map[cid.split("_")[0]],
                PROC_V1_DIR,
                PROC_V2_DIR,
                hydro_paths[cid.split("_")[0]],
                args.force,
            ): cid
            for cid in chip_ids
        }
        with tqdm(total=len(chip_ids), desc="V2 10m Enrich", unit="chip", mininterval=2.0) as pbar:
            for fut in concurrent.futures.as_completed(futs):
                cid = futs[fut]
                try:
                    records.append(fut.result())
                except Exception as exc:
                    failures.append((cid, str(exc)))
                pbar.update(1)

    if failures:
        print(f"[V2-GEE][ERROR] {len(failures)} chips failed:", file=sys.stderr)
        for cid, err in failures[:20]:
            print(f"  - {cid}: {err}", file=sys.stderr)
        return 1

    # Write catalog & OOD splits when running full set (or partial preview)
    df = pd.DataFrame(records).sort_values(["split", "event", "chip_id"]).reset_index(drop=True)
    if args.limit == 0 and not args.events:
        cat_path = PROC_V2_DIR / "chip_catalog_v2.csv"
        df.to_csv(cat_path, index=False)

        ood_splits: dict[str, Any] = {
            "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "protocol": "Strict Out-of-Distribution (OOD) geographic split by flood event/country (V2)",
            "event_to_split": OOD_SPLIT_MAP,
            "spatial_covariate_channels": SPATIAL_COVARIATE_NAMES,
            "hydro_scalar_names": HYDRO_SCALAR_NAMES,
            "splits": {},
        }
        for sp in ["train", "val", "test"]:
            sub = df[df["split"] == sp]
            ood_splits["splits"][sp] = {
                "events": sorted(sub["event"].unique().tolist()),
                "chip_count": int(len(sub)),
                "chips": sub["chip_id"].tolist(),
            }
        splits_path = PROC_V2_DIR / "ood_splits_v2.json"
        splits_path.write_text(json.dumps(ood_splits, indent=2) + "\n", encoding="utf-8")
        print(f"[V2-GEE] Wrote catalog: {cat_path}")
        print(f"[V2-GEE] Wrote splits:  {splits_path}")

    n_proc = int((df["status"] == "processed").sum())
    n_skip = int((df["status"] == "skipped").sum())
    print(f"[V2-GEE] Complete in {time.time() - t0:.1f}s: processed={n_proc}, skipped={n_skip}, total={len(df)}")
    print(
        df[
            [
                "chip_id",
                "s1_pre_vv_std",
                "delta_vv_std",
                "ndvi_pre_std",
                "precip_7d_mm",
                "sm_pct_scalar",
                "sm_anom_z",
                "s1_pre_tier1_frac",
                "ndvi_pre_tier1_frac",
            ]
        ]
        .head(10)
        .to_string(index=False)
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
