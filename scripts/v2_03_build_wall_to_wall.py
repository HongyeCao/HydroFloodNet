#!/usr/bin/env python3
"""Stage V2-1: Build Continuous Wall-to-Wall Floodplain Evaluation Set (>= 25 km x 25 km).

Constructs 3 contiguous 25.6 km x 25.6 km (2560 x 2560 px at 10 m, exact 5x5 grid of 512x512 tiles)
multi-biome floodplain evaluation benchmarks to eliminate 5.12 km chip-boundary hydrological truncation:

  1. W2W_Arid_Morocco_2024       (arid_semiarid):          Lake Iriqui / Draa Basin Sahara flood, Morocco (2024-09-09)
     - 99.9% bare desert, exact same-day S1 + 0% cloud S2 + Copernicus GFM operational flood mask
  2. W2W_Crop_Thessaly_EMSR692   (vegetated_cropland):     Thessaly Agricultural Plain, Greece (2023-09-07 / 2023-09-10)
     - 62% cropland + 13% tree, S1 + 0.4% cloud S2 + Copernicus CEMS EMSR692 DEL polygons + Copernicus GFM
  3. W2W_River_Guaiba_2024       (major_river_floodplain): Jacui / Guaiba River Delta, Rio Grande do Sul, Brazil (2024-05-08)
     - Major river delta/floodplain, exact same-day S1 + 0.8% cloud S2 + Copernicus GFM operational flood mask

All 3 sites are strictly geographically OOD (unseen countries/continents, zero overlap with Sen1Floods11).

Outputs:
  - Raw Copernicus GFM COGs & CEMS EMSR zips archived in: `data/raw_v2/wall_to_wall/{site_id}/`
  - Aligned continuous tensors in: `data/processed_v2/wall_to_wall/{site_id}.npz`
  - Summary catalog in: `data/processed_v2/wall_to_wall/wall_to_wall_catalog.csv`
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import io
import json
import math
import os
import random
import sys
import time
import warnings
import zipfile
from pathlib import Path
from typing import Any

import ee
import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import requests
from pystac_client import Client
from rasterio.features import rasterize
from rasterio.io import MemoryFile
from rasterio.transform import Affine
from rasterio.warp import Resampling, reproject
from scipy.ndimage import distance_transform_edt
from tqdm import tqdm

WORKSPACE_ROOT = Path("/mnt/e/rse_hydro_flood_mapping")
RAW_W2W_DIR = WORKSPACE_ROOT / "data" / "raw_v2" / "wall_to_wall"
PROC_W2W_DIR = WORKSPACE_ROOT / "data" / "processed_v2" / "wall_to_wall"
PROC_V2_DIR = WORKSPACE_ROOT / "data" / "processed_v2"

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
S2_BANDS_13 = ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B10", "B11", "B12"]
VALID_D8_CODES = np.array([0, 1, 2, 4, 8, 16, 32, 64, 128], dtype=np.uint8)
VALID_WC_CLASSES = np.array([10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100], dtype=np.uint8)

# 3 Contiguous >= 25.6 km x 25.6 km (2560 x 2560 @ 10m) Floodplain Specifications
W2W_SITES: list[dict[str, Any]] = [
    {
        "site_id": "W2W_Arid_Morocco_2024",
        "biome_class": "arid_semiarid",
        "region_label": "Morocco — Lake Iriqui / Draa Basin Sahara Flood (Sep 2024)",
        "center_lon": -6.40,
        "center_lat": 29.85,
        "size_px": 2560,
        "pixel_m": 10.0,
        "s1_post_start": "2024-09-08",
        "s1_post_end": "2024-09-11",
        "s1_post_date": "2024-09-09",
        "s2_post_start": "2024-09-08",
        "s2_post_end": "2024-09-15",
        "s2_post_date": "2024-09-09",
        "gfm_date": "2024-09-09",
        "gfm_window": "2024-09-08/2024-09-11",
        "emsr_zips": [],
    },
    {
        "site_id": "W2W_Crop_Thessaly_EMSR692",
        "biome_class": "vegetated_cropland",
        "region_label": "Greece — Thessaly Plain Storm Daniel Flood (EMSR692, Sep 2023)",
        "center_lon": 22.22,
        "center_lat": 39.52,
        "size_px": 2560,
        "pixel_m": 10.0,
        "s1_post_start": "2023-09-07",
        "s1_post_end": "2023-09-08",
        "s1_post_date": "2023-09-07",
        "s1_orbit": "ASCENDING",
        "s2_post_start": "2023-09-09",
        "s2_post_end": "2023-09-12",
        "s2_post_date": "2023-09-10",
        "gfm_date": "2023-09-07",
        "gfm_window": "2023-09-06/2023-09-09",
        "emsr_zips": [
            "https://rapidmapping.emergency.copernicus.eu/backend/EMSR692/AOI02/DEL_MONIT04/EMSR692_AOI02_DEL_MONIT04_v2.zip",
            "https://rapidmapping.emergency.copernicus.eu/backend/EMSR692/AOI03/DEL_MONIT03/EMSR692_AOI03_DEL_MONIT03_v2.zip",
            "https://rapidmapping.emergency.copernicus.eu/backend/EMSR692/AOI05/DEL_MONIT01/EMSR692_AOI05_DEL_MONIT01_v2.zip",
        ],
    },
    {
        "site_id": "W2W_River_Guaiba_2024",
        "biome_class": "major_river_floodplain",
        "region_label": "Brazil — Jacui / Guaiba River Delta Flood (Rio Grande do Sul, May 2024)",
        "center_lon": -51.35,
        "center_lat": -30.00,
        "size_px": 2560,
        "pixel_m": 10.0,
        "s1_post_start": "2024-05-07",
        "s1_post_end": "2024-05-10",
        "s1_post_date": "2024-05-08",
        "s2_post_start": "2024-05-05",
        "s2_post_end": "2024-05-10",
        "s2_post_date": "2024-05-08",
        "gfm_date": "2024-05-08",
        "gfm_window": "2024-05-07/2024-05-10",
        "emsr_zips": [],
    },
]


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


def ee_call_with_retry(fn, max_retries: int = 10, base_delay: float = 2.0, label: str = "GEE"):
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return fn()
        except Exception as exc:
            last_exc = exc
            if attempt < max_retries - 1:
                sleep_s = min(60.0, base_delay * (2**attempt) + random.uniform(0.3, 1.5))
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


def compute_site_grid(site: dict[str, Any]) -> tuple[Affine, list[float], float, float]:
    """Compute exact EPSG:4326 affine grid covering >= 25.6 km x 25.6 km at 10 m."""
    size_px = int(site["size_px"])
    pixel_m = float(site["pixel_m"])
    lon_c = float(site["center_lon"])
    lat_c = float(site["center_lat"])

    dlat_px = pixel_m / 111320.0
    dlon_px = pixel_m / (111320.0 * math.cos(math.radians(lat_c)))

    lon_min = lon_c - 0.5 * size_px * dlon_px
    lon_max = lon_c + 0.5 * size_px * dlon_px
    lat_min = lat_c - 0.5 * size_px * dlat_px
    lat_max = lat_c + 0.5 * size_px * dlat_px

    transform = Affine(dlon_px, 0.0, lon_min, 0.0, -dlat_px, lat_max)
    width_km = (lon_max - lon_min) * 111.32 * math.cos(math.radians(lat_c))
    height_km = (lat_max - lat_min) * 111.32
    return transform, [lon_min, lat_min, lon_max, lat_max], width_km, height_km


def compute_s2_cloud_prob(s2_refl: np.ndarray, s2_valid_mask: np.ndarray) -> np.ndarray:
    b2, b3, b4, b10, b11 = s2_refl[1], s2_refl[2], s2_refl[3], s2_refl[10], s2_refl[11]
    vis_min = np.minimum(np.minimum(b2, b3), b4)
    c_bright = np.clip((vis_min - 0.18) / 0.27, 0.0, 1.0)
    c_cirrus = np.clip((b10 - 0.012) / 0.035, 0.0, 1.0)
    ndsi = (b3 - b11) / (b3 + b11 + 1e-6)
    not_snow = np.clip((0.75 - ndsi) / 0.25, 0.0, 1.0)
    cloud_prob = np.maximum(c_bright * not_snow, c_cirrus)
    cloud_prob = np.where(s2_valid_mask > 0, cloud_prob, 1.0)
    return np.clip(cloud_prob, 0.0, 1.0).astype(np.float32)


def download_file_cached(url: str, dest: Path, timeout: int = 120) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    for attempt in range(5):
        try:
            with requests.get(url, stream=True, timeout=timeout) as r:
                r.raise_for_status()
                with tmp.open("wb") as f:
                    for chunk in r.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)
            os.replace(tmp, dest)
            return dest
        except Exception as exc:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            if attempt == 4:
                raise RuntimeError(f"Failed downloading {url}: {exc}")
            time.sleep(2.0 * (2**attempt))
    return dest


def fetch_and_align_gfm(
    site: dict[str, Any],
    bounds: list[float],
    dst_transform: Affine,
    H: int,
    W: int,
    raw_dir: Path,
) -> dict[str, np.ndarray]:
    """Download official Copernicus GFM GeoTIFFs from EODC STAC and warp to site 10 m grid."""
    stac = Client.open("https://stac.eodc.eu/api/v1")
    items = list(
        stac.search(
            collections=["GFM"],
            bbox=bounds,
            datetime=site["gfm_window"],
            max_items=30,
        ).items()
    )
    if not items:
        raise RuntimeError(f"No EODC GFM items found for {site['site_id']} in {site['gfm_window']}")

    target_date = site["gfm_date"]
    day_items = [it for it in items if it.datetime.strftime("%Y-%m-%d") == target_date]
    if not day_items:
        # Pick date with most items
        dates = [it.datetime.strftime("%Y-%m-%d") for it in items]
        best_d = max(set(dates), key=dates.count)
        day_items = [it for it in items if it.datetime.strftime("%Y-%m-%d") == best_d]

    gfm_dir = raw_dir / "gfm"
    gfm_dir.mkdir(parents=True, exist_ok=True)

    out_masks = {
        "gfm_flood_mask": np.zeros((H, W), dtype=np.uint8),
        "gfm_observed_water": np.zeros((H, W), dtype=np.uint8),
        "gfm_ref_water": np.zeros((H, W), dtype=np.uint8),
        "gfm_exclusion_mask": np.zeros((H, W), dtype=np.uint8),
    }
    asset_map = {
        "ensemble_flood_extent": "gfm_flood_mask",
        "ensemble_water_extent": "gfm_observed_water",
        "reference_water_mask": "gfm_ref_water",
        "exclusion_mask": "gfm_exclusion_mask",
    }

    item_ids: list[str] = []
    for it in day_items:
        item_ids.append(it.id)
        for stac_key, out_key in asset_map.items():
            if stac_key not in it.assets:
                continue
            href = it.assets[stac_key].href
            fname = Path(href.split("?")[0]).name
            local_tif = download_file_cached(href, gfm_dir / fname)
            with rasterio.open(local_tif) as src:
                tmp = np.zeros((H, W), dtype=np.uint8)
                reproject(
                    source=rasterio.band(src, 1),
                    destination=tmp,
                    src_transform=src.transform,
                    src_crs=src.crs,
                    dst_transform=dst_transform,
                    dst_crs="EPSG:4326",
                    resampling=Resampling.nearest,
                )
                out_masks[out_key] = np.maximum(out_masks[out_key], (tmp == 1).astype(np.uint8))

    # Persist STAC provenance JSON inside raw_v2
    prov_path = gfm_dir / "gfm_stac_provenance.json"
    prov_path.write_text(
        json.dumps(
            {
                "site_id": site["site_id"],
                "stac_endpoint": "https://stac.eodc.eu/api/v1",
                "collection": "GFM",
                "target_date": target_date,
                "item_ids": item_ids,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return out_masks


def fetch_and_rasterize_emsr(
    site: dict[str, Any],
    dst_transform: Affine,
    H: int,
    W: int,
    raw_dir: Path,
) -> tuple[np.ndarray, float]:
    """Download Copernicus CEMS EMSR delineation zips and rasterize flood & AOI polygons."""
    zips = site.get("emsr_zips") or []
    if not zips:
        return np.full((H, W), -1, dtype=np.int8), -1.0

    emsr_dir = raw_dir / "emsr"
    emsr_dir.mkdir(parents=True, exist_ok=True)

    aoi_geoms = []
    flood_geoms = []
    for url in zips:
        zname = Path(url).name
        zpath = download_file_cached(url, emsr_dir / zname)
        extract_dir = emsr_dir / zpath.stem
        if not extract_dir.exists():
            extract_dir.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(zpath, "r") as zf:
                zf.extractall(extract_dir)

        for shp in extract_dir.rglob("*.shp"):
            lname = shp.name.lower()
            if "areaofinteresta" in lname:
                gdf = gpd.read_file(shp).to_crs("EPSG:4326")
                aoi_geoms.extend(gdf.geometry.dropna().tolist())
            elif "observedeventa" in lname or "maximumwaterextenta" in lname:
                gdf = gpd.read_file(shp).to_crs("EPSG:4326")
                flood_geoms.extend(gdf.geometry.dropna().tolist())

    aoi_mask = (
        rasterize(
            [(g, 1) for g in aoi_geoms],
            out_shape=(H, W),
            transform=dst_transform,
            fill=0,
            dtype=np.uint8,
        )
        if aoi_geoms
        else np.zeros((H, W), dtype=np.uint8)
    )
    flood_mask = (
        rasterize(
            [(g, 1) for g in flood_geoms],
            out_shape=(H, W),
            transform=dst_transform,
            fill=0,
            dtype=np.uint8,
        )
        if flood_geoms
        else np.zeros((H, W), dtype=np.uint8)
    )

    emsr_arr = np.full((H, W), -1, dtype=np.int8)
    emsr_arr[aoi_mask == 1] = 0
    emsr_arr[flood_mask == 1] = 1
    valid = emsr_arr >= 0
    flood_frac = float((emsr_arr[valid] == 1).mean()) if valid.any() else -1.0
    return emsr_arr, flood_frac


def build_site_gee_images(site: dict[str, Any], bounds: list[float]) -> tuple[ee.Image, ee.Image, ee.Image, str]:
    """Build GEE images for a wall-to-wall floodplain:
      1. img_sar_cov: (14 bands) s1_post_vv, s1_post_vh, s1_pre_vv, s1_pre_vh, s1_angle,
                      ndvi_pre, worldcover, elev, slope, dir, upa, hnd, jrc_perm, s1_post_valid
      2. img_s2_post: (13 bands) B1..B12 cloud-free post-flood Sentinel-2 TOA
      3. img_hydro:   (4 bands)  precip_7d_mm, sm_pct, sm_raw, sm_anom_z
    """
    geom = ee.Geometry.Rectangle(bounds).buffer(1000)
    s1_date = ee.Date(site["s1_post_date"])

    # Determine dominant orbit pass covering the site during the post-flood window
    s1_post_ic = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterBounds(geom)
        .filterDate(site["s1_post_start"], site["s1_post_end"])
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
    )
    if site.get("s1_orbit"):
        orbit = str(site["s1_orbit"])
    else:
        passes = ee_call_with_retry(
            lambda: s1_post_ic.aggregate_array("orbitProperties_pass").getInfo(),
            label=f"S1Pass[{site['site_id']}]",
        )
        orbit = max(sorted(set(passes)), key=passes.count) if passes else "DESCENDING"

    s1_post_same = s1_post_ic.filter(ee.Filter.eq("orbitProperties_pass", orbit))
    s1_post_img = s1_post_same.select(["VV", "VH", "angle"]).median().unmask(
        s1_post_ic.select(["VV", "VH", "angle"]).median()
    )
    s1_post_valid = s1_post_img.select("VV").mask().gt(0).unmask(0).rename("s1_post_valid").toFloat()

    # Pre-flood S1 baseline [s1_date - 90d, s1_date - 10d] matching pass direction
    s1_pre_iw = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterBounds(geom)
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
    )
    s1_pre_t1_col = (
        s1_pre_iw.filter(ee.Filter.eq("orbitProperties_pass", orbit))
        .filterDate(s1_date.advance(-90, "day"), s1_date.advance(-10, "day"))
        .select(["VV", "VH"])
    )
    s1_pre_t2_col = (
        s1_pre_iw.filterDate(s1_date.advance(-180, "day"), s1_date.advance(-10, "day"))
        .select(["VV", "VH"])
    )
    s1_pre_t2 = s1_pre_t2_col.median()
    s1_pre_img = ee.Image(
        ee.Algorithms.If(
            s1_pre_t1_col.size().gt(0),
            s1_pre_t1_col.median().unmask(s1_pre_t2),
            s1_pre_t2,
        )
    ).rename(["s1_pre_vv", "s1_pre_vh"]).toFloat()

    # Pre-flood cloud-free S2 NDVI [s1_date - 90d, s1_date - 5d]
    s2_pre_col = (
        ee.ImageCollection("COPERNICUS/S2_HARMONIZED")
        .filterBounds(geom)
        .filterDate(s1_date.advance(-90, "day"), s1_date.advance(-5, "day"))
    )
    cs_pre = (
        ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED")
        .filterBounds(geom)
        .filterDate(s1_date.advance(-90, "day"), s1_date.advance(-5, "day"))
    )
    s2_pre_linked = s2_pre_col.linkCollection(cs_pre, ["cs_cdf"])
    ndvi_t1 = (
        s2_pre_linked.map(
            lambda img: img.normalizedDifference(["B8", "B4"])
            .updateMask(img.select("cs_cdf").gte(0.50))
            .rename("ndvi_pre")
            .toFloat()
        ).median()
    )
    ndvi_t2 = s2_pre_col.map(lambda img: img.normalizedDifference(["B8", "B4"]).rename("ndvi_pre").toFloat()).median()
    ndvi_pre = ndvi_t1.unmask(ndvi_t2).rename("ndvi_pre").toFloat()

    # WorldCover v200, FABDEM, MERIT Hydro, JRC Permanent Water
    worldcover = ee.ImageCollection("ESA/WorldCover/v200").first().select("Map").rename("worldcover").toFloat()
    fabdem = (
        ee.ImageCollection("projects/sat-io/open-datasets/FABDEM")
        .mosaic()
        .setDefaultProjection("EPSG:4326", None, 30)
        .rename("elevation")
        .toFloat()
    )
    slope = ee.Terrain.slope(fabdem).rename("slope").toFloat()
    merit = ee.Image("MERIT/Hydro/v1_0_1").select(["dir", "upa", "hnd"]).toFloat()
    jrc = ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("occurrence").gte(50).unmask(0).rename("jrc_perm").toFloat()

    img_sar_cov = ee.Image.cat(
        [
            s1_post_img.select(["VV", "VH"]).rename(["s1_post_vv", "s1_post_vh"]),
            s1_pre_img,
            s1_post_img.select("angle").rename("s1_angle"),
            ndvi_pre,
            worldcover,
            fabdem,
            slope,
            merit,
            jrc,
            s1_post_valid,
        ]
    ).toFloat()

    # Cloud-free post-flood Sentinel-2 13-band TOA composite
    s2_post_col = (
        ee.ImageCollection("COPERNICUS/S2_HARMONIZED")
        .filterBounds(geom)
        .filterDate(site["s2_post_start"], site["s2_post_end"])
    )
    cs_post = (
        ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED")
        .filterBounds(geom)
        .filterDate(site["s2_post_start"], site["s2_post_end"])
    )
    s2_post_linked = s2_post_col.linkCollection(cs_post, ["cs_cdf"])
    s2_post_clear = (
        s2_post_linked.map(lambda img: img.select(S2_BANDS_13).updateMask(img.select("cs_cdf").gte(0.40)))
        .median()
    )
    s2_post_fallback = s2_post_col.select(S2_BANDS_13).median()
    img_s2_post = s2_post_clear.unmask(s2_post_fallback).select(S2_BANDS_13).toFloat()

    # Event hydrometeorology (IMERG V07 7d precip + ERA5-Land 30d SM anomaly)
    imerg = (
        ee.ImageCollection("NASA/GPM_L3/IMERG_V07")
        .filterDate(s1_date.advance(-7, "day"), s1_date.advance(1, "day"))
        .select("precipitation")
        .sum()
        .multiply(0.5)
        .rename("precip_7d_mm")
        .toFloat()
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
    sm_z = ev_sm.subtract(clim_mean).divide(clim_std).rename("sm_anom_z")
    img_hydro = ee.Image.cat([imerg, sm_pct, ev_sm, sm_z]).toFloat()

    return img_sar_cov, img_s2_post, img_hydro, orbit


def fetch_subtile(
    img: ee.Image,
    transform: Affine,
    r0: int,
    c0: int,
    tile_sz: int,
    label: str,
) -> tuple[int, int, np.ndarray]:
    sub_tf = transform * Affine.translation(c0, r0)
    grid = {
        "dimensions": {"width": tile_sz, "height": tile_sz},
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
    raw_bytes = ee_call_with_retry(
        lambda: ee.data.computePixels({"expression": img, "fileFormat": "GEO_TIFF", "grid": grid}),
        label=label,
    )
    with MemoryFile(raw_bytes) as mf:
        with mf.open() as src:
            arr = src.read().astype(np.float32)
    return r0, c0, arr


def build_one_site(
    site: dict[str, Any],
    workers: int = 4,
    force: bool = False,
    refresh_s1_only: bool = False,
) -> dict[str, Any]:
    sid = site["site_id"]
    out_npz = PROC_W2W_DIR / f"{sid}.npz"
    raw_dir = RAW_W2W_DIR / sid
    raw_dir.mkdir(parents=True, exist_ok=True)
    PROC_W2W_DIR.mkdir(parents=True, exist_ok=True)

    transform, bounds, width_km, height_km = compute_site_grid(site)
    H = W = int(site["size_px"])
    tile_sz = 512
    assert H % tile_sz == 0 and W % tile_sz == 0

    if refresh_s1_only and out_npz.exists() and out_npz.stat().st_size > 0:
        print(f"\n[W2W] === Refreshing S1 post/pre/angle ONLY for {sid} ({H}x{W} @ 10m) ===")
        img_sar_cov, _, _, orbit = build_site_gee_images(site, bounds)
        img_s1_6 = img_sar_cov.select(["s1_post_vv", "s1_post_vh", "s1_pre_vv", "s1_pre_vh", "s1_angle", "s1_post_valid"])
        tile_coords = [(r0, c0) for r0 in range(0, H, tile_sz) for c0 in range(0, W, tile_sz)]
        s1_full = np.empty((6, H, W), dtype=np.float32)
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {
                ex.submit(fetch_subtile, img_s1_6, transform, r0, c0, tile_sz, f"W2W_S1[{sid}_{r0}_{c0}]"): (r0, c0)
                for r0, c0 in tile_coords
            }
            for fut in tqdm(concurrent.futures.as_completed(futs), total=len(futs), desc=f"{sid} S1_Refresh"):
                r0, c0, arr = fut.result()
                s1_full[:, r0 : r0 + tile_sz, c0 : c0 + tile_sz] = arr

        s1_post_valid = (np.isfinite(s1_full[0]) & np.isfinite(s1_full[1]) & (s1_full[5] > 0.5)).astype(np.uint8)
        s1_post_vv = np.clip(nearest_fill_2d(np.where(s1_full[0] != 0.0, s1_full[0], np.nan), -12.0), -50.0, 10.0)
        s1_post_vh = np.clip(nearest_fill_2d(np.where(s1_full[1] != 0.0, s1_full[1], np.nan), -19.0), -50.0, 10.0)
        s1_post = np.stack([s1_post_vv, s1_post_vh], axis=0).astype(np.float32)

        s1_pre_vv = np.clip(nearest_fill_2d(np.where(s1_full[2] != 0.0, s1_full[2], np.nan), float(np.median(s1_post_vv))), -50.0, 10.0)
        s1_pre_vh = np.clip(nearest_fill_2d(np.where(s1_full[3] != 0.0, s1_full[3], np.nan), float(np.median(s1_post_vh))), -50.0, 10.0)
        delta_vv = np.clip(s1_post_vv - s1_pre_vv, -40.0, 40.0).astype(np.float32)
        delta_vh = np.clip(s1_post_vh - s1_pre_vh, -40.0, 40.0).astype(np.float32)
        ang_raw = np.where((s1_full[4] >= 15.0) & (s1_full[4] <= 55.0), s1_full[4], np.nan)
        s1_angle = np.clip(nearest_fill_2d(ang_raw, 37.5), 15.0, 55.0).astype(np.float32)

        with np.load(out_npz) as z:
            payload = {k: z[k] for k in z.files}
        cov_new = payload["covariates_v2"].copy()
        cov_new[0] = s1_pre_vv
        cov_new[1] = s1_pre_vh
        cov_new[2] = delta_vv
        cov_new[3] = delta_vh
        cov_new[4] = s1_angle
        payload["s1_post"] = s1_post
        payload["covariates_v2"] = cov_new
        payload["s1_valid_mask"] = s1_post_valid
        payload["orbit"] = np.array(orbit)
        payload["s1_post_date"] = np.array(site["s1_post_date"])

        tmp_npz = PROC_W2W_DIR / f".{sid}.tmp.npz"
        np.savez_compressed(tmp_npz, **payload)
        os.replace(tmp_npz, out_npz)
        print(f"[W2W] Refreshed S1 in {out_npz} (orbit={orbit}, valid={s1_post_valid.mean():.4f})")
        with np.load(out_npz) as z:
            return _summarize_site(site, bounds, width_km, height_km, z, out_npz)

    if out_npz.exists() and out_npz.stat().st_size > 0 and not force:
        print(f"[W2W] Skipping existing {sid} ({out_npz})")
        with np.load(out_npz) as z:
            return _summarize_site(site, bounds, width_km, height_km, z, out_npz)

    print(f"\n[W2W] === Building {sid} ({width_km:.2f} km x {height_km:.2f} km, {H}x{W} @ 10m) ===")

    # 1. Fetch official Copernicus GFM & CEMS EMSR operational baselines
    print(f"[W2W] Downloading Copernicus GFM COGs for {sid} ...")
    gfm_masks = fetch_and_align_gfm(site, bounds, transform, H, W, raw_dir)
    emsr_mask, emsr_flood_frac = fetch_and_rasterize_emsr(site, transform, H, W, raw_dir)
    print(
        f"[W2W] Baselines aligned: GFM_flood={100*gfm_masks['gfm_flood_mask'].mean():.2f}%, "
        f"GFM_obs_water={100*gfm_masks['gfm_observed_water'].mean():.2f}%, "
        f"EMSR_flood={f'{100*emsr_flood_frac:.2f}%' if emsr_flood_frac >= 0 else 'N/A'}"
    )

    # 2. Build GEE graphs & fetch hydro scalars (1 RPC)
    img_sar_cov, img_s2_post, img_hydro, orbit = build_site_gee_images(site, bounds)
    geom = ee.Geometry.Rectangle(bounds)
    hydro_dict = ee_call_with_retry(
        lambda: img_hydro.reduceRegion(ee.Reducer.mean(), geom, 5000, maxPixels=1e7).getInfo(),
        label=f"Hydro[{sid}]",
    )
    hydro_scalars = np.array(
        [
            float(hydro_dict.get("precip_7d_mm") or 0.0),
            float(np.clip(hydro_dict.get("sm_pct") if hydro_dict.get("sm_pct") is not None else 0.5, 0.0, 1.0)),
            float(np.clip(hydro_dict.get("sm_raw") if hydro_dict.get("sm_raw") is not None else 0.25, 0.0, 1.0)),
            float(np.clip(hydro_dict.get("sm_anom_z") if hydro_dict.get("sm_anom_z") is not None else 0.0, -6.0, 6.0)),
        ],
        dtype=np.float32,
    )
    print(f"[W2W] Hydro scalars: precip_7d={hydro_scalars[0]:.1f}mm, sm_pct={hydro_scalars[1]:.3f}, sm_z={hydro_scalars[3]:+.2f}, orbit={orbit}")

    # 3. Fetch 5x5 contiguous 512x512 sub-tiles for SAR+Covariates (14 bands) and S2 Post (13 bands)
    tile_coords = [(r0, c0) for r0 in range(0, H, tile_sz) for c0 in range(0, W, tile_sz)]
    sar_cov_full = np.empty((14, H, W), dtype=np.float32)
    s2_post_full = np.empty((13, H, W), dtype=np.float32)

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {
            ex.submit(fetch_subtile, img_sar_cov, transform, r0, c0, tile_sz, f"W2W_SAR[{sid}_{r0}_{c0}]"): (r0, c0)
            for r0, c0 in tile_coords
        }
        for fut in tqdm(concurrent.futures.as_completed(futs), total=len(futs), desc=f"{sid} SAR+Cov"):
            r0, c0, arr = fut.result()
            sar_cov_full[:, r0 : r0 + tile_sz, c0 : c0 + tile_sz] = arr

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {
            ex.submit(fetch_subtile, img_s2_post, transform, r0, c0, tile_sz, f"W2W_S2[{sid}_{r0}_{c0}]"): (r0, c0)
            for r0, c0 in tile_coords
        }
        for fut in tqdm(concurrent.futures.as_completed(futs), total=len(futs), desc=f"{sid} S2_Post"):
            r0, c0, arr = fut.result()
            s2_post_full[:, r0 : r0 + tile_sz, c0 : c0 + tile_sz] = arr

    # 4. Sanitize all bands (zero NaN/Inf) and assemble exact V2 schema
    s1_post_valid = (np.isfinite(sar_cov_full[0]) & np.isfinite(sar_cov_full[1]) & (sar_cov_full[13] > 0.5)).astype(np.uint8)
    s1_post_vv = np.clip(nearest_fill_2d(np.where(sar_cov_full[0] != 0.0, sar_cov_full[0], np.nan), -12.0), -50.0, 10.0)
    s1_post_vh = np.clip(nearest_fill_2d(np.where(sar_cov_full[1] != 0.0, sar_cov_full[1], np.nan), -19.0), -50.0, 10.0)
    s1_post = np.stack([s1_post_vv, s1_post_vh], axis=0).astype(np.float32)

    s1_pre_vv = np.clip(nearest_fill_2d(np.where(sar_cov_full[2] != 0.0, sar_cov_full[2], np.nan), float(np.median(s1_post_vv))), -50.0, 10.0)
    s1_pre_vh = np.clip(nearest_fill_2d(np.where(sar_cov_full[3] != 0.0, sar_cov_full[3], np.nan), float(np.median(s1_post_vh))), -50.0, 10.0)
    delta_vv = np.clip(s1_post_vv - s1_pre_vv, -40.0, 40.0).astype(np.float32)
    delta_vh = np.clip(s1_post_vh - s1_pre_vh, -40.0, 40.0).astype(np.float32)

    ang_raw = np.where((sar_cov_full[4] >= 15.0) & (sar_cov_full[4] <= 55.0), sar_cov_full[4], np.nan)
    s1_angle = np.clip(nearest_fill_2d(ang_raw, 37.5), 15.0, 55.0).astype(np.float32)

    ndvi_raw = np.where((sar_cov_full[5] >= -1.0) & (sar_cov_full[5] <= 1.0), sar_cov_full[5], np.nan)
    ndvi_pre = np.clip(nearest_fill_2d(ndvi_raw, 0.2), -1.0, 1.0).astype(np.float32)

    wc_int = np.where(np.isfinite(sar_cov_full[6]), np.rint(sar_cov_full[6]), 0).astype(np.int32)
    worldcover = np.where(np.isin(wc_int, VALID_WC_CLASSES), wc_int, 0).astype(np.uint8)
    wc_bare_sparse = (worldcover == 60).astype(np.float32)
    wc_perm_water = (worldcover == 80).astype(np.float32)
    wc_tree = ((worldcover == 10) | (worldcover == 95)).astype(np.float32)
    wc_cropland = (worldcover == 40).astype(np.float32)
    wc_builtup = (worldcover == 50).astype(np.float32)

    elev_m = nearest_fill_2d(sar_cov_full[7], 0.0).astype(np.float32)
    slope_deg = np.clip(nearest_fill_2d(sar_cov_full[8], 0.0), 0.0, 90.0).astype(np.float32)
    dir_int = np.where(np.isfinite(sar_cov_full[9]), np.rint(sar_cov_full[9]), 0).astype(np.int32)
    flow_dir = np.where(np.isin(dir_int, VALID_D8_CODES), dir_int, 0).astype(np.uint8)
    upa_km2 = np.clip(np.where(np.isfinite(sar_cov_full[10]), sar_cov_full[10], 0.0), 0.0, 1e8).astype(np.float32)
    hand_m = np.clip(np.where(np.isfinite(sar_cov_full[11]), sar_cov_full[11], 0.0), 0.0, 5000.0).astype(np.float32)
    jrc_perm_water = (sar_cov_full[12] > 0.5).astype(np.uint8)

    # S2 post-flood reflectance & optical reference water mask
    s2_finite = np.isfinite(s2_post_full).all(axis=0)
    s2_nonzero = np.nansum(np.abs(s2_post_full), axis=0) > 0.0
    s2_valid_mask = (s2_finite & s2_nonzero).astype(np.uint8)
    s2_post = np.where(np.isfinite(s2_post_full), np.clip(s2_post_full / 10000.0, 0.0, 2.0), 0.0).astype(np.float32)
    s2_cloud_prob = compute_s2_cloud_prob(s2_post, s2_valid_mask)

    # Cloud-free S2 MNDWI/NDWI reference water mask (-1 cloud/invalid, 0 land, 1 water)
    b3, b8, b11 = s2_post[2], s2_post[7], s2_post[11]
    mndwi = (b3 - b11) / (b3 + b11 + 1e-6)
    ndwi = (b3 - b8) / (b3 + b8 + 1e-6)
    s2_is_water = (mndwi > 0.0) & (ndwi > -0.15) & (b11 < 0.18)
    s2_ref_water = np.where((s2_valid_mask > 0) & (s2_cloud_prob < 0.50), s2_is_water.astype(np.int8), np.int8(-1))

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

    for name, a in [
        ("s1_post", s1_post),
        ("s2_post", s2_post),
        ("covariates_v2", covariates_v2),
        ("hydro_scalars", hydro_scalars),
        ("s2_cloud_prob", s2_cloud_prob),
    ]:
        if not np.isfinite(a).all():
            raise ValueError(f"Non-finite values in {name} for {sid}")

    tmp_npz = PROC_W2W_DIR / f".{sid}.tmp.npz"
    np.savez_compressed(
        tmp_npz,
        s1_post=s1_post,
        s2_post=s2_post,
        covariates_v2=covariates_v2,
        covariate_v2_names=np.array(SPATIAL_COVARIATE_NAMES),
        worldcover=worldcover,
        hydro_scalars=hydro_scalars,
        hydro_scalar_names=np.array(HYDRO_SCALAR_NAMES),
        flow_dir=flow_dir,
        jrc_perm_water=jrc_perm_water,
        s1_valid_mask=s1_post_valid,
        s2_valid_mask=s2_valid_mask,
        s2_cloud_prob=s2_cloud_prob,
        s2_ref_water=s2_ref_water,
        gfm_flood_mask=gfm_masks["gfm_flood_mask"],
        gfm_observed_water=gfm_masks["gfm_observed_water"],
        gfm_ref_water=gfm_masks["gfm_ref_water"],
        gfm_exclusion_mask=gfm_masks["gfm_exclusion_mask"],
        emsr_flood_mask=emsr_mask,
        crs=np.array("EPSG:4326"),
        transform=np.array(tuple(transform)[:6], dtype=np.float64),
        bounds=np.array(bounds, dtype=np.float64),
        site_id=np.array(sid),
        biome_class=np.array(site["biome_class"]),
        region_label=np.array(site["region_label"]),
        s1_post_date=np.array(site["s1_post_date"]),
        s2_post_date=np.array(site["s2_post_date"]),
        orbit=np.array(orbit),
    )
    os.replace(tmp_npz, out_npz)
    print(f"[W2W] Saved {out_npz} ({out_npz.stat().st_size / 1e6:.1f} MB)")

    with np.load(out_npz) as z:
        return _summarize_site(site, bounds, width_km, height_km, z, out_npz)


def _summarize_site(
    site: dict[str, Any],
    bounds: list[float],
    width_km: float,
    height_km: float,
    z: Any,
    out_npz: Path,
) -> dict[str, Any]:
    cov = z["covariates_v2"]
    hs = z["hydro_scalars"]
    wc = z["worldcover"]
    gfm = z["gfm_flood_mask"]
    gfm_w = z["gfm_observed_water"]
    s2_ref = z["s2_ref_water"]
    emsr = z["emsr_flood_mask"]

    s2_valid = s2_ref >= 0
    s2_frac = float((s2_ref[s2_valid] == 1).mean()) if s2_valid.any() else 0.0
    emsr_valid = emsr >= 0
    emsr_frac = float((emsr[emsr_valid] == 1).mean()) if emsr_valid.any() else -1.0
    baselines = "Copernicus GFM + CEMS EMSR692" if emsr_valid.any() else "Copernicus GFM"

    return {
        "site_id": site["site_id"],
        "biome_class": site["biome_class"],
        "region_label": site["region_label"],
        "s1_post_date": site["s1_post_date"],
        "s2_post_date": site["s2_post_date"],
        "gfm_date": site["gfm_date"],
        "lon_min": float(bounds[0]),
        "lat_min": float(bounds[1]),
        "lon_max": float(bounds[2]),
        "lat_max": float(bounds[3]),
        "width_km": float(width_km),
        "height_km": float(height_km),
        "width_px": int(cov.shape[2]),
        "height_px": int(cov.shape[1]),
        "gfm_flood_frac": float((gfm == 1).mean()),
        "gfm_obs_water_frac": float((gfm_w == 1).mean()),
        "s2_ref_water_frac": s2_frac,
        "s2_clear_frac": float(s2_valid.mean()),
        "emsr_flood_frac": emsr_frac,
        "s1_pre_vv_std": float(cov[0].std()),
        "delta_vv_std": float(cov[2].std()),
        "ndvi_pre_std": float(cov[5].std()),
        "elev_std_m": float(cov[11].std()),
        "hand_std_m": float(cov[14].std()),
        "wc_bare_frac": float(cov[6].mean()),
        "wc_perm_water_frac": float(cov[7].mean()),
        "wc_tree_frac": float(cov[8].mean()),
        "wc_crop_frac": float(cov[9].mean()),
        "wc_built_frac": float(cov[10].mean()),
        "wc_unique_classes": int(len(np.unique(wc))),
        "precip_7d_mm": float(hs[0]),
        "sm_pct_scalar": float(hs[1]),
        "sm_raw_scalar": float(hs[2]),
        "sm_anom_z": float(hs[3]),
        "operational_baselines": baselines,
        "tensor_path": str(out_npz.relative_to(WORKSPACE_ROOT).as_posix()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build 3 contiguous >=25x25 km wall-to-wall floodplains.")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--sites", nargs="+", default=None, help="Optional subset of site_ids to force/refresh.")
    parser.add_argument("--refresh-s1-only", action="store_true", help="Only refresh S1 post/pre/angle bands in existing npz.")
    args = parser.parse_args()

    t0 = time.time()
    proj = init_ee()
    print(f"[W2W] Initialized GEE (project={proj})")

    rows: list[dict[str, Any]] = []
    for site in W2W_SITES:
        is_target = args.sites is None or site["site_id"] in args.sites
        rows.append(
            build_one_site(
                site,
                workers=args.workers,
                force=(args.force and is_target),
                refresh_s1_only=(args.refresh_s1_only and is_target),
            )
        )

    df = pd.DataFrame(rows)
    cat_path = PROC_W2W_DIR / "wall_to_wall_catalog.csv"
    df.to_csv(cat_path, index=False)
    print(f"\n[W2W] Complete in {time.time() - t0:.1f}s -> {cat_path}")
    print(
        df[
            [
                "site_id",
                "biome_class",
                "width_km",
                "height_km",
                "gfm_flood_frac",
                "s2_ref_water_frac",
                "emsr_flood_frac",
                "s1_pre_vv_std",
                "delta_vv_std",
                "ndvi_pre_std",
                "precip_7d_mm",
                "sm_anom_z",
            ]
        ].to_string(index=False)
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
