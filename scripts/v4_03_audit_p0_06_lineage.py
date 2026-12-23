#!/usr/bin/env python3
"""Stage V4-1 P0-06 Data Lineage, Geodetic Area, S1 Orbit & Weak-Catalog Provenance Audit.

Strictly uses `/home/hong1233718/miniconda3/envs/rse_flood/bin/python`.

Produces:
  - `outputs/tables/v4_event_lineage.csv`: Complete per-event lineage for all 11 Sen1Floods11
    HandLabeled events + 3 continuous Wall-to-Wall scenes (exact flood dates, S1 pass & relative
    orbit verification, GEE pre-flood same-rel-orbit vs same-pass scene counts, S1 Tier-1 dry
    baseline fraction, S2 L1C/B10 & native resolution provenance, exact WGS84 geodesic & UTM
    pixel spacing / width / height / area vs nominal EPSG:4326, and retrospective temporal flags).
  - `outputs/tables/v4_p0_06_missing_weak_chip.json`: Forensic audit of `4,385` vs `4,384`
    WeaklyLabeled chips against `gs://sen1floods11` and local `data/raw_v2/weakly_labeled/`.
  - `outputs/tables/v4_p0_06_chip_geodesy.csv`: Per-chip geodesic dimensions for all 446 chips + 3 W2W.
"""

from __future__ import annotations

import json
import math
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List

import ee
import numpy as np
import pandas as pd
import rasterio
from google.cloud import storage
from pyproj import Geod

WORKSPACE_ROOT = Path("/mnt/e/rse_hydro_flood_mapping")
RAW_V1_DIR = WORKSPACE_ROOT / "data" / "raw"
RAW_WEAK_DIR = WORKSPACE_ROOT / "data" / "raw_v2" / "weakly_labeled"
PROC_V2_DIR = WORKSPACE_ROOT / "data" / "processed_v2"
W2W_DIR = PROC_V2_DIR / "wall_to_wall"
TABLES_DIR = WORKSPACE_ROOT / "outputs" / "tables"

GEOD = Geod(ellps="WGS84")

OOD_SPLIT_MAP: Dict[str, str] = {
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
EVENT_TO_META_LOC = {"Mekong": "Cambodia"}


def init_ee() -> str | None:
    cred_path = Path.home() / ".config" / "earthengine" / "credentials"
    project = None
    if cred_path.exists():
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


def utm_epsg_from_lonlat(lon: float, lat: float) -> str:
    zone = int(math.floor((lon + 180.0) / 6.0)) + 1
    zone = max(1, min(60, zone))
    return f"EPSG:{32600 + zone if lat >= 0 else 32700 + zone}"


def geodesic_box_metrics(bounds: List[float], width_px: int, height_px: int) -> Dict[str, float]:
    lon0, lat0, lon1, lat1 = [float(x) for x in bounds]
    lat_c = 0.5 * (lat0 + lat1)
    lon_c = 0.5 * (lon0 + lon1)
    _, _, w_mid_m = GEOD.inv(lon0, lat_c, lon1, lat_c)
    _, _, h_mid_m = GEOD.inv(lon_c, lat0, lon_c, lat1)
    # Exact ellipsoidal polygon area
    lons = [lon0, lon1, lon1, lon0, lon0]
    lats = [lat0, lat0, lat1, lat1, lat0]
    area_m2, _ = GEOD.polygon_area_perimeter(lons, lats)
    area_km2 = abs(area_m2) / 1e6
    return {
        "center_lon": lon_c,
        "center_lat": lat_c,
        "utm_epsg": utm_epsg_from_lonlat(lon_c, lat_c),
        "geod_width_km": w_mid_m / 1000.0,
        "geod_height_km": h_mid_m / 1000.0,
        "geod_area_km2": area_km2,
        "geod_dx_m": w_mid_m / width_px,
        "geod_dy_m": h_mid_m / height_px,
        "deg_dlon": (lon1 - lon0) / width_px,
        "deg_dlat": (lat1 - lat0) / height_px,
    }


def query_gee_s1_orbit_audit(
    bounds: List[float],
    s1_date_str: str,
    pass_dir: str,
    expected_rel_orbit: int | None,
    post_window_days: tuple[int, int] = (-1, 2),
) -> Dict[str, Any]:
    """Query GEE COPERNICUS/S1_GRD for post-flood & pre-flood [-90d,-10d] scene counts & relative orbits."""
    geom = ee.Geometry.Rectangle(bounds)
    s1_dt = ee.Date(s1_date_str)
    s1_iw = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterBounds(geom)
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
    )

    post_col = s1_iw.filterDate(s1_dt.advance(post_window_days[0], "day"), s1_dt.advance(post_window_days[1], "day"))
    post_pass = post_col.filter(ee.Filter.eq("orbitProperties_pass", pass_dir))

    pre_90_pass = s1_iw.filter(ee.Filter.eq("orbitProperties_pass", pass_dir)).filterDate(
        s1_dt.advance(-90, "day"), s1_dt.advance(-10, "day")
    )

    info_dict = ee.Dictionary(
        {
            "post_pass_count": post_pass.size(),
            "post_rel_orbits": post_pass.aggregate_array("relativeOrbitNumber_start").distinct(),
            "post_dates": post_pass.aggregate_array("system:time_start"),
            "pre90_same_pass_count": pre_90_pass.size(),
            "pre90_same_pass_rel_orbits": pre_90_pass.aggregate_array("relativeOrbitNumber_start").distinct(),
            "pre90_same_pass_unique_dates": pre_90_pass.map(
                lambda im: ee.Feature(None, {"d": ee.Date(im.get("system:time_start")).format("YYYY-MM-dd")})
            )
            .aggregate_array("d")
            .distinct()
            .size(),
        }
    ).getInfo()

    post_orbits = sorted([int(round(x)) for x in (info_dict.get("post_rel_orbits") or [])])
    pre_orbits = sorted([int(round(x)) for x in (info_dict.get("pre90_same_pass_rel_orbits") or [])])

    target_orbit = expected_rel_orbit if expected_rel_orbit is not None else (post_orbits[0] if post_orbits else None)
    if target_orbit is not None:
        pre_same_rel = pre_90_pass.filter(ee.Filter.eq("relativeOrbitNumber_start", int(target_orbit)))
        rel_info = ee.Dictionary(
            {
                "pre90_same_rel_count": pre_same_rel.size(),
                "pre90_same_rel_unique_dates": pre_same_rel.map(
                    lambda im: ee.Feature(None, {"d": ee.Date(im.get("system:time_start")).format("YYYY-MM-dd")})
                )
                .aggregate_array("d")
                .distinct()
                .size(),
            }
        ).getInfo()
    else:
        rel_info = {"pre90_same_rel_count": 0, "pre90_same_rel_unique_dates": 0}

    return {
        "gee_post_pass_scenes": int(info_dict["post_pass_count"]),
        "gee_post_rel_orbits": post_orbits,
        "gee_pre90_same_pass_scenes": int(info_dict["pre90_same_pass_count"]),
        "gee_pre90_same_pass_dates": int(info_dict["pre90_same_pass_unique_dates"]),
        "gee_pre90_same_pass_rel_orbits": pre_orbits,
        "gee_pre90_same_rel_orbit_scenes": int(rel_info["pre90_same_rel_count"]),
        "gee_pre90_same_rel_orbit_dates": int(rel_info["pre90_same_rel_unique_dates"]),
    }


def audit_missing_weak_chip() -> Dict[str, Any]:
    """Audit exact WeaklyLabeled chip counts locally vs gs://sen1floods11 bucket & catalog CSVs."""
    local_counts: Dict[str, set[str]] = {}
    specs = [
        ("S1Weak", "_S1Weak.tif", "v1.1/data/flood_events/WeaklyLabeled/S1Weak/"),
        ("S2Weak", "_S2Weak.tif", "v1.1/data/flood_events/WeaklyLabeled/S2Weak/"),
        ("S1OtsuLabelWeak", "_S1OtsuLabelWeak.tif", "v1.1/data/flood_events/WeaklyLabeled/S1OtsuLabelWeak/"),
        ("S2IndexLabelWeak", "_S2IndexLabelWeak.tif", "v1.1/data/flood_events/WeaklyLabeled/S2IndexLabelWeak/"),
    ]
    for sub, suf, _ in specs:
        local_counts[sub] = {p.name.replace(suf, "") for p in (RAW_WEAK_DIR / sub).glob("*.tif")}

    # Query anonymous GCS bucket listing directly (with fast page_size & fields)
    client = storage.Client.create_anonymous_client()
    bucket = client.bucket("sen1floods11")

    gcs_tifs: Dict[str, set[str]] = {}
    gcs_non_tifs: Dict[str, List[str]] = {}
    for sub, suf, prefix in specs:
        tifs = set()
        non_tifs = []
        for blob in client.list_blobs(bucket, prefix=prefix, fields="items(name),nextPageToken", page_size=1000):
            if blob.name.endswith("/"):
                continue
            fname = Path(blob.name).name
            if fname.lower().endswith(".tif"):
                tifs.add(fname.replace(suf, ""))
            else:
                non_tifs.append(fname)
        gcs_tifs[sub] = tifs
        gcs_non_tifs[sub] = non_tifs
        print(f"  [GCS] {sub:18s}: {len(tifs)} .tif, {len(non_tifs)} non-tif ({non_tifs[:5]})", flush=True)

    # Also check splits blobs in gs://sen1floods11/v1.1/splits/ (skipping huge STAC catalog trees)
    split_blobs = [b.name for b in client.list_blobs(bucket, prefix="v1.1/splits/", fields="items(name),nextPageToken")]
    print(f"  [GCS] Found {len(split_blobs)} blobs under v1.1/splits/", flush=True)

    csv_chip_counts: Dict[str, Any] = {}
    weak_csv_ids: set[str] = set()
    for bname in split_blobs:
        if bname.endswith(".csv"):
            txt = bucket.blob(bname).download_as_text(timeout=30)
            lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
            csv_chip_counts[bname] = len(lines)
            if "weak" in bname.lower():
                for ln in lines:
                    first = ln.split(",")[0].strip()
                    if first.endswith("_S1Weak.tif"):
                        weak_csv_ids.add(first.replace("_S1Weak.tif", ""))
                    elif first.endswith(".tif"):
                        parts = first.split("_")
                        weak_csv_ids.add("_".join(parts[:2]))

    gcs_union = set().union(*gcs_tifs.values())
    gcs_inter = set.intersection(*gcs_tifs.values())
    local_inter = set.intersection(*local_counts.values())

    # Check Sen1Floods11_Metadata.geojson sum of train_chip across 12 locations
    meta_geo = json.loads((RAW_V1_DIR / "Sen1Floods11_Metadata.geojson").read_text(encoding="utf-8"))
    meta_train_chip_sum = sum(int(f["properties"].get("train_chip", 0)) for f in meta_geo["features"])
    meta_by_loc = {f["properties"]["location"]: int(f["properties"].get("train_chip", 0)) for f in meta_geo["features"]}

    # Compare local downloaded counts per event against metadata train_chip
    local_cat = pd.read_csv(RAW_WEAK_DIR / "weakly_labeled_catalog.csv")
    local_by_ev = local_cat["event"].value_counts().to_dict()

    per_event_diff = {}
    for loc, m_cnt in sorted(meta_by_loc.items()):
        ev_key = "Mekong" if loc == "Cambodia" else loc
        l_cnt = int(local_by_ev.get(ev_key, 0))
        per_event_diff[ev_key] = {"metadata_train_chip": m_cnt, "downloaded_weak_tifs": l_cnt, "diff": l_cnt - m_cnt}

    # Check exact missing IDs between modalities or between CSV and GCS
    missing_between_modalities = {sub: sorted(gcs_union - ids) for sub, ids in gcs_tifs.items() if gcs_union - ids}
    missing_from_local_vs_gcs = {sub: sorted(gcs_tifs[sub] - local_counts[sub]) for sub in gcs_tifs if gcs_tifs[sub] - local_counts[sub]}
    csv_minus_gcs = sorted(weak_csv_ids - gcs_inter) if weak_csv_ids else []
    gcs_minus_csv = sorted(gcs_inter - weak_csv_ids) if weak_csv_ids else []

    return {
        "metadata_geojson_train_chip_sum": meta_train_chip_sum,
        "gcs_tif_counts": {k: len(v) for k, v in gcs_tifs.items()},
        "gcs_non_tif_artifacts": gcs_non_tifs,
        "local_tif_counts": {k: len(v) for k, v in local_counts.items()},
        "gcs_union_count": len(gcs_union),
        "gcs_4mod_intersection_count": len(gcs_inter),
        "local_4mod_intersection_count": len(local_inter),
        "missing_between_gcs_modalities": missing_between_modalities,
        "missing_local_vs_gcs": missing_from_local_vs_gcs,
        "gcs_split_and_catalog_csv_line_counts": csv_chip_counts,
        "weak_csv_ids_count": len(weak_csv_ids),
        "weak_csv_minus_gcs_tifs": csv_minus_gcs[:20],
        "gcs_tifs_minus_weak_csv": gcs_minus_csv[:20],
        "per_event_metadata_vs_downloaded": per_event_diff,
    }


def main() -> int:
    t0 = time.time()
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    proj = init_ee()
    print(f"[V4-03] Initialized GEE (project={proj})")

    # 1. Missing weak chip audit
    print("[V4-03] Auditing WeaklyLabeled 4,385 vs 4,384 discrepancy against gs://sen1floods11 ...")
    weak_audit = audit_missing_weak_chip()
    (TABLES_DIR / "v4_p0_06_missing_weak_chip.json").write_text(json.dumps(weak_audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(weak_audit, indent=2))

    # 2. Per-chip geodesic area & S2 B10 verification across all 446 HandLabeled chips
    meta_geo = json.loads((RAW_V1_DIR / "Sen1Floods11_Metadata.geojson").read_text(encoding="utf-8"))
    meta_by_loc = {f["properties"]["location"]: f["properties"] for f in meta_geo["features"]}

    cat = pd.read_csv(PROC_V2_DIR / "chip_catalog_v2.csv")
    chip_geo_rows: List[Dict[str, Any]] = []
    ev_b10_stats: Dict[str, List[float]] = {}

    for _, row in cat.iterrows():
        cid = str(row["chip_id"])
        ev = str(row["event"])
        bounds = [float(row["lon_min"]), float(row["lat_min"]), float(row["lon_max"]), float(row["lat_max"])]
        gm = geodesic_box_metrics(bounds, 512, 512)
        chip_geo_rows.append({"unit_id": cid, "dataset": "Sen1Floods11", "event": ev, "split": row["split"], "width_px": 512, "height_px": 512, **gm})

        # Sample B10 from first 3 chips per event to verify L1C TOA presence
        if len(ev_b10_stats.get(ev, [])) < 3:
            s2_tif = RAW_V1_DIR / "HandLabeled" / "S2Hand" / f"{cid}_S2Hand.tif"
            with rasterio.open(s2_tif) as src:
                b10 = src.read(11).astype(np.float32)  # 1-indexed band 11 = B10
                ev_b10_stats.setdefault(ev, []).append(float(np.nanmean(b10)))

    # 3. Build unified per-event Data Lineage & Temporal Provenance table
    lineage_rows: List[Dict[str, Any]] = []
    for ev, sp in sorted(OOD_SPLIT_MAP.items(), key=lambda kv: ({"train": 0, "val": 1, "test": 2}[kv[1]], kv[0])):
        loc = EVENT_TO_META_LOC.get(ev, ev)
        props = meta_by_loc[loc]
        s1_date = props["s1_date"].replace("/", "-")
        s2_date = props["s2_date"].replace("/", "-")
        orbit = str(props["orbit"])
        rel_orbit = int(round(float(props["rel_orbit_num"])))

        sub_cat = cat[cat["event"] == ev]
        sub_geo = pd.DataFrame([r for r in chip_geo_rows if r["event"] == ev])
        ev_bounds = [
            float(sub_cat["lon_min"].min()),
            float(sub_cat["lat_min"].min()),
            float(sub_cat["lon_max"].max()),
            float(sub_cat["lat_max"].max()),
        ]
        # Query GEE on median chip bbox to avoid huge multi-swath union distortion
        rep_row = sub_cat.iloc[len(sub_cat) // 2]
        rep_bounds = [float(rep_row["lon_min"]), float(rep_row["lat_min"]), float(rep_row["lon_max"]), float(rep_row["lat_max"])]
        orb_info = query_gee_s1_orbit_audit(rep_bounds, s1_date, orbit, rel_orbit, post_window_days=(-2, 3))

        dt_s1 = pd.Timestamp(s1_date)
        dt_s2 = pd.Timestamp(s2_date)
        lineage_rows.append(
            {
                "dataset": "Sen1Floods11_HandLabeled",
                "event": ev,
                "iso_cc": props.get("ISO_CC", ""),
                "split": sp,
                "n_units": int(len(sub_cat)),
                "grid_px": "512x512",
                "s1_date": s1_date,
                "s2_date": s2_date,
                "s2_minus_s1_days": int((dt_s2 - dt_s1).days),
                "s1_pass_direction": orbit,
                "s1_rel_orbit_num": rel_orbit,
                "pre_baseline_filter_in_code": "Tier1: exact rel_orbit [-90,-10]d; Tier2: same_pass [-120,-10]d; Tier3: any [-180,-10]d",
                "s1_pre_tier1_exact_rel_orbit_frac": round(float(sub_cat["s1_pre_tier1_frac"].mean()), 4),
                "s1_pre_tier1_min_chip_frac": round(float(sub_cat["s1_pre_tier1_frac"].min()), 4),
                "gee_rep_post_rel_orbits": str(orb_info["gee_post_rel_orbits"]),
                "gee_rep_pre90_same_rel_scenes": orb_info["gee_pre90_same_rel_orbit_scenes"],
                "gee_rep_pre90_same_rel_dates": orb_info["gee_pre90_same_rel_orbit_dates"],
                "gee_rep_pre90_same_pass_scenes": orb_info["gee_pre90_same_pass_scenes"],
                "gee_rep_pre90_same_pass_rel_orbits": str(orb_info["gee_pre90_same_pass_rel_orbits"]),
                "s2_product_level": "L1C_TOA_13band (10m:B2,B3,B4,B8; 20m:B5,B6,B7,B8A,B11,B12; 60m:B1,B9,B10)",
                "s2_b10_present_mean_dn": round(float(np.mean(ev_b10_stats[ev])), 2),
                "crs": "EPSG:4326",
                "utm_epsg_rep": str(sub_geo["utm_epsg"].mode().iloc[0]),
                "mean_center_lat": round(float(sub_geo["center_lat"].mean()), 3),
                "geod_dx_m": round(float(sub_geo["geod_dx_m"].mean()), 3),
                "geod_dy_m": round(float(sub_geo["geod_dy_m"].mean()), 3),
                "geod_width_km": round(float(sub_geo["geod_width_km"].mean()), 3),
                "geod_height_km": round(float(sub_geo["geod_height_km"].mean()), 3),
                "geod_area_km2_mean": round(float(sub_geo["geod_area_km2"].mean()), 3),
                "nominal_10m_area_km2": round((512 * 10.0 / 1000.0) ** 2, 3),
                "area_ratio_geod_vs_nominal": round(float(sub_geo["geod_area_km2"].mean()) / 26.2144, 4),
                "worldcover_2021_postdates_event": bool(dt_s1 < pd.Timestamp("2021-01-01")),
                "era5_2015_2024_clim_includes_post_event": bool(dt_s1 < pd.Timestamp("2025-01-01")),
                "jrc_v14_1984_2021_postdates_event": bool(dt_s1 < pd.Timestamp("2022-01-01")),
                "valid_px_total": int(sub_cat["valid_px"].sum()),
                "water_px_total": int(sub_cat["water_px"].sum()),
                "water_frac_mean": round(float(sub_cat["water_px"].sum() / max(1, sub_cat["valid_px"].sum())), 4),
            }
        )

    # 4. Wall-to-Wall 3 continuous scenes
    w2w_cat = pd.read_csv(W2W_DIR / "wall_to_wall_catalog.csv")
    for _, srow in w2w_cat.iterrows():
        sid = str(srow["site_id"])
        with np.load(WORKSPACE_ROOT / srow["tensor_path"]) as z:
            bounds = z["bounds"].tolist()
            s1_date = str(z["s1_post_date"])
            s2_date = str(z["s2_post_date"])
            orbit = str(z["orbit"])
            s2_b10_mean = float(z["s2_post"][10].mean()) * 10000.0
            s2_ref = z["s2_ref_water"]
            s1_vm = z["s1_valid_mask"] > 0
            valid_px = int(((s2_ref >= 0) & s1_vm).sum())
            water_px = int(((s2_ref == 1) & s1_vm).sum())

        gm = geodesic_box_metrics(bounds, 2560, 2560)
        chip_geo_rows.append({"unit_id": sid, "dataset": "WallToWall", "event": sid, "split": "w2w_external", "width_px": 2560, "height_px": 2560, **gm})

        orb_info = query_gee_s1_orbit_audit(bounds, s1_date, orbit, None, post_window_days=(0, 1) if sid == "W2W_Crop_Thessaly_EMSR692" else (-1, 2))
        dt_s1 = pd.Timestamp(s1_date)
        dt_s2 = pd.Timestamp(s2_date)

        lineage_rows.append(
            {
                "dataset": "WallToWall_2560",
                "event": sid,
                "iso_cc": {"W2W_Arid_Morocco_2024": "MAR", "W2W_Crop_Thessaly_EMSR692": "GRC", "W2W_River_Guaiba_2024": "BRA"}[sid],
                "split": "w2w_external",
                "n_units": 1,
                "grid_px": "2560x2560",
                "s1_date": s1_date,
                "s2_date": s2_date,
                "s2_minus_s1_days": int((dt_s2 - dt_s1).days),
                "s1_pass_direction": orbit,
                "s1_rel_orbit_num": orb_info["gee_post_rel_orbits"][0] if orb_info["gee_post_rel_orbits"] else -1,
                "pre_baseline_filter_in_code": "W2W code filtered ONLY by orbitProperties_pass [-90,-10]d (NOT relativeOrbitNumber_start!)",
                "s1_pre_tier1_exact_rel_orbit_frac": float("nan"),
                "s1_pre_tier1_min_chip_frac": float("nan"),
                "gee_rep_post_rel_orbits": str(orb_info["gee_post_rel_orbits"]),
                "gee_rep_pre90_same_rel_scenes": orb_info["gee_pre90_same_rel_orbit_scenes"],
                "gee_rep_pre90_same_rel_dates": orb_info["gee_pre90_same_rel_orbit_dates"],
                "gee_rep_pre90_same_pass_scenes": orb_info["gee_pre90_same_pass_scenes"],
                "gee_rep_pre90_same_pass_rel_orbits": str(orb_info["gee_pre90_same_pass_rel_orbits"]),
                "s2_product_level": "COPERNICUS/S2_HARMONIZED L1C_TOA_13band (B10 present)",
                "s2_b10_present_mean_dn": round(s2_b10_mean, 2),
                "crs": "EPSG:4326 (cos(lat)-scaled dlon_px)",
                "utm_epsg_rep": gm["utm_epsg"],
                "mean_center_lat": round(gm["center_lat"], 3),
                "geod_dx_m": round(gm["geod_dx_m"], 3),
                "geod_dy_m": round(gm["geod_dy_m"], 3),
                "geod_width_km": round(gm["geod_width_km"], 3),
                "geod_height_km": round(gm["geod_height_km"], 3),
                "geod_area_km2_mean": round(gm["geod_area_km2"], 3),
                "nominal_10m_area_km2": round((2560 * 10.0 / 1000.0) ** 2, 3),
                "area_ratio_geod_vs_nominal": round(gm["geod_area_km2"] / 655.36, 4),
                "worldcover_2021_postdates_event": bool(dt_s1 < pd.Timestamp("2021-01-01")),
                "era5_2015_2024_clim_includes_post_event": bool(dt_s1 < pd.Timestamp("2025-01-01")),
                "jrc_v14_1984_2021_postdates_event": bool(dt_s1 < pd.Timestamp("2022-01-01")),
                "valid_px_total": valid_px,
                "water_px_total": water_px,
                "water_frac_mean": round(water_px / max(1, valid_px), 4),
            }
        )

    df_lineage = pd.DataFrame(lineage_rows)
    df_lineage.to_csv(TABLES_DIR / "v4_event_lineage.csv", index=False)
    df_lineage.to_csv(TABLES_DIR / "v4_p0_06_event_lineage.csv", index=False)
    pd.DataFrame(chip_geo_rows).to_csv(TABLES_DIR / "v4_p0_06_chip_geodesy.csv", index=False)

    print("\n=== P0-06 Event Lineage & Geodetic Provenance Summary ===")
    cols = [
        "event",
        "split",
        "s1_date",
        "s2_minus_s1_days",
        "s1_pass_direction",
        "s1_rel_orbit_num",
        "s1_pre_tier1_exact_rel_orbit_frac",
        "gee_rep_pre90_same_rel_dates",
        "gee_rep_pre90_same_pass_rel_orbits",
        "geod_dx_m",
        "geod_dy_m",
        "geod_area_km2_mean",
        "area_ratio_geod_vs_nominal",
    ]
    print(df_lineage[cols].to_string(index=False))
    print(f"\n[V4-03] Complete in {time.time() - t0:.1f}s -> outputs/tables/v4_event_lineage.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
