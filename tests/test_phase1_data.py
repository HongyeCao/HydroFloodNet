"""Phase 1 Data Integrity, CRS Alignment, and Strict OOD Split Test Suite."""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import stat
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import rasterio

WORKSPACE_ROOT = Path("/mnt/e/rse_hydro_flood_mapping")
RAW_DIR = WORKSPACE_ROOT / "data" / "raw"
PROCESSED_DIR = WORKSPACE_ROOT / "data" / "processed"
MANIFEST_PATH = RAW_DIR / "sha256_manifest.json"
CATALOG_PATH = PROCESSED_DIR / "chip_catalog.csv"
OOD_SPLITS_PATH = PROCESSED_DIR / "ood_splits.json"

EXPECTED_COVARIATES = [
    "elevation_m",
    "slope_deg",
    "upa_km2",
    "hand_m",
    "sm_pct",
    "sm_raw",
    "lai_m2m2",
]
VALID_D8_SET = {0, 1, 2, 4, 8, 16, 32, 64, 128}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


@pytest.fixture(scope="module")
def catalog_df() -> pd.DataFrame:
    assert CATALOG_PATH.exists(), f"Missing catalog: {CATALOG_PATH}"
    return pd.read_csv(CATALOG_PATH)


@pytest.fixture(scope="module")
def ood_splits() -> dict:
    assert OOD_SPLITS_PATH.exists(), f"Missing OOD splits JSON: {OOD_SPLITS_PATH}"
    return json.loads(OOD_SPLITS_PATH.read_text(encoding="utf-8"))


def test_raw_manifest_and_readonly_lock():
    """Verify data/raw/sha256_manifest.json completeness, digests, and read-only lock."""
    assert MANIFEST_PATH.exists() and MANIFEST_PATH.stat().st_size > 0
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    files_map = manifest["files"]
    assert manifest["file_count"] == len(files_map)
    # 446 * 4 GeoTIFFs + 1 metadata geojson + 4 split CSVs = 1789
    assert len(files_map) >= 1789, f"Expected >= 1789 raw files, found {len(files_map)}"
    assert "Sen1Floods11_Metadata.geojson" in files_map

    # Verify every file exists and matches byte size
    for rel, info in files_map.items():
        fp = RAW_DIR / rel
        assert fp.exists(), f"Manifest file missing: {fp}"
        assert fp.stat().st_size == info["bytes"], f"Size mismatch: {rel}"

    # Verify SHA-256 digests on metadata, splits, and stratified sample of GeoTIFFs
    sample_keys = [k for k in files_map if not k.endswith(".tif")]
    tif_keys = sorted(k for k in files_map if k.endswith(".tif"))
    step = max(1, len(tif_keys) // 24)
    sample_keys.extend(tif_keys[::step])

    for rel in sample_keys:
        fp = RAW_DIR / rel
        assert _sha256(fp) == files_map[rel]["sha256"], f"SHA-256 mismatch on {rel}"

    # Verify read-only lock (no write bit set for user/group/other on raw files)
    probe_file = RAW_DIR / "Sen1Floods11_Metadata.geojson"
    mode = probe_file.stat().st_mode
    has_write_bit = bool(mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
    assert not has_write_bit, f"Expected read-only lock on {probe_file}, mode={oct(mode)}"


def test_strict_event_level_ood_separation(catalog_df: pd.DataFrame, ood_splits: dict):
    """Assert strict zero-overlap event-level OOD geographic separation across train/val/test."""
    assert len(catalog_df) == 446, f"Expected 446 HandLabeled chips, got {len(catalog_df)}"
    assert catalog_df["chip_id"].nunique() == 446

    split_events: dict[str, set[str]] = {}
    split_chips: dict[str, set[str]] = {}
    for sp in ("train", "val", "test"):
        sub = catalog_df[catalog_df["split"] == sp]
        assert len(sub) > 0, f"Split '{sp}' is empty"
        ev_set = set(sub["event"].unique())
        chip_set = set(sub["chip_id"].unique())
        split_events[sp] = ev_set
        split_chips[sp] = chip_set

        # Consistency with ood_splits.json
        assert set(ood_splits["splits"][sp]["events"]) == ev_set
        assert set(ood_splits["splits"][sp]["chips"]) == chip_set
        assert ood_splits["splits"][sp]["chip_count"] == len(sub)

    # Zero event overlap across ANY pair of splits
    assert split_events["train"].isdisjoint(split_events["val"]), (
        f"Train/Val event leakage: {split_events['train'] & split_events['val']}"
    )
    assert split_events["train"].isdisjoint(split_events["test"]), (
        f"Train/Test event leakage: {split_events['train'] & split_events['test']}"
    )
    assert split_events["val"].isdisjoint(split_events["test"]), (
        f"Val/Test event leakage: {split_events['val'] & split_events['test']}"
    )

    # Zero chip overlap and complete coverage of all 11 events / 446 chips
    assert split_chips["train"].isdisjoint(split_chips["val"])
    assert split_chips["train"].isdisjoint(split_chips["test"])
    assert split_chips["val"].isdisjoint(split_chips["test"])
    assert len(split_chips["train"] | split_chips["val"] | split_chips["test"]) == 446
    assert len(split_events["train"] | split_events["val"] | split_events["test"]) == 11
    assert "Bolivia" in split_events["test"], "Bolivia official OOD event must be in test split"


def _validate_single_npz(row: dict) -> tuple[str, list[str]]:
    """Validate shapes, zero NaN/Inf, physical bounds, CRS, and transform for one chip."""
    cid = row["chip_id"]
    npz_path = PROCESSED_DIR / f"{cid}.npz"
    errs: list[str] = []
    if not npz_path.exists():
        return cid, [f"Missing NPZ: {npz_path}"]

    with np.load(npz_path) as z:
        s1 = z["s1"]
        s2 = z["s2"]
        cov = z["covariates"]
        cov_names = z["covariate_names"].tolist()
        fdir = z["flow_dir"]
        lbl = z["label"]
        jrc = z["jrc_perm_water"]
        s1_vm = z["s1_valid_mask"]
        s2_vm = z["s2_valid_mask"]
        cprob = z["s2_cloud_prob"]

        # Exact shapes
        if s1.shape != (2, 512, 512):
            errs.append(f"s1 shape {s1.shape}")
        if s2.shape != (13, 512, 512):
            errs.append(f"s2 shape {s2.shape}")
        if cov.shape != (7, 512, 512):
            errs.append(f"covariates shape {cov.shape}")
        if cov_names != EXPECTED_COVARIATES:
            errs.append(f"covariate_names {cov_names}")
        for name, a in [
            ("flow_dir", fdir),
            ("label", lbl),
            ("jrc_perm_water", jrc),
            ("s1_valid_mask", s1_vm),
            ("s2_valid_mask", s2_vm),
            ("s2_cloud_prob", cprob),
        ]:
            if a.shape != (512, 512):
                errs.append(f"{name} shape {a.shape}")

        # Zero NaN / Inf corruption
        for name, a in [("s1", s1), ("s2", s2), ("covariates", cov), ("s2_cloud_prob", cprob)]:
            if not np.isfinite(a).all():
                errs.append(f"Non-finite values in {name}")

        # Physical bounds
        if cov[1].min() < 0.0 or cov[1].max() > 90.0:
            errs.append(f"slope out of [0,90]: [{cov[1].min()}, {cov[1].max()}]")
        if cov[2].min() < 0.0:
            errs.append(f"negative upa: {cov[2].min()}")
        if cov[3].min() < 0.0:
            errs.append(f"negative hand: {cov[3].min()}")
        if cov[4].min() < 0.0 or cov[4].max() > 1.0:
            errs.append(f"sm_pct out of [0,1]: [{cov[4].min()}, {cov[4].max()}]")
        if cov[5].min() < 0.0 or cov[5].max() > 1.0:
            errs.append(f"sm_raw out of [0,1]: [{cov[5].min()}, {cov[5].max()}]")
        if cov[6].min() < 0.0 or cov[6].max() > 10.0:
            errs.append(f"lai out of [0,10]: [{cov[6].min()}, {cov[6].max()}]")
        if cprob.min() < 0.0 or cprob.max() > 1.0:
            errs.append(f"s2_cloud_prob out of [0,1]")

        # Discrete domain checks
        fdir_vals = set(np.unique(fdir).tolist())
        if not fdir_vals.issubset(VALID_D8_SET):
            errs.append(f"Invalid D8 flow_dir values: {fdir_vals - VALID_D8_SET}")
        lbl_vals = set(np.unique(lbl).tolist())
        if not lbl_vals.issubset({-1, 0, 1}):
            errs.append(f"Invalid label values: {lbl_vals}")
        if np.any((s1_vm == 0) & (lbl != -1)):
            errs.append("Invalid S1 pixels not masked to label=-1")
        jrc_vals = set(np.unique(jrc).tolist())
        if not jrc_vals.issubset({0, 1}):
            errs.append(f"Invalid jrc_perm_water values: {jrc_vals}")

        # Split & event metadata embedded inside NPZ matches catalog
        if str(z["crs"]) != "EPSG:4326":
            errs.append(f"Unexpected CRS: {z['crs']}")
        if str(z["event"]) != row["event"] or str(z["split"]) != row["split"]:
            errs.append(f"Metadata mismatch: npz=({z['event']},{z['split']}) vs cat=({row['event']},{row['split']})")

        # Exact CRS, affine transform, and bounds alignment against raw S1Hand GeoTIFF
        s1_tif = RAW_DIR / "HandLabeled" / "S1Hand" / f"{cid}_S1Hand.tif"
        with rasterio.open(s1_tif) as ds:
            if str(ds.crs) != str(z["crs"]):
                errs.append(f"CRS mismatch vs raw S1Hand: {ds.crs} != {z['crs']}")
            if not np.allclose(np.array(tuple(ds.transform)[:6]), z["transform"], atol=1e-9, rtol=0):
                errs.append("Affine transform mismatch vs raw S1Hand")
            raw_bounds = np.array([ds.bounds.left, ds.bounds.bottom, ds.bounds.right, ds.bounds.top])
            if not np.allclose(raw_bounds, z["bounds"], atol=1e-7, rtol=0):
                errs.append("Bounds mismatch vs raw S1Hand")

    return cid, errs


def test_all_446_processed_tensors_zero_nan_and_crs_aligned(catalog_df: pd.DataFrame):
    """Exhaustively validate all 446 aligned tensors for zero NaN, physical bounds, and CRS alignment."""
    rows = catalog_df.to_dict(orient="records")
    all_failures: list[tuple[str, list[str]]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for cid, errs in ex.map(_validate_single_npz, rows):
            if errs:
                all_failures.append((cid, errs))
    assert not all_failures, f"Validation failed on {len(all_failures)} chips: {all_failures[:5]}"


def test_physical_covariates_non_degenerate(catalog_df: pd.DataFrame):
    """Ensure every GEE physical covariate exhibits realistic cross-chip variance."""
    for col in [
        "mean_elev_m",
        "mean_slope_deg",
        "mean_upa_km2",
        "mean_hand_m",
        "mean_sm_pct",
        "mean_lai",
    ]:
        vals = catalog_df[col].to_numpy(dtype=np.float64)
        assert np.isfinite(vals).all(), f"Non-finite values in catalog column {col}"
        assert np.std(vals) > 1e-3, f"Degenerate zero-variance covariate column {col}"

    # Verify cross-biome contrast: e.g., Somalia/Spain vs humid tropical events
    ev_means = catalog_df.groupby("event")[["mean_lai", "mean_sm_pct", "mean_hand_m"]].mean()
    assert ev_means["mean_lai"].max() - ev_means["mean_lai"].min() > 1.0, (
        f"Expected >1.0 m2/m2 LAI contrast across biomes, got:\n{ev_means}"
    )
    assert ev_means["mean_sm_pct"].max() - ev_means["mean_sm_pct"].min() > 0.2, (
        f"Expected >0.20 SM percentile contrast across events, got:\n{ev_means}"
    )
