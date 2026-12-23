#!/usr/bin/env python3
"""Stage V2-1 Verification Gate: Comprehensive Data Integrity, Spatial Variance & OOD Audit Tests.

Run strictly with:
  /home/hong1233718/miniconda3/envs/rse_flood/bin/python -m pytest tests/test_v2_data.py -v
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import rasterio

WORKSPACE_ROOT = Path("/mnt/e/rse_hydro_flood_mapping")
DEDICATED_PYTHON = Path("/home/hong1233718/miniconda3/envs/rse_flood/bin/python")

RAW_V1_DIR = WORKSPACE_ROOT / "data" / "raw"
RAW_V2_DIR = WORKSPACE_ROOT / "data" / "raw_v2"
WEAK_DIR = RAW_V2_DIR / "weakly_labeled"
PROC_V1_DIR = WORKSPACE_ROOT / "data" / "processed"
PROC_V2_DIR = WORKSPACE_ROOT / "data" / "processed_v2"
W2W_DIR = PROC_V2_DIR / "wall_to_wall"

EXPECTED_SPATIAL_CHANNELS = [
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
EXPECTED_HYDRO_SCALARS = [
    "precip_7d_mm",
    "sm_pct_scalar",
    "sm_raw_scalar",
    "sm_anom_z",
]
VALID_D8_CODES = {0, 1, 2, 4, 8, 16, 32, 64, 128}
FORBIDDEN_PRETRAIN_EVENTS = {"Bolivia", "Somalia", "Spain", "Sri-Lanka", "Pakistan", "Mekong"}


def test_dedicated_rse_flood_interpreter():
    assert Path(sys.executable).resolve() == DEDICATED_PYTHON.resolve(), (
        f"Expected {DEDICATED_PYTHON}, got {sys.executable}"
    )


def test_v1_raw_locked_and_v2_manifest_present():
    v1_manifest = RAW_V1_DIR / "sha256_manifest.json"
    assert v1_manifest.exists(), "v1 sha256_manifest.json missing"
    assert not os.access(v1_manifest, os.W_OK), "data/raw/ must remain read-only locked"

    v2_manifest = RAW_V2_DIR / "sha256_manifest.json"
    assert v2_manifest.exists(), "data/raw_v2/sha256_manifest.json missing"
    m = json.loads(v2_manifest.read_text(encoding="utf-8"))
    assert m["file_count"] >= 17536, f"Expected >= 17,536 tracked raw_v2 files, got {m['file_count']}"
    assert len(m["files"]) == m["file_count"]


def test_handlabeled_v2_parity_and_ood_separation():
    cat_v1 = pd.read_csv(PROC_V1_DIR / "chip_catalog.csv")
    cat_v2 = pd.read_csv(PROC_V2_DIR / "chip_catalog_v2.csv")
    splits_v2 = json.loads((PROC_V2_DIR / "ood_splits_v2.json").read_text(encoding="utf-8"))

    assert len(cat_v2) == 446, f"Expected 446 v2 HandLabeled chips, got {len(cat_v2)}"
    assert set(cat_v2["chip_id"]) == set(cat_v1["chip_id"]), "v2 chip IDs do not match v1 1:1"

    npz_files = sorted(PROC_V2_DIR.glob("*.npz"))
    assert len(npz_files) == 446, f"Expected 446 .npz files in data/processed_v2, got {len(npz_files)}"

    # Strict OOD geographic separation (zero event overlap across train/val/test)
    train_ev = set(splits_v2["splits"]["train"]["events"])
    val_ev = set(splits_v2["splits"]["val"]["events"])
    test_ev = set(splits_v2["splits"]["test"]["events"])
    assert train_ev.isdisjoint(val_ev), f"Train/Val event leakage: {train_ev & val_ev}"
    assert train_ev.isdisjoint(test_ev), f"Train/Test event leakage: {train_ev & test_ev}"
    assert val_ev.isdisjoint(test_ev), f"Val/Test event leakage: {val_ev & test_ev}"
    assert len(train_ev | val_ev | test_ev) == 11
    assert splits_v2["splits"]["train"]["chip_count"] == 275
    assert splits_v2["splits"]["val"]["chip_count"] == 58
    assert splits_v2["splits"]["test"]["chip_count"] == 113


def test_handlabeled_v2_zero_nan_and_spatial_variance_all_446():
    npz_files = sorted(PROC_V2_DIR.glob("*.npz"))
    assert len(npz_files) == 446

    stds_by_ch: dict[str, list[float]] = {name: [] for name in EXPECTED_SPATIAL_CHANNELS}
    s1_has_valid: list[bool] = []
    wc_unique_counts: list[int] = []
    hydro_rows: list[np.ndarray] = []

    for p in npz_files:
        with np.load(p) as z:
            cov = z["covariates_v2"]
            cov_names = [str(x) for x in z["covariate_v2_names"].tolist()]
            hs = z["hydro_scalars"]
            hs_names = [str(x) for x in z["hydro_scalar_names"].tolist()]
            wc = z["worldcover"]
            s1 = z["s1"]
            s2 = z["s2"]
            fdir = z["flow_dir"]
            lbl = z["label"]
            s1_vm = z["s1_valid_mask"]

            assert cov.shape == (15, 512, 512), f"Bad covariates_v2 shape on {p.name}: {cov.shape}"
            assert cov_names == EXPECTED_SPATIAL_CHANNELS
            assert hs.shape == (4,), f"hydro_scalars must be 1D (4,), got {hs.shape} on {p.name}"
            assert hs_names == EXPECTED_HYDRO_SCALARS
            assert wc.shape == (512, 512) and wc.dtype == np.uint8
            assert s1.shape == (2, 512, 512) and s2.shape == (13, 512, 512)

            # Zero NaN / Inf across ALL tensors
            for k, arr in [("s1", s1), ("s2", s2), ("covariates_v2", cov), ("hydro_scalars", hs)]:
                assert np.isfinite(arr).all(), f"Non-finite values in {k} for {p.name}"

            # Physical ranges
            assert cov[0].min() >= -50.0 and cov[0].max() <= 10.0, f"s1_pre_vv out of range on {p.name}"
            assert cov[1].min() >= -50.0 and cov[1].max() <= 10.0, f"s1_pre_vh out of range on {p.name}"
            assert cov[2].min() >= -40.0 and cov[2].max() <= 40.0, f"delta_vv out of range on {p.name}"
            assert cov[3].min() >= -40.0 and cov[3].max() <= 40.0, f"delta_vh out of range on {p.name}"
            assert cov[4].min() >= 15.0 and cov[4].max() <= 55.0, f"s1_angle out of range on {p.name}"
            assert cov[5].min() >= -1.0 and cov[5].max() <= 1.0, f"ndvi_pre out of range on {p.name}"
            assert hs[0] >= 0.0, f"Negative precip_7d_mm on {p.name}"
            assert 0.0 <= hs[1] <= 1.0, f"sm_pct_scalar out of [0,1] on {p.name}"
            assert set(np.unique(fdir).tolist()).issubset(VALID_D8_CODES)
            assert set(np.unique(lbl).tolist()).issubset({-1, 0, 1})

            for i, name in enumerate(EXPECTED_SPATIAL_CHANNELS):
                stds_by_ch[name].append(float(cov[i].std()))
            s1_has_valid.append(bool(s1_vm.sum() > 0))
            wc_unique_counts.append(int(len(np.unique(wc))))
            hydro_rows.append(hs.copy())

    s1_valid_arr = np.array(s1_has_valid, dtype=bool)
    assert int(s1_valid_arr.sum()) >= 445, f"Too few S1-valid chips: {s1_valid_arr.sum()}/446"

    # Non-degenerate within-chip spatial variance on ALL continuous 10m-30m physical layers
    for ch, min_med_std, require_s1_valid in [
        ("s1_pre_vv", 0.8, False),
        ("s1_pre_vh", 0.8, False),
        ("delta_vv", 0.8, True),
        ("delta_vh", 0.8, True),
        ("ndvi_pre", 0.02, False),
        ("elevation_m", 0.5, False),
        ("slope_deg", 0.2, False),
        ("hand_m", 0.5, False),
    ]:
        arr = np.array(stds_by_ch[ch])
        check_arr = arr[s1_valid_arr] if require_s1_valid else arr
        n_const = int((check_arr == 0.0).sum())
        med_std = float(np.median(check_arr))
        assert n_const == 0, f"{ch} has {n_const}/{len(check_arr)} strictly constant chips!"
        assert med_std >= min_med_std, f"{ch} median within-chip std {med_std:.4f} < {min_med_std}"

    # WorldCover spatial richness
    assert float(np.median(wc_unique_counts)) >= 3.0, (
        f"WorldCover median unique classes/chip too low: {np.median(wc_unique_counts)}"
    )

    # Hydrometeorology scalars vary meaningfully across events/chips
    hydro_mat = np.stack(hydro_rows, axis=0)
    assert float(hydro_mat[:, 0].std()) > 10.0, "precip_7d_mm lacks between-event variance"
    assert float(hydro_mat[:, 1].std()) > 0.10, "sm_pct_scalar lacks between-event variance"
    assert float(hydro_mat[:, 3].std()) > 0.30, "sm_anom_z lacks between-event variance"


def test_weakly_labeled_completeness_and_ood_isolation():
    cat_path = WEAK_DIR / "weakly_labeled_catalog.csv"
    assert cat_path.exists(), f"Missing {cat_path}"
    df = pd.read_csv(cat_path)
    assert len(df) >= 4380, f"Expected >= 4,380 WeaklyLabeled chips, got {len(df)}"

    # Verify strict OOD hygiene: pretrain_eligible MUST contain ZERO val/test events
    pretrain_events = set(df[df["pretrain_eligible"]]["event"].unique())
    leakage = pretrain_events & FORBIDDEN_PRETRAIN_EVENTS
    assert not leakage, f"OOD leakage in WeaklyLabeled pretrain_eligible events: {leakage}"
    assert int(df["pretrain_eligible"].sum()) >= 1500, "Too few pretrain-eligible WeaklyLabeled chips"

    # Spot-check 22 GeoTIFF quadruplets (2 per event) for readability and non-corrupt headers
    sample_df = df.groupby("event").head(2)
    for _, row in sample_df.iterrows():
        for col in ["s1_path", "s2_path", "s1_otsu_label_path", "s2_index_label_path"]:
            p = WORKSPACE_ROOT / row[col]
            assert p.exists() and p.stat().st_size > 0, f"Missing weak file {p}"
            with rasterio.open(p) as ds:
                assert ds.width == 512 and ds.height == 512, f"Unexpected shape in {p}"


def test_wall_to_wall_floodplains_integrity_and_ood():
    cat_path = W2W_DIR / "wall_to_wall_catalog.csv"
    assert cat_path.exists(), f"Missing {cat_path}"
    w2w_df = pd.read_csv(cat_path)
    assert len(w2w_df) == 3, f"Expected exactly 3 wall-to-wall floodplains, got {len(w2w_df)}"

    biomes = set(w2w_df["biome_class"].tolist())
    assert biomes == {"arid_semiarid", "vegetated_cropland", "major_river_floodplain"}, (
        f"Unexpected biome set: {biomes}"
    )

    # Check strict geographic disjointness from all Sen1Floods11 train chips
    train_cat = pd.read_csv(PROC_V2_DIR / "chip_catalog_v2.csv")
    train_cat = train_cat[train_cat["split"] == "train"]

    for _, row in w2w_df.iterrows():
        sid = str(row["site_id"])
        assert float(row["width_km"]) >= 25.0, f"{sid} width {row['width_km']} km < 25 km"
        assert float(row["height_km"]) >= 25.0, f"{sid} height {row['height_km']} km < 25 km"

        # Spatial disjointness vs all train chips
        lon0, lat0, lon1, lat1 = row["lon_min"], row["lat_min"], row["lon_max"], row["lat_max"]
        overlaps = train_cat[
            (train_cat["lon_max"] > lon0)
            & (train_cat["lon_min"] < lon1)
            & (train_cat["lat_max"] > lat0)
            & (train_cat["lat_min"] < lat1)
        ]
        assert len(overlaps) == 0, f"Wall-to-wall site {sid} overlaps {len(overlaps)} train chips!"

        npz_path = WORKSPACE_ROOT / row["tensor_path"]
        assert npz_path.exists(), f"Missing wall-to-wall tensor {npz_path}"
        with np.load(npz_path) as z:
            s1_post = z["s1_post"]
            s2_post = z["s2_post"]
            cov = z["covariates_v2"]
            hs = z["hydro_scalars"]
            wc = z["worldcover"]
            fdir = z["flow_dir"]
            gfm = z["gfm_flood_mask"]
            s2_ref = z["s2_ref_water"]

            H, W = s1_post.shape[1], s1_post.shape[2]
            assert H >= 2500 and W >= 2500, f"{sid} grid {H}x{W} < 2500x2500"
            assert cov.shape == (15, H, W)
            assert s2_post.shape[1:] == (H, W)
            assert wc.shape == (H, W) and fdir.shape == (H, W)
            assert gfm.shape == (H, W) and s2_ref.shape == (H, W)

            for k, arr in [
                ("s1_post", s1_post),
                ("s2_post", s2_post),
                ("covariates_v2", cov),
                ("hydro_scalars", hs),
            ]:
                assert np.isfinite(arr).all(), f"Non-finite values in {k} on W2W site {sid}"

            # Non-degenerate spatial variance on key 10m-30m layers
            # Note: hyper-arid bare Sahara desert (99.9% bare soil) naturally has small but non-zero NDVI std (~0.0056)
            ndvi_min_std = 0.003 if row["biome_class"] == "arid_semiarid" else 0.02
            for idx, name, min_std in [
                (0, "s1_pre_vv", 0.8),
                (2, "delta_vv", 0.8),
                (5, "ndvi_pre", ndvi_min_std),
                (11, "elevation_m", 0.5),
            ]:
                st = float(cov[idx].std())
                assert st >= min_std, f"W2W {sid} {name} std={st:.4f} < {min_std}"

            # Real flood presence in operational GFM and optical S2 reference
            gfm_frac = float((gfm == 1).mean())
            s2_frac = float((s2_ref == 1).mean())
            assert 0.002 <= gfm_frac <= 0.85, f"W2W {sid} abnormal GFM flood frac {gfm_frac:.4f}"
            assert 0.002 <= s2_frac <= 0.85, f"W2W {sid} abnormal S2 ref water frac {s2_frac:.4f}"
