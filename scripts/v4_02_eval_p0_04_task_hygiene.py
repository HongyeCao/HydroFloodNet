#!/usr/bin/env python3
"""Stage V4-1 P0-04 Dual-Definition Evaluator: Total Surface Water vs. Temporary Flood-Only (E1).

Strictly uses `/home/hong1233718/miniconda3/envs/rse_flood/bin/python`.

Evaluates ALL saved 3-seed checkpoints (`V2_M0_SAR`, `D1_ResUNet_Pre`, `D2_SegFormer_B2`,
`D3_ConvNeXt_UPerNet`, `D4_RS_Foundation`, `Ours_A0..Ours_Full`) and classical/operational
baselines (`B1_Otsu_HAND`, `B2_BiTemp_CD`, `B3_CEMS_GFM`) under BOTH:
  (a) Total Surface Water IoU / F1 / Precision / Recall (all valid pixels)
  (b) Temporary Flood-Only IoU / F1 / Precision / Recall (`event water AND NOT reference permanent water`),
      testing sensitivity across:
        - `temp_jrc_occ80`: `JRC/GSW1_4/GlobalSurfaceWater` `occurrence >= 80%` excluded from scoring
        - `temp_official_perm`: Official Sen1Floods11 `JRCWaterHand` (OOD) / `gfm_ref_water` (W2W) excluded
        - `temp_jrc_occ80_no_jrc_input`: Same `JRC occurrence >= 80%` scoring with `jrc_perm_water=0`
          at inference time (zero JRC input leakage for `Ours_A2..Full` and classical baselines)
  (c) Wall-to-Wall Strict Common Valid Mask respecting Copernicus GFM exclusion & nodata (`255`) masks:
        - Reprojects raw GFM `EXCLUSION_LAYER` / `ENSEMBLE_EXCLAYER` and `ENSEMBLE_FLOOD` preserving
          `nodata=255`, defining `gfm_valid_domain = (excl_raw == 0) & (flood_raw != 255)`.
        - Scores ALL models (including `B3_CEMS_GFM` using `gfm_observed_water` for Total Water and
          `gfm_flood_mask` for Temporary Flood-Only) on the IDENTICAL common valid mask!

Outputs:
  - `data/processed_v2/jrc_occurrence_cache/{chip_id}_jrc_occ.npy` (cached uint8 0..100 GEE JRC occ)
  - `outputs/tables/v4_p0_04_ood_dual_task.csv` (per-model, per-mode, per-seed, per-event & ALL_OOD)
  - `outputs/tables/v4_p0_04_ood_dual_task_summary.csv` (3-seed Mean ± SD summary)
  - `outputs/tables/v4_p0_04_w2w_dual_task.csv` (all 3 W2W sites × full vs strict GFM common valid mask)
  - `outputs/tables/v4_p0_04_w2w_dual_task_summary.csv` (3-seed Mean ± SD W2W summary)
  - `outputs/tables/v4_p0_04_w2w_mask_diagnostics.csv` (exact pixel counts & % coverage of GFM excl/nodata/perm)
"""

from __future__ import annotations

import concurrent.futures
import json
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
import rasterio
import torch
from rasterio.io import MemoryFile
from rasterio.transform import Affine
from rasterio.warp import Resampling, reproject
from torch.utils.data import DataLoader
from tqdm import tqdm

WORKSPACE_ROOT = Path("/mnt/e/rse_hydro_flood_mapping")
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from scripts.models_v2 import COV_V2_IDX, Sen1Floods11V2Dataset
from scripts.v2_08_train_benchmark import (
    ALL_MODELS,
    CKPT_DIR,
    EVAL_CACHE_DIR,
    apply_cloud_filter,
    instantiate_model,
)
from scripts.v2_09_eval_stats_and_w2w import predict_wall_to_wall_prob

PROC_V2_DIR = WORKSPACE_ROOT / "data" / "processed_v2"
W2W_DIR = PROC_V2_DIR / "wall_to_wall"
RAW_W2W_DIR = WORKSPACE_ROOT / "data" / "raw_v2" / "wall_to_wall"
JRC_CACHE_DIR = PROC_V2_DIR / "jrc_occurrence_cache"
TABLES_DIR = WORKSPACE_ROOT / "outputs" / "tables"
CLASSICAL_JSON = TABLES_DIR / "v2_classical_baselines.json"
SEEDS = [42, 43, 44]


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
                time.sleep(min(30.0, 1.5 * (2**att) + random.uniform(0.1, 0.8)))
    raise RuntimeError(f"{label} failed: {last_exc}")


def fetch_jrc_occurrence_grid(
    cache_path: Path,
    t_arr: np.ndarray,
    H: int,
    W: int,
    crs: str = "EPSG:4326",
    label: str = "JRC",
) -> np.ndarray:
    """Fetch JRC/GSW1_4/GlobalSurfaceWater `occurrence` (0..100 uint8) on exact affine grid."""
    if cache_path.exists() and cache_path.stat().st_size > 0:
        return np.load(cache_path)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    jrc_img = ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("occurrence").unmask(0).toUint8()

    if H <= 512 and W <= 512:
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
            "crsCode": str(crs),
        }
        raw = ee_retry(
            lambda: ee.data.computePixels({"expression": jrc_img, "fileFormat": "GEO_TIFF", "grid": grid}),
            label=label,
        )
        with MemoryFile(raw) as mf:
            with mf.open() as src:
                arr = src.read(1).astype(np.uint8)
    else:
        # 2560x2560 W2W: fetch at 512x512 subtiles (25 quick single-band uint8 RPCs)
        tf = Affine(float(t_arr[0]), float(t_arr[1]), float(t_arr[2]), float(t_arr[3]), float(t_arr[4]), float(t_arr[5]))
        arr = np.zeros((H, W), dtype=np.uint8)
        tile = 512
        for r0 in range(0, H, tile):
            for c0 in range(0, W, tile):
                sub_tf = tf * Affine.translation(c0, r0)
                grid = {
                    "dimensions": {"width": tile, "height": tile},
                    "affineTransform": {
                        "scaleX": float(sub_tf.a),
                        "shearX": float(sub_tf.b),
                        "translateX": float(sub_tf.c),
                        "shearY": float(sub_tf.d),
                        "scaleY": float(sub_tf.e),
                        "translateY": float(sub_tf.f),
                    },
                    "crsCode": str(crs),
                }
                raw = ee_retry(
                    lambda g=grid: ee.data.computePixels({"expression": jrc_img, "fileFormat": "GEO_TIFF", "grid": g}),
                    label=f"{label}_{r0}_{c0}",
                )
                with MemoryFile(raw) as mf:
                    with mf.open() as src:
                        arr[r0 : r0 + tile, c0 : c0 + tile] = src.read(1).astype(np.uint8)

    tmp = cache_path.with_name(cache_path.stem + ".tmp.npy")
    np.save(tmp, arr)
    os.replace(tmp, cache_path)
    return arr


def ensure_jrc_occurrence_caches() -> tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Fetch & cache JRC occurrence (0..100) for all 113 OOD test chips & 3 W2W scenes."""
    cat = pd.read_csv(PROC_V2_DIR / "chip_catalog_v2.csv")
    test_cids = sorted(cat[cat["split"] == "test"]["chip_id"].tolist())
    w2w_cat = pd.read_csv(W2W_DIR / "wall_to_wall_catalog.csv")

    missing_chips = [cid for cid in test_cids if not (JRC_CACHE_DIR / f"{cid}_jrc_occ.npy").exists()]
    missing_w2w = [sid for sid in w2w_cat["site_id"].tolist() if not (JRC_CACHE_DIR / f"{sid}_jrc_occ.npy").exists()]

    if missing_chips or missing_w2w:
        proj = init_ee()
        print(f"[P0-04] Initialized GEE (project={proj}) to cache JRC occurrence: {len(missing_chips)} OOD chips, {len(missing_w2w)} W2W scenes")

        if missing_chips:
            def _fetch_chip(cid: str) -> Tuple[str, np.ndarray]:
                with np.load(PROC_V2_DIR / f"{cid}.npz") as z:
                    t_arr = z["transform"].astype(np.float64)
                    crs = str(z["crs"])
                arr = fetch_jrc_occurrence_grid(JRC_CACHE_DIR / f"{cid}_jrc_occ.npy", t_arr, 512, 512, crs, label=f"JRC[{cid}]")
                return cid, arr

            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
                list(tqdm(ex.map(_fetch_chip, missing_chips), total=len(missing_chips), desc="JRC Occ OOD-113"))

        for sid in missing_w2w:
            with np.load(W2W_DIR / f"{sid}.npz") as z:
                t_arr = z["transform"].astype(np.float64)
                crs = str(z["crs"])
                H, W = z["s2_ref_water"].shape
            fetch_jrc_occurrence_grid(JRC_CACHE_DIR / f"{sid}_jrc_occ.npy", t_arr, H, W, crs, label=f"JRC[{sid}]")

    ood_occ = {cid: np.load(JRC_CACHE_DIR / f"{cid}_jrc_occ.npy") for cid in test_cids}
    w2w_occ = {sid: np.load(JRC_CACHE_DIR / f"{sid}_jrc_occ.npy") for sid in w2w_cat["site_id"].tolist()}
    return ood_occ, w2w_occ


def build_strict_gfm_valid_mask(sid: str, dst_transform: Affine, H: int, W: int) -> Dict[str, np.ndarray]:
    """Reproject raw GFM GeoTIFFs preserving nodata=255 to build strict GFM valid domain mask.

    A pixel is inside the strict GFM valid domain iff:
      1. Covered by at least one GFM swath granule (`flood_raw != 255` and `excl_raw != 255`), AND
      2. NOT flagged by GFM exclusion layer (`excl_raw == 0`, i.e., not radar shadow/layover/
         urban/dense-canopy/low-sensitivity sand exclusion).
    """
    gfm_dir = RAW_W2W_DIR / sid / "gfm"
    excl_tifs = sorted(list(gfm_dir.glob("*EXCLAYER*.tif")) + list(gfm_dir.glob("*EXCLUSION_LAYER*.tif")))
    flood_tifs = sorted(gfm_dir.glob("*FLOOD*.tif"))
    refw_tifs = sorted(list(gfm_dir.glob("*REFWATER*.tif")) + list(gfm_dir.glob("*REFERENCE_WATER*.tif")))

    has_flood_obs = np.zeros((H, W), dtype=bool)
    has_excl_obs = np.zeros((H, W), dtype=bool)
    excl_flagged = np.zeros((H, W), dtype=bool)
    refw_flagged = np.zeros((H, W), dtype=bool)

    for tif in flood_tifs:
        with rasterio.open(tif) as src:
            tmp = np.full((H, W), 255, dtype=np.uint8)
            reproject(
                source=rasterio.band(src, 1),
                destination=tmp,
                src_transform=src.transform,
                src_crs=src.crs,
                dst_transform=dst_transform,
                dst_crs="EPSG:4326",
                src_nodata=255,
                dst_nodata=255,
                resampling=Resampling.nearest,
            )
            has_flood_obs |= tmp != 255

    for tif in excl_tifs:
        with rasterio.open(tif) as src:
            tmp = np.full((H, W), 255, dtype=np.uint8)
            reproject(
                source=rasterio.band(src, 1),
                destination=tmp,
                src_transform=src.transform,
                src_crs=src.crs,
                dst_transform=dst_transform,
                dst_crs="EPSG:4326",
                src_nodata=255,
                dst_nodata=255,
                resampling=Resampling.nearest,
            )
            valid_here = tmp != 255
            has_excl_obs |= valid_here
            excl_flagged |= tmp == 1

    for tif in refw_tifs:
        with rasterio.open(tif) as src:
            tmp = np.full((H, W), 255, dtype=np.uint8)
            reproject(
                source=rasterio.band(src, 1),
                destination=tmp,
                src_transform=src.transform,
                src_crs=src.crs,
                dst_transform=dst_transform,
                dst_crs="EPSG:4326",
                src_nodata=255,
                dst_nodata=255,
                resampling=Resampling.nearest,
            )
            refw_flagged |= tmp == 1

    gfm_swath_valid = has_flood_obs & has_excl_obs
    gfm_unexcluded = gfm_swath_valid & (~excl_flagged)
    return {
        "gfm_swath_valid": gfm_swath_valid,
        "gfm_excl_flagged": excl_flagged,
        "gfm_unexcluded_valid": gfm_unexcluded,
        "gfm_ref_water_raw": refw_flagged,
    }


def load_model_ckpt(mname: str, seed: int, device: torch.device) -> tuple[torch.nn.Module, Dict[str, float]]:
    ckpt_path = CKPT_DIR / f"{mname}_seed{seed}.pt"
    model = instantiate_model(mname, use_stageA=False).to(device)
    sd_dict = torch.load(ckpt_path, map_location=device, weights_only=True)["model_state"]
    if mname == "D4_RS_Foundation" and "fpn.lat.3.0.weight" in sd_dict:
        from scripts.models_v2.hydro_flood_net_v2 import FPNDecoderV2
        from scripts.models_v2.physics_gates_v2 import LayerNorm2d

        model.fpn = FPNDecoderV2([192, 256, 256, 256], dec_dim=128, dropout=0.10, use_ppm=False)

        def _swap_ln_to_gn(mod: torch.nn.Module) -> None:
            for cname, child in list(mod.named_children()):
                if isinstance(child, LayerNorm2d):
                    c = int(child.weight.shape[0])
                    g = next(g for g in (8, 4, 2, 1) if c % g == 0)
                    setattr(mod, cname, torch.nn.GroupNorm(g, c))
                else:
                    _swap_ln_to_gn(child)

        _swap_ln_to_gn(model)
        model = model.to(device)
    model.load_state_dict(sd_dict)
    model.eval()

    cal_temps = {"s1_only": 1.0, "s1_s2_cloud_filtered": 1.0}
    ev_json = EVAL_CACHE_DIR / f"{mname}_seed{seed}.json"
    if ev_json.exists():
        cal_blk = json.loads(ev_json.read_text(encoding="utf-8")).get("calibration", {})
        for mk in ("s1_only", "s1_s2_cloud_filtered"):
            if mk in cal_blk and "temperature" in cal_blk[mk]:
                cal_temps[mk] = float(cal_blk[mk]["temperature"])
    return model, cal_temps


def _counts_to_metrics(tp: int, fp: int, fn: int, tn: int) -> Dict[str, Any]:
    return {
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "pos_px": int(tp + fn),
        "valid_px": int(tp + fp + fn + tn),
        "iou": float(tp / max(1, tp + fp + fn)),
        "f1": float(2 * tp / max(1, 2 * tp + fp + fn)),
        "precision": float(tp / max(1, tp + fp)),
        "recall": float(tp / max(1, tp + fn)),
    }


def _score_mask(pred: np.ndarray, y: np.ndarray, valid: np.ndarray) -> Tuple[int, int, int, int]:
    p = pred & valid
    t = y & valid
    tp = int((p & t).sum())
    fp = int((p & (~t) & valid).sum())
    fn = int(((~p) & t).sum())
    tn = int(((~p) & (~t) & valid).sum())
    return tp, fp, fn, tn


@torch.no_grad()
def evaluate_ood_dual_task(ood_occ: Dict[str, np.ndarray], device: torch.device) -> pd.DataFrame:
    """Evaluate all models + classical baselines across 113 OOD chips under Total Water vs Temp Flood."""
    ds_test = Sen1Floods11V2Dataset(split="test", augment=False, crop_size=None)
    test_loader = DataLoader(ds_test, batch_size=4, shuffle=False, num_workers=2, pin_memory=True)

    rows: List[Dict[str, Any]] = []

    # 1. Classical baselines (both original with `| perm` and strict `no_perm_leak` without `| perm`)
    cal = json.loads(CLASSICAL_JSON.read_text(encoding="utf-8"))["calibration"]
    cat = pd.read_csv(PROC_V2_DIR / "chip_catalog_v2.csv")
    test_df = cat[cat["split"] == "test"].sort_values("chip_id")

    for variant in ["orig_with_perm_union", "no_perm_leak"]:
        acc: Dict[tuple[str, str, str], List[int]] = {}
        for _, r in test_df.iterrows():
            cid = str(r["chip_id"])
            ev = str(r["event"])
            with np.load(PROC_V2_DIR / f"{cid}.npz") as z:
                s1 = z["s1"]
                cov = z["covariates_v2"]
                lbl = z["label"]
                jrc_hand = z["jrc_perm_water"] > 0
                valid = (lbl >= 0) & (z["s1_valid_mask"] > 0)
            y = lbl == 1
            hand_ok = cov[COV_V2_IDX["hand_m"]] <= 15.0
            perm_b = jrc_hand | (cov[COV_V2_IDX["wc_perm_water"]] > 0.5)
            occ80 = ood_occ[cid] >= 80

            p_b1 = (s1[1] < cal["otsu_vh_db"]) & hand_ok
            p_b2 = ((cov[COV_V2_IDX["delta_vv"]] < cal["bitemp_dvv_db"]) | (cov[COV_V2_IDX["delta_vh"]] < cal["bitemp_dvh_db"])) & hand_ok
            if variant == "orig_with_perm_union":
                p_b1 = p_b1 | perm_b
                p_b2 = p_b2 | perm_b

            for bname, pred in [("B1_Otsu_HAND", p_b1), ("B2_BiTemp_CD", p_b2)]:
                mname = bname if variant == "orig_with_perm_union" else f"{bname}_NoPermInput"
                defs = [
                    ("total_surface_water", valid),
                    ("temp_flood_jrc_occ80", valid & (~occ80)),
                    ("temp_flood_jrc_hand", valid & (~jrc_hand)),
                ]
                for def_name, vm in defs:
                    tp, fp, fn, tn = _score_mask(pred, y, vm)
                    for scope in (ev, "ALL_OOD"):
                        key = (mname, def_name, scope)
                        if key not in acc:
                            acc[key] = [0, 0, 0, 0]
                        acc[key][0] += tp
                        acc[key][1] += fp
                        acc[key][2] += fn
                        acc[key][3] += tn

        for (mname, def_name, scope), (tp, fp, fn, tn) in sorted(acc.items()):
            rows.append(
                {
                    "model": mname,
                    "mode": "s1_only",
                    "seed": 0,
                    "jrc_input_stripped": variant == "no_perm_leak",
                    "task_def": def_name,
                    "event": scope,
                    **_counts_to_metrics(tp, fp, fn, tn),
                }
            )

    # 2. All 10 deep models × 3 seeds
    # Also test `jrc_input_stripped=True` on Ours_A2, Ours_A3, Ours_Full (the only deep models referencing jrc_perm_water)
    for mname in ALL_MODELS:
        modes = ["s1_only"] if mname == "V2_M0_SAR" else ["s1_only", "s1_s2_cloud_filtered"]
        strip_opts = [False, True] if mname in ("Ours_A2", "Ours_A3", "Ours_Full") else [False]

        for sd in SEEDS:
            model, _ = load_model_ckpt(mname, sd, device)
            for strip_jrc in strip_opts:
                for mode in modes:
                    force_s1 = mode == "s1_only"
                    acc_m: Dict[tuple[str, str], List[int]] = {}
                    for batch in test_loader:
                        b = {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
                        if not force_s1:
                            b = apply_cloud_filter(b)
                        if strip_jrc:
                            b["jrc_perm_water"] = torch.zeros_like(b["jrc_perm_water"])
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            out = model.forward_batch(b, force_s1_only=force_s1, include_teacher=False)
                        preds_np = (out["probs"].squeeze(1).float() >= 0.50).cpu().numpy()
                        lbl_np = b["label"].cpu().numpy()
                        jrc_np = batch["jrc_perm_water"].numpy() > 0

                        for i in range(preds_np.shape[0]):
                            cid = str(batch["chip_id"][i])
                            ev = str(batch["event"][i])
                            valid = lbl_np[i] >= 0
                            y = lbl_np[i] == 1
                            pred = preds_np[i]
                            occ80 = ood_occ[cid] >= 80
                            jrc_h = jrc_np[i]

                            for def_name, vm in [
                                ("total_surface_water", valid),
                                ("temp_flood_jrc_occ80", valid & (~occ80)),
                                ("temp_flood_jrc_hand", valid & (~jrc_h)),
                            ]:
                                tp, fp, fn, tn = _score_mask(pred, y, vm)
                                for scope in (ev, "ALL_OOD"):
                                    key = (def_name, scope)
                                    if key not in acc_m:
                                        acc_m[key] = [0, 0, 0, 0]
                                    acc_m[key][0] += tp
                                    acc_m[key][1] += fp
                                    acc_m[key][2] += fn
                                    acc_m[key][3] += tn

                    for (def_name, scope), (tp, fp, fn, tn) in sorted(acc_m.items()):
                        rows.append(
                            {
                                "model": mname,
                                "mode": mode,
                                "seed": sd,
                                "jrc_input_stripped": strip_jrc,
                                "task_def": def_name,
                                "event": scope,
                                **_counts_to_metrics(tp, fp, fn, tn),
                            }
                        )
            print(f"[P0-04][OOD] Finished {mname:20s} seed={sd}")
            del model
            torch.cuda.empty_cache()

    df = pd.DataFrame(rows)
    df.to_csv(TABLES_DIR / "v4_p0_04_ood_dual_task.csv", index=False)

    # 3-seed summary table
    sum_df = (
        df[df["event"] == "ALL_OOD"]
        .groupby(["mode", "model", "jrc_input_stripped", "task_def"], as_index=False)
        .agg(
            iou_mean=("iou", "mean"),
            iou_sd=("iou", "std"),
            f1_mean=("f1", "mean"),
            f1_sd=("f1", "std"),
            prec_mean=("precision", "mean"),
            rec_mean=("recall", "mean"),
            pos_px=("pos_px", "first"),
            valid_px=("valid_px", "first"),
        )
    )
    sum_df.to_csv(TABLES_DIR / "v4_p0_04_ood_dual_task_summary.csv", index=False)
    return df


@torch.no_grad()
def evaluate_w2w_dual_task(w2w_occ: Dict[str, np.ndarray], device: torch.device) -> pd.DataFrame:
    """Evaluate all models + classical + Copernicus GFM on 3 W2W sites under BOTH full scene
    AND strict GFM common valid mask (respecting GFM exclusion & nodata=255), for BOTH
    Total Surface Water and Temporary Flood-Only (JRC occ >= 80% & GFM ref water excluded)."""
    w2w_cat = pd.read_csv(W2W_DIR / "wall_to_wall_catalog.csv")
    cal = json.loads(CLASSICAL_JSON.read_text(encoding="utf-8"))["calibration"]

    # Preload W2W reference tensors and build strict GFM valid masks once
    site_data: Dict[str, Dict[str, Any]] = {}
    diag_rows: List[Dict[str, Any]] = []

    for _, srow in w2w_cat.iterrows():
        sid = str(srow["site_id"])
        with np.load(WORKSPACE_ROOT / srow["tensor_path"]) as z:
            t_arr = z["transform"].astype(np.float64)
            H, W = z["s2_ref_water"].shape
            dst_tf = Affine(t_arr[0], t_arr[1], t_arr[2], t_arr[3], t_arr[4], t_arr[5])
            gfm_dom = build_strict_gfm_valid_mask(sid, dst_tf, H, W)

            s2_ref = z["s2_ref_water"]
            emsr = z["emsr_flood_mask"]
            s1_vm = z["s1_valid_mask"] > 0
            jrc_50 = z["jrc_perm_water"] > 0
            jrc_80 = w2w_occ[sid] >= 80
            gfm_refw = (z["gfm_ref_water"] > 0) | gfm_dom["gfm_ref_water_raw"]
            gfm_fl = z["gfm_flood_mask"] > 0
            gfm_obs = z["gfm_observed_water"] > 0
            cov = z["covariates_v2"]
            s1_post = z["s1_post"]
            wc_perm = cov[COV_V2_IDX["wc_perm_water"]] > 0.5

            full_valid_s2 = (s2_ref >= 0) & s1_vm
            common_valid_s2 = full_valid_s2 & gfm_dom["gfm_unexcluded_valid"]
            common_temp_jrc80 = common_valid_s2 & (~jrc_80)
            common_temp_jrc80_gfmref = common_valid_s2 & (~jrc_80) & (~gfm_refw)
            full_temp_jrc80 = full_valid_s2 & (~jrc_80)

            has_emsr = bool((emsr >= 0).any())
            full_valid_emsr = (emsr >= 0) & s1_vm if has_emsr else np.zeros((H, W), dtype=bool)
            common_valid_emsr = full_valid_emsr & gfm_dom["gfm_unexcluded_valid"] if has_emsr else np.zeros((H, W), dtype=bool)
            common_temp_emsr = common_valid_emsr & (~jrc_80) & (~gfm_refw) if has_emsr else np.zeros((H, W), dtype=bool)

            diag_rows.append(
                {
                    "site_id": sid,
                    "total_px": H * W,
                    "full_valid_s2_pct": round(100.0 * full_valid_s2.mean(), 2),
                    "gfm_swath_valid_pct": round(100.0 * gfm_dom["gfm_swath_valid"].mean(), 2),
                    "gfm_excl_flagged_pct": round(100.0 * gfm_dom["gfm_excl_flagged"].mean(), 2),
                    "gfm_common_valid_pct": round(100.0 * common_valid_s2.mean(), 2),
                    "jrc_occ80_pct": round(100.0 * jrc_80.mean(), 2),
                    "jrc_occ50_npz_pct": round(100.0 * jrc_50.mean(), 2),
                    "gfm_ref_water_pct": round(100.0 * gfm_refw.mean(), 2),
                    "s2_total_water_in_full_pct": round(100.0 * ((s2_ref == 1) & full_valid_s2).sum() / max(1, full_valid_s2.sum()), 2),
                    "s2_temp_flood_in_full_jrc80_pct": round(100.0 * ((s2_ref == 1) & full_temp_jrc80).sum() / max(1, full_temp_jrc80.sum()), 2),
                    "s2_temp_flood_in_common_jrc80_pct": round(100.0 * ((s2_ref == 1) & common_temp_jrc80).sum() / max(1, common_temp_jrc80.sum()), 2),
                    "s2_water_lost_to_gfm_excl_pct": round(
                        100.0 * ((s2_ref == 1) & full_valid_s2 & (~gfm_dom["gfm_unexcluded_valid"])).sum() / max(1, ((s2_ref == 1) & full_valid_s2).sum()),
                        2,
                    ),
                }
            )

            site_data[sid] = {
                "tensor_path": WORKSPACE_ROOT / srow["tensor_path"],
                "biome_class": str(srow["biome_class"]),
                "s2_y": s2_ref == 1,
                "emsr_y": emsr == 1,
                "has_emsr": has_emsr,
                "s1_post": s1_post,
                "cov": cov,
                "jrc_50": jrc_50,
                "jrc_80": jrc_80,
                "wc_perm": wc_perm,
                "gfm_refw": gfm_refw,
                "gfm_fl": gfm_fl,
                "gfm_obs": gfm_obs,
                "masks": {
                    "full_total_water_s2": (full_valid_s2, s2_ref == 1, False),
                    "full_temp_flood_jrc80_s2": (full_temp_jrc80, s2_ref == 1, True),
                    "common_gfm_total_water_s2": (common_valid_s2, s2_ref == 1, False),
                    "common_gfm_temp_flood_jrc80_s2": (common_temp_jrc80, s2_ref == 1, True),
                    "common_gfm_temp_flood_strict_s2": (common_temp_jrc80_gfmref, s2_ref == 1, True),
                },
            }
            if has_emsr:
                site_data[sid]["masks"]["full_emsr"] = (full_valid_emsr, emsr == 1, True)
                site_data[sid]["masks"]["common_gfm_emsr"] = (common_valid_emsr, emsr == 1, True)
                site_data[sid]["masks"]["common_gfm_temp_emsr"] = (common_temp_emsr, emsr == 1, True)

    pd.DataFrame(diag_rows).to_csv(TABLES_DIR / "v4_p0_04_w2w_mask_diagnostics.csv", index=False)
    print("\n=== P0-04 W2W GFM Exclusion & Permanent Water Diagnostics ===")
    print(pd.DataFrame(diag_rows).to_string(index=False))

    w2w_rows: List[Dict[str, Any]] = []

    def _eval_pred_on_site(mname: str, mode: str, sd: int, sid: str, pred_total: np.ndarray, pred_temp: np.ndarray, strip_jrc: bool = False):
        sd_obj = site_data[sid]
        for task_key, (vm, y, is_temp) in sd_obj["masks"].items():
            p_use = pred_temp if is_temp else pred_total
            tp, fp, fn, tn = _score_mask(p_use, y, vm)
            w2w_rows.append(
                {
                    "site_id": sid,
                    "biome_class": sd_obj["biome_class"],
                    "model": mname,
                    "mode": mode,
                    "seed": sd,
                    "jrc_input_stripped": strip_jrc,
                    "task_def": task_key,
                    **_counts_to_metrics(tp, fp, fn, tn),
                }
            )

    # 1. Classical & GFM operational baselines on W2W
    for sid, sd_obj in site_data.items():
        s1_post = sd_obj["s1_post"]
        cov = sd_obj["cov"]
        hand_ok = cov[COV_V2_IDX["hand_m"]] <= 15.0
        perm_b = sd_obj["jrc_50"] | sd_obj["wc_perm"]

        b1_raw = (s1_post[1] < cal["otsu_vh_db"]) & hand_ok
        b2_raw = ((cov[COV_V2_IDX["delta_vv"]] < cal["bitemp_dvv_db"]) | (cov[COV_V2_IDX["delta_vh"]] < cal["bitemp_dvh_db"])) & hand_ok

        _eval_pred_on_site("B1_Otsu_HAND", "s1_only", 0, sid, b1_raw | perm_b, b1_raw, strip_jrc=False)
        _eval_pred_on_site("B2_BiTemp_CD", "s1_only", 0, sid, b2_raw | perm_b, b2_raw, strip_jrc=False)
        # For Copernicus GFM: `gfm_observed_water | gfm_flood_mask` for Total Water, and `gfm_flood_mask` for Temporary Flood!
        _eval_pred_on_site(
            "B3_CEMS_GFM",
            "s1_only",
            0,
            sid,
            sd_obj["gfm_obs"] | sd_obj["gfm_fl"],
            sd_obj["gfm_fl"],
            strip_jrc=False,
        )

    # 2. All 10 deep models × 3 seeds across all 3 W2W scenes
    for mname in ALL_MODELS:
        modes = ["s1_only"] if mname == "V2_M0_SAR" else ["s1_only", "s1_s2_cloud_filtered"]
        for sd in SEEDS:
            model, cal_temps = load_model_ckpt(mname, sd, device)
            for sid, sd_obj in site_data.items():
                with np.load(sd_obj["tensor_path"]) as z:
                    for mode in modes:
                        prob = predict_wall_to_wall_prob(
                            model,
                            z,
                            device=device,
                            force_s1_only=(mode == "s1_only"),
                            temperature=cal_temps[mode],
                        )
                        pred = prob >= 0.50
                        # Notice: on temporary-flood scoring, permanent water is already excluded from `vm`,
                        # so `pred` and `pred & ~perm` are identical inside `vm`!
                        _eval_pred_on_site(mname, mode, sd, sid, pred, pred, strip_jrc=False)

                    # Also check no-JRC-input-leakage on Ours_Full seed 42..44
                    if mname == "Ours_Full":
                        z_nojrc = {k: z[k] for k in z.files}
                        z_nojrc["jrc_perm_water"] = np.zeros_like(z["jrc_perm_water"])
                        for mode in modes:
                            prob = predict_wall_to_wall_prob(
                                model,
                                z_nojrc,
                                device=device,
                                force_s1_only=(mode == "s1_only"),
                                temperature=cal_temps[mode],
                            )
                            pred = prob >= 0.50
                            _eval_pred_on_site(mname, mode, sd, sid, pred, pred, strip_jrc=True)
            print(f"[P0-04][W2W] Finished {mname:20s} seed={sd}")
            del model
            torch.cuda.empty_cache()

    df_w2w = pd.DataFrame(w2w_rows)
    df_w2w.to_csv(TABLES_DIR / "v4_p0_04_w2w_dual_task.csv", index=False)

    sum_w2w = (
        df_w2w.groupby(["site_id", "mode", "model", "jrc_input_stripped", "task_def"], as_index=False)
        .agg(
            iou_mean=("iou", "mean"),
            iou_sd=("iou", "std"),
            f1_mean=("f1", "mean"),
            prec_mean=("precision", "mean"),
            rec_mean=("recall", "mean"),
            pos_px=("pos_px", "first"),
            valid_px=("valid_px", "first"),
        )
    )
    sum_w2w.to_csv(TABLES_DIR / "v4_p0_04_w2w_dual_task_summary.csv", index=False)
    return df_w2w


def main() -> int:
    t0 = time.time()
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[V4-02] P0-04 Dual-Definition Task Hygiene Evaluator on device={device}")

    ood_occ, w2w_occ = ensure_jrc_occurrence_caches()
    df_ood = evaluate_ood_dual_task(ood_occ, device)
    df_w2w = evaluate_w2w_dual_task(w2w_occ, device)

    print("\n=== P0-04 OOD-113 Summary (ALL_OOD, Total Water vs Temp Flood JRC>=80%, 3-Seed Mean) ===")
    s_ood = pd.read_csv(TABLES_DIR / "v4_p0_04_ood_dual_task_summary.csv")
    sub = s_ood[(s_ood["task_def"].isin(["total_surface_water", "temp_flood_jrc_occ80"])) & (~s_ood["jrc_input_stripped"])]
    piv = sub.pivot(index=["mode", "model"], columns="task_def", values=["iou_mean", "f1_mean", "rec_mean", "prec_mean"])
    print(piv.round(4).to_string())

    print("\n=== P0-04 W2W Summary (s1_only, Full vs Strict GFM Common Valid Mask) ===")
    s_w2w = pd.read_csv(TABLES_DIR / "v4_p0_04_w2w_dual_task_summary.csv")
    sub_w = s_w2w[
        (s_w2w["mode"] == "s1_only")
        & (~s_w2w["jrc_input_stripped"])
        & (s_w2w["task_def"].isin(["full_total_water_s2", "common_gfm_total_water_s2", "common_gfm_temp_flood_jrc80_s2", "common_gfm_temp_flood_strict_s2"]))
    ]
    piv_w = sub_w.pivot(index=["site_id", "model"], columns="task_def", values="iou_mean")
    print(piv_w.round(4).to_string())

    print(f"\n[V4-02] Complete in {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
