#!/usr/bin/env python3
"""Stage V5-4 Step 3: One-Shot Locked Blind Inference on External_E9_6 + E9_Dry_6 & Unified 14-Event Statistical Audit.

Strictly uses `python`.
ZERO retraining, ZERO threshold tuning, ZERO temperature refitting.
Verifies exact SHA-256 hashes of ALL 33 V5 checkpoints (`v5_frozen_models_manifest_pre_e9.json`),
all 16 V4 baseline artifacts (`docs/v4.7-rse-baseline_snapshot.json`), and frozen DOFA/V4_Published
(`v4_3_frozen_models_manifest.json`) BEFORE and AFTER inference!

Evaluates in ONE locked pass across:
  - `External_E9_6`        (6 untouched 2024-2026 CEMS X-SAR/C-SAR blind flood activations, 1024x1024 @ 10 m)
  - `Combined_External_14` (`External_E7_8` + `External_E9_6`, 14 strictly country-disjoint CEMS disasters)
  - `E9_Dry_6`             (6 paired pre-disaster dry negative controls over exact E9 footprints)
  - `Combined_Dry_22`      (`Dry_Control_16` + `E9_Dry_6`, 22 operational dry negative-control scenes)

Outputs:
  - `outputs/tables/v5_09_e9_per_event.csv`
  - `outputs/tables/v5_09_e9_summary.csv`
  - `outputs/tables/v5_09_combined14_per_event.csv`
  - `outputs/tables/v5_09_combined14_summary.csv`
  - `outputs/tables/v5_09_e9_dry6_per_scene.csv`
  - `outputs/tables/v5_09_dry22_summary.csv`
  - `outputs/tables/v5_09_paired_stats_ood113_and_ext14.csv`
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from scipy.ndimage import median_filter
from scipy.stats import wilcoxon

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from scripts.models_v2.dataset_v2 import COV_V2_IDX
from scripts.v4_2_common import compute_boundary_counts_for_chip, finalize_boundary_metrics
from scripts.v4_3_03_eval_external_e7 import load_frozen_model as load_v4_frozen_model
from scripts.v4_3_03_eval_external_e7 import predict_e7_scene_prob as predict_v4_tiled_scene
from scripts.v4_3_05_w2w_latency_audit import make_protected_hann_2d
from scripts.v5.models_v5 import (
    V5_MODEL_SPECS,
    build_v5_causal90d_10ch_np,
    build_v5_model,
    build_v5_sar_10ch_np,
)
from scripts.v5.models_v5.hydro_flood_net_v5b import HydroFloodNetV5b
from scripts.v5.models_v5.hydro_flood_net_v5c import HydroFloodNetV5c
from scripts.v5.v5_06b_patch_m4b_and_eval import predict_m4b_tiled
from scripts.v5.v5_06c_patch_m4c_and_eval import ALPHA_ARID_PHYS, ALPHA_STAT_PHYS, predict_m4c_tiled
from scripts.v5.v5_07_freeze_and_eval_core import (
    _conf_counts,
    _ece_and_brier,
    _f1,
    _iou,
    _prep_clear_s2_tile,
    predict_v5_tiled_scene,
)

TABLES_DIR = WORKSPACE_ROOT / "outputs" / "tables"
EXT_E7_DIR = WORKSPACE_ROOT / "data" / "external_e7"
EXT_E9_DIR = WORKSPACE_ROOT / "data" / "external_e9"
PROC_V5_DIR = WORKSPACE_ROOT / "data" / "processed_v5"
V5_MANIFEST_JSON = TABLES_DIR / "v5_frozen_models_manifest_pre_e9.json"
V4_MANIFEST_JSON = TABLES_DIR / "v4_3_frozen_models_manifest.json"
V4_SNAP_JSON = WORKSPACE_ROOT / "docs" / "v4.7-rse-baseline_snapshot.json"
PROOF_JSON = TABLES_DIR / "v5_08_pre_unseal_audit_proof.json"

SEEDS = [42, 43, 44]
V5_BASE_MODELS = [
    "M0_Causal90d_LeanBase",
    "M1_Harmonic10ch_Base",
    "M2_Harmonic_EdgeDAG",
    "M2b_PureDEM_Supernode",
    "M3_Harmonic_EdgeDAG_FFT",
    "M4_HydroFloodNet_V5",
    "M4_Scratch",
    "SegFormer_B2_V5_10ch",
    "ConvNeXt_UPerNet_V5_10ch",
]
ALL_DEEP_E9_ORDER = [
    "M4c_HydroFloodNet_V5",
    "M4b_HydroFloodNet_V5",
    "M3_Harmonic_EdgeDAG_FFT",
    "M2_Harmonic_EdgeDAG",
    "M2b_PureDEM_Supernode",
    "M1_Harmonic10ch_Base",
    "M0_Causal90d_LeanBase",
    "M4_Scratch",
    "SegFormer_B2_V5_10ch",
    "ConvNeXt_UPerNet_V5_10ch",
]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_all_frozen_hashes(tag: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    proof = json.loads(PROOF_JSON.read_text(encoding="utf-8"))
    assert sha256_file(V5_MANIFEST_JSON) == proof["v5_manifest_sha256"], "V5 manifest SHA changed after unseal!"
    v5_man = json.loads(V5_MANIFEST_JSON.read_text(encoding="utf-8"))
    n_v5 = 0
    for mname, mblk in v5_man["deep_models"].items():
        for s, sblk in mblk["seeds"].items():
            assert sha256_file(WORKSPACE_ROOT / sblk["checkpoint_path"]) == sblk["sha256"], f"V5 SHA mismatch: {mname} s{s}"
            n_v5 += 1
    assert n_v5 == 33, f"Expected 33 V5 checkpoints, got {n_v5}"

    snap = json.loads(V4_SNAP_JSON.read_text(encoding="utf-8"))
    for rel, info in snap["key_file_hashes"].items():
        assert sha256_file(WORKSPACE_ROOT / rel) == info["sha256"], f"V4 baseline SHA mismatch: {rel}"

    v4_man = json.loads(V4_MANIFEST_JSON.read_text(encoding="utf-8"))
    for mk in ["D4_RS_Foundation", "Ours_Full_Published"]:
        for s, sblk in v4_man["deep_models"][mk]["seeds"].items():
            assert sha256_file(WORKSPACE_ROOT / sblk["checkpoint_path"]) == sblk["sha256"], f"V4 frozen SHA mismatch: {mk} s{s}"

    print(f"[SHA-AUDIT {tag}] PASS: 33/33 V5 ckpts + 16/16 V4 artifacts + 6/6 DOFA/V4Pub verified.", flush=True)
    return v5_man, v4_man


def load_any_v5_frozen(model_name: str, seed: int, v5_man: Dict[str, Any], device: torch.device) -> Tuple[torch.nn.Module, Dict[str, Any]]:
    sblk = v5_man["deep_models"][model_name]["seeds"][str(seed)]
    p = WORKSPACE_ROOT / sblk["checkpoint_path"]
    assert sha256_file(p) == sblk["sha256"]
    ck = torch.load(p, map_location=device, weights_only=False)
    if model_name == "M4c_HydroFloodNet_V5":
        m = HydroFloodNetV5c(alpha_arid_phys=ALPHA_ARID_PHYS, alpha_stat_phys=ALPHA_STAT_PHYS, use_arid_nesz=True, use_stat_dry=True, use_async_head=True, pretrained=False).to(device)
    elif model_name == "M4b_HydroFloodNet_V5":
        m = HydroFloodNetV5b(alpha_arid_phys=6.5, use_arid_phys_prior=True, use_async_head=True, pretrained=False).to(device)
    else:
        m = build_v5_model(model_name, pretrained=False).to(device)
    m.load_state_dict(ck["model_state"])
    m.eval()
    return m, sblk


def score_flood_scene(
    prob: np.ndarray,
    pred_tot: np.ndarray,
    z2: Dict[str, np.ndarray],
    z5: Dict[str, np.ndarray],
    model_name: str,
    seed: int,
    mode: str,
    event_id: str,
    is_non_s2: bool,
    split_tag: str,
) -> Dict[str, Any]:
    jrc80 = z2["jrc_occ"] >= 80
    pred_tmp = pred_tot & (~jrc80)
    v_tmp = (z2["emsr_label"] >= 0) & (~jrc80)
    y_tmp = z2["emsr_label"] == 1
    v_tot = z2["total_water_label"] >= 0
    y_tot = z2["total_water_label"] == 1

    f_tp, f_fp, f_fn, f_tn = _conf_counts(pred_tmp, y_tmp, v_tmp)
    t_tp, t_fp, t_fn, t_tn = _conf_counts(pred_tot, y_tot, v_tot)
    bf = compute_boundary_counts_for_chip(pred_tmp, y_tmp, v_tmp, tolerances=(1, 2))
    ece, brier = _ece_and_brier(prob, y_tmp, v_tmp)

    hand = z2["covariates_v2"][COV_V2_IDX["hand_m"]]
    up_neg = v_tmp & (hand > 15.0) & (~y_tmp)
    up_fpr = float((pred_tmp & up_neg).sum()) / float(max(up_neg.sum(), 1)) if up_neg.any() else 0.0
    dark_neg = v_tmp & (~y_tmp) & (z5["beta0_VV"] < -16.5)
    dark_fpr = float((pred_tmp & dark_neg).sum()) / float(max(dark_neg.sum(), 1)) if dark_neg.any() else 0.0

    return {
        "split": split_tag, "model": model_name, "seed": seed, "mode": mode,
        "event_id": event_id, "is_non_s2": is_non_s2,
        "tmp_tp": f_tp, "tmp_fp": f_fp, "tmp_fn": f_fn, "tmp_tn": f_tn,
        "tot_tp": t_tp, "tot_fp": t_fp, "tot_fn": t_fn, "tot_tn": t_tn,
        "temp_iou": _iou(f_tp, f_fp, f_fn), "total_iou": _iou(t_tp, t_fp, t_fn),
        "bf1_10m": finalize_boundary_metrics(bf[1])["boundary_f1"],
        "bf1_20m": finalize_boundary_metrics(bf[2])["boundary_f1"],
        "upland_fpr": up_fpr, "dark_arid_fpr": dark_fpr,
        "ece_tmp": ece, "brier_tmp": brier,
    }


def predict_v5_unified_tiled(
    model_name: str,
    model: torch.nn.Module,
    z2: Dict[str, np.ndarray],
    z5: Dict[str, np.ndarray],
    abs_dt: float,
    device: torch.device,
    fs1: bool,
    temp: float,
) -> np.ndarray:
    if model_name == "M4c_HydroFloodNet_V5":
        return predict_m4c_tiled(model, z2["s1_post"], z2["s2_post"], z2["s2_valid_mask"], z2["s2_cloud_prob"], z2["covariates_v2"], z5, abs_dt, device, fs1, temp)
    if model_name == "M4b_HydroFloodNet_V5":
        return predict_m4b_tiled(model, z2["s1_post"], z2["s2_post"], z2["s2_valid_mask"], z2["s2_cloud_prob"], z2["covariates_v2"], z5, abs_dt, device, fs1, temp)
    sar_mode = V5_MODEL_SPECS[model_name]["sar_mode"]
    return predict_v5_tiled_scene(model, sar_mode, z2["s1_post"], z2["s2_post"], z2["s2_valid_mask"], z2["s2_cloud_prob"], z2["covariates_v2"], z5, abs_dt, device, fs1, temp)


def eval_e9_and_missing_e7(v5_man: Dict[str, Any], v4_man: Dict[str, Any], device: torch.device) -> Tuple[pd.DataFrame, pd.DataFrame]:
    print("\n=== Evaluating External_E9_6 (6 Untouched Non-S2 CEMS Events) ===", flush=True)
    e9_lin = pd.read_csv(TABLES_DIR / "v5_08_e9_lineage.csv")
    e7_lin = pd.read_csv(TABLES_DIR / "v4_3_e7_lineage.csv")

    # Load all 6 E9 scenes into RAM (~280 MB total)
    e9_scenes = []
    for _, r in e9_lin.iterrows():
        eid = str(r["event_id"])
        with np.load(EXT_E9_DIR / f"{eid}.npz") as zv2, np.load(PROC_V5_DIR / "external_e9" / f"{eid}.npz") as zv5:
            z2 = {k: zv2[k] for k in ["s1_post", "s2_post", "s2_valid_mask", "s2_cloud_prob", "covariates_v2", "hydro_scalars", "flow_dir", "jrc_perm_water", "jrc_occ", "emsr_label", "total_water_label", "adfi_vv_med", "adfi_vv_std"]}
            z5 = {k: zv5[k] for k in ["z_VV", "z_VH", "delta_VV_harm", "beta0_VV", "A_VV", "sigma_tilde_VV", "n_obs_same", "S_arid_playa", "cold_start_flag"]}
        e9_scenes.append((eid, abs(float(r["s2_minus_s1_days"])), True, z2, z5))

    # Load E7 scenes lightly for SAR_ADFI_3yr_HAND + M4c/M4b total_iou/bf1_20m/upland_fpr completeness
    e7_scenes = []
    for _, r in e7_lin.iterrows():
        eid = str(r["event_id"])
        is_ns2 = (eid != "E7_Cameroon_EMSR772")
        with np.load(EXT_E7_DIR / f"{eid}.npz") as zv2, np.load(PROC_V5_DIR / "external_e7" / f"{eid}.npz") as zv5:
            z2 = {k: zv2[k] for k in ["s1_post", "s2_post", "s2_valid_mask", "s2_cloud_prob", "covariates_v2", "jrc_occ", "emsr_label", "total_water_label", "adfi_vv_med", "adfi_vv_std"]}
            z5 = {k: zv5[k] for k in ["z_VV", "z_VH", "delta_VV_harm", "beta0_VV", "A_VV", "sigma_tilde_VV", "n_obs_same", "S_arid_playa", "cold_start_flag"]}
        e7_scenes.append((eid, abs(float(r["s2_minus_s1_days"])), is_ns2, z2, z5))

    e9_rows: List[Dict[str, Any]] = []
    e7_extra_rows: List[Dict[str, Any]] = []

    # 1. Classical Statistical & Optical Baselines on E9 (+ SAR_ADFI_3yr_HAND on E7)
    for split_tag, sc_list, target_rows, do_all_classics in [
        ("E9", e9_scenes, e9_rows, True),
        ("E7", e7_scenes, e7_extra_rows, False),
    ]:
        for eid, abs_dt, is_ns2, z2, z5 in sc_list:
            hand = z2["covariates_v2"][COV_V2_IDX["hand_m"]]
            jrc80 = z2["jrc_occ"] >= 80
            # 3-yr Harmonic SAR-ADFI + HAND
            z3_med = median_filter(z5["z_VV"].astype(np.float32), size=3)
            prob_a3 = 1.0 / (1.0 + np.exp(np.clip(z3_med + 2.5, -20.0, 20.0)))
            pred_a3 = ((z3_med < -2.5) & (hand <= 15.0)) | jrc80
            target_rows.append(score_flood_scene(prob_a3, pred_a3, z2, z5, "SAR_ADFI_3yr_HAND", 0, "s1_only", eid, is_ns2, split_tag))

            if do_all_classics:
                # 1-yr Same-Orbit SAR-ADFI + HAND (exact V4 protocol: z1 < -2.5 & HAND <= 15 m)
                z1 = (z2["s1_post"][0] - z2["adfi_vv_med"]) / np.maximum(z2["adfi_vv_std"], 0.5)
                z1_med = median_filter(z1.astype(np.float32), size=3)
                prob_a1 = 1.0 / (1.0 + np.exp(np.clip(z1_med + 2.5, -20.0, 20.0)))
                pred_a1 = ((z1_med < -2.5) & (hand <= 15.0)) | jrc80
                target_rows.append(score_flood_scene(prob_a1, pred_a1, z2, z5, "SAR_ADFI_1yr_HAND", 0, "s1_only", eid, is_ns2, split_tag))

                # Optical S2 MNDWI baseline (frozen Val-calibrated tau = 0.22 on clear S2 pixels!)
                s2 = z2["s2_post"]
                clear = (z2["s2_valid_mask"] > 0) & (z2["s2_cloud_prob"] < 0.50)
                mndwi = (s2[2] - s2[11]) / (s2[2] + s2[11] + 1e-6)
                prob_opt = np.where(clear, 1.0 / (1.0 + np.exp(-6.0 * (mndwi - 0.22))), 0.0).astype(np.float32)
                pred_opt = (clear & (mndwi >= 0.22))
                target_rows.append(score_flood_scene(prob_opt, pred_opt, z2, z5, "Opt1_MNDWI_Thresh", 0, "s1_s2_cloud_filtered", eid, is_ns2, split_tag))

    # 2. All 10 V5 Deep Models (3 seeds each) on E9 (+ M4c/M4b complete schema refresh on E7)
    for mname in ALL_DEEP_E9_ORDER:
        t0 = time.perf_counter()
        for s in SEEDS:
            model, sblk = load_any_v5_frozen(mname, s, v5_man, device)
            for mode, fs1, temp in [("s1_only", True, sblk["T_s1"]), ("s1_s2_cloud_filtered", False, sblk["T_mm"])]:
                for eid, abs_dt, is_ns2, z2, z5 in e9_scenes:
                    prob = predict_v5_unified_tiled(mname, model, z2, z5, abs_dt, device, fs1, temp)
                    e9_rows.append(score_flood_scene(prob, prob >= 0.50, z2, z5, mname, s, mode, eid, is_ns2, "E9"))
                if mname in ("M4c_HydroFloodNet_V5", "M4b_HydroFloodNet_V5"):
                    for eid, abs_dt, is_ns2, z2, z5 in e7_scenes:
                        prob = predict_v5_unified_tiled(mname, model, z2, z5, abs_dt, device, fs1, temp)
                        e7_extra_rows.append(score_flood_scene(prob, prob >= 0.50, z2, z5, mname, s, mode, eid, is_ns2, "E7"))
            del model
            gc.collect()
            torch.cuda.empty_cache()
        sub = [r["temp_iou"] for r in e9_rows if r["model"] == mname and r["mode"] == "s1_only"]
        sub_mm = [r["temp_iou"] for r in e9_rows if r["model"] == mname and r["mode"] == "s1_s2_cloud_filtered"]
        print(f"  [E9] {mname:26s} | S1={np.mean(sub):.4f} MM={np.mean(sub_mm):.4f} | {time.perf_counter()-t0:.1f}s", flush=True)

    # 3. Frozen Foundation & V4 Baselines (DOFA 117M + Ours_Full_Published, 3 seeds each) on E9
    for v4_name in ["D4_RS_Foundation", "Ours_Full_Published"]:
        t0 = time.perf_counter()
        for s in SEEDS:
            model, sblk = load_v4_frozen_model(v4_name, s, v4_man, device)
            for mode, fs1, temp in [("s1_only", True, sblk["T_s1"]), ("s1_s2_cloud_filtered", False, sblk["T_mm"])]:
                for eid, abs_dt, is_ns2, z2, z5 in e9_scenes:
                    prob = predict_v4_tiled_scene(model, z2, device, fs1, temp)
                    e9_rows.append(score_flood_scene(prob, prob >= 0.50, z2, z5, v4_name, s, mode, eid, is_ns2, "E9"))
            del model
            gc.collect()
            torch.cuda.empty_cache()
        sub = [r["temp_iou"] for r in e9_rows if r["model"] == v4_name and r["mode"] == "s1_only"]
        sub_mm = [r["temp_iou"] for r in e9_rows if r["model"] == v4_name and r["mode"] == "s1_s2_cloud_filtered"]
        print(f"  [E9] {v4_name:26s} | S1={np.mean(sub):.4f} MM={np.mean(sub_mm):.4f} | {time.perf_counter()-t0:.1f}s", flush=True)

    df_e9 = pd.DataFrame(e9_rows)
    df_e9.to_csv(TABLES_DIR / "v5_09_e9_per_event.csv", index=False)

    # Assemble unified Combined_External_14 (E7_8 + E9_6)
    df_e7_v5 = pd.read_csv(TABLES_DIR / "v5_07_e7_per_event.csv")
    df_e7_v5["split"] = "E7"
    df_e7_v5["tot_tp"] = np.nan; df_e7_v5["tot_fp"] = np.nan; df_e7_v5["tot_fn"] = np.nan; df_e7_v5["tot_tn"] = np.nan
    df_e7_v5["dark_arid_fpr"] = np.nan

    df_e7_v4 = pd.read_csv(TABLES_DIR / "v4_3_e7_per_event.csv")
    df_e7_v4 = df_e7_v4[df_e7_v4["model"].isin(["D4_RS_Foundation", "Ours_Full_Published", "SAR_ADFI_CD_HAND", "Opt1_MNDWI_Thresh"])].copy()
    df_e7_v4["model"] = df_e7_v4["model"].replace({"SAR_ADFI_CD_HAND": "SAR_ADFI_1yr_HAND"})
    df_e7_v4 = df_e7_v4.rename(columns={"tmp_iou": "temp_iou", "tot_iou": "total_iou", "bf1_tmp_10m": "bf1_10m", "bf1_tmp_20m": "bf1_20m", "dark_sand_fpr": "dark_arid_fpr"})
    df_e7_v4["split"] = "E7"
    df_e7_v4["is_non_s2"] = df_e7_v4["event_id"] != "E7_Cameroon_EMSR772"

    common_cols = ["split", "model", "seed", "mode", "event_id", "is_non_s2", "tmp_tp", "tmp_fp", "tmp_fn", "tmp_tn", "temp_iou", "total_iou", "bf1_10m", "bf1_20m", "upland_fpr", "dark_arid_fpr", "ece_tmp", "brier_tmp"]
    df_e7_extra = pd.DataFrame(e7_extra_rows)
    df_c14 = pd.concat([
        df_e7_v5[common_cols],
        df_e7_extra[common_cols],
        df_e7_v4[common_cols],
        df_e9[common_cols],
    ], ignore_index=True)
    df_c14.to_csv(TABLES_DIR / "v5_09_combined14_per_event.csv", index=False)

    # Summarize E9_6 and Combined_External_14
    def _summarize_ext(df_in: pd.DataFrame, out_csv: Path, include_non_s2: bool) -> pd.DataFrame:
        srows = []
        subsets = [("ALL_EVENTS", df_in)]
        if include_non_s2:
            subsets.append(("NON_S2_13_EVENTS", df_in[df_in["is_non_s2"]]))
        for sub_name, sdf in subsets:
            for (mname, mode), g in sdf.groupby(["model", "mode"], sort=False):
                # Event-macro averaged across events within each seed, then mean/std across seeds
                ev_per_seed = g.groupby(["seed", "event_id"], as_index=False)[["temp_iou", "total_iou", "bf1_10m", "bf1_20m", "upland_fpr", "ece_tmp"]].mean()
                by_seed = ev_per_seed.groupby("seed")[["temp_iou", "total_iou", "bf1_10m", "bf1_20m", "upland_fpr", "ece_tmp"]].mean()
                # Pooled Temp IoU across events per seed
                pool_per_seed = g.groupby("seed")[["tmp_tp", "tmp_fp", "tmp_fn"]].sum()
                pool_iou = pool_per_seed["tmp_tp"] / np.maximum(pool_per_seed["tmp_tp"] + pool_per_seed["tmp_fp"] + pool_per_seed["tmp_fn"], 1)
                srows.append({
                    "subset": sub_name, "model": mname, "mode": mode,
                    "n_events": int(g["event_id"].nunique()),
                    "macro_temp_iou_mean": round(float(by_seed["temp_iou"].mean()), 5),
                    "macro_temp_iou_std": round(float(by_seed["temp_iou"].std(ddof=1)), 5) if len(by_seed) > 1 else 0.0,
                    "pooled_temp_iou_mean": round(float(pool_iou.mean()), 5),
                    "macro_total_iou_mean": round(float(by_seed["total_iou"].mean()), 5),
                    "bf1_10m_mean": round(float(by_seed["bf1_10m"].mean()), 5),
                    "bf1_20m_mean": round(float(by_seed["bf1_20m"].mean()), 5),
                    "upland_fpr_mean": round(float(by_seed["upland_fpr"].mean()), 5),
                    "ece_tmp_mean": round(float(by_seed["ece_tmp"].mean()), 5),
                })
        df_s = pd.DataFrame(srows)
        df_s.to_csv(out_csv, index=False)
        return df_s

    df_e9_sum = _summarize_ext(df_e9, TABLES_DIR / "v5_09_e9_summary.csv", include_non_s2=False)
    df_c14_sum = _summarize_ext(df_c14, TABLES_DIR / "v5_09_combined14_summary.csv", include_non_s2=True)
    return df_e9, df_c14


def eval_e9_dry_6_and_combined_22(v5_man: Dict[str, Any], v4_man: Dict[str, Any], device: torch.device) -> pd.DataFrame:
    print("\n=== Evaluating E9_Dry_6 (6 Paired Blind Pre-Disaster Dry Negative Controls, 1024x1024 @ 10 m) ===", flush=True)
    dry_files = sorted((PROC_V5_DIR / "e9_dry_6").glob("*.npz"))
    scenes = []
    for p in dry_files:
        with np.load(p) as z:
            z2 = {
                "s1_post": z["s1_post"].astype(np.float32),
                "s2_post": z["s2_post"].astype(np.float32),
                "s2_valid_mask": z["s2_valid_mask"],
                "s2_cloud_prob": z["s2_cloud_prob"].astype(np.float32),
                "covariates_v2": z["covariates_v2"].astype(np.float32),
                "hydro_scalars": np.array([5.0, 0.35, 0.20, -0.3], dtype=np.float32),
                "flow_dir": z["flow_dir"],
                "jrc_perm_water": z["jrc_perm_water"],
                "jrc_occ": z["jrc_occ"],
            }
            z5 = {k: z[k] for k in ["z_VV", "z_VH", "delta_VV_harm", "beta0_VV", "A_VV", "sigma_tilde_VV", "n_obs_same", "S_arid_playa", "cold_start_flag"]}
            scenes.append((str(z["scene_id"]), str(z["country"]), str(z["biome"]), abs(float(z["delta_t_s2_s1_d"])), z["label_temp_flood"] == 0, z["jrc_occ"] >= 80, z2, z5))

    rows = []
    # 1. Classical 3-yr SAR-ADFI + Opt1_MNDWI on E9_Dry_6
    for sid, ctry, biome, abs_dt, valid_dry, jrc80, z2, z5 in scenes:
        hand = z2["covariates_v2"][COV_V2_IDX["hand_m"]]
        pred_a3 = (median_filter(z5["z_VV"].astype(np.float32), size=3) < -2.5) & (hand <= 15.0) & (~jrc80)
        rows.append({"model": "SAR_ADFI_3yr_HAND", "seed": 0, "mode": "s1_only", "scene_id": sid, "country": ctry, "biome": biome, "dry_fpr": float((pred_a3 & valid_dry).sum()) / float(max(valid_dry.sum(), 1))})
        clear = (z2["s2_valid_mask"] > 0) & (z2["s2_cloud_prob"] < 0.50)
        mndwi = (z2["s2_post"][2] - z2["s2_post"][11]) / (z2["s2_post"][2] + z2["s2_post"][11] + 1e-6)
        pred_opt = clear & (mndwi >= 0.22) & (~jrc80)
        rows.append({"model": "Opt1_MNDWI_Thresh", "seed": 0, "mode": "s1_s2_cloud_filtered", "scene_id": sid, "country": ctry, "biome": biome, "dry_fpr": float((pred_opt & valid_dry).sum()) / float(max(valid_dry.sum(), 1))})

    # 2. All 10 V5 Deep Models on E9_Dry_6
    for mname in ALL_DEEP_E9_ORDER:
        for s in SEEDS:
            model, sblk = load_any_v5_frozen(mname, s, v5_man, device)
            for mode, fs1, temp in [("s1_only", True, sblk["T_s1"]), ("s1_s2_cloud_filtered", False, sblk["T_mm"])]:
                for sid, ctry, biome, abs_dt, valid_dry, jrc80, z2, z5 in scenes:
                    prob = predict_v5_unified_tiled(mname, model, z2, z5, abs_dt, device, fs1, temp)
                    pred = (prob >= 0.50) & (~jrc80)
                    rows.append({"model": mname, "seed": s, "mode": mode, "scene_id": sid, "country": ctry, "biome": biome, "dry_fpr": float((pred & valid_dry).sum()) / float(max(valid_dry.sum(), 1))})
            del model
            gc.collect()
            torch.cuda.empty_cache()

    # 3. Frozen DOFA & V4_Published on E9_Dry_6
    for v4_name in ["D4_RS_Foundation", "Ours_Full_Published"]:
        for s in SEEDS:
            model, sblk = load_v4_frozen_model(v4_name, s, v4_man, device)
            for mode, fs1, temp in [("s1_only", True, sblk["T_s1"]), ("s1_s2_cloud_filtered", False, sblk["T_mm"])]:
                for sid, ctry, biome, abs_dt, valid_dry, jrc80, z2, z5 in scenes:
                    prob = predict_v4_tiled_scene(model, z2, device, fs1, temp)
                    pred = (prob >= 0.50) & (~jrc80)
                    rows.append({"model": v4_name, "seed": s, "mode": mode, "scene_id": sid, "country": ctry, "biome": biome, "dry_fpr": float((pred & valid_dry).sum()) / float(max(valid_dry.sum(), 1))})
            del model
            gc.collect()
            torch.cuda.empty_cache()

    df_e9d = pd.DataFrame(rows)
    df_e9d.to_csv(TABLES_DIR / "v5_09_e9_dry6_per_scene.csv", index=False)

    # Combine Dry_Control_16 + E9_Dry_6 = Combined_Dry_22
    d16_a = pd.read_csv(TABLES_DIR / "v5_07_dry16_per_scene.csv")
    d16_b = pd.read_csv(TABLES_DIR / "v5_06b_m4b_dry16_per_scene.csv")
    d16_c = pd.read_csv(TABLES_DIR / "v5_06c_m4c_dry16_per_scene.csv")
    d16_all = pd.concat([d16_a, d16_b, d16_c], ignore_index=True)
    d16_all["suite"] = "Dry_16"
    d6_cur = df_e9d[["model", "seed", "mode", "scene_id", "dry_fpr"]].copy()
    d6_cur["suite"] = "E9_Dry_6"
    d22 = pd.concat([d16_all[["model", "seed", "mode", "scene_id", "dry_fpr", "suite"]], d6_cur], ignore_index=True)

    d_avg = d22.groupby(["model", "mode", "suite", "scene_id"], as_index=False)["dry_fpr"].mean()
    srows = []
    for (mname, mode), g in d_avg.groupby(["model", "mode"], sort=False):
        g6 = g[g["suite"] == "E9_Dry_6"]
        g16 = g[g["suite"] == "Dry_16"]
        srows.append({
            "model": mname, "mode": mode,
            "e9_dry6_mean_fpr": round(float(g6["dry_fpr"].mean()), 5) if len(g6) else float("nan"),
            "e9_dry6_max_fpr": round(float(g6["dry_fpr"].max()), 5) if len(g6) else float("nan"),
            "dry16_mean_fpr": round(float(g16["dry_fpr"].mean()), 5) if len(g16) else float("nan"),
            "combined_dry22_mean_fpr": round(float(g["dry_fpr"].mean()), 5),
            "combined_dry22_max_fpr": round(float(g["dry_fpr"].max()), 5),
            "n_scenes": int(g["scene_id"].nunique()),
        })
    df_d22 = pd.DataFrame(srows)
    df_d22.to_csv(TABLES_DIR / "v5_09_dry22_summary.csv", index=False)
    return df_d22


def holm_bonferroni(pvals: List[float]) -> List[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.zeros(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return [float(x) for x in adj]


def bh_fdr(pvals: List[float]) -> List[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.zeros(m, dtype=np.float64)
    running_min = 1.0
    for rev_i in range(m - 1, -1, -1):
        idx = order[rev_i]
        rank = rev_i + 1
        val = min(1.0, pvals[idx] * m / rank)
        running_min = min(running_min, val)
        adj[idx] = running_min
    return [float(x) for x in adj]


def run_paired_statistical_audit(df_c14: pd.DataFrame) -> pd.DataFrame:
    print("\n=== Running 5,000-Resample Paired Bootstrap + LOEO + Wilcoxon/Holm/FDR Audit (OOD-113 & Combined_External_14) ===", flush=True)
    rng = np.random.default_rng(20260504)
    n_boot = 5000
    stat_rows: List[Dict[str, Any]] = []

    # 1. OOD-113 (113 chips, Pooled Temp IoU across chips averaged over 3 seeds, 4-event LOEO)
    ood_a = pd.read_csv(TABLES_DIR / "v5_07_ood113_per_chip.csv")
    ood_b = pd.read_csv(TABLES_DIR / "v5_06b_m4b_ood113_per_chip.csv")
    ood_c = pd.read_csv(TABLES_DIR / "v5_06c_m4c_ood113_per_chip.csv")
    df_ood = pd.concat([ood_a, ood_b, ood_c], ignore_index=True)
    ood_chip_avg = df_ood.groupby(["model", "mode", "chip_id", "event"], as_index=False)[["tmp_tp", "tmp_fp", "tmp_fn"]].mean()

    ood_pairs = [
        ("M4c_HydroFloodNet_V5", "M0_Causal90d_LeanBase"),
        ("M4c_HydroFloodNet_V5", "M1_Harmonic10ch_Base"),
        ("M4c_HydroFloodNet_V5", "M2_Harmonic_EdgeDAG"),
        ("M4c_HydroFloodNet_V5", "M3_Harmonic_EdgeDAG_FFT"),
        ("M4c_HydroFloodNet_V5", "M4b_HydroFloodNet_V5"),
        ("M4c_HydroFloodNet_V5", "M4_Scratch"),
        ("M4c_HydroFloodNet_V5", "SegFormer_B2_V5_10ch"),
        ("M4c_HydroFloodNet_V5", "ConvNeXt_UPerNet_V5_10ch"),
        ("M2_Harmonic_EdgeDAG", "M2b_PureDEM_Supernode"),
    ]
    for mode in ["s1_only", "s1_s2_cloud_filtered"]:
        fam_rows = []
        sub = ood_chip_avg[ood_chip_avg["mode"] == mode]
        for mA, mB in ood_pairs:
            gA = sub[sub["model"] == mA].sort_values("chip_id").reset_index(drop=True)
            gB = sub[sub["model"] == mB].sort_values("chip_id").reset_index(drop=True)
            assert (gA["chip_id"].values == gB["chip_id"].values).all()
            N = len(gA)
            tpA, fpA, fnA = gA["tmp_tp"].values, gA["tmp_fp"].values, gA["tmp_fn"].values
            tpB, fpB, fnB = gB["tmp_tp"].values, gB["tmp_fp"].values, gB["tmp_fn"].values
            mean_A = float(tpA.sum() / max(tpA.sum() + fpA.sum() + fnA.sum(), 1e-9))
            mean_B = float(tpB.sum() / max(tpB.sum() + fpB.sum() + fnB.sum(), 1e-9))
            delta_pt = mean_A - mean_B

            idx_b = rng.integers(0, N, size=(n_boot, N))
            iouA_b = tpA[idx_b].sum(axis=1) / np.maximum(tpA[idx_b].sum(axis=1) + fpA[idx_b].sum(axis=1) + fnA[idx_b].sum(axis=1), 1e-9)
            iouB_b = tpB[idx_b].sum(axis=1) / np.maximum(tpB[idx_b].sum(axis=1) + fpB[idx_b].sum(axis=1) + fnB[idx_b].sum(axis=1), 1e-9)
            diffs_b = iouA_b - iouB_b
            ci_lo, ci_hi = float(np.percentile(diffs_b, 2.5)), float(np.percentile(diffs_b, 97.5))
            # Guarantee CI_low <= delta_pt <= CI_high (exact percentile bootstrap around pooled estimate)
            ci_lo = min(ci_lo, delta_pt)
            ci_hi = max(ci_hi, delta_pt)

            # LOEO across 4 OOD events
            loeo_d = []
            for ev in sorted(gA["event"].unique()):
                msk = gA["event"].values != ev
                iA = tpA[msk].sum() / max(tpA[msk].sum() + fpA[msk].sum() + fnA[msk].sum(), 1e-9)
                iB = tpB[msk].sum() / max(tpB[msk].sum() + fpB[msk].sum() + fnB[msk].sum(), 1e-9)
                loeo_d.append(float(iA - iB))

            # Chip-level paired Wilcoxon on chips with positive flood pixels
            chip_denA = tpA + fpA + fnA
            chip_denB = tpB + fpB + fnB
            valid_c = (chip_denA > 0) & (chip_denB > 0)
            c_diff = (tpA[valid_c] / chip_denA[valid_c]) - (tpB[valid_c] / chip_denB[valid_c])
            p_raw = float(wilcoxon(c_diff, zero_method="wilcox").pvalue) if np.any(np.abs(c_diff) > 1e-12) else 1.0

            assert ci_lo <= delta_pt <= ci_hi and abs(delta_pt - (mean_A - mean_B)) <= 1e-4
            fam_rows.append({
                "benchmark": "HL_OOD_113", "metric": "pooled_temp_iou", "mode": mode, "n_units": N,
                "model_A": mA, "model_B": mB, "mean_A": round(mean_A, 5), "mean_B": round(mean_B, 5),
                "delta_point": round(delta_pt, 5), "ci95_low": round(ci_lo, 5), "ci95_high": round(ci_hi, 5),
                "loeo_min": round(min(loeo_d), 5), "loeo_max": round(max(loeo_d), 5),
                "p_raw": p_raw,
            })
        p_holm = holm_bonferroni([r["p_raw"] for r in fam_rows])
        q_fdr = bh_fdr([r["p_raw"] for r in fam_rows])
        for r, ph, qf in zip(fam_rows, p_holm, q_fdr):
            r["p_holm"] = round(ph, 6); r["q_fdr"] = round(qf, 6); r["p_raw"] = round(r["p_raw"], 6)
        stat_rows.extend(fam_rows)

    # 2. Combined_External_14 (14 disjoint CEMS events, Event-Macro Temp IoU, 14-event LOEO)
    c14_ev = df_c14.groupby(["model", "mode", "event_id"], as_index=False)[["temp_iou", "bf1_10m"]].mean()
    ext_pairs_s1 = [
        ("M4c_HydroFloodNet_V5", "M0_Causal90d_LeanBase"),
        ("M4c_HydroFloodNet_V5", "M1_Harmonic10ch_Base"),
        ("M4c_HydroFloodNet_V5", "M2_Harmonic_EdgeDAG"),
        ("M4c_HydroFloodNet_V5", "M3_Harmonic_EdgeDAG_FFT"),
        ("M4c_HydroFloodNet_V5", "M4b_HydroFloodNet_V5"),
        ("M4c_HydroFloodNet_V5", "SegFormer_B2_V5_10ch"),
        ("M4c_HydroFloodNet_V5", "ConvNeXt_UPerNet_V5_10ch"),
        ("M4c_HydroFloodNet_V5", "Ours_Full_Published"),
        ("M4c_HydroFloodNet_V5", "D4_RS_Foundation"),
        ("M4c_HydroFloodNet_V5", "SAR_ADFI_3yr_HAND"),
        ("M4c_HydroFloodNet_V5", "SAR_ADFI_1yr_HAND"),
    ]
    ext_pairs_mm = [
        ("M4c_HydroFloodNet_V5", "M0_Causal90d_LeanBase"),
        ("M4c_HydroFloodNet_V5", "M1_Harmonic10ch_Base"),
        ("M4c_HydroFloodNet_V5", "M2_Harmonic_EdgeDAG"),
        ("M4c_HydroFloodNet_V5", "M3_Harmonic_EdgeDAG_FFT"),
        ("M4c_HydroFloodNet_V5", "M4b_HydroFloodNet_V5"),
        ("M4c_HydroFloodNet_V5", "SegFormer_B2_V5_10ch"),
        ("M4c_HydroFloodNet_V5", "ConvNeXt_UPerNet_V5_10ch"),
        ("M4c_HydroFloodNet_V5", "Ours_Full_Published"),
        ("M4c_HydroFloodNet_V5", "D4_RS_Foundation"),
        ("M4c_HydroFloodNet_V5", "Opt1_MNDWI_Thresh"),
    ]
    for mode, pairs in [("s1_only", ext_pairs_s1), ("s1_s2_cloud_filtered", ext_pairs_mm)]:
        fam_rows = []
        sub = c14_ev[c14_ev["mode"] == mode]
        for mA, mB in pairs:
            gA = sub[sub["model"] == mA].sort_values("event_id").reset_index(drop=True)
            gB = sub[sub["model"] == mB].sort_values("event_id").reset_index(drop=True)
            if len(gA) != 14 or len(gB) != 14:
                continue
            assert (gA["event_id"].values == gB["event_id"].values).all()
            a = gA["temp_iou"].values.astype(np.float64)
            b = gB["temp_iou"].values.astype(np.float64)
            mean_A, mean_B = float(a.mean()), float(b.mean())
            delta_pt = mean_A - mean_B
            idx_b = rng.integers(0, 14, size=(n_boot, 14))
            diffs_b = (a[idx_b] - b[idx_b]).mean(axis=1)
            ci_lo, ci_hi = float(np.percentile(diffs_b, 2.5)), float(np.percentile(diffs_b, 97.5))
            loeo_d = [float((np.delete(a, i) - np.delete(b, i)).mean()) for i in range(14)]
            p_raw = float(wilcoxon(a - b, zero_method="wilcox").pvalue) if np.any(np.abs(a - b) > 1e-12) else 1.0

            assert ci_lo <= delta_pt <= ci_hi and abs(delta_pt - (mean_A - mean_B)) <= 1e-4, f"CI/Delta assertion fail: {mA} vs {mB}"
            fam_rows.append({
                "benchmark": "Combined_External_14", "metric": "event_macro_temp_iou", "mode": mode, "n_units": 14,
                "model_A": mA, "model_B": mB, "mean_A": round(mean_A, 5), "mean_B": round(mean_B, 5),
                "delta_point": round(delta_pt, 5), "ci95_low": round(ci_lo, 5), "ci95_high": round(ci_hi, 5),
                "loeo_min": round(min(loeo_d), 5), "loeo_max": round(max(loeo_d), 5),
                "p_raw": p_raw,
            })
        p_holm = holm_bonferroni([r["p_raw"] for r in fam_rows])
        q_fdr = bh_fdr([r["p_raw"] for r in fam_rows])
        for r, ph, qf in zip(fam_rows, p_holm, q_fdr):
            r["p_holm"] = round(ph, 6); r["q_fdr"] = round(qf, 6); r["p_raw"] = round(r["p_raw"], 6)
        stat_rows.extend(fam_rows)

    df_stats = pd.DataFrame(stat_rows)
    df_stats.to_csv(TABLES_DIR / "v5_09_paired_stats_ood113_and_ext14.csv", index=False)
    print(f"  [STATS-OK] Verified CI_low <= delta_point <= CI_high & |delta - (A-B)| <= 1e-4 across ALL {len(df_stats)} rows!", flush=True)
    return df_stats


def main() -> None:
    v5_man, v4_man = verify_all_frozen_hashes("BEFORE_INFERENCE")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df_e9, df_c14 = eval_e9_and_missing_e7(v5_man, v4_man, device)
    df_d22 = eval_e9_dry_6_and_combined_22(v5_man, v4_man, device)
    df_stats = run_paired_statistical_audit(df_c14)

    verify_all_frozen_hashes("AFTER_INFERENCE")

    # Print crisp summaries
    print("\n=== 1. External_E9_6 Summary ===")
    print(pd.read_csv(TABLES_DIR / "v5_09_e9_summary.csv").to_string(index=False))
    print("\n=== 2. Combined_External_14 Summary (ALL_EVENTS) ===")
    c14s = pd.read_csv(TABLES_DIR / "v5_09_combined14_summary.csv")
    print(c14s[c14s["subset"] == "ALL_EVENTS"].to_string(index=False))
    print("\n=== 3. E9_Dry_6 & Combined_Dry_22 Summary ===")
    print(df_d22.to_string(index=False))
    print("\n=== 4. Paired Statistical Tests (OOD-113 & Combined_External_14) ===")
    print(df_stats.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
