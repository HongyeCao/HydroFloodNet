#!/usr/bin/env python3
"""Stage V4-3 Step 3: Locked-Model Blind Inference on External E7 Cross-Dataset Benchmark (`P0-05` & `P0-07`).

Protocol:
  1. Verifies exact SHA-256 hash of EVERY checkpoint against `outputs/tables/v4_3_frozen_models_manifest.json`.
  2. Uses ONLY frozen weights, frozen validation-only scalar temperatures (`T_s1`, `T_mm` from Pakistan+Mekong),
     frozen decision threshold (`0.50`), and frozen Sen1Floods11-calibrated classical/index thresholds.
     ZERO threshold tuning or hyperparameter modification on External E7.
  3. Evaluates ALL 10 deep model families x 3 seeds + 4 classical/index baselines on all 8 External E7 events
     (1024x1024 @ 10m, 9 overlapping 512x512 tiles at stride 256 with protected Hann blending):
       - Temporary Flood-Only (`emsr_label >= 0` AND `jrc_occ < 80%`, primary)
       - Total Surface Water (`total_water_label >= 0`, secondary)
       - Pooled & Event-Macro IoU, F1, Precision, Recall
       - 10 m & 20 m Boundary F1 and Boundary IoU
       - Bare-Sparse FPR, Dark Bare-Sand FPR, Upland FPR (`HAND > 15 m`)
       - Calibrated ECE & Brier Score

Outputs (atomic writes):
  - `outputs/tables/v4_3_e7_per_event.csv`
  - `outputs/tables/v4_3_e7_per_seed_summary.csv`
  - `outputs/tables/v4_3_e7_summary.csv`
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from scipy.ndimage import median_filter

WORKSPACE_ROOT = Path("/mnt/e/rse_hydro_flood_mapping")
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from scripts.models_v2 import COV_V2_IDX, build_v2_model
from scripts.v4_02_eval_p0_04_task_hygiene import load_model_ckpt
from scripts.v4_2_03_e4_e5_gates_rad_wind import VARIANT_SPECS, build_e4_e5_model
from scripts.v4_2_common import (
    S2OnlyDeepBaseline,
    build_controlled_graph_model,
    compute_boundary_counts_for_chip,
    compute_ece_from_bins,
    finalize_boundary_metrics,
)
from scripts.v4_3_05_w2w_latency_audit import make_protected_hann_2d

EXT_DIR = WORKSPACE_ROOT / "data" / "external_e7"
TABLES_DIR = WORKSPACE_ROOT / "outputs" / "tables"
MANIFEST_JSON = TABLES_DIR / "v4_3_frozen_models_manifest.json"
LINEAGE_CSV = TABLES_DIR / "v4_3_e7_lineage.csv"
SEEDS = [42, 43, 44]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_frozen_model(model_id: str, seed: int, manifest: Dict[str, Any], device: torch.device) -> Tuple[torch.nn.Module, Dict[str, Any]]:
    blk = manifest["deep_models"][model_id]
    sblk = blk["seeds"][str(seed)]
    ckpt_path = WORKSPACE_ROOT / sblk["checkpoint_path"]
    actual_sha = sha256_file(ckpt_path)
    assert actual_sha == sblk["sha256"], f"SHA-256 mismatch for {model_id} seed {seed}! Expected {sblk['sha256']}, got {actual_sha}"

    src = blk["source"]
    if src == "v2":
        ckpt_key = "Ours_Full" if model_id == "Ours_Full_Published" else ("Ours_A3" if model_id == "G0_NoGraph" else model_id)
        model, _ = load_model_ckpt(ckpt_key, seed, device)
    elif src == "v4_2_e2":
        model = build_controlled_graph_model(model_id, a3_ckpt=None).to(device)
        ck = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(ck["model_state"])
        model.eval()
    elif src == "v4_2_e4":
        model = build_e4_e5_model(VARIANT_SPECS[model_id], load_stageA=False, pretrained=False).to(device)
        ck = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(ck["model_state"])
        model.eval()
    elif src == "v4_2_e6_opt2":
        model = S2OnlyDeepBaseline(arch="segformer", encoder_name="mit_b2", pretrained=False).to(device)
        ck = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(ck["model_state"])
        model.eval()
    else:
        raise ValueError(f"Unknown model source: {src}")

    model.eval()
    return model, sblk


@torch.no_grad()
def predict_e7_scene_prob(
    model: torch.nn.Module,
    z: Dict[str, np.ndarray],
    device: torch.device,
    force_s1_only: bool,
    temperature: float,
    tile_size: int = 512,
    stride: int = 256,
) -> np.ndarray:
    """Tiled 3x3=9 overlapping 512x512 inference across 1024x1024 scene with protected Hann blending."""
    s1 = z["s1_post"]
    s2 = z["s2_post"]
    cov = z["covariates_v2"]
    hs = z["hydro_scalars"]
    fdir = z["flow_dir"]
    jrc = z["jrc_perm_water"]
    s2_vm = z["s2_valid_mask"]
    s2_cp = z["s2_cloud_prob"]

    H, W = s1.shape[1], s1.shape[2]
    win = make_protected_hann_2d(tile_size, floor=0.05)
    prob_acc = np.zeros((H, W), dtype=np.float32)
    weight_acc = np.zeros((H, W), dtype=np.float32)

    coords = [(r0, c0) for r0 in range(0, H - tile_size + 1, stride) for c0 in range(0, W - tile_size + 1, stride)]
    for idx in range(0, len(coords), 4):
        chunk = coords[idx : idx + 4]
        bs = len(chunk)
        b: Dict[str, Any] = {
            "s1": torch.from_numpy(np.stack([s1[:, r : r + tile_size, c : c + tile_size] for r, c in chunk])).to(device),
            "covariates_v2": torch.from_numpy(np.stack([cov[:, r : r + tile_size, c : c + tile_size] for r, c in chunk])).to(device),
            "hydro_scalars": torch.from_numpy(np.repeat(hs[None, :], bs, axis=0)).to(device),
            "flow_dir": torch.from_numpy(np.stack([fdir[r : r + tile_size, c : c + tile_size] for r, c in chunk])).to(device),
            "jrc_perm_water": torch.from_numpy(np.stack([jrc[r : r + tile_size, c : c + tile_size] for r, c in chunk])).to(device),
        }
        if force_s1_only:
            b["s2"] = None
            b["s2_valid_mask"] = None
            b["s2_cloud_prob"] = None
        else:
            s2_l, vm_l, cp_l = [], [], []
            for r, c in chunk:
                cp_sub = s2_cp[r : r + tile_size, c : c + tile_size]
                vm_sub = s2_vm[r : r + tile_size, c : c + tile_size]
                clear = (cp_sub < 0.50) & (vm_sub > 0)
                s2_l.append(s2[:, r : r + tile_size, c : c + tile_size] * clear[None, :, :].astype(np.float32))
                vm_l.append(clear.astype(np.uint8))
                cp_l.append(np.where(clear, cp_sub, 1.0).astype(np.float32))
            b["s2"] = torch.from_numpy(np.stack(s2_l)).to(device)
            b["s2_valid_mask"] = torch.from_numpy(np.stack(vm_l)).to(device)
            b["s2_cloud_prob"] = torch.from_numpy(np.stack(cp_l)).to(device)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model.forward_batch(b, force_s1_only=force_s1_only, include_teacher=False)
        probs = torch.sigmoid(out["logits"].float() / float(temperature)).squeeze(1).cpu().numpy()
        for k, (r, c) in enumerate(chunk):
            prob_acc[r : r + tile_size, c : c + tile_size] += probs[k] * win
            weight_acc[r : r + tile_size, c : c + tile_size] += win

    return prob_acc / np.maximum(weight_acc, 1e-6)


def score_e7_event(
    prob: np.ndarray,
    pred_temp: np.ndarray,
    pred_tot: np.ndarray,
    z: Dict[str, np.ndarray],
    meta: Dict[str, Any],
) -> Dict[str, Any]:
    emsr_lbl = z["emsr_label"]
    tot_lbl = z["total_water_label"]
    jrc_occ80 = z["jrc_occ"] >= 80
    cov = z["covariates_v2"]

    valid_tot = tot_lbl >= 0
    y_tot = tot_lbl == 1
    valid_tmp = (emsr_lbl >= 0) & (~jrc_occ80)
    y_tmp = emsr_lbl == 1

    def _conf(p: np.ndarray, y: np.ndarray, v: np.ndarray) -> Tuple[int, int, int, int]:
        tp = int((p & y & v).sum())
        fp = int((p & (~y) & v).sum())
        fn = int(((~p) & y & v).sum())
        tn = int(((~p) & (~y) & v).sum())
        return tp, fp, fn, tn

    t_tp, t_fp, t_fn, t_tn = _conf(pred_tot, y_tot, valid_tot)
    f_tp, f_fp, f_fn, f_tn = _conf(pred_temp, y_tmp, valid_tmp)

    # 10 m (1 px) and 20 m (2 px) boundary F1 & IoU
    bt = compute_boundary_counts_for_chip(pred_tot, y_tot, valid_tot, tolerances=(1, 2))
    bf = compute_boundary_counts_for_chip(pred_temp, y_tmp, valid_tmp, tolerances=(1, 2))
    bf1_tmp_10 = finalize_boundary_metrics(bf[1])["boundary_f1"]
    bf1_tmp_20 = finalize_boundary_metrics(bf[2])["boundary_f1"]
    biou_tmp_10 = finalize_boundary_metrics(bf[1])["boundary_iou"]
    biou_tmp_20 = finalize_boundary_metrics(bf[2])["boundary_iou"]
    bf1_tot_10 = finalize_boundary_metrics(bt[1])["boundary_f1"]
    bf1_tot_20 = finalize_boundary_metrics(bt[2])["boundary_f1"]

    # Calibration (ECE, Brier)
    def _cal(p_arr: np.ndarray, y_arr: np.ndarray, v_arr: np.ndarray) -> Tuple[float, float, np.ndarray, np.ndarray, np.ndarray]:
        if not v_arr.any():
            z15 = np.zeros(15, dtype=np.float64)
            return float("nan"), float("nan"), np.zeros(15, dtype=np.int64), z15, z15
        pv = np.clip(p_arr[v_arr].astype(np.float64), 0.0, 1.0)
        yv = y_arr[v_arr].astype(np.float64)
        brier = float(np.mean((pv - yv) ** 2))
        bi = np.clip((pv * 15).astype(np.int64), 0, 14)
        cnt = np.bincount(bi, minlength=15)
        ps = np.bincount(bi, weights=pv, minlength=15)
        ys = np.bincount(bi, weights=yv, minlength=15)
        ece = compute_ece_from_bins(cnt, ps, ys)
        return ece, brier, cnt, ps, ys

    ece_tot, brier_tot, c_tot, ps_tot, ys_tot = _cal(prob, y_tot, valid_tot)
    ece_tmp, brier_tmp, c_tmp, ps_tmp, ys_tmp = _cal(prob, y_tmp, valid_tmp)

    # Physical FPR strata
    hand = cov[COV_V2_IDX["hand_m"]]
    pre_vv = cov[COV_V2_IDX["s1_pre_vv"]]
    wc_bare = cov[COV_V2_IDX["wc_bare_sparse"]] > 0.5
    up_neg = valid_tmp & (hand > 15.0) & (~y_tmp)
    bare_neg = valid_tmp & wc_bare & (hand > 5.0) & (~y_tmp)
    dark_sand_neg = valid_tmp & wc_bare & (pre_vv < -16.0) & (hand > 5.0) & (~y_tmp)

    return {
        "event_id": meta["event_id"],
        "country": meta["country"],
        "biome": meta["biome"],
        "ref_sensor": meta["ref_sensor"],
        "px_area_km2": float(meta["px_area_km2"]),
        "tmp_tp": f_tp,
        "tmp_fp": f_fp,
        "tmp_fn": f_fn,
        "tmp_tn": f_tn,
        "tmp_valid_px": int(valid_tmp.sum()),
        "tmp_iou": f_tp / max(1, f_tp + f_fp + f_fn),
        "tmp_f1": 2 * f_tp / max(1, 2 * f_tp + f_fp + f_fn),
        "tmp_prec": f_tp / max(1, f_tp + f_fp),
        "tmp_rec": f_tp / max(1, f_tp + f_fn),
        "tot_tp": t_tp,
        "tot_fp": t_fp,
        "tot_fn": t_fn,
        "tot_tn": t_tn,
        "tot_valid_px": int(valid_tot.sum()),
        "tot_iou": t_tp / max(1, t_tp + t_fp + t_fn),
        "tot_f1": 2 * t_tp / max(1, 2 * t_tp + t_fp + t_fn),
        "tot_prec": t_tp / max(1, t_tp + t_fp),
        "tot_rec": t_tp / max(1, t_tp + t_fn),
        "bf1_tmp_10m": bf1_tmp_10,
        "bf1_tmp_20m": bf1_tmp_20,
        "biou_tmp_10m": biou_tmp_10,
        "biou_tmp_20m": biou_tmp_20,
        "bf1_tot_10m": bf1_tot_10,
        "bf1_tot_20m": bf1_tot_20,
        "ece_tmp": ece_tmp,
        "brier_tmp": brier_tmp,
        "ece_tot": ece_tot,
        "brier_tot": brier_tot,
        "upland_fp": int((pred_temp & up_neg).sum()),
        "upland_neg": int(up_neg.sum()),
        "upland_fpr": float((pred_temp & up_neg).sum() / max(1, int(up_neg.sum()))),
        "bare_fp": int((pred_temp & bare_neg).sum()),
        "bare_neg": int(bare_neg.sum()),
        "bare_fpr": float((pred_temp & bare_neg).sum() / max(1, int(bare_neg.sum()))) if bare_neg.any() else float("nan"),
        "dark_sand_fp": int((pred_temp & dark_sand_neg).sum()),
        "dark_sand_neg": int(dark_sand_neg.sum()),
        "dark_sand_fpr": float((pred_temp & dark_sand_neg).sum() / max(1, int(dark_sand_neg.sum()))) if dark_sand_neg.any() else float("nan"),
        "_cal_tmp": (c_tmp, ps_tmp, ys_tmp),
        "_cal_tot": (c_tot, ps_tot, ys_tot),
    }


def summarize_seed_rows(ev_results: List[Dict[str, Any]], subset_name: str = "ALL_8_EVENTS") -> Dict[str, Any]:
    f_tp = sum(r["tmp_tp"] for r in ev_results)
    f_fp = sum(r["tmp_fp"] for r in ev_results)
    f_fn = sum(r["tmp_fn"] for r in ev_results)
    t_tp = sum(r["tot_tp"] for r in ev_results)
    t_fp = sum(r["tot_fp"] for r in ev_results)
    t_fn = sum(r["tot_fn"] for r in ev_results)

    c_tmp = sum(r["_cal_tmp"][0] for r in ev_results)
    ps_tmp = sum(r["_cal_tmp"][1] for r in ev_results)
    ys_tmp = sum(r["_cal_tmp"][2] for r in ev_results)
    c_tot = sum(r["_cal_tot"][0] for r in ev_results)
    ps_tot = sum(r["_cal_tot"][1] for r in ev_results)
    ys_tot = sum(r["_cal_tot"][2] for r in ev_results)

    up_fp = sum(r["upland_fp"] for r in ev_results)
    up_neg = sum(r["upland_neg"] for r in ev_results)
    b_fp = sum(r["bare_fp"] for r in ev_results)
    b_neg = sum(r["bare_neg"] for r in ev_results)
    ds_fp = sum(r["dark_sand_fp"] for r in ev_results)
    ds_neg = sum(r["dark_sand_neg"] for r in ev_results)

    return {
        "event_subset": subset_name,
        "n_events": len(ev_results),
        "pooled_temp_iou": f_tp / max(1, f_tp + f_fp + f_fn),
        "pooled_temp_f1": 2 * f_tp / max(1, 2 * f_tp + f_fp + f_fn),
        "pooled_temp_prec": f_tp / max(1, f_tp + f_fp),
        "pooled_temp_rec": f_tp / max(1, f_tp + f_fn),
        "event_macro_temp_iou": float(np.mean([r["tmp_iou"] for r in ev_results])),
        "event_macro_temp_f1": float(np.mean([r["tmp_f1"] for r in ev_results])),
        "pooled_total_iou": t_tp / max(1, t_tp + t_fp + t_fn),
        "pooled_total_f1": 2 * t_tp / max(1, 2 * t_tp + t_fp + t_fn),
        "event_macro_total_iou": float(np.mean([r["tot_iou"] for r in ev_results])),
        "event_macro_total_f1": float(np.mean([r["tot_f1"] for r in ev_results])),
        "bf1_tmp_10m_macro": float(np.mean([r["bf1_tmp_10m"] for r in ev_results])),
        "bf1_tmp_20m_macro": float(np.mean([r["bf1_tmp_20m"] for r in ev_results])),
        "biou_tmp_10m_macro": float(np.mean([r["biou_tmp_10m"] for r in ev_results])),
        "bf1_tot_10m_macro": float(np.mean([r["bf1_tot_10m"] for r in ev_results])),
        "bf1_tot_20m_macro": float(np.mean([r["bf1_tot_20m"] for r in ev_results])),
        "ece_temp": compute_ece_from_bins(c_tmp, ps_tmp, ys_tmp),
        "brier_temp": float(np.average([r["brier_tmp"] for r in ev_results], weights=[max(1, r["tmp_valid_px"]) for r in ev_results])),
        "ece_total": compute_ece_from_bins(c_tot, ps_tot, ys_tot),
        "brier_total": float(np.average([r["brier_tot"] for r in ev_results], weights=[max(1, r["tot_valid_px"]) for r in ev_results])),
        "upland_fpr": up_fp / max(1, up_neg),
        "bare_fpr": b_fp / max(1, b_neg) if b_neg > 0 else float("nan"),
        "dark_sand_fpr": ds_fp / max(1, ds_neg) if ds_neg > 0 else float("nan"),
    }


def main() -> int:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifest = json.loads(MANIFEST_JSON.read_text(encoding="utf-8"))
    lineage = pd.read_csv(LINEAGE_CSV)
    print(f"[E7-EVAL] Loaded freeze manifest ({manifest['total_frozen_deep_checkpoints']} ckpts) and {len(lineage)} E7 events on {device}", flush=True)

    # Preload all 8 External E7 scenes into RAM (~350 MB total)
    scenes: List[Tuple[Dict[str, np.ndarray], Dict[str, Any]]] = []
    for _, row in lineage.iterrows():
        eid = str(row["event_id"])
        with np.load(EXT_DIR / f"{eid}.npz") as z:
            d = {k: z[k] for k in z.files if k != "meta_json"}
            meta = json.loads(str(z["meta_json"]))
        scenes.append((d, meta))

    per_event_rows: List[Dict[str, Any]] = []
    per_seed_rows: List[Dict[str, Any]] = []

    def _record(model_id: str, mode: str, seed: int, ev_res: List[Dict[str, Any]]):
        for r in ev_res:
            clean = {k: v for k, v in r.items() if not k.startswith("_")}
            per_event_rows.append({"model": model_id, "mode": mode, "seed": seed, **clean})
        s_all = summarize_seed_rows(ev_res, "ALL_8_EVENTS")
        per_seed_rows.append({"model": model_id, "mode": mode, "seed": seed, **s_all})
        # Also report strict 7-event subset excluding Cameroon (which used CEMS optical DEL)
        ev_non_opt = [r for r in ev_res if "Optical" not in r["ref_sensor"]]
        if len(ev_non_opt) >= 5:
            s_sub = summarize_seed_rows(ev_non_opt, "NON_S2_7_EVENTS")
            per_seed_rows.append({"model": model_id, "mode": mode, "seed": seed, **s_sub})

    # 1. Classical & Index Frozen Baselines
    cl = manifest["classical_and_index_models"]
    # B2_BiTemp_CD
    b2_res = []
    for d, meta in scenes:
        cov = d["covariates_v2"]
        hand_ok = cov[COV_V2_IDX["hand_m"]] <= cl["B2_BiTemp_CD"]["hand_max_m"]
        p_raw = ((cov[COV_V2_IDX["delta_vv"]] < cl["B2_BiTemp_CD"]["bitemp_dvv_db"]) | (cov[COV_V2_IDX["delta_vh"]] < cl["B2_BiTemp_CD"]["bitemp_dvh_db"])) & hand_ok
        perm = (d["jrc_perm_water"] > 0) | (cov[COV_V2_IDX["wc_perm_water"]] > 0.5)
        prob = np.where(p_raw | perm, 0.90, 0.05).astype(np.float32)
        b2_res.append(score_e7_event(prob, p_raw, p_raw | perm, d, meta))
    _record("B2_BiTemp_CD", "s1_only", 0, b2_res)

    # SAR_ADFI_CD_HAND & SAR_ADFI_PublishedDefault
    for adfi_id in ("SAR_ADFI_CD_HAND", "SAR_ADFI_PublishedDefault"):
        cfg = cl[adfi_id]
        w = cfg["val_logistic_weights_adfi_vv_bias"]
        res_list = []
        for d, meta in scenes:
            vv = d["s1_post"][0]
            med = d["adfi_vv_med"]
            std_pre = d["adfi_vv_std"]
            cnt = np.clip(d["adfi_vv_cnt"], 2.0, 200.0)
            diff = vv - med
            std_incl = np.sqrt(np.maximum(0.01, (cnt * (std_pre**2) + (cnt / (cnt + 1.0)) * (diff**2)) / (cnt + 1.0)))
            adfi = std_incl * diff
            pred = (adfi < cfg["tau_adfi"]) & (vv < cfg["tau_vv_db"])
            if cfg["hand_max_m"] is not None:
                pred = pred & (d["covariates_v2"][COV_V2_IDX["hand_m"]] <= float(cfg["hand_max_m"]))
            if cfg["focal_median_px"] > 1:
                pred = median_filter(pred.astype(np.uint8), size=int(cfg["focal_median_px"])) > 0
            zp = np.clip(w[0] * np.clip(adfi, -60.0, 20.0) + w[1] * np.clip(vv, -35.0, 5.0) + w[2], -20.0, 20.0)
            prob = (1.0 / (1.0 + np.exp(-zp))).astype(np.float32)
            if cfg["hand_max_m"] is not None:
                prob = np.where(d["covariates_v2"][COV_V2_IDX["hand_m"]] <= float(cfg["hand_max_m"]), prob, prob * 0.05)
            res_list.append(score_e7_event(prob, pred, pred, d, meta))
        _record(adfi_id, "s1_only", 0, res_list)

    # Opt1_MNDWI_Thresh
    opt1_cfg = cl["Opt1_MNDWI_Thresh"]
    opt1_res = []
    for d, meta in scenes:
        s2 = d["s2_post"]
        clear = (d["s2_valid_mask"] > 0) & (d["s2_cloud_prob"] < 0.50)
        mndwi = (s2[2] - s2[11]) / (s2[2] + s2[11] + 1e-4)
        pred = clear & (mndwi > opt1_cfg["tau_mndwi"])
        prob = np.where(clear, 1.0 / (1.0 + np.exp(-np.clip(opt1_cfg["val_logistic_slope_a"] * (mndwi - opt1_cfg["tau_mndwi"]), -20.0, 20.0))), 0.0).astype(np.float32)
        opt1_res.append(score_e7_event(prob, pred, pred, d, meta))
    _record("Opt1_MNDWI_Thresh", "s1_s2_cloud_filtered", 0, opt1_res)

    print("[E7-EVAL] Finished 4 frozen classical/index baselines.", flush=True)

    # 2. All 10 Frozen Deep Model Families x 3 Seeds (SHA-256 verified before inference)
    for model_id, blk in manifest["deep_models"].items():
        for sd in SEEDS:
            model, sblk = load_frozen_model(model_id, sd, manifest, device)
            for mode in blk["modes"]:
                f_s1 = mode == "s1_only"
                temp = float(sblk["T_s1"] if f_s1 else sblk["T_mm"])
                ev_res = []
                for d, meta in scenes:
                    prob = predict_e7_scene_prob(model, d, device, force_s1_only=f_s1, temperature=temp)
                    pred = prob >= 0.50
                    ev_res.append(score_e7_event(prob, pred, pred, d, meta))
                _record(model_id, mode, sd, ev_res)
                s_all = per_seed_rows[-2 if len(scenes) >= 8 else -1]
                print(
                    f"[E7-EVAL] {model_id:22s} | {mode:20s} | s{sd} | "
                    f"EvMacTempIoU={s_all['event_macro_temp_iou']:.4f} PooledTempIoU={s_all['pooled_temp_iou']:.4f} | "
                    f"EvMacTotIoU={s_all['event_macro_total_iou']:.4f} | BF1@10m={s_all['bf1_tmp_10m_macro']:.4f} | ECE={s_all['ece_temp']:.4f}",
                    flush=True,
                )
            del model
            torch.cuda.empty_cache()
        gc.collect()

    df_ev = pd.DataFrame(per_event_rows)
    df_sd = pd.DataFrame(per_seed_rows)

    for df_out, fname in [(df_ev, "v4_3_e7_per_event.csv"), (df_sd, "v4_3_e7_per_seed_summary.csv")]:
        p = TABLES_DIR / fname
        tmp = p.with_suffix(".csv.tmp")
        df_out.to_csv(tmp, index=False)
        os.replace(tmp, p)

    # 3-Seed Mean ± SD summary table
    mcols = [
        "event_macro_temp_iou", "pooled_temp_iou", "event_macro_temp_f1", "pooled_temp_f1",
        "event_macro_total_iou", "pooled_total_iou", "bf1_tmp_10m_macro", "bf1_tmp_20m_macro",
        "ece_temp", "brier_temp", "upland_fpr", "bare_fpr",
    ]
    g = df_sd.groupby(["event_subset", "mode", "model"], as_index=False)[mcols].agg(["mean", "std"])
    g.columns = ["_".join(c).strip("_") if isinstance(c, tuple) else c for c in g.columns]
    p_sum = TABLES_DIR / "v4_3_e7_summary.csv"
    tmp_s = p_sum.with_suffix(".csv.tmp")
    g.to_csv(tmp_s, index=False)
    os.replace(tmp_s, p_sum)

    print(f"\n=== E7 Blind External Benchmark Summary (ALL 8 Events, 3-Seed Mean, elapsed={time.time()-t0:.0f}s) ===")
    sub = g[g["event_subset"] == "ALL_8_EVENTS"][
        ["mode", "model", "event_macro_temp_iou_mean", "event_macro_temp_iou_std", "pooled_temp_iou_mean", "event_macro_total_iou_mean", "bf1_tmp_10m_macro_mean", "ece_temp_mean", "upland_fpr_mean"]
    ].sort_values(["mode", "event_macro_temp_iou_mean"], ascending=[True, False])
    print(sub.round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
