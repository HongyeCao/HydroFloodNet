#!/usr/bin/env python3
"""Stage V2-3 Classical & Operational Baselines Evaluation (`B1_Otsu_HAND`, `B2_BiTemp_CD`, `B3_CEMS_GFM`).

Evaluates on BOTH:
  - All 113 strict OOD HandLabeled test chips (`Bolivia`, `Somalia`, `Spain`, `Sri-Lanka`)
  - All 3 contiguous 25.6 x 25.6 km Wall-to-Wall floodplains (`Morocco`, `Thessaly EMSR692`, `Guaiba Brazil`)

Baselines:
  1. B1_Otsu_HAND: Single-date SAR bimodal Otsu thresholding (calibrated on train events' VH) + HAND <= 15 m + JRC permanent water.
  2. B2_BiTemp_CD: Bi-temporal SAR log-ratio change detection (`delta_vv < tau_vv` or `delta_vh < tau_vh`,
                   thresholds calibrated strictly on `train` events by maximizing pooled IoU) + HAND <= 15 m + permanent water.
  3. B3_CEMS_GFM : Official Copernicus Global Flood Monitoring operational ensemble product (`gfm_observed_water`
                   and `gfm_flood_mask`) evaluated on the 3 Wall-to-Wall floodplains against cloud-free S2 optical reference
                   (and CEMS EMSR692 on Thessaly).

Saves per-chip predictions & metrics to `outputs/tables/v2_classical_baselines.json`.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from skimage.filters import threshold_otsu

WORKSPACE_ROOT = Path("/mnt/e/rse_hydro_flood_mapping")
PROC_V2_DIR = WORKSPACE_ROOT / "data" / "processed_v2"
W2W_DIR = PROC_V2_DIR / "wall_to_wall"
OUT_JSON = WORKSPACE_ROOT / "outputs" / "tables" / "v2_classical_baselines.json"

COV_IDX = {
    "s1_pre_vv": 0,
    "s1_pre_vh": 1,
    "delta_vv": 2,
    "delta_vh": 3,
    "s1_angle": 4,
    "ndvi_pre": 5,
    "wc_bare_sparse": 6,
    "wc_perm_water": 7,
    "wc_tree": 8,
    "wc_cropland": 9,
    "wc_builtup": 10,
    "elevation_m": 11,
    "slope_deg": 12,
    "upa_km2": 13,
    "hand_m": 14,
}


def compute_binary_metrics(pred: np.ndarray, target: np.ndarray, valid: np.ndarray) -> Dict[str, float]:
    p = (pred > 0) & valid
    t = (target == 1) & valid
    tp = int((p & t).sum())
    fp = int((p & (~t) & valid).sum())
    fn = int(((~p) & t).sum())
    tn = int(((~p) & (~t) & valid).sum())
    iou = tp / max(1, tp + fp + fn)
    f1 = (2 * tp) / max(1, 2 * tp + fp + fn)
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    return {"iou": iou, "f1": f1, "precision": prec, "recall": rec, "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def calibrate_thresholds_on_train(cat: pd.DataFrame) -> Dict[str, float]:
    """Calibrate B1 global Otsu VH threshold & B2 bi-temporal change thresholds strictly on `train` events."""
    train_df = cat[(cat["split"] == "train") & (cat["valid_px"] > 0)]

    # 1. Sample VH values across train chips for global bimodal Otsu threshold
    vh_samples = []
    # Also accumulate grid-search confusion for delta_vv & delta_vh thresholds
    grid_dvv = np.linspace(-6.0, -1.0, 21)
    grid_dvh = np.linspace(-7.0, -1.5, 23)
    tp_vv = np.zeros(len(grid_dvv), dtype=np.int64)
    fp_vv = np.zeros(len(grid_dvv), dtype=np.int64)
    fn_vv = np.zeros(len(grid_dvv), dtype=np.int64)
    tp_vh = np.zeros(len(grid_dvh), dtype=np.int64)
    fp_vh = np.zeros(len(grid_dvh), dtype=np.int64)
    fn_vh = np.zeros(len(grid_dvh), dtype=np.int64)

    for cid in train_df["chip_id"]:
        with np.load(PROC_V2_DIR / f"{cid}.npz") as z:
            s1 = z["s1"]
            cov = z["covariates_v2"]
            lbl = z["label"]
            jrc = z["jrc_perm_water"] > 0
            valid = (lbl >= 0) & (z["s1_valid_mask"] > 0)
            if not valid.any():
                continue

            vh = s1[1][valid]
            vh_samples.append(vh[::32])

            hand_ok = cov[COV_IDX["hand_m"]] <= 15.0
            perm = jrc | (cov[COV_IDX["wc_perm_water"]] > 0.5)
            dvv = cov[COV_IDX["delta_vv"]]
            dvh = cov[COV_IDX["delta_vh"]]
            y = lbl == 1

            for i, tau in enumerate(grid_dvv):
                pred = ((dvv < tau) & hand_ok) | perm
                tp_vv[i] += int((pred & y & valid).sum())
                fp_vv[i] += int((pred & (~y) & valid).sum())
                fn_vv[i] += int(((~pred) & y & valid).sum())

            for i, tau in enumerate(grid_dvh):
                pred = ((dvh < tau) & hand_ok) | perm
                tp_vh[i] += int((pred & y & valid).sum())
                fp_vh[i] += int((pred & (~y) & valid).sum())
                fn_vh[i] += int(((~pred) & y & valid).sum())

    vh_all = np.concatenate(vh_samples)
    otsu_vh = float(threshold_otsu(vh_all[(vh_all > -35.0) & (vh_all < 0.0)]))

    ious_vv = tp_vv / np.maximum(1, tp_vv + fp_vv + fn_vv)
    ious_vh = tp_vh / np.maximum(1, tp_vh + fp_vh + fn_vh)
    best_dvv = float(grid_dvv[int(np.argmax(ious_vv))])
    best_dvh = float(grid_dvh[int(np.argmax(ious_vh))])

    print(
        f"[CLASSICAL] Calibrated strictly on 274 train chips: "
        f"B1 Otsu_VH={otsu_vh:.2f} dB | B2 best_delta_vv={best_dvv:.2f} dB (train IoU={ious_vv.max():.4f}), "
        f"best_delta_vh={best_dvh:.2f} dB (train IoU={ious_vh.max():.4f})"
    )
    return {"otsu_vh_db": otsu_vh, "bitemp_dvv_db": best_dvv, "bitemp_dvh_db": best_dvh}


def main() -> int:
    t0 = time.time()
    cat = pd.read_csv(PROC_V2_DIR / "chip_catalog_v2.csv")
    cal = calibrate_thresholds_on_train(cat)

    # Evaluate B1_Otsu_HAND & B2_BiTemp_CD on all 113 OOD test chips
    test_df = cat[cat["split"] == "test"].sort_values("chip_id")
    per_chip: Dict[str, List[Dict[str, Any]]] = {"B1_Otsu_HAND": [], "B2_BiTemp_CD": []}

    for _, row in test_df.iterrows():
        cid = str(row["chip_id"])
        ev = str(row["event"])
        with np.load(PROC_V2_DIR / f"{cid}.npz") as z:
            s1 = z["s1"]
            cov = z["covariates_v2"]
            lbl = z["label"]
            jrc = z["jrc_perm_water"] > 0
            valid = (lbl >= 0) & (z["s1_valid_mask"] > 0)
            hand = cov[COV_IDX["hand_m"]]
            hand_ok = hand <= 15.0
            perm = jrc | (cov[COV_IDX["wc_perm_water"]] > 0.5)

            pred_b1 = ((s1[1] < cal["otsu_vh_db"]) & hand_ok) | perm
            pred_b2 = (((cov[COV_IDX["delta_vv"]] < cal["bitemp_dvv_db"]) | (cov[COV_IDX["delta_vh"]] < cal["bitemp_dvh_db"])) & hand_ok) | perm

            for name, pred in [("B1_Otsu_HAND", pred_b1), ("B2_BiTemp_CD", pred_b2)]:
                m = compute_binary_metrics(pred, lbl, valid)
                # Upland FPR (HAND > 15 m) & Bare-sand FPR (wc_bare == 1 & HAND > 10 m)
                up_m = valid & (hand > 15.0) & (lbl == 0)
                sand_m = valid & (cov[COV_IDX["wc_bare_sparse"]] > 0.5) & (hand > 10.0) & (lbl == 0)
                m["chip_id"] = cid
                m["event"] = ev
                m["upland_fp"] = int((pred & up_m).sum())
                m["upland_neg"] = int(up_m.sum())
                m["sand_fp"] = int((pred & sand_m).sum())
                m["sand_neg"] = int(sand_m.sum())
                per_chip[name].append(m)

    ood_summary: Dict[str, Any] = {}
    for name, rows in per_chip.items():
        tp = sum(r["tp"] for r in rows)
        fp = sum(r["fp"] for r in rows)
        fn = sum(r["fn"] for r in rows)
        tn = sum(r["tn"] for r in rows)
        iou = tp / max(1, tp + fp + fn)
        f1 = 2 * tp / max(1, 2 * tp + fp + fn)
        up_fpr = sum(r["upland_fp"] for r in rows) / max(1, sum(r["upland_neg"] for r in rows))
        sand_fpr = sum(r["sand_fp"] for r in rows) / max(1, sum(r["sand_neg"] for r in rows))
        ood_summary[name] = {
            "pooled_iou": iou,
            "pooled_f1": f1,
            "precision": tp / max(1, tp + fp),
            "recall": tp / max(1, tp + fn),
            "upland_fpr": up_fpr,
            "sand_fpr": sand_fpr,
            "per_chip": rows,
        }
        print(f"[CLASSICAL][OOD-113] {name:14s} | IoU={iou:.4f} | F1={f1:.4f} | UplandFPR={up_fpr:.5f} | SandFPR={sand_fpr:.5f}")

    # Evaluate B1_Otsu_HAND, B2_BiTemp_CD, and B3_CEMS_GFM on all 3 Wall-to-Wall floodplains
    w2w_cat = pd.read_csv(W2W_DIR / "wall_to_wall_catalog.csv")
    w2w_results: List[Dict[str, Any]] = []
    for _, row in w2w_cat.iterrows():
        sid = str(row["site_id"])
        with np.load(WORKSPACE_ROOT / row["tensor_path"]) as z:
            s1 = z["s1_post"]
            cov = z["covariates_v2"]
            jrc = z["jrc_perm_water"] > 0
            s2_ref = z["s2_ref_water"]
            gfm_obs = z["gfm_observed_water"] > 0
            gfm_fl = z["gfm_flood_mask"] > 0
            emsr = z["emsr_flood_mask"]
            valid = (s2_ref >= 0) & (z["s1_valid_mask"] > 0)
            hand_ok = cov[COV_IDX["hand_m"]] <= 15.0
            perm = jrc | (cov[COV_IDX["wc_perm_water"]] > 0.5)

            pred_b1 = ((s1[1] < cal["otsu_vh_db"]) & hand_ok) | perm
            pred_b2 = (((cov[COV_IDX["delta_vv"]] < cal["bitemp_dvv_db"]) | (cov[COV_IDX["delta_vh"]] < cal["bitemp_dvh_db"])) & hand_ok) | perm
            pred_b3 = gfm_obs | gfm_fl

            for bname, pred in [("B1_Otsu_HAND", pred_b1), ("B2_BiTemp_CD", pred_b2), ("B3_CEMS_GFM", pred_b3)]:
                m_s2 = compute_binary_metrics(pred, s2_ref, valid)
                rec = {
                    "site_id": sid,
                    "biome_class": str(row["biome_class"]),
                    "model": bname,
                    "ref_type": "s2_cloud_free_water",
                    "iou": m_s2["iou"],
                    "f1": m_s2["f1"],
                    "precision": m_s2["precision"],
                    "recall": m_s2["recall"],
                }
                if (emsr >= 0).any():
                    m_e = compute_binary_metrics(pred, emsr, (emsr >= 0) & (z["s1_valid_mask"] > 0))
                    rec["emsr_iou"] = m_e["iou"]
                    rec["emsr_f1"] = m_e["f1"]
                else:
                    rec["emsr_iou"] = float("nan")
                    rec["emsr_f1"] = float("nan")
                w2w_results.append(rec)
                print(
                    f"[CLASSICAL][W2W] {sid:26s} | {bname:14s} | vs S2 IoU={m_s2['iou']:.4f} (F1={m_s2['f1']:.4f})"
                    + (f" | vs EMSR IoU={rec['emsr_iou']:.4f}" if np.isfinite(rec["emsr_iou"]) else "")
                )

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(
        json.dumps(
            {
                "calibration": cal,
                "ood_test": ood_summary,
                "wall_to_wall": w2w_results,
                "elapsed_s": round(time.time() - t0, 1),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"[CLASSICAL] Saved -> {OUT_JSON} in {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
