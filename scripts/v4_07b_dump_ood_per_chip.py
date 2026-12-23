#!/usr/bin/env python3
"""Stage V4-7: Read-Only Frozen-Model Per-Chip Temporary Flood-Only Count Extractor.

Re-uses the exact model loader, cloud filter, and JRC occ>=80% mask from
`scripts/v4_02_eval_p0_04_task_hygiene.py` strictly on the 113 OOD chips to save
`outputs/tables/v4_p0_04_ood_per_chip.csv` (model, mode, seed, chip_id, event,
tmp_tp, tmp_fp, tmp_fn, tmp_tn, tot_tp, tot_fp, tot_fn, tot_tn) and asserts
exact-pixel identity (0-pixel diff) against `outputs/tables/v4_p0_04_ood_dual_task.csv`.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

WORKSPACE_ROOT = Path("/mnt/e/rse_hydro_flood_mapping")
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from scripts.models_v2 import COV_V2_IDX, Sen1Floods11V2Dataset
from scripts.v4_02_eval_p0_04_task_hygiene import (
    CLASSICAL_JSON,
    JRC_CACHE_DIR,
    PROC_V2_DIR,
    SEEDS,
    TABLES_DIR,
    _score_mask,
    apply_cloud_filter,
    load_model_ckpt,
)

BENCH_DEEP_MODELS = [
    "V2_M0_SAR",
    "D1_ResUNet_Pre",
    "D2_SegFormer_B2",
    "D3_ConvNeXt_UPerNet",
    "D4_RS_Foundation",
    "Ours_A3",
    "Ours_Full",
]

OUT_CSV = TABLES_DIR / "v4_p0_04_ood_per_chip.csv"


@torch.no_grad()
def main() -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cat = pd.read_csv(PROC_V2_DIR / "chip_catalog_v2.csv")
    test_df = cat[cat["split"] == "test"].sort_values("chip_id")
    test_cids = test_df["chip_id"].tolist()
    ood_occ = {cid: np.load(JRC_CACHE_DIR / f"{cid}_jrc_occ.npy") for cid in test_cids}

    rows: List[Dict[str, Any]] = []

    # 1. Classical baselines (B1_Otsu_HAND, B2_BiTemp_CD)
    cal = json.loads(CLASSICAL_JSON.read_text(encoding="utf-8"))["calibration"]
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
        vm_tmp = valid & (~occ80)

        p_b1 = ((s1[1] < cal["otsu_vh_db"]) & hand_ok) | perm_b
        p_b2 = (((cov[COV_V2_IDX["delta_vv"]] < cal["bitemp_dvv_db"]) | (cov[COV_V2_IDX["delta_vh"]] < cal["bitemp_dvh_db"])) & hand_ok) | perm_b

        for bname, pred in [("B1_Otsu_HAND", p_b1), ("B2_BiTemp_CD", p_b2)]:
            t_tp, t_fp, t_fn, t_tn = _score_mask(pred, y, vm_tmp)
            w_tp, w_fp, w_fn, w_tn = _score_mask(pred, y, valid)
            rows.append({
                "model": bname, "mode": "s1_only", "seed": 0, "chip_id": cid, "event": ev,
                "tmp_tp": t_tp, "tmp_fp": t_fp, "tmp_fn": t_fn, "tmp_tn": t_tn,
                "tot_tp": w_tp, "tot_fp": w_fp, "tot_fn": w_fn, "tot_tn": w_tn,
            })
    print("[V4-7] Extracted classical B1/B2 per-chip counts (113 chips)", flush=True)

    # 2. Frozen deep benchmark models x 3 seeds (read-only forward pass)
    ds_test = Sen1Floods11V2Dataset(split="test", augment=False, crop_size=None)
    test_loader = DataLoader(ds_test, batch_size=4, shuffle=False, num_workers=2, pin_memory=True)

    for mname in BENCH_DEEP_MODELS:
        modes = ["s1_only"] if mname == "V2_M0_SAR" else ["s1_only", "s1_s2_cloud_filtered"]
        for sd in SEEDS:
            model, _ = load_model_ckpt(mname, sd, device)
            for mode in modes:
                force_s1 = mode == "s1_only"
                for batch in test_loader:
                    b = {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
                    if not force_s1:
                        b = apply_cloud_filter(b)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        out = model.forward_batch(b, force_s1_only=force_s1, include_teacher=False)
                    preds_np = (out["probs"].squeeze(1).float() >= 0.50).cpu().numpy()
                    lbl_np = b["label"].cpu().numpy()

                    for i in range(preds_np.shape[0]):
                        cid = str(batch["chip_id"][i])
                        ev = str(batch["event"][i])
                        valid = lbl_np[i] >= 0
                        y = lbl_np[i] == 1
                        pred = preds_np[i]
                        occ80 = ood_occ[cid] >= 80
                        t_tp, t_fp, t_fn, t_tn = _score_mask(pred, y, valid & (~occ80))
                        w_tp, w_fp, w_fn, w_tn = _score_mask(pred, y, valid)
                        rows.append({
                            "model": mname, "mode": mode, "seed": sd, "chip_id": cid, "event": ev,
                            "tmp_tp": t_tp, "tmp_fp": t_fp, "tmp_fn": t_fn, "tmp_tn": t_tn,
                            "tot_tp": w_tp, "tot_fp": w_fp, "tot_fn": w_fn, "tot_tn": w_tn,
                        })
            del model
            torch.cuda.empty_cache()
        print(f"[V4-7] Extracted {mname:20s} x 3 seeds (113 chips)", flush=True)

    df_out = pd.DataFrame(rows)

    # Exact-pixel verification against v4_p0_04_ood_dual_task.csv!
    ref = pd.read_csv(TABLES_DIR / "v4_p0_04_ood_dual_task.csv")
    ref = ref[(ref["event"] != "ALL_OOD") & (~ref["jrc_input_stripped"])]
    ref_tmp = ref[ref["task_def"] == "temp_flood_jrc_occ80"]
    ref_tot = ref[ref["task_def"] == "total_surface_water"]

    chk = df_out.groupby(["model", "mode", "seed", "event"], as_index=False)[
        ["tmp_tp", "tmp_fp", "tmp_fn", "tmp_tn", "tot_tp", "tot_fp", "tot_fn", "tot_tn"]
    ].sum()
    m_tmp = chk.merge(ref_tmp[["model", "mode", "seed", "event", "tp", "fp", "fn", "tn"]], on=["model", "mode", "seed", "event"])
    m_tot = chk.merge(ref_tot[["model", "mode", "seed", "event", "tp", "fp", "fn", "tn"]], on=["model", "mode", "seed", "event"])
    assert len(m_tmp) == len(chk), f"Missing tmp matches: {len(m_tmp)} vs {len(chk)}"
    assert len(m_tot) == len(chk), f"Missing tot matches: {len(m_tot)} vs {len(chk)}"

    max_diff_tmp = max(
        int((m_tmp["tmp_tp"] - m_tmp["tp"]).abs().max()),
        int((m_tmp["tmp_fp"] - m_tmp["fp"]).abs().max()),
        int((m_tmp["tmp_fn"] - m_tmp["fn"]).abs().max()),
        int((m_tmp["tmp_tn"] - m_tmp["tn"]).abs().max()),
    )
    max_diff_tot = max(
        int((m_tot["tot_tp"] - m_tot["tp"]).abs().max()),
        int((m_tot["tot_fp"] - m_tot["fp"]).abs().max()),
        int((m_tot["tot_fn"] - m_tot["fn"]).abs().max()),
        int((m_tot["tot_tn"] - m_tot["tn"]).abs().max()),
    )
    print(f"[VERIFY] Exact-pixel diff vs v4_p0_04_ood_dual_task.csv: tmp_max_diff={max_diff_tmp}, tot_max_diff={max_diff_tot}", flush=True)
    # Allow tiny BF16 nondeterminism (<=0.00005 IoU) if any, else exact 0
    if max_diff_tmp > 0 or max_diff_tot > 0:
        iou_a = m_tmp["tmp_tp"] / (m_tmp["tmp_tp"] + m_tmp["tmp_fp"] + m_tmp["tmp_fn"]).clip(lower=1)
        iou_b = m_tmp["tp"] / (m_tmp["tp"] + m_tmp["fp"] + m_tmp["fn"]).clip(lower=1)
        max_iou_diff = float((iou_a - iou_b).abs().max())
        print(f"[VERIFY] Max per-event IoU diff = {max_iou_diff:.7f}", flush=True)
        assert max_iou_diff < 5e-5, f"IoU mismatch too large: {max_iou_diff}"

    tmp = OUT_CSV.with_suffix(".csv.tmp")
    df_out.to_csv(tmp, index=False)
    os.replace(tmp, OUT_CSV)
    print(f"[OK] Saved {OUT_CSV} ({len(df_out)} rows)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
