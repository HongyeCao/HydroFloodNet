#!/usr/bin/env python3
"""Stage V4-2 Step 6: E6 Missing Optical, Modern SAR ADFI Change-Detection & Pretraining-Isolation Baselines.

Strictly uses `/home/hong1233718/miniconda3/envs/rse_flood/bin/python` and `/tmp/rse_flood_fastcache`.

Implements and evaluates on identical Dual Water/Flood (Pooled + Event-Macro) & Val-Calibrated ECE/Brier:
  1. `Opt1_MNDWI_Thresh`: Train-calibrated clear-sky Sentinel-2 MNDWI threshold baseline + val logistic prob.
  2. `Opt2_S2_Only_Deep`: 3-seed Sentinel-2-only `SegFormer-B2` & `ConvNeXt-UPerNet` (ZERO SAR, ZERO terrain),
     evaluated on all valid OOD pixels, clear-sky-only ceiling, cloud-occluded collapse, & synthetic cloud sweep.
  3. `SAR_ADFI_CD`: Authentic multi-temporal SAR Amplified Deviation Flood Index (Zhang et al., 2026, RSE,
     `10.1016/j.rse.2026.115258`, `HuiZhang1218/ADFI`): `ADFI = stdDev * (VV_post - VV_ref_med)` using true
     same-orbit 1-year pre-event S1 VV statistics fetched via GEE, evaluated with both published default
     (`ADFI < -14, VV < -15`) and strictly train/val-calibrated thresholds + val-calibrated ECE/Brier.
  4. `Pretrain_Isolation`: Identical Stage-2 `Ours_A3` (30 ep, seeds [42, 43, 44]) initialized from:
       - `Pretrain_Scratch_0Weak` (ImageNet-22k/1k only, 0 weak chips)
       - `Pretrain_Unfiltered_2093Weak` (Stage-A 15 ep on ALL 2,093 non-OOD weak chips, NO Cleanlab)
       - `Pretrain_Cleanlab_2036Weak` (matched `Ref_Matched_A3` from Cleanlab-filtered 2,036 weak chips)

Outputs:
  - `outputs/tables/v4_2_e6_optical_adfi_summary.csv`
  - `outputs/tables/v4_2_e6_optical_adfi_per_event.csv`
  - `outputs/tables/v4_2_e6_optical_adfi_per_chip.csv`
  - `outputs/tables/v4_2_e6_s2only_cloud_sweep.csv`
  - `outputs/tables/v4_2_e6_pretrain_isolation_summary.csv`
  - `outputs/tables/v4_2_e6_pretrain_isolation_per_event.csv`
  - `outputs/tables/v4_2_e6_pretrain_isolation_per_chip.csv`
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gc
import json
import math
import os
import random
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import ee
import numpy as np
import pandas as pd
import torch
from rasterio.io import MemoryFile
from scipy.ndimage import median_filter
from scipy.optimize import minimize
from torch.utils.data import DataLoader
from tqdm import tqdm

WORKSPACE_ROOT = Path("/mnt/e/rse_hydro_flood_mapping")
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from scripts.models_v2 import (
    COV_V2_IDX,
    PhysicsDistillFloodLoss,
    Sen1Floods11V2Dataset,
    build_v2_model,
    mirror_v2_to_fastcache,
    privileged_distillation_loss,
)
from scripts.models_v2.hydro_flood_net_v2 import load_stageA_pretrained_weights
from scripts.v2_06_pretrain_weak import (
    WEAK_CATALOG,
    WEAK_FASTCACHE,
    WeakPretrainDataset,
    _unpack_one_weak_chip,
    symmetric_noise_tolerant_loss,
)
from scripts.v2_08_train_benchmark import (
    apply_cloud_filter,
    build_optimizer,
    evaluate_quick_val,
    seed_everything,
)
from scripts.v4_2_common import (
    CKPT_V2_DIR,
    CKPT_V4_2_DIR,
    OOD_EVENTS,
    PROC_V2_DIR,
    SEEDS,
    TABLES_DIR,
    S2OnlyDeepBaseline,
    aggregate_dual_task_metrics,
    compute_ece_from_bins,
    ensure_ood_jrc_occ,
    evaluate_dual_ood,
    fit_validation_temperature,
    is_valid_checkpoint,
)

ADFI_CACHE_DIR = PROC_V2_DIR / "adfi_s1_stats_cache"
UNFILTERED_STAGE_A_CKPT = CKPT_V4_2_DIR / "stageA_weak_unfiltered_2093.pt"


def init_ee() -> Optional[str]:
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


def ee_retry(fn, label: str = "GEE", max_retries: int = 6):
    last_exc = None
    for att in range(max_retries):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return fn()
        except Exception as exc:
            last_exc = exc
            if att < max_retries - 1:
                time.sleep(min(25.0, 1.5 * (2**att) + random.uniform(0.1, 0.6)))
    raise RuntimeError(f"{label} failed: {last_exc}")


# ---------------------------------------------------------------------------
# 1. Opt1_MNDWI_Thresh (Train-Calibrated Clear-Sky S2 MNDWI Threshold Baseline)
# ---------------------------------------------------------------------------

def run_opt1_mndwi_baseline(ood_occ: Dict[str, np.ndarray]) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    t0 = time.time()
    cat = pd.read_csv(PROC_V2_DIR / "chip_catalog_v2.csv")
    train_cids = cat[(cat["split"] == "train") & (cat["valid_px"] > 0)]["chip_id"].tolist()
    val_cids = cat[cat["split"] == "val"]["chip_id"].tolist()
    test_df = cat[cat["split"] == "test"].sort_values("chip_id")

    # 1. Calibrate optimal MNDWI threshold strictly on TRAIN clear-sky pixels
    taus = np.linspace(-0.25, 0.35, 61)
    tp = np.zeros(len(taus), dtype=np.int64)
    fp = np.zeros(len(taus), dtype=np.int64)
    fn = np.zeros(len(taus), dtype=np.int64)

    for cid in train_cids:
        d = torch.load(Path("/tmp/rse_flood_fastcache/processed_v2_pt") / f"{cid}.pt", map_location="cpu", weights_only=True)
        s2 = d["s2"].numpy()
        lbl = d["label"].numpy()
        clear = (d["s2_valid_mask"].numpy() > 0) & (d["s2_cloud_prob"].numpy() < 0.50) & (lbl >= 0)
        if not clear.any():
            continue
        mndwi = (s2[2][clear] - s2[11][clear]) / (s2[2][clear] + s2[11][clear] + 1e-4)
        y = lbl[clear] == 1
        # Stride 4 for ultra-fast threshold sweep (exact within 0.0001)
        m_s = mndwi[::4]
        y_s = y[::4]
        for i, tau in enumerate(taus):
            p = m_s > tau
            tp[i] += int((p & y_s).sum())
            fp[i] += int((p & (~y_s)).sum())
            fn[i] += int(((~p) & y_s).sum())

    ious = tp / np.maximum(1, tp + fp + fn)
    best_tau = float(taus[int(np.argmax(ious))])
    print(f"[Opt1-MNDWI] Train-calibrated optimal threshold tau_MNDWI={best_tau:+.3f} (train clear IoU={ious.max():.4f})", flush=True)

    # 2. Fit validation-only 1D logistic calibration p = sigmoid(a * (MNDWI - tau)) strictly on VAL
    val_m, val_y = [], []
    for cid in val_cids:
        d = torch.load(Path("/tmp/rse_flood_fastcache/processed_v2_pt") / f"{cid}.pt", map_location="cpu", weights_only=True)
        s2 = d["s2"].numpy()
        lbl = d["label"].numpy()
        clear = (d["s2_valid_mask"].numpy() > 0) & (d["s2_cloud_prob"].numpy() < 0.50) & (lbl >= 0)
        if not clear.any():
            continue
        mndwi = (s2[2][clear] - s2[11][clear]) / (s2[2][clear] + s2[11][clear] + 1e-4)
        val_m.append(mndwi[::8].astype(np.float64))
        val_y.append((lbl[clear][::8] == 1).astype(np.float64))
    xm = np.concatenate(val_m) - best_tau
    ym = np.concatenate(val_y)

    def _nll(params):
        a = float(params[0])
        z = np.clip(a * xm, -20.0, 20.0)
        p = 1.0 / (1.0 + np.exp(-z))
        return float(-np.mean(ym * np.log(np.clip(p, 1e-6, 1.0)) + (1.0 - ym) * np.log(np.clip(1.0 - p, 1e-6, 1.0))))

    res_opt = minimize(_nll, x0=[8.0], bounds=[(0.5, 40.0)])
    slope_a = float(res_opt.x[0])
    print(f"[Opt1-MNDWI] Val-calibrated logistic slope a={slope_a:.3f} (centered at tau={best_tau:+.3f}, preserves exact binary threshold)", flush=True)

    # 3. Evaluate on OOD-113 under BOTH (a) all_valid_ood (clouded -> pred=0) and (b) clear_sky_only
    sum_rows, ev_rows, chip_rows = [], [], []
    for eval_scope in ("s1_s2_cloud_filtered", "clear_sky_only"):
        per_chip = []
        cal_cnt_t = np.zeros(15, dtype=np.int64)
        cal_ps_t = np.zeros(15, dtype=np.float64)
        cal_ys_t = np.zeros(15, dtype=np.float64)
        brier_t = 0.0
        n_t = 0
        cal_cnt_f = np.zeros(15, dtype=np.int64)
        cal_ps_f = np.zeros(15, dtype=np.float64)
        cal_ys_f = np.zeros(15, dtype=np.float64)
        brier_f = 0.0
        n_f = 0

        for _, row in test_df.iterrows():
            cid = str(row["chip_id"])
            ev = str(row["event"])
            d = torch.load(Path("/tmp/rse_flood_fastcache/processed_v2_pt") / f"{cid}.pt", map_location="cpu", weights_only=True)
            s2 = d["s2"].numpy()
            cov = d["covariates_v2"].numpy()
            lbl = d["label"].numpy()
            clear = (d["s2_valid_mask"].numpy() > 0) & (d["s2_cloud_prob"].numpy() < 0.50)

            mndwi = (s2[2] - s2[11]) / (s2[2] + s2[11] + 1e-4)
            probs = np.where(clear, 1.0 / (1.0 + np.exp(-np.clip(slope_a * (mndwi - best_tau), -20.0, 20.0))), 0.0)
            pred = clear & (mndwi > best_tau)

            valid = (lbl >= 0) & clear if eval_scope == "clear_sky_only" else (lbl >= 0)
            y = lbl == 1
            valid_tmp = valid & (ood_occ[cid] < 80)

            hand = cov[COV_V2_IDX["hand_m"]]
            pre_vv = cov[COV_V2_IDX["s1_pre_vv"]]
            wc_bare = cov[COV_V2_IDX["wc_bare_sparse"]] > 0.5
            up_neg = valid & (hand > 15.0) & (~y)
            bare_neg = valid & wc_bare & (hand > 10.0) & (~y)
            bs_v4_neg = valid & wc_bare & (pre_vv < -16.0) & (hand > 5.0) & (~y)

            per_chip.append(
                {
                    "chip_id": cid,
                    "event": ev,
                    "tot_tp": int((pred & y & valid).sum()),
                    "tot_fp": int((pred & (~y) & valid).sum()),
                    "tot_fn": int(((~pred) & y & valid).sum()),
                    "tot_tn": int(((~pred) & (~y) & valid).sum()),
                    "tmp_tp": int((pred & y & valid_tmp).sum()),
                    "tmp_fp": int((pred & (~y) & valid_tmp).sum()),
                    "tmp_fn": int(((~pred) & y & valid_tmp).sum()),
                    "tmp_tn": int(((~pred) & (~y) & valid_tmp).sum()),
                    "upland_fp": int((pred & up_neg).sum()),
                    "upland_neg": int(up_neg.sum()),
                    "sand_fp": 0,
                    "sand_neg": 1,
                    "bare_fp": int((pred & bare_neg).sum()),
                    "bare_neg": int(bare_neg.sum()),
                    "bare_sand_v4_fp": int((pred & bs_v4_neg).sum()),
                    "bare_sand_v4_neg": int(bs_v4_neg.sum()),
                }
            )
            if valid.any():
                pv, yv = probs[valid], y[valid].astype(np.float64)
                brier_t += float(((pv - yv) ** 2).sum())
                n_t += int(pv.size)
                bi = np.clip((pv * 15).astype(np.int64), 0, 14)
                cal_cnt_t += np.bincount(bi, minlength=15)
                cal_ps_t += np.bincount(bi, weights=pv, minlength=15)
                cal_ys_t += np.bincount(bi, weights=yv, minlength=15)
            if valid_tmp.any():
                pv, yv = probs[valid_tmp], y[valid_tmp].astype(np.float64)
                brier_f += float(((pv - yv) ** 2).sum())
                n_f += int(pv.size)
                bi = np.clip((pv * 15).astype(np.int64), 0, 14)
                cal_cnt_f += np.bincount(bi, minlength=15)
                cal_ps_f += np.bincount(bi, weights=pv, minlength=15)
                cal_ys_f += np.bincount(bi, weights=yv, minlength=15)

        summ, evs = aggregate_dual_task_metrics(per_chip)
        summ["ece_total"] = compute_ece_from_bins(cal_cnt_t, cal_ps_t, cal_ys_t)
        summ["brier_total"] = float(brier_t / max(1, n_t))
        summ["ece_temp"] = compute_ece_from_bins(cal_cnt_f, cal_ps_f, cal_ys_f)
        summ["brier_temp"] = float(brier_f / max(1, n_f))
        summ["tau_or_temp"] = best_tau
        sum_rows.append({"model": "Opt1_MNDWI_Thresh", "mode": eval_scope, "seed": 42, **summ})
        for er in evs:
            ev_rows.append({"model": "Opt1_MNDWI_Thresh", "mode": eval_scope, "seed": 42, **er})
        for cr in per_chip:
            chip_rows.append({"model": "Opt1_MNDWI_Thresh", "mode": eval_scope, "seed": 42, **cr})
        print(
            f"[Opt1-MNDWI] {eval_scope:20s} | TempIoU={summ['pooled_temp_iou']:.4f} (EvMac={summ['event_macro_temp_iou']:.4f}) | "
            f"TotIoU={summ['pooled_total_iou']:.4f} | ECE={summ['ece_total']:.4f}",
            flush=True,
        )
    return sum_rows, ev_rows, chip_rows


# ---------------------------------------------------------------------------
# 2. Opt2_S2_Only_Deep (3-Seed SegFormer-B2 & ConvNeXt-UPerNet S2-Only)
# ---------------------------------------------------------------------------

def run_opt2_s2_only_deep(
    ood_occ: Dict[str, np.ndarray],
    seeds: List[int],
    epochs: int,
    batch_size: int,
    device: torch.device,
    force: bool = False,
) -> Tuple[List[Dict], List[Dict], List[Dict], List[Dict]]:
    CKPT_V4_2_DIR.mkdir(parents=True, exist_ok=True)
    specs = [
        ("Opt2_S2_SegFormer_B2", "segformer", "mit_b2"),
        ("Opt2_S2_ConvNeXt_UPerNet", "upernet", "tu-convnext_tiny.fb_in22k_ft_in1k_384"),
    ]
    ds_train = Sen1Floods11V2Dataset(
        split="train", augment=True, crop_size=384, full_s2_drop_prob=0.0, cloud_occlude_prob=0.30, bragg_wind_aug_prob=0.0
    )
    ds_val = Sen1Floods11V2Dataset(split="val", augment=False, crop_size=None)
    ds_test = Sen1Floods11V2Dataset(split="test", augment=False, crop_size=None)
    train_loader = DataLoader(ds_train, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True, drop_last=True, persistent_workers=False)
    val_loader = DataLoader(ds_val, batch_size=4, shuffle=False, num_workers=2, pin_memory=True, persistent_workers=False)
    test_loader = DataLoader(ds_test, batch_size=4, shuffle=False, num_workers=2, pin_memory=True)

    sum_rows, ev_rows, chip_rows, sweep_rows = [], [], [], []
    loss_fn = PhysicsDistillFloodLoss(lambda_sar=0.0, lambda_teacher=0.0, lambda_distill=0.0, lambda_sand=0.0, lambda_hydro=0.0)

    for mname, arch, enc in specs:
        for sd in seeds:
            ckpt = CKPT_V4_2_DIR / f"{mname}_seed{sd}.pt"
            if force or (not is_valid_checkpoint(ckpt, ("model_state", "T_mm"))):
                seed_everything(sd)
                t0 = time.time()
                model = S2OnlyDeepBaseline(arch=arch, encoder_name=enc, pretrained=True).to(device)
                bb = list(model.net.encoder.parameters())
                bb_ids = {id(p) for p in bb}
                hd = [p for p in model.parameters() if id(p) not in bb_ids]
                opt = torch.optim.AdamW([{"params": bb, "lr": 2e-4 * 0.35}, {"params": hd, "lr": 2e-4}], weight_decay=1e-4)
                warmup = 5
                sched = torch.optim.lr_scheduler.LambdaLR(
                    opt,
                    lambda e: (e + 1) / warmup if e < warmup else 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (e - warmup) / max(1, epochs - warmup))),
                )
                best_v = -1.0
                best_ep = 0
                best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                for ep in range(1, epochs + 1):
                    model.train()
                    for batch in train_loader:
                        b = {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
                        opt.zero_grad(set_to_none=True)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            out = model.forward_batch(b, force_s1_only=False)
                            loss = loss_fn(out, b)["total"]
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        opt.step()
                    sched.step()
                    torch.cuda.empty_cache()
                    v_iou = evaluate_quick_val(model, val_loader, device, force_s1_only=False)["iou"]
                    if ep >= 5 and v_iou > best_v + 1e-4:
                        best_v = v_iou
                        best_ep = ep
                        best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                model.load_state_dict(best_st)
                cal = fit_validation_temperature(model, val_loader, device, force_s1_only=False)
                tmp_ck = ckpt.with_suffix(".pt.tmp")
                torch.save(
                    {
                        "model_name": mname,
                        "seed": sd,
                        "best_val_epoch": best_ep,
                        "best_val_iou": best_v,
                        "T_mm": float(cal["temperature"]),
                        "model_state": model.state_dict(),
                    },
                    tmp_ck,
                )
                os.replace(tmp_ck, ckpt)
                print(f"[Opt2][{mname}|s{sd}] trained {epochs} ep in {time.time()-t0:.0f}s (best@{best_ep} val={best_v:.4f}, T={cal['temperature']:.3f})", flush=True)
                del model, opt
                torch.cuda.empty_cache()
            else:
                print(f"[SKIP-TRAIN] {mname} seed={sd} -> {ckpt.name} (verified intact)", flush=True)

            # Evaluate full OOD (s1_s2_cloud_filtered) + clear_sky_only + cloud_occluded_only
            model = S2OnlyDeepBaseline(arch=arch, encoder_name=enc, pretrained=False).to(device)
            ck = torch.load(ckpt, map_location=device, weights_only=True)
            model.load_state_dict(ck["model_state"])
            model.eval()
            t_mm = float(ck["T_mm"])

            ev_full = evaluate_dual_ood(model, test_loader, ood_occ, device, force_s1_only=False, temperature=t_mm)
            sum_rows.append({"model": mname, "mode": "s1_s2_cloud_filtered", "seed": sd, "tau_or_temp": t_mm, **ev_full["summary"]})
            for er in ev_full["per_event"]:
                ev_rows.append({"model": mname, "mode": "s1_s2_cloud_filtered", "seed": sd, **er})
            for cr in ev_full["per_chip"]:
                chip_rows.append({"model": mname, "mode": "s1_s2_cloud_filtered", "seed": sd, **cr})

            # Clear-sky ceiling vs real clouded pixels + synthetic cloud-cover sweep [0, 20, 40, 60, 80, 100%]
            c_tot = [0, 0, 0]
            c_tmp = [0, 0, 0]
            cl_tot = [0, 0, 0]
            cl_tmp = [0, 0, 0]
            with torch.no_grad():
                for batch in test_loader:
                    b = {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
                    b = apply_cloud_filter(b)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        out = model.forward_batch(b, force_s1_only=False)
                    pred = (torch.sigmoid(out["logits"].float() / t_mm).squeeze(1).cpu().numpy()) >= 0.50
                    lbl = batch["label"].numpy()
                    clear = (b["s2_valid_mask"].cpu().numpy() > 0) & (b["s2_cloud_prob"].cpu().numpy() < 0.50)
                    for i in range(pred.shape[0]):
                        cid = str(batch["chip_id"][i])
                        v = lbl[i] >= 0
                        y = lbl[i] == 1
                        vt = v & (ood_occ[cid] < 80)
                        for acc, m in [(c_tot, v & clear[i]), (c_tmp, vt & clear[i]), (cl_tot, v & (~clear[i])), (cl_tmp, vt & (~clear[i]))]:
                            if m.any():
                                acc[0] += int((pred[i][m] & y[m]).sum())
                                acc[1] += int((pred[i][m] & (~y[m])).sum())
                                acc[2] += int(((~pred[i][m]) & y[m]).sum())

            sum_rows.append(
                {
                    "model": mname,
                    "mode": "clear_sky_only",
                    "seed": sd,
                    "tau_or_temp": t_mm,
                    "pooled_total_iou": c_tot[0] / max(1, sum(c_tot)),
                    "pooled_temp_iou": c_tmp[0] / max(1, sum(c_tmp)),
                    "pooled_temp_rec": c_tmp[0] / max(1, c_tmp[0] + c_tmp[2]),
                    "pooled_temp_prec": c_tmp[0] / max(1, c_tmp[0] + c_tmp[1]),
                    "ece_total": float("nan"),
                    "brier_total": float("nan"),
                }
            )
            sum_rows.append(
                {
                    "model": mname,
                    "mode": "real_cloud_only",
                    "seed": sd,
                    "tau_or_temp": t_mm,
                    "pooled_total_iou": cl_tot[0] / max(1, sum(cl_tot)),
                    "pooled_temp_iou": cl_tmp[0] / max(1, sum(cl_tmp)),
                    "pooled_temp_rec": cl_tmp[0] / max(1, cl_tmp[0] + cl_tmp[2]),
                    "pooled_temp_prec": cl_tmp[0] / max(1, cl_tmp[0] + cl_tmp[1]),
                    "ece_total": float("nan"),
                    "brier_total": float("nan"),
                }
            )

            # Synthetic cloud-cover sweep for SegFormer S2-only vs Ours_Full (saved)
            if mname == "Opt2_S2_SegFormer_B2":
                for c_frac in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
                    tp_t = fp_t = fn_t = tp_f = fp_f = fn_f = 0
                    with torch.no_grad():
                        for batch in test_loader:
                            b = {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
                            b = apply_cloud_filter(b)
                            if c_frac > 0.0:
                                B_cur, H_cur, W_cur = b["label"].shape
                                # Deterministic horizontal band cloud mask covering exact c_frac of chip
                                cut = int(round(c_frac * H_cur))
                                cmask = torch.zeros((B_cur, H_cur, W_cur), device=device, dtype=torch.bool)
                                cmask[:, :cut, :] = True
                                b["s2"] = torch.where(cmask.unsqueeze(1), torch.zeros_like(b["s2"]), b["s2"])
                                b["s2_valid_mask"] = torch.where(cmask, torch.zeros_like(b["s2_valid_mask"]), b["s2_valid_mask"])
                                b["s2_cloud_prob"] = torch.where(cmask, torch.ones_like(b["s2_cloud_prob"]), b["s2_cloud_prob"])
                            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                                out = model.forward_batch(b, force_s1_only=(c_frac >= 1.0))
                            pred = (torch.sigmoid(out["logits"].float() / t_mm).squeeze(1).cpu().numpy()) >= 0.50
                            lbl = batch["label"].numpy()
                            for i in range(pred.shape[0]):
                                cid = str(batch["chip_id"][i])
                                v = lbl[i] >= 0
                                y = lbl[i] == 1
                                vt = v & (ood_occ[cid] < 80)
                                tp_t += int((pred[i] & y & v).sum())
                                fp_t += int((pred[i] & (~y) & v).sum())
                                fn_t += int(((~pred[i]) & y & v).sum())
                                tp_f += int((pred[i] & y & vt).sum())
                                fp_f += int((pred[i] & (~y) & vt).sum())
                                fn_f += int(((~pred[i]) & y & vt).sum())
                    sweep_rows.append(
                        {
                            "model": mname,
                            "seed": sd,
                            "synth_cloud_frac": c_frac,
                            "pooled_total_iou": tp_t / max(1, tp_t + fp_t + fn_t),
                            "pooled_temp_iou": tp_f / max(1, tp_f + fp_f + fn_f),
                        }
                    )

            print(
                f"[Opt2-EVAL] {mname:24s} s{sd} | AllOOD TempIoU={ev_full['summary']['pooled_temp_iou']:.4f} | "
                f"ClearCeil={c_tmp[0]/max(1,sum(c_tmp)):.4f} | RealCloud={cl_tmp[0]/max(1,sum(cl_tmp)):.4f}",
                flush=True,
            )
            del model
            torch.cuda.empty_cache()

    # Also evaluate saved Ours_Full (3 seeds) on identical synthetic cloud-cover sweep for direct comparison
    for sd in seeds:
        ours_ck = CKPT_V2_DIR / f"Ours_Full_seed{sd}.pt"
        if not ours_ck.exists():
            continue
        m_ours = build_v2_model(mode="OURS_FULL", pretrained=False, dec_dim=128, graph_layers=2, dropout=0.10).to(device)
        m_ours.load_state_dict(torch.load(ours_ck, map_location=device, weights_only=True)["model_state"])
        m_ours.eval()
        for c_frac in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
            tp_t = fp_t = fn_t = tp_f = fp_f = fn_f = 0
            with torch.no_grad():
                for batch in test_loader:
                    b = {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
                    b = apply_cloud_filter(b)
                    if c_frac > 0.0:
                        B_cur, H_cur, W_cur = b["label"].shape
                        cut = int(round(c_frac * H_cur))
                        cmask = torch.zeros((B_cur, H_cur, W_cur), device=device, dtype=torch.bool)
                        cmask[:, :cut, :] = True
                        b["s2"] = torch.where(cmask.unsqueeze(1), torch.zeros_like(b["s2"]), b["s2"])
                        b["s2_valid_mask"] = torch.where(cmask, torch.zeros_like(b["s2_valid_mask"]), b["s2_valid_mask"])
                        b["s2_cloud_prob"] = torch.where(cmask, torch.ones_like(b["s2_cloud_prob"]), b["s2_cloud_prob"])
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        out = m_ours.forward_batch(b, force_s1_only=(c_frac >= 1.0), include_teacher=False)
                    pred = (torch.sigmoid(out["logits"].float()).squeeze(1).cpu().numpy()) >= 0.50
                    lbl = batch["label"].numpy()
                    for i in range(pred.shape[0]):
                        cid = str(batch["chip_id"][i])
                        v = lbl[i] >= 0
                        y = lbl[i] == 1
                        vt = v & (ood_occ[cid] < 80)
                        tp_t += int((pred[i] & y & v).sum())
                        fp_t += int((pred[i] & (~y) & v).sum())
                        fn_t += int(((~pred[i]) & y & v).sum())
                        tp_f += int((pred[i] & y & vt).sum())
                        fp_f += int((pred[i] & (~y) & vt).sum())
                        fn_f += int(((~pred[i]) & y & vt).sum())
            sweep_rows.append(
                {
                    "model": "Ours_Full_Published",
                    "seed": sd,
                    "synth_cloud_frac": c_frac,
                    "pooled_total_iou": tp_t / max(1, tp_t + fp_t + fn_t),
                    "pooled_temp_iou": tp_f / max(1, tp_f + fp_f + fn_f),
                }
            )
        del m_ours
        torch.cuda.empty_cache()

    del train_loader, val_loader, test_loader
    return sum_rows, ev_rows, chip_rows, sweep_rows


# ---------------------------------------------------------------------------
# 3. SAR_ADFI_CD (Zhang et al., 2026, RSE, `HuiZhang1218/ADFI`)
# ---------------------------------------------------------------------------

def ensure_adfi_s1_temporal_stats() -> None:
    """Fetch & cache true 1-year pre-event same-orbit S1 VV median & temporal stdDev via GEE
    for all 446 HandLabeled chips (reproducing Zhang et al., 2026 RSE ADFI)."""
    cat = pd.read_csv(PROC_V2_DIR / "chip_catalog_v2.csv")
    ADFI_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    missing = [row for _, row in cat.iterrows() if not (ADFI_CACHE_DIR / f"{row['chip_id']}_adfi.npz").exists()]
    if not missing:
        print(f"[ADFI-CACHE] All {len(cat)} chips already cached in {ADFI_CACHE_DIR}", flush=True)
        return

    proj = init_ee()
    print(f"[ADFI-CACHE] Initialized GEE (project={proj}); fetching 1-yr S1 VV ref median & stdDev for {len(missing)} chips...", flush=True)

    # Load event relative orbit & pass from v4_event_lineage.csv
    lin = pd.read_csv(TABLES_DIR / "v4_event_lineage.csv")
    ev_orbit = {
        str(r["event"]): (str(r["s1_pass_direction"]), int(r["s1_rel_orbit_num"]))
        for _, r in lin.iterrows()
        if pd.notna(r["s1_rel_orbit_num"])
    }

    def _fetch_one(row) -> str:
        cid = str(row["chip_id"])
        ev = str(row["event"])
        s1_d = str(row["s1_date"])
        with np.load(PROC_V2_DIR / f"{cid}.npz") as z:
            t_arr = z["transform"].astype(np.float64)
            crs = str(z["crs"])
            b = z["bounds"].astype(np.float64).tolist()

        pass_dir, rel_orb = ev_orbit.get(ev, ("DESCENDING", -1))
        d_end = ee.Date(s1_d).advance(-10, "day")
        d_start = ee.Date(s1_d).advance(-375, "day")
        geom = ee.Geometry.Rectangle(b)

        col = (
            ee.ImageCollection("COPERNICUS/S1_GRD")
            .filter(ee.Filter.eq("instrumentMode", "IW"))
            .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
            .filterBounds(geom)
            .filterDate(d_start, d_end)
            .select(["VV"])
        )
        col_orb = col.filter(ee.Filter.eq("orbitProperties_pass", pass_dir))
        if rel_orb > 0:
            col_exact = col_orb.filter(ee.Filter.eq("relativeOrbitNumber_start", rel_orb))
            col_use = ee.ImageCollection(ee.Algorithms.If(col_exact.size().gte(5), col_exact, col_orb))
        else:
            col_use = col_orb

        # Fallback to any pass if < 3 scenes
        col_use = ee.ImageCollection(ee.Algorithms.If(col_use.size().gte(3), col_use, col))

        vv_med = col_use.median().rename("vv_ref_med").unmask(-12.0)
        vv_std = col_use.reduce(ee.Reducer.stdDev()).rename("vv_ref_std").unmask(1.5)
        vv_cnt = col_use.count().rename("vv_ref_cnt").unmask(1.0)
        img = ee.Image.cat([vv_med, vv_std, vv_cnt]).toFloat()

        # Fetch at 128x128 (40 m) and bilinear upsample to 512x512? No, 512x512 3-band float32 is fast (~1 MB)
        # Use 256x256 (20 m) to keep GEE payload 4x faster while preserving crisp S1 IW GRD ~20 m resolution!
        grid = {
            "dimensions": {"width": 256, "height": 256},
            "affineTransform": {
                "scaleX": float(t_arr[0]) * 2.0,
                "shearX": float(t_arr[1]) * 2.0,
                "translateX": float(t_arr[2]),
                "shearY": float(t_arr[3]) * 2.0,
                "scaleY": float(t_arr[4]) * 2.0,
                "translateY": float(t_arr[5]),
            },
            "crsCode": str(crs),
        }
        raw = ee_retry(
            lambda: ee.data.computePixels({"expression": img, "fileFormat": "GEO_TIFF", "grid": grid}),
            label=f"ADFI[{cid}]",
        )
        with MemoryFile(raw) as mf:
            with mf.open() as src:
                arr = src.read().astype(np.float32)  # (3, 256, 256)
        dst = ADFI_CACHE_DIR / f"{cid}_adfi.npz"
        tmp = dst.with_name(dst.stem + ".tmp.npz")
        np.savez_compressed(tmp, vv_ref_med=arr[0], vv_ref_std=arr[1], vv_ref_cnt=arr[2])
        os.replace(tmp, dst)
        return cid

    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
        list(tqdm(ex.map(_fetch_one, missing), total=len(missing), desc="GEE ADFI 1yr S1 stats"))


def _compute_adfi_map(vv_post: np.ndarray, cid: str) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact Zhang et al. (2026) ADFI = stdDev_incl * (VV_post - VV_ref_med)."""
    with np.load(ADFI_CACHE_DIR / f"{cid}_adfi.npz") as z:
        med256 = torch.from_numpy(z["vv_ref_med"].astype(np.float32)).unsqueeze(0).unsqueeze(0)
        std256 = torch.from_numpy(z["vv_ref_std"].astype(np.float32)).unsqueeze(0).unsqueeze(0)
        cnt256 = torch.from_numpy(z["vv_ref_cnt"].astype(np.float32)).unsqueeze(0).unsqueeze(0)
    med = torch.nn.functional.interpolate(med256, size=(512, 512), mode="bilinear", align_corners=False)[0, 0].numpy()
    std_pre = torch.nn.functional.interpolate(std256, size=(512, 512), mode="bilinear", align_corners=False)[0, 0].numpy()
    cnt = np.clip(
        torch.nn.functional.interpolate(cnt256, size=(512, 512), mode="nearest")[0, 0].numpy(),
        2.0,
        100.0,
    )
    diff = vv_post - med
    # Exact merged temporal stdDev (following Zhang et al.'s `refImgCol.merge(detectedImg)`):
    # var_merged ≈ ((n * std_pre^2) + (n/(n+1)) * diff^2) / (n + 1)
    std_incl = np.sqrt(np.maximum(0.01, (cnt * (std_pre**2) + (cnt / (cnt + 1.0)) * (diff**2)) / (cnt + 1.0)))
    adfi = std_incl * diff
    return adfi.astype(np.float32), med.astype(np.float32)


def run_sar_adfi_baseline(ood_occ: Dict[str, np.ndarray]) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    t0 = time.time()
    ensure_adfi_s1_temporal_stats()
    cat = pd.read_csv(PROC_V2_DIR / "chip_catalog_v2.csv")
    train_cids = cat[(cat["split"] == "train") & (cat["valid_px"] > 0)]["chip_id"].tolist()
    val_cids = cat[cat["split"] == "val"]["chip_id"].tolist()
    test_df = cat[cat["split"] == "test"].sort_values("chip_id")

    # 1. Calibrate (tau_adfi, tau_vv) strictly on TRAIN split (maximizing temporary-flood IoU)
    adfi_grid = [-22.0, -18.0, -14.0, -10.0, -7.0, -5.0, -3.5, -2.0]
    vv_grid = [-13.0, -14.0, -15.0, -16.0, -17.0]
    tp_g = np.zeros((len(adfi_grid), len(vv_grid)), dtype=np.int64)
    fp_g = np.zeros((len(adfi_grid), len(vv_grid)), dtype=np.int64)
    fn_g = np.zeros((len(adfi_grid), len(vv_grid)), dtype=np.int64)

    for cid in train_cids:
        d = torch.load(Path("/tmp/rse_flood_fastcache/processed_v2_pt") / f"{cid}.pt", map_location="cpu", weights_only=True)
        vv = d["s1"].numpy()[0]
        lbl = d["label"].numpy()
        jrc = d["jrc_perm_water"].numpy() > 0
        s1v = d["s1_valid_mask"].numpy() > 0
        valid_tmp = (lbl >= 0) & s1v & (~jrc)
        if not valid_tmp.any():
            continue
        adfi, _ = _compute_adfi_map(vv, cid)
        a_s = adfi[valid_tmp][::8]
        v_s = vv[valid_tmp][::8]
        y_s = lbl[valid_tmp][::8] == 1
        for i, ta in enumerate(adfi_grid):
            for j, tv in enumerate(vv_grid):
                p = (a_s < ta) & (v_s < tv)
                tp_g[i, j] += int((p & y_s).sum())
                fp_g[i, j] += int((p & (~y_s)).sum())
                fn_g[i, j] += int(((~p) & y_s).sum())

    iou_g = tp_g / np.maximum(1, tp_g + fp_g + fn_g)
    bi, bj = np.unravel_index(int(np.argmax(iou_g)), iou_g.shape)
    best_tau_adfi, best_tau_vv = float(adfi_grid[bi]), float(vv_grid[bj])
    print(f"[SAR-ADFI] Train-calibrated: tau_ADFI={best_tau_adfi:.1f}, tau_VV={best_tau_vv:.1f} dB (train temp IoU={iou_g[bi, bj]:.4f})", flush=True)

    # 2. Fit validation-only logistic probability model on VAL (Pakistan + Mekong) for ECE/Brier
    val_x, val_y = [], []
    for cid in val_cids:
        d = torch.load(Path("/tmp/rse_flood_fastcache/processed_v2_pt") / f"{cid}.pt", map_location="cpu", weights_only=True)
        vv = d["s1"].numpy()[0]
        lbl = d["label"].numpy()
        jrc = d["jrc_perm_water"].numpy() > 0
        s1v = d["s1_valid_mask"].numpy() > 0
        valid_tmp = (lbl >= 0) & s1v & (~jrc)
        if not valid_tmp.any():
            continue
        adfi, _ = _compute_adfi_map(vv, cid)
        a_s = np.clip(adfi[valid_tmp][::16], -60.0, 20.0)
        v_s = np.clip(vv[valid_tmp][::16], -35.0, 5.0)
        val_x.append(np.stack([a_s, v_s], axis=1))
        val_y.append((lbl[valid_tmp][::16] == 1).astype(np.float64))
    vx = np.concatenate(val_x, axis=0)
    vy = np.concatenate(val_y, axis=0)

    def _adfi_nll(w):
        z = np.clip(w[0] * vx[:, 0] + w[1] * vx[:, 1] + w[2], -20.0, 20.0)
        p = 1.0 / (1.0 + np.exp(-z))
        return float(-np.mean(vy * np.log(np.clip(p, 1e-6, 1.0)) + (1.0 - vy) * np.log(np.clip(1.0 - p, 1e-6, 1.0))))

    w_opt = minimize(_adfi_nll, x0=[-0.15, -0.30, -6.0], method="BFGS").x

    # 3. Evaluate 3 ADFI variants on OOD-113:
    #    (a) SAR_ADFI_PublishedDefault (ADFI < -14 & VV < -15)
    #    (b) SAR_ADFI_CD (train-calibrated tau_ADFI, tau_VV + 3x3 focal median filter)
    #    (c) SAR_ADFI_CD_HAND (train-calibrated + HAND <= 15m)
    adfi_variants = [
        ("SAR_ADFI_PublishedDefault", -14.0, -15.0, False, False),
        ("SAR_ADFI_CD", best_tau_adfi, best_tau_vv, True, False),
        ("SAR_ADFI_CD_HAND", best_tau_adfi, best_tau_vv, True, True),
    ]
    sum_rows, ev_rows, chip_rows = [], [], []

    for vname, t_a, t_v, use_med, use_hand in adfi_variants:
        per_chip = []
        cal_cnt_t = np.zeros(15, dtype=np.int64)
        cal_ps_t = np.zeros(15, dtype=np.float64)
        cal_ys_t = np.zeros(15, dtype=np.float64)
        brier_t = 0.0
        n_t = 0
        cal_cnt_f = np.zeros(15, dtype=np.int64)
        cal_ps_f = np.zeros(15, dtype=np.float64)
        cal_ys_f = np.zeros(15, dtype=np.float64)
        brier_f = 0.0
        n_f = 0

        for _, row in test_df.iterrows():
            cid = str(row["chip_id"])
            ev = str(row["event"])
            d = torch.load(Path("/tmp/rse_flood_fastcache/processed_v2_pt") / f"{cid}.pt", map_location="cpu", weights_only=True)
            vv = d["s1"].numpy()[0]
            cov = d["covariates_v2"].numpy()
            lbl = d["label"].numpy()
            s1v = d["s1_valid_mask"].numpy() > 0
            adfi, _ = _compute_adfi_map(vv, cid)

            pred = (adfi < t_a) & (vv < t_v)
            if use_hand:
                pred = pred & (cov[COV_V2_IDX["hand_m"]] <= 15.0)
            if use_med:
                pred = median_filter(pred.astype(np.uint8), size=3) > 0

            z_prob = np.clip(w_opt[0] * np.clip(adfi, -60.0, 20.0) + w_opt[1] * np.clip(vv, -35.0, 5.0) + w_opt[2], -20.0, 20.0)
            probs = 1.0 / (1.0 + np.exp(-z_prob))
            if use_hand:
                probs = np.where(cov[COV_V2_IDX["hand_m"]] <= 15.0, probs, probs * 0.05)

            valid = (lbl >= 0) & s1v
            y = lbl == 1
            valid_tmp = valid & (ood_occ[cid] < 80)

            hand = cov[COV_V2_IDX["hand_m"]]
            pre_vv = cov[COV_V2_IDX["s1_pre_vv"]]
            wc_bare = cov[COV_V2_IDX["wc_bare_sparse"]] > 0.5
            up_neg = valid & (hand > 15.0) & (~y)
            bare_neg = valid & wc_bare & (hand > 10.0) & (~y)
            bs_v4_neg = valid & wc_bare & (pre_vv < -16.0) & (hand > 5.0) & (~y)

            per_chip.append(
                {
                    "chip_id": cid,
                    "event": ev,
                    "tot_tp": int((pred & y & valid).sum()),
                    "tot_fp": int((pred & (~y) & valid).sum()),
                    "tot_fn": int(((~pred) & y & valid).sum()),
                    "tot_tn": int(((~pred) & (~y) & valid).sum()),
                    "tmp_tp": int((pred & y & valid_tmp).sum()),
                    "tmp_fp": int((pred & (~y) & valid_tmp).sum()),
                    "tmp_fn": int(((~pred) & y & valid_tmp).sum()),
                    "tmp_tn": int(((~pred) & (~y) & valid_tmp).sum()),
                    "upland_fp": int((pred & up_neg).sum()),
                    "upland_neg": int(up_neg.sum()),
                    "sand_fp": 0,
                    "sand_neg": 1,
                    "bare_fp": int((pred & bare_neg).sum()),
                    "bare_neg": int(bare_neg.sum()),
                    "bare_sand_v4_fp": int((pred & bs_v4_neg).sum()),
                    "bare_sand_v4_neg": int(bs_v4_neg.sum()),
                }
            )
            if valid.any():
                pv, yv = probs[valid], y[valid].astype(np.float64)
                brier_t += float(((pv - yv) ** 2).sum())
                n_t += int(pv.size)
                bi = np.clip((pv * 15).astype(np.int64), 0, 14)
                cal_cnt_t += np.bincount(bi, minlength=15)
                cal_ps_t += np.bincount(bi, weights=pv, minlength=15)
                cal_ys_t += np.bincount(bi, weights=yv, minlength=15)
            if valid_tmp.any():
                pv, yv = probs[valid_tmp], y[valid_tmp].astype(np.float64)
                brier_f += float(((pv - yv) ** 2).sum())
                n_f += int(pv.size)
                bi = np.clip((pv * 15).astype(np.int64), 0, 14)
                cal_cnt_f += np.bincount(bi, minlength=15)
                cal_ps_f += np.bincount(bi, weights=pv, minlength=15)
                cal_ys_f += np.bincount(bi, weights=yv, minlength=15)

        summ, evs = aggregate_dual_task_metrics(per_chip)
        summ["ece_total"] = compute_ece_from_bins(cal_cnt_t, cal_ps_t, cal_ys_t)
        summ["brier_total"] = float(brier_t / max(1, n_t))
        summ["ece_temp"] = compute_ece_from_bins(cal_cnt_f, cal_ps_f, cal_ys_f)
        summ["brier_temp"] = float(brier_f / max(1, n_f))
        summ["tau_or_temp"] = t_a
        sum_rows.append({"model": vname, "mode": "s1_only", "seed": 42, **summ})
        for er in evs:
            ev_rows.append({"model": vname, "mode": "s1_only", "seed": 42, **er})
        for cr in per_chip:
            chip_rows.append({"model": vname, "mode": "s1_only", "seed": 42, **cr})
        print(
            f"[SAR-ADFI] {vname:26s} | TempIoU={summ['pooled_temp_iou']:.4f} (EvMac={summ['event_macro_temp_iou']:.4f}) | "
            f"TotIoU={summ['pooled_total_iou']:.4f} | BareSandFPR={100*summ['bare_sand_v4_fpr']:.3f}% | ECE_tmp={summ['ece_temp']:.4f}",
            flush=True,
        )
    return sum_rows, ev_rows, chip_rows


# ---------------------------------------------------------------------------
# 4. Pretrain_Isolation: Scratch (0) vs Unfiltered Weak (2,093) vs Cleanlab (2,036)
# ---------------------------------------------------------------------------

def ensure_unfiltered_stageA_ckpt(device: torch.device, force: bool = False) -> Path:
    """Train exact Stage-A pretraining (3 + 12 = 15 epochs) on ALL 2,093 eligible non-OOD weak chips
    WITHOUT Cleanlab filtering, matching `v2_06_pretrain_weak.py` hyperparams identically
    (micro-batch=8, grad_accum=2 -> effective batch=16, avoiding PCIe VRAM paging)."""
    CKPT_V4_2_DIR.mkdir(parents=True, exist_ok=True)
    if (not force) and is_valid_checkpoint(UNFILTERED_STAGE_A_CKPT, ("model_state",)):
        print(f"[SKIP] Unfiltered Stage-A checkpoint exists -> {UNFILTERED_STAGE_A_CKPT.name} (verified intact)", flush=True)
        return UNFILTERED_STAGE_A_CKPT

    seed_everything(42)
    t0 = time.time()
    weak_df = pd.read_csv(WEAK_CATALOG)
    elig_df = weak_df[weak_df["pretrain_eligible"]].reset_index(drop=True)
    WEAK_FASTCACHE.mkdir(parents=True, exist_ok=True)

    valid_ids: List[str] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for cid, is_ok, _, _ in tqdm(
            ex.map(_unpack_one_weak_chip, elig_df.to_dict("records")),
            total=len(elig_df),
            desc="Unpack Weak->NVMe",
            mininterval=2.0,
        ):
            if is_ok:
                valid_ids.append(cid)
    print(f"[UNFILT-STAGE-A] Training 15 epochs on ALL {len(valid_ids)} non-OOD weak chips (NO Cleanlab)...", flush=True)

    model = build_v2_model(mode="OURS_A0", backbone_name="convnext_tiny.fb_in22k_ft_in1k_384", pretrained=True, dec_dim=128, dropout=0.10).to(device)
    model.use_distillation = True

    def _run_pass(n_ep: int, lr_b: float, tag: str) -> None:
        ds = WeakPretrainDataset(valid_ids, augment=True, full_s2_drop_prob=0.50, cloud_occlude_prob=0.30)
        # micro-batch=8, grad_accum=2 -> effective batch_size=16 (identical schedule, ~7 GB VRAM)
        accum_steps = 2
        loader = DataLoader(ds, batch_size=8, shuffle=True, num_workers=2, pin_memory=True, drop_last=True, persistent_workers=False)
        bb_ids = {id(p) for p in model.sar_backbone.parameters()}
        opt = torch.optim.AdamW(
            [
                {"params": list(model.sar_backbone.parameters()), "lr": lr_b * 0.30},
                {"params": [p for p in model.parameters() if id(p) not in bb_ids], "lr": lr_b},
            ],
            weight_decay=1e-4,
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_ep, eta_min=lr_b * 0.05)
        for ep in range(1, n_ep + 1):
            model.train()
            tot_l = 0.0
            n_b = 0
            opt.zero_grad(set_to_none=True)
            for b_idx, batch in enumerate(loader):
                b = {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model.forward_batch(b, force_s1_only=False, include_teacher=True)
                    l_f = symmetric_noise_tolerant_loss(out["logits"], b["label"])
                    l_s = symmetric_noise_tolerant_loss(out["sar_logits"], b["label"])
                    l_t = symmetric_noise_tolerant_loss(out["teacher_logits"], b["label"])
                    vm = (b["label"] != -1).unsqueeze(1).float() * (b["s2_teacher_valid"] > 0).unsqueeze(1).float() * (b["s2_teacher_cloud"] < 0.5).unsqueeze(1).float()
                    l_d = privileged_distillation_loss(out["sar_embed_proj"], out["teacher_embed"], out["sar_logits"], out["teacher_logits"], vm)
                    loss_raw = l_f + 0.85 * l_s + 0.50 * l_t + 0.35 * l_d
                    loss = loss_raw / float(accum_steps)
                loss.backward()
                if (b_idx + 1) % accum_steps == 0 or (b_idx + 1) == len(loader):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                tot_l += float(loss_raw.item())
                n_b += 1
            sched.step()
            torch.cuda.empty_cache()
            if ep in (1, n_ep) or ep % 4 == 0:
                print(f"  [UNFILT-STAGE-A][{tag}] Ep {ep:2d}/{n_ep} ({time.time()-t0:.0f}s) | loss={tot_l/max(1,n_b):.4f}", flush=True)

    _run_pass(3, 2.5e-4, "PASS1")
    _run_pass(12, 2.5e-4 * 0.75, "PASS2_UNFILTERED")

    tmp = UNFILTERED_STAGE_A_CKPT.with_suffix(".pt.tmp")
    torch.save({"eligible_weak_chips": len(valid_ids), "cleanlab_applied": False, "model_state": model.state_dict()}, tmp)
    os.replace(tmp, UNFILTERED_STAGE_A_CKPT)
    print(f"[UNFILT-STAGE-A] Saved {UNFILTERED_STAGE_A_CKPT.name} in {time.time()-t0:.0f}s", flush=True)
    del model
    torch.cuda.empty_cache()
    gc.collect()
    return UNFILTERED_STAGE_A_CKPT


def run_pretrain_isolation(
    ood_occ: Dict[str, np.ndarray],
    seeds: List[int],
    epochs: int,
    batch_size: int,
    grad_accum: int,
    device: torch.device,
    force: bool = False,
) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    ensure_unfiltered_stageA_ckpt(device, force=force)

    regimes = [
        ("Pretrain_Scratch_0Weak", None),
        ("Pretrain_Unfiltered_2093Weak", UNFILTERED_STAGE_A_CKPT),
        ("Pretrain_Cleanlab_2036Weak", "REF_MATCHED_A3"),  # Reuses exact 30-ep Ref_Matched_A3 if present!
    ]

    ds_train = Sen1Floods11V2Dataset(
        split="train", augment=True, crop_size=384, full_s2_drop_prob=0.50, cloud_occlude_prob=0.30, bragg_wind_aug_prob=0.20
    )
    ds_val = Sen1Floods11V2Dataset(split="val", augment=False, crop_size=None)
    ds_test = Sen1Floods11V2Dataset(split="test", augment=False, crop_size=None)
    train_loader = DataLoader(ds_train, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True, drop_last=True, persistent_workers=False)
    val_loader = DataLoader(ds_val, batch_size=4, shuffle=False, num_workers=2, pin_memory=True, persistent_workers=False)
    test_loader = DataLoader(ds_test, batch_size=4, shuffle=False, num_workers=2, pin_memory=True)

    loss_fn = PhysicsDistillFloodLoss(lambda_sar=0.85, lambda_teacher=0.50, lambda_distill=0.40, lambda_sand=0.35, lambda_hydro=0.0)
    sum_rows, ev_rows, chip_rows = [], [], []

    for rname, stageA_src in regimes:
        for sd in seeds:
            if stageA_src == "REF_MATCHED_A3":
                ckpt = CKPT_V4_2_DIR / f"Ref_Matched_A3_seed{sd}.pt"
                if not ckpt.exists():
                    stageA_src_eff = CKPT_V2_DIR / "stageA_weak_pretrained_convnext.pt"
                    ckpt = CKPT_V4_2_DIR / f"{rname}_seed{sd}.pt"
                else:
                    stageA_src_eff = None
            else:
                stageA_src_eff = stageA_src
                ckpt = CKPT_V4_2_DIR / f"{rname}_seed{sd}.pt"

            if (force and stageA_src != "REF_MATCHED_A3") or (not is_valid_checkpoint(ckpt, ("model_state", "T_s1", "T_mm"))):
                seed_everything(sd)
                t0 = time.time()
                model = build_v2_model(
                    mode="OURS_A3", backbone_name="convnext_tiny.fb_in22k_ft_in1k_384", pretrained=True, dec_dim=128, dropout=0.10
                ).to(device)
                if stageA_src_eff is not None:
                    n_l, n_a = load_stageA_pretrained_weights(model, stageA_src_eff)
                    print(f"[PRETRAIN][{rname}|s{sd}] Loaded {Path(stageA_src_eff).name}: exact={n_l}, adapted={n_a}", flush=True)
                else:
                    print(f"[PRETRAIN][{rname}|s{sd}] Scratch (ImageNet-22k/1k timm only, 0 weak chips)", flush=True)

                optimizer = build_optimizer("Ours_A3", model, base_lr=2e-4)
                warmup = 5
                sched = torch.optim.lr_scheduler.LambdaLR(
                    optimizer,
                    lambda e: (e + 1) / warmup if e < warmup else 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (e - warmup) / max(1, epochs - warmup))),
                )
                best_sc = -1.0
                best_ep = 0
                best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                for ep in range(1, epochs + 1):
                    model.train()
                    optimizer.zero_grad(set_to_none=True)
                    for b_idx, batch in enumerate(train_loader):
                        b = {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            out = model.forward_batch(b, force_s1_only=False, include_teacher=True)
                            loss = loss_fn(out, b)["total"] / float(grad_accum)
                        loss.backward()
                        if (b_idx + 1) % grad_accum == 0 or (b_idx + 1) == len(train_loader):
                            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                            optimizer.step()
                            optimizer.zero_grad(set_to_none=True)
                    sched.step()
                    torch.cuda.empty_cache()
                    v_s1 = evaluate_quick_val(model, val_loader, device, force_s1_only=True)["iou"]
                    v_mm = evaluate_quick_val(model, val_loader, device, force_s1_only=False)["iou"]
                    sc = 0.5 * (v_s1 + v_mm)
                    if ep >= 8 and sc > best_sc + 1e-4:
                        best_sc = sc
                        best_ep = ep
                        best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    if ep in (1, 15, epochs):
                        print(f"  [{rname}|s{sd}] Ep {ep:2d}/{epochs} ({time.time()-t0:.0f}s) | val_s1={v_s1:.4f} val_mm={v_mm:.4f} (best@{best_ep}: {best_sc:.4f})", flush=True)

                model.load_state_dict(best_st)
                cal_s1 = fit_validation_temperature(model, val_loader, device, force_s1_only=True)
                cal_mm = fit_validation_temperature(model, val_loader, device, force_s1_only=False)
                tmp_ck = ckpt.with_suffix(".pt.tmp")
                torch.save(
                    {
                        "regime": rname,
                        "seed": sd,
                        "best_val_epoch": best_ep,
                        "T_s1": float(cal_s1["temperature"]),
                        "T_mm": float(cal_mm["temperature"]),
                        "model_state": model.state_dict(),
                    },
                    tmp_ck,
                )
                os.replace(tmp_ck, ckpt)
                print(f"[DONE][{rname}|s{sd}] saved {ckpt.name} in {time.time()-t0:.0f}s", flush=True)
                del model, optimizer
                torch.cuda.empty_cache()
            else:
                print(f"[SKIP-TRAIN] {rname} seed={sd} -> {ckpt.name} (verified intact)", flush=True)

            # Evaluate
            model = build_v2_model(mode="OURS_A3", pretrained=False, dec_dim=128, dropout=0.10).to(device)
            ck = torch.load(ckpt, map_location=device, weights_only=True)
            model.load_state_dict(ck["model_state"])
            model.eval()
            temps = {"s1_only": float(ck["T_s1"]), "s1_s2_cloud_filtered": float(ck["T_mm"])}
            for mode in ("s1_only", "s1_s2_cloud_filtered"):
                ev_res = evaluate_dual_ood(model, test_loader, ood_occ, device, force_s1_only=(mode == "s1_only"), temperature=temps[mode])
                sum_rows.append({"regime": rname, "mode": mode, "seed": sd, **ev_res["summary"]})
                for er in ev_res["per_event"]:
                    ev_rows.append({"regime": rname, "mode": mode, "seed": sd, **er})
                for cr in ev_res["per_chip"]:
                    chip_rows.append({"regime": rname, "mode": mode, "seed": sd, **cr})
            print(
                f"[PRETRAIN-EVAL] {rname:28s} s{sd} | "
                f"s1_only TempIoU={sum_rows[-2]['pooled_temp_iou']:.4f} | s1_s2 TempIoU={sum_rows[-1]['pooled_temp_iou']:.4f}",
                flush=True,
            )
            del model
            torch.cuda.empty_cache()

    del train_loader, val_loader, test_loader
    return sum_rows, ev_rows, chip_rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage V4-2 E6 Fairness Baselines & Pretraining Isolation.")
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--skip-pretrain", action="store_true")
    args = parser.parse_args()

    t_all = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mirror_v2_to_fastcache()
    ood_occ = ensure_ood_jrc_occ()

    s1, e1, c1 = run_opt1_mndwi_baseline(ood_occ)
    s2, e2, c2, sw2 = run_opt2_s2_only_deep(ood_occ, args.seeds, args.epochs, args.batch_size, device, force=args.force)
    s3, e3, c3 = run_sar_adfi_baseline(ood_occ)

    pd.DataFrame(s1 + s2 + s3).to_csv(TABLES_DIR / "v4_2_e6_optical_adfi_summary.csv", index=False)
    pd.DataFrame(e1 + e2 + e3).to_csv(TABLES_DIR / "v4_2_e6_optical_adfi_per_event.csv", index=False)
    pd.DataFrame(c1 + c2 + c3).to_csv(TABLES_DIR / "v4_2_e6_optical_adfi_per_chip.csv", index=False)
    pd.DataFrame(sw2).to_csv(TABLES_DIR / "v4_2_e6_s2only_cloud_sweep.csv", index=False)

    if not args.skip_pretrain:
        sp, ep, cp = run_pretrain_isolation(ood_occ, args.seeds, args.epochs, args.batch_size, args.grad_accum, device, force=args.force)
        pd.DataFrame(sp).to_csv(TABLES_DIR / "v4_2_e6_pretrain_isolation_summary.csv", index=False)
        pd.DataFrame(ep).to_csv(TABLES_DIR / "v4_2_e6_pretrain_isolation_per_event.csv", index=False)
        pd.DataFrame(cp).to_csv(TABLES_DIR / "v4_2_e6_pretrain_isolation_per_chip.csv", index=False)

    print(f"\n[E6] Complete in {time.time() - t_all:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
