#!/usr/bin/env python3
"""Stage V4-2 Steps 4 & 5: E4 Factorial Microwave Gates & E5 Radiometric / Wind-Augmentation Controls.

Strictly uses `/home/hong1233718/miniconda3/envs/rse_flood/bin/python` and `/tmp/rse_flood_fastcache`.

All 7 controlled cells share IDENTICAL Stage-2 architecture (`Ours_A3` base, 37.7M params),
identical Stage-A Cleanlab-2036 initialization, identical 30-epoch cosine schedule, identical
seeds `[42, 43, 44]`, identical validation-only checkpoint selection (`Pakistan + Mekong`),
and validation-only scalar temperature calibration:

  Canonical Matched Control Cell:
    - `Ref_Matched_A3` = `Both-Gates` + `Cosine gamma0_38` + `Water-Wind-Bright (p=0.20)` + `Cleanlab-2036`
  E4 (2x2 Factorial Microwave Gates):
    - `E4_No_Gates`      (sand=False, canopy=False, lambda_sand=0.0)
    - `E4_Sand_Only`     (sand=True,  canopy=False, lambda_sand=0.35)
    - `E4_Canopy_Only`   (sand=False, canopy=True,  lambda_sand=0.0)
    - `E4_Both_Gates`    (alias of `Ref_Matched_A3`: sand=True, canopy=True, lambda_sand=0.35)
  E5a (Radiometric Incidence-Angle Control):
    - `E5_RawSigma0`     (s1_angle neutralized to 38 deg -> gamma_corr_db == 0.0; raw sigma0)
    - `E5_CosineGamma0`  (alias of `Ref_Matched_A3`: cosine gamma0_38)
  E5b (Wind-Brightening Augmentation Control):
    - `E5_NoWindAug`     (bragg_wind_aug_prob=0.0)
    - `E5_RandomDBJitter`(unrestricted pixel-wise random dB jitter U(-3,+3) at p=0.20)
    - `E5_WaterWindBright`(alias of `Ref_Matched_A3`: water-label-restricted wind-brightening at p=0.20)

Outputs:
  - `outputs/tables/v4_2_e4_e5_per_seed_summary.csv`
  - `outputs/tables/v4_2_e4_e5_per_event.csv`
  - `outputs/tables/v4_2_e4_e5_per_chip.csv`
  - `outputs/tables/v4_2_e4_factorial_stratified.csv` (HAND x DeltaVV Recall, Prec, F1, IoU, PR-AUC, Bare/Sand FPR)
  - `outputs/tables/v4_2_e5_angle_stratified.csv` (Raw sigma0 vs gamma0_38 across <35 / 35-40 / >=40 deg)
  - `outputs/tables/v4_2_e5_wind_mora_stratified.csv` (Sri Lanka Cyclone Mora & DeltaVV>0 water recall)
"""

from __future__ import annotations

import argparse
import gc
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader

WORKSPACE_ROOT = Path("/mnt/e/rse_hydro_flood_mapping")
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from scripts.models_v2 import (
    COV_V2_IDX,
    PhysicsDistillFloodLoss,
    Sen1Floods11V2Dataset,
    build_v2_model,
    mirror_v2_to_fastcache,
)
from scripts.models_v2.hydro_flood_net_v2 import load_stageA_pretrained_weights
from scripts.v2_08_train_benchmark import (
    STAGE_A_CKPT,
    apply_cloud_filter,
    build_optimizer,
    evaluate_quick_val,
    seed_everything,
)
from scripts.v4_2_common import (
    CKPT_V4_2_DIR,
    SEEDS,
    TABLES_DIR,
    FactorialMicrowavePhysicsGatingBlock,
    ensure_ood_jrc_occ,
    evaluate_dual_ood,
    fit_validation_temperature,
    is_valid_checkpoint,
)


class ControlledE4E5Dataset(Sen1Floods11V2Dataset):
    """Dataset wrapper supporting E5a (`raw_sigma0=True`) and E5b (`random_db_jitter_prob`)."""

    def __init__(
        self,
        raw_sigma0: bool = False,
        random_db_jitter_prob: float = 0.0,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.raw_sigma0 = bool(raw_sigma0)
        self.random_db_jitter_prob = float(random_db_jitter_prob)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item = super().__getitem__(idx)
        # Preserve true incidence angle for evaluation stratification
        item["s1_angle_true"] = item["covariates_v2"][COV_V2_IDX["s1_angle"]].clone()

        if self.raw_sigma0:
            cov = item["covariates_v2"].clone()
            cov[COV_V2_IDX["s1_angle"]].fill_(38.0)
            item["covariates_v2"] = cov

        if self.augment and self.random_db_jitter_prob > 0.0 and random.random() < self.random_db_jitter_prob:
            # Unrestricted random dB jitter across ALL valid SAR pixels (not restricted to water labels)
            s1 = item["s1"].clone()
            cov = item["covariates_v2"].clone()
            s1v = item["s1_valid_mask"] > 0
            dvv_j = random.uniform(-3.0, 3.0)
            dvh_j = random.uniform(-3.0, 3.0)
            new_vv = (s1[0] + dvv_j).clamp(-45.0, 5.0)
            new_vh = (s1[1] + dvh_j).clamp(-45.0, 5.0)
            eff_dvv = new_vv - s1[0]
            eff_dvh = new_vh - s1[1]
            s1[0] = torch.where(s1v, new_vv, s1[0])
            s1[1] = torch.where(s1v, new_vh, s1[1])
            cov[COV_V2_IDX["delta_vv"]] = torch.where(s1v, cov[COV_V2_IDX["delta_vv"]] + eff_dvv, cov[COV_V2_IDX["delta_vv"]])
            cov[COV_V2_IDX["delta_vh"]] = torch.where(s1v, cov[COV_V2_IDX["delta_vh"]] + eff_dvh, cov[COV_V2_IDX["delta_vh"]])
            item["s1"] = s1
            item["covariates_v2"] = cov

        return item


VARIANT_SPECS: Dict[str, Dict[str, Any]] = {
    "Ref_Matched_A3": {
        "enable_sand_gate": True,
        "enable_canopy_gate": True,
        "lambda_sand": 0.35,
        "raw_sigma0": False,
        "bragg_wind_aug_prob": 0.20,
        "random_db_jitter_prob": 0.0,
    },
    "E4_No_Gates": {
        "enable_sand_gate": False,
        "enable_canopy_gate": False,
        "lambda_sand": 0.0,
        "raw_sigma0": False,
        "bragg_wind_aug_prob": 0.20,
        "random_db_jitter_prob": 0.0,
    },
    "E4_Sand_Only": {
        "enable_sand_gate": True,
        "enable_canopy_gate": False,
        "lambda_sand": 0.35,
        "raw_sigma0": False,
        "bragg_wind_aug_prob": 0.20,
        "random_db_jitter_prob": 0.0,
    },
    "E4_Canopy_Only": {
        "enable_sand_gate": False,
        "enable_canopy_gate": True,
        "lambda_sand": 0.0,
        "raw_sigma0": False,
        "bragg_wind_aug_prob": 0.20,
        "random_db_jitter_prob": 0.0,
    },
    "E5_RawSigma0": {
        "enable_sand_gate": True,
        "enable_canopy_gate": True,
        "lambda_sand": 0.35,
        "raw_sigma0": True,
        "bragg_wind_aug_prob": 0.20,
        "random_db_jitter_prob": 0.0,
    },
    "E5_NoWindAug": {
        "enable_sand_gate": True,
        "enable_canopy_gate": True,
        "lambda_sand": 0.35,
        "raw_sigma0": False,
        "bragg_wind_aug_prob": 0.0,
        "random_db_jitter_prob": 0.0,
    },
    "E5_RandomDBJitter": {
        "enable_sand_gate": True,
        "enable_canopy_gate": True,
        "lambda_sand": 0.35,
        "raw_sigma0": False,
        "bragg_wind_aug_prob": 0.0,
        "random_db_jitter_prob": 0.20,
    },
}


def build_e4_e5_model(spec: Dict[str, Any], load_stageA: bool = True, pretrained: bool = True) -> torch.nn.Module:
    m = build_v2_model(
        mode="OURS_A3",
        backbone_name="convnext_tiny.fb_in22k_ft_in1k_384",
        pretrained=pretrained,
        dec_dim=128,
        graph_layers=2,
        dropout=0.10,
    )
    fg = FactorialMicrowavePhysicsGatingBlock(
        feat_channels=m.dec_dim,
        enable_sand_gate=spec["enable_sand_gate"],
        enable_canopy_gate=spec["enable_canopy_gate"],
    )
    if m.physics_gate is not None:
        fg.load_state_dict(m.physics_gate.state_dict())
    m.physics_gate = fg
    if load_stageA and STAGE_A_CKPT.exists():
        load_stageA_pretrained_weights(m, STAGE_A_CKPT)
    return m


def train_one_e4_e5_variant(
    variant: str,
    seed: int,
    epochs: int,
    batch_size: int,
    grad_accum: int,
    base_lr: float,
    device: torch.device,
    force: bool = False,
) -> Path:
    CKPT_V4_2_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = CKPT_V4_2_DIR / f"{variant}_seed{seed}.pt"
    if (not force) and is_valid_checkpoint(ckpt_path, ("model_state", "T_s1", "T_mm")):
        print(f"[SKIP-TRAIN] {variant} seed={seed} -> {ckpt_path.name} (verified intact)", flush=True)
        return ckpt_path

    spec = VARIANT_SPECS[variant]
    seed_everything(seed)
    t0 = time.time()

    ds_train = ControlledE4E5Dataset(
        raw_sigma0=spec["raw_sigma0"],
        random_db_jitter_prob=spec["random_db_jitter_prob"],
        split="train",
        augment=True,
        crop_size=384,
        full_s2_drop_prob=0.50,
        cloud_occlude_prob=0.30,
        bragg_wind_aug_prob=spec["bragg_wind_aug_prob"],
    )
    ds_val = ControlledE4E5Dataset(raw_sigma0=spec["raw_sigma0"], split="val", augment=False, crop_size=None)
    train_loader = DataLoader(
        ds_train, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True, drop_last=True, persistent_workers=False
    )
    val_loader = DataLoader(ds_val, batch_size=4, shuffle=False, num_workers=2, pin_memory=True, persistent_workers=False)

    model = build_e4_e5_model(spec, load_stageA=True, pretrained=True).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    loss_fn = PhysicsDistillFloodLoss(
        lambda_sar=0.85,
        lambda_teacher=0.50,
        lambda_distill=0.40,
        lambda_sand=spec["lambda_sand"],
        lambda_hydro=0.0,
    )
    optimizer = build_optimizer("Ours_A3", model, base_lr=base_lr)

    warmup = 5
    def lr_lambda(ep_idx: int) -> float:
        if ep_idx < warmup:
            return float(ep_idx + 1) / float(warmup)
        prog = float(ep_idx - warmup) / float(max(1, epochs - warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_score = -1.0
    best_ep = 0
    best_s1 = 0.0
    best_mm = 0.0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    print(f"\n[E4/E5][{variant}|s{seed}] params={n_params/1e6:.2f}M | spec={spec}", flush=True)
    for ep in range(1, epochs + 1):
        model.train()
        tot_l = 0.0
        n_b = 0
        optimizer.zero_grad(set_to_none=True)
        for b_idx, batch in enumerate(train_loader):
            b = {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model.forward_batch(b, force_s1_only=False, include_teacher=True)
                loss_raw = loss_fn(out, b)["total"]
                loss = loss_raw / float(grad_accum)
            loss.backward()
            if (b_idx + 1) % grad_accum == 0 or (b_idx + 1) == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            tot_l += float(loss_raw.item())
            n_b += 1
        scheduler.step()
        torch.cuda.empty_cache()

        v_s1 = evaluate_quick_val(model, val_loader, device, force_s1_only=True)["iou"]
        v_mm = evaluate_quick_val(model, val_loader, device, force_s1_only=False)["iou"]
        sel = 0.5 * (v_s1 + v_mm)
        if ep >= 8 and sel > best_score + 1e-4:
            best_score = sel
            best_ep = ep
            best_s1 = v_s1
            best_mm = v_mm
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if ep in (1, 10, 20, epochs) or ep == best_ep:
            print(
                f"  [{variant}|s{seed}] Ep {ep:2d}/{epochs} ({time.time()-t0:.0f}s) | loss={tot_l/max(1,n_b):.4f} | "
                f"val_s1={v_s1:.4f} val_mm={v_mm:.4f} (best@{best_ep}: {best_s1:.4f}/{best_mm:.4f})",
                flush=True,
            )

    model.load_state_dict(best_state)
    cal_s1 = fit_validation_temperature(model, val_loader, device, force_s1_only=True)
    cal_mm = fit_validation_temperature(model, val_loader, device, force_s1_only=False)

    tmp_ck = ckpt_path.with_suffix(".pt.tmp")
    torch.save(
        {
            "variant": variant,
            "seed": seed,
            "spec": spec,
            "n_params": int(n_params),
            "best_val_epoch": int(best_ep),
            "best_val_s1_iou": float(best_s1),
            "best_val_mm_iou": float(best_mm),
            "T_s1": float(cal_s1["temperature"]),
            "T_mm": float(cal_mm["temperature"]),
            "w_sand": float(torch.nn.functional.softplus(model.physics_gate.raw_w_sand).item()),
            "w_db": float(torch.nn.functional.softplus(model.physics_gate.raw_w_db).item()),
            "train_elapsed_s": round(time.time() - t0, 1),
            "model_state": model.state_dict(),
        },
        tmp_ck,
    )
    os.replace(tmp_ck, ckpt_path)
    print(
        f"[DONE][{variant}|s{seed}] saved {ckpt_path.name} in {time.time()-t0:.0f}s "
        f"(best_ep={best_ep}, T_s1={cal_s1['temperature']:.3f}, T_mm={cal_mm['temperature']:.3f})",
        flush=True,
    )

    del model, optimizer, train_loader, val_loader
    torch.cuda.empty_cache()
    gc.collect()
    return ckpt_path


@torch.no_grad()
def evaluate_e4_e5_specialized_strata(
    model: torch.nn.Module,
    test_loader: DataLoader,
    ood_occ: Dict[str, np.ndarray],
    device: torch.device,
    force_s1_only: bool,
    temperature: float,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Compute:
      1. E4 HAND x DeltaVV stratified Temp-Flood Recall/Prec/F1/IoU/PR-AUC & Bare/Sand FPR
      2. E5a Incidence-angle stratified Temp-Flood & Total-Water IoU (<35, 35-40, >=40 deg)
      3. E5b Sri Lanka (Cyclone Mora) & DeltaVV>0 wind-brightened water recall
    """
    model.eval()
    e4_strata = [
        "ALL_TempFlood",
        "LowHAND_le10m",
        "HighHAND_gt10m",
        "Stationary_absDV_lt15",
        "Dropping_DV_lt_m3",
        "Rising_DV_ge_p15",
        "LowHAND_x_Stationary",
        "LowHAND_x_Dropping",
        "HighHAND_x_Stationary",
        "HighHAND_x_Dropping",
        "DenseCanopy_LowHAND_Rising",
    ]
    e4_conf = {s: [0, 0, 0, 0] for s in e4_strata}
    e4_bare = {s: [0, 0] for s in e4_strata}  # [bare_fp, bare_neg]
    e4_sand = {s: [0, 0] for s in e4_strata}  # [sand_fp, sand_neg]
    # Strided probability samples for exact PR-AUC per stratum (stride 4 -> ~1.6M pixels total)
    e4_p_buf: Dict[str, List[np.ndarray]] = {s: [] for s in e4_strata}
    e4_y_buf: Dict[str, List[np.ndarray]] = {s: [] for s in e4_strata}

    ang_bins = [("<35deg", 0.0, 35.0), ("35-40deg", 35.0, 40.0), (">=40deg", 40.0, 90.0)]
    ang_acc = {lbl: {"tot": [0, 0, 0], "tmp": [0, 0, 0]} for lbl, _, _ in ang_bins}

    mora_strata = ("SriLanka_ALL", "SriLanka_DV_gt0", "SriLanka_DV_gt15", "SriLanka_DV_le0", "OOD_DV_gt0_AllEvents")
    mora_acc = {s: {"tot": [0, 0, 0], "tmp": [0, 0, 0]} for s in mora_strata}

    for batch in test_loader:
        b = {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
        if not force_s1_only:
            b = apply_cloud_filter(b)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model.forward_batch(b, force_s1_only=force_s1_only, include_teacher=False)
        probs = torch.sigmoid(out["logits"].float() / float(temperature)).squeeze(1).cpu().numpy()
        lbl_np = b["label"].cpu().numpy()
        cov_np = b["covariates_v2"].cpu().numpy()
        ang_true_np = batch["s1_angle_true"].numpy()

        for i in range(probs.shape[0]):
            cid = str(batch["chip_id"][i])
            ev = str(batch["event"][i])
            p = probs[i]
            pred = p >= 0.50
            lbl = lbl_np[i]
            valid = lbl >= 0
            y = lbl == 1
            valid_tmp = valid & (ood_occ[cid] < 80)

            hand = cov_np[i, COV_V2_IDX["hand_m"]]
            dvv = cov_np[i, COV_V2_IDX["delta_vv"]]
            pre_vv = cov_np[i, COV_V2_IDX["s1_pre_vv"]]
            ndvi = cov_np[i, COV_V2_IDX["ndvi_pre"]]
            wc_bare = cov_np[i, COV_V2_IDX["wc_bare_sparse"]] > 0.5
            ang = ang_true_np[i]

            low_h = hand <= 10.0
            high_h = hand > 10.0
            stat_dv = np.abs(dvv) < 1.5
            drop_dv = dvv < -3.0
            rise_dv = dvv >= 1.5

            s_masks = {
                "ALL_TempFlood": valid_tmp,
                "LowHAND_le10m": valid_tmp & low_h,
                "HighHAND_gt10m": valid_tmp & high_h,
                "Stationary_absDV_lt15": valid_tmp & stat_dv,
                "Dropping_DV_lt_m3": valid_tmp & drop_dv,
                "Rising_DV_ge_p15": valid_tmp & rise_dv,
                "LowHAND_x_Stationary": valid_tmp & low_h & stat_dv,
                "LowHAND_x_Dropping": valid_tmp & low_h & drop_dv,
                "HighHAND_x_Stationary": valid_tmp & high_h & stat_dv,
                "HighHAND_x_Dropping": valid_tmp & high_h & drop_dv,
                "DenseCanopy_LowHAND_Rising": valid_tmp & (ndvi >= 0.45) & low_h & rise_dv,
            }

            bare_neg_base = wc_bare & (~y)
            sand_neg_base = wc_bare & (pre_vv < -16.0) & (~y)

            for sname, sm in s_masks.items():
                if not sm.any():
                    continue
                pm = pred[sm]
                ym = y[sm]
                e4_conf[sname][0] += int((pm & ym).sum())
                e4_conf[sname][1] += int((pm & (~ym)).sum())
                e4_conf[sname][2] += int(((~pm) & ym).sum())
                e4_conf[sname][3] += int(((~pm) & (~ym)).sum())

                bm = sm & bare_neg_base
                if bm.any():
                    e4_bare[sname][0] += int(pred[bm].sum())
                    e4_bare[sname][1] += int(bm.sum())
                sdm = sm & sand_neg_base
                if sdm.any():
                    e4_sand[sname][0] += int(pred[sdm].sum())
                    e4_sand[sname][1] += int(sdm.sum())

                # Stride-4 sample for PR-AUC
                sm4 = sm[::4, ::4]
                if sm4.any():
                    e4_p_buf[sname].append(p[::4, ::4][sm4].astype(np.float32))
                    e4_y_buf[sname].append(y[::4, ::4][sm4].astype(np.uint8))

            # E5a angle bins
            for blbl, lo, hi in ang_bins:
                am = (ang >= lo) & (ang < hi)
                for tkey, vm in (("tot", valid), ("tmp", valid_tmp)):
                    m = vm & am
                    if m.any():
                        pm, ym = pred[m], y[m]
                        ang_acc[blbl][tkey][0] += int((pm & ym).sum())
                        ang_acc[blbl][tkey][1] += int((pm & (~ym)).sum())
                        ang_acc[blbl][tkey][2] += int(((~pm) & ym).sum())

            # E5b Sri Lanka / Cyclone Mora wind-brightening strata
            m_list = [("OOD_DV_gt0_AllEvents", dvv > 0.0)]
            if ev == "Sri-Lanka":
                m_list.extend(
                    [
                        ("SriLanka_ALL", np.ones_like(valid, dtype=bool)),
                        ("SriLanka_DV_gt0", dvv > 0.0),
                        ("SriLanka_DV_gt15", dvv >= 1.5),
                        ("SriLanka_DV_le0", dvv <= 0.0),
                    ]
                )
            for ms, mmask in m_list:
                for tkey, vm in (("tot", valid), ("tmp", valid_tmp)):
                    m = vm & mmask
                    if m.any():
                        pm, ym = pred[m], y[m]
                        mora_acc[ms][tkey][0] += int((pm & ym).sum())
                        mora_acc[ms][tkey][1] += int((pm & (~ym)).sum())
                        mora_acc[ms][tkey][2] += int(((~pm) & ym).sum())

    e4_rows = []
    for sname in e4_strata:
        tp, fp, fn, tn = e4_conf[sname]
        bfp, bneg = e4_bare[sname]
        sfp, sneg = e4_sand[sname]
        if e4_p_buf[sname]:
            p_all = np.concatenate(e4_p_buf[sname])
            y_all = np.concatenate(e4_y_buf[sname])
            pr_auc = float(average_precision_score(y_all, p_all)) if (y_all.sum() > 0 and y_all.sum() < len(y_all)) else float("nan")
        else:
            pr_auc = float("nan")
        e4_rows.append(
            {
                "stratum": sname,
                "temp_tp": tp,
                "temp_fp": fp,
                "temp_fn": fn,
                "temp_tn": tn,
                "temp_iou": tp / max(1, tp + fp + fn),
                "temp_f1": 2 * tp / max(1, 2 * tp + fp + fn),
                "temp_prec": tp / max(1, tp + fp),
                "temp_rec": tp / max(1, tp + fn),
                "temp_pr_auc": pr_auc,
                "bare_fpr": bfp / max(1, bneg),
                "bare_fp": bfp,
                "bare_neg": bneg,
                "dark_bare_sand_fpr": sfp / max(1, sneg),
                "dark_bare_sand_fp": sfp,
                "dark_bare_sand_neg": sneg,
            }
        )

    ang_rows = []
    for blbl, _, _ in ang_bins:
        t_tp, t_fp, t_fn = ang_acc[blbl]["tot"]
        f_tp, f_fp, f_fn = ang_acc[blbl]["tmp"]
        ang_rows.append(
            {
                "angle_bin": blbl,
                "total_water_iou": t_tp / max(1, t_tp + t_fp + t_fn),
                "temp_flood_iou": f_tp / max(1, f_tp + f_fp + f_fn),
                "temp_flood_rec": f_tp / max(1, f_tp + f_fn),
                "temp_flood_prec": f_tp / max(1, f_tp + f_fp),
            }
        )

    mora_rows = []
    for ms in mora_strata:
        t_tp, t_fp, t_fn = mora_acc[ms]["tot"]
        f_tp, f_fp, f_fn = mora_acc[ms]["tmp"]
        mora_rows.append(
            {
                "mora_stratum": ms,
                "total_water_iou": t_tp / max(1, t_tp + t_fp + t_fn),
                "total_water_rec": t_tp / max(1, t_tp + t_fn),
                "temp_flood_iou": f_tp / max(1, f_tp + f_fp + f_fn),
                "temp_flood_rec": f_tp / max(1, f_tp + f_fn),
                "temp_flood_prec": f_tp / max(1, f_tp + f_fp),
                "temp_pos_px": int(f_tp + f_fn),
            }
        )

    return e4_rows, ang_rows, mora_rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage V4-2 E4 & E5 controlled ablations.")
    parser.add_argument("--variants", nargs="+", default=list(VARIANT_SPECS.keys()))
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()

    t_all = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mirror_v2_to_fastcache()
    ood_occ = ensure_ood_jrc_occ()

    if not args.eval_only:
        for v in args.variants:
            for sd in args.seeds:
                train_one_e4_e5_variant(
                    variant=v,
                    seed=sd,
                    epochs=args.epochs,
                    batch_size=args.batch_size,
                    grad_accum=args.grad_accum,
                    base_lr=args.lr,
                    device=device,
                    force=args.force,
                )

    summary_rows: List[Dict[str, Any]] = []
    event_rows: List[Dict[str, Any]] = []
    chip_rows: List[Dict[str, Any]] = []
    e4_strat_rows: List[Dict[str, Any]] = []
    e5_ang_rows: List[Dict[str, Any]] = []
    e5_mora_rows: List[Dict[str, Any]] = []

    ds_test_std = ControlledE4E5Dataset(raw_sigma0=False, split="test", augment=False, crop_size=None)
    ds_test_raw = ControlledE4E5Dataset(raw_sigma0=True, split="test", augment=False, crop_size=None)
    loader_std = DataLoader(ds_test_std, batch_size=4, shuffle=False, num_workers=2, pin_memory=True)
    loader_raw = DataLoader(ds_test_raw, batch_size=4, shuffle=False, num_workers=2, pin_memory=True)

    for v in args.variants:
        spec = VARIANT_SPECS[v]
        loader = loader_raw if spec["raw_sigma0"] else loader_std
        for sd in args.seeds:
            ckpt = CKPT_V4_2_DIR / f"{v}_seed{sd}.pt"
            if not ckpt.exists():
                continue
            model = build_e4_e5_model(spec, load_stageA=False, pretrained=False).to(device)
            ck = torch.load(ckpt, map_location=device, weights_only=True)
            model.load_state_dict(ck["model_state"])
            model.eval()
            temps = {"s1_only": float(ck["T_s1"]), "s1_s2_cloud_filtered": float(ck["T_mm"])}

            for mode in ("s1_only", "s1_s2_cloud_filtered"):
                f_s1 = mode == "s1_only"
                ev_res = evaluate_dual_ood(
                    model, loader, ood_occ, device, force_s1_only=f_s1, temperature=temps[mode]
                )
                summary_rows.append({"variant": v, "mode": mode, "seed": sd, "w_sand": ck["w_sand"], "w_db": ck["w_db"], **ev_res["summary"]})
                for er in ev_res["per_event"]:
                    event_rows.append({"variant": v, "mode": mode, "seed": sd, **er})
                for cr in ev_res["per_chip"]:
                    chip_rows.append({"variant": v, "mode": mode, "seed": sd, **cr})

                e4_r, ang_r, mora_r = evaluate_e4_e5_specialized_strata(
                    model, loader, ood_occ, device, force_s1_only=f_s1, temperature=temps[mode]
                )
                for r in e4_r:
                    e4_strat_rows.append({"variant": v, "mode": mode, "seed": sd, **r})
                for r in ang_r:
                    e5_ang_rows.append({"variant": v, "mode": mode, "seed": sd, **r})
                for r in mora_r:
                    e5_mora_rows.append({"variant": v, "mode": mode, "seed": sd, **r})

            print(
                f"[EVAL] {v:20s} s{sd} | "
                f"s1_only TempIoU={summary_rows[-2]['pooled_temp_iou']:.4f} (EvMac={summary_rows[-2]['event_macro_temp_iou']:.4f}) | "
                f"s1_s2 TempIoU={summary_rows[-1]['pooled_temp_iou']:.4f} (EvMac={summary_rows[-1]['event_macro_temp_iou']:.4f})",
                flush=True,
            )
            del model
            torch.cuda.empty_cache()

    pd.DataFrame(summary_rows).to_csv(TABLES_DIR / "v4_2_e4_e5_per_seed_summary.csv", index=False)
    pd.DataFrame(event_rows).to_csv(TABLES_DIR / "v4_2_e4_e5_per_event.csv", index=False)
    pd.DataFrame(chip_rows).to_csv(TABLES_DIR / "v4_2_e4_e5_per_chip.csv", index=False)
    pd.DataFrame(e4_strat_rows).to_csv(TABLES_DIR / "v4_2_e4_factorial_stratified.csv", index=False)
    pd.DataFrame(e5_ang_rows).to_csv(TABLES_DIR / "v4_2_e5_angle_stratified.csv", index=False)
    pd.DataFrame(e5_mora_rows).to_csv(TABLES_DIR / "v4_2_e5_wind_mora_stratified.csv", index=False)

    df_s = pd.DataFrame(summary_rows)
    agg = df_s.groupby(["mode", "variant"], as_index=False)[
        ["pooled_temp_iou", "event_macro_temp_iou", "pooled_total_iou", "event_macro_total_iou", "bare_sand_v4_fpr", "ece_total", "brier_total"]
    ].mean()
    print(f"\n=== E4 & E5 Controlled Summary (3-Seed Mean, total elapsed={time.time()-t_all:.0f}s) ===")
    print(agg.round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
