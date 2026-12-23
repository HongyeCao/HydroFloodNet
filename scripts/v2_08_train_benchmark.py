#!/usr/bin/env python3
"""Stage V2-3 Stage B: 3-Seed Full RSE Benchmark Trainer & Comprehensive OOD Test Evaluator.

Supports:
  - Pure-SAR Reference      : V2_M0_SAR
  - External SOTA & EO FM   : D1_ResUNet_Pre, D2_SegFormer_B2, D3_ConvNeXt_UPerNet, D4_RS_Foundation (DOFA)
  - Physics-Guided Ablations: Ours_A0, Ours_A1, Ours_A2, Ours_A3, Ours_Full
                              (initialized from Stage-A Cleanlab WeaklyLabeled pretrained checkpoint)

Protocol:
  - 3 independent seeds (`42, 43, 44`), 40 epochs, 5-epoch linear warmup + cosine annealing,
    patience=15 (checked strictly after epoch 25 so models never collapse early).
  - Uncompressed NVMe `.pt` fastcache (`/tmp/rse_flood_fastcache/processed_v2_pt`) for ~4x faster epochs.
  - Structured modality dropout (50% full-S2 drop + 30% synthetic cloud occlusion + 20% clean).
  - Full resumability: skips any `(model, seed)` whose evaluation JSON + checkpoint already exist.
  - Saves rich per-chip OOD test predictions, ECE/Brier histograms, hydraulic consistency metrics,
    and 5-axis stratified error counts (`NDVI_pre`, `HAND`, `delta_vv`, `angle`, `specular_sand`)
    for both `s1_only` and `s1_s2_cloud_filtered` modes.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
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
import torch.nn.functional as F
from torch.utils.data import DataLoader

WORKSPACE_ROOT = Path("/mnt/e/rse_hydro_flood_mapping")
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from scripts.models_v2 import (
    COV_V2_IDX,
    PhysicsDistillFloodLoss,
    Sen1Floods11V2Dataset,
    build_v2_model,
    compute_specular_sand_susceptibility,
    masked_bce_dice_loss,
    mirror_v2_to_fastcache,
)
from scripts.models_v2.external_baselines import build_external_baseline
from scripts.models_v2.hydro_flood_net_v2 import load_stageA_pretrained_weights
from scripts.models_v2.hydro_graph_v2 import gather_8_neighbors

CKPT_DIR = WORKSPACE_ROOT / "outputs" / "checkpoints_v2"
EVAL_CACHE_DIR = WORKSPACE_ROOT / "outputs" / "tables" / "v2_eval_cache"
STAGE_A_CKPT = CKPT_DIR / "stageA_weak_pretrained_convnext.pt"

ALL_MODELS = [
    "V2_M0_SAR",
    "D1_ResUNet_Pre",
    "D2_SegFormer_B2",
    "D3_ConvNeXt_UPerNet",
    "D4_RS_Foundation",
    "Ours_A0",
    "Ours_A1",
    "Ours_A2",
    "Ours_A3",
    "Ours_Full",
]

OURS_MODELS = {"Ours_A0", "Ours_A1", "Ours_A2", "Ours_A3", "Ours_Full"}
EXTERNAL_MODELS = {"D1_ResUNet_Pre", "D2_SegFormer_B2", "D3_ConvNeXt_UPerNet", "D4_RS_Foundation"}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def instantiate_model(model_name: str, use_stageA: bool = True) -> torch.nn.Module:
    if model_name in EXTERNAL_MODELS:
        return build_external_baseline(model_name, pretrained=True)
    if model_name == "V2_M0_SAR" or model_name in OURS_MODELS:
        m = build_v2_model(
            mode=model_name.upper(),
            backbone_name="convnext_tiny.fb_in22k_ft_in1k_384",
            pretrained=True,
            dec_dim=128,
            graph_layers=2,
            dropout=0.10,
        )
        if use_stageA and model_name in OURS_MODELS and STAGE_A_CKPT.exists():
            n_load, n_adapt = load_stageA_pretrained_weights(m, STAGE_A_CKPT)
            print(f"[{model_name}] Loaded Stage-A WeaklyLabeled weights: exact={n_load}, stem_adapted={n_adapt}")
        return m
    raise ValueError(f"Unknown model_name: {model_name}")


def build_loss_for_model(model_name: str) -> PhysicsDistillFloodLoss:
    if model_name == "V2_M0_SAR" or model_name in EXTERNAL_MODELS:
        return PhysicsDistillFloodLoss(
            lambda_sar=0.0,
            lambda_teacher=0.0,
            lambda_distill=0.0,
            lambda_sand=0.0,
            lambda_hydro=0.0,
        )
    if model_name == "Ours_A0":
        return PhysicsDistillFloodLoss(
            lambda_sar=0.60,
            lambda_teacher=0.0,
            lambda_distill=0.0,
            lambda_sand=0.0,
            lambda_hydro=0.0,
        )
    if model_name == "Ours_A1":
        return PhysicsDistillFloodLoss(
            lambda_sar=0.60,
            lambda_teacher=0.0,
            lambda_distill=0.0,
            lambda_sand=0.0,
            lambda_hydro=0.0,
        )
    if model_name == "Ours_A2":
        return PhysicsDistillFloodLoss(
            lambda_sar=0.65,
            lambda_teacher=0.0,
            lambda_distill=0.0,
            lambda_sand=0.35,
            lambda_hydro=0.0,
        )
    if model_name == "Ours_A3":
        return PhysicsDistillFloodLoss(
            lambda_sar=0.85,
            lambda_teacher=0.50,
            lambda_distill=0.40,
            lambda_sand=0.35,
            lambda_hydro=0.0,
        )
    if model_name == "Ours_Full":
        return PhysicsDistillFloodLoss(
            lambda_sar=0.85,
            lambda_teacher=0.50,
            lambda_distill=0.40,
            lambda_sand=0.35,
            lambda_hydro=0.10,
        )
    raise ValueError(f"Unknown model_name for loss: {model_name}")


def build_optimizer(model_name: str, model: torch.nn.Module, base_lr: float) -> torch.optim.Optimizer:
    if model_name == "D4_RS_Foundation":
        # ViT-Base foundation model benefits from gentle backbone LR + faster FPN head LR
        head_mods = [model.up4, model.up2, model.same16, model.down32, model.fpn, model.head]
        head_ids = {id(p) for m in head_mods for p in m.parameters()}
        bb_params = [p for p in model.parameters() if id(p) not in head_ids and p.requires_grad]
        hd_params = [p for p in model.parameters() if id(p) in head_ids and p.requires_grad]
        return torch.optim.AdamW(
            [{"params": bb_params, "lr": base_lr * 0.15}, {"params": hd_params, "lr": base_lr * 1.5}],
            weight_decay=1e-4,
        )
    if hasattr(model, "sar_backbone"):
        # Multi-task physics+distillation loss has ~2.5x larger gradient norm than single-head BCE+Dice,
        # so scale effective LR gently with weight_decay=5e-4 for smooth 40-epoch OOD generalization.
        scale = 0.60 if model_name in OURS_MODELS else 1.0
        bb_params = list(model.sar_backbone.parameters())
        bb_ids = {id(p) for p in bb_params}
        hd_params = [p for p in model.parameters() if id(p) not in bb_ids]
        return torch.optim.AdamW(
            [{"params": bb_params, "lr": base_lr * 0.25 * scale}, {"params": hd_params, "lr": base_lr * scale}],
            weight_decay=5e-4 if model_name in OURS_MODELS else 1e-4,
        )
    if hasattr(model, "net") and hasattr(model.net, "encoder"):
        bb_params = list(model.net.encoder.parameters())
        bb_ids = {id(p) for p in bb_params}
        hd_params = [p for p in model.parameters() if id(p) not in bb_ids]
        return torch.optim.AdamW(
            [{"params": bb_params, "lr": base_lr * 0.35}, {"params": hd_params, "lr": base_lr}],
            weight_decay=1e-4,
        )
    return torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=1e-4)


def apply_cloud_filter(batch: Dict[str, Any], cloud_thresh: float = 0.50) -> Dict[str, Any]:
    b = dict(batch)
    clear = (b["s2_cloud_prob"] < cloud_thresh) & (b["s2_valid_mask"] > 0)
    b["s2"] = b["s2"] * clear.unsqueeze(1).to(b["s2"].dtype)
    b["s2_valid_mask"] = clear.to(torch.uint8)
    b["s2_cloud_prob"] = torch.where(clear, b["s2_cloud_prob"], torch.ones_like(b["s2_cloud_prob"]))
    return b


@torch.no_grad()
def evaluate_quick_val(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    force_s1_only: bool,
) -> Dict[str, float]:
    model.eval()
    tp = fp = fn = 0
    for batch in loader:
        b = {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
        if not force_s1_only:
            b = apply_cloud_filter(b)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model.forward_batch(b, force_s1_only=force_s1_only, include_teacher=False)
        preds = out["probs"].squeeze(1) >= 0.50
        lbl = b["label"]
        valid = lbl >= 0
        y = lbl == 1
        tp += int((preds & y & valid).sum().item())
        fp += int((preds & (~y) & valid).sum().item())
        fn += int(((~preds) & y & valid).sum().item())
    iou = tp / max(1, tp + fp + fn)
    f1 = (2 * tp) / max(1, 2 * tp + fp + fn)
    return {"iou": iou, "f1": f1}


def _bin_confusion(preds: np.ndarray, y: np.ndarray, mask: np.ndarray) -> List[int]:
    if not mask.any():
        return [0, 0, 0, 0]
    p = preds[mask]
    t = y[mask]
    tp = int((p & t).sum())
    fp = int((p & (~t)).sum())
    fn = int(((~p) & t).sum())
    tn = int(((~p) & (~t)).sum())
    return [tp, fp, fn, tn]


@torch.no_grad()
def evaluate_full_ood_test(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    force_s1_only: bool,
    ece_bins: int = 15,
    temperature: float = 1.0,
) -> Dict[str, Any]:
    """Comprehensive OOD evaluation returning per-chip metrics, ECE bins, hydraulic violation,
    upland/sand FPR, and 5-axis physical stratification confusion tables."""
    model.eval()
    per_chip: List[Dict[str, Any]] = []

    # Calibration bin accumulators
    cal_count = np.zeros(ece_bins, dtype=np.int64)
    cal_prob_sum = np.zeros(ece_bins, dtype=np.float64)
    cal_pos_sum = np.zeros(ece_bins, dtype=np.float64)
    brier_sum = 0.0
    total_valid_px = 0

    # Stratified confusion accumulators: axis -> bin_label -> [tp, fp, fn, tn]
    strat_specs = {
        "ndvi_pre": [("<0.15", -2.0, 0.15), ("0.15-0.35", 0.15, 0.35), ("0.35-0.55", 0.35, 0.55), (">=0.55", 0.55, 2.0)],
        "hand_m": [("<2m", -1.0, 2.0), ("2-5m", 2.0, 5.0), ("5-15m", 5.0, 15.0), (">=15m", 15.0, 1e6)],
        "delta_vv": [("<-3dB_drop", -100.0, -3.0), ("-3..-1dB", -3.0, -1.0), ("-1..+1.5dB", -1.0, 1.5), (">=+1.5dB_db", 1.5, 100.0)],
        "s1_angle": [("<35deg", 0.0, 35.0), ("35-40deg", 35.0, 40.0), (">=40deg", 40.0, 90.0)],
    }
    strat_acc: Dict[str, Dict[str, np.ndarray]] = {
        ax: {lbl: np.zeros(4, dtype=np.int64) for lbl, _, _ in bins}
        for ax, bins in strat_specs.items()
    }
    strat_acc["worldcover_zone"] = {
        k: np.zeros(4, dtype=np.int64) for k in ("bare_sparse", "cropland", "tree_canopy", "builtup", "specular_sand_risk")
    }

    for batch in loader:
        b = {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
        if not force_s1_only:
            b = apply_cloud_filter(b)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model.forward_batch(b, force_s1_only=force_s1_only, include_teacher=False)

        if abs(float(temperature) - 1.0) > 1e-6:
            probs_t = torch.sigmoid(out["logits"].float() / float(temperature))
        else:
            probs_t = out["probs"].float()  # (B, 1, H, W)
        cov_t = b["covariates_v2"].float()

        # Hydraulic downhill monotonicity violation rate on stride-4 30m FABDEM edges
        p4 = F.avg_pool2d(probs_t, 4, 4)
        z4 = F.avg_pool2d(cov_t[:, COV_V2_IDX["elevation_m"] : COV_V2_IDX["elevation_m"] + 1], 4, 4)
        h4 = F.avg_pool2d(cov_t[:, COV_V2_IDX["hand_m"] : COV_V2_IDX["hand_m"] + 1], 4, 4)
        v4 = (F.avg_pool2d((b["label"] >= 0).unsqueeze(1).float(), 4, 4) > 0.75).float()
        p4_n, in_b = gather_8_neighbors(p4)
        z4_n, _ = gather_8_neighbors(z4)
        v4_n, _ = gather_8_neighbors(v4)
        down_edge = (in_b > 0.5) & (v4.unsqueeze(1) > 0.5) & (v4_n > 0.5) & ((z4.unsqueeze(1) - z4_n) > 1.0) & (h4.unsqueeze(1) < 20.0)
        viol_edge = down_edge & ((p4.unsqueeze(1) - p4_n) > 0.05)

        # Specular sand susceptibility map
        s_sand_t = compute_specular_sand_susceptibility(
            cov_t, hydro_scalars=b["hydro_scalars"].float(), jrc_perm_water=b["jrc_perm_water"]
        ).squeeze(1)

        probs_np = probs_t.squeeze(1).cpu().numpy()
        lbl_np = b["label"].cpu().numpy()
        cov_np = cov_t.cpu().numpy()
        sand_np = s_sand_t.cpu().numpy()
        down_np = down_edge.cpu().numpy()
        viol_np = viol_edge.cpu().numpy()

        B = probs_np.shape[0]
        for i in range(B):
            cid = str(batch["chip_id"][i])
            ev = str(batch["event"][i])
            p = probs_np[i]
            l = lbl_np[i]
            valid = l >= 0
            y = l == 1
            pred = p >= 0.50

            tp = int((pred & y & valid).sum())
            fp = int((pred & (~y) & valid).sum())
            fn = int(((~pred) & y & valid).sum())
            tn = int(((~pred) & (~y) & valid).sum())

            hand = cov_np[i, COV_V2_IDX["hand_m"]]
            ndvi = cov_np[i, COV_V2_IDX["ndvi_pre"]]
            dvv = cov_np[i, COV_V2_IDX["delta_vv"]]
            ang = cov_np[i, COV_V2_IDX["s1_angle"]]
            wc_bare = cov_np[i, COV_V2_IDX["wc_bare_sparse"]] > 0.5
            wc_crop = cov_np[i, COV_V2_IDX["wc_cropland"]] > 0.5
            wc_tree = cov_np[i, COV_V2_IDX["wc_tree"]] > 0.5
            wc_built = cov_np[i, COV_V2_IDX["wc_builtup"]] > 0.5
            sand_risk = sand_np[i] > 0.25

            up_neg = valid & (hand > 15.0) & (~y)
            sand_neg = valid & sand_risk & (~y)
            bare_neg = valid & wc_bare & (hand > 10.0) & (~y)

            n_down = int(down_np[i].sum())
            n_viol = int(viol_np[i].sum())

            per_chip.append(
                {
                    "chip_id": cid,
                    "event": ev,
                    "tp": tp,
                    "fp": fp,
                    "fn": fn,
                    "tn": tn,
                    "iou": tp / max(1, tp + fp + fn),
                    "f1": 2 * tp / max(1, 2 * tp + fp + fn),
                    "upland_fp": int((pred & up_neg).sum()),
                    "upland_neg": int(up_neg.sum()),
                    "sand_fp": int((pred & sand_neg).sum()),
                    "sand_neg": int(sand_neg.sum()),
                    "bare_fp": int((pred & bare_neg).sum()),
                    "bare_neg": int(bare_neg.sum()),
                    "mono_viol_edges": n_viol,
                    "mono_total_edges": n_down,
                }
            )

            # Calibration accumulation on valid pixels
            if valid.any():
                pv = p[valid]
                yv = y[valid].astype(np.float64)
                brier_sum += float(np.sum((pv - yv) ** 2))
                total_valid_px += int(pv.size)
                bidx = np.clip((pv * ece_bins).astype(np.int64), 0, ece_bins - 1)
                cal_count += np.bincount(bidx, minlength=ece_bins)
                cal_prob_sum += np.bincount(bidx, weights=pv, minlength=ece_bins)
                cal_pos_sum += np.bincount(bidx, weights=yv, minlength=ece_bins)

            # Stratified accumulation
            for ax, arr in [("ndvi_pre", ndvi), ("hand_m", hand), ("delta_vv", dvv), ("s1_angle", ang)]:
                for blbl, lo, hi in strat_specs[ax]:
                    m = valid & (arr >= lo) & (arr < hi)
                    strat_acc[ax][blbl] += np.array(_bin_confusion(pred, y, m), dtype=np.int64)

            for zname, zmask in [
                ("bare_sparse", wc_bare),
                ("cropland", wc_crop),
                ("tree_canopy", wc_tree),
                ("builtup", wc_built),
                ("specular_sand_risk", sand_risk),
            ]:
                strat_acc["worldcover_zone"][zname] += np.array(_bin_confusion(pred, y, valid & zmask), dtype=np.int64)

    # Pooled summary
    tp_all = sum(r["tp"] for r in per_chip)
    fp_all = sum(r["fp"] for r in per_chip)
    fn_all = sum(r["fn"] for r in per_chip)
    tn_all = sum(r["tn"] for r in per_chip)
    pooled_iou = tp_all / max(1, tp_all + fp_all + fn_all)
    pooled_f1 = 2 * tp_all / max(1, 2 * tp_all + fp_all + fn_all)
    prec = tp_all / max(1, tp_all + fp_all)
    rec = tp_all / max(1, tp_all + fn_all)
    upland_fpr = sum(r["upland_fp"] for r in per_chip) / max(1, sum(r["upland_neg"] for r in per_chip))
    sand_fpr = sum(r["sand_fp"] for r in per_chip) / max(1, sum(r["sand_neg"] for r in per_chip))
    bare_fpr = sum(r["bare_fp"] for r in per_chip) / max(1, sum(r["bare_neg"] for r in per_chip))
    mono_viol = sum(r["mono_viol_edges"] for r in per_chip) / max(1, sum(r["mono_total_edges"] for r in per_chip))

    ece = 0.0
    if total_valid_px > 0:
        for b_i in range(ece_bins):
            if cal_count[b_i] > 0:
                ece += (cal_count[b_i] / total_valid_px) * abs(
                    (cal_pos_sum[b_i] / cal_count[b_i]) - (cal_prob_sum[b_i] / cal_count[b_i])
                )
    brier = brier_sum / max(1, total_valid_px)

    strat_out = {
        ax: {blbl: vals.tolist() for blbl, vals in bdict.items()}
        for ax, bdict in strat_acc.items()
    }
    return {
        "pooled_iou": pooled_iou,
        "pooled_f1": pooled_f1,
        "precision": prec,
        "recall": rec,
        "macro_chip_iou": float(np.mean([r["iou"] for r in per_chip])),
        "upland_fpr": upland_fpr,
        "sand_fpr": sand_fpr,
        "bare_fpr": bare_fpr,
        "mono_viol": mono_viol,
        "ece": float(ece),
        "brier": float(brier),
        "cal_bins": {
            "count": cal_count.tolist(),
            "prob_sum": cal_prob_sum.tolist(),
            "pos_sum": cal_pos_sum.tolist(),
        },
        "stratified": strat_out,
        "per_chip": per_chip,
    }


def run_one_experiment(
    model_name: str,
    seed: int,
    epochs: int,
    warmup_epochs: int,
    patience: int,
    min_epochs_before_es: int,
    batch_size: int,
    base_lr: float,
    device: torch.device,
    force: bool = False,
) -> Dict[str, Any]:
    ckpt_path = CKPT_DIR / f"{model_name}_seed{seed}.pt"
    eval_path = EVAL_CACHE_DIR / f"{model_name}_seed{seed}.json"

    if eval_path.exists() and ckpt_path.exists() and not force:
        res = json.loads(eval_path.read_text(encoding="utf-8"))
        print(
            f"[SKIP] {model_name:20s} seed={seed} | "
            f"OOD s1_only IoU={res['test_s1_only']['pooled_iou']:.4f} | "
            f"s1_s2 IoU={res['test_s1_s2']['pooled_iou']:.4f}"
        )
        return res

    seed_everything(seed)
    t0 = time.time()
    bs = min(batch_size, 6) if model_name == "D4_RS_Foundation" else batch_size

    is_sar_only_model = model_name == "V2_M0_SAR"
    ds_train = Sen1Floods11V2Dataset(
        split="train",
        augment=True,
        crop_size=384,
        full_s2_drop_prob=0.50 if not is_sar_only_model else 0.0,
        cloud_occlude_prob=0.30 if not is_sar_only_model else 0.0,
        force_s1_only=is_sar_only_model,
    )
    ds_val = Sen1Floods11V2Dataset(split="val", augment=False, crop_size=None)
    ds_test = Sen1Floods11V2Dataset(split="test", augment=False, crop_size=None)

    train_loader = DataLoader(
        ds_train,
        batch_size=bs,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        drop_last=True,
        persistent_workers=True,
    )
    val_loader = DataLoader(ds_val, batch_size=4, shuffle=False, num_workers=4, pin_memory=True, persistent_workers=True)
    test_loader = DataLoader(ds_test, batch_size=4, shuffle=False, num_workers=4, pin_memory=True)

    model = instantiate_model(model_name, use_stageA=True).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    loss_fn = build_loss_for_model(model_name)
    optimizer = build_optimizer(model_name, model, base_lr=base_lr)

    def lr_lambda(ep_idx: int) -> float:
        if ep_idx < warmup_epochs:
            return float(ep_idx + 1) / float(max(1, warmup_epochs))
        progress = float(ep_idx - warmup_epochs) / float(max(1, epochs - warmup_epochs))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    best_score = -1.0
    best_ep = 0
    best_val_s1 = 0.0
    best_val_mm = 0.0
    no_improve = 0
    history: List[Dict[str, float]] = []

    print(f"\n[TRAIN] === {model_name} (seed={seed}, params={n_params/1e6:.2f}M, bs={bs}, epochs={epochs}) ===")
    for ep in range(1, epochs + 1):
        model.train()
        tot_loss = 0.0
        n_b = 0
        for batch in train_loader:
            b = {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model.forward_batch(
                    b,
                    force_s1_only=is_sar_only_model,
                    include_teacher=(model_name in ("Ours_A3", "Ours_Full")),
                )
                losses = loss_fn(out, b)
            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tot_loss += float(losses["total"].item())
            n_b += 1
        scheduler.step()

        v_s1 = evaluate_quick_val(model, val_loader, device, force_s1_only=True)
        v_mm = v_s1 if is_sar_only_model else evaluate_quick_val(model, val_loader, device, force_s1_only=False)
        sel_score = v_s1["iou"] if is_sar_only_model else (0.5 * v_s1["iou"] + 0.5 * v_mm["iou"])

        history.append(
            {
                "epoch": ep,
                "train_loss": tot_loss / max(1, n_b),
                "val_s1_iou": v_s1["iou"],
                "val_mm_iou": v_mm["iou"],
                "sel_score": sel_score,
            }
        )

        sel_start_ep = max(warmup_epochs, 8) if model_name in OURS_MODELS else warmup_epochs
        if ep >= sel_start_ep and sel_score > best_score + 1e-4:
            best_score = sel_score
            best_ep = ep
            best_val_s1 = v_s1["iou"]
            best_val_mm = v_mm["iou"]
            no_improve = 0
            tmp_ck = ckpt_path.with_suffix(".pt.tmp")
            torch.save({"model_name": model_name, "seed": seed, "epoch": ep, "model_state": model.state_dict()}, tmp_ck)
            os.replace(tmp_ck, ckpt_path)
        elif ep >= sel_start_ep:
            no_improve += 1

        if ep == 1 or ep % 5 == 0 or ep == epochs or ep == best_ep:
            print(
                f"  [{model_name}|s{seed}] Ep {ep:2d}/{epochs} | loss={tot_loss/max(1,n_b):.4f} | "
                f"val_s1={v_s1['iou']:.4f} val_mm={v_mm['iou']:.4f} (best@{best_ep}: {best_val_s1:.4f}/{best_val_mm:.4f})"
            )

        if ep >= min_epochs_before_es and no_improve >= patience:
            print(f"  [{model_name}|s{seed}] Early stopping at ep {ep} (patience={patience} after min_ep={min_epochs_before_es}).")
            break

    # Load best checkpoint and evaluate on all 113 held-out OOD test chips in BOTH modes
    best_sd = torch.load(ckpt_path, map_location=device, weights_only=True)["model_state"]
    model.load_state_dict(best_sd)

    test_s1 = evaluate_full_ood_test(model, test_loader, device, force_s1_only=True)
    test_mm = test_s1 if is_sar_only_model else evaluate_full_ood_test(model, test_loader, device, force_s1_only=False)

    elapsed = round(time.time() - t0, 1)
    result = {
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "model_name": model_name,
        "seed": seed,
        "params": n_params,
        "epochs_run": len(history),
        "best_val_epoch": best_ep,
        "best_val_s1_iou": best_val_s1,
        "best_val_mm_iou": best_val_mm,
        "train_elapsed_s": elapsed,
        "checkpoint_path": str(ckpt_path.relative_to(WORKSPACE_ROOT).as_posix()),
        "test_s1_only": test_s1,
        "test_s1_s2": test_mm,
        "history": history,
    }
    tmp_ev = eval_path.with_suffix(".json.tmp")
    tmp_ev.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_ev, eval_path)

    print(
        f"[DONE] {model_name:20s} seed={seed} ({elapsed:.0f}s, best_ep={best_ep}) | "
        f"OOD Test s1_only IoU={test_s1['pooled_iou']:.4f} (F1={test_s1['pooled_f1']:.4f}, ECE={test_s1['ece']:.4f}) | "
        f"s1_s2 IoU={test_mm['pooled_iou']:.4f} (F1={test_mm['pooled_f1']:.4f}, ECE={test_mm['ece']:.4f})"
    )

    del model, optimizer, train_loader, val_loader, test_loader
    torch.cuda.empty_cache()
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage V2-3 3-seed benchmark trainer.")
    parser.add_argument("--models", nargs="+", default=ALL_MODELS, help="Subset of models to train.")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--min-epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[BENCH] Device={device}, models={args.models}, seeds={args.seeds}, epochs={args.epochs}")

    n_unpacked = mirror_v2_to_fastcache()
    print(f"[BENCH] Fastcache `.pt` NVMe ready ({n_unpacked} newly unpacked chips).")

    for mname in args.models:
        for sd in args.seeds:
            run_one_experiment(
                model_name=mname,
                seed=sd,
                epochs=args.epochs,
                warmup_epochs=args.warmup_epochs,
                patience=args.patience,
                min_epochs_before_es=args.min_epochs,
                batch_size=args.batch_size,
                base_lr=args.lr,
                device=device,
                force=args.force,
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
