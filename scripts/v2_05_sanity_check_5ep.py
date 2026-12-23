#!/usr/bin/env python3
"""Stage V2-2 Verification Gate: 5-Epoch OOD Sanity Check (`s1_only` Negative-Transfer Gate).

Trains for 5 epochs on strict OOD `train` (274 valid chips, 5 events) and evaluates on strict
OOD `val` (58 chips: Mekong + Pakistan):
  1. `V2_M0_SAR`   : Pretrained ConvNeXt-Tiny SAR-only baseline (`VV_post, VH_post, VH-VV`)
  2. `V2_M3_FULL`  : Full Stage V2-2 model (Pretrained ConvNeXt-Tiny + Bi-temporal SAR + 10 m
                     WorldCover/NDVI + Specular-Sand & Double-Bounce Gates + Anisotropic Hydro
                     Graph + Structured Modality Dropout 50%/30% + Privileged S2 Distillation)

Verifies that `V2_M3_FULL` in `s1_only` mode beats BOTH:
  - v1.0 scratch SAR-only M0 best validation IoU (`0.6583`)
  - 5-epoch pretrained ConvNeXt-Tiny SAR-only baseline (`V2_M0_SAR`)

Writes structured metrics to `logs/v2_2_sanity_check.json`.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
from torch.utils.data import DataLoader

WORKSPACE_ROOT = Path("/mnt/e/rse_hydro_flood_mapping")
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from scripts.models_v2 import (
    PhysicsDistillFloodLoss,
    Sen1Floods11V2Dataset,
    build_v2_model,
    mirror_v2_to_fastcache,
)


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate_val(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    force_s1_only: bool,
    cloud_thresh: float = 0.50,
) -> Dict[str, float]:
    model.eval()
    tp = fp = fn = tn = 0
    for batch in loader:
        b = {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
        if not force_s1_only:
            # Cloud-filtered S2 evaluation (zero out pixels with cloud_prob >= cloud_thresh)
            clear = (b["s2_cloud_prob"] < cloud_thresh) & (b["s2_valid_mask"] > 0)
            b["s2"] = b["s2"] * clear.unsqueeze(1).to(b["s2"].dtype)
            b["s2_valid_mask"] = clear.to(torch.uint8)
            b["s2_cloud_prob"] = torch.where(clear, b["s2_cloud_prob"], torch.ones_like(b["s2_cloud_prob"]))

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model.forward_batch(b, force_s1_only=force_s1_only, include_teacher=False)
        preds = (out["probs"].squeeze(1) >= 0.50)
        lbl = b["label"]
        valid = lbl >= 0
        y = lbl == 1

        tp += int((preds & y & valid).sum().item())
        fp += int((preds & (~y) & valid).sum().item())
        fn += int(((~preds) & y & valid).sum().item())
        tn += int(((~preds) & (~y) & valid).sum().item())

    iou = tp / max(1, tp + fp + fn)
    f1 = (2 * tp) / max(1, 2 * tp + fp + fn)
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    return {"iou": iou, "f1": f1, "precision": prec, "recall": rec, "tp": tp, "fp": fp, "fn": fn}


def train_and_eval_5ep(
    mode: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int = 5,
    lr: float = 2e-4,
    seed: int = 42,
) -> Dict[str, Any]:
    seed_everything(seed)
    t0 = time.time()
    model = build_v2_model(mode=mode, pretrained=True, dec_dim=128, graph_layers=2, dropout=0.10).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    is_full = mode == "V2_M3_FULL"
    loss_fn = PhysicsDistillFloodLoss(
        lambda_sar=0.85 if is_full else 0.0,
        lambda_teacher=0.50 if is_full else 0.0,
        lambda_distill=0.40 if is_full else 0.0,
        lambda_sand=0.35 if is_full else 0.0,
        lambda_hydro=0.15 if is_full else 0.0,
    )

    # Lower LR on pretrained backbone (0.25x) vs newly initialized heads/gates/graph (1.0x)
    backbone_params = list(model.sar_backbone.parameters())
    backbone_ids = {id(p) for p in backbone_params}
    head_params = [p for p in model.parameters() if id(p) not in backbone_ids]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": lr * 0.25},
            {"params": head_params, "lr": lr},
        ],
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.05)

    history = []
    best_s1_iou = -1.0
    best_mm_iou = -1.0

    for ep in range(1, epochs + 1):
        model.train()
        ep_loss = 0.0
        n_batches = 0
        for batch in train_loader:
            b = {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model.forward_batch(b, force_s1_only=(not is_full))
                losses = loss_fn(out, b)
            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            ep_loss += float(losses["total"].item())
            n_batches += 1
        scheduler.step()

        val_s1 = evaluate_val(model, val_loader, device, force_s1_only=True)
        val_mm = evaluate_val(model, val_loader, device, force_s1_only=False) if is_full else val_s1
        best_s1_iou = max(best_s1_iou, val_s1["iou"])
        best_mm_iou = max(best_mm_iou, val_mm["iou"])
        row = {
            "epoch": ep,
            "train_loss": ep_loss / max(1, n_batches),
            "val_s1_iou": val_s1["iou"],
            "val_s1_f1": val_s1["f1"],
            "val_mm_iou": val_mm["iou"],
            "val_mm_f1": val_mm["f1"],
        }
        history.append(row)
        print(
            f"[{mode}] Ep {ep}/{epochs} | loss={row['train_loss']:.4f} | "
            f"val_s1_only IoU={val_s1['iou']:.4f} (F1={val_s1['f1']:.4f}) | "
            f"val_s1_s2 IoU={val_mm['iou']:.4f} (F1={val_mm['f1']:.4f})"
        )

    return {
        "mode": mode,
        "params": n_params,
        "elapsed_s": round(time.time() - t0, 1),
        "best_val_s1_only_iou": best_s1_iou,
        "best_val_s1_s2_iou": best_mm_iou,
        "final_val_s1_only_iou": history[-1]["val_s1_iou"],
        "final_val_s1_s2_iou": history[-1]["val_mm_iou"],
        "history": history,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="5-epoch Stage V2-2 sanity check.")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[SANITY] Device={device}, epochs={args.epochs}, batch_size={args.batch_size}")

    n_copied = mirror_v2_to_fastcache()
    print(f"[SANITY] Fastcache mirror synced ({n_copied} newly copied chips).")

    ds_train = Sen1Floods11V2Dataset(
        split="train",
        augment=True,
        crop_size=384,
        full_s2_drop_prob=0.50,
        cloud_occlude_prob=0.30,
    )
    ds_val = Sen1Floods11V2Dataset(split="val", augment=False, crop_size=None)

    train_loader = DataLoader(
        ds_train, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True
    )
    val_loader = DataLoader(ds_val, batch_size=4, shuffle=False, num_workers=4, pin_memory=True)

    res_m0 = train_and_eval_5ep("V2_M0_SAR", train_loader, val_loader, device, epochs=args.epochs, seed=args.seed)
    res_m3 = train_and_eval_5ep("V2_M3_FULL", train_loader, val_loader, device, epochs=args.epochs, seed=args.seed)

    v1_scratch_m0_val_iou = 0.6583
    beats_scratch = res_m3["best_val_s1_only_iou"] > v1_scratch_m0_val_iou
    beats_pretrained_sar = res_m3["best_val_s1_only_iou"] > res_m0["best_val_s1_only_iou"]

    summary = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "epochs": args.epochs,
        "seed": args.seed,
        "v1_scratch_M0_best_val_iou": v1_scratch_m0_val_iou,
        "V2_M0_SAR": res_m0,
        "V2_M3_FULL": res_m3,
        "delta_s1_only_vs_v1_scratch": res_m3["best_val_s1_only_iou"] - v1_scratch_m0_val_iou,
        "delta_s1_only_vs_V2_M0_SAR": res_m3["best_val_s1_only_iou"] - res_m0["best_val_s1_only_iou"],
        "gate_passed": bool(beats_scratch and beats_pretrained_sar),
    }

    out_path = WORKSPACE_ROOT / "logs" / "v2_2_sanity_check.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\n=== STAGE V2-2 5-EPOCH SANITY CHECK SUMMARY ===")
    print(f"  v1.0 Scratch M0 (best val IoU)         : {v1_scratch_m0_val_iou:.4f}")
    print(f"  V2_M0_SAR Pretrained ConvNeXt (s1_only): {res_m0['best_val_s1_only_iou']:.4f}")
    print(f"  V2_M3_FULL Distilled+Phys+Graph s1_only: {res_m3['best_val_s1_only_iou']:.4f} "
          f"(+{summary['delta_s1_only_vs_V2_M0_SAR']:.4f} vs V2_M0_SAR, +{summary['delta_s1_only_vs_v1_scratch']:.4f} vs v1 M0)")
    print(f"  V2_M3_FULL Multimodal s1_s2_filtered   : {res_m3['best_val_s1_s2_iou']:.4f}")
    print(f"  GATE PASSED                            : {summary['gate_passed']}")
    print(f"  Saved report                           : {out_path}")
    return 0 if summary["gate_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
