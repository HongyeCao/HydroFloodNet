#!/usr/bin/env python3
"""Stage V5-3 Step 2: Stage-1 Weak Pretraining on Weak_Pretrain_2093 + HL_Val_58 Sanity Gate.

Strictly uses `python`.
Strictly enforces OOD hygiene: uses ONLY quarantined `Weak_Pretrain_2093` (6 train-only events:
Colombia, Ghana, India, Nigeria, Paraguay, USA) and validates ONLY on `HL_Val_58` (Mekong + Pakistan).
ZERO access to OOD-113, External E7, W2W E8, Dry_Control_16, or quarantined E9!

Outputs:
  - `outputs/checkpoints_v5/stage1_weak_pretrained_v5.pt`
  - `outputs/tables/v5_05_stage1_weak_val58_gate.json`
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
from typing import Any, Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from scripts.v5.models_v5 import (
    Sen1Floods11V5Dataset,
    V5PhysicsDistillLoss,
    V5WeakSymmetricLoss,
    WeakPretrainV5Dataset,
    build_v5_model,
    unpack_v5_handlabeled_fastcache,
    unpack_v5_weak_fastcache,
    verify_v5_model_invariants,
)

CKPT_V5_DIR = WORKSPACE_ROOT / "outputs" / "checkpoints_v5"
TABLES_DIR = WORKSPACE_ROOT / "outputs" / "tables"
OUT_WEAK_CKPT = CKPT_V5_DIR / "stage1_weak_pretrained_v5.pt"
OUT_GATE_JSON = TABLES_DIR / "v5_05_stage1_weak_val58_gate.json"


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _move_batch(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    out = {}
    for k, v in batch.items():
        out[k] = v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v
    return out


@torch.no_grad()
def eval_val58_temp_iou(model: torch.nn.Module, val_loader: DataLoader, device: torch.device, force_s1_only: bool) -> Dict[str, float]:
    model.eval()
    tp_tmp, fp_tmp, fn_tmp = 0, 0, 0
    tp_tot, fp_tot, fn_tot = 0, 0, 0
    for batch in val_loader:
        b = _move_batch(batch, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model.forward_batch(b, force_s1_only=force_s1_only, include_teacher=False)
        pred = (out["logits"].float() > 0.0).squeeze(1)
        y = b["label"]
        jrc = b["jrc_perm_water"] > 0

        v_tot = y >= 0
        y_pos = y == 1
        tp_tot += int((pred & y_pos & v_tot).sum().item())
        fp_tot += int((pred & (~y_pos) & v_tot).sum().item())
        fn_tot += int(((~pred) & y_pos & v_tot).sum().item())

        v_tmp = v_tot & (~jrc)
        tp_tmp += int((pred & y_pos & v_tmp).sum().item())
        fp_tmp += int((pred & (~y_pos) & v_tmp).sum().item())
        fn_tmp += int(((~pred) & y_pos & v_tmp).sum().item())

    iou_tmp = tp_tmp / max(tp_tmp + fp_tmp + fn_tmp, 1)
    iou_tot = tp_tot / max(tp_tot + fp_tot + fn_tot, 1)
    return {"temp_iou": float(iou_tmp), "total_iou": float(iou_tot)}


def run_stage1_weak_pretrain(epochs: int, batch_size: int, lr: float, device: torch.device, force: bool = False) -> Dict[str, Any]:
    CKPT_V5_DIR.mkdir(parents=True, exist_ok=True)
    unpack_v5_handlabeled_fastcache(workers=8)
    _, df_q = unpack_v5_weak_fastcache(workers=8)

    # Filter out severely S1/S2-corrupted weak chips (agree_frac < 0.72)
    kept_df = df_q[df_q["agree_frac"] >= 0.72].reset_index(drop=True)
    kept_ids = kept_df["chip_id"].astype(str).tolist()
    print(f"[V5-STAGE1] Weak quality filter: kept {len(kept_ids)}/{len(df_q)} chips (dropped {len(df_q)-len(kept_ids)} with S1-S2 agree < 0.72)", flush=True)

    ds_val = Sen1Floods11V5Dataset(split="val", sar_mode="harmonic10", augment=False)
    val_loader = DataLoader(ds_val, batch_size=6, shuffle=False, num_workers=4, pin_memory=True)

    if OUT_WEAK_CKPT.exists() and OUT_WEAK_CKPT.stat().st_size > 0 and not force:
        print(f"[V5-STAGE1] Found existing weak checkpoint {OUT_WEAK_CKPT.name}; loading for Val-58 gate.", flush=True)
        ck = torch.load(OUT_WEAK_CKPT, map_location="cpu", weights_only=False)
        return ck.get("meta", {})

    seed_everything(42)
    model = build_v5_model("M1_Harmonic10ch_Base", pretrained=True).to(device)
    inv = verify_v5_model_invariants(model, device)
    print(f"[V5-STAGE1] Pretraining M1 dual-encoder backbone ({inv['n_params_inference']/1e6:.2f}M inf params, 0 BN, bit-exact v_opt=0)", flush=True)

    ds_weak = WeakPretrainV5Dataset(chip_ids=kept_ids, crop_size=384, full_s2_drop_prob=0.50, cloud_occlude_prob=0.30)
    weak_loader = DataLoader(
        ds_weak,
        batch_size=batch_size,
        shuffle=True,
        num_workers=6,
        pin_memory=True,
        drop_last=True,
        persistent_workers=True,
    )

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    total_steps = epochs * len(weak_loader)
    warmup_steps = max(20, len(weak_loader))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / max(float(total_steps - warmup_steps), 1.0)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)
    loss_fn = V5WeakSymmetricLoss(lambda_sar=0.80, lambda_arid=0.15, lambda_distill=0.25)

    best_val_score = -1.0
    best_state = None
    history = []
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        ep_loss = 0.0
        n_b = 0
        t_ep = time.perf_counter()
        for batch in weak_loader:
            b = _move_batch(batch, device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model.forward_batch(b, force_s1_only=False, include_teacher=True)
                loss = loss_fn(out, b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            ep_loss += float(loss.item())
            n_b += 1

        v_s1 = eval_val58_temp_iou(model, val_loader, device, force_s1_only=True)
        v_mm = eval_val58_temp_iou(model, val_loader, device, force_s1_only=False)
        score = 0.5 * v_s1["temp_iou"] + 0.5 * v_mm["temp_iou"]
        history.append({
            "epoch": ep,
            "train_loss": round(ep_loss / max(n_b, 1), 4),
            "val58_s1_temp_iou": round(v_s1["temp_iou"], 4),
            "val58_mm_temp_iou": round(v_mm["temp_iou"], 4),
            "elapsed_s": round(time.perf_counter() - t_ep, 1),
        })
        print(
            f"  [STAGE1] Ep {ep:2d}/{epochs} | loss={ep_loss/max(n_b,1):.4f} | "
            f"Val58 S1={v_s1['temp_iou']:.4f} MM={v_mm['temp_iou']:.4f} | {time.perf_counter()-t_ep:.1f}s",
            flush=True,
        )
        if score > best_val_score:
            best_val_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    meta = {
        "saved_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n_weak_total": len(df_q),
        "n_weak_kept": len(kept_ids),
        "epochs": epochs,
        "best_val58_comb_iou": round(best_val_score, 4),
        "total_elapsed_s": round(time.perf_counter() - t0, 1),
        "history": history,
    }
    tmp = OUT_WEAK_CKPT.with_suffix(".pt.tmp")
    torch.save({"model_state": best_state, "meta": meta}, tmp)
    os.replace(tmp, OUT_WEAK_CKPT)
    print(f"[V5-STAGE1] Saved {OUT_WEAK_CKPT.name} (best Val58 comb={best_val_score:.4f}, {meta['total_elapsed_s']}s)", flush=True)
    return meta


def run_val58_scratch_vs_weak_gate(device: torch.device, epochs: int = 12) -> Dict[str, Any]:
    """Quick matched Val-58 gate comparing ImageNet-Scratch vs Stage-1 Weak-Pretrained on HL_Train_275 -> HL_Val_58."""
    print(f"\n[V5-GATE] Running matched {epochs}-epoch Scratch vs. Weak-Pretrained gate on HL_Val_58...", flush=True)
    ds_train = Sen1Floods11V5Dataset(split="train", sar_mode="harmonic10", augment=True, full_s2_drop_prob=0.50, cloud_occlude_prob=0.30)
    ds_val = Sen1Floods11V5Dataset(split="val", sar_mode="harmonic10", augment=False)
    tr_loader = DataLoader(ds_train, batch_size=6, shuffle=True, num_workers=4, pin_memory=True, drop_last=True, persistent_workers=True)
    va_loader = DataLoader(ds_val, batch_size=6, shuffle=False, num_workers=4, pin_memory=True)

    results = {}
    for tag, use_weak in [("Scratch_ImageNet", False), ("Stage1_WeakPre", True)]:
        seed_everything(42)
        model = build_v5_model("M1_Harmonic10ch_Base", pretrained=True).to(device)
        if use_weak:
            nl, ns = model.load_weak_pretrained_encoders(str(OUT_WEAK_CKPT))
            print(f"  [{tag}] Loaded {nl} weak-pretrained tensors (skipped {ns})", flush=True)
        opt = torch.optim.AdamW(model.parameters(), lr=1.2e-4 if use_weak else 2.0e-4, weight_decay=1e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
        loss_fn = V5PhysicsDistillLoss(lambda_sar=0.85, lambda_teacher=0.35, lambda_distill=0.30, lambda_arid=0.25, lambda_mono=0.0)

        best_s1, best_mm, best_comb = 0.0, 0.0, 0.0
        for ep in range(1, epochs + 1):
            model.train()
            for batch in tr_loader:
                b = _move_batch(batch, device)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model.forward_batch(b, force_s1_only=False, include_teacher=True)
                    loss = loss_fn(out, b)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()
            if ep in (4, 8, epochs):
                vs1 = eval_val58_temp_iou(model, va_loader, device, force_s1_only=True)["temp_iou"]
                vmm = eval_val58_temp_iou(model, va_loader, device, force_s1_only=False)["temp_iou"]
                comb = 0.5 * vs1 + 0.5 * vmm
                if comb > best_comb:
                    best_comb, best_s1, best_mm = comb, vs1, vmm
                print(f"    [{tag}] Ep {ep:2d}/{epochs} | Val58 S1={vs1:.4f} MM={vmm:.4f} comb={comb:.4f}", flush=True)
        results[tag] = {"best_val58_s1": round(best_s1, 4), "best_val58_mm": round(best_mm, 4), "best_val58_comb": round(best_comb, 4)}

    results["delta_weak_minus_scratch"] = {
        "s1": round(results["Stage1_WeakPre"]["best_val58_s1"] - results["Scratch_ImageNet"]["best_val58_s1"], 4),
        "mm": round(results["Stage1_WeakPre"]["best_val58_mm"] - results["Scratch_ImageNet"]["best_val58_mm"], 4),
        "comb": round(results["Stage1_WeakPre"]["best_val58_comb"] - results["Scratch_ImageNet"]["best_val58_comb"], 4),
    }
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage V5-3 Stage-1 Weak Pretraining & Val-58 Gate")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2.0e-4)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    stage1_meta = run_stage1_weak_pretrain(args.epochs, args.batch_size, args.lr, device, force=args.force)
    gate_res = run_val58_scratch_vs_weak_gate(device, epochs=12)

    report = {"stage1_pretrain": stage1_meta, "val58_sanity_gate": gate_res}
    OUT_GATE_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== Stage-1 Weak Pretraining & Val-58 Gate Summary ===")
    print(json.dumps(gate_res, indent=2), flush=True)


if __name__ == "__main__":
    main()
