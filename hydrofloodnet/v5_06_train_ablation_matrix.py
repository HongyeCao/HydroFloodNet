#!/usr/bin/env python3
"""Stage V5-3 Step 3: Controlled 3-Seed (42, 43, 44) V5 Ablation Ladder & Fair-Input Baselines.

Strictly uses `python`.
Trains ALL 9 configurations x 3 seeds = 27 checkpoints on `HL_Train_275` at native 512x512
under identical optimizer (AdamW), cosine LR schedule, effective batch size (12), BF16 AMP,
and strict `HL_Val_58`-only best-checkpoint selection + L-BFGS scalar temperature scaling `(T_SAR, T_MM)`.

ZERO access to OOD-113, External E7, W2W E8, Dry_Control_16, or quarantined E9!

Configurations (27 checkpoints in `outputs/checkpoints_v5/`):
  1. M0_Causal90d_LeanBase      (90-day causal 10-ch, 19.8M lean base, no DAG/FFT/async)
  2. M1_Harmonic10ch_Base       (3-yr Ridge-Harmonic 10-ch + VV S_arid_playa)
  3. M2_Harmonic_EdgeDAG        (M1 + 0%-cycle Edge-Adherent DAG Supernode Graph, U_obs-gated)
  4. M2b_PureDEM_Supernode      (M1 + 0%-cycle Pure-DEM Supernode control — isolates 10 m edge adherence)
  5. M3_Harmonic_EdgeDAG_FFT    (M2 + 2D-rFFT Cross-Level Frequency Boundary Decoder)
  6. M4_HydroFloodNet_V5        (M3 + Conflict-Selective Async Gate g_async + Recession-Lag Aug)
  7. M4_Scratch                 (M4 initialized from ImageNet-only, no Stage-1 weak pretraining)
  8. SegFormer_B2_V5_10ch       (Fair-input MiT-B2 SegFormer on exact V5 10-ch Harmonic + 16-ch S2)
  9. ConvNeXt_UPerNet_V5_10ch   (Fair-input ConvNeXt-Tiny UPerNet on exact V5 10-ch Harmonic + 16-ch S2)
"""

from __future__ import annotations

import argparse
import datetime as dt
import gc
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from scripts.v5.models_v5 import (
    Sen1Floods11V5Dataset,
    V5_MODEL_SPECS,
    V5PhysicsDistillLoss,
    build_v5_model,
    unpack_v5_handlabeled_fastcache,
)
from scripts.v5.v5_05_pretrain_weak import eval_val58_temp_iou, seed_everything

CKPT_V5_DIR = WORKSPACE_ROOT / "outputs" / "checkpoints_v5"
TABLES_DIR = WORKSPACE_ROOT / "outputs" / "tables"
WEAK_CKPT = CKPT_V5_DIR / "stage1_weak_pretrained_v5.pt"
OUT_TRAIN_LOG = TABLES_DIR / "v5_06_training_val58_summary.csv"

DEFAULT_MODELS: List[str] = [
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
SEEDS: List[int] = [42, 43, 44]


def _move_batch(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    return {k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}


@torch.no_grad()
def _collect_val58_logits_and_targets(
    model: torch.nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    force_s1_only: bool,
    max_samples: int = 400000,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Collect valid Temporary-Flood-Only pixel logits & labels strictly from HL_Val_58."""
    model.eval()
    logits_list, targets_list = [], []
    for batch in val_loader:
        b = _move_batch(batch, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model.forward_batch(b, force_s1_only=force_s1_only, include_teacher=False)
        lg = out["logits"].float().squeeze(1)
        y = b["label"]
        jrc = b["jrc_perm_water"] > 0
        valid = (y >= 0) & (~jrc)
        if valid.any():
            logits_list.append(lg[valid].cpu())
            targets_list.append((y[valid] == 1).float().cpu())

    all_l = torch.cat(logits_list, dim=0)
    all_y = torch.cat(targets_list, dim=0)
    if all_l.numel() > max_samples:
        step = max(1, all_l.numel() // max_samples)
        all_l = all_l[::step]
        all_y = all_y[::step]
    return all_l, all_y


def fit_scalar_temperature_val58(
    model: torch.nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    force_s1_only: bool,
) -> float:
    """Fit scalar temperature T in [0.25, 4.0] via L-BFGS minimizing NLL strictly on HL_Val_58."""
    logits, targets = _collect_val58_logits_and_targets(model, val_loader, device, force_s1_only=force_s1_only)
    logits = logits.to(device)
    targets = targets.to(device)

    log_t = torch.nn.Parameter(torch.zeros(1, device=device))
    opt = torch.optim.LBFGS([log_t], lr=0.25, max_iter=50, line_search_fn="strong_wolfe")

    def _closure():
        opt.zero_grad()
        t = torch.exp(log_t).clamp(0.25, 4.0)
        loss = F.binary_cross_entropy_with_logits(logits / t, targets)
        loss.backward()
        return loss

    opt.step(_closure)
    t_final = float(torch.exp(log_t).clamp(0.25, 4.0).item())
    return round(t_final, 5)


def train_one_config_seed(
    model_name: str,
    seed: int,
    epochs: int,
    batch_size: int,
    grad_accum: int,
    lr: float,
    device: torch.device,
    use_weak_override: bool,
    force: bool = False,
) -> Dict[str, Any]:
    CKPT_V5_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = CKPT_V5_DIR / f"{model_name}_seed{seed}.pt"

    if ckpt_path.exists() and ckpt_path.stat().st_size > 0 and not force:
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if ck.get("calibrated", False):
            m = ck["meta"]
            print(
                f"  [SKIP] {model_name:26s} s{seed} | cached Val58 S1={m['best_val58_s1_temp_iou']:.4f} "
                f"MM={m['best_val58_mm_temp_iou']:.4f} T=({m['T_s1']:.3f},{m['T_mm']:.3f})",
                flush=True,
            )
            return m

    spec = V5_MODEL_SPECS[model_name]
    is_smp = (spec["family"] == "smp_fair")
    sar_mode = spec["sar_mode"]
    rec_lag_p = float(spec.get("recession_lag_prob", 0.0))
    use_weak = bool(spec.get("use_weak_pretrain", False)) and use_weak_override and WEAK_CKPT.exists()

    seed_everything(seed)
    t0 = time.perf_counter()

    ds_train = Sen1Floods11V5Dataset(
        split="train",
        sar_mode=sar_mode,
        augment=True,
        full_s2_drop_prob=0.50,
        cloud_occlude_prob=0.30,
        recession_lag_prob=rec_lag_p,
        seed=seed,
    )
    ds_val = Sen1Floods11V5Dataset(split="val", sar_mode=sar_mode, augment=False)

    tr_loader = DataLoader(
        ds_train,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        drop_last=True,
        persistent_workers=True,
    )
    va_loader = DataLoader(ds_val, batch_size=6, shuffle=False, num_workers=4, pin_memory=True, persistent_workers=True)

    model = build_v5_model(model_name, pretrained=True).to(device)
    loaded_weak = 0
    if use_weak and not is_smp:
        loaded_weak, _ = model.load_weak_pretrained_encoders(str(WEAK_CKPT))

    # Identical AdamW optimizer + cosine schedule; 2x LR on newly zero-initialized DAG/FFT/async modules
    new_head_params, base_params = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if n.startswith(("hydro_dag.", "fft_boundary.", "opt_fusion.async_conflict_mlp.")):
            new_head_params.append(p)
        else:
            base_params.append(p)

    param_groups = [{"params": base_params, "lr": lr}]
    if new_head_params:
        param_groups.append({"params": new_head_params, "lr": lr * 2.0})
    opt = torch.optim.AdamW(param_groups, weight_decay=1e-3)

    steps_per_ep = max(1, len(tr_loader) // grad_accum)
    total_steps = epochs * steps_per_ep
    warmup_steps = max(10, 2 * steps_per_ep)

    def _lr_lam(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / max(float(total_steps - warmup_steps), 1.0)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lam)

    loss_fn = V5PhysicsDistillLoss(
        lambda_sar=0.85,
        lambda_teacher=0.35,
        lambda_distill=0.30,
        lambda_arid=float(spec.get("lambda_arid", 0.0)),
        lambda_mono=float(spec.get("lambda_mono", 0.0)),
    )

    best_comb = -1.0
    best_s1 = 0.0
    best_mm = 0.0
    best_ep = 0
    best_state = None

    print(
        f"\n[V5-TRAIN] {model_name:26s} | seed={seed} | sar={sar_mode} | weak_loaded={loaded_weak} | "
        f"rec_lag={rec_lag_p:.2f} | ep={epochs} | eff_bs={batch_size*grad_accum}",
        flush=True,
    )

    for ep in range(1, epochs + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        ep_loss = 0.0
        n_steps = 0

        for it, batch in enumerate(tr_loader, 1):
            b = _move_batch(batch, device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model.forward_batch(b, force_s1_only=False, include_teacher=(not is_smp))
                loss = loss_fn(out, b, is_smp_baseline=is_smp) / float(grad_accum)
            loss.backward()
            ep_loss += float(loss.item()) * float(grad_accum)
            n_steps += 1

            if it % grad_accum == 0 or it == len(tr_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)

        if ep % 2 == 0 or ep == epochs:
            vs1 = eval_val58_temp_iou(model, va_loader, device, force_s1_only=True)["temp_iou"]
            vmm = eval_val58_temp_iou(model, va_loader, device, force_s1_only=False)["temp_iou"]
            comb = 0.5 * vs1 + 0.5 * vmm
            improved = comb > best_comb
            if improved:
                best_comb, best_s1, best_mm, best_ep = comb, vs1, vmm, ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if ep in (6, 12, 18, 24, epochs) or improved:
                print(
                    f"  [{model_name}|s{seed}] Ep {ep:2d}/{epochs} | loss={ep_loss/max(n_steps,1):.4f} | "
                    f"Val58 S1={vs1:.4f} MM={vmm:.4f} comb={comb:.4f}{'*' if improved else ''}",
                    flush=True,
                )

    assert best_state is not None
    model.load_state_dict(best_state)

    # Strict HL_Val_58-only L-BFGS scalar temperature scaling
    t_s1 = fit_scalar_temperature_val58(model, va_loader, device, force_s1_only=True)
    t_mm = fit_scalar_temperature_val58(model, va_loader, device, force_s1_only=False)
    elapsed_s = round(time.perf_counter() - t0, 1)

    n_params_total = sum(p.numel() for p in model.parameters())
    n_params_inf = sum(
        p.numel() for n, p in model.named_parameters() if not n.startswith(("teacher_head.", "sar_distill_proj."))
    )

    meta = {
        "model_name": model_name,
        "seed": seed,
        "sar_mode": sar_mode,
        "use_weak_pretrain": use_weak,
        "n_params_total": n_params_total,
        "n_params_inference": n_params_inf,
        "best_epoch": best_ep,
        "best_val58_s1_temp_iou": round(best_s1, 5),
        "best_val58_mm_temp_iou": round(best_mm, 5),
        "best_val58_comb_iou": round(best_comb, 5),
        "T_s1": t_s1,
        "T_mm": t_mm,
        "elapsed_s": elapsed_s,
        "saved_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    tmp = ckpt_path.with_suffix(".pt.tmp")
    torch.save({"model_state": best_state, "meta": meta, "calibrated": True}, tmp)
    os.replace(tmp, ckpt_path)
    print(
        f"  [SAVED] {ckpt_path.name} | best_ep={best_ep} | Val58 S1={best_s1:.4f} MM={best_mm:.4f} | "
        f"T=({t_s1:.3f}, {t_mm:.3f}) | {elapsed_s}s",
        flush=True,
    )

    del model, opt, sched, tr_loader, va_loader
    gc.collect()
    torch.cuda.empty_cache()
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage V5-3 Train 3-Seed Ablation Matrix & Fair-Input Baselines")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--epochs", type=int, default=26)
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1.6e-4)
    parser.add_argument("--no-weak", action="store_true", help="Disable Stage-1 weak init globally if Val-58 gate failed")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    unpack_v5_handlabeled_fastcache(workers=8)

    rows: List[Dict[str, Any]] = []
    for mname in args.models:
        for s in args.seeds:
            meta = train_one_config_seed(
                model_name=mname,
                seed=s,
                epochs=args.epochs,
                batch_size=args.batch_size,
                grad_accum=args.grad_accum,
                lr=args.lr,
                device=device,
                use_weak_override=(not args.no_weak),
                force=args.force,
            )
            rows.append(meta)
            # Incrementally save training ledger after every run for resume visibility
            pd.DataFrame(rows).to_csv(OUT_TRAIN_LOG, index=False)

    print("\n=== Stage V5-3 Training & Val-58 Calibration Summary ===")
    df = pd.DataFrame(rows)
    agg = df.groupby("model_name", sort=False)[["best_val58_s1_temp_iou", "best_val58_mm_temp_iou", "best_val58_comb_iou"]].agg(["mean", "std"])
    print(agg.to_string(), flush=True)


if __name__ == "__main__":
    main()
