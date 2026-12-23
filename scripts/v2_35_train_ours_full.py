#!/usr/bin/env python3
"""Stage V2-3.5 Surgical Refinement Trainer for `Ours_Full` (3 Seeds: [42, 43, 44]).

Initializes `Ours_Full` directly from the saved `Ours_A3_seed{s}.pt` representations with
the zero-initialized Kalman-style Observation-Uncertainty Gated Hydro-Graph (`KalmanHydroGraphRefiner`):

    logits_full = logits_base + gamma * U_obs * HydroGraphRefine(feat_base, terrain_graph)

Two-phase strict OOD training schedule (train events ONLY, checkpoint selection strictly on
geographic validation events `Pakistan + Mekong`, ZERO test-set access):
  - Phase 1 (Epochs 1..6, Graph Alignment Warmup):
      Base `Ours_A3` parameters frozen; ONLY `kalman_hydro_graph` trains (LR=3e-4) under
      `L_seg(fused) + 0.85 L_seg(sar) + 0.35 L_sand + 0.12 L_hydro(coastal-masked, U_obs-gated)`.
  - Phase 2 (Epochs 7..22, Gentle Physics Co-Adaptation):
      `opt_encoder` remains frozen (preserving sharp 10 m optical features), `opt_fusion` at 5e-6,
      SAR+Terrain base at 1.5e-5, and `kalman_hydro_graph` at 1.5e-4 with cosine decay,
      privileged distillation (`lambda_distill=0.40`), and base-logit preservation anchor (`0.20`).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch
from torch.utils.data import DataLoader

WORKSPACE_ROOT = Path("/mnt/e/rse_hydro_flood_mapping")
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from scripts.models_v2 import (
    PhysicsDistillFloodLoss,
    Sen1Floods11V2Dataset,
    build_v2_model,
    load_a3_base_weights,
    masked_bce_dice_loss,
    mirror_v2_to_fastcache,
)
from scripts.v2_08_train_benchmark import (
    CKPT_DIR,
    EVAL_CACHE_DIR,
    evaluate_full_ood_test,
    evaluate_quick_val,
    seed_everything,
)


def set_phase_trainability(model: torch.nn.Module, phase: int) -> None:
    """Configure parameter trainability for Phase 1 (graph-only) vs Phase 2 (gentle co-adaptation)."""
    if phase == 1:
        for name, p in model.named_parameters():
            p.requires_grad = name.startswith("kalman_hydro_graph.")
    elif phase == 2:
        for name, p in model.named_parameters():
            if name.startswith("opt_encoder."):
                p.requires_grad = False
            else:
                p.requires_grad = True
    else:
        raise ValueError(f"Unknown phase: {phase}")


def build_phase_optimizer(model: torch.nn.Module, phase: int, graph_lr: float) -> torch.optim.Optimizer:
    if phase == 1:
        g_params = [p for n, p in model.named_parameters() if n.startswith("kalman_hydro_graph.") and p.requires_grad]
        return torch.optim.AdamW(g_params, lr=graph_lr, weight_decay=5e-4)

    g_params, opt_fuse_params, sar_params = [], [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if n.startswith("kalman_hydro_graph."):
            g_params.append(p)
        elif n.startswith("opt_fusion."):
            opt_fuse_params.append(p)
        else:
            sar_params.append(p)
    return torch.optim.AdamW(
        [
            {"params": g_params, "lr": graph_lr * 0.5},
            {"params": sar_params, "lr": 1.5e-5},
            {"params": opt_fuse_params, "lr": 5.0e-6},
        ],
        weight_decay=5e-4,
    )


def train_one_seed(
    seed: int,
    phase1_epochs: int,
    phase2_epochs: int,
    batch_size: int,
    graph_lr: float,
    lambda_hydro: float,
    device: torch.device,
) -> Dict[str, Any]:
    seed_everything(seed)
    t0 = time.time()

    a3_ckpt = CKPT_DIR / f"Ours_A3_seed{seed}.pt"
    if not a3_ckpt.exists():
        raise FileNotFoundError(f"Missing required Ours_A3 base checkpoint: {a3_ckpt}")

    ckpt_path = CKPT_DIR / f"Ours_Full_seed{seed}.pt"
    eval_path = EVAL_CACHE_DIR / f"Ours_Full_seed{seed}.json"

    ds_train = Sen1Floods11V2Dataset(
        split="train",
        augment=True,
        crop_size=384,
        full_s2_drop_prob=0.50,
        cloud_occlude_prob=0.30,
        bragg_wind_aug_prob=0.20,
    )
    ds_val = Sen1Floods11V2Dataset(split="val", augment=False, crop_size=None)
    ds_test = Sen1Floods11V2Dataset(split="test", augment=False, crop_size=None)

    train_loader = DataLoader(
        ds_train,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        drop_last=True,
        persistent_workers=True,
    )
    val_loader = DataLoader(ds_val, batch_size=4, shuffle=False, num_workers=4, pin_memory=True, persistent_workers=True)
    test_loader = DataLoader(ds_test, batch_size=4, shuffle=False, num_workers=4, pin_memory=True)

    model = build_v2_model(
        mode="OURS_FULL",
        backbone_name="convnext_tiny.fb_in22k_ft_in1k_384",
        pretrained=False,
        dec_dim=128,
        graph_layers=2,
        dropout=0.10,
    ).to(device)
    n_loaded, n_skipped = load_a3_base_weights(model, a3_ckpt)
    n_params = sum(p.numel() for p in model.parameters())
    n_graph_params = sum(p.numel() for p in model.kalman_hydro_graph.parameters())
    print(
        f"\n[V2-3.5][Ours_Full|s{seed}] Initialized from {a3_ckpt.name}: loaded={n_loaded} base tensors "
        f"(skipped={n_skipped}), total={n_params/1e6:.2f}M (kalman_graph={n_graph_params/1e6:.2f}M)"
    )

    # Verify Epoch-0 exact identity with Ours_A3 on geographic validation split
    v0_s1 = evaluate_quick_val(model, val_loader, device, force_s1_only=True)
    v0_mm = evaluate_quick_val(model, val_loader, device, force_s1_only=False)
    print(f"  [Ours_Full|s{seed}] Ep  0 (Ours_A3 exact init) | val_s1={v0_s1['iou']:.4f} val_mm={v0_mm['iou']:.4f}")

    loss_fn_p1 = PhysicsDistillFloodLoss(
        lambda_sar=0.85,
        lambda_teacher=0.0,
        lambda_distill=0.0,
        lambda_sand=0.35,
        lambda_hydro=lambda_hydro,
    )
    loss_fn_p2 = PhysicsDistillFloodLoss(
        lambda_sar=0.85,
        lambda_teacher=0.50,
        lambda_distill=0.40,
        lambda_sand=0.35,
        lambda_hydro=lambda_hydro,
    )

    total_epochs = phase1_epochs + phase2_epochs
    best_score = -1.0
    best_ep = 0
    best_val_s1 = v0_s1["iou"]
    best_val_mm = v0_mm["iou"]
    history: List[Dict[str, float]] = [
        {"epoch": 0, "phase": 0, "train_loss": 0.0, "val_s1_iou": v0_s1["iou"], "val_mm_iou": v0_mm["iou"]}
    ]

    # Save epoch-0 fallback checkpoint first (will be overwritten once ep >= 2 improves)
    tmp_ck = ckpt_path.with_suffix(".pt.tmp")
    torch.save({"model_name": "Ours_Full", "seed": seed, "epoch": 0, "model_state": model.state_dict()}, tmp_ck)
    os.replace(tmp_ck, ckpt_path)

    optimizer = None
    scheduler = None

    for ep in range(1, total_epochs + 1):
        phase = 1 if ep <= phase1_epochs else 2
        if ep == 1 or ep == phase1_epochs + 1:
            set_phase_trainability(model, phase)
            optimizer = build_phase_optimizer(model, phase, graph_lr=graph_lr)
            p_len = phase1_epochs if phase == 1 else phase2_epochs
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, p_len), eta_min=1e-6)
            print(f"  [Ours_Full|s{seed}] Entering Phase {phase} (epochs={p_len})")

        assert optimizer is not None and scheduler is not None
        loss_fn = loss_fn_p1 if phase == 1 else loss_fn_p2

        model.train()
        tot_loss = 0.0
        n_b = 0
        for batch in train_loader:
            b = {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model.forward_batch(
                    b,
                    force_s1_only=False,
                    include_teacher=(phase == 2),
                )
                losses = loss_fn(out, b)
                loss_total = losses["total"]
                # Phase 2 gentle base-representation anchor so Ours_A3 optical/SAR heads never forget
                if phase == 2:
                    l_anchor_sar = masked_bce_dice_loss(out["sar_logits_base"], b["label"])
                    l_anchor_mm = masked_bce_dice_loss(out["fused_logits_base"], b["label"])
                    loss_total = loss_total + 0.20 * (l_anchor_sar + l_anchor_mm)
            loss_total.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            optimizer.step()
            tot_loss += float(loss_total.item())
            n_b += 1
        scheduler.step()

        v_s1 = evaluate_quick_val(model, val_loader, device, force_s1_only=True)
        v_mm = evaluate_quick_val(model, val_loader, device, force_s1_only=False)
        gamma_val = float(model.kalman_hydro_graph.gamma.detach().item())

        # Strict geographic-validation selection: enforce zero multimodal val degradation
        # (val_mm >= val_mm_ep0 - 0.002) while maximizing all-weather + multimodal val IoU.
        sel_score = 0.65 * v_s1["iou"] + 0.35 * v_mm["iou"]
        mm_ok = v_mm["iou"] >= (v0_mm["iou"] - 0.0020)

        history.append(
            {
                "epoch": ep,
                "phase": phase,
                "train_loss": tot_loss / max(1, n_b),
                "val_s1_iou": v_s1["iou"],
                "val_mm_iou": v_mm["iou"],
                "sel_score": sel_score,
                "gamma": gamma_val,
            }
        )

        if ep >= 2 and mm_ok and sel_score > best_score + 1e-4:
            best_score = sel_score
            best_ep = ep
            best_val_s1 = v_s1["iou"]
            best_val_mm = v_mm["iou"]
            tmp_ck = ckpt_path.with_suffix(".pt.tmp")
            torch.save({"model_name": "Ours_Full", "seed": seed, "epoch": ep, "model_state": model.state_dict()}, tmp_ck)
            os.replace(tmp_ck, ckpt_path)

        print(
            f"  [Ours_Full|s{seed}] Ep {ep:2d}/{total_epochs} (P{phase}) | loss={tot_loss/max(1,n_b):.4f} | "
            f"val_s1={v_s1['iou']:.4f} val_mm={v_mm['iou']:.4f} gamma={gamma_val:+.3f} "
            f"(best@{best_ep}: {best_val_s1:.4f}/{best_val_mm:.4f})"
        )

    # Evaluate best validation checkpoint on all 113 held-out OOD test chips in BOTH modes
    best_sd = torch.load(ckpt_path, map_location=device, weights_only=True)["model_state"]
    model.load_state_dict(best_sd)

    test_s1 = evaluate_full_ood_test(model, test_loader, device, force_s1_only=True)
    test_mm = evaluate_full_ood_test(model, test_loader, device, force_s1_only=False)

    elapsed = round(time.time() - t0, 1)
    result = {
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "stage": "V2-3.5_Kalman_HydroGraph",
        "model_name": "Ours_Full",
        "seed": seed,
        "params": n_params,
        "epochs_run": total_epochs,
        "best_val_epoch": best_ep,
        "best_val_s1_iou": best_val_s1,
        "best_val_mm_iou": best_val_mm,
        "init_val_s1_iou": v0_s1["iou"],
        "init_val_mm_iou": v0_mm["iou"],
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
        f"[DONE][V2-3.5] Ours_Full seed={seed} ({elapsed:.0f}s, best_ep={best_ep}) | "
        f"OOD s1_only IoU={test_s1['pooled_iou']:.4f} (F1={test_s1['pooled_f1']:.4f}, ECE={test_s1['ece']:.4f}) | "
        f"s1_s2 IoU={test_mm['pooled_iou']:.4f} (F1={test_mm['pooled_f1']:.4f}, ECE={test_mm['ece']:.4f})"
    )

    del model, optimizer, train_loader, val_loader, test_loader
    torch.cuda.empty_cache()
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage V2-3.5 Kalman-Gated Ours_Full 3-seed trainer.")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--phase1-epochs", type=int, default=6)
    parser.add_argument("--phase2-epochs", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--graph-lr", type=float, default=3e-4)
    parser.add_argument("--lambda-hydro", type=float, default=0.12)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_unpacked = mirror_v2_to_fastcache()
    print(f"[V2-3.5] Device={device}, seeds={args.seeds}, fastcache newly unpacked={n_unpacked}")

    for sd in args.seeds:
        train_one_seed(
            seed=sd,
            phase1_epochs=args.phase1_epochs,
            phase2_epochs=args.phase2_epochs,
            batch_size=args.batch_size,
            graph_lr=args.graph_lr,
            lambda_hydro=args.lambda_hydro,
            device=device,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
