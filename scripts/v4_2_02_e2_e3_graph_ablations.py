#!/usr/bin/env python3
"""Stage V4-2 Steps 2 & 3: Controlled E2 (Observation-Reliability Gating) & E3 (D8 Topology & Flat-Mask Isolation).

Strictly uses `/home/hong1233718/miniconda3/envs/rse_flood/bin/python` and `/tmp/rse_flood_fastcache`.

Controlled End-to-End Experimental Protocol (3 seeds: [42, 43, 44], exact `v2_08_train_benchmark.py` parity):
  - Identical backbone initialization: Stage-A WeaklyLabeled `stageA_weak_pretrained_convnext.pt`
    (identical to `G0_NoGraph` = `Ours_A3` and `Ours_Full_Published`)
  - Identical single-zero projection init: `out_conv = 0`, `gamma_0 = 0.50`
  - Identical parameter count across ALL 7 graph variants (`G1..G4, T1..T3`: 38,147,614 total / 476,705 graph)
  - Identical loss weights (`lambda_sar=0.85, lambda_teacher=0.50, lambda_distill=0.40, lambda_sand=0.35, lambda_hydro=0.10`)
  - Identical end-to-end training schedule: 25 epochs, 5-ep linear warmup + cosine annealing, `lr=2e-4`,
    `sel_start_ep=8`, checkpoint selected strictly on geographic Validation (`Pakistan + Mekong`,
    `0.5 * val_s1 + 0.5 * val_mm`), ZERO OOD test access!
  - Validation-only scalar temperature calibration (`T_s1`, `T_mm`) before OOD evaluation.

Variants:
  E2 (Core H1):
    - `G0_NoGraph`: saved `Ours_A3_seed{s}.pt` (base pre-graph model trained under exact same Stage-A protocol)
    - `G1_Unconditional_U1`: `U_obs ≡ 1.0` everywhere in both `s1_only` and `s1_s2`
    - `G2_VisibilityOnly`: `U_obs = 1 - v_opt`
    - `G3_VarianceOnly`: `U_obs = 4 * p_base * (1 - p_base)`
    - `G4_Full_Reliability`: exact reconciled `(1 - v_opt) * U_no_opt + v_opt * U_clear_opt`
    - `Ours_Full_Published`: saved Stage V2-3.5 checkpoint (`G4 + OptAlign`) evaluated on identical dual/boundary protocol
  E3 (Topology & Flat-Mask Isolation):
    - `T1_Isotropic_Graph`: equal-parameter uniform 8-neighbor isotropic graph (`G4` reliability gate)
    - `T2_Permuted_D8`: falsification control with deterministic random cyclic-rotated D8 pointers (`G4` gate)
    - `T3_NoFlatMask`: exact `G4` WITHOUT coastal/flat (`elev < 5 m` or `slope < 0.2 deg`) D8/U_obs/L_hydro masking

Outputs:
  - `outputs/tables/v4_2_e2_e3_per_seed_summary.csv`
  - `outputs/tables/v4_2_e2_e3_per_event.csv`
  - `outputs/tables/v4_2_e2_e3_per_chip.csv`
  - `outputs/tables/v4_2_e2_boundaries.csv`
  - `outputs/tables/v4_2_e2_uobs_risk_coverage.csv`
  - `outputs/tables/v4_2_e2_uobs_correlations.csv`
  - `outputs/tables/v4_2_e3_flat_mask_isolation.csv`
"""

from __future__ import annotations

import argparse
import gc
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

WORKSPACE_ROOT = Path("/mnt/e/rse_hydro_flood_mapping")
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from scripts.models_v2 import (
    COV_V2_IDX,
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
    CKPT_V2_DIR,
    CKPT_V4_2_DIR,
    SEEDS,
    TABLES_DIR,
    ControlledPhysicsDistillFloodLoss,
    build_controlled_graph_model,
    ensure_ood_jrc_occ,
    evaluate_dual_ood,
    fit_validation_temperature,
    is_valid_checkpoint,
)

TRAINABLE_VARIANTS = [
    "G1_Unconditional_U1",
    "G2_VisibilityOnly",
    "G3_VarianceOnly",
    "G4_Full_Reliability",
    "T1_Isotropic_Graph",
    "T2_Permuted_D8",
    "T3_NoFlatMask",
]


def train_one_graph_variant(
    variant: str,
    seed: int,
    epochs: int,
    warmup_epochs: int,
    sel_start_ep: int,
    batch_size: int,
    grad_accum: int,
    base_lr: float,
    lambda_hydro: float,
    device: torch.device,
    force: bool = False,
) -> Path:
    CKPT_V4_2_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = CKPT_V4_2_DIR / f"{variant}_seed{seed}.pt"
    if (not force) and is_valid_checkpoint(ckpt_path, ("model_state", "T_s1", "T_mm")):
        print(f"[SKIP-TRAIN] {variant} seed={seed} -> {ckpt_path.name} (verified intact)", flush=True)
        return ckpt_path

    seed_everything(seed)
    t0 = time.time()

    ds_train = Sen1Floods11V2Dataset(
        split="train",
        augment=True,
        crop_size=384,
        full_s2_drop_prob=0.50,
        cloud_occlude_prob=0.30,
        bragg_wind_aug_prob=0.15,
    )
    ds_val = Sen1Floods11V2Dataset(split="val", augment=False, crop_size=None)
    train_loader = DataLoader(
        ds_train, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True, drop_last=True, persistent_workers=False
    )
    val_loader = DataLoader(ds_val, batch_size=4, shuffle=False, num_workers=2, pin_memory=True, persistent_workers=False)

    # Identical ImageNet + Stage-A WeaklyLabeled backbone initialization + single-zero graph head init
    model = build_controlled_graph_model(variant=variant, a3_ckpt=None)
    # Load ImageNet pretrained weights first (matching build_v2_model pretrained=True), then Stage-A
    m_pre = build_v2_model(
        mode="OURS_FULL",
        backbone_name="convnext_tiny.fb_in22k_ft_in1k_384",
        pretrained=True,
        dec_dim=128,
        graph_layers=2,
        dropout=0.10,
    )
    own_sd = model.state_dict()
    for k, v in m_pre.state_dict().items():
        if k in own_sd and own_sd[k].shape == v.shape and not k.startswith("kalman_hydro_graph."):
            own_sd[k].copy_(v)
    model.load_state_dict(own_sd)
    del m_pre
    if STAGE_A_CKPT.exists():
        n_l, n_a = load_stageA_pretrained_weights(model, STAGE_A_CKPT)
    else:
        raise FileNotFoundError(f"Missing Stage-A checkpoint: {STAGE_A_CKPT}")
    model = model.to(device)

    n_total = sum(p.numel() for p in model.parameters())
    n_graph = sum(p.numel() for p in model.kalman_hydro_graph.parameters())
    assert abs(float(model.kalman_hydro_graph.gamma.item()) - 0.50) < 1e-6
    assert float(model.kalman_hydro_graph.out_conv.weight.abs().max().item()) == 0.0
    assert float(model.kalman_hydro_graph.out_conv.bias.abs().max().item()) == 0.0

    disable_flat = variant == "T3_NoFlatMask"
    loss_fn = ControlledPhysicsDistillFloodLoss(
        disable_flat_mask=disable_flat,
        lambda_sar=0.85,
        lambda_teacher=0.50,
        lambda_distill=0.40,
        lambda_sand=0.35,
        lambda_hydro=lambda_hydro,
    )
    optimizer = build_optimizer("Ours_Full", model, base_lr=base_lr)

    def lr_lambda(ep_idx: int) -> float:
        if ep_idx < warmup_epochs:
            return float(ep_idx + 1) / float(max(1, warmup_epochs))
        progress = float(ep_idx - warmup_epochs) / float(max(1, epochs - warmup_epochs))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_score = -1.0
    best_ep = 0
    best_s1 = 0.0
    best_mm = 0.0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    print(
        f"\n[E2/E3][{variant}|s{seed}] End-to-End Stage-A init (loaded={n_l}, adapt={n_a}) | "
        f"params={n_total/1e6:.2f}M (graph={n_graph/1e6:.3f}M) | epochs={epochs}",
        flush=True,
    )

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
                loss_t = loss_raw / float(grad_accum)
            loss_t.backward()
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
        sel = 0.5 * v_s1 + 0.5 * v_mm

        if ep >= sel_start_ep and sel > best_score + 1e-4:
            best_score = sel
            best_ep = ep
            best_s1 = v_s1
            best_mm = v_mm
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if ep in (1, 5, 10, 15, 20, epochs) or ep == best_ep:
            g_val = float(model.kalman_hydro_graph.gamma.detach().item())
            wn = float(model.kalman_hydro_graph.out_conv.weight.detach().norm().item())
            print(
                f"  [{variant}|s{seed}] Ep {ep:2d}/{epochs} ({time.time()-t0:.0f}s) | loss={tot_l/max(1,n_b):.4f} | "
                f"val_s1={v_s1:.4f} val_mm={v_mm:.4f} gamma={g_val:.3f} ||W||={wn:.3f} "
                f"(best@{best_ep}: {best_s1:.4f}/{best_mm:.4f})",
                flush=True,
            )

    model.load_state_dict(best_state)
    cal_s1 = fit_validation_temperature(model, val_loader, device, force_s1_only=True)
    cal_mm = fit_validation_temperature(model, val_loader, device, force_s1_only=False)
    w_out_norm = float(model.kalman_hydro_graph.out_conv.weight.detach().norm().item())

    tmp_ck = ckpt_path.with_suffix(".pt.tmp")
    torch.save(
        {
            "variant": variant,
            "seed": seed,
            "n_params_total": int(n_total),
            "n_params_graph": int(n_graph),
            "best_val_epoch": int(best_ep),
            "best_val_s1_iou": float(best_s1),
            "best_val_mm_iou": float(best_mm),
            "gamma_converged": float(model.kalman_hydro_graph.gamma.detach().item()),
            "w_out_norm": w_out_norm,
            "T_s1": float(cal_s1["temperature"]),
            "T_mm": float(cal_mm["temperature"]),
            "train_elapsed_s": round(time.time() - t0, 1),
            "model_state": model.state_dict(),
        },
        tmp_ck,
    )
    os.replace(tmp_ck, ckpt_path)
    print(
        f"[DONE][{variant}|s{seed}] saved {ckpt_path.name} in {time.time()-t0:.0f}s "
        f"(best_ep={best_ep}, gamma={float(model.kalman_hydro_graph.gamma.item()):.3f}, ||W_out||={w_out_norm:.4f}, "
        f"T_s1={cal_s1['temperature']:.3f}, T_mm={cal_mm['temperature']:.3f})",
        flush=True,
    )

    del model, optimizer, train_loader, val_loader
    torch.cuda.empty_cache()
    gc.collect()
    return ckpt_path


@torch.no_grad()
def evaluate_flat_mask_pixel_isolation(
    model: torch.nn.Module,
    test_loader: DataLoader,
    ood_occ: Dict[str, np.ndarray],
    device: torch.device,
    force_s1_only: bool,
    temperature: float,
) -> Dict[str, Dict[str, float]]:
    """Evaluate exact pixel-level & chip-level Coastal (elev<5m) vs Inland Low-Grad (elev>=5m & slope<0.2)
    vs Inland Sloped (elev>=5m & slope>=0.2) metrics for E3 single-factor flat-mask isolation."""
    model.eval()
    strata = ("coastal_elev_lt5m", "inland_flat_slope_lt02", "inland_sloped", "coastal_chips", "inland_flat_chips")
    acc = {s: {t: [0, 0, 0, 0] for t in ("total_water", "temp_flood")} for s in strata}

    for batch in test_loader:
        b = {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
        if not force_s1_only:
            b = apply_cloud_filter(b)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model.forward_batch(b, force_s1_only=force_s1_only, include_teacher=False)
        probs = torch.sigmoid(out["logits"].float() / float(temperature)).squeeze(1).cpu().numpy()
        lbl_np = b["label"].cpu().numpy()
        cov_np = b["covariates_v2"].cpu().numpy()

        for i in range(probs.shape[0]):
            cid = str(batch["chip_id"][i])
            pred = probs[i] >= 0.50
            lbl = lbl_np[i]
            valid = lbl >= 0
            y = lbl == 1
            valid_tmp = valid & (ood_occ[cid] < 80)

            elev = cov_np[i, COV_V2_IDX["elevation_m"]]
            slope = cov_np[i, COV_V2_IDX["slope_deg"]]

            m_coast = elev < 5.0
            m_inland_flat = (elev >= 5.0) & (slope < 0.20)
            m_inland_slope = (elev >= 5.0) & (slope >= 0.20)

            is_coast_chip = bool((elev[valid] < 5.0).mean() >= 0.25) if valid.any() else False
            is_inland_flat_chip = bool((not is_coast_chip) and ((slope[valid] < 0.20).mean() >= 0.25)) if valid.any() else False

            masks = {
                "coastal_elev_lt5m": m_coast,
                "inland_flat_slope_lt02": m_inland_flat,
                "inland_sloped": m_inland_slope,
                "coastal_chips": np.ones_like(valid, dtype=bool) if is_coast_chip else np.zeros_like(valid, dtype=bool),
                "inland_flat_chips": np.ones_like(valid, dtype=bool) if is_inland_flat_chip else np.zeros_like(valid, dtype=bool),
            }
            for sname, sm in masks.items():
                if not sm.any():
                    continue
                for tname, vm in (("total_water", valid), ("temp_flood", valid_tmp)):
                    m = vm & sm
                    if not m.any():
                        continue
                    p_m = pred[m]
                    y_m = y[m]
                    acc[sname][tname][0] += int((p_m & y_m).sum())
                    acc[sname][tname][1] += int((p_m & (~y_m)).sum())
                    acc[sname][tname][2] += int(((~p_m) & y_m).sum())
                    acc[sname][tname][3] += int(((~p_m) & (~y_m)).sum())

    res: Dict[str, Dict[str, float]] = {}
    for sname in strata:
        res[sname] = {}
        for tname in ("total_water", "temp_flood"):
            tp, fp, fn, tn = acc[sname][tname]
            res[sname][f"{tname}_iou"] = tp / max(1, tp + fp + fn)
            res[sname][f"{tname}_f1"] = 2 * tp / max(1, 2 * tp + fp + fn)
            res[sname][f"{tname}_prec"] = tp / max(1, tp + fp)
            res[sname][f"{tname}_rec"] = tp / max(1, tp + fn)
            res[sname][f"{tname}_pos_px"] = int(tp + fn)
    return res


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage V4-2 E2 & E3 controlled end-to-end graph ablations.")
    parser.add_argument("--variants", nargs="+", default=TRAINABLE_VARIANTS)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--sel-start-ep", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lambda-hydro", type=float, default=0.10)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()

    t_all = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mirror_v2_to_fastcache()
    ood_occ = ensure_ood_jrc_occ()

    param_counts = {}
    for v in TRAINABLE_VARIANTS:
        m_tmp = build_controlled_graph_model(v, a3_ckpt=None)
        param_counts[v] = (
            sum(p.numel() for p in m_tmp.parameters()),
            sum(p.numel() for p in m_tmp.kalman_hydro_graph.parameters()),
        )
        del m_tmp
    assert len(set(param_counts.values())) == 1, f"Parameter mismatch across E2/E3 variants: {param_counts}"
    print(f"[PARITY] Verified IDENTICAL parameter counts across all 7 E2/E3 variants: {next(iter(param_counts.values()))}", flush=True)

    if not args.eval_only:
        for v in args.variants:
            for sd in args.seeds:
                train_one_graph_variant(
                    variant=v,
                    seed=sd,
                    epochs=args.epochs,
                    warmup_epochs=args.warmup_epochs,
                    sel_start_ep=args.sel_start_ep,
                    batch_size=args.batch_size,
                    grad_accum=args.grad_accum,
                    base_lr=args.lr,
                    lambda_hydro=args.lambda_hydro,
                    device=device,
                    force=args.force,
                )

    ds_val = Sen1Floods11V2Dataset(split="val", augment=False, crop_size=None)
    ds_test = Sen1Floods11V2Dataset(split="test", augment=False, crop_size=None)
    val_loader = DataLoader(ds_val, batch_size=4, shuffle=False, num_workers=2, pin_memory=True)
    test_loader = DataLoader(ds_test, batch_size=4, shuffle=False, num_workers=2, pin_memory=True)

    eval_variants = ["G0_NoGraph"] + list(args.variants) + ["Ours_Full_Published"]

    summary_rows: List[Dict[str, Any]] = []
    event_rows: List[Dict[str, Any]] = []
    chip_rows: List[Dict[str, Any]] = []
    boundary_rows: List[Dict[str, Any]] = []
    rc_rows: List[Dict[str, Any]] = []
    corr_rows: List[Dict[str, Any]] = []
    flat_rows: List[Dict[str, Any]] = []

    for v in eval_variants:
        for sd in args.seeds:
            if v == "G0_NoGraph":
                ckpt = CKPT_V2_DIR / f"Ours_A3_seed{sd}.pt"
                model = build_v2_model(mode="OURS_A3", pretrained=False, dec_dim=128, graph_layers=2, dropout=0.10).to(device)
                ck = torch.load(ckpt, map_location=device, weights_only=True)
                model.load_state_dict(ck["model_state"])
                cal_s1 = fit_validation_temperature(model, val_loader, device, force_s1_only=True)
                cal_mm = fit_validation_temperature(model, val_loader, device, force_s1_only=False)
                temps = {"s1_only": cal_s1["temperature"], "s1_s2_cloud_filtered": cal_mm["temperature"]}
                gamma_val = 0.0
                w_out_norm = 0.0
                n_params_total = sum(p.numel() for p in model.parameters())
                n_params_graph = 0
            elif v == "Ours_Full_Published":
                ckpt = CKPT_V2_DIR / f"Ours_Full_seed{sd}.pt"
                model = build_v2_model(mode="OURS_FULL", pretrained=False, dec_dim=128, graph_layers=2, dropout=0.10).to(device)
                ck = torch.load(ckpt, map_location=device, weights_only=True)
                model.load_state_dict(ck["model_state"])
                cal_s1 = fit_validation_temperature(model, val_loader, device, force_s1_only=True)
                cal_mm = fit_validation_temperature(model, val_loader, device, force_s1_only=False)
                temps = {"s1_only": cal_s1["temperature"], "s1_s2_cloud_filtered": cal_mm["temperature"]}
                gamma_val = float(model.kalman_hydro_graph.gamma.item())
                w_out_norm = float(model.kalman_hydro_graph.out_conv.weight.norm().item())
                n_params_total = sum(p.numel() for p in model.parameters())
                n_params_graph = sum(p.numel() for p in model.kalman_hydro_graph.parameters())
            else:
                ckpt = CKPT_V4_2_DIR / f"{v}_seed{sd}.pt"
                if not ckpt.exists():
                    continue
                model = build_controlled_graph_model(v, a3_ckpt=None).to(device)
                ck = torch.load(ckpt, map_location=device, weights_only=True)
                model.load_state_dict(ck["model_state"])
                temps = {"s1_only": float(ck["T_s1"]), "s1_s2_cloud_filtered": float(ck["T_mm"])}
                gamma_val = float(ck["gamma_converged"])
                w_out_norm = float(ck.get("w_out_norm", model.kalman_hydro_graph.out_conv.weight.norm().item()))
                n_params_total = int(ck["n_params_total"])
                n_params_graph = int(ck["n_params_graph"])

            model.eval()
            do_boundaries = v in ("G0_NoGraph", "G1_Unconditional_U1", "G2_VisibilityOnly", "G3_VarianceOnly", "G4_Full_Reliability", "Ours_Full_Published")
            do_uobs = v in ("G1_Unconditional_U1", "G2_VisibilityOnly", "G3_VarianceOnly", "G4_Full_Reliability", "Ours_Full_Published")
            do_flat = v in ("G0_NoGraph", "G4_Full_Reliability", "T1_Isotropic_Graph", "T2_Permuted_D8", "T3_NoFlatMask", "Ours_Full_Published")

            for mode in ("s1_only", "s1_s2_cloud_filtered"):
                f_s1 = mode == "s1_only"
                ev_res = evaluate_dual_ood(
                    model=model,
                    test_loader=test_loader,
                    ood_occ=ood_occ,
                    device=device,
                    force_s1_only=f_s1,
                    temperature=temps[mode],
                    compute_boundaries=do_boundaries,
                    compute_uobs_stats=do_uobs,
                )
                summary_rows.append(
                    {
                        "variant": v,
                        "mode": mode,
                        "seed": sd,
                        "n_params_total": n_params_total,
                        "n_params_graph": n_params_graph,
                        "gamma_converged": gamma_val,
                        "w_out_norm": w_out_norm,
                        **ev_res["summary"],
                    }
                )
                for er in ev_res["per_event"]:
                    event_rows.append({"variant": v, "mode": mode, "seed": sd, **er})
                for cr in ev_res["per_chip"]:
                    chip_rows.append({"variant": v, "mode": mode, "seed": sd, **cr})

                if do_boundaries and "boundaries" in ev_res:
                    for task_name, reg_dict in ev_res["boundaries"].items():
                        for rg, tol_dict in reg_dict.items():
                            for tol_px, bmet in tol_dict.items():
                                boundary_rows.append(
                                    {
                                        "variant": v,
                                        "mode": mode,
                                        "seed": sd,
                                        "task": task_name,
                                        "regime": rg,
                                        "tol_px": tol_px,
                                        "tol_m": tol_px * 10,
                                        **bmet,
                                    }
                                )

                if do_uobs and "u_obs_diagnostics" in ev_res:
                    ud = ev_res["u_obs_diagnostics"]
                    corr_rows.append(
                        {
                            "variant": v,
                            "mode": mode,
                            "seed": sd,
                            **{k: val for k, val in ud.items() if k != "rc_curve"},
                        }
                    )
                    for pt in ud["rc_curve"]:
                        rc_rows.append({"variant": v, "mode": mode, "seed": sd, **pt})

                if do_flat:
                    f_res = evaluate_flat_mask_pixel_isolation(
                        model, test_loader, ood_occ, device, force_s1_only=f_s1, temperature=temps[mode]
                    )
                    for sname, smet in f_res.items():
                        flat_rows.append({"variant": v, "mode": mode, "seed": sd, "terrain_stratum": sname, **smet})

            print(
                f"[EVAL] {v:22s} s{sd} | gamma={gamma_val:.3f} ||W||={w_out_norm:.3f} | "
                f"s1_only TempIoU={summary_rows[-2]['pooled_temp_iou']:.4f} (EvMac={summary_rows[-2]['event_macro_temp_iou']:.4f}) | "
                f"s1_s2 TempIoU={summary_rows[-1]['pooled_temp_iou']:.4f} (EvMac={summary_rows[-1]['event_macro_temp_iou']:.4f})",
                flush=True,
            )
            del model
            torch.cuda.empty_cache()

    pd.DataFrame(summary_rows).to_csv(TABLES_DIR / "v4_2_e2_e3_per_seed_summary.csv", index=False)
    pd.DataFrame(event_rows).to_csv(TABLES_DIR / "v4_2_e2_e3_per_event.csv", index=False)
    pd.DataFrame(chip_rows).to_csv(TABLES_DIR / "v4_2_e2_e3_per_chip.csv", index=False)
    pd.DataFrame(boundary_rows).to_csv(TABLES_DIR / "v4_2_e2_boundaries.csv", index=False)
    pd.DataFrame(rc_rows).to_csv(TABLES_DIR / "v4_2_e2_uobs_risk_coverage.csv", index=False)
    pd.DataFrame(corr_rows).to_csv(TABLES_DIR / "v4_2_e2_uobs_correlations.csv", index=False)
    pd.DataFrame(flat_rows).to_csv(TABLES_DIR / "v4_2_e3_flat_mask_isolation.csv", index=False)

    df_s = pd.DataFrame(summary_rows)
    agg = df_s.groupby(["mode", "variant"], as_index=False).agg(
        pooled_temp_iou=("pooled_temp_iou", "mean"),
        pooled_temp_sd=("pooled_temp_iou", "std"),
        evmac_temp_iou=("event_macro_temp_iou", "mean"),
        pooled_total_iou=("pooled_total_iou", "mean"),
        evmac_total_iou=("event_macro_total_iou", "mean"),
        w_out_norm=("w_out_norm", "mean"),
        ece_total=("ece_total", "mean"),
        brier_total=("brier_total", "mean"),
    )
    print(f"\n=== E2 & E3 Controlled Summary (3-Seed Mean, total elapsed={time.time()-t_all:.0f}s) ===")
    print(agg.round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
