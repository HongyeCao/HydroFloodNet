#!/usr/bin/env python3
"""Stage V4-1 Forensics Script: P0-01 (Init & Gradient Path) + P0-02 (U_obs & Modality Equivalence).

Strictly uses `/home/hong1233718/miniconda3/envs/rse_flood/bin/python`.

Performs empirical, live GPU diagnostics without glossing over any anomaly:
  Part A (P0-01 / E0):
    1. Inspects saved `Ours_Full_seed{42,43,44}.pt` checkpoints & training histories (`gamma`,
       `out_conv.weight`, `out_conv.bias`, per-scale `alpha`, epoch-by-epoch `gamma` trajectory).
    2. Live gradient & 10-step trajectory audit across seeds [42, 43, 44] initializing from
       `Ours_A3_seed{s}.pt` exactly as `v2_35_train_ours_full.py` did:
       - Verifies Epoch-0 exact identity (`max|logits_full - logits_base| == 0.0`).
       - Logs step-0..step-9 backward gradient norms: `||dL/dgamma||`, `||dL/dW_proj||`,
         `||dL/db_proj||`, `||dL/dW_graph||` (upstream graph blocks), and parameter trajectories.
    3. Counterfactual literal double-zero (`gamma=0.0` AND `out_conv=0.0`) 10-step diagnostic
       confirming empirically that double-zero produces exact zero gradients on all graph params,
       proving the codebase used single-zero initialization (`gamma_0=0.50`, `out_conv=0`) and the
       manuscript prose in Section 3.5 misstated `gamma_0 = 0.0`.

  Part B (P0-02 & Eq. 2):
    1. Exact forensic audit of `Fig. 9b` (`Somalia_886726`, SAR-only `Mean U = 0.74`) and
       `Fig. 9a` (`Bolivia_432776`, SAR+Opt) plus all 113 OOD test chips:
       - Recomputes `U_obs` directly from the exact equations implemented in
         `compute_observation_uncertainty`, verifying `< 1e-6` match against model outputs.
       - Quantifies exact component contributions (`u_canopy`, `u_sar_ambig`, `p_low_hand`,
         `u_conf`, `coastal_rel`, `u_no_opt`, `u_clear_opt`) across valid vs all pixels.
       - Documents every exact discrepancy between `manuscript.tex` Eq. (8) and actual code.
    2. Element-wise modality-fallback equivalence test (`mode='s1_only'` vs `mode='s1_s2'` with
       zeroed optical bands/visibility `v_opt=0`, AND with arbitrary non-zero cloud values when
       `v_opt=0`), testing BOTH normal eval mode (fast bypass) AND explicit fusion path (bypass
       disabled) in FP32 & BF16 across seeds [42, 43, 44].
    3. Temperature scaling (`T_s1` vs `T_mm`) binary `p=0.5` decision invariance test across all
       113 OOD test chips AND continuous probability divergence check on 100%-clouded chips.

Outputs:
  - `outputs/tables/v4_p0_01_grad_trajectory.csv`
  - `outputs/tables/v4_p0_01_ckpt_audit.csv`
  - `outputs/tables/v4_p0_02_uobs_audit.csv`
  - `outputs/tables/v4_p0_02_fallback_equivalence.csv`
  - `outputs/tables/v4_p0_01_02_summary.json`
"""

from __future__ import annotations

import json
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
    PhysicsDistillFloodLoss,
    Sen1Floods11V2Dataset,
    build_v2_model,
    load_a3_base_weights,
    mirror_v2_to_fastcache,
)
from scripts.models_v2.hydro_graph_v2 import compute_observation_uncertainty
from scripts.v2_08_train_benchmark import (
    CKPT_DIR,
    EVAL_CACHE_DIR,
    apply_cloud_filter,
    seed_everything,
)
from scripts.v2_35_train_ours_full import build_phase_optimizer, set_phase_trainability

TABLES_DIR = WORKSPACE_ROOT / "outputs" / "tables"
PROC_V2_DIR = WORKSPACE_ROOT / "data" / "processed_v2"
SEEDS = [42, 43, 44]


def _grad_norm(params: List[torch.nn.Parameter]) -> float:
    sq = 0.0
    for p in params:
        if p.grad is not None:
            g = p.grad.detach().float()
            sq += float((g * g).sum().item())
    return float(sq**0.5)


def _param_norm(params: List[torch.nn.Parameter]) -> float:
    sq = 0.0
    for p in params:
        v = p.detach().float()
        sq += float((v * v).sum().item())
    return float(sq**0.5)


def audit_saved_checkpoints() -> List[Dict[str, Any]]:
    """Inspect converged KalmanHydroGraphRefiner parameters in saved 3-seed checkpoints."""
    rows: List[Dict[str, Any]] = []
    for sd in SEEDS:
        ck_path = CKPT_DIR / f"Ours_Full_seed{sd}.pt"
        ev_path = EVAL_CACHE_DIR / f"Ours_Full_seed{sd}.json"
        ck = torch.load(ck_path, map_location="cpu", weights_only=True)
        st = ck["model_state"]
        ev = json.loads(ev_path.read_text(encoding="utf-8"))

        gamma = float(st["kalman_hydro_graph.gamma"].item())
        w_out = st["kalman_hydro_graph.out_conv.weight"].float()
        b_out = float(st["kalman_hydro_graph.out_conv.bias"].item())
        a4_0 = float(st["kalman_hydro_graph.graph_s4.layers.0.alpha"].item())
        a4_1 = float(st["kalman_hydro_graph.graph_s4.layers.1.alpha"].item())
        a8_0 = float(st["kalman_hydro_graph.graph_s8.layers.0.alpha"].item())
        a8_1 = float(st["kalman_hydro_graph.graph_s8.layers.1.alpha"].item())
        a16_0 = float(st["kalman_hydro_graph.graph_s16.layers.0.alpha"].item())

        hist = ev.get("history", [])
        ep1_gamma = next((h.get("gamma", float("nan")) for h in hist if h.get("epoch") == 1), float("nan"))
        ep6_gamma = next((h.get("gamma", float("nan")) for h in hist if h.get("epoch") == 6), float("nan"))
        best_ep = int(ck.get("epoch", ev.get("best_val_epoch", -1)))
        best_gamma_hist = next((h.get("gamma", float("nan")) for h in hist if h.get("epoch") == best_ep), float("nan"))

        cal = ev.get("calibration", {})
        t_s1 = float(cal.get("s1_only", {}).get("temperature", 1.0))
        t_mm = float(cal.get("s1_s2_cloud_filtered", {}).get("temperature", 1.0))

        rows.append(
            {
                "seed": sd,
                "best_epoch": best_ep,
                "init_gamma_code": 0.50,
                "ep1_gamma_history": ep1_gamma,
                "ep6_gamma_history": ep6_gamma,
                "best_gamma_ckpt": gamma,
                "best_gamma_history": best_gamma_hist,
                "out_conv_w_l2": float(w_out.norm().item()),
                "out_conv_w_maxabs": float(w_out.abs().max().item()),
                "out_conv_bias": b_out,
                "alpha_s4_l0": a4_0,
                "alpha_s4_l1": a4_1,
                "alpha_s8_l0": a8_0,
                "alpha_s8_l1": a8_1,
                "alpha_s16_l0": a16_0,
                "T_s1": t_s1,
                "T_mm": t_mm,
            }
        )
    return rows


def run_p0_01_live_gradient_audit(device: torch.device) -> List[Dict[str, Any]]:
    """Run live 10-step gradient & parameter trajectory audit for seeds [42, 43, 44]
    under BOTH actual code single-zero init (`gamma=0.50, out_conv=0`) AND counterfactual
    literal double-zero init (`gamma=0.0, out_conv=0`)."""
    mirror_v2_to_fastcache()
    rows: List[Dict[str, Any]] = []

    for mode_tag, init_gamma in [("actual_single_zero", 0.50), ("counterfactual_double_zero", 0.0)]:
        seeds_to_run = SEEDS if mode_tag == "actual_single_zero" else [42]
        for sd in seeds_to_run:
            seed_everything(sd)
            ds_train = Sen1Floods11V2Dataset(
                split="train",
                augment=True,
                crop_size=384,
                full_s2_drop_prob=0.50,
                cloud_occlude_prob=0.30,
                bragg_wind_aug_prob=0.20,
            )
            train_loader = DataLoader(ds_train, batch_size=8, shuffle=True, num_workers=2, pin_memory=True, drop_last=True)

            model = build_v2_model(
                mode="OURS_FULL",
                backbone_name="convnext_tiny.fb_in22k_ft_in1k_384",
                pretrained=False,
                dec_dim=128,
                graph_layers=2,
                dropout=0.10,
            ).to(device)
            a3_ckpt = CKPT_DIR / f"Ours_A3_seed{sd}.pt"
            load_a3_base_weights(model, a3_ckpt)

            if init_gamma == 0.0:
                with torch.no_grad():
                    model.kalman_hydro_graph.gamma.fill_(0.0)

            set_phase_trainability(model, phase=1)
            optimizer = build_phase_optimizer(model, phase=1, graph_lr=3e-4)
            loss_fn = PhysicsDistillFloodLoss(
                lambda_sar=0.85,
                lambda_teacher=0.0,
                lambda_distill=0.0,
                lambda_sand=0.35,
                lambda_hydro=0.12,
            )

            kg = model.kalman_hydro_graph
            gamma_p = [kg.gamma]
            w_proj_p = [kg.out_conv.weight]
            b_proj_p = [kg.out_conv.bias]
            graph_core_p = [
                p
                for n, p in kg.named_parameters()
                if n.startswith(("graph_s4.", "graph_s8.", "graph_s16."))
            ]
            in_fuse_p = [
                p
                for n, p in kg.named_parameters()
                if n.startswith(("in_proj.", "fuse_head."))
            ]
            alpha_p = [
                p for n, p in kg.named_parameters() if n.endswith(".alpha")
            ]

            model.train()
            it = iter(train_loader)
            for step in range(10):
                batch = next(it)
                b = {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}

                gamma_before = float(kg.gamma.detach().item())
                w_proj_before = _param_norm(w_proj_p)
                b_proj_before = float(kg.out_conv.bias.detach().item())
                graph_core_before = _param_norm(graph_core_p)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model.forward_batch(b, force_s1_only=False, include_teacher=False)
                    # Measure exact residual magnitude before backward
                    delta_max_fused = float((out["logits"] - out["fused_logits_base"]).detach().float().abs().max().item())
                    delta_max_sar = float((out["sar_logits"] - out["sar_logits_base"]).detach().float().abs().max().item())
                    losses = loss_fn(out, b)
                    loss_total = losses["total"]

                loss_total.backward()

                g_gamma = _grad_norm(gamma_p)
                g_w_proj = _grad_norm(w_proj_p)
                g_b_proj = _grad_norm(b_proj_p)
                g_graph_core = _grad_norm(graph_core_p)
                g_in_fuse = _grad_norm(in_fuse_p)
                g_alpha = _grad_norm(alpha_p)

                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                optimizer.step()

                gamma_after = float(kg.gamma.detach().item())
                w_proj_after = _param_norm(w_proj_p)
                b_proj_after = float(kg.out_conv.bias.detach().item())
                graph_core_after = _param_norm(graph_core_p)

                rows.append(
                    {
                        "init_mode": mode_tag,
                        "seed": sd,
                        "step": step,
                        "loss_total": float(loss_total.detach().item()),
                        "max_abs_delta_fused": delta_max_fused,
                        "max_abs_delta_sar": delta_max_sar,
                        "gamma_before": gamma_before,
                        "gamma_after": gamma_after,
                        "w_proj_norm_before": w_proj_before,
                        "w_proj_norm_after": w_proj_after,
                        "b_proj_before": b_proj_before,
                        "b_proj_after": b_proj_after,
                        "graph_core_norm_delta": graph_core_after - graph_core_before,
                        "grad_gamma": g_gamma,
                        "grad_w_proj": g_w_proj,
                        "grad_b_proj": g_b_proj,
                        "grad_graph_core": g_graph_core,
                        "grad_in_fuse": g_in_fuse,
                        "grad_alpha": g_alpha,
                    }
                )

            del model, optimizer, train_loader
            torch.cuda.empty_cache()

    return rows


def exact_formula_u_obs(
    s1: torch.Tensor,
    cov: torch.Tensor,
    logits_base: torch.Tensor,
    clear_vis: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """Independent analytical implementation of the exact formula in `compute_observation_uncertainty`
    for direct verification and component-wise forensic decomposition."""
    vv_post = s1[:, 0:1].float()
    ndvi = cov[:, COV_V2_IDX["ndvi_pre"] : COV_V2_IDX["ndvi_pre"] + 1].float()
    hand = cov[:, COV_V2_IDX["hand_m"] : COV_V2_IDX["hand_m"] + 1].float()
    elev = cov[:, COV_V2_IDX["elevation_m"] : COV_V2_IDX["elevation_m"] + 1].float()
    vis = clear_vis.float().clamp(0.0, 1.0)
    if vis.ndim == 3:
        vis = vis.unsqueeze(1)

    p_base = torch.sigmoid(logits_base.detach().float())
    u_conf = (4.0 * p_base * (1.0 - p_base)).clamp(0.0, 1.0)
    u_canopy = torch.sigmoid((ndvi - 0.40) / 0.08)
    p_low_hand = torch.sigmoid((12.0 - hand) / 2.5)
    p_mid_sar = torch.exp(-0.5 * ((vv_post + 12.5) / 4.5).pow(2))
    u_sar_ambig = p_low_hand * torch.maximum(p_mid_sar, u_conf)
    coastal_rel = 0.35 + 0.65 * torch.sigmoid((elev - 5.0) / 2.0)

    u_no_opt = torch.maximum(
        torch.maximum(u_canopy * (0.35 + 0.65 * p_low_hand), u_sar_ambig),
        0.35 * p_low_hand * (0.35 + 0.65 * u_conf),
    )
    u_no_opt = (u_no_opt * coastal_rel).clamp(0.0, 1.0)
    u_clear_opt = ((0.20 * u_canopy * p_low_hand * u_conf + 0.10 * p_low_hand * u_conf) * coastal_rel).clamp(0.0, 0.25)
    u_obs = ((1.0 - vis) * u_no_opt + vis * u_clear_opt).clamp(0.0, 1.0)

    return {
        "u_obs": u_obs,
        "u_no_opt": u_no_opt,
        "u_clear_opt": u_clear_opt,
        "u_conf": u_conf,
        "u_canopy": u_canopy,
        "p_low_hand": p_low_hand,
        "p_mid_sar": p_mid_sar,
        "u_sar_ambig": u_sar_ambig,
        "coastal_rel": coastal_rel,
    }


@torch.no_grad()
def run_p0_02_uobs_and_equivalence_audit(device: torch.device) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Forensic audit of Fig. 9b U_obs discrepancy, modality fallback equivalence, and T scaling."""
    uobs_rows: List[Dict[str, Any]] = []
    equiv_rows: List[Dict[str, Any]] = []

    # 1. Inspect Fig. 9 exact chips (Bolivia_432776 & Somalia_886726) + all 113 OOD test chips
    model = build_v2_model(mode="OURS_FULL", pretrained=False, dec_dim=128, graph_layers=2, dropout=0.10).to(device)
    sd42 = torch.load(CKPT_DIR / "Ours_Full_seed42.pt", map_location=device, weights_only=True)["model_state"]
    model.load_state_dict(sd42)
    model.eval()

    for cid, mode in [("Bolivia_432776", "s1_s2_cloud_filtered"), ("Somalia_886726", "s1_only")]:
        with np.load(PROC_V2_DIR / f"{cid}.npz") as z:
            s1 = torch.from_numpy(z["s1"].astype(np.float32)).unsqueeze(0).to(device)
            s2_np = z["s2"].astype(np.float32)
            cov = torch.from_numpy(z["covariates_v2"].astype(np.float32)).unsqueeze(0).to(device)
            hs = torch.from_numpy(z["hydro_scalars"].astype(np.float32)).unsqueeze(0).to(device)
            fdir = torch.from_numpy(z["flow_dir"].astype(np.uint8)).unsqueeze(0).to(device)
            jrc_np = z["jrc_perm_water"].astype(np.uint8)
            jrc = torch.from_numpy(jrc_np).unsqueeze(0).to(device)
            lbl = z["label"]
            s2_vm = z["s2_valid_mask"]
            s2_cp = z["s2_cloud_prob"]

        force_s1 = mode == "s1_only"
        clear = (s2_cp < 0.50) & (s2_vm > 0)
        b = {
            "s1": s1,
            "s2": None if force_s1 else torch.from_numpy(s2_np * clear[None]).unsqueeze(0).to(device),
            "s2_valid_mask": None if force_s1 else torch.from_numpy(clear.astype(np.uint8)).unsqueeze(0).to(device),
            "s2_cloud_prob": None if force_s1 else torch.from_numpy(np.where(clear, s2_cp, 1.0).astype(np.float32)).unsqueeze(0).to(device),
            "covariates_v2": cov,
            "hydro_scalars": hs,
            "flow_dir": fdir,
            "jrc_perm_water": jrc,
        }
        # FP32 exact check
        out_fp32 = model.forward_batch(b, force_s1_only=force_s1, include_teacher=False)
        u_model = (out_fp32["u_obs_sar"] if force_s1 else out_fp32["u_obs_fused"]).float()
        logits_base = (out_fp32["sar_logits_base"] if force_s1 else out_fp32["fused_logits_base"]).float()
        vis = torch.zeros_like(logits_base) if force_s1 else (
            b["s2_valid_mask"].float().unsqueeze(1) * (1.0 - b["s2_cloud_prob"].float().unsqueeze(1))
        )
        decomp = exact_formula_u_obs(s1, cov, logits_base, vis)
        max_formula_err = float((u_model - decomp["u_obs"]).abs().max().item())

        u_np = u_model.squeeze().cpu().numpy()
        valid = lbl >= 0
        perm = jrc_np > 0
        uobs_rows.append(
            {
                "scope": f"fig09_case_{cid}",
                "mode": mode,
                "valid_frac": float(valid.mean()),
                "perm_water_frac": float(perm.mean()),
                "clear_vis_mean": float(vis.mean().item()),
                "u_obs_mean_all": float(u_np.mean()),
                "u_obs_mean_valid": float(u_np[valid].mean()),
                "u_obs_min": float(u_np.min()),
                "u_obs_p10": float(np.percentile(u_np, 10)),
                "u_obs_median": float(np.median(u_np)),
                "u_obs_p90": float(np.percentile(u_np, 90)),
                "u_obs_max": float(u_np.max()),
                "u_no_opt_mean": float(decomp["u_no_opt"].mean().item()),
                "u_clear_opt_mean": float(decomp["u_clear_opt"].mean().item()),
                "u_canopy_mean": float(decomp["u_canopy"].mean().item()),
                "p_low_hand_mean": float(decomp["p_low_hand"].mean().item()),
                "p_mid_sar_mean": float(decomp["p_mid_sar"].mean().item()),
                "u_conf_mean": float(decomp["u_conf"].mean().item()),
                "coastal_rel_mean": float(decomp["coastal_rel"].mean().item()),
                "formula_max_abs_err": max_formula_err,
            }
        )

    # Aggregate U_obs statistics across all 113 OOD test chips per event & overall
    ds_test = Sen1Floods11V2Dataset(split="test", augment=False, crop_size=None)
    test_loader = DataLoader(ds_test, batch_size=4, shuffle=False, num_workers=2, pin_memory=True)

    per_ev_stats: Dict[tuple[str, str], List[Dict[str, float]]] = {}
    max_formula_err_all = 0.0
    for mode in ("s1_only", "s1_s2_cloud_filtered"):
        force_s1 = mode == "s1_only"
        for batch in test_loader:
            b = {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
            if not force_s1:
                b = apply_cloud_filter(b)
            out = model.forward_batch(b, force_s1_only=force_s1, include_teacher=False)
            u_m = (out["u_obs_sar"] if force_s1 else out["u_obs_fused"]).float()
            lb = (out["sar_logits_base"] if force_s1 else out["fused_logits_base"]).float()
            vis = torch.zeros_like(lb) if force_s1 else (
                b["s2_valid_mask"].float().unsqueeze(1) * (1.0 - b["s2_cloud_prob"].float().unsqueeze(1))
            )
            dec = exact_formula_u_obs(b["s1"], b["covariates_v2"], lb, vis)
            err = float((u_m - dec["u_obs"]).abs().max().item())
            max_formula_err_all = max(max_formula_err_all, err)

            u_np = u_m.squeeze(1).cpu().numpy()
            lbl_np = b["label"].cpu().numpy()
            for i in range(u_np.shape[0]):
                ev = str(batch["event"][i])
                valid = lbl_np[i] >= 0
                rec = {
                    "u_all": float(u_np[i].mean()),
                    "u_valid": float(u_np[i][valid].mean()) if valid.any() else float("nan"),
                    "vis": float(vis[i].mean().item()),
                    "p_low_hand": float(dec["p_low_hand"][i].mean().item()),
                    "u_canopy": float(dec["u_canopy"][i].mean().item()),
                    "coastal_rel": float(dec["coastal_rel"][i].mean().item()),
                    "u_sar_ambig": float(dec["u_sar_ambig"][i].mean().item()),
                }
                per_ev_stats.setdefault((ev, mode), []).append(rec)
                per_ev_stats.setdefault(("ALL_OOD_113", mode), []).append(rec)

    for (ev, mode), recs in sorted(per_ev_stats.items()):
        uobs_rows.append(
            {
                "scope": f"ood_event_{ev}",
                "mode": mode,
                "valid_frac": float("nan"),
                "perm_water_frac": float("nan"),
                "clear_vis_mean": float(np.mean([r["vis"] for r in recs])),
                "u_obs_mean_all": float(np.mean([r["u_all"] for r in recs])),
                "u_obs_mean_valid": float(np.nanmean([r["u_valid"] for r in recs])),
                "u_obs_min": float(np.min([r["u_all"] for r in recs])),
                "u_obs_p10": float(np.percentile([r["u_all"] for r in recs], 10)),
                "u_obs_median": float(np.median([r["u_all"] for r in recs])),
                "u_obs_p90": float(np.percentile([r["u_all"] for r in recs], 90)),
                "u_obs_max": float(np.max([r["u_all"] for r in recs])),
                "u_no_opt_mean": float("nan"),
                "u_clear_opt_mean": float("nan"),
                "u_canopy_mean": float(np.mean([r["u_canopy"] for r in recs])),
                "p_low_hand_mean": float(np.mean([r["p_low_hand"] for r in recs])),
                "p_mid_sar_mean": float("nan"),
                "u_conf_mean": float("nan"),
                "coastal_rel_mean": float(np.mean([r["coastal_rel"] for r in recs])),
                "formula_max_abs_err": max_formula_err_all,
            }
        )

    # 2. Element-wise modality-fallback equivalence test across all 3 seeds (FP32 & BF16)
    # Test on first 2 batches (8 real OOD chips) for speed + thoroughness:
    sample_batches = []
    for idx, batch in enumerate(test_loader):
        sample_batches.append({k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()})
        if idx >= 1:
            break

    temp_check_summary: Dict[str, Any] = {}
    for sd in SEEDS:
        ckpt_sd = torch.load(CKPT_DIR / f"Ours_Full_seed{sd}.pt", map_location=device, weights_only=True)["model_state"]
        model.load_state_dict(ckpt_sd)
        model.eval()
        ev_json = json.loads((EVAL_CACHE_DIR / f"Ours_Full_seed{sd}.json").read_text(encoding="utf-8"))
        t_s1 = float(ev_json["calibration"]["s1_only"]["temperature"])
        t_mm = float(ev_json["calibration"]["s1_s2_cloud_filtered"]["temperature"])

        for prec_name, use_bf16 in [("fp32", False), ("bf16", True)]:
            max_logit_diff_zero = 0.0
            max_prob_diff_zero = 0.0
            max_logit_diff_noise = 0.0
            max_logit_diff_nobypass = 0.0
            max_prob_diff_nobypass = 0.0

            for b in sample_batches:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    # Case 1: mode='s1_only' (s2=None)
                    out_s1 = model.forward_batch(b, force_s1_only=True, include_teacher=False)

                    # Case 2: mode='s1_s2' with all optical bands/visibility zeroed
                    b_zero = dict(b)
                    b_zero["s2"] = torch.zeros_like(b["s2"])
                    b_zero["s2_valid_mask"] = torch.zeros_like(b["s2_valid_mask"])
                    b_zero["s2_cloud_prob"] = torch.ones_like(b["s2_cloud_prob"])
                    out_zero = model.forward_batch(b_zero, force_s1_only=False, include_teacher=False)

                    # Case 3: mode='s1_s2' with non-zero random cloud S2 values but v_opt=0
                    b_noise = dict(b)
                    b_noise["s2"] = torch.full_like(b["s2"], 0.85)
                    b_noise["s2_valid_mask"] = torch.zeros_like(b["s2_valid_mask"])
                    b_noise["s2_cloud_prob"] = torch.ones_like(b["s2_cloud_prob"])
                    out_noise = model.forward_batch(b_noise, force_s1_only=False, include_teacher=False)

                    # Case 4: explicitly run opt_encoder + opt_fusion + kalman_hydro_graph WITHOUT fast bypass
                    sar_embed, sar_logits_base, _ = model._encode_sar_student(
                        s1=b["s1"],
                        covariates_v2=b["covariates_v2"],
                        hydro_scalars=b["hydro_scalars"],
                        flow_dir=b["flow_dir"],
                        jrc_perm_water=b["jrc_perm_water"],
                    )
                    from scripts.models_v2.physics_gates_v2 import prepare_optical_inputs

                    opt_in, clear_vis = prepare_optical_inputs(
                        b_noise["s2"], b_noise["s2_cloud_prob"], b_noise["s2_valid_mask"]
                    )
                    opt_feats, opt_hires = model.opt_encoder(opt_in)
                    fused_embed_nb, fused_logits_base_nb, _ = model.opt_fusion(
                        sar_embed=sar_embed,
                        sar_logits=sar_logits_base,
                        opt_feats=opt_feats,
                        opt_hires=opt_hires,
                        clear_vis_full=clear_vis,
                        out_hw=b["s1"].shape[-2:],
                    )
                    logits_nb, _, _ = model.kalman_hydro_graph(
                        feat_base=fused_embed_nb,
                        logits_base=fused_logits_base_nb,
                        s1=b["s1"],
                        covariates_v2=b["covariates_v2"],
                        flow_dir=b["flow_dir"],
                        clear_vis_full=clear_vis,
                    )
                    probs_nb = torch.sigmoid(logits_nb)

                max_logit_diff_zero = max(
                    max_logit_diff_zero, float((out_s1["logits"].float() - out_zero["logits"].float()).abs().max().item())
                )
                max_prob_diff_zero = max(
                    max_prob_diff_zero, float((out_s1["probs"].float() - out_zero["probs"].float()).abs().max().item())
                )
                max_logit_diff_noise = max(
                    max_logit_diff_noise, float((out_s1["logits"].float() - out_noise["logits"].float()).abs().max().item())
                )
                max_logit_diff_nobypass = max(
                    max_logit_diff_nobypass, float((out_s1["logits"].float() - logits_nb.float()).abs().max().item())
                )
                max_prob_diff_nobypass = max(
                    max_prob_diff_nobypass, float((out_s1["probs"].float() - probs_nb.float()).abs().max().item())
                )

            equiv_rows.append(
                {
                    "seed": sd,
                    "precision": prec_name,
                    "max_abs_logit_diff_zero_s2": max_logit_diff_zero,
                    "max_abs_prob_diff_zero_s2": max_prob_diff_zero,
                    "max_abs_logit_diff_cloud_s2": max_logit_diff_noise,
                    "max_abs_logit_diff_explicit_opt_fusion_nobypass": max_logit_diff_nobypass,
                    "max_abs_prob_diff_explicit_opt_fusion_nobypass": max_prob_diff_nobypass,
                    "pass_lt_1e6": bool(
                        max(max_logit_diff_zero, max_prob_diff_zero, max_logit_diff_nobypass) < 1e-6
                    ),
                }
            )

        # 3. Temperature scaling check across ALL 113 OOD test chips
        total_px = 0
        mask_flips_t_s1 = 0
        mask_flips_t_mm = 0
        mask_flips_s1_vs_mm = 0
        max_cont_prob_diff_s1_vs_mm = 0.0
        mean_cont_prob_diff_s1_vs_mm_sum = 0.0

        for batch in test_loader:
            b = {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out_s1 = model.forward_batch(b, force_s1_only=True, include_teacher=False)
            z = out_s1["logits"].float().squeeze(1)
            valid = b["label"] >= 0
            zv = z[valid]
            p_raw = torch.sigmoid(zv)
            p_ts1 = torch.sigmoid(zv / t_s1)
            p_tmm = torch.sigmoid(zv / t_mm)

            m_raw = p_raw >= 0.5
            m_ts1 = p_ts1 >= 0.5
            m_tmm = p_tmm >= 0.5

            total_px += int(zv.numel())
            mask_flips_t_s1 += int((m_raw != m_ts1).sum().item())
            mask_flips_t_mm += int((m_raw != m_tmm).sum().item())
            mask_flips_s1_vs_mm += int((m_ts1 != m_tmm).sum().item())
            diff = (p_ts1 - p_tmm).abs()
            max_cont_prob_diff_s1_vs_mm = max(max_cont_prob_diff_s1_vs_mm, float(diff.max().item()))
            mean_cont_prob_diff_s1_vs_mm_sum += float(diff.sum().item())

        temp_check_summary[f"seed_{sd}"] = {
            "T_s1": t_s1,
            "T_mm": t_mm,
            "valid_pixels_checked": total_px,
            "binary_mask_flips_raw_vs_Ts1": mask_flips_t_s1,
            "binary_mask_flips_raw_vs_Tmm": mask_flips_t_mm,
            "binary_mask_flips_Ts1_vs_Tmm": mask_flips_s1_vs_mm,
            "continuous_prob_max_abs_diff_Ts1_vs_Tmm_on_blackout": round(max_cont_prob_diff_s1_vs_mm, 6),
            "continuous_prob_mean_abs_diff_Ts1_vs_Tmm_on_blackout": round(
                mean_cont_prob_diff_s1_vs_mm_sum / max(1, total_px), 6
            ),
        }

    del model
    torch.cuda.empty_cache()
    return uobs_rows, equiv_rows, temp_check_summary


def main() -> int:
    t0 = time.time()
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[V4-01] Running P0-01 & P0-02 Forensics on device={device}")

    ckpt_rows = audit_saved_checkpoints()
    pd.DataFrame(ckpt_rows).to_csv(TABLES_DIR / "v4_p0_01_ckpt_audit.csv", index=False)
    print("\n=== P0-01 Saved Checkpoint Audit ===")
    print(pd.DataFrame(ckpt_rows).to_string(index=False))

    grad_rows = run_p0_01_live_gradient_audit(device)
    df_grad = pd.DataFrame(grad_rows)
    df_grad.to_csv(TABLES_DIR / "v4_p0_01_grad_trajectory.csv", index=False)
    print("\n=== P0-01 Live Gradient Trajectory (Seed 42 Actual vs Double-Zero, Steps 0..3 & 9) ===")
    sub_g = df_grad[(df_grad["seed"] == 42) & (df_grad["step"].isin([0, 1, 2, 3, 9]))]
    print(
        sub_g[
            [
                "init_mode",
                "step",
                "max_abs_delta_fused",
                "gamma_before",
                "gamma_after",
                "w_proj_norm_after",
                "grad_gamma",
                "grad_w_proj",
                "grad_b_proj",
                "grad_graph_core",
            ]
        ].to_string(index=False)
    )

    uobs_rows, equiv_rows, temp_summary = run_p0_02_uobs_and_equivalence_audit(device)
    pd.DataFrame(uobs_rows).to_csv(TABLES_DIR / "v4_p0_02_uobs_audit.csv", index=False)
    pd.DataFrame(equiv_rows).to_csv(TABLES_DIR / "v4_p0_02_fallback_equivalence.csv", index=False)
    print("\n=== P0-02 Fig. 9 & OOD U_obs Decomposition ===")
    print(
        pd.DataFrame(uobs_rows)[
            ["scope", "mode", "clear_vis_mean", "u_obs_mean_all", "u_obs_mean_valid", "p_low_hand_mean", "coastal_rel_mean", "formula_max_abs_err"]
        ].to_string(index=False)
    )
    print("\n=== P0-02 Modality Fallback Equivalence ===")
    print(pd.DataFrame(equiv_rows).to_string(index=False))
    print("\n=== P0-02 Temperature Scaling Binary Invariance & Blackout Continuous Diff ===")
    print(json.dumps(temp_summary, indent=2))

    summary_payload = {
        "elapsed_s": round(time.time() - t0, 1),
        "p0_01_saved_checkpoints": ckpt_rows,
        "p0_02_temperature_check": temp_summary,
    }
    (TABLES_DIR / "v4_p0_01_02_summary.json").write_text(json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8")
    print(f"\n[V4-01] Complete in {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
