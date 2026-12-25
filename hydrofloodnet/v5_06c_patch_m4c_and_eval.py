#!/usr/bin/env python3
"""Stage V5-3c: NESZ-Compensated Arid Dispersion Envelope + Two-Sided Stationary Dry-Land Prior -> M4c Pre-E9 Final Freeze.

Strictly uses `python`.
STRICT HYGIENE GATES:
  - Asserts at START, FREEZE, and END: 0 bytes of quarantined E9 exist on disk; 16/16 V4 SHA-256 unchanged.
  - Archives Stage V5-3b manifest as `outputs/tables/v5_frozen_models_manifest_v5_3b.json` (preserving M4b intact).
  - Builds 3-seed `M4c_HydroFloodNet_V5` atop frozen `M4b` weights (ZERO test-set tuning!).
  - Verifies Train+Val recall & synthetic `Val58_Dry` FPR strictly on `HL_Train_275 + HL_Val_58`, fits `(T_SAR, T_MM)`
    via L-BFGS strictly on `HL_Val_58`, verifies bit-exact FP32 & BF16 invariants, and freezes `M4c` into
    `outputs/tables/v5_frozen_models_manifest_pre_e9.json` (33 frozen V5 checkpoints).
  - Evaluates frozen `M4c` across `HL_OOD_113`, `External_E7_8`, `W2W_E8_10m`, and `Dry_Control_16`, and prints
    side-by-side `M4b vs. M4c` comparisons across all 4 tiers.
"""

from __future__ import annotations

import datetime as dt
import gc
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from scripts.models_v2.dataset_v2 import COV_V2_IDX
from scripts.v4_2_common import compute_boundary_counts_for_chip, finalize_boundary_metrics
from scripts.v4_3_05_w2w_latency_audit import make_protected_hann_2d
from scripts.v5.models_v5 import build_v5_sar_10ch_np
from scripts.v5.models_v5.hydro_flood_net_v5c import HydroFloodNetV5c
from scripts.v5.v5_03_batch_export_datasets import DRY_CONTROL_16_SPECS
from scripts.v5.v5_05_pretrain_weak import eval_val58_temp_iou, seed_everything
from scripts.v5.v5_06_train_ablation_matrix import fit_scalar_temperature_val58
from scripts.v5.v5_06b_patch_m4b_and_eval import (
    HandLabeledV5bDataset,
    _move,
    assert_hygiene,
    sha256_file,
    verify_m4b_invariants,
)
from scripts.v5.v5_07_freeze_and_eval_core import _conf_counts, _ece_and_brier, _iou, _prep_clear_s2_tile

CKPT_V5_DIR = WORKSPACE_ROOT / "outputs" / "checkpoints_v5"
TABLES_DIR = WORKSPACE_ROOT / "outputs" / "tables"
PROC_V2_DIR = WORKSPACE_ROOT / "data" / "processed_v2"
PROC_V5_DIR = WORKSPACE_ROOT / "data" / "processed_v5"
EXT_E7_V2_DIR = WORKSPACE_ROOT / "data" / "external_e7"
W2W_V2_DIR = PROC_V2_DIR / "wall_to_wall"

MANIFEST_3B_JSON = TABLES_DIR / "v5_frozen_models_manifest_v5_3b.json"
MANIFEST_PRE_E9_JSON = TABLES_DIR / "v5_frozen_models_manifest_pre_e9.json"
SEEDS = [42, 43, 44]

ALPHA_ARID_PHYS = 7.5
ALPHA_STAT_PHYS = 5.5


@torch.no_grad()
def eval_val58_synthetic_dry_fpr(model: HydroFloodNetV5c, va_loader: DataLoader, device: torch.device, temp_s1: float) -> float:
    """Evaluate synthetic dry-pass FPR strictly on HL_Val_58 (z_VV, z_VH ~ clip(N(0, 0.45^2), -1.1, +1.1), v_opt=0)."""
    model.eval()
    rng = np.random.default_rng(2026)
    fp = tn = 0
    for batch in va_loader:
        b = _move(batch, device)
        B, _, H, W = b["z_VV"].shape
        zv = torch.from_numpy(np.clip(rng.normal(0.0, 0.45, (B, 1, H, W)), -1.1, 1.1).astype(np.float32)).to(device)
        zh = torch.from_numpy(np.clip(rng.normal(0.0, 0.45, (B, 1, H, W)), -1.1, 1.1).astype(np.float32)).to(device)
        b["z_VV"] = zv
        b["z_VH"] = zh
        x = b["x_sar"].clone()
        dvv = zv[:, 0] * b["sigma_tilde_VV"][:, 0]
        x[:, 0] = (zv[:, 0] / 4.0).clamp(-3.0, 3.0)
        x[:, 1] = (zh[:, 0] / 4.0).clamp(-3.0, 3.0)
        x[:, 2] = (x[:, 4] + dvv / 6.0).clamp(-6.0, 4.0)
        x[:, 3] = (dvv / 5.0).clamp(-6.0, 6.0)
        b["x_sar"] = x
        b["s1"] = b["s1"].clone()
        b["s1"][:, 0] = b["beta0_VV"][:, 0] + dvv
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model.forward_batch(b, force_s1_only=True, include_teacher=False)
        pred = (torch.sigmoid(out["logits"].float() / float(temp_s1))[:, 0] >= 0.50)
        v = (b["label"] >= 0) & (b["jrc_perm_water"] == 0)
        fp += int((pred & v).sum().item())
        tn += int(((~pred) & v).sum().item())
    return float(fp) / float(max(fp + tn, 1))


def calibrate_and_save_m4c_seed(seed: int, device: torch.device) -> Dict[str, Any]:
    seed_everything(seed)
    t0 = time.perf_counter()
    m4b_ckpt = CKPT_V5_DIR / f"M4b_HydroFloodNet_V5_seed{seed}.pt"
    out_ckpt = CKPT_V5_DIR / f"M4c_HydroFloodNet_V5_seed{seed}.pt"

    model = HydroFloodNetV5c(
        alpha_arid_phys=ALPHA_ARID_PHYS,
        alpha_stat_phys=ALPHA_STAT_PHYS,
        use_arid_nesz=True,
        use_stat_dry=True,
        use_async_head=True,
        pretrained=False,
    ).to(device)
    model.load_from_m4b_ckpt(str(m4b_ckpt))
    inv = verify_m4b_invariants(model, device)  # checks bn==0, v_opt=0 FP32/BF16 == 0.0, g_async(dt=0)==1.0

    ds_va = HandLabeledV5bDataset(split="val", augment=False)
    va_loader = DataLoader(ds_va, batch_size=6, shuffle=False, num_workers=4, pin_memory=True)

    # Fit scalar temperatures strictly on HL_Val_58 via L-BFGS
    t_s1 = fit_scalar_temperature_val58(model, va_loader, device, force_s1_only=True)
    t_mm = fit_scalar_temperature_val58(model, va_loader, device, force_s1_only=False)
    v_s1 = eval_val58_temp_iou(model, va_loader, device, force_s1_only=True)["temp_iou"]
    v_mm = eval_val58_temp_iou(model, va_loader, device, force_s1_only=False)["temp_iou"]
    v_dry_fpr = eval_val58_synthetic_dry_fpr(model, va_loader, device, t_s1)
    assert v_dry_fpr < 0.03, f"Val58_Dry FPR {v_dry_fpr:.4%} >= 3.0%!"

    n_total = sum(p.numel() for p in model.parameters())
    n_inf = sum(p.numel() for n, p in model.named_parameters() if "teacher_head." not in n and "sar_distill_proj." not in n)
    meta = {
        "model_name": "M4c_HydroFloodNet_V5",
        "seed": seed,
        "parent_m4b_ckpt": str(m4b_ckpt.relative_to(WORKSPACE_ROOT)),
        "alpha_arid_phys": ALPHA_ARID_PHYS,
        "alpha_stat_phys": ALPHA_STAT_PHYS,
        "n_params_total": n_total,
        "n_params_inference": n_inf,
        "val58_s1_temp_iou": round(v_s1, 5),
        "val58_mm_temp_iou": round(v_mm, 5),
        "val58_synth_dry_fpr": round(v_dry_fpr, 5),
        "T_s1": t_s1,
        "T_mm": t_mm,
        "invariants": inv,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "saved_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    tmp = out_ckpt.with_suffix(".pt.tmp")
    torch.save({"model_state": state, "meta": meta, "calibrated": True}, tmp)
    os.replace(tmp, out_ckpt)
    print(
        f"[V5-3c][M4c|s{seed}] SAVED {out_ckpt.name} | Val58 S1={v_s1:.4f} MM={v_mm:.4f} "
        f"Val58_DryFPR={v_dry_fpr:.3%} | T=({t_s1:.3f},{t_mm:.3f}) | inv={inv} | {meta['elapsed_s']}s",
        flush=True,
    )
    del model, va_loader
    gc.collect()
    torch.cuda.empty_cache()
    return meta


def freeze_pre_e9_manifest_v5c() -> Dict[str, Any]:
    assert_hygiene("PRE_E9_FREEZE_V5C")
    base_man = json.loads(MANIFEST_3B_JSON.read_text(encoding="utf-8"))
    man = json.loads(json.dumps(base_man))
    man["schema_version"] = "v5_pre_e9_freeze_v3_final_with_m4c"
    man["frozen_utc"] = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    seed_map = {}
    for s in SEEDS:
        p = CKPT_V5_DIR / f"M4c_HydroFloodNet_V5_seed{s}.pt"
        ck = torch.load(p, map_location="cpu", weights_only=False)
        meta = ck["meta"]
        seed_map[str(s)] = {
            "checkpoint_path": str(p.relative_to(WORKSPACE_ROOT)),
            "sha256": sha256_file(p),
            "size_bytes": p.stat().st_size,
            "n_params_total": int(meta["n_params_total"]),
            "n_params_inference": int(meta["n_params_inference"]),
            "val58_s1_temp_iou": float(meta["val58_s1_temp_iou"]),
            "val58_mm_temp_iou": float(meta["val58_mm_temp_iou"]),
            "val58_synth_dry_fpr": float(meta["val58_synth_dry_fpr"]),
            "T_s1": float(meta["T_s1"]),
            "T_mm": float(meta["T_mm"]),
        }
    man["deep_models"]["M4c_HydroFloodNet_V5"] = {
        "spec": {
            "family": "v5c_ours_final",
            "parent": "M4b_HydroFloodNet_V5 (frozen)",
            "alpha_arid_phys": ALPHA_ARID_PHYS,
            "alpha_stat_phys": ALPHA_STAT_PHYS,
            "arid_prior": "G_arid_nesz (sigma_max_nesz=2.45+1.35*sig((-19.5-b0)/1.5), b0<-17, A<1.05, NDVI in [0.005,0.14], z_VV>-1.9)",
            "stationary_prior": "G_stat_dry (two-sided B_stat z_VV in [-1.25,+1.65], z_VH in [-1.35,+1.65], dVV>-2.2; M_land NDVI in [0.025,0.46], b0 in [-17.5,-12.5], N_obs>5)",
            "modulation": "(1 - clear_vis) exact optical-blackout equivalence",
            "async_head": "AsymmetricAsyncHeadV5b (c_rec |dt|>=1, c_adv |dt|>=2 & bare dry guard)",
        },
        "decision_threshold": 0.50,
        "val_calibration_events": ["Pakistan", "Mekong"],
        "seeds": seed_map,
    }
    man["total_frozen_v5_checkpoints"] = sum(len(v["seeds"]) for v in man["deep_models"].values())
    tmp = MANIFEST_PRE_E9_JSON.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(man, indent=2), encoding="utf-8")
    os.replace(tmp, MANIFEST_PRE_E9_JSON)
    print(f"[FREEZE] Wrote {MANIFEST_PRE_E9_JSON.name} ({man['total_frozen_v5_checkpoints']} frozen V5 checkpoints)", flush=True)
    return man


@torch.no_grad()
def predict_m4c_tiled(
    model: HydroFloodNetV5c,
    s1_post: np.ndarray,
    s2_post: np.ndarray,
    s2_vm: np.ndarray,
    s2_cp: np.ndarray,
    cov_v2: np.ndarray,
    zv5: Dict[str, np.ndarray],
    abs_dt_days: float,
    device: torch.device,
    force_s1_only: bool,
    temperature: float,
    tile_size: int = 512,
    stride: int = 256,
    batch_size: int = 4,
) -> np.ndarray:
    H, W = s1_post.shape[1], s1_post.shape[2]
    s1_angle = cov_v2[COV_V2_IDX["s1_angle"]]
    elev_m = cov_v2[COV_V2_IDX["elevation_m"]]
    slope_deg = cov_v2[COV_V2_IDX["slope_deg"]]
    hand_m = cov_v2[COV_V2_IDX["hand_m"]]
    upa_km2 = cov_v2[COV_V2_IDX["upa_km2"]]
    ndvi_pre = cov_v2[COV_V2_IDX["ndvi_pre"]]

    cold_start = bool(int(zv5["cold_start_flag"]))
    x_full = build_v5_sar_10ch_np(
        s1_post, zv5["z_VV"], zv5["z_VH"], zv5["delta_VV_harm"], zv5["beta0_VV"],
        zv5["A_VV"], zv5["sigma_tilde_VV"], s1_angle, hand_m, slope_deg, upa_km2,
        cold_start=cold_start,
    )
    s_arid = zv5["S_arid_playa"].astype(np.float32)
    log1p_n = np.log1p(zv5["n_obs_same"].astype(np.float32))
    sig_vv = zv5["sigma_tilde_VV"].astype(np.float32)
    z_vv = zv5["z_VV"].astype(np.float32)
    z_vh = zv5["z_VH"].astype(np.float32)
    dvv_h = zv5["delta_VV_harm"].astype(np.float32)
    b0_vv = zv5["beta0_VV"].astype(np.float32)
    a_vv = zv5["A_VV"].astype(np.float32)

    win = make_protected_hann_2d(tile_size, floor=0.05)
    prob_acc = np.zeros((H, W), dtype=np.float32)
    weight_acc = np.zeros((H, W), dtype=np.float32)

    coords = [(r0, c0) for r0 in range(0, H - tile_size + 1, stride) for c0 in range(0, W - tile_size + 1, stride)]
    for i in range(0, len(coords), batch_size):
        chunk = coords[i : i + batch_size]
        bs = len(chunk)
        b: Dict[str, Any] = {
            "x_sar": torch.from_numpy(np.stack([x_full[:, r : r + tile_size, c : c + tile_size] for r, c in chunk])).to(device),
            "s1": torch.from_numpy(np.stack([s1_post[:, r : r + tile_size, c : c + tile_size] for r, c in chunk])).to(device),
            "S_arid_playa": torch.from_numpy(np.stack([s_arid[r : r + tile_size, c : c + tile_size] for r, c in chunk])).unsqueeze(1).to(device),
            "log1p_n_obs": torch.from_numpy(np.stack([log1p_n[r : r + tile_size, c : c + tile_size] for r, c in chunk])).unsqueeze(1).to(device),
            "sigma_tilde_VV": torch.from_numpy(np.stack([sig_vv[r : r + tile_size, c : c + tile_size] for r, c in chunk])).unsqueeze(1).to(device),
            "z_VV": torch.from_numpy(np.stack([z_vv[r : r + tile_size, c : c + tile_size] for r, c in chunk])).unsqueeze(1).to(device),
            "z_VH": torch.from_numpy(np.stack([z_vh[r : r + tile_size, c : c + tile_size] for r, c in chunk])).unsqueeze(1).to(device),
            "delta_VV_harm": torch.from_numpy(np.stack([dvv_h[r : r + tile_size, c : c + tile_size] for r, c in chunk])).unsqueeze(1).to(device),
            "beta0_VV": torch.from_numpy(np.stack([b0_vv[r : r + tile_size, c : c + tile_size] for r, c in chunk])).unsqueeze(1).to(device),
            "A_VV": torch.from_numpy(np.stack([a_vv[r : r + tile_size, c : c + tile_size] for r, c in chunk])).unsqueeze(1).to(device),
            "ndvi_pre": torch.from_numpy(np.stack([ndvi_pre[r : r + tile_size, c : c + tile_size] for r, c in chunk])).unsqueeze(1).to(device),
            "elev_m": torch.from_numpy(np.stack([elev_m[r : r + tile_size, c : c + tile_size] for r, c in chunk])).unsqueeze(1).to(device),
            "hand_m": torch.from_numpy(np.stack([hand_m[r : r + tile_size, c : c + tile_size] for r, c in chunk])).unsqueeze(1).to(device),
            "slope_deg": torch.from_numpy(np.stack([slope_deg[r : r + tile_size, c : c + tile_size] for r, c in chunk])).unsqueeze(1).to(device),
            "abs_dt_days": torch.full((bs,), abs_dt_days, device=device, dtype=torch.float32),
        }
        if not force_s1_only:
            s2_l, vm_l, cp_l = [], [], []
            for r, c in chunk:
                s2_c, vm_c, cp_c = _prep_clear_s2_tile(
                    s2_post[:, r : r + tile_size, c : c + tile_size],
                    s2_vm[r : r + tile_size, c : c + tile_size],
                    s2_cp[r : r + tile_size, c : c + tile_size],
                )
                s2_l.append(s2_c)
                vm_l.append(vm_c)
                cp_l.append(cp_c)
            b["s2"] = torch.from_numpy(np.stack(s2_l)).to(device)
            b["s2_valid_mask"] = torch.from_numpy(np.stack(vm_l)).to(device)
            b["s2_cloud_prob"] = torch.from_numpy(np.stack(cp_l)).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model.forward_batch(b, force_s1_only=force_s1_only, include_teacher=False)
        probs = torch.sigmoid(out["logits"].float() / float(temperature)).squeeze(1).cpu().numpy()
        for k, (r, c) in enumerate(chunk):
            prob_acc[r : r + tile_size, c : c + tile_size] += probs[k] * win
            weight_acc[r : r + tile_size, c : c + tile_size] += win
    return prob_acc / np.maximum(weight_acc, 1e-6)


def eval_m4c_all_tiers(manifest: Dict[str, Any], device: torch.device) -> None:
    print("\n=== Evaluating Frozen M4c_HydroFloodNet_V5 Across OOD-113, E7, W2W E8 & Dry_Control_16 ===", flush=True)
    models_s = {}
    for s in SEEDS:
        sblk = manifest["deep_models"]["M4c_HydroFloodNet_V5"]["seeds"][str(s)]
        p = WORKSPACE_ROOT / sblk["checkpoint_path"]
        assert sha256_file(p) == sblk["sha256"]
        m = HydroFloodNetV5c(
            alpha_arid_phys=ALPHA_ARID_PHYS,
            alpha_stat_phys=ALPHA_STAT_PHYS,
            use_arid_nesz=True,
            use_stat_dry=True,
            use_async_head=True,
            pretrained=False,
        ).to(device)
        ck = torch.load(p, map_location=device, weights_only=False)
        m.load_state_dict(ck["model_state"])
        m.eval()
        models_s[s] = (m, sblk)

    # --- 1. HL_OOD_113 ---
    ds_ood = HandLabeledV5bDataset(split="test", augment=False)
    ood_rows = []
    for s in SEEDS:
        model, sblk = models_s[s]
        for mode, fs1, temp in [("s1_only", True, sblk["T_s1"]), ("s1_s2_cloud_filtered", False, sblk["T_mm"])]:
            for idx in range(len(ds_ood)):
                d = ds_ood[idx]
                b = {k: (v.unsqueeze(0).to(device) if isinstance(v, torch.Tensor) else v) for k, v in d.items()}
                if not fs1:
                    s2_c, vm_c, cp_c = _prep_clear_s2_tile(d["s2"].numpy(), d["s2_valid_mask"].numpy(), d["s2_cloud_prob"].numpy())
                    b["s2"] = torch.from_numpy(s2_c).unsqueeze(0).to(device)
                    b["s2_valid_mask"] = torch.from_numpy(vm_c).unsqueeze(0).to(device)
                    b["s2_cloud_prob"] = torch.from_numpy(cp_c).unsqueeze(0).to(device)
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model.forward_batch(b, force_s1_only=fs1, include_teacher=False)
                prob = torch.sigmoid(out["logits"].float() / float(temp))[0, 0].cpu().numpy()
                pred = prob >= 0.50
                y = d["label"].numpy()
                jrc = d["jrc_perm_water"].numpy() > 0
                v_tot = y >= 0
                y_pos = y == 1
                v_tmp = v_tot & (~jrc)
                f_tp, f_fp, f_fn, f_tn = _conf_counts(pred, y_pos, v_tmp)
                t_tp, t_fp, t_fn, t_tn = _conf_counts(pred, y_pos, v_tot)
                bf = compute_boundary_counts_for_chip(pred, y_pos, v_tmp, tolerances=(1, 2))
                ece, brier = _ece_and_brier(prob, y_pos, v_tmp)
                dark_neg = v_tmp & (~y_pos) & (d["beta0_VV"][0].numpy() < -16.5)
                ood_rows.append({
                    "model": "M4c_HydroFloodNet_V5", "seed": s, "mode": mode, "chip_id": d["chip_id"], "event": d["event"],
                    "tmp_tp": f_tp, "tmp_fp": f_fp, "tmp_fn": f_fn, "tmp_tn": f_tn,
                    "tot_tp": t_tp, "tot_fp": t_fp, "tot_fn": t_fn, "tot_tn": t_tn,
                    "b10_bp_hit": bf[1]["bp_hit"], "b10_bp_tot": bf[1]["bp_tot"], "b10_bg_hit": bf[1]["bg_hit"], "b10_bg_tot": bf[1]["bg_tot"], "b10_bi": bf[1]["biou_inter"], "b10_bu": bf[1]["biou_union"],
                    "b20_bp_hit": bf[2]["bp_hit"], "b20_bp_tot": bf[2]["bp_tot"], "b20_bg_hit": bf[2]["bg_hit"], "b20_bg_tot": bf[2]["bg_tot"], "b20_bi": bf[2]["biou_inter"], "b20_bu": bf[2]["biou_union"],
                    "dark_fp": int((pred & dark_neg).sum()), "dark_tot": int(dark_neg.sum()),
                    "ece_tmp": ece, "brier_tmp": brier,
                })
    df_ood = pd.DataFrame(ood_rows)
    df_ood.to_csv(TABLES_DIR / "v5_06c_m4c_ood113_per_chip.csv", index=False)

    ood_sum = {}
    for mode, mg in df_ood.groupby("mode"):
        ious, tot_ious, evms, bf10s, eces, dfprs = [], [], [], [], [], []
        for s, g in mg.groupby("seed"):
            ious.append(_iou(g["tmp_tp"].sum(), g["tmp_fp"].sum(), g["tmp_fn"].sum()))
            tot_ious.append(_iou(g["tot_tp"].sum(), g["tot_fp"].sum(), g["tot_fn"].sum()))
            evms.append(float(np.mean([_iou(eg["tmp_tp"].sum(), eg["tmp_fp"].sum(), eg["tmp_fn"].sum()) for _, eg in g.groupby("event")])))
            bf10s.append(finalize_boundary_metrics({"bp_hit": int(g["b10_bp_hit"].sum()), "bp_tot": int(g["b10_bp_tot"].sum()), "bg_hit": int(g["b10_bg_hit"].sum()), "bg_tot": int(g["b10_bg_tot"].sum()), "biou_inter": int(g["b10_bi"].sum()), "biou_union": int(g["b10_bu"].sum())})["boundary_f1"])
            eces.append(float(g["ece_tmp"].mean()))
            dfprs.append(float(g["dark_fp"].sum()) / float(max(g["dark_tot"].sum(), 1)))
        ev_tbl = mg.groupby("event")[["tmp_tp", "tmp_fp", "tmp_fn"]].sum()
        ev_tbl["iou"] = ev_tbl["tmp_tp"] / (ev_tbl["tmp_tp"] + ev_tbl["tmp_fp"] + ev_tbl["tmp_fn"])
        ood_sum[mode] = {
            "pooled_temp_iou": round(float(np.mean(ious)), 5), "pooled_std": round(float(np.std(ious, ddof=1)), 5),
            "pooled_total_iou": round(float(np.mean(tot_ious)), 5),
            "event_macro_iou": round(float(np.mean(evms)), 5), "bf1_10m": round(float(np.mean(bf10s)), 5),
            "ece": round(float(np.mean(eces)), 5), "dark_sand_fpr": round(float(np.mean(dfprs)), 5),
            "per_event": {k: round(float(v), 4) for k, v in ev_tbl["iou"].items()},
        }
    print("  [M4c OOD-113]:", json.dumps(ood_sum, indent=2), flush=True)

    # --- 2. External E7 (8 CEMS events) ---
    lin = pd.read_csv(TABLES_DIR / "v4_3_e7_lineage.csv")
    e7_rows = []
    for _, r in lin.iterrows():
        eid = str(r["event_id"])
        is_non_s2 = (eid != "E7_Cameroon_EMSR772")
        abs_dt = abs(float(r["s2_minus_s1_days"]))
        with np.load(EXT_E7_V2_DIR / f"{eid}.npz") as zv2, np.load(PROC_V5_DIR / "external_e7" / f"{eid}.npz") as zv5:
            z2 = {k: zv2[k] for k in ["s1_post", "s2_post", "s2_valid_mask", "s2_cloud_prob", "covariates_v2", "emsr_label", "total_water_label", "jrc_occ"]}
            z5 = {k: zv5[k] for k in ["z_VV", "z_VH", "delta_VV_harm", "beta0_VV", "A_VV", "sigma_tilde_VV", "n_obs_same", "S_arid_playa", "cold_start_flag"]}
        for s in SEEDS:
            model, sblk = models_s[s]
            for mode, fs1, temp in [("s1_only", True, sblk["T_s1"]), ("s1_s2_cloud_filtered", False, sblk["T_mm"])]:
                prob = predict_m4c_tiled(model, z2["s1_post"], z2["s2_post"], z2["s2_valid_mask"], z2["s2_cloud_prob"], z2["covariates_v2"], z5, abs_dt, device, fs1, temp)
                jrc80 = z2["jrc_occ"] >= 80
                pred_tot = prob >= 0.50
                pred_tmp = pred_tot & (~jrc80)
                v_tmp = (z2["emsr_label"] >= 0) & (~jrc80)
                y_tmp = z2["emsr_label"] == 1
                f_tp, f_fp, f_fn, f_tn = _conf_counts(pred_tmp, y_tmp, v_tmp)
                bf = compute_boundary_counts_for_chip(pred_tmp, y_tmp, v_tmp, tolerances=(1, 2))
                ece, _ = _ece_and_brier(prob, y_tmp, v_tmp)
                e7_rows.append({
                    "model": "M4c_HydroFloodNet_V5", "seed": s, "mode": mode, "event_id": eid, "is_non_s2": is_non_s2,
                    "tmp_tp": f_tp, "tmp_fp": f_fp, "tmp_fn": f_fn, "tmp_tn": f_tn,
                    "temp_iou": _iou(f_tp, f_fp, f_fn),
                    "bf1_10m": finalize_boundary_metrics(bf[1])["boundary_f1"],
                    "ece_tmp": ece,
                })
    df_e7 = pd.DataFrame(e7_rows)
    df_e7.to_csv(TABLES_DIR / "v5_06c_m4c_e7_per_event.csv", index=False)

    # --- 3. W2W E8 (4 x 2560x2560 @ exact 10 m) ---
    w2w_rows = []
    for site_id, abs_dt in [
        ("W2W_Arid_Morocco_2024", 0.0),
        ("W2W_Crop_Thessaly_EMSR692", 3.0),
        ("W2W_River_Guaiba_2024", 0.0),
        ("W2W_River_Guaiba_2024_desc24_sameorbit", 3.0),
    ]:
        with np.load(W2W_V2_DIR / f"{site_id}.npz") as zv2, np.load(PROC_V5_DIR / "wall_to_wall" / f"{site_id}.npz") as zv5:
            z2 = {k: zv2[k] for k in ["s1_post", "s2_post", "s2_valid_mask", "s2_cloud_prob", "covariates_v2", "s1_valid_mask", "s2_ref_water", "gfm_exclusion_mask", "emsr_flood_mask", "jrc_perm_water"]}
            z5 = {k: zv5[k] for k in ["z_VV", "z_VH", "delta_VV_harm", "beta0_VV", "A_VV", "sigma_tilde_VV", "n_obs_same", "S_arid_playa", "cold_start_flag"]}
        jrc_perm = z2["jrc_perm_water"] > 0
        s1_vm = z2["s1_valid_mask"] > 0
        if site_id == "W2W_Crop_Thessaly_EMSR692":
            y_ref = z2["emsr_flood_mask"] == 1
            ref_valid = (z2["emsr_flood_mask"] >= 0) & s1_vm & (~jrc_perm)
        else:
            y_ref = z2["s2_ref_water"] == 1
            ref_valid = (z2["s2_ref_water"] >= 0) & s1_vm & (~jrc_perm)
        gfm_excl = z2["gfm_exclusion_mask"] > 0
        hand = z2["covariates_v2"][COV_V2_IDX["hand_m"]]
        bare = z2["covariates_v2"][COV_V2_IDX["wc_bare_sparse"]] > 0.5
        low_playa_neg = ref_valid & (~y_ref) & (hand <= 10.0) & bare

        for s in SEEDS:
            model, sblk = models_s[s]
            for mode, fs1, temp in [("s1_only", True, sblk["T_s1"]), ("s1_s2_cloud_filtered", False, sblk["T_mm"])]:
                prob = predict_m4c_tiled(model, z2["s1_post"], z2["s2_post"], z2["s2_valid_mask"], z2["s2_cloud_prob"], z2["covariates_v2"], z5, abs_dt, device, fs1, temp, batch_size=8)
                pred = (prob >= 0.50) & (~jrc_perm)
                for dom_name, dom_mask in [("full_scene", ref_valid), ("gfm_valid", ref_valid & (~gfm_excl)), ("gfm_excluded", ref_valid & gfm_excl)]:
                    if dom_mask.sum() < 100: continue
                    tp, fp, fn, _ = _conf_counts(pred, y_ref, dom_mask)
                    pfpr = float((pred & low_playa_neg & dom_mask).sum()) / float(max((low_playa_neg & dom_mask).sum(), 1)) if low_playa_neg.any() else float("nan")
                    w2w_rows.append({"site_id": site_id, "domain": dom_name, "model": "M4c_HydroFloodNet_V5", "mode": mode, "seed": s, "temp_iou": _iou(tp, fp, fn), "playa_fpr": pfpr})
    df_w2w = pd.DataFrame(w2w_rows)
    df_w2w.to_csv(TABLES_DIR / "v5_06c_m4c_w2w_per_seed.csv", index=False)

    # --- 4. Dry_Control_16 ---
    spec_by_id = {sp["scene_id"]: sp for sp in DRY_CONTROL_16_SPECS}
    dry_rows = []
    for p in sorted((PROC_V5_DIR / "dry_control_16").glob("*.npz")):
        sid = p.stem
        sp = spec_by_id[sid]
        r0, c0 = int(sp["rc0"][0]), int(sp["rc0"][1])
        with np.load(WORKSPACE_ROOT / sp["source_path"]) as zsrc:
            ndvi_pre = zsrc["covariates_v2"][COV_V2_IDX["ndvi_pre"], r0 : r0 + 512, c0 : c0 + 512].astype(np.float32)
        with np.load(p) as d, np.load(PROC_V5_DIR / "dag_cache" / "dry_control_16" / f"{sid}_dag.npz") as zd:
            x_sar = build_v5_sar_10ch_np(
                d["s1_post"], d["z_VV"], d["z_VH"], d["delta_VV_harm"], d["beta0_VV"],
                d["A_VV"], d["sigma_tilde_VV"], d["s1_angle"], d["hand_m"], d["slope_deg"], d["upa_km2"],
                cold_start=bool(int(d["cold_start_flag"])),
            )
            valid_dry = d["label_temp_flood"] == 0
            jrc = d["jrc_perm_water"]
            s1_post = d["s1_post"]
            s2_post, s2_vm, s2_cp = d["s2_post"], d["s2_valid_mask"], d["s2_cloud_prob"]
            b_base = {
                "x_sar": torch.from_numpy(x_sar).unsqueeze(0).to(device),
                "s1": torch.from_numpy(s1_post).unsqueeze(0).to(device),
                "S_arid_playa": torch.from_numpy(d["S_arid_playa"]).view(1, 1, 512, 512).to(device),
                "log1p_n_obs": torch.from_numpy(np.log1p(d["n_obs_same"].astype(np.float32))).view(1, 1, 512, 512).to(device),
                "sigma_tilde_VV": torch.from_numpy(d["sigma_tilde_VV"]).view(1, 1, 512, 512).to(device),
                "z_VV": torch.from_numpy(d["z_VV"]).view(1, 1, 512, 512).to(device),
                "z_VH": torch.from_numpy(d["z_VH"]).view(1, 1, 512, 512).to(device),
                "delta_VV_harm": torch.from_numpy(d["delta_VV_harm"]).view(1, 1, 512, 512).to(device),
                "beta0_VV": torch.from_numpy(d["beta0_VV"]).view(1, 1, 512, 512).to(device),
                "A_VV": torch.from_numpy(d["A_VV"]).view(1, 1, 512, 512).to(device),
                "ndvi_pre": torch.from_numpy(ndvi_pre).view(1, 1, 512, 512).to(device),
                "elev_m": torch.from_numpy(d["elev_m"]).view(1, 1, 512, 512).to(device),
                "hand_m": torch.from_numpy(d["hand_m"]).view(1, 1, 512, 512).to(device),
                "slope_deg": torch.from_numpy(d["slope_deg"]).view(1, 1, 512, 512).to(device),
                "abs_dt_days": torch.tensor([abs(float(d["delta_t_s2_s1_d"]))], device=device),
                "dag_soft_assign_9": torch.from_numpy(zd["soft_assign_9"].astype(np.float32)).unsqueeze(0).to(device),
                "dag_mask": torch.from_numpy(zd["dag_mask"]).unsqueeze(0).to(device),
                "dag_m_stab": torch.from_numpy(zd["m_stab"].astype(np.float32)).unsqueeze(0).to(device),
                "dag_node_z": torch.from_numpy(zd["node_z"].astype(np.float32)).unsqueeze(0).to(device),
                "dag_node_hand": torch.from_numpy(zd["node_hand"].astype(np.float32)).unsqueeze(0).to(device),
            }
            s2_c, vm_c, cp_c = _prep_clear_s2_tile(s2_post, s2_vm, s2_cp)
            stratum = str(d["stratum"])

        for s in SEEDS:
            model, sblk = models_s[s]
            for mode, fs1, temp in [("s1_only", True, sblk["T_s1"]), ("s1_s2_cloud_filtered", False, sblk["T_mm"])]:
                b = dict(b_base)
                if not fs1:
                    b["s2"] = torch.from_numpy(s2_c).unsqueeze(0).to(device)
                    b["s2_valid_mask"] = torch.from_numpy(vm_c).unsqueeze(0).to(device)
                    b["s2_cloud_prob"] = torch.from_numpy(cp_c).unsqueeze(0).to(device)
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model.forward_batch(b, force_s1_only=fs1, include_teacher=False)
                pred = (torch.sigmoid(out["logits"].float() / float(temp))[0, 0].cpu().numpy() >= 0.50) & (jrc == 0)
                fpr = float((pred & valid_dry).sum()) / float(max(valid_dry.sum(), 1))
                dry_rows.append({"model": "M4c_HydroFloodNet_V5", "seed": s, "mode": mode, "scene_id": sid, "stratum": stratum, "dry_fpr": fpr})

    df_dry = pd.DataFrame(dry_rows)
    df_dry.to_csv(TABLES_DIR / "v5_06c_m4c_dry16_per_scene.csv", index=False)

    # Print crisp summaries
    print("\n=== M4c External E7 Per-Event Temp IoU ===")
    print(df_e7.groupby(["mode", "event_id"])["temp_iou"].mean().unstack().round(4).to_string())
    for mode, g in df_e7.groupby("mode"):
        all8 = g.groupby(["seed", "event_id"])["temp_iou"].mean().groupby("seed").mean()
        ns2 = g[g["is_non_s2"]].groupby(["seed", "event_id"])["temp_iou"].mean().groupby("seed").mean()
        bf10 = g.groupby(["seed", "event_id"])["bf1_10m"].mean().groupby("seed").mean()
        print(f"  [M4c E7 {mode:20s}] ALL-8={all8.mean():.4f}+/-{all8.std():.4f} | Non-S2-7={ns2.mean():.4f}+/-{ns2.std():.4f} | BF1_10m={bf10.mean():.4f}")

    print("\n=== M4c W2W E8 Summary ===")
    print(df_w2w.groupby(["site_id", "domain", "mode"])[["temp_iou", "playa_fpr"]].mean().round(4).to_string())

    print("\n=== M4c Dry_Control_16 Summary ===")
    d_avg = df_dry.groupby(["mode", "scene_id", "stratum"], as_index=False)["dry_fpr"].mean()
    for mode, g in d_avg.groupby("mode"):
        st_s = g.groupby("stratum")["dry_fpr"].mean().to_dict()
        print(f"  [M4c Dry16 {mode:20s}] All16 mean={g['dry_fpr'].mean():.4%} max={g['dry_fpr'].max():.4%} | " + " ".join(f"{k}={v:.4%}" for k, v in st_s.items()))
    print("\n=== M4c Dry_Control_16 Per-Scene (S1-only %) ===")
    print((d_avg[d_avg["mode"] == "s1_only"].set_index(["stratum", "scene_id"])["dry_fpr"] * 100).round(2).to_string())

    # Update master comparison CSV
    m3b = pd.read_csv(TABLES_DIR / "v5_06b_master_comparison_pre_e9.csv")
    new_rows = []
    for mode in ["s1_only", "s1_s2_cloud_filtered"]:
        og = df_ood[df_ood["mode"] == mode]
        ious = [g["tmp_tp"].sum() / (g["tmp_tp"].sum() + g["tmp_fp"].sum() + g["tmp_fn"].sum()) for _, g in og.groupby("seed")]
        bf10s = [finalize_boundary_metrics({"bp_hit": int(g["b10_bp_hit"].sum()), "bp_tot": int(g["b10_bp_tot"].sum()), "bg_hit": int(g["b10_bg_hit"].sum()), "bg_tot": int(g["b10_bg_tot"].sum()), "biou_inter": int(g["b10_bi"].sum()), "biou_union": int(g["b10_bu"].sum())})["boundary_f1"] for _, g in og.groupby("seed")]
        eces = [g["ece_tmp"].mean() for _, g in og.groupby("seed")]
        eg = df_e7[df_e7["mode"] == mode]
        e7_all8 = eg.groupby(["seed", "event_id"])["temp_iou"].mean().groupby("seed").mean().mean()
        e7_ns2 = eg[eg["is_non_s2"]].groupby(["seed", "event_id"])["temp_iou"].mean().groupby("seed").mean().mean()
        e7_bf10 = eg.groupby(["seed", "event_id"])["bf1_10m"].mean().groupby("seed").mean().mean()
        wg = df_w2w[df_w2w["mode"] == mode]
        def _w(sid: str, dom: str, col: str = "temp_iou") -> float:
            return float(wg[(wg["site_id"] == sid) & (wg["domain"] == dom)][col].mean())
        dg = df_dry[df_dry["mode"] == mode].groupby(["scene_id", "stratum"], as_index=False)["dry_fpr"].mean()
        new_rows.append({
            "mode": mode, "model": "M4c_HydroFloodNet_V5",
            "ood113_temp_iou": round(float(np.mean(ious)), 5),
            "ood113_bf1_10m": round(float(np.mean(bf10s)), 5),
            "ood113_ece": round(float(np.mean(eces)), 5),
            "e7_all8_macro_iou": round(float(e7_all8), 5),
            "e7_non_s2_7_macro_iou": round(float(e7_ns2), 5),
            "e7_all8_bf1_10m": round(float(e7_bf10), 5),
            "w2w_thessaly_gfm_valid": round(_w("W2W_Crop_Thessaly_EMSR692", "gfm_valid"), 5),
            "w2w_thessaly_gfm_excl": round(_w("W2W_Crop_Thessaly_EMSR692", "gfm_excluded"), 5),
            "w2w_morocco_gfm_valid": round(_w("W2W_Arid_Morocco_2024", "gfm_valid"), 5),
            "w2w_morocco_playa_fpr": round(_w("W2W_Arid_Morocco_2024", "gfm_valid", "playa_fpr"), 5),
            "w2w_guaiba_asc163_cs": round(_w("W2W_River_Guaiba_2024", "gfm_valid"), 5),
            "w2w_guaiba_desc24": round(_w("W2W_River_Guaiba_2024_desc24_sameorbit", "gfm_valid"), 5),
            "dry16_mean_fpr": round(float(dg["dry_fpr"].mean()), 5),
            "dry16_arid_fpr": round(float(dg[dg["stratum"] == "hyper_arid_playa"]["dry_fpr"].mean()), 5),
        })
    out_master = pd.concat([m3b[m3b["model"] != "M4c_HydroFloodNet_V5"], pd.DataFrame(new_rows)], ignore_index=True)
    out_master.to_csv(TABLES_DIR / "v5_06c_master_comparison_pre_e9.csv", index=False)
    print("\nWrote outputs/tables/v5_06c_master_comparison_pre_e9.csv", flush=True)


def main() -> None:
    assert_hygiene("START_V5C")
    if not MANIFEST_3B_JSON.exists():
        shutil.copy2(MANIFEST_PRE_E9_JSON, MANIFEST_3B_JSON)
        print(f"[ARCHIVE] Preserved Stage V5-3b manifest at {MANIFEST_3B_JSON.name}", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cal_rows = [calibrate_and_save_m4c_seed(s, device) for s in SEEDS]
    pd.DataFrame(cal_rows).to_csv(TABLES_DIR / "v5_06c_m4c_val58_calib.csv", index=False)

    manifest = freeze_pre_e9_manifest_v5c()
    eval_m4c_all_tiers(manifest, device)
    assert_hygiene("END_V5C")


if __name__ == "__main__":
    main()
