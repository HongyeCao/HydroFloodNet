#!/usr/bin/env python3
"""Stage V5-3b: Decoupled Asymmetric Async-Head Training on Frozen M3 + Physics-Anchored VV Arid Prior (M4b).

Strictly uses `python`.
STRICT SCIENTIFIC HYGIENE:
  - Asserts at START & END: 0 bytes of quarantined E9 exist on disk; 16/16 V4 SHA-256 hashes unchanged.
  - Archives Stage V5-3a manifest as `outputs/tables/v5_frozen_models_manifest_v5_3a.json`.
  - Trains ONLY the ~85K `async_head` parameters atop frozen 3-seed `M3_Harmonic_EdgeDAG_FFT` on `HL_Train_275`
    (with synthetic recession + advance + consistent lagged pairs); calibrates `(T_SAR, T_MM)` strictly on `HL_Val_58`.
  - ZERO test-set tuning on OOD-113, E7, W2W E8, or Dry_Control_16!
  - Freezes `M4b_HydroFloodNet_V5` + `M3_AridPrior` parity check into `outputs/tables/v5_frozen_models_manifest_pre_e9.json`.
  - Re-evaluates `M4b_HydroFloodNet_V5` (and `M3_AridPrior` diagnostic) across OOD-113, External E7 (8-event breakdown),
    W2W E8 (Thessaly, Morocco, Guaiba ASC#163 & DESC#24), and Dry_Control_16 (all 4 strata).
"""

from __future__ import annotations

import datetime as dt
import gc
import hashlib
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.ndimage import binary_dilation, binary_erosion
from torch.utils.data import DataLoader, Dataset

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from scripts.models_v2.dataset_v2 import COV_V2_IDX
from scripts.v4_2_common import compute_boundary_counts_for_chip, compute_ece_from_bins, finalize_boundary_metrics
from scripts.v4_3_05_w2w_latency_audit import make_protected_hann_2d
from scripts.v5.models_v5 import build_v5_sar_10ch_np, masked_bce_dice_loss
from scripts.v5.models_v5.dataset_v5 import FASTCACHE_V5_DIR, generate_synthetic_cloud_mask
from scripts.v5.models_v5.hydro_flood_net_v5b import HydroFloodNetV5b
from scripts.v5.v5_03_batch_export_datasets import DRY_CONTROL_16_SPECS
from scripts.v5.v5_05_pretrain_weak import eval_val58_temp_iou, seed_everything
from scripts.v5.v5_06_train_ablation_matrix import fit_scalar_temperature_val58
from scripts.v5.v5_07_freeze_and_eval_core import _conf_counts, _ece_and_brier, _f1, _iou, _prep_clear_s2_tile

CKPT_V5_DIR = WORKSPACE_ROOT / "outputs" / "checkpoints_v5"
TABLES_DIR = WORKSPACE_ROOT / "outputs" / "tables"
PROC_V2_DIR = WORKSPACE_ROOT / "data" / "processed_v2"
PROC_V5_DIR = WORKSPACE_ROOT / "data" / "processed_v5"
EXT_E7_V2_DIR = WORKSPACE_ROOT / "data" / "external_e7"
W2W_V2_DIR = PROC_V2_DIR / "wall_to_wall"

V4_SNAP_JSON = WORKSPACE_ROOT / "docs" / "v4.7-rse-baseline_snapshot.json"
MANIFEST_3A_JSON = TABLES_DIR / "v5_frozen_models_manifest_v5_3a.json"
MANIFEST_PRE_E9_JSON = TABLES_DIR / "v5_frozen_models_manifest_pre_e9.json"
AUX_CACHE_DIR = FASTCACHE_V5_DIR / "handlabeled_aux"
SEEDS = [42, 43, 44]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def assert_hygiene(stage_tag: str) -> None:
    snap = json.loads(V4_SNAP_JSON.read_text(encoding="utf-8"))
    for rel, info in snap["key_file_hashes"].items():
        assert sha256_file(WORKSPACE_ROOT / rel) == info["sha256"], f"V4 baseline drift in {rel}!"
    e9_pats = ["*E9_*", "*EMSR754*", "*EMSR755*", "*EMSR757*", "*EMSR764*", "*EMSR789*", "*EMSR813*", "*EMSR939*", "*EMSR927*", "*EMSR861*"]
    hits = [p for pat in e9_pats for p in (WORKSPACE_ROOT / "data").rglob(pat)]
    assert len(hits) == 0, f"E9 quarantine violated ({stage_tag}): {hits}"
    print(f"[HYGIENE {stage_tag}] PASS: 16/16 V4 SHA-256 unchanged, 0 bytes E9 on disk.", flush=True)


def _apply_asymmetric_lag_pair(
    s2: np.ndarray,
    s2_vm: np.ndarray,
    s2_cp: np.ndarray,
    lbl: np.ndarray,
    hand: np.ndarray,
    slope: np.ndarray,
    ndvi: np.ndarray,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Generate realistic lagged optical pairs on HL_Train_275 ONLY:
      - 45% Positive-lag recession (|dt| in [1, 4] d): erode S2 flood fringes on drainable HAND/slope margins
      - 20% Negative-lag advance   (|dt| in [2, 4] d): expand S2 onto adjacent open bare dry margins (NDVI < 0.22)
      - 35% Consistent lagged S2   (|dt| in [1, 3] d): ZERO S2 distortion (teaches async gate NOT to override consistent lagged S2!)
    """
    clear = (s2_vm > 0) & (s2_cp < 0.45)
    water = (lbl == 1) & clear
    dry = (lbl == 0) & clear
    if water.sum() < 150 or dry.sum() < 400:
        return s2, s2_vm, s2_cp, 0.0

    u = float(rng.random())
    s2_out = s2.copy()
    cp_out = s2_cp.copy()
    drain_score = hand + 2.5 * slope

    if u < 0.45:
        # Recession: S2 arrives after floodwaters receded from drainable margins
        dt_syn = float(rng.uniform(1.0, 4.0))
        rad = int(np.clip(round(dt_syn * 2.5), 2, 10))
        eroded = binary_erosion(water, iterations=rad)
        fringe = water & (~eroded)
        if fringe.sum() > 40:
            q_thr = float(np.quantile(drain_score[fringe], 0.20))
            rec = fringe & (drain_score >= q_thr)
            dry_med = np.median(s2[:, dry], axis=1).astype(np.float32)
            dry_std = np.clip(np.std(s2[:, dry], axis=1).astype(np.float32), 0.003, 0.04)
            s2_out[:, rec] = np.clip(
                dry_med[:, None] + rng.normal(0.0, 0.45, size=(s2.shape[0], int(rec.sum()))).astype(np.float32) * dry_std[:, None],
                0.0, 1.5,
            )
        return s2_out, s2_vm, cp_out, dt_syn
    elif u < 0.65:
        # Advance on open bare margins only: S2 shows expanded water over dry non-vegetated soil
        dt_syn = float(rng.uniform(2.0, 4.0))
        rad = int(np.clip(round(dt_syn * 1.5), 2, 6))
        dil = binary_dilation(water, iterations=rad)
        margin = dil & dry & (ndvi < 0.22)
        if margin.sum() > 40:
            wat_med = np.median(s2[:, water], axis=1).astype(np.float32)
            wat_std = np.clip(np.std(s2[:, water], axis=1).astype(np.float32), 0.002, 0.03)
            s2_out[:, margin] = np.clip(
                wat_med[:, None] + rng.normal(0.0, 0.45, size=(s2.shape[0], int(margin.sum()))).astype(np.float32) * wat_std[:, None],
                0.0, 1.5,
            )
        return s2_out, s2_vm, cp_out, dt_syn
    else:
        # Consistent lagged S2 (|dt| in [1, 3] d, no recession/advance distortion!)
        dt_syn = float(rng.uniform(1.0, 3.0))
        if rng.random() < 0.25:
            cm = generate_synthetic_cloud_mask(s2.shape[1], s2.shape[2], rng)
            cp_out = np.maximum(cp_out, cm * 0.65)
        return s2_out, s2_vm, cp_out, dt_syn


class HandLabeledV5bDataset(Dataset):
    """Fastcache dataset including `ndvi_pre, beta0_VV, A_VV, z_VH` for M4b training/eval."""

    def __init__(self, split: str = "train", augment: bool = False):
        self.split = split
        self.augment = augment
        cat = pd.read_csv(PROC_V2_DIR / "chip_catalog_v2.csv")
        self.chip_ids = cat[cat["split"] == split]["chip_id"].astype(str).tolist()
        self.base_dir = FASTCACHE_V5_DIR / "handlabeled"
        self.aux_dir = AUX_CACHE_DIR

    def __len__(self) -> int:
        return len(self.chip_ids)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        cid = self.chip_ids[idx]
        d = torch.load(self.base_dir / f"{cid}.pt", map_location="cpu", weights_only=False)
        a = torch.load(self.aux_dir / f"{cid}.pt", map_location="cpu", weights_only=False)

        x_sar = d["x_harm10"].float()
        s1 = d["s1"].float()
        s2 = d["s2"].float()
        s2_vm = d["s2_valid_mask"].clone()
        s2_cp = d["s2_cloud_prob"].float()
        lbl = d["label"].long()
        jrc = d["jrc_perm_water"].clone()
        s_arid = d["S_arid_playa"].float()
        log1p_n = d["log1p_n_obs"].float()
        sig_vv = d["sigma_tilde_VV"].float()
        z_vv = d["z_VV"].float()
        elev = d["elev_m"].float()
        hand = d["hand_m"].float()
        slope = d["slope_deg"].float()
        ndvi = a["ndvi_pre"].float()
        b0_vv = a["beta0_VV"].float()
        a_vv = a["A_VV"].float()
        z_vh = a["z_VH"].float()
        abs_dt = abs(float(d["delta_t_s2_s1_d"]))

        use_precomp = not self.augment
        if self.augment:
            rng = np.random.default_rng()
            k_rot = int(rng.integers(0, 4))
            hf = bool(rng.random() < 0.5)
            vf = bool(rng.random() < 0.5)

            def _g(t: torch.Tensor) -> torch.Tensor:
                if k_rot > 0: t = torch.rot90(t, k=k_rot, dims=(-2, -1))
                if hf: t = torch.flip(t, dims=(-1,))
                if vf: t = torch.flip(t, dims=(-2,))
                return t.contiguous()

            x_sar, s1 = _g(x_sar), _g(s1)
            s2, s2_vm, s2_cp = _g(s2), _g(s2_vm), _g(s2_cp)
            lbl, jrc = _g(lbl), _g(jrc)
            s_arid, log1p_n, sig_vv, z_vv = _g(s_arid), _g(log1p_n), _g(sig_vv), _g(z_vv)
            elev, hand, slope = _g(elev), _g(hand), _g(slope)
            ndvi, b0_vv, a_vv, z_vh = _g(ndvi), _g(b0_vv), _g(a_vv), _g(z_vh)

            # Apply asymmetric lag simulation on 80% of training chips so async_head sees rich lag pairs
            if float(rng.random()) < 0.80:
                s2_np, vm_np, cp_np, dt_syn = _apply_asymmetric_lag_pair(
                    s2.numpy(), s2_vm.numpy(), s2_cp.numpy(), lbl.numpy(), hand.numpy(), slope.numpy(), ndvi.numpy(), rng
                )
                if dt_syn > 0.0:
                    s2 = torch.from_numpy(s2_np)
                    s2_vm = torch.from_numpy(vm_np)
                    s2_cp = torch.from_numpy(cp_np)
                    abs_dt = dt_syn

        item: Dict[str, Any] = {
            "chip_id": cid,
            "event": d["event"],
            "x_sar": x_sar,
            "s1": s1,
            "s2": s2,
            "s2_valid_mask": s2_vm,
            "s2_cloud_prob": s2_cp,
            "label": lbl,
            "jrc_perm_water": jrc,
            "S_arid_playa": s_arid.unsqueeze(0),
            "log1p_n_obs": log1p_n.unsqueeze(0),
            "sigma_tilde_VV": sig_vv.unsqueeze(0),
            "z_VV": z_vv.unsqueeze(0),
            "z_VH": z_vh.unsqueeze(0),
            "beta0_VV": b0_vv.unsqueeze(0),
            "A_VV": a_vv.unsqueeze(0),
            "ndvi_pre": ndvi.unsqueeze(0),
            "elev_m": elev.unsqueeze(0),
            "hand_m": hand.unsqueeze(0),
            "slope_deg": slope.unsqueeze(0),
            "abs_dt_days": torch.tensor(abs_dt, dtype=torch.float32),
        }
        if use_precomp:
            item["dag_soft_assign_9"] = d["dag_soft_assign_9"].float()
            item["dag_mask"] = d["dag_mask"]
            item["dag_m_stab"] = d["dag_m_stab"].float()
            item["dag_node_z"] = d["dag_node_z"].float()
            item["dag_node_hand"] = d["dag_node_hand"].float()
        return item


def _move(b: Dict[str, Any], dev: torch.device) -> Dict[str, Any]:
    return {k: (v.to(dev, non_blocking=True) if isinstance(v, torch.Tensor) else v) for k, v in b.items()}


def verify_m4b_invariants(model: HydroFloodNetV5b, device: torch.device) -> Dict[str, Any]:
    bn = [n for n, m in model.named_modules() if isinstance(m, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d, torch.nn.BatchNorm3d))]
    assert len(bn) == 0, f"Forbidden BatchNorm: {bn}"
    model.eval()
    B, H, W = 2, 128, 128
    base = {
        "x_sar": torch.randn(B, 10, H, W, device=device),
        "s1": torch.randn(B, 2, H, W, device=device) * 4.0 - 12.0,
        "S_arid_playa": torch.rand(B, 1, H, W, device=device) * 0.2,
        "log1p_n_obs": torch.full((B, 1, H, W), 4.0, device=device),
        "sigma_tilde_VV": torch.full((B, 1, H, W), 1.8, device=device),
        "z_VV": torch.randn(B, 1, H, W, device=device),
        "z_VH": torch.randn(B, 1, H, W, device=device),
        "beta0_VV": torch.full((B, 1, H, W), -13.0, device=device),
        "A_VV": torch.full((B, 1, H, W), 1.2, device=device),
        "ndvi_pre": torch.full((B, 1, H, W), 0.35, device=device),
        "elev_m": torch.rand(B, 1, H, W, device=device) * 40.0 + 10.0,
        "hand_m": torch.rand(B, 1, H, W, device=device) * 10.0,
        "slope_deg": torch.rand(B, 1, H, W, device=device) * 2.0 + 0.5,
        "abs_dt_days": torch.zeros(B, device=device),
    }
    b_v0 = dict(base, s2=torch.randn(B, 13, H, W, device=device), s2_valid_mask=torch.zeros(B, H, W, device=device), s2_cloud_prob=torch.ones(B, H, W, device=device))
    b_dt0 = dict(base, s2=torch.rand(B, 13, H, W, device=device) * 0.3, s2_valid_mask=torch.ones(B, H, W, device=device), s2_cloud_prob=torch.zeros(B, H, W, device=device))
    with torch.no_grad():
        # 1. CUDA within-call bit-exact v_opt=0 short-circuit (avoids CUDA scatter_add_ atomic order jitter across calls)
        out_v0_32 = model.forward_batch(b_v0, force_s1_only=False)
        d32_cuda = float((out_v0_32["logits"] - out_v0_32["sar_logits"]).abs().max().item())
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out_v0_16 = model.forward_batch(b_v0, force_s1_only=False)
        d16_cuda = float((out_v0_16["logits"] - out_v0_16["sar_logits"]).abs().max().item())
        g0 = float(model.forward_batch(b_dt0, force_s1_only=False)["diagnostics"]["g_async_mean"].item())

        # 2. Deterministic CPU cross-call bit-exact check (force_s1_only=True vs force_s1_only=False with v_opt=0)
        model_cpu = model.to("cpu")
        base_cpu = {k: (v.to("cpu") if isinstance(v, torch.Tensor) else v) for k, v in base.items()}
        bv0_cpu = {k: (v.to("cpu") if isinstance(v, torch.Tensor) else v) for k, v in b_v0.items()}
        c1_32 = model_cpu.forward_batch(base_cpu, force_s1_only=True)["logits"]
        c2_32 = model_cpu.forward_batch(bv0_cpu, force_s1_only=False)["logits"]
        d32_cpu = float((c1_32 - c2_32).abs().max().item())
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            c1_16 = model_cpu.forward_batch(base_cpu, force_s1_only=True)["logits"]
            c2_16 = model_cpu.forward_batch(bv0_cpu, force_s1_only=False)["logits"]
        d16_cpu = float((c1_16 - c2_16).abs().max().item())
        model.to(device)

    assert d32_cuda == 0.0 and d16_cuda == 0.0 and d32_cpu == 0.0 and d16_cpu == 0.0 and abs(g0 - 1.0) < 1e-6, (
        f"Invariant fail: d32_cuda={d32_cuda}, d16_cuda={d16_cuda}, d32_cpu={d32_cpu}, d16_cpu={d16_cpu}, g0={g0}"
    )
    return {"bn": 0, "v_opt0_fp32": d32_cpu, "v_opt0_bf16": d16_cpu, "g_async_dt0": g0}


def train_m4b_seed(seed: int, epochs: int, device: torch.device) -> Dict[str, Any]:
    seed_everything(seed)
    t0 = time.perf_counter()
    m3_ckpt = CKPT_V5_DIR / f"M3_Harmonic_EdgeDAG_FFT_seed{seed}.pt"
    out_ckpt = CKPT_V5_DIR / f"M4b_HydroFloodNet_V5_seed{seed}.pt"

    model = HydroFloodNetV5b(alpha_arid_phys=6.5, use_arid_phys_prior=True, use_async_head=True, pretrained=False).to(device)
    model.load_frozen_m3_weights(str(m3_ckpt))

    # Verify ONLY async_head parameters are trainable!
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_train_params = sum(p.numel() for p in trainable)
    assert model.async_head is not None and n_train_params == sum(p.numel() for p in model.async_head.parameters())
    inv = verify_m4b_invariants(model, device)
    print(f"\n[V5-3b][M4b|s{seed}] Frozen M3 loaded | trainable async_head={n_train_params:,} params | invariants={inv}", flush=True)

    ds_tr = HandLabeledV5bDataset(split="train", augment=True)
    ds_va = HandLabeledV5bDataset(split="val", augment=False)
    tr_loader = DataLoader(ds_tr, batch_size=8, shuffle=True, num_workers=4, pin_memory=True, drop_last=True, persistent_workers=True)
    va_loader = DataLoader(ds_va, batch_size=6, shuffle=False, num_workers=4, pin_memory=True)

    opt = torch.optim.AdamW(trainable, lr=5e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)

    # Epoch 0 baseline on HL_Val_58
    v0_s1 = eval_val58_temp_iou(model, va_loader, device, force_s1_only=True)["temp_iou"]
    v0_mm = eval_val58_temp_iou(model, va_loader, device, force_s1_only=False)["temp_iou"]
    print(f"  [M4b|s{seed}] Ep 0 (Frozen M3 + AridPrior init) | Val58 S1={v0_s1:.4f} MM={v0_mm:.4f}", flush=True)

    best_mm = -1.0
    best_ep = 0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    for ep in range(1, epochs + 1):
        model.base_m3.eval()
        model.async_head.train()
        ep_loss = 0.0
        nb = 0
        for batch in tr_loader:
            b = _move(batch, device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model.forward_batch(b, force_s1_only=False, include_teacher=False)
                loss = masked_bce_dice_loss(out["logits"], b["label"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 2.0)
            opt.step()
            ep_loss += float(loss.item())
            nb += 1
        sched.step()

        v_mm = eval_val58_temp_iou(model, va_loader, device, force_s1_only=False)["temp_iou"]
        imp = v_mm >= best_mm
        if imp:
            best_mm, best_ep = v_mm, ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"  [M4b|s{seed}] Ep {ep:2d}/{epochs} | loss={ep_loss/max(nb,1):.4f} | Val58 MM={v_mm:.4f}{'*' if imp else ''}", flush=True)

    model.load_state_dict(best_state)
    verify_m4b_invariants(model, device)

    # Re-fit scalar temperatures strictly on HL_Val_58 via L-BFGS
    t_s1 = fit_scalar_temperature_val58(model, va_loader, device, force_s1_only=True)
    t_mm = fit_scalar_temperature_val58(model, va_loader, device, force_s1_only=False)
    v_s1_final = eval_val58_temp_iou(model, va_loader, device, force_s1_only=True)["temp_iou"]
    v_mm_final = eval_val58_temp_iou(model, va_loader, device, force_s1_only=False)["temp_iou"]

    n_total = sum(p.numel() for p in model.parameters())
    n_inf = sum(p.numel() for n, p in model.named_parameters() if "teacher_head." not in n and "sar_distill_proj." not in n)
    meta = {
        "model_name": "M4b_HydroFloodNet_V5",
        "seed": seed,
        "parent_m3_ckpt": str(m3_ckpt.relative_to(WORKSPACE_ROOT)),
        "alpha_arid_phys": 6.5,
        "n_trainable_async_params": n_train_params,
        "n_params_total": n_total,
        "n_params_inference": n_inf,
        "best_epoch": best_ep,
        "best_val58_s1_temp_iou": round(v_s1_final, 5),
        "best_val58_mm_temp_iou": round(v_mm_final, 5),
        "T_s1": t_s1,
        "T_mm": t_mm,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "saved_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    tmp = out_ckpt.with_suffix(".pt.tmp")
    torch.save({"model_state": best_state, "meta": meta, "calibrated": True}, tmp)
    os.replace(tmp, out_ckpt)
    print(f"  [SAVED] {out_ckpt.name} | Val58 S1={v_s1_final:.4f} MM={v_mm_final:.4f} T=({t_s1:.3f},{t_mm:.3f}) | {meta['elapsed_s']}s", flush=True)

    del model, opt, sched, tr_loader, va_loader
    gc.collect()
    torch.cuda.empty_cache()
    return meta


# ---------------------------------------------------------------------------
# Freeze Pre-E9 Manifest & Zero-Drift Multi-Tier Evaluation for M4b (+ M3_AridPrior)
# ---------------------------------------------------------------------------

def freeze_pre_e9_manifest() -> Dict[str, Any]:
    assert_hygiene("PRE_E9_FREEZE")
    base_man = json.loads(MANIFEST_3A_JSON.read_text(encoding="utf-8"))
    man = json.loads(json.dumps(base_man))
    man["schema_version"] = "v5_pre_e9_freeze_v2_with_m4b"
    man["frozen_utc"] = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    seed_map = {}
    for s in SEEDS:
        p = CKPT_V5_DIR / f"M4b_HydroFloodNet_V5_seed{s}.pt"
        ck = torch.load(p, map_location="cpu", weights_only=False)
        meta = ck["meta"]
        seed_map[str(s)] = {
            "checkpoint_path": str(p.relative_to(WORKSPACE_ROOT)),
            "sha256": sha256_file(p),
            "size_bytes": p.stat().st_size,
            "n_params_total": int(meta["n_params_total"]),
            "n_params_inference": int(meta["n_params_inference"]),
            "best_epoch": int(meta["best_epoch"]),
            "val58_s1_temp_iou": float(meta["best_val58_s1_temp_iou"]),
            "val58_mm_temp_iou": float(meta["best_val58_mm_temp_iou"]),
            "T_s1": float(meta["T_s1"]),
            "T_mm": float(meta["T_mm"]),
        }
    man["deep_models"]["M4b_HydroFloodNet_V5"] = {
        "spec": {
            "family": "v5b_ours",
            "parent": "M3_Harmonic_EdgeDAG_FFT (frozen)",
            "alpha_arid_phys": 6.5,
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
def predict_m4b_tiled(
    model: HydroFloodNetV5b,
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


def eval_m4b_all_tiers(manifest: Dict[str, Any], device: torch.device) -> None:
    print("\n=== Evaluating Frozen M4b_HydroFloodNet_V5 Across OOD-113, E7, W2W E8 & Dry_Control_16 ===", flush=True)
    # Load all 3 frozen M4b seeds with SHA-256 verification
    models_s = {}
    for s in SEEDS:
        sblk = manifest["deep_models"]["M4b_HydroFloodNet_V5"]["seeds"][str(s)]
        p = WORKSPACE_ROOT / sblk["checkpoint_path"]
        assert sha256_file(p) == sblk["sha256"]
        m = HydroFloodNetV5b(alpha_arid_phys=6.5, use_arid_phys_prior=True, use_async_head=True, pretrained=False).to(device)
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
                    "model": "M4b_HydroFloodNet_V5", "seed": s, "mode": mode, "chip_id": d["chip_id"], "event": d["event"],
                    "tmp_tp": f_tp, "tmp_fp": f_fp, "tmp_fn": f_fn, "tmp_tn": f_tn,
                    "tot_tp": t_tp, "tot_fp": t_fp, "tot_fn": t_fn, "tot_tn": t_tn,
                    "b10_bp_hit": bf[1]["bp_hit"], "b10_bp_tot": bf[1]["bp_tot"], "b10_bg_hit": bf[1]["bg_hit"], "b10_bg_tot": bf[1]["bg_tot"], "b10_bi": bf[1]["biou_inter"], "b10_bu": bf[1]["biou_union"],
                    "b20_bp_hit": bf[2]["bp_hit"], "b20_bp_tot": bf[2]["bp_tot"], "b20_bg_hit": bf[2]["bg_hit"], "b20_bg_tot": bf[2]["bg_tot"], "b20_bi": bf[2]["biou_inter"], "b20_bu": bf[2]["biou_union"],
                    "dark_fp": int((pred & dark_neg).sum()), "dark_tot": int(dark_neg.sum()),
                    "ece_tmp": ece, "brier_tmp": brier,
                })
    df_ood_c = pd.DataFrame(ood_rows)
    df_ood_c.to_csv(TABLES_DIR / "v5_06b_m4b_ood113_per_chip.csv", index=False)

    # Summarize OOD-113
    ood_sum = {}
    for mode, mg in df_ood_c.groupby("mode"):
        ious, evms, bf10s, eces, dfprs = [], [], [], [], []
        for s, g in mg.groupby("seed"):
            ious.append(_iou(g["tmp_tp"].sum(), g["tmp_fp"].sum(), g["tmp_fn"].sum()))
            evms.append(float(np.mean([_iou(eg["tmp_tp"].sum(), eg["tmp_fp"].sum(), eg["tmp_fn"].sum()) for _, eg in g.groupby("event")])))
            bf10s.append(finalize_boundary_metrics({"bp_hit": int(g["b10_bp_hit"].sum()), "bp_tot": int(g["b10_bp_tot"].sum()), "bg_hit": int(g["b10_bg_hit"].sum()), "bg_tot": int(g["b10_bg_tot"].sum()), "biou_inter": int(g["b10_bi"].sum()), "biou_union": int(g["b10_bu"].sum())})["boundary_f1"])
            eces.append(float(g["ece_tmp"].mean()))
            dfprs.append(float(g["dark_fp"].sum()) / float(max(g["dark_tot"].sum(), 1)))
        ev_tbl = mg.groupby("event")[["tmp_tp", "tmp_fp", "tmp_fn"]].sum()
        ev_tbl["iou"] = ev_tbl["tmp_tp"] / (ev_tbl["tmp_tp"] + ev_tbl["tmp_fp"] + ev_tbl["tmp_fn"])
        ood_sum[mode] = {
            "pooled_temp_iou": round(float(np.mean(ious)), 5), "pooled_std": round(float(np.std(ious, ddof=1)), 5),
            "event_macro_iou": round(float(np.mean(evms)), 5), "bf1_10m": round(float(np.mean(bf10s)), 5),
            "ece": round(float(np.mean(eces)), 5), "dark_sand_fpr": round(float(np.mean(dfprs)), 5),
            "per_event": {k: round(float(v), 4) for k, v in ev_tbl["iou"].items()},
        }
    print("  [M4b OOD-113]:", json.dumps(ood_sum, indent=2), flush=True)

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
                prob = predict_m4b_tiled(model, z2["s1_post"], z2["s2_post"], z2["s2_valid_mask"], z2["s2_cloud_prob"], z2["covariates_v2"], z5, abs_dt, device, fs1, temp)
                jrc80 = z2["jrc_occ"] >= 80
                pred_tot = prob >= 0.50
                pred_tmp = pred_tot & (~jrc80)
                v_tmp = (z2["emsr_label"] >= 0) & (~jrc80)
                y_tmp = z2["emsr_label"] == 1
                f_tp, f_fp, f_fn, f_tn = _conf_counts(pred_tmp, y_tmp, v_tmp)
                bf = compute_boundary_counts_for_chip(pred_tmp, y_tmp, v_tmp, tolerances=(1, 2))
                ece, _ = _ece_and_brier(prob, y_tmp, v_tmp)
                e7_rows.append({
                    "model": "M4b_HydroFloodNet_V5", "seed": s, "mode": mode, "event_id": eid, "is_non_s2": is_non_s2,
                    "tmp_tp": f_tp, "tmp_fp": f_fp, "tmp_fn": f_fn, "tmp_tn": f_tn,
                    "temp_iou": _iou(f_tp, f_fp, f_fn),
                    "bf1_10m": finalize_boundary_metrics(bf[1])["boundary_f1"],
                    "ece_tmp": ece,
                })
    df_e7 = pd.DataFrame(e7_rows)
    df_e7.to_csv(TABLES_DIR / "v5_06b_m4b_e7_per_event.csv", index=False)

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
                prob = predict_m4b_tiled(model, z2["s1_post"], z2["s2_post"], z2["s2_valid_mask"], z2["s2_cloud_prob"], z2["covariates_v2"], z5, abs_dt, device, fs1, temp, batch_size=8)
                pred = (prob >= 0.50) & (~jrc_perm)
                for dom_name, dom_mask in [("full_scene", ref_valid), ("gfm_valid", ref_valid & (~gfm_excl)), ("gfm_excluded", ref_valid & gfm_excl)]:
                    if dom_mask.sum() < 100: continue
                    tp, fp, fn, _ = _conf_counts(pred, y_ref, dom_mask)
                    pfpr = float((pred & low_playa_neg & dom_mask).sum()) / float(max((low_playa_neg & dom_mask).sum(), 1)) if low_playa_neg.any() else float("nan")
                    w2w_rows.append({"site_id": site_id, "domain": dom_name, "model": "M4b_HydroFloodNet_V5", "mode": mode, "seed": s, "temp_iou": _iou(tp, fp, fn), "playa_fpr": pfpr})
    df_w2w = pd.DataFrame(w2w_rows)
    df_w2w.to_csv(TABLES_DIR / "v5_06b_m4b_w2w_per_seed.csv", index=False)

    # --- 4. Dry_Control_16 (with exact pre-flood ndvi_pre from source_path @ rc0!) ---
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
                dry_rows.append({"model": "M4b_HydroFloodNet_V5", "seed": s, "mode": mode, "scene_id": sid, "stratum": stratum, "dry_fpr": fpr})

    df_dry = pd.DataFrame(dry_rows)
    df_dry.to_csv(TABLES_DIR / "v5_06b_m4b_dry16_per_scene.csv", index=False)

    # Print crisp summaries
    print("\n=== M4b External E7 Per-Event Temp IoU ===")
    print(df_e7.groupby(["mode", "event_id"])["temp_iou"].mean().unstack().round(4).to_string())
    for mode, g in df_e7.groupby("mode"):
        all8 = g.groupby(["seed", "event_id"])["temp_iou"].mean().groupby("seed").mean()
        ns2 = g[g["is_non_s2"]].groupby(["seed", "event_id"])["temp_iou"].mean().groupby("seed").mean()
        bf10 = g.groupby(["seed", "event_id"])["bf1_10m"].mean().groupby("seed").mean()
        print(f"  [M4b E7 {mode:20s}] ALL-8={all8.mean():.4f}+/-{all8.std():.4f} | Non-S2-7={ns2.mean():.4f}+/-{ns2.std():.4f} | BF1_10m={bf10.mean():.4f}")

    print("\n=== M4b W2W E8 Summary ===")
    print(df_w2w.groupby(["site_id", "domain", "mode"])[["temp_iou", "playa_fpr"]].mean().round(4).to_string())

    print("\n=== M4b Dry_Control_16 Summary ===")
    d_avg = df_dry.groupby(["mode", "scene_id", "stratum"], as_index=False)["dry_fpr"].mean()
    for mode, g in d_avg.groupby("mode"):
        st_s = g.groupby("stratum")["dry_fpr"].mean().to_dict()
        print(f"  [M4b Dry16 {mode:20s}] All16 mean={g['dry_fpr'].mean():.4%} max={g['dry_fpr'].max():.4%} | " + " ".join(f"{k}={v:.4%}" for k, v in st_s.items()))


def eval_arid_prior_parity(manifest: Dict[str, Any], device: torch.device) -> None:
    """Quick diagnostic parity check for M2_AridPrior & M3_AridPrior (no async_head) across OOD-113, E7, W2W Morocco, Dry16."""
    print("\n=== Diagnostic Parity Check: M2_AridPrior & M3_AridPrior (alpha_arid_phys=6.5, no async_head) ===", flush=True)
    ds_ood = HandLabeledV5bDataset(split="test", augment=False)
    lin = pd.read_csv(TABLES_DIR / "v4_3_e7_lineage.csv")
    spec_by_id = {sp["scene_id"]: sp for sp in DRY_CONTROL_16_SPECS}

    # Preload W2W Morocco once
    with np.load(W2W_V2_DIR / "W2W_Arid_Morocco_2024.npz") as zv2, np.load(PROC_V5_DIR / "wall_to_wall" / "W2W_Arid_Morocco_2024.npz") as zv5:
        mor_z2 = {k: zv2[k] for k in ["s1_post", "s2_post", "s2_valid_mask", "s2_cloud_prob", "covariates_v2", "s1_valid_mask", "s2_ref_water", "gfm_exclusion_mask", "jrc_perm_water"]}
        mor_z5 = {k: zv5[k] for k in ["z_VV", "z_VH", "delta_VV_harm", "beta0_VV", "A_VV", "sigma_tilde_VV", "n_obs_same", "S_arid_playa", "cold_start_flag"]}
    mor_jrc = mor_z2["jrc_perm_water"] > 0
    mor_ref_valid = (mor_z2["s2_ref_water"] >= 0) & (mor_z2["s1_valid_mask"] > 0) & (~mor_jrc)
    mor_y = mor_z2["s2_ref_water"] == 1
    mor_gfm_v = mor_ref_valid & (~(mor_z2["gfm_exclusion_mask"] > 0))
    mor_playa_neg = mor_ref_valid & (~mor_y) & (mor_z2["covariates_v2"][COV_V2_IDX["hand_m"]] <= 10.0) & (mor_z2["covariates_v2"][COV_V2_IDX["wc_bare_sparse"]] > 0.5)

    parity_rows = []
    for diag_name, base_key, use_fft in [
        ("M2_AridPrior", "M2_Harmonic_EdgeDAG", False),
        ("M3_AridPrior", "M3_Harmonic_EdgeDAG_FFT", True),
    ]:
        # Load 3 frozen base seeds
        m_seeds = {}
        for s in SEEDS:
            sblk = manifest["deep_models"][base_key]["seeds"][str(s)]
            p = WORKSPACE_ROOT / sblk["checkpoint_path"]
            m = HydroFloodNetV5b(alpha_arid_phys=6.5, use_arid_phys_prior=True, use_async_head=False, use_fft=use_fft, pretrained=False).to(device)
            m.load_frozen_m3_weights(str(p))
            m.eval()
            m_seeds[s] = (m, sblk)

        for mode, fs1 in [("s1_only", True), ("s1_s2_cloud_filtered", False)]:
            t_key = "T_s1" if fs1 else "T_mm"
            # OOD-113
            ood_ious, ood_eces = [], []
            for s in SEEDS:
                m, sblk = m_seeds[s]
                tp = fp = fn = 0
                eces = []
                for idx in range(len(ds_ood)):
                    d = ds_ood[idx]
                    b = {k: (v.unsqueeze(0).to(device) if isinstance(v, torch.Tensor) else v) for k, v in d.items()}
                    if not fs1:
                        s2_c, vm_c, cp_c = _prep_clear_s2_tile(d["s2"].numpy(), d["s2_valid_mask"].numpy(), d["s2_cloud_prob"].numpy())
                        b["s2"] = torch.from_numpy(s2_c).unsqueeze(0).to(device)
                        b["s2_valid_mask"] = torch.from_numpy(vm_c).unsqueeze(0).to(device)
                        b["s2_cloud_prob"] = torch.from_numpy(cp_c).unsqueeze(0).to(device)
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        out = m.forward_batch(b, force_s1_only=fs1, include_teacher=False)
                    prob = torch.sigmoid(out["logits"].float() / float(sblk[t_key]))[0, 0].cpu().numpy()
                    y = d["label"].numpy()
                    v_tmp = (y >= 0) & (~(d["jrc_perm_water"].numpy() > 0))
                    c_tp, c_fp, c_fn, _ = _conf_counts(prob >= 0.50, y == 1, v_tmp)
                    tp += c_tp; fp += c_fp; fn += c_fn
                    e_c, _ = _ece_and_brier(prob, y == 1, v_tmp)
                    eces.append(e_c)
                ood_ious.append(_iou(tp, fp, fn))
                ood_eces.append(float(np.mean(eces)))

            # E7 (all 8)
            e7_all, e7_ns2 = [], []
            for s in SEEDS:
                m, sblk = m_seeds[s]
                ev_a, ev_n = [], []
                for _, r in lin.iterrows():
                    eid = str(r["event_id"])
                    with np.load(EXT_E7_V2_DIR / f"{eid}.npz") as zv2, np.load(PROC_V5_DIR / "external_e7" / f"{eid}.npz") as zv5:
                        z2 = {k: zv2[k] for k in ["s1_post", "s2_post", "s2_valid_mask", "s2_cloud_prob", "covariates_v2", "emsr_label", "jrc_occ"]}
                        z5 = {k: zv5[k] for k in ["z_VV", "z_VH", "delta_VV_harm", "beta0_VV", "A_VV", "sigma_tilde_VV", "n_obs_same", "S_arid_playa", "cold_start_flag"]}
                    prob = predict_m4b_tiled(m, z2["s1_post"], z2["s2_post"], z2["s2_valid_mask"], z2["s2_cloud_prob"], z2["covariates_v2"], z5, abs(float(r["s2_minus_s1_days"])), device, fs1, sblk[t_key])
                    jrc80 = z2["jrc_occ"] >= 80
                    v_tmp = (z2["emsr_label"] >= 0) & (~jrc80)
                    c_tp, c_fp, c_fn, _ = _conf_counts((prob >= 0.50) & (~jrc80), z2["emsr_label"] == 1, v_tmp)
                    v_iou = _iou(c_tp, c_fp, c_fn)
                    ev_a.append(v_iou)
                    if eid != "E7_Cameroon_EMSR772":
                        ev_n.append(v_iou)
                e7_all.append(float(np.mean(ev_a)))
                e7_ns2.append(float(np.mean(ev_n)))

            # W2W Morocco
            mor_ious, mor_fprs = [], []
            for s in SEEDS:
                m, sblk = m_seeds[s]
                prob = predict_m4b_tiled(m, mor_z2["s1_post"], mor_z2["s2_post"], mor_z2["s2_valid_mask"], mor_z2["s2_cloud_prob"], mor_z2["covariates_v2"], mor_z5, 0.0, device, fs1, sblk[t_key], batch_size=8)
                pred = (prob >= 0.50) & (~mor_jrc)
                c_tp, c_fp, c_fn, _ = _conf_counts(pred, mor_y, mor_gfm_v)
                mor_ious.append(_iou(c_tp, c_fp, c_fn))
                mor_fprs.append(float((pred & mor_playa_neg & mor_gfm_v).sum()) / float(max((mor_playa_neg & mor_gfm_v).sum(), 1)))

            # Dry_Control_16
            dry_all, dry_arid = [], []
            for p in sorted((PROC_V5_DIR / "dry_control_16").glob("*.npz")):
                sid = p.stem
                sp = spec_by_id[sid]
                r0, c0 = int(sp["rc0"][0]), int(sp["rc0"][1])
                with np.load(WORKSPACE_ROOT / sp["source_path"]) as zsrc:
                    ndvi_pre = zsrc["covariates_v2"][COV_V2_IDX["ndvi_pre"], r0 : r0 + 512, c0 : c0 + 512].astype(np.float32)
                with np.load(p) as d, np.load(PROC_V5_DIR / "dag_cache" / "dry_control_16" / f"{sid}_dag.npz") as zd:
                    x_sar = build_v5_sar_10ch_np(d["s1_post"], d["z_VV"], d["z_VH"], d["delta_VV_harm"], d["beta0_VV"], d["A_VV"], d["sigma_tilde_VV"], d["s1_angle"], d["hand_m"], d["slope_deg"], d["upa_km2"], cold_start=bool(int(d["cold_start_flag"])))
                    valid_dry = d["label_temp_flood"] == 0
                    jrc = d["jrc_perm_water"]
                    stratum = str(d["stratum"])
                    b = {
                        "x_sar": torch.from_numpy(x_sar).unsqueeze(0).to(device),
                        "s1": torch.from_numpy(d["s1_post"]).unsqueeze(0).to(device),
                        "S_arid_playa": torch.from_numpy(d["S_arid_playa"]).view(1, 1, 512, 512).to(device),
                        "log1p_n_obs": torch.from_numpy(np.log1p(d["n_obs_same"].astype(np.float32))).view(1, 1, 512, 512).to(device),
                        "sigma_tilde_VV": torch.from_numpy(d["sigma_tilde_VV"]).view(1, 1, 512, 512).to(device),
                        "z_VV": torch.from_numpy(d["z_VV"]).view(1, 1, 512, 512).to(device),
                        "z_VH": torch.from_numpy(d["z_VH"]).view(1, 1, 512, 512).to(device),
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
                    if not fs1:
                        s2_c, vm_c, cp_c = _prep_clear_s2_tile(d["s2_post"], d["s2_valid_mask"], d["s2_cloud_prob"])
                        b["s2"] = torch.from_numpy(s2_c).unsqueeze(0).to(device)
                        b["s2_valid_mask"] = torch.from_numpy(vm_c).unsqueeze(0).to(device)
                        b["s2_cloud_prob"] = torch.from_numpy(cp_c).unsqueeze(0).to(device)
                sfprs = []
                for s in SEEDS:
                    m, sblk = m_seeds[s]
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        out = m.forward_batch(b, force_s1_only=fs1, include_teacher=False)
                    pred = (torch.sigmoid(out["logits"].float() / float(sblk[t_key]))[0, 0].cpu().numpy() >= 0.50) & (jrc == 0)
                    sfprs.append(float((pred & valid_dry).sum()) / float(max(valid_dry.sum(), 1)))
                dry_all.append(float(np.mean(sfprs)))
                if stratum == "hyper_arid_playa":
                    dry_arid.append(float(np.mean(sfprs)))

            row = {
                "model": diag_name, "mode": mode,
                "ood113_temp_iou": round(float(np.mean(ood_ious)), 5),
                "ood113_ece": round(float(np.mean(ood_eces)), 5),
                "e7_all8_macro_iou": round(float(np.mean(e7_all)), 5),
                "e7_non_s2_7_macro_iou": round(float(np.mean(e7_ns2)), 5),
                "w2w_morocco_gfm_valid": round(float(np.mean(mor_ious)), 5),
                "w2w_morocco_playa_fpr": round(float(np.mean(mor_fprs)), 5),
                "dry16_mean_fpr": round(float(np.mean(dry_all)), 5),
                "dry16_arid_fpr": round(float(np.mean(dry_arid)), 5),
            }
            parity_rows.append(row)
            print(f"  [{diag_name:12s}|{mode:20s}] OOD={row['ood113_temp_iou']:.4f} E7_All8={row['e7_all8_macro_iou']:.4f} E7_NS2={row['e7_non_s2_7_macro_iou']:.4f} Mor={row['w2w_morocco_gfm_valid']:.4f} MorPFPR={row['w2w_morocco_playa_fpr']:.4f} Dry16={row['dry16_mean_fpr']:.4%} DryArid={row['dry16_arid_fpr']:.4%}", flush=True)

    pd.DataFrame(parity_rows).to_csv(TABLES_DIR / "v5_06b_arid_prior_parity.csv", index=False)


def main() -> None:
    assert_hygiene("START")
    if not MANIFEST_3A_JSON.exists():
        shutil.copy2(TABLES_DIR / "v5_frozen_models_manifest.json", MANIFEST_3A_JSON)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_rows = []
    for s in SEEDS:
        t_rows.append(train_m4b_seed(seed=s, epochs=8, device=device))
    pd.DataFrame(t_rows).to_csv(TABLES_DIR / "v5_06b_m4b_train_val58.csv", index=False)

    manifest = freeze_pre_e9_manifest()
    eval_m4b_all_tiers(manifest, device)
    eval_arid_prior_parity(manifest, device)
    assert_hygiene("END")


if __name__ == "__main__":
    main()
