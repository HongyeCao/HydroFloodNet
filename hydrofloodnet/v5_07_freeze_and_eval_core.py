#!/usr/bin/env python3
"""Stage V5-3 Step 4: Pre-E9 Cryptographic Freeze & Unified Multi-Tier Evaluation (OOD-113, E7, W2W, Dry-16).

Strictly uses `python`.
NEVER modifies any V4 checkpoints, tables, figures, or deliverables.
Asserts 0 bytes of quarantined E9 CEMS events exist on disk BEFORE writing SHA-256 freeze manifest!

Outputs:
  - `outputs/tables/v5_frozen_models_manifest.json`   (SHA-256 of all 27 V5 ckpts + Val-58 temperatures)
  - `outputs/tables/v5_07_ood113_per_chip.csv`
  - `outputs/tables/v5_07_ood113_summary.csv`
  - `outputs/tables/v5_07_ood113_bootstrap_tests.csv` (paired 5,000-bootstrap 95% CIs + Holm-Bonferroni)
  - `outputs/tables/v5_07_e7_per_event.csv`
  - `outputs/tables/v5_07_e7_summary.csv`
  - `outputs/tables/v5_07_w2w_summary.csv`
  - `outputs/tables/v5_07_w2w_latency.csv`
  - `outputs/tables/v5_07_dry16_per_scene.csv`
  - `outputs/tables/v5_07_dry16_summary.csv`
  - `outputs/tables/v5_07_master_comparison_v4_vs_v5.csv`
"""

from __future__ import annotations

import argparse
import datetime as dt
import gc
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from scipy.ndimage import median_filter

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from scripts.models_v2.dataset_v2 import COV_V2_IDX
from scripts.v4_02_eval_p0_04_task_hygiene import build_strict_gfm_valid_mask
from scripts.v4_2_common import (
    compute_boundary_counts_for_chip,
    compute_ece_from_bins,
    finalize_boundary_metrics,
)
from scripts.v4_3_03_eval_external_e7 import load_frozen_model as load_v4_frozen_model
from scripts.v4_3_05_w2w_latency_audit import make_protected_hann_2d
from scripts.v5.models_v5 import (
    V5_MODEL_SPECS,
    build_v5_causal90d_10ch_np,
    build_v5_model,
    build_v5_sar_10ch_np,
    unpack_v5_handlabeled_fastcache,
)
from scripts.v5.models_v5.dataset_v5 import FASTCACHE_V5_DIR

CKPT_V5_DIR = WORKSPACE_ROOT / "outputs" / "checkpoints_v5"
TABLES_DIR = WORKSPACE_ROOT / "outputs" / "tables"
PROC_V2_DIR = WORKSPACE_ROOT / "data" / "processed_v2"
PROC_V5_DIR = WORKSPACE_ROOT / "data" / "processed_v5"
EXT_E7_V2_DIR = WORKSPACE_ROOT / "data" / "external_e7"
W2W_V2_DIR = PROC_V2_DIR / "wall_to_wall"

OUT_FREEZE_JSON = TABLES_DIR / "v5_frozen_models_manifest.json"
V4_FREEZE_JSON = TABLES_DIR / "v4_3_frozen_models_manifest.json"
V4_SNAP_JSON = WORKSPACE_ROOT / "docs" / "v4.7-rse-baseline_snapshot.json"

ALL_V5_MODELS: List[str] = [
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


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# 1. Pre-E9 Cryptographic Freeze & Integrity Assertions
# ---------------------------------------------------------------------------

def freeze_v5_checkpoints(models: List[str], seeds: List[int]) -> Dict[str, Any]:
    # Assert V4 baseline 16/16 hashes untouched
    snap = json.loads(V4_SNAP_JSON.read_text(encoding="utf-8"))
    for rel, info in snap["key_file_hashes"].items():
        assert sha256_file(WORKSPACE_ROOT / rel) == info["sha256"], f"V4 baseline drift in {rel}!"

    # Assert 0 bytes of quarantined E9 exist on disk!
    e9_patterns = ["*E9_*", "*EMSR754*", "*EMSR755*", "*EMSR757*", "*EMSR764*", "*EMSR789*", "*EMSR813*", "*EMSR939*", "*EMSR927*", "*EMSR861*"]
    e9_hits = []
    for pat in e9_patterns:
        e9_hits.extend(list((WORKSPACE_ROOT / "data").rglob(pat)))
    assert len(e9_hits) == 0, f"E9 quarantine violation at freeze time: {e9_hits}"

    deep_models: Dict[str, Any] = {}
    total_ckpts = 0
    for mname in models:
        spec = V5_MODEL_SPECS[mname]
        seed_map = {}
        for s in seeds:
            p = CKPT_V5_DIR / f"{mname}_seed{s}.pt"
            assert p.exists() and p.stat().st_size > 0, f"Missing checkpoint: {p}"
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
            total_ckpts += 1
        deep_models[mname] = {
            "spec": spec,
            "decision_threshold": 0.50,
            "val_calibration_events": ["Pakistan", "Mekong"],
            "seeds": seed_map,
        }

    manifest = {
        "schema_version": "v5_pre_e9_freeze_v1",
        "frozen_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "v4_baseline_16_hashes_verified": True,
        "e9_quarantine_zero_bytes_verified": True,
        "total_frozen_v5_checkpoints": total_ckpts,
        "deep_models": deep_models,
    }
    tmp = OUT_FREEZE_JSON.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    os.replace(tmp, OUT_FREEZE_JSON)
    print(f"[V5-FREEZE] Froze {total_ckpts} V5 checkpoints -> {OUT_FREEZE_JSON.name} (E9=0 bytes, V4=16/16 intact)", flush=True)
    return manifest


def load_v5_frozen_model(model_name: str, seed: int, manifest: Dict[str, Any], device: torch.device) -> Tuple[torch.nn.Module, Dict[str, Any]]:
    sblk = manifest["deep_models"][model_name]["seeds"][str(seed)]
    p = WORKSPACE_ROOT / sblk["checkpoint_path"]
    assert sha256_file(p) == sblk["sha256"], f"SHA-256 mismatch on {p}!"
    model = build_v5_model(model_name, pretrained=False).to(device)
    ck = torch.load(p, map_location=device, weights_only=False)
    model.load_state_dict(ck["model_state"])
    model.eval()
    return model, sblk


# ---------------------------------------------------------------------------
# Shared Metrics Helpers
# ---------------------------------------------------------------------------

def _conf_counts(pred: np.ndarray, y: np.ndarray, valid: np.ndarray) -> Tuple[int, int, int, int]:
    tp = int((pred & y & valid).sum())
    fp = int((pred & (~y) & valid).sum())
    fn = int(((~pred) & y & valid).sum())
    tn = int(((~pred) & (~y) & valid).sum())
    return tp, fp, fn, tn


def _iou(tp: int, fp: int, fn: int) -> float:
    return float(tp) / float(max(tp + fp + fn, 1))


def _f1(tp: int, fp: int, fn: int) -> float:
    return float(2 * tp) / float(max(2 * tp + fp + fn, 1))


def _ece_and_brier(prob: np.ndarray, y: np.ndarray, valid: np.ndarray, n_bins: int = 15) -> Tuple[float, float]:
    if not valid.any():
        return float("nan"), float("nan")
    pv = prob[valid].astype(np.float64)
    yv = y[valid].astype(np.float64)
    brier = float(np.mean((pv - yv) ** 2))
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.clip(np.digitize(pv, edges[1:-1]), 0, n_bins - 1)
    bcnt = np.bincount(bin_ids, minlength=n_bins).astype(np.float64)
    bsum_p = np.bincount(bin_ids, weights=pv, minlength=n_bins).astype(np.float64)
    bsum_y = np.bincount(bin_ids, weights=yv, minlength=n_bins).astype(np.float64)
    ece = float(compute_ece_from_bins(bcnt, bsum_p, bsum_y))
    return ece, brier


def _prep_clear_s2_tile(s2: np.ndarray, s2_vm: np.ndarray, s2_cp: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    clear = (s2_cp < 0.50) & (s2_vm > 0)
    return (
        (s2 * clear[None, :, :].astype(np.float32)).astype(np.float32),
        clear.astype(np.uint8),
        np.where(clear, s2_cp, 1.0).astype(np.float32),
    )


# ---------------------------------------------------------------------------
# 2. Tier 1: HL_OOD_113 Evaluation + Paired 5,000-Bootstrap CIs & Holm p
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_ood113_all(models: List[str], seeds: List[int], manifest: Dict[str, Any], device: torch.device) -> Tuple[pd.DataFrame, pd.DataFrame]:
    print("\n=== Evaluating Tier 1: HL_OOD_113 (113 Chips across Bolivia, Somalia, Spain, Sri-Lanka) ===", flush=True)
    unpack_v5_handlabeled_fastcache(workers=8)
    cat = pd.read_csv(PROC_V2_DIR / "chip_catalog_v2.csv")
    ood_df = cat[cat["split"] == "test"].reset_index(drop=True)
    ood_cids = ood_df["chip_id"].astype(str).tolist()

    # Preload 113 chips into RAM (only ~1.1 GB!) for ultra-fast multi-model evaluation
    chips_ram = []
    for cid in ood_cids:
        d = torch.load(FASTCACHE_V5_DIR / "handlabeled" / f"{cid}.pt", map_location="cpu", weights_only=False)
        with np.load(PROC_V5_DIR / "handlabeled" / f"{cid}.npz") as zv5:
            beta0_vv = zv5["beta0_VV"].astype(np.float32)
        d["beta0_VV_np"] = beta0_vv
        chips_ram.append(d)

    chip_rows: List[Dict[str, Any]] = []
    for mname in models:
        sar_mode = V5_MODEL_SPECS[mname]["sar_mode"]
        for s in seeds:
            model, sblk = load_v5_frozen_model(mname, s, manifest, device)
            for mode, force_s1, temp in [
                ("s1_only", True, sblk["T_s1"]),
                ("s1_s2_cloud_filtered", False, sblk["T_mm"]),
            ]:
                for d in chips_ram:
                    x_sar = (d["x_c90d10"] if sar_mode == "causal90d" else d["x_harm10"]).float().unsqueeze(0).to(device)
                    b: Dict[str, Any] = {
                        "x_sar": x_sar,
                        "s1": d["s1"].float().unsqueeze(0).to(device),
                        "S_arid_playa": d["S_arid_playa"].float().view(1, 1, 512, 512).to(device),
                        "log1p_n_obs": d["log1p_n_obs"].float().view(1, 1, 512, 512).to(device),
                        "sigma_tilde_VV": d["sigma_tilde_VV"].float().view(1, 1, 512, 512).to(device),
                        "z_VV": d["z_VV"].float().view(1, 1, 512, 512).to(device),
                        "elev_m": d["elev_m"].float().view(1, 1, 512, 512).to(device),
                        "hand_m": d["hand_m"].float().view(1, 1, 512, 512).to(device),
                        "slope_deg": d["slope_deg"].float().view(1, 1, 512, 512).to(device),
                        "abs_dt_days": torch.tensor([abs(float(d["delta_t_s2_s1_d"]))], device=device),
                        "dag_soft_assign_9": d["dag_soft_assign_9"].float().unsqueeze(0).to(device),
                        "dag_mask": d["dag_mask"].unsqueeze(0).to(device),
                        "dag_m_stab": d["dag_m_stab"].float().unsqueeze(0).to(device),
                        "dag_node_z": d["dag_node_z"].float().unsqueeze(0).to(device),
                        "dag_node_hand": d["dag_node_hand"].float().unsqueeze(0).to(device),
                    }
                    if not force_s1:
                        s2_c, vm_c, cp_c = _prep_clear_s2_tile(
                            d["s2"].float().numpy(), d["s2_valid_mask"].numpy(), d["s2_cloud_prob"].float().numpy()
                        )
                        b["s2"] = torch.from_numpy(s2_c).unsqueeze(0).to(device)
                        b["s2_valid_mask"] = torch.from_numpy(vm_c).unsqueeze(0).to(device)
                        b["s2_cloud_prob"] = torch.from_numpy(cp_c).unsqueeze(0).to(device)

                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        out = model.forward_batch(b, force_s1_only=force_s1, include_teacher=False)
                    prob = torch.sigmoid(out["logits"].float() / float(temp))[0, 0].cpu().numpy()
                    pred = prob >= 0.50

                    y = d["label"].numpy()
                    jrc = d["jrc_perm_water"].numpy() > 0
                    valid_tot = y >= 0
                    y_pos = y == 1
                    valid_tmp = valid_tot & (~jrc)

                    t_tp, t_fp, t_fn, t_tn = _conf_counts(pred, y_pos, valid_tot)
                    f_tp, f_fp, f_fn, f_tn = _conf_counts(pred, y_pos, valid_tmp)

                    bf = compute_boundary_counts_for_chip(pred, y_pos, valid_tmp, tolerances=(1, 2))
                    ece, brier = _ece_and_brier(prob, y_pos, valid_tmp)

                    # Dark sand / playa FPR: dry valid non-water pixels with beta0_VV < -16.5 dB
                    dark_neg = valid_tmp & (~y_pos) & (d["beta0_VV_np"] < -16.5)
                    dark_fp = int((pred & dark_neg).sum())
                    dark_tot = int(dark_neg.sum())

                    chip_rows.append({
                        "model": mname,
                        "seed": s,
                        "mode": mode,
                        "chip_id": d["chip_id"],
                        "event": d["event"],
                        "tmp_tp": f_tp, "tmp_fp": f_fp, "tmp_fn": f_fn, "tmp_tn": f_tn,
                        "tot_tp": t_tp, "tot_fp": t_fp, "tot_fn": t_fn, "tot_tn": t_tn,
                        "b10_bp_hit": bf[1]["bp_hit"], "b10_bp_tot": bf[1]["bp_tot"], "b10_bg_hit": bf[1]["bg_hit"], "b10_bg_tot": bf[1]["bg_tot"], "b10_bi": bf[1]["biou_inter"], "b10_bu": bf[1]["biou_union"],
                        "b20_bp_hit": bf[2]["bp_hit"], "b20_bp_tot": bf[2]["bp_tot"], "b20_bg_hit": bf[2]["bg_hit"], "b20_bg_tot": bf[2]["bg_tot"], "b20_bi": bf[2]["biou_inter"], "b20_bu": bf[2]["biou_union"],
                        "dark_fp": dark_fp, "dark_tot": dark_tot,
                        "ece_tmp": ece, "brier_tmp": brier,
                    })
            del model
            gc.collect()
            torch.cuda.empty_cache()
        print(f"  [OOD-113] Evaluated {mname} (3 seeds x 2 modes)", flush=True)

    df_c = pd.DataFrame(chip_rows)
    df_c.to_csv(TABLES_DIR / "v5_07_ood113_per_chip.csv", index=False)

    # Aggregate per-seed -> mean +/- std across 3 seeds
    seed_rows = []
    for (mname, mode, s), g in df_c.groupby(["model", "mode", "seed"], sort=False):
        p_tmp_iou = _iou(g["tmp_tp"].sum(), g["tmp_fp"].sum(), g["tmp_fn"].sum())
        p_tot_iou = _iou(g["tot_tp"].sum(), g["tot_fp"].sum(), g["tot_fn"].sum())
        ev_ious = [_iou(eg["tmp_tp"].sum(), eg["tmp_fp"].sum(), eg["tmp_fn"].sum()) for _, eg in g.groupby("event")]
        ev_macro = float(np.mean(ev_ious))
        bf1_10 = finalize_boundary_metrics({"bp_hit": int(g["b10_bp_hit"].sum()), "bp_tot": int(g["b10_bp_tot"].sum()), "bg_hit": int(g["b10_bg_hit"].sum()), "bg_tot": int(g["b10_bg_tot"].sum()), "biou_inter": int(g["b10_bi"].sum()), "biou_union": int(g["b10_bu"].sum())})["boundary_f1"]
        bf1_20 = finalize_boundary_metrics({"bp_hit": int(g["b20_bp_hit"].sum()), "bp_tot": int(g["b20_bp_tot"].sum()), "bg_hit": int(g["b20_bg_hit"].sum()), "bg_tot": int(g["b20_bg_tot"].sum()), "biou_inter": int(g["b20_bi"].sum()), "biou_union": int(g["b20_bu"].sum())})["boundary_f1"]
        dark_fpr = float(g["dark_fp"].sum()) / float(max(g["dark_tot"].sum(), 1))
        seed_rows.append({
            "model": mname, "mode": mode, "seed": s,
            "pooled_temp_iou": p_tmp_iou, "event_macro_temp_iou": ev_macro, "pooled_total_iou": p_tot_iou,
            "bf1_10m": bf1_10, "bf1_20m": bf1_20, "dark_sand_fpr": dark_fpr,
            "ece_tmp": float(g["ece_tmp"].mean()), "brier_tmp": float(g["brier_tmp"].mean()),
        })
    df_s = pd.DataFrame(seed_rows)

    sum_rows = []
    for (mname, mode), g in df_s.groupby(["model", "mode"], sort=False):
        row = {"model": mname, "mode": mode}
        for col in ["pooled_temp_iou", "event_macro_temp_iou", "pooled_total_iou", "bf1_10m", "bf1_20m", "dark_sand_fpr", "ece_tmp", "brier_tmp"]:
            row[f"{col}_mean"] = round(float(g[col].mean()), 5)
            row[f"{col}_std"] = round(float(g[col].std(ddof=1)), 5) if len(g) > 1 else 0.0
        sum_rows.append(row)
    df_sum = pd.DataFrame(sum_rows)
    df_sum.to_csv(TABLES_DIR / "v5_07_ood113_summary.csv", index=False)

    # Paired 5,000-bootstrap 95% CIs + Holm-Bonferroni p-values (M4_HydroFloodNet_V5 vs all others)
    boot_rows = []
    rng = np.random.default_rng(42)
    n_chips = len(ood_cids)
    boot_idx = rng.integers(0, n_chips, size=(5000, n_chips))

    for mode in ["s1_only", "s1_s2_cloud_filtered"]:
        sub_m = df_c[df_c["mode"] == mode]
        # Seed-averaged chip counts for exact seed-averaged pooled IoU bootstrap
        def _chip_mat(mod: str) -> np.ndarray:
            arrs = []
            for s in seeds:
                g = sub_m[(sub_m["model"] == mod) & (sub_m["seed"] == s)].set_index("chip_id").loc[ood_cids]
                arrs.append(g[["tmp_tp", "tmp_fp", "tmp_fn"]].values.astype(np.float64))
            return np.stack(arrs, axis=0)  # (S, N, 3)

        if "M4_HydroFloodNet_V5" not in models:
            continue
        ref_mat = _chip_mat("M4_HydroFloodNet_V5")
        raw_p_list = []
        tmp_rows = []
        for cmp_m in models:
            if cmp_m == "M4_HydroFloodNet_V5":
                continue
            cmp_mat = _chip_mat(cmp_m)
            # Point estimate = mean_s IoU_s(A) - mean_s IoU_s(B)
            ref_iou_s = ref_mat[:, :, 0].sum(axis=1) / np.maximum(ref_mat.sum(axis=(1, 2)), 1.0)
            cmp_iou_s = cmp_mat[:, :, 0].sum(axis=1) / np.maximum(cmp_mat.sum(axis=(1, 2)), 1.0)
            delta_pt = float(ref_iou_s.mean() - cmp_iou_s.mean())

            # Bootstrap over chips
            r_b = ref_mat[:, boot_idx, :].sum(axis=2)  # (S, B, 3)
            c_b = cmp_mat[:, boot_idx, :].sum(axis=2)
            r_iou_b = (r_b[:, :, 0] / np.maximum(r_b.sum(axis=2), 1.0)).mean(axis=0)
            c_iou_b = (c_b[:, :, 0] / np.maximum(c_b.sum(axis=2), 1.0)).mean(axis=0)
            d_b = r_iou_b - c_iou_b
            ci_lo, ci_hi = float(np.quantile(d_b, 0.025)), float(np.quantile(d_b, 0.975))
            p_two = float(2.0 * min(np.mean(d_b <= 0.0), np.mean(d_b >= 0.0)))
            p_two = min(1.0, max(p_two, 1.0 / 5001.0))
            raw_p_list.append(p_two)
            tmp_rows.append({
                "mode": mode, "model_A": "M4_HydroFloodNet_V5", "model_B": cmp_m,
                "delta_pooled_temp_iou": round(delta_pt, 5),
                "ci95_low": round(ci_lo, 5), "ci95_high": round(ci_hi, 5),
                "p_raw": round(p_two, 5),
            })

        # Holm-Bonferroni correction within mode
        order = np.argsort(raw_p_list)
        m_tests = len(raw_p_list)
        p_holm = [0.0] * m_tests
        running_max = 0.0
        for rank, idx in enumerate(order):
            val = min(1.0, raw_p_list[idx] * (m_tests - rank))
            running_max = max(running_max, val)
            p_holm[idx] = round(running_max, 5)
        for i, tr in enumerate(tmp_rows):
            tr["p_holm"] = p_holm[i]
            boot_rows.append(tr)

    df_boot = pd.DataFrame(boot_rows)
    df_boot.to_csv(TABLES_DIR / "v5_07_ood113_bootstrap_tests.csv", index=False)
    return df_sum, df_boot


# ---------------------------------------------------------------------------
# 3. Shared Tiled Inference Helper for Large 1024x1024 (E7) & 2560x2560 (W2W)
# ---------------------------------------------------------------------------

@torch.no_grad()
def predict_v5_tiled_scene(
    model: torch.nn.Module,
    sar_mode: str,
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

    cold_start = bool(int(zv5["cold_start_flag"]))
    if sar_mode == "causal90d":
        x_full = build_v5_causal90d_10ch_np(
            s1_post, cov_v2[COV_V2_IDX["s1_pre_vv"]], cov_v2[COV_V2_IDX["s1_pre_vh"]],
            cov_v2[COV_V2_IDX["delta_vv"]], cov_v2[COV_V2_IDX["delta_vh"]],
            s1_angle, hand_m, slope_deg, upa_km2,
        )
    else:
        x_full = build_v5_sar_10ch_np(
            s1_post, zv5["z_VV"], zv5["z_VH"], zv5["delta_VV_harm"], zv5["beta0_VV"],
            zv5["A_VV"], zv5["sigma_tilde_VV"], s1_angle, hand_m, slope_deg, upa_km2,
            cold_start=cold_start,
        )

    s_arid = zv5["S_arid_playa"].astype(np.float32)
    log1p_n = np.log1p(zv5["n_obs_same"].astype(np.float32))
    sig_vv = zv5["sigma_tilde_VV"].astype(np.float32)
    z_vv = zv5["z_VV"].astype(np.float32)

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


# ---------------------------------------------------------------------------
# 4. Tier 2: External E7 (8 CEMS Events @ 10 m)
# ---------------------------------------------------------------------------

def eval_external_e7_all(models: List[str], seeds: List[int], manifest: Dict[str, Any], device: torch.device) -> pd.DataFrame:
    print("\n=== Evaluating Tier 2: External_E7_8 (8 CEMS Events @ exact 10 m) ===", flush=True)
    lin = pd.read_csv(TABLES_DIR / "v4_3_e7_lineage.csv")
    scenes = []
    for _, r in lin.iterrows():
        eid = str(r["event_id"])
        with np.load(EXT_E7_V2_DIR / f"{eid}.npz") as zv2, np.load(PROC_V5_DIR / "external_e7" / f"{eid}.npz") as zv5:
            scenes.append({
                "event_id": eid,
                "is_non_s2": (eid != "E7_Cameroon_EMSR772"),
                "abs_dt": abs(float(r["s2_minus_s1_days"])),
                "zv2": {k: zv2[k] for k in ["s1_post", "s2_post", "s2_valid_mask", "s2_cloud_prob", "covariates_v2", "emsr_label", "total_water_label", "jrc_occ"]},
                "zv5": {k: zv5[k] for k in ["z_VV", "z_VH", "delta_VV_harm", "beta0_VV", "A_VV", "sigma_tilde_VV", "n_obs_same", "S_arid_playa", "cold_start_flag"]},
            })

    ev_rows = []
    for mname in models:
        sar_mode = V5_MODEL_SPECS[mname]["sar_mode"]
        for s in seeds:
            model, sblk = load_v5_frozen_model(mname, s, manifest, device)
            for mode, force_s1, temp in [("s1_only", True, sblk["T_s1"]), ("s1_s2_cloud_filtered", False, sblk["T_mm"])]:
                for sc in scenes:
                    z2, z5 = sc["zv2"], sc["zv5"]
                    prob = predict_v5_tiled_scene(
                        model, sar_mode, z2["s1_post"], z2["s2_post"], z2["s2_valid_mask"], z2["s2_cloud_prob"],
                        z2["covariates_v2"], z5, sc["abs_dt"], device, force_s1_only=force_s1, temperature=temp,
                    )
                    jrc80 = z2["jrc_occ"] >= 80
                    pred_tot = prob >= 0.50
                    pred_tmp = pred_tot & (~jrc80)

                    emsr_lbl = z2["emsr_label"]
                    tot_lbl = z2["total_water_label"]
                    v_tmp = (emsr_lbl >= 0) & (~jrc80)
                    y_tmp = emsr_lbl == 1
                    v_tot = tot_lbl >= 0
                    y_tot = tot_lbl == 1

                    f_tp, f_fp, f_fn, f_tn = _conf_counts(pred_tmp, y_tmp, v_tmp)
                    t_tp, t_fp, t_fn, t_tn = _conf_counts(pred_tot, y_tot, v_tot)
                    bf = compute_boundary_counts_for_chip(pred_tmp, y_tmp, v_tmp, tolerances=(1, 2))
                    bf1_10 = finalize_boundary_metrics(bf[1])["boundary_f1"]
                    bf1_20 = finalize_boundary_metrics(bf[2])["boundary_f1"]
                    ece, brier = _ece_and_brier(prob, y_tmp, v_tmp)

                    hand = z2["covariates_v2"][COV_V2_IDX["hand_m"]]
                    up_neg = v_tmp & (~y_tmp) & (hand > 15.0)
                    up_fpr = float((pred_tmp & up_neg).sum()) / float(max(up_neg.sum(), 1))

                    ev_rows.append({
                        "model": mname, "seed": s, "mode": mode, "event_id": sc["event_id"], "is_non_s2": sc["is_non_s2"],
                        "tmp_tp": f_tp, "tmp_fp": f_fp, "tmp_fn": f_fn, "tmp_tn": f_tn,
                        "temp_iou": _iou(f_tp, f_fp, f_fn), "total_iou": _iou(t_tp, t_fp, t_fn),
                        "bf1_10m": bf1_10, "bf1_20m": bf1_20, "upland_fpr": up_fpr, "ece_tmp": ece, "brier_tmp": brier,
                    })
            del model
            gc.collect()
            torch.cuda.empty_cache()
        print(f"  [E7-8] Evaluated {mname} (3 seeds x 2 modes)", flush=True)

    df_ev = pd.DataFrame(ev_rows)
    df_ev.to_csv(TABLES_DIR / "v5_07_e7_per_event.csv", index=False)

    sum_rows = []
    for subset_name, mask_fn in [("ALL_8_EVENTS", lambda d: d["model"].notna()), ("NON_S2_7_EVENTS", lambda d: d["is_non_s2"])]:
        sub = df_ev[mask_fn(df_ev)]
        s_rows = []
        for (mname, mode, s), g in sub.groupby(["model", "mode", "seed"], sort=False):
            s_rows.append({
                "model": mname, "mode": mode, "seed": s,
                "event_macro_temp_iou": float(g["temp_iou"].mean()),
                "pooled_temp_iou": _iou(g["tmp_tp"].sum(), g["tmp_fp"].sum(), g["tmp_fn"].sum()),
                "event_macro_total_iou": float(g["total_iou"].mean()),
                "bf1_10m_macro": float(g["bf1_10m"].mean()),
                "bf1_20m_macro": float(g["bf1_20m"].mean()),
                "upland_fpr": float(g["upland_fpr"].mean()),
                "ece_tmp": float(g["ece_tmp"].mean()),
            })
        df_s = pd.DataFrame(s_rows)
        for (mname, mode), g in df_s.groupby(["model", "mode"], sort=False):
            r = {"event_subset": subset_name, "model": mname, "mode": mode}
            for col in ["event_macro_temp_iou", "pooled_temp_iou", "event_macro_total_iou", "bf1_10m_macro", "bf1_20m_macro", "upland_fpr", "ece_tmp"]:
                r[f"{col}_mean"] = round(float(g[col].mean()), 5)
                r[f"{col}_std"] = round(float(g[col].std(ddof=1)), 5) if len(g) > 1 else 0.0
            sum_rows.append(r)

    df_sum = pd.DataFrame(sum_rows)
    df_sum.to_csv(TABLES_DIR / "v5_07_e7_summary.csv", index=False)
    return df_sum


# ---------------------------------------------------------------------------
# 5. Tier 3: W2W E8 (2560x2560 @ exact 10 m, Dual-Domain + Latency Benchmark)
# ---------------------------------------------------------------------------

def eval_w2w_e8_all(models: List[str], seeds: List[int], manifest: Dict[str, Any], device: torch.device) -> Tuple[pd.DataFrame, pd.DataFrame]:
    print("\n=== Evaluating Tier 3: W2W_E8_10m (4 x 2560x2560 Basins, Native End-to-End 81-Tile) ===", flush=True)
    w2w_list = [
        ("W2W_Arid_Morocco_2024", 0.0),
        ("W2W_Crop_Thessaly_EMSR692", 3.0),
        ("W2W_River_Guaiba_2024", 0.0),
        ("W2W_River_Guaiba_2024_desc24_sameorbit", 3.0),
    ]

    w2w_rows = []
    for site_id, abs_dt in w2w_list:
        with np.load(W2W_V2_DIR / f"{site_id}.npz") as zv2, np.load(PROC_V5_DIR / "wall_to_wall" / f"{site_id}.npz") as zv5:
            z2 = {k: zv2[k] for k in ["s1_post", "s2_post", "s2_valid_mask", "s2_cloud_prob", "covariates_v2", "s1_valid_mask", "s2_ref_water", "gfm_flood_mask", "gfm_observed_water", "gfm_ref_water", "gfm_exclusion_mask", "emsr_flood_mask", "jrc_perm_water"]}
            z5 = {k: zv5[k] for k in ["z_VV", "z_VH", "delta_VV_harm", "beta0_VV", "A_VV", "sigma_tilde_VV", "n_obs_same", "S_arid_playa", "cold_start_flag"]}

        # Reference ground truth: EMSR692 for Thessaly, S2_ref_water for Morocco & Guaiba
        jrc_perm = z2["jrc_perm_water"] > 0
        s1_vm = z2["s1_valid_mask"] > 0
        if site_id == "W2W_Crop_Thessaly_EMSR692":
            y_ref = z2["emsr_flood_mask"] == 1
            ref_valid = (z2["emsr_flood_mask"] >= 0) & s1_vm & (~jrc_perm)
        else:
            y_ref = z2["s2_ref_water"] == 1
            ref_valid = (z2["s2_ref_water"] >= 0) & s1_vm & (~jrc_perm)

        gfm_excl = z2["gfm_exclusion_mask"] > 0
        gfm_valid_dom = ref_valid & (~gfm_excl)
        gfm_excl_dom = ref_valid & gfm_excl

        # Low-HAND bare playa mask for Morocco Sahara
        hand = z2["covariates_v2"][COV_V2_IDX["hand_m"]]
        bare = z2["covariates_v2"][COV_V2_IDX["wc_bare_sparse"]] > 0.5
        low_playa_neg = ref_valid & (~y_ref) & (hand <= 10.0) & bare

        # Evaluate ALL V5 models (3 seeds) natively end-to-end
        for mname in models:
            sar_mode = V5_MODEL_SPECS[mname]["sar_mode"]
            for s in seeds:
                model, sblk = load_v5_frozen_model(mname, s, manifest, device)
                for mode, force_s1, temp in [("s1_only", True, sblk["T_s1"]), ("s1_s2_cloud_filtered", False, sblk["T_mm"])]:
                    prob = predict_v5_tiled_scene(
                        model, sar_mode, z2["s1_post"], z2["s2_post"], z2["s2_valid_mask"], z2["s2_cloud_prob"],
                        z2["covariates_v2"], z5, abs_dt, device, force_s1_only=force_s1, temperature=temp, batch_size=8,
                    )
                    pred = (prob >= 0.50) & (~jrc_perm)
                    for dom_name, dom_mask in [("full_scene", ref_valid), ("gfm_valid", gfm_valid_dom), ("gfm_excluded", gfm_excl_dom)]:
                        if dom_mask.sum() < 100:
                            continue
                        tp, fp, fn, tn = _conf_counts(pred, y_ref, dom_mask)
                        playa_fpr = float((pred & low_playa_neg & dom_mask).sum()) / float(max((low_playa_neg & dom_mask).sum(), 1)) if low_playa_neg.any() else float("nan")
                        w2w_rows.append({
                            "site_id": site_id, "domain": dom_name, "model": mname, "mode": mode, "seed": s,
                            "temp_iou": _iou(tp, fp, fn), "temp_f1": _f1(tp, fp, fn),
                            "playa_fpr": playa_fpr, "cold_start": int(z5["cold_start_flag"]),
                        })
                del model
                gc.collect()
                torch.cuda.empty_cache()
        print(f"  [W2W] Finished {site_id}", flush=True)

    df_w = pd.DataFrame(w2w_rows)
    sum_rows = []
    for (site_id, domain, mname, mode), g in df_w.groupby(["site_id", "domain", "model", "mode"], sort=False):
        sum_rows.append({
            "site_id": site_id, "domain": domain, "model": mname, "mode": mode,
            "temp_iou_mean": round(float(g["temp_iou"].mean()), 5),
            "temp_iou_std": round(float(g["temp_iou"].std(ddof=1)), 5) if len(g) > 1 else 0.0,
            "temp_f1_mean": round(float(g["temp_f1"].mean()), 5),
            "playa_fpr_mean": round(float(g["playa_fpr"].mean()), 5) if g["playa_fpr"].notna().any() else float("nan"),
        })
    df_wsum = pd.DataFrame(sum_rows)
    df_wsum.to_csv(TABLES_DIR / "v5_07_w2w_summary.csv", index=False)

    # Measured 81-tile BF16 wall-clock latency & peak VRAM on RTX 5060 Ti for M4_HydroFloodNet_V5
    lat_rows = []
    if "M4_HydroFloodNet_V5" in models:
        m4, sblk = load_v5_frozen_model("M4_HydroFloodNet_V5", seeds[0], manifest, device)
        with np.load(W2W_V2_DIR / "W2W_Crop_Thessaly_EMSR692.npz") as zv2, np.load(PROC_V5_DIR / "wall_to_wall" / "W2W_Crop_Thessaly_EMSR692.npz") as zv5:
            z2 = {k: zv2[k] for k in ["s1_post", "s2_post", "s2_valid_mask", "s2_cloud_prob", "covariates_v2"]}
            z5 = {k: zv5[k] for k in ["z_VV", "z_VH", "delta_VV_harm", "beta0_VV", "A_VV", "sigma_tilde_VV", "n_obs_same", "S_arid_playa", "cold_start_flag"]}
        for mode, fs1, temp in [("s1_only", True, sblk["T_s1"]), ("s1_s2_cloud_filtered", False, sblk["T_mm"])]:
            for bs in [4, 8]:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
                # Warmup
                predict_v5_tiled_scene(m4, "harmonic10", z2["s1_post"], z2["s2_post"], z2["s2_valid_mask"], z2["s2_cloud_prob"], z2["covariates_v2"], z5, 3.0, device, fs1, temp, batch_size=bs)
                torch.cuda.synchronize()
                ts = []
                for _ in range(5):
                    t0 = time.perf_counter()
                    prob = predict_v5_tiled_scene(m4, "harmonic10", z2["s1_post"], z2["s2_post"], z2["s2_valid_mask"], z2["s2_cloud_prob"], z2["covariates_v2"], z5, 3.0, device, fs1, temp, batch_size=bs)
                    torch.cuda.synchronize()
                    ts.append((time.perf_counter() - t0) * 1000.0)
                p50 = float(np.median(ts))
                lat_rows.append({
                    "gpu": torch.cuda.get_device_name(0), "model": "M4_HydroFloodNet_V5", "mode": mode, "batch_size": bs,
                    "n_params_inf_m": round(sblk["n_params_inference"] / 1e6, 3),
                    "total_81tile_p50_ms": round(p50, 1),
                    "ms_per_tile_p50": round(p50 / 81.0, 2),
                    "throughput_km2_per_s": round(655.36 / (p50 / 1000.0), 1),
                    "peak_vram_mb": round(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2), 1),
                    "n_nan_px": int((~np.isfinite(prob)).sum()),
                })
        del m4
        gc.collect()
        torch.cuda.empty_cache()
    df_lat = pd.DataFrame(lat_rows)
    df_lat.to_csv(TABLES_DIR / "v5_07_w2w_latency.csv", index=False)
    return df_wsum, df_lat


# ---------------------------------------------------------------------------
# 6. Tier 4: Dry_Control_16 Zero-Hallucination Operational Audit
# ---------------------------------------------------------------------------

def eval_dry_control_16_all(models: List[str], seeds: List[int], manifest: Dict[str, Any], device: torch.device) -> pd.DataFrame:
    print("\n=== Evaluating Tier 4: Dry_Control_16 (16 Pre-Flood Non-Flood Passes, 4x4 Stratified) ===", flush=True)
    dry_files = sorted((PROC_V5_DIR / "dry_control_16").glob("*.npz"))
    scenes = []
    for p in dry_files:
        with np.load(p) as z, np.load(PROC_V5_DIR / "dag_cache" / "dry_control_16" / f"{p.stem}_dag.npz") as zd:
            d = {k: z[k] for k in z.files}
            d["dag_soft_assign_9"] = zd["soft_assign_9"].astype(np.float32)
            d["dag_mask"] = zd["dag_mask"]
            d["dag_m_stab"] = zd["m_stab"].astype(np.float32)
            d["dag_node_z"] = zd["node_z"].astype(np.float32)
            d["dag_node_hand"] = zd["node_hand"].astype(np.float32)
            scenes.append(d)

    rows = []

    # 1. Classical 3-yr Harmonic SAR-ADFI (z_VV < -2.5 & HAND <= 15 m, 3x3 median filtered)
    for d in scenes:
        valid_dry = d["label_temp_flood"] == 0
        pred_adfi = (median_filter(d["z_VV"].astype(np.float32), size=3) < -2.5) & (d["hand_m"] <= 15.0) & (d["jrc_perm_water"] == 0)
        fpr = float((pred_adfi & valid_dry).sum()) / float(max(valid_dry.sum(), 1))
        rows.append({
            "model": "SAR_ADFI_3yr_HAND", "seed": 0, "mode": "s1_only",
            "scene_id": str(d["scene_id"]), "stratum": str(d["stratum"]), "dry_fpr": fpr,
        })

    # 2. Frozen V4 Baselines (V4_Published + DOFA 117M) on exact same Dry_Control_16
    if V4_FREEZE_JSON.exists():
        v4_man = json.loads(V4_FREEZE_JSON.read_text(encoding="utf-8"))
        for v4_name in ["Ours_Full_Published", "D4_RS_Foundation"]:
            if v4_name not in v4_man["deep_models"]:
                continue
            for s in seeds:
                model, sblk = load_v4_frozen_model(v4_name, s, v4_man, device)
                for mode, fs1, temp in [("s1_only", True, sblk["T_s1"]), ("s1_s2_cloud_filtered", False, sblk["T_mm"])]:
                    for d in scenes:
                        # Build clean covariates_v2 adapter for V4_Published / DOFA on Dry_Control_16
                        H, W = 512, 512
                        cov = np.zeros((15, H, W), dtype=np.float32)
                        cov[COV_V2_IDX["s1_pre_vv"]] = d["mu_harm_VV"]
                        cov[COV_V2_IDX["s1_pre_vh"]] = d["mu_harm_VH"]
                        cov[COV_V2_IDX["delta_vv"]] = d["delta_VV_harm"]
                        cov[COV_V2_IDX["delta_vh"]] = d["delta_VH_harm"]
                        cov[COV_V2_IDX["s1_angle"]] = d["s1_angle"]
                        cov[COV_V2_IDX["elevation_m"]] = d["elev_m"]
                        cov[COV_V2_IDX["slope_deg"]] = d["slope_deg"]
                        cov[COV_V2_IDX["upa_km2"]] = d["upa_km2"]
                        cov[COV_V2_IDX["hand_m"]] = d["hand_m"]
                        cov[COV_V2_IDX["wc_bare_sparse"]] = float(d["audit_wc_bare_frac"])
                        cov[COV_V2_IDX["wc_tree"]] = float(d["audit_wc_tree_frac"])
                        cov[COV_V2_IDX["wc_cropland"]] = float(d["audit_wc_crop_frac"])
                        cov[COV_V2_IDX["wc_builtup"]] = float(d["audit_wc_built_frac"])
                        b = {
                            "s1": torch.from_numpy(d["s1_post"]).unsqueeze(0).to(device),
                            "covariates_v2": torch.from_numpy(cov).unsqueeze(0).to(device),
                            "hydro_scalars": torch.tensor([[5.0, 0.35, 0.20, -0.3]], device=device),
                            "flow_dir": torch.zeros((1, H, W), device=device, dtype=torch.uint8),
                            "jrc_perm_water": torch.from_numpy(d["jrc_perm_water"]).unsqueeze(0).to(device),
                        }
                        if fs1:
                            b["s2"] = None
                            b["s2_valid_mask"] = None
                            b["s2_cloud_prob"] = None
                        else:
                            s2_c, vm_c, cp_c = _prep_clear_s2_tile(d["s2_post"], d["s2_valid_mask"], d["s2_cloud_prob"])
                            b["s2"] = torch.from_numpy(s2_c).unsqueeze(0).to(device)
                            b["s2_valid_mask"] = torch.from_numpy(vm_c).unsqueeze(0).to(device)
                            b["s2_cloud_prob"] = torch.from_numpy(cp_c).unsqueeze(0).to(device)
                        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            out = model.forward_batch(b, force_s1_only=fs1, include_teacher=False)
                        pred = (torch.sigmoid(out["logits"].float() / float(temp))[0, 0].cpu().numpy() >= 0.50) & (d["jrc_perm_water"] == 0)
                        valid_dry = d["label_temp_flood"] == 0
                        fpr = float((pred & valid_dry).sum()) / float(max(valid_dry.sum(), 1))
                        rows.append({
                            "model": v4_name, "seed": s, "mode": mode,
                            "scene_id": str(d["scene_id"]), "stratum": str(d["stratum"]), "dry_fpr": fpr,
                        })
                del model
                gc.collect()
                torch.cuda.empty_cache()

    # 3. All 9 V5 Model Families (3 seeds each)
    for mname in models:
        sar_mode = V5_MODEL_SPECS[mname]["sar_mode"]
        for s in seeds:
            model, sblk = load_v5_frozen_model(mname, s, manifest, device)
            for mode, fs1, temp in [("s1_only", True, sblk["T_s1"]), ("s1_s2_cloud_filtered", False, sblk["T_mm"])]:
                for d in scenes:
                    if sar_mode == "causal90d":
                        x_sar = build_v5_causal90d_10ch_np(
                            d["s1_post"], d["mu_harm_VV"], d["mu_harm_VH"], d["delta_VV_harm"], d["delta_VH_harm"],
                            d["s1_angle"], d["hand_m"], d["slope_deg"], d["upa_km2"],
                        )
                    else:
                        x_sar = build_v5_sar_10ch_np(
                            d["s1_post"], d["z_VV"], d["z_VH"], d["delta_VV_harm"], d["beta0_VV"],
                            d["A_VV"], d["sigma_tilde_VV"], d["s1_angle"], d["hand_m"], d["slope_deg"], d["upa_km2"],
                            cold_start=bool(int(d["cold_start_flag"])),
                        )
                    b = {
                        "x_sar": torch.from_numpy(x_sar).unsqueeze(0).to(device),
                        "s1": torch.from_numpy(d["s1_post"]).unsqueeze(0).to(device),
                        "S_arid_playa": torch.from_numpy(d["S_arid_playa"]).view(1, 1, 512, 512).to(device),
                        "log1p_n_obs": torch.from_numpy(np.log1p(d["n_obs_same"].astype(np.float32))).view(1, 1, 512, 512).to(device),
                        "sigma_tilde_VV": torch.from_numpy(d["sigma_tilde_VV"]).view(1, 1, 512, 512).to(device),
                        "z_VV": torch.from_numpy(d["z_VV"]).view(1, 1, 512, 512).to(device),
                        "elev_m": torch.from_numpy(d["elev_m"]).view(1, 1, 512, 512).to(device),
                        "hand_m": torch.from_numpy(d["hand_m"]).view(1, 1, 512, 512).to(device),
                        "slope_deg": torch.from_numpy(d["slope_deg"]).view(1, 1, 512, 512).to(device),
                        "abs_dt_days": torch.tensor([abs(float(d["delta_t_s2_s1_d"]))], device=device),
                        "dag_soft_assign_9": torch.from_numpy(d["dag_soft_assign_9"]).unsqueeze(0).to(device),
                        "dag_mask": torch.from_numpy(d["dag_mask"]).unsqueeze(0).to(device),
                        "dag_m_stab": torch.from_numpy(d["dag_m_stab"]).unsqueeze(0).to(device),
                        "dag_node_z": torch.from_numpy(d["dag_node_z"]).unsqueeze(0).to(device),
                        "dag_node_hand": torch.from_numpy(d["dag_node_hand"]).unsqueeze(0).to(device),
                    }
                    if not fs1:
                        s2_c, vm_c, cp_c = _prep_clear_s2_tile(d["s2_post"], d["s2_valid_mask"], d["s2_cloud_prob"])
                        b["s2"] = torch.from_numpy(s2_c).unsqueeze(0).to(device)
                        b["s2_valid_mask"] = torch.from_numpy(vm_c).unsqueeze(0).to(device)
                        b["s2_cloud_prob"] = torch.from_numpy(cp_c).unsqueeze(0).to(device)
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        out = model.forward_batch(b, force_s1_only=fs1, include_teacher=False)
                    pred = (torch.sigmoid(out["logits"].float() / float(temp))[0, 0].cpu().numpy() >= 0.50) & (d["jrc_perm_water"] == 0)
                    valid_dry = d["label_temp_flood"] == 0
                    fpr = float((pred & valid_dry).sum()) / float(max(valid_dry.sum(), 1))
                    rows.append({
                        "model": mname, "seed": s, "mode": mode,
                        "scene_id": str(d["scene_id"]), "stratum": str(d["stratum"]), "dry_fpr": fpr,
                    })
            del model
            gc.collect()
            torch.cuda.empty_cache()

    df_sc = pd.DataFrame(rows)
    df_sc.to_csv(TABLES_DIR / "v5_07_dry16_per_scene.csv", index=False)

    # Summarize mean & max FPR overall and per-stratum (averaged across seeds per scene first!)
    df_sc_avg = df_sc.groupby(["model", "mode", "scene_id", "stratum"], as_index=False)["dry_fpr"].mean()
    sum_rows = []
    for (mname, mode), g in df_sc_avg.groupby(["model", "mode"], sort=False):
        r = {
            "model": mname, "mode": mode,
            "all16_mean_fpr": round(float(g["dry_fpr"].mean()), 5),
            "all16_max_fpr": round(float(g["dry_fpr"].max()), 5),
        }
        for st in ["hyper_arid_playa", "agricultural_cropland", "forested_riparian", "peri_urban_builtup"]:
            sg = g[g["stratum"] == st]
            r[f"{st}_mean_fpr"] = round(float(sg["dry_fpr"].mean()), 5) if len(sg) else float("nan")
        sum_rows.append(r)
    df_dsum = pd.DataFrame(sum_rows)
    df_dsum.to_csv(TABLES_DIR / "v5_07_dry16_summary.csv", index=False)
    return df_dsum


# ---------------------------------------------------------------------------
# 7. Unified Master Comparison Table (V4 Frozen + V5 M0..M4 + Baselines)
# ---------------------------------------------------------------------------

def build_master_comparison(
    df_ood: pd.DataFrame,
    df_e7: pd.DataFrame,
    df_w2w: pd.DataFrame,
    df_dry: pd.DataFrame,
) -> pd.DataFrame:
    rows = []
    for mode in ["s1_only", "s1_s2_cloud_filtered"]:
        for mname in ALL_V5_MODELS:
            o = df_ood[(df_ood["model"] == mname) & (df_ood["mode"] == mode)]
            e8 = df_e7[(df_e7["event_subset"] == "ALL_8_EVENTS") & (df_e7["model"] == mname) & (df_e7["mode"] == mode)]
            e7n = df_e7[(df_e7["event_subset"] == "NON_S2_7_EVENTS") & (df_e7["model"] == mname) & (df_e7["mode"] == mode)]
            dr = df_dry[(df_dry["model"] == mname) & (df_dry["mode"] == mode)]

            def _w(site: str, dom: str, col: str = "temp_iou_mean") -> float:
                x = df_w2w[(df_w2w["site_id"] == site) & (df_w2w["domain"] == dom) & (df_w2w["model"] == mname) & (df_w2w["mode"] == mode)]
                return float(x[col].iloc[0]) if len(x) else float("nan")

            rows.append({
                "mode": mode, "model": mname,
                "ood113_temp_iou": float(o["pooled_temp_iou_mean"].iloc[0]) if len(o) else float("nan"),
                "ood113_bf1_10m": float(o["bf1_10m_mean"].iloc[0]) if len(o) else float("nan"),
                "ood113_ece": float(o["ece_tmp_mean"].iloc[0]) if len(o) else float("nan"),
                "e7_all8_macro_iou": float(e8["event_macro_temp_iou_mean"].iloc[0]) if len(e8) else float("nan"),
                "e7_non_s2_7_macro_iou": float(e7n["event_macro_temp_iou_mean"].iloc[0]) if len(e7n) else float("nan"),
                "e7_all8_bf1_10m": float(e8["bf1_10m_macro_mean"].iloc[0]) if len(e8) else float("nan"),
                "w2w_thessaly_gfm_valid": _w("W2W_Crop_Thessaly_EMSR692", "gfm_valid"),
                "w2w_thessaly_gfm_excl": _w("W2W_Crop_Thessaly_EMSR692", "gfm_excluded"),
                "w2w_morocco_gfm_valid": _w("W2W_Arid_Morocco_2024", "gfm_valid"),
                "w2w_morocco_playa_fpr": _w("W2W_Arid_Morocco_2024", "full_scene", "playa_fpr_mean"),
                "w2w_guaiba_asc163_cs": _w("W2W_River_Guaiba_2024", "gfm_valid"),
                "w2w_guaiba_desc24": _w("W2W_River_Guaiba_2024_desc24_sameorbit", "gfm_valid"),
                "dry16_mean_fpr": float(dr["all16_mean_fpr"].iloc[0]) if len(dr) else float("nan"),
                "dry16_arid_fpr": float(dr["hyper_arid_playa_mean_fpr"].iloc[0]) if len(dr) else float("nan"),
            })
    df_m = pd.DataFrame(rows)
    df_m.to_csv(TABLES_DIR / "v5_07_master_comparison_v4_vs_v5.csv", index=False)
    return df_m


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage V5-3 Pre-E9 Freeze & Unified Multi-Tier Evaluation")
    parser.add_argument("--models", nargs="+", default=ALL_V5_MODELS)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifest = freeze_v5_checkpoints(args.models, args.seeds)

    df_ood, df_boot = eval_ood113_all(args.models, args.seeds, manifest, device)
    df_e7 = eval_external_e7_all(args.models, args.seeds, manifest, device)
    df_w2w, df_lat = eval_w2w_e8_all(args.models, args.seeds, manifest, device)
    df_dry = eval_dry_control_16_all(args.models, args.seeds, manifest, device)
    df_master = build_master_comparison(df_ood, df_e7, df_w2w, df_dry)

    print("\n=== Stage V5-3 Unified Master Comparison (V5 Models) ===")
    print(df_master.to_string(index=False))
    print("\n=== Stage V5-3 W2W 81-Tile BF16 Latency ===")
    print(df_lat.to_string(index=False))
    print("\n=== Stage V5-3 Dry_Control_16 Summary ===")
    print(df_dry.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
