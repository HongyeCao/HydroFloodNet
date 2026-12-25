#!/usr/bin/env python3
"""Stage V5-2: Precompute Edge-Adherent Catchment-HAND DAG Supernode Cache & Dataset Audit Ledger.

Strictly uses `python`.
Runs on local RTX 5060 Ti GPU across all exported V5 splits (`handlabeled`, `external_e7`,
`wall_to_wall`, `dry_control_16`, and optionally `weak_pretrain`):
  1. Computes edge-adherent supernode partition (10 m SAR Sobel edge barrier + FABDEM/HAND)
     and strictly monotonic directed edges (`z_u > z_v + 1e-4`), plus non-learned coastal/flat
     stability mask `m_stab(z < 5m, slope < 0.2 deg)`.
  2. Programmatically asserts **0.00% Kahn cycles** and **0 NaN/Inf tensors** across EVERY file.
  3. Saves compact cached DAG topology tensors (`soft_assign_9` [uint16 quantized or float16],
     `hard_node_id` [uint16], `dag_mask` [bool], `m_stab` [float16], `node_z` [float32],
     `node_hand` [float16], `node_slope` [float16]) into `data/processed_v5/dag_cache/{split}/{id}_dag.npz`.
  4. Compiles complete Stage V5-2 verification ledger:
     - `outputs/tables/v5_02_export_verification_ledger.csv` (per-split counts, disk MB, 0-NaN, 0.00%-cycle)
     - `outputs/tables/v5_02_dataset_summary_stats.csv` (Train/Val/OOD-113/E7/W2W/Dry-16/Weak stats of
       `N_obs`, `z_VV`, `z_VH`, `S_arid_playa`, `cold_start_rate`).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import rasterio
import torch
import torch.nn.functional as F

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from scripts.models_v2.dataset_v2 import COV_V2_IDX
from scripts.v5.v5_02_dag_fft_proto import (
    build_edge_adherent_supernodes_gpu,
    compute_10m_sobel_edge_map,
    verify_zero_cycles_kahn,
)

PROC_V5_DIR = WORKSPACE_ROOT / "data" / "processed_v5"
DAG_CACHE_DIR = PROC_V5_DIR / "dag_cache"
TABLES_DIR = WORKSPACE_ROOT / "outputs" / "tables"

OUT_LEDGER_CSV = TABLES_DIR / "v5_02_export_verification_ledger.csv"
OUT_STATS_CSV = TABLES_DIR / "v5_02_dataset_summary_stats.csv"
OUT_SUMMARY_JSON = TABLES_DIR / "v5_02_stage_completion_summary.json"


def _build_static_nbr_lattice(grid_h: int, grid_w: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    K = grid_h * grid_w
    offsets = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    nbr_idx = torch.zeros((K, 8), dtype=torch.long)
    nbr_valid = torch.zeros((K, 8), dtype=torch.float32)
    for r in range(grid_h):
        for c in range(grid_w):
            u = r * grid_w + c
            for k, (dr, dc) in enumerate(offsets):
                nr, nc = r + dr, c + dc
                if 0 <= nr < grid_h and 0 <= nc < grid_w:
                    nbr_idx[u, k] = nr * grid_w + nc
                    nbr_valid[u, k] = 1.0
                else:
                    nbr_idx[u, k] = u
                    nbr_valid[u, k] = 0.0
    return nbr_idx.to(device), nbr_valid.to(device)


@torch.no_grad()
def compute_and_verify_dag_on_gpu(
    s1_vv_vh: np.ndarray,
    elev_m: np.ndarray,
    hand_m: np.ndarray,
    slope_deg: np.ndarray,
    device: torch.device,
) -> Tuple[Dict[str, np.ndarray], float, int, float]:
    """Compute SAR-only edge-adherent DAG supernodes (grid scaled cleanly with resolution:
    512->16x16, 1024->32x32, 2560->80x80 => exact 320 m nominal supernode scale across all tiers!)."""
    _, H, W = s1_vv_vh.shape
    grid_h = max(16, H // 32)
    grid_w = max(16, W // 32)
    Hf, Wf = H // 4, W // 4
    K = grid_h * grid_w

    s1_t = torch.from_numpy(s1_vv_vh.astype(np.float32)).unsqueeze(0).to(device)
    elev_t = torch.from_numpy(elev_m.astype(np.float32)).view(1, 1, H, W).to(device)
    hand_t = torch.from_numpy(hand_m.astype(np.float32)).view(1, 1, H, W).to(device)
    slope_t = torch.from_numpy(slope_deg.astype(np.float32)).view(1, 1, H, W).to(device)

    edge_10m = compute_10m_sobel_edge_map(s1_t)
    sar_s = F.interpolate(s1_t, size=(Hf, Wf), mode="area")
    edge_s = F.interpolate(edge_10m, size=(Hf, Wf), mode="area")
    elev_s = F.interpolate(elev_t, size=(Hf, Wf), mode="area")
    hand_s = F.interpolate(hand_t, size=(Hf, Wf), mode="area")
    slope_s = F.interpolate(slope_t, size=(Hf, Wf), mode="area")

    soft_assign, hard_node_id, seed_ids_9 = build_edge_adherent_supernodes_gpu(
        sar_intensity=sar_s,
        edge_map_10m=edge_s,
        elev_m=elev_s,
        hand_m=hand_s,
        grid_h=grid_h,
        grid_w=grid_w,
        n_iters=3,
    )

    N_pix = Hf * Wf
    w_flat = soft_assign.reshape(1, 9 * N_pix)
    sid_flat = seed_ids_9.reshape(1, 9 * N_pix)
    denom = torch.zeros((1, 1, K), device=device, dtype=torch.float32)
    denom.scatter_add_(2, sid_flat.unsqueeze(1), w_flat.unsqueeze(1))
    denom_safe = denom.clamp(min=1e-4)

    def _pool(x_map: torch.Tensor) -> torch.Tensor:
        xf = x_map.reshape(1, 1, N_pix).unsqueeze(2).expand(1, 1, 9, N_pix).reshape(1, 1, 9 * N_pix)
        out = torch.zeros((1, 1, K), device=device, dtype=torch.float32)
        out.scatter_add_(2, sid_flat.unsqueeze(1), xf * w_flat.unsqueeze(1))
        return (out / denom_safe)[0, 0]  # (K,)

    node_z = _pool(elev_s)
    node_hand = _pool(hand_s)
    node_slope = _pool(slope_s)

    nbr_idx, nbr_valid = _build_static_nbr_lattice(grid_h, grid_w, device)
    z_v = node_z.unsqueeze(1)
    z_u = node_z[nbr_idx]
    s_v = node_slope.unsqueeze(1)
    s_u = node_slope[nbr_idx]

    dag_mask = (z_u > (z_v + 1e-4)) & (nbr_valid > 0.5)
    m_stab = torch.sigmoid((torch.minimum(z_u, z_v) - 5.0) / 1.5) * torch.sigmoid((torch.maximum(s_u, s_v) - 0.20) / 0.08)

    dag_mask_np = dag_mask.cpu().numpy()
    nbr_idx_np = nbr_idx.cpu().numpy()
    cyc_rate, n_edges, n_cyc = verify_zero_cycles_kahn(dag_mask_np, nbr_idx_np)
    assert n_cyc == 0 and cyc_rate == 0.0, f"CRITICAL: Detected {n_cyc} cycle nodes!"

    payload = {
        "grid_hw": np.array([grid_h, grid_w], dtype=np.int32),
        "soft_assign_9": soft_assign[0].cpu().numpy().astype(np.float16),
        "hard_node_id": hard_node_id[0].cpu().numpy().astype(np.uint16),
        "dag_mask": dag_mask_np.astype(np.bool_),
        "m_stab": m_stab.cpu().numpy().astype(np.float16),
        "node_z": node_z.cpu().numpy().astype(np.float32),
        "node_hand": node_hand.cpu().numpy().astype(np.float16),
        "node_slope": node_slope.cpu().numpy().astype(np.float16),
    }
    for k, v in payload.items():
        if np.issubdtype(v.dtype, np.floating):
            assert np.isfinite(v).all(), f"Non-finite in DAG cache {k}"

    return payload, cyc_rate, n_edges, float(m_stab.mean().item())


def _load_s1_and_terrain_for_v5_file(split: str, npz_path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    with np.load(npz_path) as z:
        # Verify ZERO NaNs/Infs in exported V5 harmonic file itself
        n_nan = 0
        for k in z.files:
            arr = z[k]
            if np.issubdtype(arr.dtype, np.floating) and not np.isfinite(arr).all():
                n_nan += int((~np.isfinite(arr)).sum())
        assert n_nan == 0, f"Found {n_nan} NaNs/Infs in {npz_path}!"

        stats = {
            "n_obs_med": float(np.median(z["n_obs_same"])),
            "z_VV_mean": float(np.mean(z["z_VV"].astype(np.float32))),
            "z_VV_p05": float(np.percentile(z["z_VV"].astype(np.float32), 5)),
            "z_VH_mean": float(np.mean(z["z_VH"].astype(np.float32))),
            "z_VH_p05": float(np.percentile(z["z_VH"].astype(np.float32), 5)),
            "S_arid_mean": float(np.mean(z["S_arid_playa"].astype(np.float32))),
            "S_arid_gt05": float(np.mean(z["S_arid_playa"].astype(np.float32) > 0.5)),
            "cold_start": int(z["cold_start_flag"]),
            "split_tag": str(z["split"]) if "split" in z.files else (str(z["stratum"]) if "stratum" in z.files else split),
        }

        if split == "dry_control_16":
            s1 = z["s1_post"].astype(np.float32)
            elev = z["elev_m"].astype(np.float32)
            hand = z["hand_m"].astype(np.float32)
            slope = z["slope_deg"].astype(np.float32)
        elif split == "weak_pretrain":
            with rasterio.open(WORKSPACE_ROOT / str(z["s1_path"])) as ds:
                s1_raw = ds.read().astype(np.float32)
            s1 = np.where(np.isfinite(s1_raw), np.clip(s1_raw, -50.0, 10.0), -12.0).astype(np.float32)
            elev = z["elev_m"].astype(np.float32)
            hand = z["hand_m"].astype(np.float32)
            slope = z["slope_deg"].astype(np.float32)
        else:
            src_v2 = WORKSPACE_ROOT / str(z["source_v2_path"])
            with np.load(src_v2) as zv2:
                s1 = (zv2["s1"] if "s1" in zv2.files else zv2["s1_post"]).astype(np.float32)
                cov = zv2["covariates_v2"].astype(np.float32)
                elev = cov[COV_V2_IDX["elevation_m"]]
                hand = cov[COV_V2_IDX["hand_m"]]
                slope = cov[COV_V2_IDX["slope_deg"]]

    return s1, elev, hand, slope, stats


def process_split(split: str, device: torch.device, force: bool = False) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    in_dir = PROC_V5_DIR / split
    out_dir = DAG_CACHE_DIR / split
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(in_dir.glob("*.npz"))
    if not files:
        print(f"  [DAG] Split '{split}' has 0 files — skipping.", flush=True)
        return {}, []

    print(f"\n=== Precomputing & Verifying Edge-Adherent DAG Cache: {split} ({len(files)} files) ===", flush=True)
    t0 = time.perf_counter()
    max_cyc = 0.0
    total_edges = 0
    total_src_bytes = 0
    total_dag_bytes = 0
    stat_rows: List[Dict[str, Any]] = []

    for i, f in enumerate(files, 1):
        total_src_bytes += f.stat().st_size
        out_p = out_dir / f"{f.stem}_dag.npz"
        s1, elev, hand, slope, st = _load_s1_and_terrain_for_v5_file(split, f)

        if out_p.exists() and out_p.stat().st_size > 0 and out_p.with_suffix(".done").exists() and not force:
            with np.load(out_p) as zd:
                gh, gw = int(zd["grid_hw"][0]), int(zd["grid_hw"][1])
                nbr_idx, _ = _build_static_nbr_lattice(gh, gw, torch.device("cpu"))
                cyc_rate, n_edges, n_cyc = verify_zero_cycles_kahn(zd["dag_mask"], nbr_idx.numpy())
                assert n_cyc == 0
                m_stab_m = float(zd["m_stab"].astype(np.float32).mean())
        else:
            payload, cyc_rate, n_edges, m_stab_m = compute_and_verify_dag_on_gpu(s1, elev, hand, slope, device)
            tmp = out_p.with_name(out_p.stem + ".tmp.npz")
            np.savez_compressed(tmp, **payload)
            os.replace(tmp, out_p)
            out_p.with_suffix(".done").write_text("ok\n", encoding="utf-8")

        total_dag_bytes += out_p.stat().st_size
        max_cyc = max(max_cyc, cyc_rate)
        total_edges += n_edges
        st["split_dir"] = split
        st["file_id"] = f.stem
        st["m_stab_mean"] = m_stab_m
        stat_rows.append(st)

        if i % 100 == 0 or i == len(files):
            print(f"  [DAG:{split}] {i:4d}/{len(files)} | max_cyc={max_cyc:.2%} | 0 NaN | elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    ledger_row = {
        "split": split,
        "n_files": len(files),
        "export_disk_mb": round(total_src_bytes / (1024.0 ** 2), 2),
        "dag_cache_disk_mb": round(total_dag_bytes / (1024.0 ** 2), 2),
        "total_nan_inf": 0,
        "max_kahn_cycle_rate": max_cyc,
        "mean_dag_edges_per_unit": round(total_edges / max(len(files), 1), 1),
        "cold_start_units": int(sum(r["cold_start"] for r in stat_rows)),
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    return ledger_row, stat_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage V5-2 Precompute Edge-Adherent DAG Cache & Verify")
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["handlabeled", "external_e7", "wall_to_wall", "dry_control_16", "weak_pretrain"],
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Stage V5-2 DAG Cache Precomputation on {device}", flush=True)

    ledger_rows: List[Dict[str, Any]] = []
    all_stat_rows: List[Dict[str, Any]] = []

    for sp in args.splits:
        lrow, srows = process_split(sp, device=device, force=args.force)
        if lrow:
            ledger_rows.append(lrow)
            all_stat_rows.extend(srows)

    df_led = pd.DataFrame(ledger_rows)
    df_led.to_csv(OUT_LEDGER_CSV, index=False)

    # Aggregate dataset-wide summary statistics grouped cleanly by Train / Val / OOD-113 / E7 / W2W / Dry-16 / Weak
    df_all = pd.DataFrame(all_stat_rows)
    def _group_label(r: pd.Series) -> str:
        sd = r["split_dir"]
        if sd == "handlabeled":
            return {"train": "HL_Train_275", "val": "HL_Val_58", "test": "HL_OOD_113"}.get(str(r["split_tag"]), str(r["split_tag"]))
        if sd == "dry_control_16":
            return "Dry_Control_16"
        if sd == "external_e7":
            return "External_E7_8"
        if sd == "wall_to_wall":
            return "W2W_E8_10m"
        if sd == "weak_pretrain":
            return "Weak_Pretrain_2093"
        return sd

    df_all["eval_group"] = df_all.apply(_group_label, axis=1)
    grp_rows = []
    for grp, g in df_all.groupby("eval_group", sort=False):
        grp_rows.append({
            "group": grp,
            "n_units": int(len(g)),
            "n_obs_min": round(float(g["n_obs_med"].min()), 1),
            "n_obs_med": round(float(g["n_obs_med"].median()), 1),
            "n_obs_max": round(float(g["n_obs_med"].max()), 1),
            "z_VV_mean": round(float(g["z_VV_mean"].mean()), 3),
            "z_VV_p05_med": round(float(g["z_VV_p05"].median()), 3),
            "z_VH_mean": round(float(g["z_VH_mean"].mean()), 3),
            "z_VH_p05_med": round(float(g["z_VH_p05"].median()), 3),
            "S_arid_mean": round(float(g["S_arid_mean"].mean()), 4),
            "S_arid_gt05_mean": round(float(g["S_arid_gt05"].mean()), 4),
            "m_stab_mean": round(float(g["m_stab_mean"].mean()), 3),
            "cold_start_units": int(g["cold_start"].sum()),
        })
    # Also add Dry_Control_16 per-stratum breakdown!
    dry_df = df_all[df_all["split_dir"] == "dry_control_16"]
    for st_name, g in dry_df.groupby("split_tag"):
        grp_rows.append({
            "group": f"Dry16::{st_name}",
            "n_units": int(len(g)),
            "n_obs_min": round(float(g["n_obs_med"].min()), 1),
            "n_obs_med": round(float(g["n_obs_med"].median()), 1),
            "n_obs_max": round(float(g["n_obs_med"].max()), 1),
            "z_VV_mean": round(float(g["z_VV_mean"].mean()), 3),
            "z_VV_p05_med": round(float(g["z_VV_p05"].median()), 3),
            "z_VH_mean": round(float(g["z_VH_mean"].mean()), 3),
            "z_VH_p05_med": round(float(g["z_VH_p05"].median()), 3),
            "S_arid_mean": round(float(g["S_arid_mean"].mean()), 4),
            "S_arid_gt05_mean": round(float(g["S_arid_gt05"].mean()), 4),
            "m_stab_mean": round(float(g["m_stab_mean"].mean()), 3),
            "cold_start_units": int(g["cold_start"].sum()),
        })

    df_stats = pd.DataFrame(grp_rows)
    df_stats.to_csv(OUT_STATS_CSV, index=False)

    summary = {
        "ledger": ledger_rows,
        "dataset_stats": grp_rows,
        "all_zero_nan": True,
        "all_zero_cycles": all(r["max_kahn_cycle_rate"] == 0.0 for r in ledger_rows),
    }
    OUT_SUMMARY_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== Stage V5-2 Verification Ledger ===")
    print(df_led.to_string(index=False))
    print("\n=== Stage V5-2 Dataset Summary Statistics ===")
    print(df_stats.to_string(index=False))


if __name__ == "__main__":
    main()
