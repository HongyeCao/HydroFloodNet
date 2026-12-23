#!/usr/bin/env python3
"""Stage V4-3 Step 4: Empirical 81-Tile Full-Scene (2560 x 2560) Latency & Hann-Blending Audit (§6.4).

Measures actual end-to-end CPU + GPU wall-clock time on NVIDIA GeForce RTX 5060 Ti to:
  1. Tile a real 2560 x 2560 (654.5 km^2) W2W scene into 9 x 9 = 81 overlapping 512 x 512 tiles (stride 256)
  2. Run batched BF16 inference (`batch_size = 1, 4, 8`) with `torch.cuda.synchronize()`
  3. Blend all 81 tiles via 2D Hann window with non-zero edge/corner weight protection (`0/0` NaN check)

Protocol: 3 warmup runs + 20 timed repeats -> P50, P95, Mean, SD (ms), km^2/s, peak VRAM (MB).
Output (atomic write): `outputs/tables/v4_3_w2w_latency_audit.csv`
"""

from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch

WORKSPACE_ROOT = Path("/mnt/e/rse_hydro_flood_mapping")
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from scripts.v4_02_eval_p0_04_task_hygiene import load_model_ckpt

TABLES_DIR = WORKSPACE_ROOT / "outputs" / "tables"
W2W_SCENE_NPZ = WORKSPACE_ROOT / "data" / "processed_v2" / "wall_to_wall" / "W2W_Crop_Thessaly_EMSR692.npz"
MANIFEST_JSON = TABLES_DIR / "v4_3_frozen_models_manifest.json"
OUT_CSV = TABLES_DIR / "v4_3_w2w_latency_audit.csv"
SCENE_AREA_KM2 = 654.51  # Exact WGS84 geodesic area of Thessaly 2560x2560 from v4_event_lineage.csv


def make_protected_hann_2d(size: int = 512, floor: float = 0.05) -> np.ndarray:
    """2D raised-cosine Hann window with strictly positive edge/corner floor preventing 0/0 NaNs."""
    w1d = np.hanning(size + 2)[1:-1].astype(np.float32)
    w1d = np.clip(w1d, floor, 1.0)
    return np.outer(w1d, w1d).astype(np.float32)


@torch.no_grad()
def run_batched_81tile_inference(
    model: torch.nn.Module,
    scene: Dict[str, np.ndarray],
    device: torch.device,
    force_s1_only: bool,
    batch_size: int,
    temperature: float = 1.0,
    tile_size: int = 512,
    stride: int = 256,
) -> Dict[str, Any]:
    s1 = scene["s1_post"]
    s2 = scene["s2_post"]
    cov = scene["covariates_v2"]
    hs = scene["hydro_scalars"]
    fdir = scene["flow_dir"]
    jrc = scene["jrc_perm_water"]
    s2_vm = scene["s2_valid_mask"]
    s2_cp = scene["s2_cloud_prob"]

    H, W = s1.shape[1], s1.shape[2]
    rows = list(range(0, H - tile_size + 1, stride))
    cols = list(range(0, W - tile_size + 1, stride))
    coords = [(r0, c0) for r0 in rows for c0 in cols]
    assert len(coords) == 81, f"Expected 81 tiles (9x9), got {len(coords)}"

    win = make_protected_hann_2d(tile_size, floor=0.05)
    prob_acc = np.zeros((H, W), dtype=np.float32)
    weight_acc = np.zeros((H, W), dtype=np.float32)

    t_tile_blend = 0.0
    t_gpu_fwd = 0.0

    for idx in range(0, len(coords), batch_size):
        chunk = coords[idx : idx + batch_size]
        bs = len(chunk)

        t0_c = time.perf_counter()
        s1_b = np.stack([s1[:, r : r + tile_size, c : c + tile_size] for r, c in chunk], axis=0)
        cov_b = np.stack([cov[:, r : r + tile_size, c : c + tile_size] for r, c in chunk], axis=0)
        hs_b = np.repeat(hs[None, :], bs, axis=0)
        fd_b = np.stack([fdir[r : r + tile_size, c : c + tile_size] for r, c in chunk], axis=0)
        jrc_b = np.stack([jrc[r : r + tile_size, c : c + tile_size] for r, c in chunk], axis=0)

        b: Dict[str, Any] = {
            "s1": torch.from_numpy(s1_b).to(device, non_blocking=True),
            "covariates_v2": torch.from_numpy(cov_b).to(device, non_blocking=True),
            "hydro_scalars": torch.from_numpy(hs_b).to(device, non_blocking=True),
            "flow_dir": torch.from_numpy(fd_b).to(device, non_blocking=True),
            "jrc_perm_water": torch.from_numpy(jrc_b).to(device, non_blocking=True),
        }
        if force_s1_only:
            b["s2"] = None
            b["s2_valid_mask"] = None
            b["s2_cloud_prob"] = None
        else:
            s2_list, vm_list, cp_list = [], [], []
            for r, c in chunk:
                cp_sub = s2_cp[r : r + tile_size, c : c + tile_size]
                vm_sub = s2_vm[r : r + tile_size, c : c + tile_size]
                clear = (cp_sub < 0.50) & (vm_sub > 0)
                s2_list.append(s2[:, r : r + tile_size, c : c + tile_size] * clear[None, :, :].astype(np.float32))
                vm_list.append(clear.astype(np.uint8))
                cp_list.append(np.where(clear, cp_sub, 1.0).astype(np.float32))
            b["s2"] = torch.from_numpy(np.stack(s2_list, axis=0)).to(device, non_blocking=True)
            b["s2_valid_mask"] = torch.from_numpy(np.stack(vm_list, axis=0)).to(device, non_blocking=True)
            b["s2_cloud_prob"] = torch.from_numpy(np.stack(cp_list, axis=0)).to(device, non_blocking=True)
        t_tile_blend += time.perf_counter() - t0_c

        torch.cuda.synchronize()
        t0_g = time.perf_counter()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model.forward_batch(b, force_s1_only=force_s1_only, include_teacher=False)
        probs = torch.sigmoid(out["logits"].float() / float(temperature)).squeeze(1).cpu().numpy()
        torch.cuda.synchronize()
        t_gpu_fwd += time.perf_counter() - t0_g

        t0_b = time.perf_counter()
        for k, (r, c) in enumerate(chunk):
            prob_acc[r : r + tile_size, c : c + tile_size] += probs[k] * win
            weight_acc[r : r + tile_size, c : c + tile_size] += win
        t_tile_blend += time.perf_counter() - t0_b

    t0_d = time.perf_counter()
    prob_full = prob_acc / np.maximum(weight_acc, 1e-6)
    t_tile_blend += time.perf_counter() - t0_d

    return {
        "prob_full": prob_full,
        "weight_acc": weight_acc,
        "t_gpu_ms": t_gpu_fwd * 1000.0,
        "t_cpu_blend_ms": t_tile_blend * 1000.0,
    }


def main() -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "CUDA GPU required for RTX 5060 Ti latency audit"
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[LATENCY] GPU: {gpu_name} | Scene: {W2W_SCENE_NPZ.name} (2560x2560, 81 tiles @ stride 256)", flush=True)

    # Verify naive vs protected Hann corner weight audit
    naive_w = np.outer(np.hanning(512), np.hanning(512))
    prot_w = make_protected_hann_2d(512, floor=0.05)
    assert float(naive_w[0, 0]) == 0.0, "Naive Hann corner must be 0.0 (proving 0/0 NaN hazard)"
    assert float(prot_w[0, 0]) >= 0.00249, f"Protected Hann corner too small: {prot_w[0,0]}"

    with np.load(W2W_SCENE_NPZ) as z:
        scene = {
            "s1_post": z["s1_post"].astype(np.float32),
            "s2_post": z["s2_post"].astype(np.float32),
            "covariates_v2": z["covariates_v2"].astype(np.float32),
            "hydro_scalars": z["hydro_scalars"].astype(np.float32),
            "flow_dir": z["flow_dir"].astype(np.uint8),
            "jrc_perm_water": z["jrc_perm_water"].astype(np.uint8),
            "s2_valid_mask": z["s2_valid_mask"].astype(np.uint8),
            "s2_cloud_prob": z["s2_cloud_prob"].astype(np.float32),
        }

    manifest = json.loads(MANIFEST_JSON.read_text(encoding="utf-8"))

    # Benchmark matrix: Ours_Full across batch_size = 1, 4, 8 (both modes), plus key baselines at batch_size = 4
    bench_jobs = [
        ("Ours_Full_Published", "Ours_Full", "s1_only", [1, 4, 8]),
        ("Ours_Full_Published", "Ours_Full", "s1_s2_cloud_filtered", [1, 4, 8]),
        ("G0_NoGraph", "Ours_A3", "s1_only", [4]),
        ("G0_NoGraph", "Ours_A3", "s1_s2_cloud_filtered", [4]),
        ("D2_SegFormer_B2", "D2_SegFormer_B2", "s1_only", [4]),
        ("D2_SegFormer_B2", "D2_SegFormer_B2", "s1_s2_cloud_filtered", [4]),
        ("D3_ConvNeXt_UPerNet", "D3_ConvNeXt_UPerNet", "s1_only", [4]),
        ("D3_ConvNeXt_UPerNet", "D3_ConvNeXt_UPerNet", "s1_s2_cloud_filtered", [4]),
        ("D4_RS_Foundation", "D4_RS_Foundation", "s1_only", [4]),
        ("D4_RS_Foundation", "D4_RS_Foundation", "s1_s2_cloud_filtered", [4]),
    ]

    n_warmup = 3
    n_repeats = 20
    rows: List[Dict[str, Any]] = []

    for model_id, ckpt_key, mode, batch_sizes in bench_jobs:
        model, _ = load_model_ckpt(ckpt_key, 42, device)
        model.eval()
        n_params = int(sum(p.numel() for p in model.parameters()))
        t_key = "T_s1" if mode == "s1_only" else "T_mm"
        temp = float(manifest["deep_models"][model_id]["seeds"]["42"][t_key])
        force_s1 = mode == "s1_only"

        for bs in batch_sizes:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

            # Warmup
            for _ in range(n_warmup):
                _ = run_batched_81tile_inference(model, scene, device, force_s1, bs, temp)

            torch.cuda.reset_peak_memory_stats(device)
            total_ms_list: List[float] = []
            gpu_ms_list: List[float] = []
            cpu_ms_list: List[float] = []
            last_res = None

            for _ in range(n_repeats):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                res = run_batched_81tile_inference(model, scene, device, force_s1, bs, temp)
                torch.cuda.synchronize()
                total_ms_list.append((time.perf_counter() - t0) * 1000.0)
                gpu_ms_list.append(res["t_gpu_ms"])
                cpu_ms_list.append(res["t_cpu_blend_ms"])
                last_res = res

            peak_vram_mb = float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0))
            prob_full = last_res["prob_full"]
            w_acc = last_res["weight_acc"]
            n_nan = int(np.isnan(prob_full).sum())
            n_inf = int(np.isinf(prob_full).sum())
            min_w = float(w_acc.min())
            corner_w = float(min(w_acc[0, 0], w_acc[0, -1], w_acc[-1, 0], w_acc[-1, -1]))
            assert n_nan == 0 and n_inf == 0, f"Found NaN/Inf in blended output for {model_id}!"
            assert corner_w > 0.0, f"Zero corner weight for {model_id}!"

            p50 = float(np.percentile(total_ms_list, 50))
            p95 = float(np.percentile(total_ms_list, 95))
            mean_ms = float(np.mean(total_ms_list))
            sd_ms = float(np.std(total_ms_list, ddof=1))
            km2_per_s = float(SCENE_AREA_KM2 / (p50 / 1000.0))

            row = {
                "gpu_name": gpu_name,
                "precision": "bf16_amp",
                "scene_px": "2560x2560",
                "n_tiles": 81,
                "tile_size": 512,
                "stride": 256,
                "n_warmup": n_warmup,
                "n_repeats": n_repeats,
                "model_id": model_id,
                "mode": mode,
                "batch_size": bs,
                "n_params_m": round(n_params / 1e6, 3),
                "total_p50_ms": round(p50, 2),
                "total_p95_ms": round(p95, 2),
                "total_mean_ms": round(mean_ms, 2),
                "total_sd_ms": round(sd_ms, 2),
                "gpu_fwd_p50_ms": round(float(np.percentile(gpu_ms_list, 50)), 2),
                "cpu_tile_blend_p50_ms": round(float(np.percentile(cpu_ms_list, 50)), 2),
                "ms_per_tile_p50": round(p50 / 81.0, 2),
                "throughput_km2_per_s": round(km2_per_s, 1),
                "peak_vram_mb": round(peak_vram_mb, 1),
                "hann_min_weight": round(min_w, 6),
                "hann_corner_weight": round(corner_w, 6),
                "n_nan_pixels": n_nan,
                "n_inf_pixels": n_inf,
            }
            rows.append(row)
            print(
                f"  {model_id:20s} | {mode:20s} | bs={bs} | P50={p50:7.1f} ms (P95={p95:7.1f} ms) | "
                f"GPU={row['gpu_fwd_p50_ms']:6.1f}ms CPU={row['cpu_tile_blend_p50_ms']:5.1f}ms | "
                f"VRAM={peak_vram_mb:6.1f} MB | {km2_per_s:5.1f} km2/s | NaN={n_nan} corner_w={corner_w:.4f}",
                flush=True,
            )

        del model
        torch.cuda.empty_cache()
        gc.collect()

    df = pd.DataFrame(rows)
    tmp = OUT_CSV.with_suffix(".csv.tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, OUT_CSV)
    print(f"\n[LATENCY] Saved {OUT_CSV} ({len(df)} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
