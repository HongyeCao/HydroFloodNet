#!/usr/bin/env python3
"""Stage V2-3.5 Validation-Only Post-Hoc Temperature Scaling for `Ours` Models.

Fits a SINGLE scalar temperature `T_mode` (`s1_only` and `s1_s2_cloud_filtered` separately)
strictly on the geographic Validation split (`Pakistan + Mekong`, 58 chips) by minimizing
valid-pixel binary cross-entropy (NLL), with ZERO test-set access.

Because `sigmoid(logits / T)` is strictly monotonic around `0` (`p = 0.50` invariant for all
`T > 0`), calibration preserves pooled IoU, F1, Precision, Recall, Upland FPR, and Sand FPR
identically while eliminating probability over-confidence (ECE / Brier inflation).

Updates `outputs/tables/v2_eval_cache/{model}_seed{seed}.json` for `Ours_A0..Ours_Full`
and exports `outputs/tables/v2_calibration_summary.json`.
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
import torch
import torch.nn.functional as F
from scipy.optimize import minimize_scalar
from torch.utils.data import DataLoader

WORKSPACE_ROOT = Path("/mnt/e/rse_hydro_flood_mapping")
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from scripts.models_v2 import Sen1Floods11V2Dataset
from scripts.v2_08_train_benchmark import (
    CKPT_DIR,
    EVAL_CACHE_DIR,
    apply_cloud_filter,
    evaluate_full_ood_test,
    instantiate_model,
)

OURS_MODELS = ["Ours_A0", "Ours_A1", "Ours_A2", "Ours_A3", "Ours_Full"]
CAL_SUMMARY_JSON = WORKSPACE_ROOT / "outputs" / "tables" / "v2_calibration_summary.json"


def _compute_ece_np(probs: np.ndarray, targets: np.ndarray, n_bins: int = 15) -> float:
    n = probs.size
    if n == 0:
        return 0.0
    bidx = np.clip((probs * n_bins).astype(np.int64), 0, n_bins - 1)
    cnt = np.bincount(bidx, minlength=n_bins)
    psum = np.bincount(bidx, weights=probs, minlength=n_bins)
    ysum = np.bincount(bidx, weights=targets, minlength=n_bins)
    ece = 0.0
    for i in range(n_bins):
        if cnt[i] > 0:
            ece += (cnt[i] / n) * abs((ysum[i] / cnt[i]) - (psum[i] / cnt[i]))
    return float(ece)


@torch.no_grad()
def fit_validation_temperature(
    model: torch.nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    force_s1_only: bool,
    t_bounds: Tuple[float, float] = (0.25, 8.0),
) -> Dict[str, float]:
    """Fit a single scalar temperature `T` strictly on the geographic Validation split."""
    model.eval()
    logits_chunks: List[torch.Tensor] = []
    target_chunks: List[torch.Tensor] = []

    for batch in val_loader:
        b = {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
        if not force_s1_only:
            b = apply_cloud_filter(b)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model.forward_batch(b, force_s1_only=force_s1_only, include_teacher=False)
        lbl = b["label"]
        valid = lbl >= 0
        if valid.any():
            z = out["logits"].squeeze(1).float()[valid].cpu()
            y = (lbl[valid] == 1).float().cpu()
            logits_chunks.append(z)
            target_chunks.append(y)

    z_all = torch.cat(logits_chunks, dim=0)
    y_all = torch.cat(target_chunks, dim=0)

    def nll_of_T(t_val: float) -> float:
        return float(F.binary_cross_entropy_with_logits(z_all / float(t_val), y_all, reduction="mean").item())

    val_nll_raw = nll_of_T(1.0)
    opt = minimize_scalar(nll_of_T, bounds=t_bounds, method="bounded", options={"xatol": 1e-4})
    t_opt = float(opt.x)
    val_nll_cal = float(opt.fun)

    p_raw = torch.sigmoid(z_all).numpy()
    p_cal = torch.sigmoid(z_all / t_opt).numpy()
    y_np = y_all.numpy()

    return {
        "temperature": round(t_opt, 5),
        "val_nll_raw": round(val_nll_raw, 6),
        "val_nll_cal": round(val_nll_cal, 6),
        "val_ece_raw": round(_compute_ece_np(p_raw, y_np), 6),
        "val_ece_cal": round(_compute_ece_np(p_cal, y_np), 6),
        "val_valid_pixels": int(z_all.numel()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Validation-only temperature calibration for Ours models.")
    parser.add_argument("--models", nargs="+", default=OURS_MODELS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds_val = Sen1Floods11V2Dataset(split="val", augment=False, crop_size=None)
    ds_test = Sen1Floods11V2Dataset(split="test", augment=False, crop_size=None)
    val_loader = DataLoader(ds_val, batch_size=4, shuffle=False, num_workers=4, pin_memory=True)
    test_loader = DataLoader(ds_test, batch_size=4, shuffle=False, num_workers=4, pin_memory=True)

    summary: Dict[str, Any] = {"models": {}}

    for mname in args.models:
        summary["models"][mname] = {}
        for sd in args.seeds:
            ckpt_path = CKPT_DIR / f"{mname}_seed{sd}.pt"
            eval_path = EVAL_CACHE_DIR / f"{mname}_seed{sd}.json"
            if not ckpt_path.exists() or not eval_path.exists():
                raise FileNotFoundError(f"Missing checkpoint or eval cache for {mname} seed={sd}")

            model = instantiate_model(mname, use_stageA=False).to(device)
            sd_dict = torch.load(ckpt_path, map_location=device, weights_only=True)["model_state"]
            model.load_state_dict(sd_dict)
            model.eval()

            ev = json.loads(eval_path.read_text(encoding="utf-8"))
            raw_s1_ece = ev.get("calibration", {}).get("s1_only", {}).get("test_ece_raw", ev["test_s1_only"]["ece"])
            raw_mm_ece = ev.get("calibration", {}).get("s1_s2_cloud_filtered", {}).get("test_ece_raw", ev["test_s1_s2"]["ece"])
            raw_s1_iou = ev["test_s1_only"]["pooled_iou"]
            raw_mm_iou = ev["test_s1_s2"]["pooled_iou"]

            cal_s1 = fit_validation_temperature(model, val_loader, device, force_s1_only=True)
            cal_mm = fit_validation_temperature(model, val_loader, device, force_s1_only=False)

            test_s1 = evaluate_full_ood_test(model, test_loader, device, force_s1_only=True, temperature=cal_s1["temperature"])
            test_mm = evaluate_full_ood_test(model, test_loader, device, force_s1_only=False, temperature=cal_mm["temperature"])

            # Verify IoU invariance under scalar temperature scaling
            assert abs(test_s1["pooled_iou"] - raw_s1_iou) < 1e-6, f"IoU drift on s1_only: {test_s1['pooled_iou']} vs {raw_s1_iou}"
            assert abs(test_mm["pooled_iou"] - raw_mm_iou) < 1e-6, f"IoU drift on s1_s2: {test_mm['pooled_iou']} vs {raw_mm_iou}"

            cal_s1["test_ece_raw"] = round(float(raw_s1_ece), 6)
            cal_s1["test_ece_cal"] = round(float(test_s1["ece"]), 6)
            cal_s1["test_brier_cal"] = round(float(test_s1["brier"]), 6)

            cal_mm["test_ece_raw"] = round(float(raw_mm_ece), 6)
            cal_mm["test_ece_cal"] = round(float(test_mm["ece"]), 6)
            cal_mm["test_brier_cal"] = round(float(test_mm["brier"]), 6)

            ev["calibration"] = {
                "method": "validation_only_scalar_temperature_scaling",
                "val_events": ["Pakistan", "Mekong"],
                "s1_only": cal_s1,
                "s1_s2_cloud_filtered": cal_mm,
            }
            ev["test_s1_only"] = test_s1
            ev["test_s1_s2"] = test_mm

            tmp_ev = eval_path.with_suffix(".json.tmp")
            tmp_ev.write_text(json.dumps(ev, indent=2) + "\n", encoding="utf-8")
            os.replace(tmp_ev, eval_path)

            summary["models"][mname][str(sd)] = {"s1_only": cal_s1, "s1_s2_cloud_filtered": cal_mm}
            print(
                f"[CAL] {mname:10s} s{sd} | "
                f"s1_only: T={cal_s1['temperature']:.3f} ECE {cal_s1['test_ece_raw']:.4f}->{cal_s1['test_ece_cal']:.4f} (IoU={test_s1['pooled_iou']:.4f}) | "
                f"s1_s2: T={cal_mm['temperature']:.3f} ECE {cal_mm['test_ece_raw']:.4f}->{cal_mm['test_ece_cal']:.4f} (IoU={test_mm['pooled_iou']:.4f})"
            )

            del model
            torch.cuda.empty_cache()

    CAL_SUMMARY_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[CAL] Complete in {time.time() - t0:.1f}s -> {CAL_SUMMARY_JSON}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
