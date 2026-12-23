#!/usr/bin/env python3
"""Stage V4-3 Step 1: Cryptographic Model Freeze Manifest (`P0-05` Hygiene).

Locks exact SHA-256 hashes, file sizes, parameter counts, and validation-only
(`Pakistan + Mekong`) scalar temperatures (`T_s1`, `T_mm`) of ALL frozen models
and classical/index thresholds BEFORE any External E7 dataset is downloaded or touched.

Output (atomic write):
  - `outputs/tables/v4_3_frozen_models_manifest.json`
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

WORKSPACE_ROOT = Path("/mnt/e/rse_hydro_flood_mapping")
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from torch.utils.data import DataLoader
from scripts.models_v2 import Sen1Floods11V2Dataset
from scripts.v4_02_eval_p0_04_task_hygiene import load_model_ckpt
from scripts.v4_2_common import fit_validation_temperature

CKPT_V2_DIR = WORKSPACE_ROOT / "outputs" / "checkpoints_v2"
CKPT_V4_2_DIR = WORKSPACE_ROOT / "outputs" / "checkpoints_v4_2"
EVAL_CACHE_V2 = WORKSPACE_ROOT / "outputs" / "tables" / "v2_eval_cache"
TABLES_DIR = WORKSPACE_ROOT / "outputs" / "tables"
OUT_MANIFEST = TABLES_DIR / "v4_3_frozen_models_manifest.json"
SEEDS = [42, 43, 44]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_v2_temps(model_key: str, seed: int) -> Dict[str, float]:
    p = EVAL_CACHE_V2 / f"{model_key}_seed{seed}.json"
    if not p.exists():
        raise FileNotFoundError(f"Missing V2 validation calibration cache: {p}")
    cal = json.loads(p.read_text(encoding="utf-8")).get("calibration", {})
    out: Dict[str, float] = {}
    for mk in ("s1_only", "s1_s2_cloud_filtered"):
        if mk in cal and isinstance(cal[mk], dict) and "temperature" in cal[mk]:
            out[mk] = float(cal[mk]["temperature"])
    return out


def _fit_adfi_val_logistic() -> List[float]:
    """Compute & lock exact Sen1Floods11 VAL-only logistic calibration weights for SAR_ADFI."""
    import pandas as pd
    from scipy.optimize import minimize
    from scripts.v4_2_04_e6_fairness_baselines import _compute_adfi_map

    cat = pd.read_csv(WORKSPACE_ROOT / "data" / "processed_v2" / "chip_catalog_v2.csv")
    val_cids = cat[cat["split"] == "val"]["chip_id"].tolist()
    val_x, val_y = [], []
    for cid in val_cids:
        pt = Path("/tmp/rse_flood_fastcache/processed_v2_pt") / f"{cid}.pt"
        if pt.exists():
            d = torch.load(pt, map_location="cpu", weights_only=True)
            vv = d["s1"].numpy()[0]
            lbl = d["label"].numpy()
            jrc = d["jrc_perm_water"].numpy() > 0
            s1v = d["s1_valid_mask"].numpy() > 0
        else:
            with np.load(WORKSPACE_ROOT / "data" / "processed_v2" / f"{cid}.npz") as z:
                vv = z["s1"][0]
                lbl = z["label"]
                jrc = z["jrc_perm_water"] > 0
                s1v = z["s1_valid_mask"] > 0
        valid_tmp = (lbl >= 0) & s1v & (~jrc)
        if not valid_tmp.any():
            continue
        adfi, _ = _compute_adfi_map(vv, cid)
        a_s = np.clip(adfi[valid_tmp][::16], -60.0, 20.0)
        v_s = np.clip(vv[valid_tmp][::16], -35.0, 5.0)
        val_x.append(np.stack([a_s, v_s], axis=1))
        val_y.append((lbl[valid_tmp][::16] == 1).astype(np.float64))
    vx = np.concatenate(val_x, axis=0)
    vy = np.concatenate(val_y, axis=0)

    def _nll(w):
        z = np.clip(w[0] * vx[:, 0] + w[1] * vx[:, 1] + w[2], -20.0, 20.0)
        p = 1.0 / (1.0 + np.exp(-z))
        return float(-np.mean(vy * np.log(np.clip(p, 1e-6, 1.0)) + (1.0 - vy) * np.log(np.clip(1.0 - p, 1e-6, 1.0))))

    w_opt = minimize(_nll, x0=[-0.15, -0.30, -6.0], method="BFGS").x
    return [float(x) for x in w_opt]


def main() -> int:
    # Ensure external E7 directory does not already contain evaluated predictions
    ext_dir = WORKSPACE_ROOT / "data" / "external_e7"
    pre_e7_exists = ext_dir.exists() and any(ext_dir.glob("*.npz"))

    deep_specs: List[Dict[str, Any]] = [
        {"model_id": "Ours_Full_Published", "source": "v2", "ckpt_prefix": "Ours_Full", "dir": CKPT_V2_DIR, "modes": ["s1_only", "s1_s2_cloud_filtered"]},
        {"model_id": "G0_NoGraph", "alias": "Ours_A3", "source": "v2", "ckpt_prefix": "Ours_A3", "dir": CKPT_V2_DIR, "modes": ["s1_only", "s1_s2_cloud_filtered"]},
        {"model_id": "G1_Unconditional_U1", "source": "v4_2_e2", "ckpt_prefix": "G1_Unconditional_U1", "dir": CKPT_V4_2_DIR, "modes": ["s1_only", "s1_s2_cloud_filtered"]},
        {"model_id": "G3_VarianceOnly", "source": "v4_2_e2", "ckpt_prefix": "G3_VarianceOnly", "dir": CKPT_V4_2_DIR, "modes": ["s1_only", "s1_s2_cloud_filtered"]},
        {"model_id": "E4_Sand_Only", "source": "v4_2_e4", "ckpt_prefix": "E4_Sand_Only", "dir": CKPT_V4_2_DIR, "modes": ["s1_only", "s1_s2_cloud_filtered"]},
        {"model_id": "D2_SegFormer_B2", "source": "v2", "ckpt_prefix": "D2_SegFormer_B2", "dir": CKPT_V2_DIR, "modes": ["s1_only", "s1_s2_cloud_filtered"]},
        {"model_id": "D3_ConvNeXt_UPerNet", "source": "v2", "ckpt_prefix": "D3_ConvNeXt_UPerNet", "dir": CKPT_V2_DIR, "modes": ["s1_only", "s1_s2_cloud_filtered"]},
        {"model_id": "D1_ResUNet_Pre", "source": "v2", "ckpt_prefix": "D1_ResUNet_Pre", "dir": CKPT_V2_DIR, "modes": ["s1_only", "s1_s2_cloud_filtered"]},
        {"model_id": "D4_RS_Foundation", "source": "v2", "ckpt_prefix": "D4_RS_Foundation", "dir": CKPT_V2_DIR, "modes": ["s1_only", "s1_s2_cloud_filtered"]},
        {"model_id": "Opt2_S2_SegFormer_B2", "source": "v4_2_e6_opt2", "ckpt_prefix": "Opt2_S2_SegFormer_B2", "dir": CKPT_V4_2_DIR, "modes": ["s1_s2_cloud_filtered"]},
    ]

    frozen_deep: Dict[str, Any] = {}
    total_ckpts = 0

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds_val = Sen1Floods11V2Dataset(split="val", augment=False, crop_size=None)
    val_loader = DataLoader(ds_val, batch_size=4, shuffle=False, num_workers=2, pin_memory=True)

    for spec in deep_specs:
        mid = spec["model_id"]
        seeds_entry: Dict[str, Any] = {}
        for sd in SEEDS:
            ckpt_path = spec["dir"] / f"{spec['ckpt_prefix']}_seed{sd}.pt"
            if not ckpt_path.exists():
                raise FileNotFoundError(f"Missing required checkpoint to freeze: {ckpt_path}")
            ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            assert "model_state" in ck, f"Checkpoint missing model_state: {ckpt_path}"
            n_params = int(sum(v.numel() for v in ck["model_state"].values() if isinstance(v, torch.Tensor)))

            if spec["source"] == "v2":
                temps = _load_v2_temps(spec["ckpt_prefix"], sd)
                t_s1 = temps.get("s1_only")
                t_mm = temps.get("s1_s2_cloud_filtered")
                if t_s1 is None or t_mm is None:
                    mdl, _ = load_model_ckpt(spec["ckpt_prefix"], sd, device)
                    if t_s1 is None:
                        t_s1 = float(fit_validation_temperature(mdl, val_loader, device, force_s1_only=True)["temperature"])
                    if t_mm is None:
                        t_mm = float(fit_validation_temperature(mdl, val_loader, device, force_s1_only=False)["temperature"])
                    del mdl
                    torch.cuda.empty_cache()
            elif spec["source"] in ("v4_2_e2", "v4_2_e4"):
                t_s1 = float(ck["T_s1"])
                t_mm = float(ck["T_mm"])
            elif spec["source"] == "v4_2_e6_opt2":
                t_s1 = None
                t_mm = float(ck["T_mm"])
            else:
                raise ValueError(spec["source"])

            seeds_entry[str(sd)] = {
                "checkpoint_path": str(ckpt_path.relative_to(WORKSPACE_ROOT)),
                "sha256": sha256_file(ckpt_path),
                "size_bytes": int(ckpt_path.stat().st_size),
                "n_state_params": n_params,
                "T_s1": t_s1,
                "T_mm": t_mm,
            }
            total_ckpts += 1

        frozen_deep[mid] = {
            "source": spec["source"],
            "alias": spec.get("alias"),
            "modes": spec["modes"],
            "decision_threshold": 0.50,
            "val_calibration_events": ["Pakistan", "Mekong"],
            "seeds": seeds_entry,
        }

    classical_cal = json.loads((TABLES_DIR / "v2_classical_baselines.json").read_text(encoding="utf-8"))["calibration"]
    adfi_val_w = _fit_adfi_val_logistic()

    manifest = {
        "schema_version": "v4_3_freeze_v1",
        "frozen_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "protocol_statement": (
            "Cryptographic lock of all model weights, validation-only scalar temperatures (Pakistan+Mekong), "
            "and classical/index thresholds BEFORE accessing or downloading External E7 flood data. "
            "ZERO threshold tuning or hyperparameter modification permitted on External E7."
        ),
        "external_e7_preexisting_tensors_at_freeze": bool(pre_e7_exists),
        "total_frozen_deep_checkpoints": int(total_ckpts),
        "deep_models": frozen_deep,
        "classical_and_index_models": {
            "B2_BiTemp_CD": {
                "bitemp_dvv_db": float(classical_cal["bitemp_dvv_db"]),
                "bitemp_dvh_db": float(classical_cal["bitemp_dvh_db"]),
                "hand_max_m": 15.0,
                "calibration_source": "Sen1Floods11 train/val (outputs/tables/v2_classical_baselines.json)",
            },
            "SAR_ADFI_CD_HAND": {
                "tau_adfi": -2.0,
                "tau_vv_db": -16.0,
                "hand_max_m": 15.0,
                "focal_median_px": 3,
                "val_logistic_weights_adfi_vv_bias": adfi_val_w,
                "calibration_source": "Sen1Floods11 train threshold + val logistic (v4_2_04_e6_fairness_baselines.py)",
            },
            "SAR_ADFI_PublishedDefault": {
                "tau_adfi": -14.0,
                "tau_vv_db": -15.0,
                "hand_max_m": None,
                "focal_median_px": 0,
                "val_logistic_weights_adfi_vv_bias": adfi_val_w,
                "calibration_source": "Zhang et al. (2026) RSE published default",
            },
            "Opt1_MNDWI_Thresh": {
                "tau_mndwi": 0.220,
                "val_logistic_slope_a": 14.157,
                "calibration_source": "Sen1Floods11 train threshold + val logistic (v4_2_04_e6_fairness_baselines.py)",
            },
        },
    }

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    tmp = OUT_MANIFEST.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    os.replace(tmp, OUT_MANIFEST)

    print(f"[FREEZE] Locked {total_ckpts} deep checkpoints + 4 classical/index configs -> {OUT_MANIFEST}")
    print(f"[FREEZE] external_e7_preexisting_tensors_at_freeze = {pre_e7_exists}")
    for mid, blk in frozen_deep.items():
        ts1 = [blk["seeds"][str(s)]["T_s1"] for s in SEEDS]
        tmm = [blk["seeds"][str(s)]["T_mm"] for s in SEEDS]
        h42 = blk["seeds"]["42"]["sha256"][:12]
        print(f"  {mid:24s} | s42 sha256={h42}... | T_s1={ts1} | T_mm={tmm}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
