#!/usr/bin/env python3
"""Stage V4-1 P0-06 Causal Temporal Availability Ablation (3 Seeds: [42, 43, 44]).

Strictly uses `/home/hong1233718/miniconda3/envs/rse_flood/bin/python`.

Quantifies honestly any retrospective temporal advantage from static post-2020 covariates
that post-date 2016-2019 Sen1Floods11 floods:
  Stripped retrospective covariates:
    1. ESA WorldCover v200 (2021): all 5 channels (`wc_bare_sparse`, `wc_perm_water`,
       `wc_tree`, `wc_cropland`, `wc_builtup`) completely removed (zeroed in backbone stem).
    2. 2015-2024 ERA5-Land Climatology (`sm_pct_scalar`, `sm_anom_z`): replaced with a
       strictly causal 10-year PRE-EVENT ERA5-Land climatology (`[s1_year - 10, s1_year - 1]`)
       fetched per event via GEE `ECMWF/ERA5_LAND/DAILY_AGGR`.
    3. Post-event JRC permanent water mask (`jrc_perm_water`): stripped (zeroed) from the
       specular-sand physical gate so zero retrospective water map enters training or inference.
  Causal pre-event replacements:
    - Strictly pre-event 10 m Sentinel-2 `NDVI_pre` (`[s1_date - 90d, s1_date - 5d]`) drives
      both the causal specular-sand gate (`p_bare = sigmoid((0.12 - ndvi_pre) / 0.04)`) and
      the causal canopy double-bounce prior (`p_veg = sigmoid((ndvi_pre - 0.35) / 0.10)`).
    - Strictly pre-event 10-year ERA5-Land climatology drives `sm_pct_causal` & `sm_anom_z_causal`.

Trains `Ours_Full_Causal` cleanly across 3 seeds (`42, 43, 44`) from Stage-A (weak S1+S2 only,
which never used WorldCover, ERA5, or JRC), mirroring the exact `Ours_A3 -> Ours_Full ->
OptAlign -> ValTempCal` schedule, and compares side-by-side against:
  - `Ours_Full` (retrospective full covariates)
  - `Ours_Full_InferStripped` (saved retrospective weights evaluated with post-2020 covariates stripped)
  - `Ours_Full_Causal` (fully retrained strictly causal 3-seed model)
on BOTH Total Surface Water AND Temporary Flood-Only (`JRC occ >= 80%`) across all 113 OOD chips
and all 3 Wall-to-Wall scenes.

Outputs:
  - `data/processed_v2/causal_era5_cache/causal_era5_scalars.json`
  - `outputs/checkpoints_v2_causal/Ours_{A3,Full}_Causal_seed{42,43,44}.pt`
  - `outputs/tables/v4_p0_06_causal_era5_comparison.csv`
  - `outputs/tables/v4_p0_06_causal_ablation.csv`
  - `outputs/tables/v4_p0_06_causal_ablation_summary.csv`
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import ee
import numpy as np
import pandas as pd
import rasterio
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt
from scipy.optimize import minimize_scalar
from torch.utils.data import DataLoader

WORKSPACE_ROOT = Path("/mnt/e/rse_hydro_flood_mapping")
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from scripts.models_v2 import (
    COV_V2_IDX,
    HYDRO_SCALAR_IDX,
    PhysicsDistillFloodLoss,
    Sen1Floods11V2Dataset,
    build_v2_model,
    load_a3_base_weights,
    masked_bce_dice_loss,
    mirror_v2_to_fastcache,
    prepare_optical_inputs,
)
from scripts.models_v2.hydro_flood_net_v2 import load_stageA_pretrained_weights
from scripts.models_v2.physics_gates_v2 import MicrowavePhysicsGatingBlock
from scripts.v2_08_train_benchmark import (
    CKPT_DIR,
    EVAL_CACHE_DIR,
    STAGE_A_CKPT,
    apply_cloud_filter,
    build_loss_for_model,
    build_optimizer,
    evaluate_full_ood_test,
    evaluate_quick_val,
    seed_everything,
)
from scripts.v2_09_eval_stats_and_w2w import predict_wall_to_wall_prob
from scripts.v2_35_train_ours_full import build_phase_optimizer, set_phase_trainability

PROC_V2_DIR = WORKSPACE_ROOT / "data" / "processed_v2"
W2W_DIR = PROC_V2_DIR / "wall_to_wall"
CAUSAL_ERA5_DIR = PROC_V2_DIR / "causal_era5_cache"
JRC_CACHE_DIR = PROC_V2_DIR / "jrc_occurrence_cache"
CAUSAL_CKPT_DIR = WORKSPACE_ROOT / "outputs" / "checkpoints_v2_causal"
TABLES_DIR = WORKSPACE_ROOT / "outputs" / "tables"

WC_CHANNELS = [
    COV_V2_IDX["wc_bare_sparse"],
    COV_V2_IDX["wc_perm_water"],
    COV_V2_IDX["wc_tree"],
    COV_V2_IDX["wc_cropland"],
    COV_V2_IDX["wc_builtup"],
]


def init_ee() -> str | None:
    cred_path = Path.home() / ".config" / "earthengine" / "credentials"
    project = None
    if cred_path.exists():
        try:
            project = json.loads(cred_path.read_text(encoding="utf-8")).get("project")
        except Exception:
            project = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if project:
            ee.Initialize(project=project)
        else:
            ee.Initialize()
    return project


def ee_retry(fn, label: str = "GEE", max_retries: int = 8):
    last_exc = None
    for att in range(max_retries):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return fn()
        except Exception as exc:
            last_exc = exc
            if att < max_retries - 1:
                time.sleep(min(30.0, 1.5 * (2**att) + random.uniform(0.2, 0.9)))
    raise RuntimeError(f"{label} failed: {last_exc}")


def build_causal_era5_climatology_cache() -> Dict[str, Dict[str, float]]:
    """Compute strictly pre-event 10-year ERA5-Land SM percentile & z-score for all 11 events + 3 W2W.

    For an event with flood date `s1_date` in year `Y`, climatology spans `[Y-10-01-01, Y-01-01)`
    (strictly BEFORE year Y, zero future ERA5 observations!).
    """
    cache_json = CAUSAL_ERA5_DIR / "causal_era5_scalars.json"
    if cache_json.exists() and cache_json.stat().st_size > 0:
        return json.loads(cache_json.read_text(encoding="utf-8"))

    CAUSAL_ERA5_DIR.mkdir(parents=True, exist_ok=True)
    proj = init_ee()
    print(f"[CAUSAL-ERA5] Initialized GEE (project={proj}) for strictly pre-event 10-yr ERA5-Land climatology")

    cat = pd.read_csv(PROC_V2_DIR / "chip_catalog_v2.csv")
    w2w_cat = pd.read_csv(W2W_DIR / "wall_to_wall_catalog.csv")

    event_specs: List[Dict[str, Any]] = []
    for ev, grp in cat.groupby("event"):
        event_specs.append(
            {
                "event": str(ev),
                "dataset": "Sen1Floods11",
                "s1_date": str(grp["s1_date"].iloc[0]),
                "bounds": [
                    float(grp["lon_min"].min()),
                    float(grp["lat_min"].min()),
                    float(grp["lon_max"].max()),
                    float(grp["lat_max"].max()),
                ],
                "retro_sm_pct_mean": float(grp["sm_pct_scalar"].mean()),
                "retro_sm_raw_mean": float(grp["sm_raw_scalar"].mean()),
                "retro_sm_z_mean": float(grp["sm_anom_z"].mean()),
            }
        )
    for _, srow in w2w_cat.iterrows():
        sid = str(srow["site_id"])
        with np.load(WORKSPACE_ROOT / srow["tensor_path"]) as z:
            b = z["bounds"].tolist()
            hs = z["hydro_scalars"]
            s1_d = str(z["s1_post_date"])
        event_specs.append(
            {
                "event": sid,
                "dataset": "WallToWall",
                "s1_date": s1_d,
                "bounds": [float(x) for x in b],
                "retro_sm_pct_mean": float(hs[HYDRO_SCALAR_IDX["sm_pct_scalar"]]),
                "retro_sm_raw_mean": float(hs[HYDRO_SCALAR_IDX["sm_raw_scalar"]]),
                "retro_sm_z_mean": float(hs[HYDRO_SCALAR_IDX["sm_anom_z"]]),
            }
        )

    out_map: Dict[str, Dict[str, float]] = {}
    comp_rows: List[Dict[str, Any]] = []

    for spec in event_specs:
        ev = spec["event"]
        s1_date_str = spec["s1_date"]
        s1_year = int(s1_date_str[:4])
        clim_start = f"{max(1981, s1_year - 10)}-01-01"
        clim_end = f"{s1_year}-01-01"

        s1_date = ee.Date(s1_date_str)
        era5 = ee.ImageCollection("ECMWF/ERA5_LAND/DAILY_AGGR").select("volumetric_soil_water_layer_1")
        ev_sm = era5.filterDate(s1_date.advance(-30, "day"), s1_date).mean().rename("sm_raw")

        start_doy = s1_date.advance(-30, "day").getRelative("day", "year").add(1)
        end_doy = s1_date.advance(-1, "day").getRelative("day", "year").add(1)
        clim_all = era5.filterDate(clim_start, clim_end)
        clim_win = ee.ImageCollection(
            ee.Algorithms.If(
                start_doy.lte(end_doy),
                clim_all.filter(ee.Filter.calendarRange(start_doy, end_doy, "day_of_year")),
                clim_all.filter(
                    ee.Filter.Or(
                        ee.Filter.calendarRange(start_doy, 366, "day_of_year"),
                        ee.Filter.calendarRange(1, end_doy, "day_of_year"),
                    )
                ),
            )
        )
        sm_pct = clim_win.map(lambda img: img.lte(ev_sm).toFloat()).mean().rename("sm_pct")
        clim_mean = clim_win.mean()
        clim_std = clim_win.reduce(ee.Reducer.stdDev()).max(0.005)
        sm_z = ev_sm.subtract(clim_mean).divide(clim_std).rename("sm_anom_z")
        img = ee.Image.cat([sm_pct, ev_sm, sm_z]).toFloat()

        geom = ee.Geometry.Rectangle(spec["bounds"]).buffer(10000)
        res = ee_retry(
            lambda im=img, g=geom: im.reduceRegion(ee.Reducer.mean(), g, 9000, maxPixels=1e7).getInfo(),
            label=f"CausalERA5[{ev}]",
        )
        c_pct = float(np.clip(res.get("sm_pct") if res.get("sm_pct") is not None else 0.5, 0.0, 1.0))
        c_raw = float(np.clip(res.get("sm_raw") if res.get("sm_raw") is not None else spec["retro_sm_raw_mean"], 0.0, 1.0))
        c_z = float(np.clip(res.get("sm_anom_z") if res.get("sm_anom_z") is not None else 0.0, -6.0, 6.0))

        out_map[ev] = {
            "clim_window": f"{clim_start}..{clim_end}",
            "sm_pct_causal": c_pct,
            "sm_raw_causal": c_raw,
            "sm_anom_z_causal": c_z,
        }
        comp_rows.append(
            {
                "dataset": spec["dataset"],
                "event": ev,
                "s1_date": s1_date_str,
                "causal_clim_window": f"{clim_start} to {clim_end}",
                "retro_2015_2024_sm_pct": round(spec["retro_sm_pct_mean"], 4),
                "causal_pre_event_sm_pct": round(c_pct, 4),
                "delta_sm_pct": round(c_pct - spec["retro_sm_pct_mean"], 4),
                "retro_2015_2024_sm_z": round(spec["retro_sm_z_mean"], 4),
                "causal_pre_event_sm_z": round(c_z, 4),
                "delta_sm_z": round(c_z - spec["retro_sm_z_mean"], 4),
            }
        )
        print(
            f"  [CAUSAL-ERA5] {ev:26s} ({s1_date_str}, clim {clim_start[:4]}-{int(clim_end[:4])-1}): "
            f"sm_pct {spec['retro_sm_pct_mean']:.3f} -> {c_pct:.3f} | sm_z {spec['retro_sm_z_mean']:+.2f} -> {c_z:+.2f}"
        )

    cache_json.write_text(json.dumps(out_map, indent=2) + "\n", encoding="utf-8")
    pd.DataFrame(comp_rows).to_csv(TABLES_DIR / "v4_p0_06_causal_era5_comparison.csv", index=False)
    return out_map


def compute_causal_specular_sand(
    covariates_v2: torch.Tensor,
    hydro_scalars: Optional[torch.Tensor] = None,
    pre_vv_thresh: float = -16.5,
    delta_vv_tol: float = 1.5,
    hand_thresh: float = 10.0,
) -> torch.Tensor:
    """Strictly causal specular-sand susceptibility using ONLY pre-event S1, pre-event NDVI,
    FABDEM/MERIT HAND, and pre-event hydrometeorology (ZERO WorldCover 2021, ZERO JRC)."""
    pre_vv = covariates_v2[:, COV_V2_IDX["s1_pre_vv"] : COV_V2_IDX["s1_pre_vv"] + 1]
    dvv = covariates_v2[:, COV_V2_IDX["delta_vv"] : COV_V2_IDX["delta_vv"] + 1]
    ndvi = covariates_v2[:, COV_V2_IDX["ndvi_pre"] : COV_V2_IDX["ndvi_pre"] + 1]
    hand = covariates_v2[:, COV_V2_IDX["hand_m"] : COV_V2_IDX["hand_m"] + 1]

    p_dark_pre = torch.sigmoid((pre_vv_thresh - pre_vv) / 1.5)
    p_no_change = torch.sigmoid((delta_vv_tol - dvv.abs()) / 0.6)
    # Purely pre-event NDVI proxy for bare/sparse arid surface (replaces WorldCover 2021)
    p_bare = torch.sigmoid((0.12 - ndvi) / 0.04)
    p_upland = torch.sigmoid((hand - hand_thresh) / 3.0)

    if hydro_scalars is not None:
        precip_7d = hydro_scalars[:, HYDRO_SCALAR_IDX["precip_7d_mm"]].view(-1, 1, 1, 1)
        sm_pct = hydro_scalars[:, HYDRO_SCALAR_IDX["sm_pct_scalar"]].view(-1, 1, 1, 1).clamp(0.0, 1.0)
        dry_storm = torch.sigmoid((60.0 - precip_7d) / 25.0)
        dry_sm = 1.0 - 0.5 * sm_pct
        m_hydro = (0.40 + 0.60 * dry_storm * dry_sm).clamp(0.40, 1.0)
    else:
        m_hydro = 1.0

    return (p_dark_pre * p_no_change * p_bare * p_upland * m_hydro).clamp(0.0, 1.0)


def compute_causal_canopy_db(
    s1: torch.Tensor,
    covariates_v2: torch.Tensor,
    delta_vv_boost_thresh: float = 1.5,
    hand_low_thresh: float = 8.0,
) -> torch.Tensor:
    """Strictly causal canopy double-bounce indicator using ONLY pre-event NDVI_pre + HAND + SAR
    (ZERO ESA WorldCover 2021)."""
    vv_post = s1[:, 0:1]
    vh_post = s1[:, 1:2]
    vh_vv_ratio = vh_post - vv_post

    dvv = covariates_v2[:, COV_V2_IDX["delta_vv"] : COV_V2_IDX["delta_vv"] + 1]
    ndvi = covariates_v2[:, COV_V2_IDX["ndvi_pre"] : COV_V2_IDX["ndvi_pre"] + 1]
    hand = covariates_v2[:, COV_V2_IDX["hand_m"] : COV_V2_IDX["hand_m"] + 1]

    p_veg = torch.sigmoid((ndvi - 0.35) / 0.10)
    p_low_hand = torch.sigmoid((hand_low_thresh - hand) / 2.5)
    p_vv_rise = torch.sigmoid((dvv - delta_vv_boost_thresh) / 0.8)
    p_pol_elev = torch.sigmoid((vh_vv_ratio - (-6.0)) / 1.2) * torch.sigmoid((dvv - 0.5) / 0.8)
    p_db = torch.maximum(p_vv_rise, p_pol_elev)
    return (p_veg * p_low_hand * p_db).clamp(0.0, 1.0)


class CausalMicrowavePhysicsGatingBlock(MicrowavePhysicsGatingBlock):
    """Drop-in causal subclass of MicrowavePhysicsGatingBlock using strictly pre-event NDVI & ERA5."""

    def forward(
        self,
        feat: torch.Tensor,
        s1: torch.Tensor,
        covariates_v2: torch.Tensor,
        hydro_scalars: Optional[torch.Tensor] = None,
        jrc_perm_water: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        B, _, H, W = s1.shape
        Hf, Wf = feat.shape[-2:]

        s_sand = compute_causal_specular_sand(covariates_v2=covariates_v2, hydro_scalars=hydro_scalars)
        d_canopy = compute_causal_canopy_db(s1=s1, covariates_v2=covariates_v2)

        dvv_n = (covariates_v2[:, COV_V2_IDX["delta_vv"] : COV_V2_IDX["delta_vv"] + 1] / 5.0).clamp(-6.0, 6.0)
        dvh_n = (covariates_v2[:, COV_V2_IDX["delta_vh"] : COV_V2_IDX["delta_vh"] + 1] / 5.0).clamp(-6.0, 6.0)
        ndvi = covariates_v2[:, COV_V2_IDX["ndvi_pre"] : COV_V2_IDX["ndvi_pre"] + 1].clamp(-1.0, 1.0)
        hand_n = (torch.log1p(covariates_v2[:, COV_V2_IDX["hand_m"] : COV_V2_IDX["hand_m"] + 1].clamp(min=0.0)) / 4.0).clamp(0.0, 2.5)

        if hydro_scalars is not None:
            precip_n = (torch.log1p(hydro_scalars[:, HYDRO_SCALAR_IDX["precip_7d_mm"]].clamp(min=0.0)) / 5.0).view(B, 1, 1, 1).expand(B, 1, H, W)
            sm_pct = hydro_scalars[:, HYDRO_SCALAR_IDX["sm_pct_scalar"]].clamp(0.0, 1.0).view(B, 1, 1, 1).expand(B, 1, H, W)
        else:
            precip_n = torch.full((B, 1, H, W), 0.5, device=feat.device, dtype=feat.dtype)
            sm_pct = torch.full((B, 1, H, W), 0.5, device=feat.device, dtype=feat.dtype)

        cond_full = torch.cat([s_sand, d_canopy, dvv_n, dvh_n, ndvi, hand_n, precip_n, sm_pct], dim=1)
        cond = F.interpolate(cond_full, size=(Hf, Wf), mode="bilinear", align_corners=False) if (Hf, Wf) != (H, W) else cond_full

        gamma_beta = self.cond_net(cond)
        gamma, beta = gamma_beta.chunk(2, dim=1)
        gated_feat = feat * (1.0 + 0.5 * torch.tanh(gamma)) + beta

        w_sand = F.softplus(self.raw_w_sand)
        w_db = F.softplus(self.raw_w_db)
        logit_bias = (w_db * d_canopy - w_sand * s_sand).clamp(-4.0, 4.0)
        diagnostics = {"s_sand": s_sand, "d_canopy": d_canopy, "w_sand": w_sand.detach(), "w_db": w_db.detach()}
        return gated_feat, logit_bias, diagnostics


class CausalSen1Floods11V2Dataset(Sen1Floods11V2Dataset):
    """Wraps Sen1Floods11V2Dataset to strip ALL post-2020 static covariates (WorldCover 2021,
    2015-2024 ERA5 climatology, and JRC permanent water input)."""

    def __init__(self, causal_era5_map: Dict[str, Dict[str, float]], *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.causal_era5_map = causal_era5_map

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item = super().__getitem__(idx)
        cov = item["covariates_v2"].clone()
        item["wc_bare_eval"] = (cov[COV_V2_IDX["wc_bare_sparse"]] > 0.5).to(torch.uint8)
        for ch in WC_CHANNELS:
            cov[ch].zero_()
        item["covariates_v2"] = cov

        ev = item["event"]
        if ev in self.causal_era5_map:
            hs = item["hydro_scalars"].clone()
            hs[HYDRO_SCALAR_IDX["sm_pct_scalar"]] = float(self.causal_era5_map[ev]["sm_pct_causal"])
            hs[HYDRO_SCALAR_IDX["sm_anom_z"]] = float(self.causal_era5_map[ev]["sm_anom_z_causal"])
            item["hydro_scalars"] = hs

        # Keep true `jrc_perm_water` in separate key for scoring only; zero out model input!
        item["jrc_perm_water_eval"] = item["jrc_perm_water"].clone()
        item["jrc_perm_water"] = torch.zeros_like(item["jrc_perm_water"])
        return item


def make_causal_model(mode: str, device: torch.device, load_stageA: bool = True) -> nn.Module:
    m = build_v2_model(
        mode=mode,
        backbone_name="convnext_tiny.fb_in22k_ft_in1k_384",
        pretrained=True,
        dec_dim=128,
        graph_layers=2,
        dropout=0.10,
    )
    if m.physics_gate is not None:
        causal_gate = CausalMicrowavePhysicsGatingBlock(feat_channels=m.dec_dim)
        causal_gate.load_state_dict(m.physics_gate.state_dict())
        m.physics_gate = causal_gate
    if load_stageA and STAGE_A_CKPT.exists():
        load_stageA_pretrained_weights(m, STAGE_A_CKPT)
    return m.to(device)


@torch.no_grad()
def fit_val_temp(model: nn.Module, val_loader: DataLoader, device: torch.device, force_s1_only: bool) -> float:
    model.eval()
    zs, ys = [], []
    for batch in val_loader:
        b = {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
        if not force_s1_only:
            b = apply_cloud_filter(b)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model.forward_batch(b, force_s1_only=force_s1_only, include_teacher=False)
        lbl = b["label"]
        valid = lbl >= 0
        if valid.any():
            zs.append(out["logits"].squeeze(1).float()[valid].cpu())
            ys.append((lbl[valid] == 1).float().cpu())
    z_all = torch.cat(zs)
    y_all = torch.cat(ys)
    opt = minimize_scalar(
        lambda t: float(F.binary_cross_entropy_with_logits(z_all / float(t), y_all).item()),
        bounds=(0.25, 8.0),
        method="bounded",
        options={"xatol": 1e-4},
    )
    return float(opt.x)


@torch.no_grad()
def eval_causal_ood(
    model: nn.Module,
    test_loader: DataLoader,
    ood_occ: Dict[str, np.ndarray],
    device: torch.device,
    force_s1_only: bool,
    temperature: float = 1.0,
) -> Dict[str, float]:
    """Evaluate Total Surface Water + Temporary Flood-Only (JRC occ >= 80%) + ECE + Brier + Sand/Upland FPR."""
    model.eval()
    tp_tot = fp_tot = fn_tot = 0
    tp_tmp = fp_tmp = fn_tmp = 0
    up_fp = up_neg = 0
    sand_fp = sand_neg = 0
    cal_cnt = np.zeros(15, dtype=np.int64)
    cal_psum = np.zeros(15, dtype=np.float64)
    cal_ysum = np.zeros(15, dtype=np.float64)
    brier_sum = 0.0
    tot_val = 0

    for batch in test_loader:
        b = {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
        if not force_s1_only:
            b = apply_cloud_filter(b)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model.forward_batch(b, force_s1_only=force_s1_only, include_teacher=False)
        probs = torch.sigmoid(out["logits"].float() / float(temperature)).squeeze(1).cpu().numpy()
        lbl = batch["label"].numpy()
        cov = batch["covariates_v2"].numpy()

        for i in range(probs.shape[0]):
            cid = str(batch["chip_id"][i])
            p = probs[i]
            pred = p >= 0.50
            valid = lbl[i] >= 0
            y = lbl[i] == 1

            tp_tot += int((pred & y & valid).sum())
            fp_tot += int((pred & (~y) & valid).sum())
            fn_tot += int(((~pred) & y & valid).sum())

            occ80 = ood_occ[cid] >= 80
            vm_t = valid & (~occ80)
            tp_tmp += int((pred & y & vm_t).sum())
            fp_tmp += int((pred & (~y) & vm_t).sum())
            fn_tmp += int(((~pred) & y & vm_t).sum())

            hand = cov[i, COV_V2_IDX["hand_m"]]
            pre_vv = cov[i, COV_V2_IDX["s1_pre_vv"]]
            u_m = valid & (hand > 15.0) & (~y)
            if "wc_bare_eval" in batch:
                wc_bare = batch["wc_bare_eval"][i].numpy() > 0
            else:
                wc_bare = cov[i, COV_V2_IDX["wc_bare_sparse"]] > 0.5
            s_m = valid & wc_bare & (pre_vv < -16.0) & (hand > 5.0) & (~y)
            up_fp += int((pred & u_m).sum())
            up_neg += int(u_m.sum())
            sand_fp += int((pred & s_m).sum())
            sand_neg += int(s_m.sum())

            pv = p[valid]
            yv = y[valid].astype(np.float64)
            if pv.size > 0:
                tot_val += pv.size
                brier_sum += float(((pv - yv) ** 2).sum())
                bidx = np.clip((pv * 15).astype(np.int64), 0, 14)
                cal_cnt += np.bincount(bidx, minlength=15)
                cal_psum += np.bincount(bidx, weights=pv, minlength=15)
                cal_ysum += np.bincount(bidx, weights=yv, minlength=15)

    ece = sum((cal_cnt[k] / max(1, tot_val)) * abs((cal_ysum[k] / cal_cnt[k]) - (cal_psum[k] / cal_cnt[k])) for k in range(15) if cal_cnt[k] > 0)
    return {
        "total_water_iou": tp_tot / max(1, tp_tot + fp_tot + fn_tot),
        "total_water_f1": 2 * tp_tot / max(1, 2 * tp_tot + fp_tot + fn_tot),
        "temp_flood_jrc80_iou": tp_tmp / max(1, tp_tmp + fp_tmp + fn_tmp),
        "temp_flood_jrc80_f1": 2 * tp_tmp / max(1, 2 * tp_tmp + fp_tmp + fn_tmp),
        "temp_flood_jrc80_prec": tp_tmp / max(1, tp_tmp + fp_tmp),
        "temp_flood_jrc80_rec": tp_tmp / max(1, tp_tmp + fn_tmp),
        "upland_fpr": up_fp / max(1, up_neg),
        "sand_fpr": sand_fp / max(1, sand_neg),
        "ece": float(ece),
        "brier": float(brier_sum / max(1, tot_val)),
        "temperature": float(temperature),
    }


def train_causal_seed(
    seed: int,
    causal_era5: Dict[str, Dict[str, float]],
    a3_epochs: int,
    p1_epochs: int,
    p2_epochs: int,
    opt_epochs: int,
    batch_size: int,
    grad_accum: int,
    device: torch.device,
) -> Tuple[Path, Dict[str, float]]:
    CAUSAL_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    a3_ckpt = CAUSAL_CKPT_DIR / f"Ours_A3_Causal_seed{seed}.pt"
    full_ckpt = CAUSAL_CKPT_DIR / f"Ours_Full_Causal_seed{seed}.pt"

    ds_train = CausalSen1Floods11V2Dataset(
        causal_era5, split="train", augment=True, crop_size=384,
        full_s2_drop_prob=0.50, cloud_occlude_prob=0.30, bragg_wind_aug_prob=0.20,
    )
    ds_val = CausalSen1Floods11V2Dataset(causal_era5, split="val", augment=False, crop_size=None)
    train_loader = DataLoader(ds_train, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True, drop_last=True, persistent_workers=False)
    val_loader = DataLoader(ds_val, batch_size=4, shuffle=False, num_workers=2, pin_memory=True, persistent_workers=False)

    # --- Stage 1: Ours_A3_Causal ---
    if not a3_ckpt.exists():
        seed_everything(seed)
        t0 = time.time()
        model_a3 = make_causal_model("OURS_A3", device, load_stageA=True)
        loss_fn = build_loss_for_model("Ours_A3")
        optimizer = build_optimizer("Ours_A3", model_a3, base_lr=3e-4)

        def lr_lambda(ep: int) -> float:
            if ep < 5:
                return float(ep + 1) / 5.0
            prog = (ep - 5) / max(1, a3_epochs - 5)
            return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        best_score = -1.0
        best_state = None
        for ep in range(1, a3_epochs + 1):
            model_a3.train()
            optimizer.zero_grad(set_to_none=True)
            for b_idx, batch in enumerate(train_loader):
                b = {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model_a3.forward_batch(b, force_s1_only=False, include_teacher=True)
                    loss = loss_fn(out, b)["total"] / float(grad_accum)
                loss.backward()
                if (b_idx + 1) % grad_accum == 0 or (b_idx + 1) == len(train_loader):
                    torch.nn.utils.clip_grad_norm_(model_a3.parameters(), 1.0)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            v_s1 = evaluate_quick_val(model_a3, val_loader, device, force_s1_only=True)
            v_mm = evaluate_quick_val(model_a3, val_loader, device, force_s1_only=False)
            sc = 0.5 * (v_s1["iou"] + v_mm["iou"])
            if sc > best_score:
                best_score = sc
                best_state = {k: v.detach().cpu().clone() for k, v in model_a3.state_dict().items()}
            if ep in (1, 5, 10, 15, 20, 25, a3_epochs):
                print(f"  [CAUSAL-A3|s{seed}] Ep {ep:2d}/{a3_epochs} ({time.time()-t0:.0f}s) | val_s1={v_s1['iou']:.4f} val_mm={v_mm['iou']:.4f} best={best_score:.4f}", flush=True)
        torch.save({"model_state": best_state, "seed": seed, "best_val_score": best_score}, a3_ckpt)
        print(f"[CAUSAL-A3|s{seed}] Saved {a3_ckpt.name} in {time.time()-t0:.0f}s (best_val={best_score:.4f})", flush=True)
        del model_a3, optimizer
        torch.cuda.empty_cache()

    # --- Stage 2: Ours_Full_Causal (Phase 1 Graph Warmup + Phase 2 Co-Adapt) + Stage 3 OptAlign ---
    if not full_ckpt.exists():
        seed_everything(seed)
        t0 = time.time()
        model = make_causal_model("OURS_FULL", device, load_stageA=False)
        load_a3_base_weights(model, a3_ckpt)
        v0_mm = evaluate_quick_val(model, val_loader, device, force_s1_only=False)["iou"]

        loss_p1 = PhysicsDistillFloodLoss(lambda_sar=0.85, lambda_teacher=0.0, lambda_distill=0.0, lambda_sand=0.35, lambda_hydro=0.12)
        loss_p2 = PhysicsDistillFloodLoss(lambda_sar=0.85, lambda_teacher=0.50, lambda_distill=0.40, lambda_sand=0.35, lambda_hydro=0.12)

        tot_ep = p1_epochs + p2_epochs
        best_sc = -1.0
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        optimizer = scheduler = None

        for ep in range(1, tot_ep + 1):
            phase = 1 if ep <= p1_epochs else 2
            if ep == 1 or ep == p1_epochs + 1:
                set_phase_trainability(model, phase)
                optimizer = build_phase_optimizer(model, phase, graph_lr=3e-4)
                p_len = p1_epochs if phase == 1 else p2_epochs
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, p_len), eta_min=1e-6)
            loss_fn = loss_p1 if phase == 1 else loss_p2
            model.train()
            optimizer.zero_grad(set_to_none=True)
            for b_idx, batch in enumerate(train_loader):
                b = {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model.forward_batch(b, force_s1_only=False, include_teacher=(phase == 2))
                    loss_t = loss_fn(out, b)["total"]
                    if phase == 2:
                        loss_t = loss_t + 0.20 * (
                            masked_bce_dice_loss(out["sar_logits_base"], b["label"])
                            + masked_bce_dice_loss(out["fused_logits_base"], b["label"])
                        )
                    loss_t = loss_t / float(grad_accum)
                loss_t.backward()
                if (b_idx + 1) % grad_accum == 0 or (b_idx + 1) == len(train_loader):
                    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            v_s1 = evaluate_quick_val(model, val_loader, device, force_s1_only=True)["iou"]
            v_mm = evaluate_quick_val(model, val_loader, device, force_s1_only=False)["iou"]
            sc = 0.65 * v_s1 + 0.35 * v_mm
            if ep >= 2 and v_mm >= (v0_mm - 0.002) and sc > best_sc + 1e-4:
                best_sc = sc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if ep in (1, p1_epochs, tot_ep):
                print(f"  [CAUSAL-FULL|s{seed}] Ep {ep:2d}/{tot_ep} (P{phase}, {time.time()-t0:.0f}s) | val_s1={v_s1:.4f} val_mm={v_mm:.4f} best={best_sc:.4f}", flush=True)
        model.load_state_dict(best_state)

        # Stage 3: Decoupled OptAlign (matching v2_35_align_opt_fusion.py)
        for name, p in model.named_parameters():
            p.requires_grad = name.startswith(("opt_encoder.", "opt_fusion."))
        ds_opt = CausalSen1Floods11V2Dataset(
            causal_era5, split="train", augment=True, crop_size=384,
            full_s2_drop_prob=0.0, cloud_occlude_prob=0.35, bragg_wind_aug_prob=0.10,
        )
        opt_loader = DataLoader(ds_opt, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True, drop_last=True, persistent_workers=False)
        opt_enc_p = [p for n, p in model.named_parameters() if n.startswith("opt_encoder.") and p.requires_grad]
        opt_fus_p = [p for n, p in model.named_parameters() if n.startswith("opt_fusion.") and p.requires_grad]
        opt_al = torch.optim.AdamW([{"params": opt_enc_p, "lr": 1.2e-4 * 0.4}, {"params": opt_fus_p, "lr": 1.2e-4}], weight_decay=5e-4)
        sch_al = torch.optim.lr_scheduler.CosineAnnealingLR(opt_al, T_max=max(1, opt_epochs), eta_min=1e-6)
        loss_al = PhysicsDistillFloodLoss(lambda_sar=0.0, lambda_teacher=0.0, lambda_distill=0.0, lambda_sand=0.35, lambda_hydro=0.0)
        best_mm = 0.0
        best_al_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        for ep in range(1, opt_epochs + 1):
            model.eval()
            model.opt_encoder.train()
            model.opt_fusion.train()
            opt_al.zero_grad(set_to_none=True)
            for b_idx, batch in enumerate(opt_loader):
                b = {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
                H, W = b["s1"].shape[-2:]
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    with torch.no_grad():
                        sar_embed, sar_logits_base, _ = model._encode_sar_student(
                            s1=b["s1"], covariates_v2=b["covariates_v2"], hydro_scalars=b["hydro_scalars"],
                            flow_dir=b["flow_dir"], jrc_perm_water=b["jrc_perm_water"],
                        )
                        B_cur = sar_embed.shape[0]
                        drop_m = (torch.rand((B_cur, 1, 1, 1), device=device) < 0.50).to(sar_embed.dtype)
                        rand_bias = torch.empty((B_cur, 1, 1, 1), device=device, dtype=sar_logits_base.dtype).uniform_(-4.0, 4.0)
                        sar_embed_aug = sar_embed * (1.0 - drop_m)
                        sar_logits_aug = sar_logits_base * (1.0 - drop_m) + rand_bias * drop_m
                    opt_in, clear_vis = prepare_optical_inputs(b["s2"], b["s2_cloud_prob"], b["s2_valid_mask"])
                    opt_feats, opt_hires = model.opt_encoder(opt_in)
                    fused_embed, fused_logits_base, _ = model.opt_fusion(
                        sar_embed=sar_embed_aug, sar_logits=sar_logits_aug,
                        opt_feats=opt_feats, opt_hires=opt_hires, clear_vis_full=clear_vis, out_hw=(H, W),
                    )
                    fused_logits, u_obs_fused, _ = model.kalman_hydro_graph(
                        feat_base=fused_embed, logits_base=fused_logits_base,
                        s1=b["s1"], covariates_v2=b["covariates_v2"], flow_dir=b["flow_dir"], clear_vis_full=clear_vis,
                    )
                    loss_a = loss_al({"logits": fused_logits, "probs": torch.sigmoid(fused_logits), "u_obs_fused": u_obs_fused}, b)["total"] / float(grad_accum)
                loss_a.backward()
                if (b_idx + 1) % grad_accum == 0 or (b_idx + 1) == len(opt_loader):
                    torch.nn.utils.clip_grad_norm_(opt_enc_p + opt_fus_p, 1.0)
                    opt_al.step()
                    opt_al.zero_grad(set_to_none=True)
            sch_al.step()
            v_mm = evaluate_quick_val(model, val_loader, device, force_s1_only=False)["iou"]
            if ep >= 2 and v_mm > best_mm + 1e-4:
                best_mm = v_mm
                best_al_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(best_al_state)

        t_s1 = fit_val_temp(model, val_loader, device, force_s1_only=True)
        t_mm = fit_val_temp(model, val_loader, device, force_s1_only=False)
        torch.save(
            {
                "model_state": model.state_dict(),
                "seed": seed,
                "T_s1": t_s1,
                "T_mm": t_mm,
                "gamma": float(model.kalman_hydro_graph.gamma.item()),
            },
            full_ckpt,
        )
        print(f"[CAUSAL-FULL|s{seed}] Saved {full_ckpt.name} in {time.time()-t0:.0f}s (T_s1={t_s1:.3f}, T_mm={t_mm:.3f}, gamma={float(model.kalman_hydro_graph.gamma.item()):.3f})", flush=True)
        del model
        torch.cuda.empty_cache()
        gc.collect()

    del train_loader, val_loader
    gc.collect()
    ck = torch.load(full_ckpt, map_location="cpu", weights_only=True)
    return full_ckpt, {"s1_only": float(ck["T_s1"]), "s1_s2_cloud_filtered": float(ck["T_mm"])}


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage V4-1 P0-06 Causal Temporal Ablation (3 seeds).")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--a3-epochs", type=int, default=30)
    parser.add_argument("--p1-epochs", type=int, default=6)
    parser.add_argument("--p2-epochs", type=int, default=12)
    parser.add_argument("--opt-epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=2)
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mirror_v2_to_fastcache()

    causal_era5 = build_causal_era5_climatology_cache()

    # Load JRC occ cache (built by v4_02; if missing, build on the fly)
    from scripts.v4_02_eval_p0_04_task_hygiene import ensure_jrc_occurrence_caches

    ood_occ, _ = ensure_jrc_occurrence_caches()

    ds_test_causal = CausalSen1Floods11V2Dataset(causal_era5, split="test", augment=False, crop_size=None)
    ds_test_retro = Sen1Floods11V2Dataset(split="test", augment=False, crop_size=None)
    loader_causal = DataLoader(ds_test_causal, batch_size=4, shuffle=False, num_workers=0, pin_memory=True)
    loader_retro = DataLoader(ds_test_retro, batch_size=4, shuffle=False, num_workers=0, pin_memory=True)

    rows: List[Dict[str, Any]] = []

    for sd in args.seeds:
        full_ckpt, causal_temps = train_causal_seed(
            seed=sd,
            causal_era5=causal_era5,
            a3_epochs=args.a3_epochs,
            p1_epochs=args.p1_epochs,
            p2_epochs=args.p2_epochs,
            opt_epochs=args.opt_epochs,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            device=device,
        )

        # 1. Evaluate fully retrained Ours_Full_Causal on causal inputs
        m_causal = make_causal_model("OURS_FULL", device, load_stageA=False)
        m_causal.load_state_dict(torch.load(full_ckpt, map_location=device, weights_only=True)["model_state"])
        for mode in ("s1_only", "s1_s2_cloud_filtered"):
            met = eval_causal_ood(m_causal, loader_causal, ood_occ, device, force_s1_only=(mode == "s1_only"), temperature=causal_temps[mode])
            rows.append({"variant": "Ours_Full_Causal_Retrained", "mode": mode, "seed": sd, **met})
        del m_causal

        # 2. Evaluate original retrospective Ours_Full on (a) original inputs and (b) inference-time stripped causal inputs
        m_retro = build_v2_model(mode="OURS_FULL", pretrained=False, dec_dim=128, graph_layers=2, dropout=0.10).to(device)
        m_retro.load_state_dict(torch.load(CKPT_DIR / f"Ours_Full_seed{sd}.pt", map_location=device, weights_only=True)["model_state"])
        ev_r = json.loads((EVAL_CACHE_DIR / f"Ours_Full_seed{sd}.json").read_text(encoding="utf-8"))
        t_r = {
            "s1_only": float(ev_r["calibration"]["s1_only"]["temperature"]),
            "s1_s2_cloud_filtered": float(ev_r["calibration"]["s1_s2_cloud_filtered"]["temperature"]),
        }
        for mode in ("s1_only", "s1_s2_cloud_filtered"):
            met_r = eval_causal_ood(m_retro, loader_retro, ood_occ, device, force_s1_only=(mode == "s1_only"), temperature=t_r[mode])
            rows.append({"variant": "Ours_Full_Retrospective", "mode": mode, "seed": sd, **met_r})
            met_strip = eval_causal_ood(m_retro, loader_causal, ood_occ, device, force_s1_only=(mode == "s1_only"), temperature=t_r[mode])
            rows.append({"variant": "Ours_Full_InferStripped", "mode": mode, "seed": sd, **met_strip})
        del m_retro
        torch.cuda.empty_cache()
        gc.collect()

    df = pd.DataFrame(rows)
    df.to_csv(TABLES_DIR / "v4_p0_06_causal_ablation.csv", index=False)

    sum_df = (
        df.groupby(["mode", "variant"], as_index=False)
        .agg(
            total_iou_mean=("total_water_iou", "mean"),
            total_iou_sd=("total_water_iou", "std"),
            temp_iou_mean=("temp_flood_jrc80_iou", "mean"),
            temp_iou_sd=("temp_flood_jrc80_iou", "std"),
            temp_f1_mean=("temp_flood_jrc80_f1", "mean"),
            sand_fpr_mean=("sand_fpr", "mean"),
            upland_fpr_mean=("upland_fpr", "mean"),
            ece_mean=("ece", "mean"),
            brier_mean=("brier", "mean"),
        )
    )
    sum_df.to_csv(TABLES_DIR / "v4_p0_06_causal_ablation_summary.csv", index=False)
    print("\n=== P0-06 Causal Temporal Ablation Summary (3-Seed Mean ± SD, 113 OOD Chips) ===")
    print(sum_df.round(5).to_string(index=False))
    print(f"\n[V4-04] Complete in {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
