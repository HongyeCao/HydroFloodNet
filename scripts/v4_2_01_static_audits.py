#!/usr/bin/env python3
"""Stage V4-2 Step 1: Static Physical, Topological, Radiometric, ERA5 Wind, Weak-Quality, and DOFA Audits.

Strictly uses `/home/hong1233718/miniconda3/envs/rse_flood/bin/python`.

Outputs:
  1. `outputs/tables/v4_2_e3_d8_topology_audit.csv`
  2. `outputs/tables/v4_2_e4_sand_sensitivity_trainval.csv`
  3. `outputs/tables/v4_2_e5_radiometric_angle_audit.csv`
  4. `outputs/tables/v4_2_e5_era5_wind_mora.csv`
  5. `outputs/tables/v4_2_e6_weak_quality_audit.csv`
  6. `outputs/tables/v4_2_e6_dofa_adapter_audit.csv` & `outputs/tables/v4_2_e6_dofa_adapter_audit.json`
"""

from __future__ import annotations

import json
import math
import random
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

import ee
import numpy as np
import pandas as pd
import rasterio
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr
from torch.utils.data import DataLoader

WORKSPACE_ROOT = Path("/mnt/e/rse_hydro_flood_mapping")
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from scripts.models_v2 import (
    COV_V2_IDX,
    Sen1Floods11V2Dataset,
    compute_specular_sand_susceptibility,
)
from scripts.models_v2.external_baselines import DOFAFoundationSegModel, build_external_baseline
from scripts.models_v2.hydro_flood_net_v2 import FPNDecoderV2
from scripts.models_v2.hydro_graph_v2 import NEIGHBOR_SPECS
from scripts.v4_2_common import (
    CKPT_V2_DIR,
    OOD_EVENTS,
    PROC_V2_DIR,
    SEEDS,
    TABLES_DIR,
    ensure_ood_jrc_occ,
    evaluate_dual_ood,
    fit_validation_temperature,
)

# MERIT D8 code -> (dr, dc)
D8_DELTA = {code: (dr, dc) for dr, dc, code in NEIGHBOR_SPECS}


def init_ee() -> Optional[str]:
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


def ee_retry(fn, label: str = "GEE", max_retries: int = 6):
    last_exc = None
    for att in range(max_retries):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return fn()
        except Exception as exc:
            last_exc = exc
            if att < max_retries - 1:
                time.sleep(min(20.0, 1.5 * (2**att) + random.uniform(0.1, 0.5)))
    raise RuntimeError(f"{label} failed: {last_exc}")


# ---------------------------------------------------------------------------
# 1. E3 Static Topological Audit of Resampled D8 Pointers at Strides 1, 4, 8, 16
# ---------------------------------------------------------------------------

def _audit_d8_grid(fd: np.ndarray, elev: np.ndarray) -> Dict[str, int]:
    """Compute exact topological metrics for a 2D D8 code grid + FABDEM elevation grid."""
    H, W = fd.shape
    N = H * W
    dr = np.zeros((H, W), dtype=np.int32)
    dc = np.zeros((H, W), dtype=np.int32)
    is_code_valid = np.zeros((H, W), dtype=bool)
    for code, (r_off, c_off) in D8_DELTA.items():
        m = fd == code
        dr[m] = r_off
        dc[m] = c_off
        is_code_valid |= m

    rr, cc = np.indices((H, W), dtype=np.int32)
    nr = rr + dr
    nc = cc + dc
    in_bounds = (nr >= 0) & (nr < H) & (nc >= 0) & (nc < W)
    valid_ptr = is_code_valid & in_bounds

    # Target flat index (-1 for sink / oob / invalid code)
    nxt = np.full(N, -1, dtype=np.int32)
    src_flat = (rr * W + cc)[valid_ptr]
    dst_flat = (nr * W + nc)[valid_ptr]
    nxt[src_flat] = dst_flat

    # Downhill elevation agreement
    elev_flat = elev.reshape(-1)
    z_src = elev_flat[src_flat]
    z_dst = elev_flat[dst_flat]
    down_ge = int((z_src >= z_dst).sum())
    down_gt = int((z_src > z_dst).sum())
    down_tol05 = int((z_src >= (z_dst - 0.5)).sum())

    # 2-node cycles: nxt[u] == v and nxt[v] == u (and u != v)
    valid_u = nxt >= 0
    nxt_of_nxt = np.full(N, -1, dtype=np.int32)
    u_idx = np.where(valid_u)[0]
    nxt_of_nxt[u_idx] = nxt[nxt[u_idx]]
    in_2cycle = (nxt_of_nxt == np.arange(N, dtype=np.int32)) & valid_u

    # General cycle detection (exact functional graph traversal in O(N))
    state = np.zeros(N, dtype=np.int8)  # 0=unvisited, 1=visiting, 2=done
    in_any_cycle = np.zeros(N, dtype=bool)
    for start in range(N):
        if state[start] != 0 or nxt[start] < 0:
            state[start] = 2
            continue
        path = []
        u = start
        while u >= 0 and state[u] == 0:
            state[u] = 1
            path.append(u)
            u = int(nxt[u])
        if u >= 0 and state[u] == 1:
            # Mark cycle nodes
            idx = path.index(u)
            for node in path[idx:]:
                in_any_cycle[node] = True
        for node in path:
            state[node] = 2

    return {
        "total_nodes": int(N),
        "code_invalid_sink": int((~is_code_valid).sum()),
        "oob_ptr": int((is_code_valid & (~in_bounds)).sum()),
        "valid_ptr": int(valid_ptr.sum()),
        "downhill_ge": down_ge,
        "downhill_gt": down_gt,
        "downhill_tol05m": down_tol05,
        "two_cycle_nodes": int(in_2cycle.sum()),
        "any_cycle_nodes": int(in_any_cycle.sum()),
    }


def run_e3_d8_topology_audit() -> pd.DataFrame:
    t0 = time.time()
    cat = pd.read_csv(PROC_V2_DIR / "chip_catalog_v2.csv")
    strides = [1, 4, 8, 16]
    # Accumulators keyed by (group, stride)
    acc: Dict[Tuple[str, int], Dict[str, int]] = {}

    def _add(grp: str, st: int, d: Dict[str, int]) -> None:
        key = (grp, st)
        if key not in acc:
            acc[key] = {k: 0 for k in d}
        for k, v in d.items():
            acc[key][k] += v

    for _, row in cat.iterrows():
        cid = str(row["chip_id"])
        ev = str(row["event"])
        sp = str(row["split"])
        pt_path = Path("/tmp/rse_flood_fastcache/processed_v2_pt") / f"{cid}.pt"
        if pt_path.exists():
            d = torch.load(pt_path, map_location="cpu", weights_only=True)
            fd_t = d["flow_dir"].float().unsqueeze(0).unsqueeze(0)
            elev_t = d["covariates_v2"][COV_V2_IDX["elevation_m"] : COV_V2_IDX["elevation_m"] + 1].float().unsqueeze(0)
            slope_t = d["covariates_v2"][COV_V2_IDX["slope_deg"] : COV_V2_IDX["slope_deg"] + 1].float().unsqueeze(0)
        else:
            with np.load(PROC_V2_DIR / f"{cid}.npz") as z:
                fd_t = torch.from_numpy(z["flow_dir"].astype(np.float32)).unsqueeze(0).unsqueeze(0)
                elev_t = torch.from_numpy(z["covariates_v2"][COV_V2_IDX["elevation_m"]].astype(np.float32)).unsqueeze(0).unsqueeze(0)
                slope_t = torch.from_numpy(z["covariates_v2"][COV_V2_IDX["slope_deg"]].astype(np.float32)).unsqueeze(0).unsqueeze(0)

        med_elev = float(elev_t.median().item())
        med_slope = float(slope_t.median().item())
        terrain_grp = (
            "Coastal_elev_lt5m"
            if med_elev < 5.0
            else ("Inland_lowgrad_slope_lt02" if med_slope < 0.2 else "Inland_sloped")
        )

        groups = ["ALL_446", terrain_grp]
        if sp == "test":
            groups.extend(["OOD_113", f"OOD_{ev}"])

        for st in strides:
            if st == 1:
                fd_s = fd_t[0, 0].numpy().astype(np.int32)
                el_s = elev_t[0, 0].numpy().astype(np.float32)
            else:
                h_s, w_s = 512 // st, 512 // st
                fd_s = F.interpolate(fd_t, size=(h_s, w_s), mode="nearest")[0, 0].numpy().astype(np.int32)
                el_s = F.interpolate(elev_t, size=(h_s, w_s), mode="area")[0, 0].numpy().astype(np.float32)
            met = _audit_d8_grid(fd_s, el_s)
            for g in groups:
                _add(g, st, met)

    rows = []
    for (grp, st), c in sorted(acc.items()):
        n = max(1, c["total_nodes"])
        vp = max(1, c["valid_ptr"])
        rows.append(
            {
                "group": grp,
                "stride": st,
                "approx_res_m": st * 10,
                "total_nodes": c["total_nodes"],
                "valid_ptr_rate": c["valid_ptr"] / n,
                "sink_zero_code_rate": c["code_invalid_sink"] / n,
                "oob_ptr_rate": c["oob_ptr"] / n,
                "total_sink_or_oob_rate": (c["code_invalid_sink"] + c["oob_ptr"]) / n,
                "downhill_ge_agreement": c["downhill_ge"] / vp,
                "strict_downhill_gt_agreement": c["downhill_gt"] / vp,
                "downhill_tol05m_agreement": c["downhill_tol05m"] / vp,
                "two_node_cycle_rate": c["two_cycle_nodes"] / vp,
                "any_cycle_rate": c["any_cycle_nodes"] / vp,
            }
        )
    df = pd.DataFrame(rows)
    out_csv = TABLES_DIR / "v4_2_e3_d8_topology_audit.csv"
    df.to_csv(out_csv, index=False)
    print(f"[E3-TOPO] Saved {out_csv} ({len(df)} rows) in {time.time() - t0:.1f}s")
    print(df[df["group"].isin(["ALL_446", "OOD_113", "Coastal_elev_lt5m", "Inland_lowgrad_slope_lt02"])].round(4).to_string(index=False))
    return df


# ---------------------------------------------------------------------------
# 2. E4b 2D Specular-Sand Gate Sensitivity Grid on Train + Val ONLY (Zero Test!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_e4_sand_sensitivity_trainval() -> pd.DataFrame:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pre_grid = [-20.0, -18.5, -17.5, -16.5, -15.5, -14.0, -12.5]
    hand_grid = [2.0, 5.0, 8.0, 10.0, 12.0, 15.0, 20.0]

    rows: List[Dict[str, Any]] = []
    for split_label, splits in [("train", ["train"]), ("val", ["val"]), ("train_plus_val", ["train", "val"])]:
        sand_hit = np.zeros((len(pre_grid), len(hand_grid)), dtype=np.float64)
        flood_tot_hit = np.zeros((len(pre_grid), len(hand_grid)), dtype=np.float64)
        flood_tmp_hit = np.zeros((len(pre_grid), len(hand_grid)), dtype=np.float64)
        flood_tmp_gt025 = np.zeros((len(pre_grid), len(hand_grid)), dtype=np.float64)
        sand_n = 0.0
        ftot_n = 0.0
        ftmp_n = 0.0
        n_chips = 0

        for sp in splits:
            ds = Sen1Floods11V2Dataset(split=sp, augment=False, crop_size=None, skip_empty_train=False)
            n_chips += len(ds)
            loader = DataLoader(ds, batch_size=8, shuffle=False, num_workers=4, pin_memory=True)
            for batch in loader:
                cov = batch["covariates_v2"].to(device)
                hs = batch["hydro_scalars"].to(device)
                jrc = batch["jrc_perm_water"].to(device)
                lbl = batch["label"].to(device)

                valid = lbl >= 0
                pre_vv = cov[:, COV_V2_IDX["s1_pre_vv"]]
                wc_bare = cov[:, COV_V2_IDX["wc_bare_sparse"]]
                hand = cov[:, COV_V2_IDX["hand_m"]]
                sand_neg = valid & (lbl == 0) & (wc_bare > 0.5) & (pre_vv < -16.0) & (hand > 5.0)
                true_water = valid & (lbl == 1)
                true_temp = valid & (lbl == 1) & (jrc == 0)

                sand_n += float(sand_neg.sum().item())
                ftot_n += float(true_water.sum().item())
                ftmp_n += float(true_temp.sum().item())

                for i, pv_th in enumerate(pre_grid):
                    for j, h_th in enumerate(hand_grid):
                        s_map = compute_specular_sand_susceptibility(
                            cov, hs, jrc, pre_vv_thresh=pv_th, delta_vv_tol=1.5, hand_thresh=h_th
                        )[:, 0]
                        if sand_neg.any():
                            sand_hit[i, j] += float(s_map[sand_neg].sum().item())
                        if true_water.any():
                            flood_tot_hit[i, j] += float(s_map[true_water].sum().item())
                        if true_temp.any():
                            flood_tmp_hit[i, j] += float(s_map[true_temp].sum().item())
                            flood_tmp_gt025[i, j] += float((s_map[true_temp] > 0.25).sum().item())

        for i, pv_th in enumerate(pre_grid):
            for j, h_th in enumerate(hand_grid):
                s_cov = sand_hit[i, j] / max(sand_n, 1.0)
                f_tot_leak = flood_tot_hit[i, j] / max(ftot_n, 1.0)
                f_tmp_leak = flood_tmp_hit[i, j] / max(ftmp_n, 1.0)
                f_tmp_frac025 = flood_tmp_gt025[i, j] / max(ftmp_n, 1.0)
                rows.append(
                    {
                        "split_scope": split_label,
                        "n_chips": n_chips,
                        "n_sand_neg_px": int(sand_n),
                        "n_temp_flood_px": int(ftmp_n),
                        "pre_vv_thresh_db": pv_th,
                        "hand_thresh_m": h_th,
                        "sand_suppression_mean": s_cov,
                        "total_water_leakage_mean": f_tot_leak,
                        "temp_flood_leakage_mean": f_tmp_leak,
                        "temp_flood_frac_s_gt025": f_tmp_frac025,
                        "selectivity_score_temp": s_cov - 10.0 * f_tmp_leak,
                    }
                )

    df = pd.DataFrame(rows)
    out_csv = TABLES_DIR / "v4_2_e4_sand_sensitivity_trainval.csv"
    df.to_csv(out_csv, index=False)
    tv = df[df["split_scope"] == "train_plus_val"]
    canon = tv[(tv["pre_vv_thresh_db"] == -16.5) & (tv["hand_thresh_m"] == 10.0)].iloc[0]
    best = tv.sort_values("selectivity_score_temp", ascending=False).iloc[0]
    print(f"[E4-SAND-GRID] Saved {out_csv} ({len(df)} rows, ZERO OOD test chips) in {time.time() - t0:.1f}s")
    print(
        f"  Train+Val Canonical (-16.5 dB, 10 m): sand_supp={canon['sand_suppression_mean']:.4f}, "
        f"temp_leak={canon['temp_flood_leakage_mean']:.6f}, frac(S>0.25)={canon['temp_flood_frac_s_gt025']:.6f}, "
        f"selectivity={canon['selectivity_score_temp']:.4f}"
    )
    print(
        f"  Train+Val Best Selectivity ({best['pre_vv_thresh_db']} dB, {best['hand_thresh_m']} m): "
        f"sand_supp={best['sand_suppression_mean']:.4f}, temp_leak={best['temp_flood_leakage_mean']:.6f}, "
        f"selectivity={best['selectivity_score_temp']:.4f}"
    )
    return df


# ---------------------------------------------------------------------------
# 3. E5a Physical Radiometric Incidence-Angle Dependence Audit (Raw sigma0 vs gamma0_38)
# ---------------------------------------------------------------------------

def run_e5_radiometric_angle_audit() -> pd.DataFrame:
    t0 = time.time()
    cat = pd.read_csv(PROC_V2_DIR / "chip_catalog_v2.csv")

    # Collect strided pixel samples per surface class across ALL_446 and OOD_113
    classes = ("perm_water", "temp_flood", "bare_sparse", "cropland", "tree_canopy", "all_land")
    buf: Dict[Tuple[str, str], Dict[str, List[np.ndarray]]] = {
        (scope, cls): {"ang": [], "vv": [], "vh": [], "vv_g0": [], "vh_g0": []}
        for scope in ("ALL_446", "OOD_113")
        for cls in classes
    }

    cos38 = math.cos(math.radians(38.0))
    for _, row in cat.iterrows():
        cid = str(row["chip_id"])
        sp = str(row["split"])
        pt_path = Path("/tmp/rse_flood_fastcache/processed_v2_pt") / f"{cid}.pt"
        d = torch.load(pt_path, map_location="cpu", weights_only=True)
        # Stride 8 -> 64x64 = 4096 pixels per chip (~1.8M pixels total)
        s1 = d["s1"].numpy()[:, ::8, ::8]
        cov = d["covariates_v2"].numpy()[:, ::8, ::8]
        lbl = d["label"].numpy()[::8, ::8]
        jrc = d["jrc_perm_water"].numpy()[::8, ::8] > 0
        s1v = d["s1_valid_mask"].numpy()[::8, ::8] > 0

        ang = cov[COV_V2_IDX["s1_angle"]]
        valid = (lbl >= 0) & s1v & (ang > 15.0) & (ang < 55.0)
        if not valid.any():
            continue

        vv = s1[0]
        vh = s1[1]
        gamma_corr = -10.0 * np.log10(np.clip(np.cos(np.deg2rad(ang)) / cos38, 0.3, 10.0))
        vv_g0 = vv + gamma_corr
        vh_g0 = vh + gamma_corr

        masks = {
            "perm_water": valid & jrc & (lbl == 1),
            "temp_flood": valid & (~jrc) & (lbl == 1),
            "bare_sparse": valid & (lbl == 0) & (cov[COV_V2_IDX["wc_bare_sparse"]] > 0.5),
            "cropland": valid & (lbl == 0) & (cov[COV_V2_IDX["wc_cropland"]] > 0.5),
            "tree_canopy": valid & (lbl == 0) & (cov[COV_V2_IDX["wc_tree"]] > 0.5),
            "all_land": valid & (lbl == 0),
        }
        scopes = ["ALL_446", "OOD_113"] if sp == "test" else ["ALL_446"]
        for sc in scopes:
            for cls, m in masks.items():
                if m.any():
                    buf[(sc, cls)]["ang"].append(ang[m].astype(np.float32))
                    buf[(sc, cls)]["vv"].append(vv[m].astype(np.float32))
                    buf[(sc, cls)]["vh"].append(vh[m].astype(np.float32))
                    buf[(sc, cls)]["vv_g0"].append(vv_g0[m].astype(np.float32))
                    buf[(sc, cls)]["vh_g0"].append(vh_g0[m].astype(np.float32))

    rows = []
    for (sc, cls), dd in buf.items():
        if not dd["ang"]:
            continue
        ang_a = np.concatenate(dd["ang"])
        for pol, raw_key, g0_key in [("VV", "vv", "vv_g0"), ("VH", "vh", "vh_g0")]:
            raw_a = np.concatenate(dd[raw_key])
            g0_a = np.concatenate(dd[g0_key])
            for mode_name, arr in [("raw_sigma0", raw_a), ("cosine_gamma0_38", g0_a)]:
                slope_db_deg = float(np.polyfit(ang_a, arr, 1)[0])
                r_p = float(pearsonr(ang_a, arr).statistic)
                r_s = float(spearmanr(ang_a, arr).statistic)
                m_lo = float(arr[ang_a < 35.0].mean()) if (ang_a < 35.0).any() else float("nan")
                m_mid = float(arr[(ang_a >= 35.0) & (ang_a < 40.0)].mean()) if ((ang_a >= 35.0) & (ang_a < 40.0)).any() else float("nan")
                m_hi = float(arr[ang_a >= 40.0].mean()) if (ang_a >= 40.0).any() else float("nan")
                rows.append(
                    {
                        "scope": sc,
                        "surface_class": cls,
                        "polarization": pol,
                        "radiometry": mode_name,
                        "n_samples": int(len(ang_a)),
                        "angle_min_deg": float(ang_a.min()),
                        "angle_max_deg": float(ang_a.max()),
                        "slope_db_per_deg": slope_db_deg,
                        "pearson_r": r_p,
                        "spearman_rho": r_s,
                        "mean_lt35_db": m_lo,
                        "mean_35_40_db": m_mid,
                        "mean_ge40_db": m_hi,
                        "spread_hi_minus_lo_db": m_hi - m_lo if (np.isfinite(m_hi) and np.isfinite(m_lo)) else float("nan"),
                        "std_overall_db": float(arr.std()),
                    }
                )
    df = pd.DataFrame(rows)
    out_csv = TABLES_DIR / "v4_2_e5_radiometric_angle_audit.csv"
    df.to_csv(out_csv, index=False)
    print(f"[E5-RADIOMETRY] Saved {out_csv} ({len(df)} rows) in {time.time() - t0:.1f}s")
    print(df[(df["scope"] == "ALL_446") & (df["polarization"] == "VV")][
        ["surface_class", "radiometry", "slope_db_per_deg", "pearson_r", "spread_hi_minus_lo_db"]
    ].round(4).to_string(index=False))
    return df


# ---------------------------------------------------------------------------
# 4. E5b Co-Event ERA5 10 m Wind Speed over Sri Lanka (Cyclone Mora) + OOD Contrast
# ---------------------------------------------------------------------------

def run_e5_era5_wind_mora() -> pd.DataFrame:
    out_csv = TABLES_DIR / "v4_2_e5_era5_wind_mora.csv"
    t0 = time.time()
    proj = init_ee()
    print(f"[E5-WIND] Initialized GEE (project={proj}) to query ERA5 hourly 10 m wind speed")

    cat = pd.read_csv(PROC_V2_DIR / "chip_catalog_v2.csv")
    era5_h = ee.ImageCollection("ECMWF/ERA5/HOURLY").select(["u_component_of_wind_10m", "v_component_of_wind_10m"])

    def _wind_stats_for_window(geom: ee.Geometry, start_str: str, end_str: str, label: str) -> Dict[str, float]:
        col = era5_h.filterDate(start_str, end_str).map(
            lambda im: im.select("u_component_of_wind_10m")
            .hypot(im.select("v_component_of_wind_10m"))
            .rename("wind10m_ms")
        )
        mean_im = col.mean().rename("w_mean")
        max_im = col.max().rename("w_max")
        p90_im = col.reduce(ee.Reducer.percentile([90])).rename("w_p90")
        comb = ee.Image.cat([mean_im, max_im, p90_im])
        info = ee_retry(
            lambda: comb.reduceRegion(ee.Reducer.mean(), geom, 27830, maxPixels=1e7).getInfo(),
            label=label,
        )
        # Also get spatial max across the event footprint during peak hour
        sp_max = ee_retry(
            lambda: max_im.reduceRegion(ee.Reducer.max(), geom, 27830, maxPixels=1e7).getInfo(),
            label=f"{label}_spmax",
        )
        return {
            "wind10m_mean_ms": float(info.get("w_mean") or np.nan),
            "wind10m_p90_ms": float(info.get("w_p90") or np.nan),
            "wind10m_temporal_max_spatial_mean_ms": float(info.get("w_max") or np.nan),
            "wind10m_peak_footprint_max_ms": float(sp_max.get("w_max") or np.nan),
        }

    rows: List[Dict[str, Any]] = []
    # 1. Daily time series around Cyclone Mora over Sri Lanka (2017-05-24 .. 2017-06-02)
    sl_grp = cat[cat["event"] == "Sri-Lanka"]
    sl_bounds = [
        float(sl_grp["lon_min"].min()),
        float(sl_grp["lat_min"].min()),
        float(sl_grp["lon_max"].max()),
        float(sl_grp["lat_max"].max()),
    ]
    sl_geom = ee.Geometry.Rectangle(sl_bounds).buffer(15000)

    for day_offset in range(-6, 4):
        d0 = pd.Timestamp("2017-05-30") + pd.Timedelta(days=day_offset)
        d1 = d0 + pd.Timedelta(days=1)
        st = _wind_stats_for_window(sl_geom, d0.strftime("%Y-%m-%d"), d1.strftime("%Y-%m-%d"), f"Mora_{d0.strftime('%Y-%m-%d')}")
        rows.append(
            {
                "query_type": "Sri-Lanka_Daily_Mora_Series",
                "event": "Sri-Lanka",
                "s1_date": "2017-05-30",
                "window_start": d0.strftime("%Y-%m-%d"),
                "window_end": d1.strftime("%Y-%m-%d"),
                "day_rel_s1": day_offset,
                **st,
            }
        )

    # 2. All 4 OOD events: co-event 24h on s1_date vs [-30d, -10d] pre-flood baseline
    for ev in OOD_EVENTS:
        grp = cat[cat["event"] == ev]
        s1_d = str(grp["s1_date"].iloc[0])
        b = [
            float(grp["lon_min"].min()),
            float(grp["lat_min"].min()),
            float(grp["lon_max"].max()),
            float(grp["lat_max"].max()),
        ]
        geom = ee.Geometry.Rectangle(b).buffer(15000)
        ts = pd.Timestamp(s1_d)
        st_ev = _wind_stats_for_window(geom, s1_d, (ts + pd.Timedelta(days=1)).strftime("%Y-%m-%d"), f"OOD_coevent_{ev}")
        st_pre = _wind_stats_for_window(
            geom,
            (ts - pd.Timedelta(days=30)).strftime("%Y-%m-%d"),
            (ts - pd.Timedelta(days=10)).strftime("%Y-%m-%d"),
            f"OOD_pre_{ev}",
        )
        rows.append(
            {
                "query_type": "OOD_CoEvent_S1Date",
                "event": ev,
                "s1_date": s1_d,
                "window_start": s1_d,
                "window_end": (ts + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
                "day_rel_s1": 0,
                **st_ev,
            }
        )
        rows.append(
            {
                "query_type": "OOD_PreFlood_Baseline_30_10d",
                "event": ev,
                "s1_date": s1_d,
                "window_start": (ts - pd.Timedelta(days=30)).strftime("%Y-%m-%d"),
                "window_end": (ts - pd.Timedelta(days=10)).strftime("%Y-%m-%d"),
                "day_rel_s1": -20,
                **st_pre,
            }
        )

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    print(f"[E5-WIND] Saved {out_csv} ({len(df)} rows) in {time.time() - t0:.1f}s")
    print(df[df["query_type"] != "Sri-Lanka_Daily_Mora_Series"][
        ["query_type", "event", "s1_date", "wind10m_mean_ms", "wind10m_p90_ms", "wind10m_peak_footprint_max_ms"]
    ].round(2).to_string(index=False))
    return df


# ---------------------------------------------------------------------------
# 5. E6 Stratified Random Weak-Chip Quality Audit (Retained vs. Rejected)
# ---------------------------------------------------------------------------

def run_e6_weak_quality_audit() -> pd.DataFrame:
    t0 = time.time()
    audit_df = pd.read_csv(TABLES_DIR / "v2_weak_cleanlab_audit.csv")
    weak_cat = pd.read_csv(WORKSPACE_ROOT / "data" / "raw_v2" / "weakly_labeled" / "weakly_labeled_catalog.csv")
    merged = audit_df.merge(
        weak_cat[["chip_id", "s1_path", "s2_path", "s1_otsu_label_path", "s2_index_label_path"]],
        on="chip_id",
        how="left",
    )

    # Stratified sample: ALL 57 rejected chips + 60 stratified random retained chips (10 per event, seed=42)
    rng = np.random.default_rng(42)
    rejected = merged[~merged["kept_for_pass2"]].copy()
    kept_samples = []
    for ev, grp in merged[merged["kept_for_pass2"]].groupby("event"):
        n_take = min(10, len(grp))
        idx = rng.choice(len(grp), size=n_take, replace=False)
        kept_samples.append(grp.iloc[idx])
    retained = pd.concat(kept_samples, ignore_index=True)
    sample_df = pd.concat([rejected, retained], ignore_index=True)

    rows = []
    for _, r in sample_df.iterrows():
        with rasterio.open(WORKSPACE_ROOT / r["s1_path"]) as ds:
            s1 = ds.read().astype(np.float32)
        with rasterio.open(WORKSPACE_ROOT / r["s2_path"]) as ds:
            s2 = ds.read().astype(np.float32)
        with rasterio.open(WORKSPACE_ROOT / r["s1_otsu_label_path"]) as ds:
            otsu = ds.read(1).astype(np.int16)
        with rasterio.open(WORKSPACE_ROOT / r["s2_index_label_path"]) as ds:
            s2l = ds.read(1).astype(np.int16)

        s1_valid = np.isfinite(s1[0]) & np.isfinite(s1[1])
        s2_valid = np.isfinite(s2).all(axis=0) & (np.nansum(np.abs(s2), axis=0) > 0)
        s2_refl = np.where(np.isfinite(s2), np.clip(s2 / 10000.0, 0.0, 2.0), 0.0)

        b2, b3, b4, b10, b11 = s2_refl[1], s2_refl[2], s2_refl[3], s2_refl[10], s2_refl[11]
        vis_min = np.minimum(np.minimum(b2, b3), b4)
        c_bright = np.clip((vis_min - 0.18) / 0.27, 0.0, 1.0)
        c_cirrus = np.clip((b10 - 0.012) / 0.035, 0.0, 1.0)
        ndsi = (b3 - b11) / (b3 + b11 + 1e-6)
        not_snow = np.clip((0.75 - ndsi) / 0.25, 0.0, 1.0)
        cloud_p = np.where(s2_valid, np.maximum(c_bright * not_snow, c_cirrus), 1.0)
        clear = s2_valid & (cloud_p < 0.50)

        mndwi = (b3 - b11) / (b3 + b11 + 1e-4)
        mndwi_w = mndwi > 0.0

        s2l_ok = np.isin(s2l, [0, 1]) & clear
        otsu_ok = np.isin(otsu, [0, 1]) & s1_valid
        both_ok = s2l_ok & otsu_ok

        # S1 Otsu vs S2 Index IoU & agreement
        if both_ok.any():
            o1 = otsu[both_ok] == 1
            s1_2 = s2l[both_ok] == 1
            inter = int((o1 & s1_2).sum())
            union = int((o1 | s1_2).sum())
            s1_s2_iou = inter / max(1, union) if union > 0 else 1.0
            s1_s2_agree = float((o1 == s1_2).mean())
        else:
            s1_s2_iou = float("nan")
            s1_s2_agree = float("nan")

        # Consensus weak label (exact Stage-A rule)
        y_weak = np.full(otsu.shape, -1, dtype=np.int8)
        y_weak[otsu_ok] = otsu[otsu_ok].astype(np.int8)
        y_weak[s2l_ok] = s2l[s2l_ok].astype(np.int8)
        y_weak[~s1_valid] = -1

        valid_y = y_weak >= 0
        mndwi_agree = float((mndwi_w[clear & valid_y] == (y_weak[clear & valid_y] == 1)).mean()) if (clear & valid_y).any() else float("nan")

        # SAR VV/VH contrast between labeled water and labeled land (physical plausibility check)
        w_m = s1_valid & (y_weak == 1)
        l_m = s1_valid & (y_weak == 0)
        if w_m.sum() >= 50 and l_m.sum() >= 50:
            vv_contrast = float(np.median(s1[0][l_m]) - np.median(s1[0][w_m]))  # positive = water darker than land
            vh_contrast = float(np.median(s1[1][l_m]) - np.median(s1[1][w_m]))
        else:
            vv_contrast = float("nan")
            vh_contrast = float("nan")

        # Heuristic scripted label-corrupt flag: very poor S1-S2 agree (<0.70) or inverted SAR contrast (<0.5 dB) or >80% cloud
        is_flagged_suspect = (
            (np.isfinite(s1_s2_agree) and s1_s2_agree < 0.75)
            or (np.isfinite(vv_contrast) and vv_contrast < 1.0)
            or (float((~clear).mean()) > 0.80)
        )

        rows.append(
            {
                "chip_id": r["chip_id"],
                "event": r["event"],
                "kept_for_pass2": bool(r["kept_for_pass2"]),
                "cleanlab_issue_rate": float(r["cleanlab_issue_rate"]),
                "cleanlab_quality_score": float(r["cleanlab_quality_score"]),
                "s1_valid_frac": float(s1_valid.mean()),
                "s2_clear_frac": float(clear.mean()),
                "weak_water_frac": float((y_weak[valid_y] == 1).mean()) if valid_y.any() else 0.0,
                "s1_s2_agree": s1_s2_agree,
                "s1_s2_water_iou": s1_s2_iou,
                "mndwi_weak_agree": mndwi_agree,
                "vv_land_minus_water_db": vv_contrast,
                "vh_land_minus_water_db": vh_contrast,
                "scripted_suspect_flag": bool(is_flagged_suspect),
            }
        )

    df = pd.DataFrame(rows)
    out_csv = TABLES_DIR / "v4_2_e6_weak_quality_audit.csv"
    df.to_csv(out_csv, index=False)
    print(f"[E6-WEAK-AUDIT] Saved {out_csv} ({len(df)} chips: {int((~df['kept_for_pass2']).sum())} rejected, {int(df['kept_for_pass2'].sum())} retained) in {time.time()-t0:.1f}s")
    grp_s = df.groupby("kept_for_pass2").agg(
        n=("chip_id", "count"),
        cleanlab_q=("cleanlab_quality_score", "mean"),
        s2_clear=("s2_clear_frac", "mean"),
        water_frac=("weak_water_frac", "mean"),
        s1_s2_agree=("s1_s2_agree", "mean"),
        s1_s2_iou=("s1_s2_water_iou", "mean"),
        mndwi_agree=("mndwi_weak_agree", "mean"),
        vv_contrast_db=("vv_land_minus_water_db", "mean"),
        suspect_rate=("scripted_suspect_flag", "mean"),
    )
    print(grp_s.round(4).to_string())
    return df


# ---------------------------------------------------------------------------
# 6. E6 Exact DOFA (117M) Wavelength/Channel Adapter & Saved-Baseline Dual Audit
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_e6_dofa_adapter_audit() -> pd.DataFrame:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ood_occ = ensure_ood_jrc_occ()

    # Exact architectural & parameter introspection of saved DOFAFoundationSegModel
    dofa_cpu = DOFAFoundationSegModel(pretrained=False, dec_dim=128, dropout=0.10)
    ck0 = torch.load(CKPT_V2_DIR / "D4_RS_Foundation_seed42.pt", map_location="cpu", weights_only=True)
    sd0 = ck0["model_state"] if "model_state" in ck0 else ck0
    if "fpn.lat.3.0.weight" in sd0:
        dofa_cpu.fpn = FPNDecoderV2([192, 256, 256, 256], dec_dim=128, dropout=0.10, use_ppm=False)
    total_params = sum(p.numel() for p in dofa_cpu.parameters())
    patch_gen_params = sum(p.numel() for p in dofa_cpu.patch_embed.parameters())
    vit_params = (
        dofa_cpu.cls_token.numel()
        + dofa_cpu.pos_embed.numel()
        + sum(p.numel() for p in dofa_cpu.blocks.parameters())
        + sum(p.numel() for p in dofa_cpu.norm.parameters())
    )
    neck_head_params = sum(
        p.numel() for m in (dofa_cpu.up4, dofa_cpu.up2, dofa_cpu.same16, dofa_cpu.down32, dofa_cpu.fpn, dofa_cpu.head) for p in m.parameters()
    )
    adapter_spec = {
        "model_name": "D4_RS_Foundation (earthflow/DOFA ViT-Base)",
        "pretrained_checkpoint": "earthflow/DOFA :: DOFA_ViT_base_e100.pth",
        "total_params": int(total_params),
        "total_params_millions": round(total_params / 1e6, 3),
        "vit_backbone_params": int(vit_params),
        "dynamic_wavelength_patch_embed_params": int(patch_gen_params),
        "fpn_neck_and_head_params": int(neck_head_params),
        "patch_size": int(dofa_cpu.patch_size),
        "embed_dim": int(dofa_cpu.embed_dim),
        "vit_tap_blocks": [2, 5, 8, 11],
        "s1_only_channels": 2,
        "s1_only_bands": ["VV", "VH"],
        "s1_only_wavelengths_um": list(DOFAFoundationSegModel.S1_WAVES),
        "s1_s2_channels": 12,
        "s1_s2_bands": ["VV", "VH", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"],
        "s2_band_indices_in_13band_L1C": list(DOFAFoundationSegModel.S2_BAND_INDICES),
        "omitted_60m_s2_bands": ["B1 (0.443 um)", "B9 (0.945 um)", "B10 (1.375 um)"],
        "s2_wavelengths_um": list(DOFAFoundationSegModel.S2_WAVES),
        "wavelength_scaling_in_sincos": "wavelength_um * 1000.0 (exact official DOFA convention)",
        "dynamic_conv_weight_scaling": "1 / sqrt(in_channels)",
        "sar_radiometric_scaling": "VV_n = clip((VV+12)/6, -6, 4); VH_n = clip((VH+19)/6, -6, 4); raw sigma0 (no gamma0_38)",
        "s2_scaling": "clip(S2_TOA * 3.0, 0, 4) * clear_mask",
        "bitemporal_sar_channels": 0,
        "terrain_or_lc_channels": 0,
        "input_asymmetry_note": (
            "DOFA ingests ONLY single-date post-flood S1 (2 ch) + 10 S2 bands via its physical wavelength "
            "hypernetwork (0 pre-flood SAR, 0 DEM/HAND/slope/UPA, 0 WorldCover/ERA5), whereas D1-D3 ingest "
            "23 ch (post-SAR + 16-ch S2 + 4 terrain) and Ours ingests 17 ch bi-temporal SAR+terrain+LC + 16-ch S2."
        ),
    }
    del dofa_cpu

    # Evaluate saved 3-seed DOFA (and D1, D2, D3) under exact validation-calibrated Dual Water/Flood + Event-Macro protocol
    ds_val = Sen1Floods11V2Dataset(split="val", augment=False, crop_size=None)
    ds_test = Sen1Floods11V2Dataset(split="test", augment=False, crop_size=None)
    val_loader = DataLoader(ds_val, batch_size=4, shuffle=False, num_workers=2, pin_memory=True)
    test_loader = DataLoader(ds_test, batch_size=4, shuffle=False, num_workers=2, pin_memory=True)

    rows = []
    for mname in ("D4_RS_Foundation", "D2_SegFormer_B2", "D3_ConvNeXt_UPerNet", "D1_ResUNet_Pre"):
        for sd in SEEDS:
            ckpt = CKPT_V2_DIR / f"{mname}_seed{sd}.pt"
            model = build_external_baseline(mname, pretrained=False)
            sd_w = torch.load(ckpt, map_location="cpu", weights_only=True)
            sd_dict = sd_w["model_state"] if "model_state" in sd_w else sd_w
            if mname == "D4_RS_Foundation" and "fpn.lat.3.0.weight" in sd_dict:
                model.fpn = FPNDecoderV2([192, 256, 256, 256], dec_dim=128, dropout=0.10, use_ppm=False)
            model.load_state_dict(sd_dict)
            model = model.to(device)
            model.eval()
            for mode in ("s1_only", "s1_s2_cloud_filtered"):
                f_s1 = mode == "s1_only"
                cal = fit_validation_temperature(model, val_loader, device, force_s1_only=f_s1)
                ev_res = evaluate_dual_ood(
                    model, test_loader, ood_occ, device, force_s1_only=f_s1, temperature=cal["temperature"]
                )
                rows.append({"model": mname, "mode": mode, "seed": sd, **ev_res["summary"]})
            del model
            torch.cuda.empty_cache()

    df = pd.DataFrame(rows)
    out_csv = TABLES_DIR / "v4_2_e6_dofa_adapter_audit.csv"
    df.to_csv(out_csv, index=False)
    out_json = TABLES_DIR / "v4_2_e6_dofa_adapter_audit.json"
    out_json.write_text(json.dumps(adapter_spec, indent=2) + "\n", encoding="utf-8")

    print(f"[E6-DOFA] Saved {out_csv} & {out_json} in {time.time() - t0:.1f}s")
    print(f"  DOFA params: total={total_params/1e6:.2f}M (ViT={vit_params/1e6:.2f}M, DynPatch={patch_gen_params/1e6:.2f}M, FPN={neck_head_params/1e6:.2f}M)")
    s_df = df.groupby(["mode", "model"], as_index=False)[
        ["pooled_temp_iou", "event_macro_temp_iou", "pooled_total_iou", "event_macro_total_iou", "ece_total", "brier_total"]
    ].mean()
    print(s_df.round(4).to_string(index=False))
    return df


def main() -> int:
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--only-dofa", action="store_true")
    args = p.parse_args()
    if args.only_dofa:
        run_e6_dofa_adapter_audit()
        return 0
    run_e3_d8_topology_audit()
    run_e4_sand_sensitivity_trainval()
    run_e5_radiometric_angle_audit()
    run_e5_era5_wind_mora()
    run_e6_weak_quality_audit()
    run_e6_dofa_adapter_audit()
    return 0


if __name__ == "__main__":
    sys.exit(main())
