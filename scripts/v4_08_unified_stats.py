#!/usr/bin/env python3
"""Stage V4-3 Step 5: Single-Source Unified Statistical Engine (`scripts/v4_08_unified_stats.py`).

Ingests raw per-seed, per-chip / per-event TP, FP, FN, TN counts across:
  1. Sen1Floods11 OOD-113 (113 chips, 4 events: Bolivia, Somalia, Spain, Sri-Lanka)
  2. Stage V4-2 Controlled Ablations (E2, E3, E4, E5, E6 across 113 OOD chips x 3 seeds)
  3. External E7 Blind Cross-Dataset Benchmark (8 independent CEMS EMSR events x 3 seeds)
  4. Wall-to-Wall Floodplains (W2W + E8 Guaiba Same-Orbit & Morocco/Cameroon 3-yr Harmonic)

Produces TWO single-source master statistical tables (atomic writes):
  - `outputs/tables/v4_3_master_stats_ledger.csv`:
      Temporary Flood-Only (primary) & Total Surface Water (secondary), Event-Macro Mean±SD,
      Pooled Mean±SD, valid pixel counts, true WGS84 geodesic flood area (km^2), and
      Leave-One-Event-Out (LOEO) min–max range.
  - `outputs/tables/v4_3_hypothesis_tests.csv`:
      Pre-specified primary hypothesis tests separating Exact Point-Estimate Difference (`delta_point`)
      from Event-Stratified / Spatial-Block Bootstrap 95% CI (5,000 resamples) and LOEO delta range,
      with two-sided paired Wilcoxon p-values + Holm-Bonferroni & Benjamini-Hochberg (FDR) corrections.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

WORKSPACE_ROOT = Path("/mnt/e/rse_hydro_flood_mapping")
TABLES_DIR = WORKSPACE_ROOT / "outputs" / "tables"
PROC_V2_DIR = WORKSPACE_ROOT / "data" / "processed_v2"

OUT_LEDGER = TABLES_DIR / "v4_3_master_stats_ledger.csv"
OUT_HYP = TABLES_DIR / "v4_3_hypothesis_tests.csv"

OOD_EVENTS = ["Bolivia", "Somalia", "Spain", "Sri-Lanka"]


def holm_bonferroni(pvals: np.ndarray) -> np.ndarray:
    m = len(pvals)
    if m == 0:
        return np.array([], dtype=np.float64)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, float(pvals[idx]) * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def benjamini_hochberg(pvals: np.ndarray) -> np.ndarray:
    m = len(pvals)
    if m == 0:
        return np.array([], dtype=np.float64)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    running_min = 1.0
    for rev_rank in range(m - 1, -1, -1):
        idx = order[rev_rank]
        rank_1 = rev_rank + 1
        val = min(1.0, float(pvals[idx]) * m / rank_1)
        running_min = min(running_min, val)
        adj[idx] = running_min
    return adj


def _pooled_iou_from_counts(tp: np.ndarray, fp: np.ndarray, fn: np.ndarray) -> float:
    s_tp = float(np.sum(tp))
    denom = s_tp + float(np.sum(fp)) + float(np.sum(fn))
    return s_tp / max(1.0, denom)


def _compute_unit_metrics(
    df_units: pd.DataFrame,
    unit_col: str,
    event_col: str,
    seed_col: str,
    px_area_map: Dict[str, float],
) -> Dict[str, Any]:
    """Compute exact per-seed Pooled, Event-Macro, Geodesic Area (km^2), and LOEO range."""
    seeds = sorted(df_units[seed_col].unique().tolist())
    events = sorted(df_units[event_col].unique().tolist())

    p_tmp_ious, em_tmp_ious, p_tmp_f1s = [], [], []
    p_tot_ious, em_tot_ious, p_tot_f1s = [], [], []

    # Per-event mean across seeds for LOEO
    ev_seed_tmp: Dict[str, List[float]] = {e: [] for e in events}
    ev_seed_tot: Dict[str, List[float]] = {e: [] for e in events}

    for sd in seeds:
        sub = df_units[df_units[seed_col] == sd]
        f_tp, f_fp, f_fn = sub["tmp_tp"].sum(), sub["tmp_fp"].sum(), sub["tmp_fn"].sum()
        t_tp, t_fp, t_fn = sub["tot_tp"].sum(), sub["tot_fp"].sum(), sub["tot_fn"].sum()
        p_tmp_ious.append(f_tp / max(1, f_tp + f_fp + f_fn))
        p_tmp_f1s.append(2 * f_tp / max(1, 2 * f_tp + f_fp + f_fn))
        p_tot_ious.append(t_tp / max(1, t_tp + t_fp + t_fn))
        p_tot_f1s.append(2 * t_tp / max(1, 2 * t_tp + t_fp + t_fn))

        e_tmp_s, e_tot_s = [], []
        for e in events:
            se = sub[sub[event_col] == e]
            ef_tp, ef_fp, ef_fn = se["tmp_tp"].sum(), se["tmp_fp"].sum(), se["tmp_fn"].sum()
            et_tp, et_fp, et_fn = se["tot_tp"].sum(), se["tot_fp"].sum(), se["tot_fn"].sum()
            iou_f = ef_tp / max(1, ef_tp + ef_fp + ef_fn)
            iou_t = et_tp / max(1, et_tp + et_fp + et_fn)
            e_tmp_s.append(iou_f)
            e_tot_s.append(iou_t)
            ev_seed_tmp[e].append(iou_f)
            ev_seed_tot[e].append(iou_t)
        em_tmp_ious.append(float(np.mean(e_tmp_s)))
        em_tot_ious.append(float(np.mean(e_tot_s)))

    # LOEO on pooled counts (averaged across seeds)
    loeo_tmp, loeo_tot = [], []
    if len(events) > 1:
        for drop_e in events:
            loeo_s_tmp, loeo_s_tot = [], []
            for sd in seeds:
                sub = df_units[(df_units[seed_col] == sd) & (df_units[event_col] != drop_e)]
                f_tp, f_fp, f_fn = sub["tmp_tp"].sum(), sub["tmp_fp"].sum(), sub["tmp_fn"].sum()
                t_tp, t_fp, t_fn = sub["tot_tp"].sum(), sub["tot_fp"].sum(), sub["tot_fn"].sum()
                loeo_s_tmp.append(f_tp / max(1, f_tp + f_fp + f_fn))
                loeo_s_tot.append(t_tp / max(1, t_tp + t_fp + t_fn))
            loeo_tmp.append(float(np.mean(loeo_s_tmp)))
            loeo_tot.append(float(np.mean(loeo_s_tot)))
    else:
        loeo_tmp = [float(np.mean(p_tmp_ious))]
        loeo_tot = [float(np.mean(p_tot_ious))]

    # Geodesic area & valid pixels from first seed
    sub0 = df_units[df_units[seed_col] == seeds[0]]
    tmp_valid_px = int((sub0["tmp_tp"] + sub0["tmp_fp"] + sub0["tmp_fn"] + sub0["tmp_tn"]).sum())
    tot_valid_px = int((sub0["tot_tp"] + sub0["tot_fp"] + sub0["tot_fn"] + sub0["tot_tn"]).sum())
    tmp_area_km2 = 0.0
    tot_area_km2 = 0.0
    for _, r in sub0.iterrows():
        px_a = px_area_map.get(str(r[event_col]), px_area_map.get(str(r[unit_col]), 1e-4))
        tmp_area_km2 += float(r["tmp_tp"] + r["tmp_fn"]) * px_a
        tot_area_km2 += float(r["tot_tp"] + r["tot_fn"]) * px_a

    return {
        "n_seeds": len(seeds),
        "n_events": len(events),
        "n_units": int(sub0[unit_col].nunique()),
        "temp_pooled_iou_mean": float(np.mean(p_tmp_ious)),
        "temp_pooled_iou_sd": float(np.std(p_tmp_ious, ddof=1)) if len(seeds) > 1 else 0.0,
        "temp_evmac_iou_mean": float(np.mean(em_tmp_ious)),
        "temp_evmac_iou_sd": float(np.std(em_tmp_ious, ddof=1)) if len(seeds) > 1 else 0.0,
        "temp_pooled_f1_mean": float(np.mean(p_tmp_f1s)),
        "loeo_temp_pooled_min": float(np.min(loeo_tmp)),
        "loeo_temp_pooled_max": float(np.max(loeo_tmp)),
        "temp_valid_px": tmp_valid_px,
        "temp_ref_flood_area_km2": round(tmp_area_km2, 3),
        "tot_pooled_iou_mean": float(np.mean(p_tot_ious)),
        "tot_pooled_iou_sd": float(np.std(p_tot_ious, ddof=1)) if len(seeds) > 1 else 0.0,
        "tot_evmac_iou_mean": float(np.mean(em_tot_ious)),
        "tot_evmac_iou_sd": float(np.std(em_tot_ious, ddof=1)) if len(seeds) > 1 else 0.0,
        "tot_pooled_f1_mean": float(np.mean(p_tot_f1s)),
        "loeo_tot_pooled_min": float(np.min(loeo_tot)),
        "loeo_tot_pooled_max": float(np.max(loeo_tot)),
        "tot_valid_px": tot_valid_px,
        "tot_ref_water_area_km2": round(tot_area_km2, 3),
    }


def paired_hypothesis_test(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    unit_col: str,
    event_col: str,
    task_prefix: str = "tmp",
    n_boot: int = 5000,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Paired statistical comparison between Model A and Model B on aligned spatial units.

    Uses the EXACT seed-averaged Pooled IoU estimator (`mean_s IoU_s(A) - mean_s IoU_s(B)`)
    so `delta_pooled_point` matches the Table 2 / Master Ledger column differences to machine
    precision and every bootstrap resample evaluates the exact same estimator (guaranteeing
    `delta_pooled_ci95_lo <= delta_pooled_point <= delta_pooled_ci95_hi`).
    """
    agg_cols = [f"{task_prefix}_tp", f"{task_prefix}_fp", f"{task_prefix}_fn"]
    seeds_a = sorted(df_a["seed"].unique().tolist())
    seeds_b = sorted(df_b["seed"].unique().tolist())

    # Align common spatial units (event, unit_id) across both models
    units_a = df_a[[event_col, unit_col]].drop_duplicates()
    units_b = df_b[[event_col, unit_col]].drop_duplicates()
    units = units_a.merge(units_b, on=[event_col, unit_col]).sort_values([event_col, unit_col]).reset_index(drop=True)
    n_u = len(units)
    events = units[event_col].values
    uniq_ev = sorted(np.unique(events).tolist())

    def _build_seed_arrays(df_in: pd.DataFrame, seeds: List[Any]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        tp_s = np.zeros((len(seeds), n_u), dtype=np.float64)
        fp_s = np.zeros((len(seeds), n_u), dtype=np.float64)
        fn_s = np.zeros((len(seeds), n_u), dtype=np.float64)
        for si, sd in enumerate(seeds):
            sub = units.merge(df_in[df_in["seed"] == sd][[event_col, unit_col] + agg_cols], on=[event_col, unit_col], how="left")
            tp_s[si] = sub[agg_cols[0]].fillna(0.0).values
            fp_s[si] = sub[agg_cols[1]].fillna(0.0).values
            fn_s[si] = sub[agg_cols[2]].fillna(0.0).values
        return tp_s, fp_s, fn_s

    tp_a, fp_a, fn_a = _build_seed_arrays(df_a, seeds_a)
    tp_b, fp_b, fn_b = _build_seed_arrays(df_b, seeds_b)

    def _mean_seed_pooled_iou(tp_mat: np.ndarray, fp_mat: np.ndarray, fn_mat: np.ndarray, idx: np.ndarray) -> float:
        s_tp = tp_mat[:, idx].sum(axis=1)
        s_den = np.maximum(1.0, s_tp + fp_mat[:, idx].sum(axis=1) + fn_mat[:, idx].sum(axis=1))
        return float(np.mean(s_tp / s_den))

    all_idx = np.arange(n_u)
    pooled_a = _mean_seed_pooled_iou(tp_a, fp_a, fn_a, all_idx)
    pooled_b = _mean_seed_pooled_iou(tp_b, fp_b, fn_b, all_idx)
    delta_pooled_point = pooled_a - pooled_b

    ev_indices = [np.where(events == e)[0] for e in uniq_ev]
    ev_ious_a = [_mean_seed_pooled_iou(tp_a, fp_a, fn_a, idx) for idx in ev_indices]
    ev_ious_b = [_mean_seed_pooled_iou(tp_b, fp_b, fn_b, idx) for idx in ev_indices]
    delta_evmac_point = float(np.mean(ev_ious_a) - np.mean(ev_ious_b))

    # Unit-level seed-averaged IoUs for paired two-sided Wilcoxon signed-rank test
    den_a_u = tp_a + fp_a + fn_a
    den_b_u = tp_b + fp_b + fn_b
    valid_u = (den_a_u.mean(axis=0) > 0) | (den_b_u.mean(axis=0) > 0)
    u_iou_a = np.mean(tp_a[:, valid_u] / np.maximum(1e-9, den_a_u[:, valid_u]), axis=0)
    u_iou_b = np.mean(tp_b[:, valid_u] / np.maximum(1e-9, den_b_u[:, valid_u]), axis=0)
    u_diff = u_iou_a - u_iou_b
    nz = np.abs(u_diff) > 1e-12
    if int(nz.sum()) >= 3:
        _, p_wilc = wilcoxon(u_diff[nz], alternative="two-sided", zero_method="wilcox")
        p_wilc = float(p_wilc)
    else:
        p_wilc = 1.0

    # Event-stratified chip bootstrap (OOD-113) or event-cluster bootstrap (External E7)
    rng = np.random.default_rng(seed)
    boot_pooled = np.empty(n_boot, dtype=np.float64)
    boot_evmac = np.empty(n_boot, dtype=np.float64)
    is_chip_strat = n_u > len(uniq_ev)

    if is_chip_strat:
        for b in range(n_boot):
            sel_all = []
            e_da, e_db = [], []
            for idx_arr in ev_indices:
                draw = rng.choice(idx_arr, size=len(idx_arr), replace=True)
                sel_all.append(draw)
                e_da.append(_mean_seed_pooled_iou(tp_a, fp_a, fn_a, draw))
                e_db.append(_mean_seed_pooled_iou(tp_b, fp_b, fn_b, draw))
            sel = np.concatenate(sel_all)
            boot_pooled[b] = _mean_seed_pooled_iou(tp_a, fp_a, fn_a, sel) - _mean_seed_pooled_iou(tp_b, fp_b, fn_b, sel)
            boot_evmac[b] = float(np.mean(e_da) - np.mean(e_db))
        boot_scheme = "event_stratified_chip_bootstrap_5000"
    else:
        n_e = len(uniq_ev)
        ev_arr_a = np.array(ev_ious_a, dtype=np.float64)
        ev_arr_b = np.array(ev_ious_b, dtype=np.float64)
        for b in range(n_boot):
            draw = rng.integers(0, n_e, size=n_e)
            boot_pooled[b] = _mean_seed_pooled_iou(tp_a, fp_a, fn_a, draw) - _mean_seed_pooled_iou(tp_b, fp_b, fn_b, draw)
            boot_evmac[b] = float(np.mean(ev_arr_a[draw] - ev_arr_b[draw]))
        boot_scheme = "event_cluster_bootstrap_5000"

    ci_lo = float(np.percentile(boot_pooled, 2.5))
    ci_hi = float(np.percentile(boot_pooled, 97.5))
    assert ci_lo - 1e-9 <= delta_pooled_point <= ci_hi + 1e-9, (
        f"Out-of-CI point estimate: delta={delta_pooled_point:.5f} not in [{ci_lo:.5f}, {ci_hi:.5f}]"
    )

    # LOEO delta range
    loeo_deltas_p, loeo_deltas_em = [], []
    for drop_i, drop_e in enumerate(uniq_ev):
        keep = np.where(events != drop_e)[0]
        loeo_deltas_p.append(_mean_seed_pooled_iou(tp_a, fp_a, fn_a, keep) - _mean_seed_pooled_iou(tp_b, fp_b, fn_b, keep))
        rem_e = [i for i in range(len(uniq_ev)) if i != drop_i]
        loeo_deltas_em.append(float(np.mean([ev_ious_a[i] - ev_ious_b[i] for i in rem_e])))

    return {
        "n_paired_units": int(n_u),
        "n_events": len(uniq_ev),
        "bootstrap_scheme": boot_scheme,
        "iou_a_pooled": round(pooled_a, 5),
        "iou_b_pooled": round(pooled_b, 5),
        "delta_pooled_point": round(delta_pooled_point, 5),
        "delta_pooled_ci95_lo": round(ci_lo, 5),
        "delta_pooled_ci95_hi": round(ci_hi, 5),
        "loeo_delta_pooled_min": round(float(np.min(loeo_deltas_p)), 5),
        "loeo_delta_pooled_max": round(float(np.max(loeo_deltas_p)), 5),
        "iou_a_evmac": round(float(np.mean(ev_ious_a)), 5),
        "iou_b_evmac": round(float(np.mean(ev_ious_b)), 5),
        "delta_evmac_point": round(delta_evmac_point, 5),
        "delta_evmac_ci95_lo": round(float(np.percentile(boot_evmac, 2.5)), 5),
        "delta_evmac_ci95_hi": round(float(np.percentile(boot_evmac, 97.5)), 5),
        "loeo_delta_evmac_min": round(float(np.min(loeo_deltas_em)), 5),
        "loeo_delta_evmac_max": round(float(np.max(loeo_deltas_em)), 5),
        "p_wilcoxon_raw": p_wilc,
    }


def main() -> int:
    # Load true WGS84 geodesic pixel areas (km^2/px) for Sen1Floods11 OOD events & External E7 events
    lin_v4 = pd.read_csv(TABLES_DIR / "v4_event_lineage.csv")
    ood_px_area = {
        str(r["event"]): float(r["geod_area_km2_mean"]) / (512.0 * 512.0)
        for _, r in lin_v4[lin_v4["dataset"] == "Sen1Floods11_HandLabeled"].iterrows()
    }
    w2w_px_area = {
        str(r["event"]): float(r["geod_area_km2_mean"]) / (2560.0 * 2560.0)
        for _, r in lin_v4[lin_v4["dataset"] == "WallToWall_2560"].iterrows()
    }
    lin_e7 = pd.read_csv(TABLES_DIR / "v4_3_e7_lineage.csv")
    e7_px_area = {str(r["event_id"]): float(r["px_area_km2"]) for _, r in lin_e7.iterrows()}

    ledger_rows: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------
    # 1. Sen1Floods11 OOD-113 (Benchmark + V4-2 Ablations per-chip raw TP/FP/FN/TN)
    # ------------------------------------------------------------------
    df_e23_ch = pd.read_csv(TABLES_DIR / "v4_2_e2_e3_per_chip.csv").rename(columns={"variant": "model"})
    df_e45_ch = pd.read_csv(TABLES_DIR / "v4_2_e4_e5_per_chip.csv").rename(columns={"variant": "model"})
    df_e6o_ch = pd.read_csv(TABLES_DIR / "v4_2_e6_optical_adfi_per_chip.csv")
    df_e6p_ch = pd.read_csv(TABLES_DIR / "v4_2_e6_pretrain_isolation_per_chip.csv").rename(columns={"regime": "model"})

    # Also build per-event table from v4_p0_04_ood_dual_task.csv for D1-D4, V2_M0_SAR, B1, B2, Ours_A0..A2
    df_p04 = pd.read_csv(TABLES_DIR / "v4_p0_04_ood_dual_task.csv")
    df_p04_ev = df_p04[(df_p04["event"] != "ALL_OOD") & (~df_p04["jrc_input_stripped"])]
    p04_tmp = df_p04_ev[df_p04_ev["task_def"] == "temp_flood_jrc_occ80"].rename(
        columns={"tp": "tmp_tp", "fp": "tmp_fp", "fn": "tmp_fn", "tn": "tmp_tn"}
    )[["model", "mode", "seed", "event", "tmp_tp", "tmp_fp", "tmp_fn", "tmp_tn"]]
    p04_tot = df_p04_ev[df_p04_ev["task_def"] == "total_surface_water"].rename(
        columns={"tp": "tot_tp", "fp": "tot_fp", "fn": "tot_fn", "tn": "tot_tn"}
    )[["model", "mode", "seed", "event", "tot_tp", "tot_fp", "tot_fn", "tot_tn"]]
    df_p04_merged = p04_tmp.merge(p04_tot, on=["model", "mode", "seed", "event"])
    df_p04_merged["chip_id"] = df_p04_merged["event"]  # event-level units

    # Ledger entries for Sen1Floods11 OOD-113 Benchmark (event-level from v4_p0_04)
    for (m, md), grp in df_p04_merged.groupby(["model", "mode"]):
        met = _compute_unit_metrics(grp, "chip_id", "event", "seed", ood_px_area)
        ledger_rows.append({"dataset": "Sen1Floods11_OOD113", "family": "V2_Benchmark_P0_04", "subset": "ALL_4_EVENTS", "mode": md, "model": m, **met})

    # Ledger entries for Stage V4-2 Ablations (chip-level 113 chips)
    for fam, df_src in [
        ("V4_2_E2_E3_Graph", df_e23_ch),
        ("V4_2_E4_E5_Gates_Rad_Wind", df_e45_ch),
        ("V4_2_E6_Optical_ADFI", df_e6o_ch),
        ("V4_2_E6_Pretrain_Isolation", df_e6p_ch),
    ]:
        for (m, md), grp in df_src.groupby(["model", "mode"]):
            met = _compute_unit_metrics(grp, "chip_id", "event", "seed", ood_px_area)
            ledger_rows.append({"dataset": "Sen1Floods11_OOD113", "family": fam, "subset": "ALL_4_EVENTS", "mode": md, "model": m, **met})

    # ------------------------------------------------------------------
    # 2. External E7 Blind Cross-Dataset Benchmark (8 events, 1024x1024)
    # ------------------------------------------------------------------
    df_e7 = pd.read_csv(TABLES_DIR / "v4_3_e7_per_event.csv")
    df_e7["unit_id"] = df_e7["event_id"]
    for subset_name, df_sub in [
        ("ALL_8_EVENTS", df_e7),
        ("NON_S2_7_EVENTS", df_e7[~df_e7["ref_sensor"].str.contains("Optical", na=False)]),
    ]:
        for (m, md), grp in df_sub.groupby(["model", "mode"]):
            met = _compute_unit_metrics(grp, "unit_id", "event_id", "seed", e7_px_area)
            ledger_rows.append({"dataset": "External_E7_CEMS_Blind", "family": "E7_Locked_External", "subset": subset_name, "mode": md, "model": m, **met})

    # ------------------------------------------------------------------
    # 3. Wall-to-Wall Continuous Floodplains (E8 Rectified Dual-Domain)
    # ------------------------------------------------------------------
    df_w2w = pd.read_csv(TABLES_DIR / "v4_3_e8_w2w_rectified_per_seed.csv")
    for (run_id, sid, md, m), grp in df_w2w.groupby(["run_id", "site_id", "mode", "model"]):
        for dom_prefix, tmp_k, tot_k in [
            ("strict_gfm_common", "strict_gfm_common_temp", "strict_gfm_common_total"),
            ("full_scene", "full_scene_temp", "full_scene_total"),
        ]:
            gt = grp[grp["domain_task"] == tmp_k].rename(columns={"tp": "tmp_tp", "fp": "tmp_fp", "fn": "tmp_fn", "tn": "tmp_tn"})
            ga = grp[grp["domain_task"] == tot_k].rename(columns={"tp": "tot_tp", "fp": "tot_fp", "fn": "tot_fn", "tn": "tot_tn"})
            if gt.empty or ga.empty:
                continue
            gm = gt[["seed", "tmp_tp", "tmp_fp", "tmp_fn", "tmp_tn"]].merge(
                ga[["seed", "tot_tp", "tot_fp", "tot_fn", "tot_tn"]], on="seed"
            )
            gm["event_id"] = sid
            gm["unit_id"] = sid
            met = _compute_unit_metrics(gm, "unit_id", "event_id", "seed", w2w_px_area)
            ledger_rows.append({"dataset": f"W2W_{run_id}", "family": "E8_W2W_DualDomain", "subset": dom_prefix, "mode": md, "model": m, **met})

    df_ledger = pd.DataFrame(ledger_rows)
    tmp_l = OUT_LEDGER.with_suffix(".csv.tmp")
    df_ledger.to_csv(tmp_l, index=False)
    os.replace(tmp_l, OUT_LEDGER)

    # ------------------------------------------------------------------
    # 4. Pre-Specified Primary Hypothesis Tests with Holm & BH-FDR
    # ------------------------------------------------------------------
    # Build unified per-chip dataframe for OOD-113 (Benchmark + V4-2 Ablations, 113 chips x 3 seeds)
    df_bench_ch = pd.read_csv(TABLES_DIR / "v4_p0_04_ood_per_chip.csv")
    ood_chip_all = pd.concat([df_bench_ch, df_e23_ch, df_e45_ch, df_e6o_ch, df_e6p_ch], ignore_index=True)

    hyp_rows: List[Dict[str, Any]] = []

    def _add_hyp(family: str, hyp_id: str, dataset: str, mode: str, model_a: str, model_b: str, df_pool: pd.DataFrame, unit_col: str, event_col: str, task_prefix: str = "tmp"):
        da = df_pool[(df_pool["model"] == model_a) & (df_pool["mode"] == mode)]
        db = df_pool[(df_pool["model"] == model_b) & (df_pool["mode"] == mode)]
        if da.empty or db.empty:
            print(f"[WARN] Skipping hypothesis {hyp_id}: empty slice ({len(da)}, {len(db)})")
            return
        res = paired_hypothesis_test(da, db, unit_col=unit_col, event_col=event_col, task_prefix=task_prefix)
        hyp_rows.append({
            "family": family,
            "hypothesis_id": hyp_id,
            "dataset": dataset,
            "task": "temp_flood_only" if task_prefix == "tmp" else "total_surface_water",
            "mode": mode,
            "model_a": model_a,
            "model_b": model_b,
            **res,
        })

    # Family 0: H_Table2_OOD_Benchmark (ALL 17 comparator rows in Table 2 Panels A & B, Temp Flood-Only, n=113 chips)
    tab2_pairs = [
        ("H_T2_OursFull_vs_Otsu_s1", "s1_only", "Ours_Full", "B1_Otsu_HAND", "tmp"),
        ("H_T2_OursFull_vs_ADFI_s1", "s1_only", "Ours_Full", "SAR_ADFI_CD_HAND", "tmp"),
        ("H_T2_OursFull_vs_BiTemp_s1", "s1_only", "Ours_Full", "B2_BiTemp_CD", "tmp"),
        ("H_T2_OursFull_vs_ResUNet_s1", "s1_only", "Ours_Full", "D1_ResUNet_Pre", "tmp"),
        ("H_T2_OursFull_vs_M0UNet_s1", "s1_only", "Ours_Full", "V2_M0_SAR", "tmp"),
        ("H_T2_OursFull_vs_DOFA_s1", "s1_only", "Ours_Full", "D4_RS_Foundation", "tmp"),
        ("H_T2_OursFull_vs_ConvNeXt_s1", "s1_only", "Ours_Full", "D3_ConvNeXt_UPerNet", "tmp"),
        ("H_T2_OursFull_vs_NoGraph_s1", "s1_only", "Ours_Full", "Ours_A3", "tmp"),
        ("H_T2_OursFull_vs_SegFormer_s1", "s1_only", "Ours_Full", "D2_SegFormer_B2", "tmp"),
        ("H_T2_OursFull_vs_DOFA_mm", "s1_s2_cloud_filtered", "Ours_Full", "D4_RS_Foundation", "tmp"),
        ("H_T2_OursFull_vs_Opt1MNDWI_mm", "s1_s2_cloud_filtered", "Ours_Full", "Opt1_MNDWI_Thresh", "tmp"),
        ("H_T2_OursFull_vs_ResUNet_mm", "s1_s2_cloud_filtered", "Ours_Full", "D1_ResUNet_Pre", "tmp"),
        ("H_T2_OursFull_vs_ConvNeXt_mm", "s1_s2_cloud_filtered", "Ours_Full", "D3_ConvNeXt_UPerNet", "tmp"),
        ("H_T2_OursFull_vs_Opt2SegF_mm", "s1_s2_cloud_filtered", "Ours_Full", "Opt2_S2_SegFormer_B2", "tmp"),
        ("H_T2_OursFull_vs_Opt2Conv_mm", "s1_s2_cloud_filtered", "Ours_Full", "Opt2_S2_ConvNeXt_UPerNet", "tmp"),
        ("H_T2_OursFull_vs_SegFormer_mm", "s1_s2_cloud_filtered", "Ours_Full", "D2_SegFormer_B2", "tmp"),
        ("H_T2_OursFull_vs_NoGraph_mm", "s1_s2_cloud_filtered", "Ours_Full", "Ours_A3", "tmp"),
    ]
    for hid, md, ma, mb, tp in tab2_pairs:
        _add_hyp("H_Table2_OOD_Benchmark", hid, "Sen1Floods11_OOD113", md, ma, mb, ood_chip_all, "chip_id", "event", tp)

    # Family 1: H_V42_Mechanism (Sen1Floods11 OOD-113 controlled H1/H2 interventions, chip-level n=113)
    mech_pairs = [
        ("H_E2_G4_vs_G0_s1", "s1_only", "G4_Full_Reliability", "G0_NoGraph", "tmp"),
        ("H_E2_G3_vs_G0_s1", "s1_only", "G3_VarianceOnly", "G0_NoGraph", "tmp"),
        ("H_E2_G4_vs_G1_s1", "s1_only", "G4_Full_Reliability", "G1_Unconditional_U1", "tmp"),
        ("H_E2_OursFull_vs_G0_s1", "s1_only", "Ours_Full_Published", "G0_NoGraph", "tmp"),
        ("H_E2_OursFull_vs_G0_mm", "s1_s2_cloud_filtered", "Ours_Full_Published", "G0_NoGraph", "tmp"),
        ("H_E3_G4_vs_T1Iso_s1", "s1_only", "G4_Full_Reliability", "T1_Isotropic_Graph", "tmp"),
        ("H_E3_G4_vs_T1Iso_s1_tot", "s1_only", "G4_Full_Reliability", "T1_Isotropic_Graph", "tot"),
        ("H_E3_G4_vs_T2PermD8_s1", "s1_only", "G4_Full_Reliability", "T2_Permuted_D8", "tmp"),
        ("H_E3_G4_vs_T3NoFlat_s1", "s1_only", "G4_Full_Reliability", "T3_NoFlatMask", "tmp"),
        ("H_E4_SandOnly_vs_NoGates_s1", "s1_only", "E4_Sand_Only", "E4_No_Gates", "tmp"),
        ("H_E4_CanopyOnly_vs_NoGates_s1", "s1_only", "E4_Canopy_Only", "E4_No_Gates", "tmp"),
        ("H_E5_Gamma0_vs_RawSigma0_s1", "s1_only", "Ref_Matched_A3", "E5_RawSigma0", "tmp"),
        ("H_E5_WindAug_vs_NoWind_s1_tmp", "s1_only", "Ref_Matched_A3", "E5_NoWindAug", "tmp"),
        ("H_E5_WindAug_vs_NoWind_s1_tot", "s1_only", "Ref_Matched_A3", "E5_NoWindAug", "tot"),
        ("H_E6_OursFull_vs_ADFI_s1", "s1_only", "Ours_Full_Published", "SAR_ADFI_CD_HAND", "tmp"),
        ("H_E6_OursFull_vs_Opt2SegF_mm", "s1_s2_cloud_filtered", "Ours_Full_Published", "Opt2_S2_SegFormer_B2", "tmp"),
        ("H_E6_UnfiltWeak_vs_Scratch_s1", "s1_only", "Pretrain_Unfiltered_2093Weak", "Pretrain_Scratch_0Weak", "tmp"),
        ("H_E6_Cleanlab_vs_UnfiltWeak_s1", "s1_only", "Pretrain_Cleanlab_2036Weak", "Pretrain_Unfiltered_2093Weak", "tmp"),
    ]
    for hid, md, ma, mb, tp in mech_pairs:
        _add_hyp("H_V42_Mechanism", hid, "Sen1Floods11_OOD113", md, ma, mb, ood_chip_all, "chip_id", "event", tp)

    # Family 2: H_E7_External_Blind (External E7, 8 independent events, event-cluster bootstrap)
    e7_pairs = [
        ("H_E7_OursFull_vs_D2SegF_s1", "s1_only", "Ours_Full_Published", "D2_SegFormer_B2", "tmp"),
        ("H_E7_OursFull_vs_D3Conv_s1", "s1_only", "Ours_Full_Published", "D3_ConvNeXt_UPerNet", "tmp"),
        ("H_E7_OursFull_vs_D1ResU_s1", "s1_only", "Ours_Full_Published", "D1_ResUNet_Pre", "tmp"),
        ("H_E7_OursFull_vs_D4DOFA_s1", "s1_only", "Ours_Full_Published", "D4_RS_Foundation", "tmp"),
        ("H_E7_OursFull_vs_G0_s1", "s1_only", "Ours_Full_Published", "G0_NoGraph", "tmp"),
        ("H_E7_OursFull_vs_ADFI_s1", "s1_only", "Ours_Full_Published", "SAR_ADFI_CD_HAND", "tmp"),
        ("H_E7_OursFull_vs_B2BiTemp_s1", "s1_only", "Ours_Full_Published", "B2_BiTemp_CD", "tmp"),
        ("H_E7_OursFull_vs_D2SegF_mm", "s1_s2_cloud_filtered", "Ours_Full_Published", "D2_SegFormer_B2", "tmp"),
        ("H_E7_OursFull_vs_D3Conv_mm", "s1_s2_cloud_filtered", "Ours_Full_Published", "D3_ConvNeXt_UPerNet", "tmp"),
        ("H_E7_OursFull_vs_D4DOFA_mm", "s1_s2_cloud_filtered", "Ours_Full_Published", "D4_RS_Foundation", "tmp"),
        ("H_E7_OursFull_vs_G0_mm", "s1_s2_cloud_filtered", "Ours_Full_Published", "G0_NoGraph", "tmp"),
        ("H_E7_OursFull_vs_Opt2SegF_mm", "s1_s2_cloud_filtered", "Ours_Full_Published", "Opt2_S2_SegFormer_B2", "tmp"),
        ("H_E7_OursFull_vs_Opt1MNDWI_mm", "s1_s2_cloud_filtered", "Ours_Full_Published", "Opt1_MNDWI_Thresh", "tmp"),
    ]
    for hid, md, ma, mb, tp in e7_pairs:
        _add_hyp("H_E7_External_Blind", hid, "External_E7_8Events", md, ma, mb, df_e7, "unit_id", "event_id", tp)

    df_hyp = pd.DataFrame(hyp_rows)
    # Apply Holm-Bonferroni & Benjamini-Hochberg within each pre-specified family
    df_hyp["p_holm"] = np.nan
    df_hyp["q_bh_fdr"] = np.nan
    for fam, grp_idx in df_hyp.groupby("family").groups.items():
        p_raw = df_hyp.loc[grp_idx, "p_wilcoxon_raw"].values.astype(np.float64)
        df_hyp.loc[grp_idx, "p_holm"] = holm_bonferroni(p_raw)
        df_hyp.loc[grp_idx, "q_bh_fdr"] = benjamini_hochberg(p_raw)

    tmp_h = OUT_HYP.with_suffix(".csv.tmp")
    df_hyp.to_csv(tmp_h, index=False)
    os.replace(tmp_h, OUT_HYP)

    print(f"[UNIFIED-STATS] Saved master ledger -> {OUT_LEDGER} ({len(df_ledger)} rows)")
    print(f"[UNIFIED-STATS] Saved hypothesis tests -> {OUT_HYP} ({len(df_hyp)} rows)")
    print("\n=== Pre-Specified Hypothesis Tests (Point Delta, 95% Boot CI, LOEO Range, Raw/Holm/BH-FDR p) ===")
    cols_show = [
        "family", "hypothesis_id", "delta_pooled_point", "delta_pooled_ci95_lo", "delta_pooled_ci95_hi",
        "loeo_delta_pooled_min", "loeo_delta_pooled_max", "p_wilcoxon_raw", "p_holm", "q_bh_fdr",
    ]
    print(df_hyp[cols_show].round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
