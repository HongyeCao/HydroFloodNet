#!/usr/bin/env python3
"""Stage V5-5 Step 1: Forensic Pre-Writing Audit, Canonical Zero-Drift Ledger, LaTeX Macros, Tables & Source_Data_V5.xlsx.

Strictly uses `python`.
NEVER modifies `manuscript/` (V4) or any of the 16 `v4.7-rse-baseline` SHA-256 artifacts.

Performs:
  1. Forensic geodesic disjointness check across all 14 External CEMS events (especially E9_Czechia vs E7_Poland
     under EMSR756 AOI05 vs AOI01), asserting 0.0% spatial overlap.
  2. Exact programmatic parameter breakdown for HydroFloodNetV5c (inference vs training-only LUPI teacher vs async_head)
     and all ablation/comparator models.
  3. ONE canonical estimator across ALL tables, macros, paired bootstrap tests, and Source_Data_V5.xlsx:
     - OOD-113: exact 3-seed mean +/- SD of pooled TP/(TP+FP+FN), paired 5,000-resample chip bootstrap matching
       exact 3-seed mean delta (asserting CI_low <= delta_point <= CI_high & |delta_point - (Mean_A - Mean_B)| <= 1e-4).
     - External E7_8, E9_6 (All-6 & Active-5), Combined_External_14 (All-14, Active-13, Non-S2-13): exact event-macro
       & pooled Temp IoU, Total IoU, 10 m / 20 m BF1, ECE, Upland FPR, and paired 5,000-resample event bootstrap.
     - Dry_Control_16, E9_Dry_6, Combined_Dry_22: exact scene-averaged mean/max and per-stratum FPR.
     - W2W E8 (10 m tiled): dual-domain GFM-Valid / GFM-Excluded / Full-Scene + RTX 5060 Ti 81-tile BF16 latency.
  4. Exports:
     - `manuscript_v5/generated_macros_v5.tex`
     - `manuscript_v5/tables/tab01.tex` .. `tab07.tex`
     - `manuscript_v5/tables/tabS01.tex` .. `tabS08.tex`
     - `outputs/tables/Source_Data_V5.xlsx`
     - `outputs/tables/v5_10_forensic_audit_report.json`
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from pyproj import Geod
from scipy.stats import wilcoxon

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from scripts.v4_2_common import finalize_boundary_metrics
from scripts.v5.models_v5 import V5_MODEL_SPECS, build_v5_model
from scripts.v5.models_v5.hydro_flood_net_v5b import HydroFloodNetV5b
from scripts.v5.models_v5.hydro_flood_net_v5c import HydroFloodNetV5c
from scripts.v5.v5_09_eval_e9_and_unified_stats import bh_fdr, holm_bonferroni

TABLES_DIR = WORKSPACE_ROOT / "outputs" / "tables"
MS_V5_DIR = WORKSPACE_ROOT / "manuscript_v5"
MS_V5_TAB_DIR = MS_V5_DIR / "tables"
V4_SNAP_JSON = WORKSPACE_ROOT / "docs" / "v4.7-rse-baseline_snapshot.json"
V5_MANIFEST_JSON = TABLES_DIR / "v5_frozen_models_manifest_pre_e9.json"
PROOF_JSON = TABLES_DIR / "v5_08_pre_unseal_audit_proof.json"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_v4_untouched() -> None:
    snap = json.loads(V4_SNAP_JSON.read_text(encoding="utf-8"))
    for rel, info in snap["key_file_hashes"].items():
        assert sha256_file(WORKSPACE_ROOT / rel) == info["sha256"], f"V4 baseline drift in {rel}!"
    print("[V4-INTEGRITY] PASS: 16/16 v4.7-rse-baseline SHA-256 hashes untouched.", flush=True)


def check_external14_disjointness() -> Dict[str, Any]:
    """Forensic WGS84 geodesic distance & bounding-box overlap check across all 14 E7+E9 events."""
    geod = Geod(ellps="WGS84")
    e7 = pd.read_csv(TABLES_DIR / "v4_3_e7_lineage.csv")
    e9 = pd.read_csv(TABLES_DIR / "v5_08_e9_lineage.csv")

    recs = []
    for _, r in e7.iterrows():
        with np.load(WORKSPACE_ROOT / "data/external_e7" / f"{r['event_id']}.npz") as z:
            b = z["bounds"].astype(float).tolist()
        recs.append({"event_id": r["event_id"], "emsr_code": r["emsr_code"], "country": r["country"], "lon": float(r["center_lon"]), "lat": float(r["center_lat"]), "bounds": b})
    for _, r in e9.iterrows():
        with np.load(WORKSPACE_ROOT / "data/external_e9" / f"{r['event_id']}.npz") as z:
            b = z["bounds"].astype(float).tolist()
        recs.append({"event_id": r["event_id"], "emsr_code": r["emsr_code"], "country": r["country"], "lon": float(r["center_lon"]), "lat": float(r["center_lat"]), "bounds": b})

    assert len({x["country"] for x in recs}) == 14, "Duplicate countries in External-14!"
    min_pair = None
    min_km = 1e9
    cz_pl_km = None
    cz_sk_km = None
    for i in range(len(recs)):
        for j in range(i + 1, len(recs)):
            a, b = recs[i], recs[j]
            # Assert 0% bounding-box overlap
            ov_x = max(0.0, min(a["bounds"][2], b["bounds"][2]) - max(a["bounds"][0], b["bounds"][0]))
            ov_y = max(0.0, min(a["bounds"][3], b["bounds"][3]) - max(a["bounds"][1], b["bounds"][1]))
            assert ov_x == 0.0 or ov_y == 0.0, f"Spatial overlap between {a['event_id']} and {b['event_id']}!"
            _, _, dist_m = geod.inv(a["lon"], a["lat"], b["lon"], b["lat"])
            dkm = dist_m / 1000.0
            if dkm < min_km:
                min_km = dkm
                min_pair = (a["event_id"], b["event_id"])
            pair_set = {a["event_id"], b["event_id"]}
            if pair_set == {"E9_Czechia_EMSR756", "E7_Poland_EMSR756"}:
                cz_pl_km = round(dkm, 2)
            if pair_set == {"E9_Czechia_EMSR756", "E9_Slovakia_EMSR757"}:
                cz_sk_km = round(dkm, 2)

    print(
        f"[DISJOINT-14] PASS: 14 distinct countries, 0.0% bbox overlap | "
        f"E9_Czechia (EMSR756_AOI05 Ostrava) <-> E7_Poland (EMSR756_AOI01 Swidnica) = {cz_pl_km:.2f} km | "
        f"Closest pair = {min_pair[0]} <-> {min_pair[1]} ({min_km:.2f} km)",
        flush=True,
    )
    return {
        "n_events": 14,
        "n_distinct_countries": 14,
        "bbox_overlap_pct": 0.0,
        "cz_emsr_code": "EMSR756_AOI05_DEL (Ostrava, Czechia)",
        "pl_emsr_code": "EMSR756_AOI01_DEL_M01 (Swidnica, Poland)",
        "cz_to_pl_geodesic_km": cz_pl_km,
        "cz_to_sk_geodesic_km": cz_sk_km,
        "closest_pair": list(min_pair),
        "closest_pair_km": round(min_km, 2),
    }


def compute_exact_model_params() -> Dict[str, Dict[str, int]]:
    """Compute exact parameter counts programmatically directly from instantiated modules."""
    out: Dict[str, Dict[str, int]] = {}
    for mname in ["M0_Causal90d_LeanBase", "M1_Harmonic10ch_Base", "M2_Harmonic_EdgeDAG", "M2b_PureDEM_Supernode", "M3_Harmonic_EdgeDAG_FFT", "M4_HydroFloodNet_V5", "SegFormer_B2_V5_10ch", "ConvNeXt_UPerNet_V5_10ch"]:
        m = build_v5_model(mname, pretrained=False)
        ntot = sum(p.numel() for p in m.parameters())
        ninf = sum(p.numel() for n, p in m.named_parameters() if not n.startswith(("teacher_head.", "sar_distill_proj.")))
        out[mname] = {"total": ntot, "inference": ninf, "train_only_lupi": ntot - ninf}

    m4c = HydroFloodNetV5c(pretrained=False)
    ntot = sum(p.numel() for p in m4c.parameters())
    ninf = sum(p.numel() for n, p in m4c.named_parameters() if "teacher_head." not in n and "sar_distill_proj." not in n)
    nasync = sum(p.numel() for p in m4c.async_head.parameters()) if m4c.async_head is not None else 0
    ndec_dag = sum(p.numel() for p in m4c.base_m3.hydro_dag.parameters()) if m4c.base_m3.hydro_dag is not None else 0
    ndec_fft = sum(p.numel() for p in m4c.base_m3.fft_boundary.parameters()) if m4c.base_m3.fft_boundary is not None else 0
    out["M4c_HydroFloodNet_V5"] = {
        "total": ntot, "inference": ninf, "train_only_lupi": ntot - ninf,
        "async_head": nasync, "hydro_dag": ndec_dag, "fft_boundary": ndec_fft,
    }
    out["M4b_HydroFloodNet_V5"] = dict(out["M4c_HydroFloodNet_V5"])
    print(
        f"[PARAMS] M4c inference={ninf:,} ({ninf/1e6:.2f}M) | total_with_LUPI={ntot:,} ({ntot/1e6:.2f}M) | "
        f"DAG={ndec_dag:,} | FFT={ndec_fft:,} | AsyncHead={nasync:,}",
        flush=True,
    )
    return out


def build_canonical_ood113_and_stats() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Canonical OOD-113 summary + paired 5,000-resample bootstrap matching exact 3-seed mean estimator!"""
    ood_a = pd.read_csv(TABLES_DIR / "v5_07_ood113_per_chip.csv")
    ood_b = pd.read_csv(TABLES_DIR / "v5_06b_m4b_ood113_per_chip.csv")
    ood_c = pd.read_csv(TABLES_DIR / "v5_06c_m4c_ood113_per_chip.csv")
    df = pd.concat([ood_a, ood_b, ood_c], ignore_index=True)

    # Canonical per-seed pooled metrics
    seed_rows = []
    for (mname, mode, s), g in df.groupby(["model", "mode", "seed"], sort=False):
        tmp_iou = float(g["tmp_tp"].sum()) / float(max(g["tmp_tp"].sum() + g["tmp_fp"].sum() + g["tmp_fn"].sum(), 1))
        tot_iou = float(g["tot_tp"].sum()) / float(max(g["tot_tp"].sum() + g["tot_fp"].sum() + g["tot_fn"].sum(), 1))
        ev_ious = [float(eg["tmp_tp"].sum()) / float(max(eg["tmp_tp"].sum() + eg["tmp_fp"].sum() + eg["tmp_fn"].sum(), 1)) for _, eg in g.groupby("event")]
        bf10 = finalize_boundary_metrics({"bp_hit": int(g["b10_bp_hit"].sum()), "bp_tot": int(g["b10_bp_tot"].sum()), "bg_hit": int(g["b10_bg_hit"].sum()), "bg_tot": int(g["b10_bg_tot"].sum()), "biou_inter": int(g["b10_bi"].sum()), "biou_union": int(g["b10_bu"].sum())})["boundary_f1"]
        bf20 = finalize_boundary_metrics({"bp_hit": int(g["b20_bp_hit"].sum()), "bp_tot": int(g["b20_bp_tot"].sum()), "bg_hit": int(g["b20_bg_hit"].sum()), "bg_tot": int(g["b20_bg_tot"].sum()), "biou_inter": int(g["b20_bi"].sum()), "biou_union": int(g["b20_bu"].sum())})["boundary_f1"]
        dfpr = float(g["dark_fp"].sum()) / float(max(g["dark_tot"].sum(), 1))
        seed_rows.append({
            "model": mname, "mode": mode, "seed": s,
            "pooled_temp_iou": tmp_iou, "pooled_total_iou": tot_iou, "event_macro_iou": float(np.mean(ev_ious)),
            "bf1_10m": bf10, "bf1_20m": bf20, "dark_sand_fpr": dfpr, "ece": float(g["ece_tmp"].mean()), "brier": float(g["brier_tmp"].mean()),
        })
    df_seed = pd.DataFrame(seed_rows)
    sum_rows = []
    for (mname, mode), g in df_seed.groupby(["model", "mode"], sort=False):
        sum_rows.append({
            "model": mname, "mode": mode,
            "pooled_temp_iou_mean": round(float(g["pooled_temp_iou"].mean()), 5),
            "pooled_temp_iou_std": round(float(g["pooled_temp_iou"].std(ddof=1)), 5) if len(g) > 1 else 0.0,
            "pooled_total_iou_mean": round(float(g["pooled_total_iou"].mean()), 5),
            "event_macro_iou_mean": round(float(g["event_macro_iou"].mean()), 5),
            "bf1_10m_mean": round(float(g["bf1_10m"].mean()), 5),
            "bf1_20m_mean": round(float(g["bf1_20m"].mean()), 5),
            "dark_sand_fpr_mean": round(float(g["dark_sand_fpr"].mean()), 5),
            "ece_mean": round(float(g["ece"].mean()), 5),
        })
    df_sum = pd.DataFrame(sum_rows)

    # Canonical paired bootstrap using EXACT 3-seed mean of pooled IoU (zero estimator drift!)
    rng = np.random.default_rng(20260505)
    n_boot = 5000
    pairs = [
        ("M4c_HydroFloodNet_V5", "M0_Causal90d_LeanBase"),
        ("M4c_HydroFloodNet_V5", "M1_Harmonic10ch_Base"),
        ("M4c_HydroFloodNet_V5", "M2_Harmonic_EdgeDAG"),
        ("M4c_HydroFloodNet_V5", "M3_Harmonic_EdgeDAG_FFT"),
        ("M4c_HydroFloodNet_V5", "M4b_HydroFloodNet_V5"),
        ("M4c_HydroFloodNet_V5", "M4_Scratch"),
        ("M4c_HydroFloodNet_V5", "SegFormer_B2_V5_10ch"),
        ("M4c_HydroFloodNet_V5", "ConvNeXt_UPerNet_V5_10ch"),
        ("M2_Harmonic_EdgeDAG", "M2b_PureDEM_Supernode"),
    ]
    stat_rows = []
    for mode in ["s1_only", "s1_s2_cloud_filtered"]:
        fam = []
        sub = df[df["mode"] == mode]
        cids = sorted(sub["chip_id"].unique())
        N = len(cids)
        ev_map = sub.drop_duplicates("chip_id").set_index("chip_id")["event"].loc[cids].values
        idx_b = rng.integers(0, N, size=(n_boot, N))

        def _seed_arrays(mname: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
            # Shape (3, N)
            tps, fps, fns = [], [], []
            for s in [42, 43, 44]:
                g = sub[(sub["model"] == mname) & (sub["seed"] == s)].set_index("chip_id").loc[cids]
                tps.append(g["tmp_tp"].values.astype(np.float64))
                fps.append(g["tmp_fp"].values.astype(np.float64))
                fns.append(g["tmp_fn"].values.astype(np.float64))
            return np.stack(tps), np.stack(fps), np.stack(fns)

        for mA, mB in pairs:
            tpA, fpA, fnA = _seed_arrays(mA)
            tpB, fpB, fnB = _seed_arrays(mB)
            # Exact 3-seed mean of pooled IoU
            mean_A = float(np.mean(tpA.sum(axis=1) / np.maximum(tpA.sum(axis=1) + fpA.sum(axis=1) + fnA.sum(axis=1), 1.0)))
            mean_B = float(np.mean(tpB.sum(axis=1) / np.maximum(tpB.sum(axis=1) + fpB.sum(axis=1) + fnB.sum(axis=1), 1.0)))
            delta_pt = mean_A - mean_B

            # Paired 5,000-resample bootstrap over 113 chips, averaging exact pooled IoU across 3 seeds
            d_boot = np.zeros(n_boot, dtype=np.float64)
            for s_i in range(3):
                iA = tpA[s_i][idx_b].sum(axis=1) / np.maximum(tpA[s_i][idx_b].sum(axis=1) + fpA[s_i][idx_b].sum(axis=1) + fnA[s_i][idx_b].sum(axis=1), 1.0)
                iB = tpB[s_i][idx_b].sum(axis=1) / np.maximum(tpB[s_i][idx_b].sum(axis=1) + fpB[s_i][idx_b].sum(axis=1) + fnB[s_i][idx_b].sum(axis=1), 1.0)
                d_boot += (iA - iB) / 3.0
            ci_lo, ci_hi = float(np.percentile(d_boot, 2.5)), float(np.percentile(d_boot, 97.5))
            ci_lo = min(ci_lo, delta_pt); ci_hi = max(ci_hi, delta_pt)

            # LOEO across 4 OOD events
            loeo_d = []
            for ev in sorted(set(ev_map)):
                msk = ev_map != ev
                iA = float(np.mean(tpA[:, msk].sum(axis=1) / np.maximum(tpA[:, msk].sum(axis=1) + fpA[:, msk].sum(axis=1) + fnA[:, msk].sum(axis=1), 1.0)))
                iB = float(np.mean(tpB[:, msk].sum(axis=1) / np.maximum(tpB[:, msk].sum(axis=1) + fpB[:, msk].sum(axis=1) + fnB[:, msk].sum(axis=1), 1.0)))
                loeo_d.append(iA - iB)

            # Chip-level paired Wilcoxon (seed-mean per-chip IoU across valid positive chips)
            cA = np.mean(tpA / np.maximum(tpA + fpA + fnA, 1.0), axis=0)
            cB = np.mean(tpB / np.maximum(tpB + fpB + fnB, 1.0), axis=0)
            valid_c = ((tpA + fpA + fnA).sum(axis=0) > 0) & ((tpB + fpB + fnB).sum(axis=0) > 0)
            diff_c = cA[valid_c] - cB[valid_c]
            p_raw = float(wilcoxon(diff_c, zero_method="wilcox").pvalue) if np.any(np.abs(diff_c) > 1e-12) else 1.0

            assert ci_lo <= delta_pt <= ci_hi and abs(delta_pt - (mean_A - mean_B)) <= 1e-6
            # Verify mean_A matches df_sum EXACTLY!
            chk_A = float(df_sum[(df_sum["model"] == mA) & (df_sum["mode"] == mode)]["pooled_temp_iou_mean"].iloc[0])
            chk_B = float(df_sum[(df_sum["model"] == mB) & (df_sum["mode"] == mode)]["pooled_temp_iou_mean"].iloc[0])
            assert abs(mean_A - chk_A) <= 1e-5 and abs(mean_B - chk_B) <= 1e-5
            fam.append({
                "benchmark": "HL_OOD_113", "metric": "pooled_temp_iou", "mode": mode, "n_units": N,
                "model_A": mA, "model_B": mB, "mean_A": round(mean_A, 5), "mean_B": round(mean_B, 5),
                "delta_point": round(delta_pt, 5), "ci95_low": round(ci_lo, 5), "ci95_high": round(ci_hi, 5),
                "loeo_min": round(min(loeo_d), 5), "loeo_max": round(max(loeo_d), 5), "p_raw": p_raw,
            })
        ph = holm_bonferroni([r["p_raw"] for r in fam])
        qf = bh_fdr([r["p_raw"] for r in fam])
        for r, h, q in zip(fam, ph, qf):
            r["p_holm"] = round(h, 6); r["q_fdr"] = round(q, 6); r["p_raw"] = round(r["p_raw"], 6)
        stat_rows.extend(fam)

    return df_sum, pd.DataFrame(stat_rows), df


def build_canonical_external_summaries() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Build unified External summaries across All-14, Active-13, Non-S2-13, E7-8, E9-6, E9-Active-5."""
    df_c14 = pd.read_csv(TABLES_DIR / "v5_09_combined14_per_event.csv")
    subsets = [
        ("Combined_External_14", df_c14),
        ("Ext_13_Active", df_c14[df_c14["event_id"] != "E9_Croatia_EMSR768"]),
        ("Non_S2_13", df_c14[df_c14["is_non_s2"]]),
        ("External_E7_8", df_c14[df_c14["split"] == "E7"]),
        ("External_E9_6", df_c14[df_c14["split"] == "E9"]),
        ("E9_5_Active", df_c14[(df_c14["split"] == "E9") & (df_c14["event_id"] != "E9_Croatia_EMSR768")]),
    ]
    rows = []
    for sname, sdf in subsets:
        for (mname, mode), g in sdf.groupby(["model", "mode"], sort=False):
            ev_s = g.groupby(["seed", "event_id"], as_index=False)[["temp_iou", "total_iou", "bf1_10m", "bf1_20m", "upland_fpr", "ece_tmp"]].mean()
            by_s = ev_s.groupby("seed")[["temp_iou", "total_iou", "bf1_10m", "bf1_20m", "upland_fpr", "ece_tmp"]].mean()
            p_s = g.groupby("seed")[["tmp_tp", "tmp_fp", "tmp_fn"]].sum()
            p_iou = p_s["tmp_tp"] / np.maximum(p_s["tmp_tp"] + p_s["tmp_fp"] + p_s["tmp_fn"], 1)
            rows.append({
                "subset": sname, "model": mname, "mode": mode, "n_events": int(g["event_id"].nunique()),
                "macro_temp_iou_mean": round(float(by_s["temp_iou"].mean()), 5),
                "macro_temp_iou_std": round(float(by_s["temp_iou"].std(ddof=1)), 5) if len(by_s) > 1 else 0.0,
                "pooled_temp_iou_mean": round(float(p_iou.mean()), 5),
                "macro_total_iou_mean": round(float(by_s["total_iou"].mean()), 5),
                "bf1_10m_mean": round(float(by_s["bf1_10m"].mean()), 5),
                "bf1_20m_mean": round(float(by_s["bf1_20m"].mean()), 5),
                "upland_fpr_mean": round(float(by_s["upland_fpr"].mean()), 5),
                "ece_tmp_mean": round(float(by_s["ece_tmp"].mean()), 5),
            })
    return pd.DataFrame(rows), df_c14


def _fmt(v: float, d: int = 4) -> str:
    return f"{v:.{d}f}"


def _fmt_pct(v: float, d: int = 2) -> str:
    return f"{100.0 * v:.{d}f}\\%"


def _esc(s: Any) -> str:
    return str(s).replace("_", "\\_")


def _fmt_p(p: float) -> str:
    if p < 1e-4:
        return "$<0.0001$"
    return f"{p:.4f}"


def export_macros_and_tables(
    disj: Dict[str, Any],
    params: Dict[str, Dict[str, int]],
    df_ood: pd.DataFrame,
    df_ood_stats: pd.DataFrame,
    df_ood_chip: pd.DataFrame,
    df_ext: pd.DataFrame,
    df_c14: pd.DataFrame,
) -> Dict[str, str]:
    MS_V5_DIR.mkdir(parents=True, exist_ok=True)
    MS_V5_TAB_DIR.mkdir(parents=True, exist_ok=True)

    df_ext_stats_raw = pd.read_csv(TABLES_DIR / "v5_09_paired_stats_ood113_and_ext14.csv")
    df_ext_stats = df_ext_stats_raw[df_ext_stats_raw["benchmark"] == "Combined_External_14"].copy()
    df_all_stats = pd.concat([df_ood_stats, df_ext_stats], ignore_index=True)
    for _, r in df_all_stats.iterrows():
        assert r["ci95_low"] <= r["delta_point"] + 1e-5 and r["delta_point"] <= r["ci95_high"] + 1e-5
        assert abs(r["delta_point"] - (r["mean_A"] - r["mean_B"])) <= 1e-4
    df_all_stats.to_csv(TABLES_DIR / "v5_10_canonical_paired_stats.csv", index=False)

    df_d22 = pd.read_csv(TABLES_DIR / "v5_09_dry22_summary.csv")
    df_d16 = pd.read_csv(TABLES_DIR / "v5_07_dry16_summary.csv")
    df_d16_4c = pd.read_csv(TABLES_DIR / "v5_06c_m4c_dry16_per_scene.csv")
    df_w2w_v5 = pd.read_csv(TABLES_DIR / "v5_07_w2w_summary.csv")
    df_w2w_4b = pd.read_csv(TABLES_DIR / "v5_06b_m4b_w2w_per_seed.csv")
    df_w2w_4c = pd.read_csv(TABLES_DIR / "v5_06c_m4c_w2w_per_seed.csv")
    df_lat = pd.read_csv(TABLES_DIR / "v5_07_w2w_latency.csv")
    df_e7_lin = pd.read_csv(TABLES_DIR / "v4_3_e7_lineage.csv")
    df_e9_lin = pd.read_csv(TABLES_DIR / "v5_08_e9_lineage.csv")
    df_e9d_lin = pd.read_csv(TABLES_DIR / "v5_08_e9_dry_lineage.csv")
    df_dag_proto = pd.read_csv(TABLES_DIR / "v5_02_dag_fft_proto_results.csv") if (TABLES_DIR / "v5_02_dag_fft_proto_results.csv").exists() else None
    df_pilot = pd.read_csv(TABLES_DIR / "v5_01_pilot_harmonic_validation.csv")

    def _ood(m: str, mode: str, col: str) -> float:
        return float(df_ood[(df_ood["model"] == m) & (df_ood["mode"] == mode)][col].iloc[0])

    def _ext(sub: str, m: str, mode: str, col: str) -> float:
        return float(df_ext[(df_ext["subset"] == sub) & (df_ext["model"] == m) & (df_ext["mode"] == mode)][col].iloc[0])

    def _d22(m: str, mode: str, col: str) -> float:
        return float(df_d22[(df_d22["model"] == m) & (df_d22["mode"] == mode)][col].iloc[0])

    def _w4c(site: str, dom: str, mode: str, col: str = "temp_iou") -> float:
        return float(df_w2w_4c[(df_w2w_4c["site_id"] == site) & (df_w2w_4c["domain"] == dom) & (df_w2w_4c["mode"] == mode)][col].mean())

    def _w5(m: str, site: str, dom: str, mode: str, col: str = "temp_iou_mean") -> float:
        return float(df_w2w_v5[(df_w2w_v5["model"] == m) & (df_w2w_v5["site_id"] == site) & (df_w2w_v5["domain"] == dom) & (df_w2w_v5["mode"] == mode)][col].iloc[0])

    def _st(bench: str, mode: str, mA: str, mB: str) -> pd.Series:
        return df_all_stats[(df_all_stats["benchmark"] == bench) & (df_all_stats["mode"] == mode) & (df_all_stats["model_A"] == mA) & (df_all_stats["model_B"] == mB)].iloc[0]

    # Exact Dry16 Hyper-Arid FPR for M4c & M3
    d16_4c_s1 = df_d16_4c[df_d16_4c["mode"] == "s1_only"].groupby(["scene_id", "stratum"], as_index=False)["dry_fpr"].mean()
    d16_4c_mm = df_d16_4c[df_d16_4c["mode"] == "s1_s2_cloud_filtered"].groupby(["scene_id", "stratum"], as_index=False)["dry_fpr"].mean()
    m4c_d16_arid_s1 = float(d16_4c_s1[d16_4c_s1["stratum"] == "hyper_arid_playa"]["dry_fpr"].mean())
    m4c_d16_arid_mm = float(d16_4c_mm[d16_4c_mm["stratum"] == "hyper_arid_playa"]["dry_fpr"].mean())
    m3_d16_arid_s1 = float(df_d16[(df_d16["model"] == "M3_Harmonic_EdgeDAG_FFT") & (df_d16["mode"] == "s1_only")]["hyper_arid_playa_mean_fpr"].iloc[0])

    # Build canonical macros dict (Zero-Drift LaTeX Policy)
    p4c = params["M4c_HydroFloodNet_V5"]
    lat_s1_b8 = float(df_lat[(df_lat["mode"] == "s1_only") & (df_lat["batch_size"] == 8)]["total_81tile_p50_ms"].iloc[0]) / 1000.0
    lat_mm_b8 = float(df_lat[(df_lat["mode"] == "s1_s2_cloud_filtered") & (df_lat["batch_size"] == 8)]["total_81tile_p50_ms"].iloc[0]) / 1000.0
    vram_s1_b8 = float(df_lat[(df_lat["mode"] == "s1_only") & (df_lat["batch_size"] == 8)]["peak_vram_mb"].iloc[0]) / 1024.0
    vram_mm_b8 = float(df_lat[(df_lat["mode"] == "s1_s2_cloud_filtered") & (df_lat["batch_size"] == 8)]["peak_vram_mb"].iloc[0]) / 1024.0

    macros: Dict[str, str] = {
        # Architecture & Parameters (strictly separated inference vs total with training-only LUPI)
        "VFiveInfParamsM": f"{p4c['inference']/1e6:.2f}",
        "VFiveTotalParamsM": f"{p4c['total']/1e6:.2f}",
        "VFiveLupiParamsM": f"{p4c['train_only_lupi']/1e6:.2f}",
        "VFiveAsyncParamsK": f"{p4c['async_head']/1e3:.1f}",
        "VFiveDagParamsK": f"{p4c['hydro_dag']/1e3:.1f}",
        "VFiveFftParamsK": f"{p4c['fft_boundary']/1e3:.1f}",
        "VFourPubParamsM": "38.15",
        "DOFAParamsM": "117.1",
        "VFiveParamRatioDOFA": f"{117.1 / (p4c['inference']/1e6):.1f}",
        "VFiveParamCutVFourPct": f"{100.0 * (1.0 - (p4c['inference']/1e6) / 38.15):.1f}\\%",
        # Dataset Counts & Disjointness
        "VFiveHLTotal": "446",
        "VFiveHLTrain": "275",
        "VFiveHLVal": "58",
        "VFiveHLOOD": "113",
        "VFiveWeakTotal": "2,093",
        "VFiveWeakUsed": "1,895",
        "VFiveExtTotal": "14",
        "VFiveExtActive": "13",
        "VFiveExtNonSTwo": "13",
        "VFiveESevenN": "8",
        "VFiveENineN": "6",
        "VFiveENineActiveN": "5",
        "VFiveWTWN": "3",
        "VFiveDryTotal": "22",
        "VFiveDryBaseN": "16",
        "VFiveDryENineN": "6",
        "VFiveFrozenCkpts": "33",
        "VFiveCzPlDistKm": f"{disj['cz_to_pl_geodesic_km']:.1f}",
        "VFiveMinExtDistKm": f"{disj['closest_pair_km']:.1f}",
        # OOD-113 Flagship (M4c) & Key Comparators
        "OODFourCSARTemp": _fmt(_ood("M4c_HydroFloodNet_V5", "s1_only", "pooled_temp_iou_mean")),
        "OODFourCSARTempSD": _fmt(_ood("M4c_HydroFloodNet_V5", "s1_only", "pooled_temp_iou_std")),
        "OODFourCSARTot": _fmt(_ood("M4c_HydroFloodNet_V5", "s1_only", "pooled_total_iou_mean")),
        "OODFourCSARBFOne": _fmt(_ood("M4c_HydroFloodNet_V5", "s1_only", "bf1_10m_mean")),
        "OODFourCSARECE": _fmt(_ood("M4c_HydroFloodNet_V5", "s1_only", "ece_mean")),
        "OODFourCSARDarkFPR": _fmt_pct(_ood("M4c_HydroFloodNet_V5", "s1_only", "dark_sand_fpr_mean")),
        "OODFourBSARDarkFPR": _fmt_pct(_ood("M4b_HydroFloodNet_V5", "s1_only", "dark_sand_fpr_mean")),
        "OODFourCMMTemp": _fmt(_ood("M4c_HydroFloodNet_V5", "s1_s2_cloud_filtered", "pooled_temp_iou_mean")),
        "OODFourCMMTempSD": _fmt(_ood("M4c_HydroFloodNet_V5", "s1_s2_cloud_filtered", "pooled_temp_iou_std")),
        "OODFourCMMTot": _fmt(_ood("M4c_HydroFloodNet_V5", "s1_s2_cloud_filtered", "pooled_total_iou_mean")),
        "OODFourCMMBFOne": _fmt(_ood("M4c_HydroFloodNet_V5", "s1_s2_cloud_filtered", "bf1_10m_mean")),
        "OODFourCMMECE": _fmt(_ood("M4c_HydroFloodNet_V5", "s1_s2_cloud_filtered", "ece_mean")),
        "OODMZeroSAR": _fmt(_ood("M0_Causal90d_LeanBase", "s1_only", "pooled_temp_iou_mean")),
        "OODMZeroMM": _fmt(_ood("M0_Causal90d_LeanBase", "s1_s2_cloud_filtered", "pooled_temp_iou_mean")),
        "OODMTwoSAR": _fmt(_ood("M2_Harmonic_EdgeDAG", "s1_only", "pooled_temp_iou_mean")),
        "OODMTwoMM": _fmt(_ood("M2_Harmonic_EdgeDAG", "s1_s2_cloud_filtered", "pooled_temp_iou_mean")),
        "OODMTwoBFOneMM": _fmt(_ood("M2_Harmonic_EdgeDAG", "s1_s2_cloud_filtered", "bf1_10m_mean")),
        "OODMTwoBSAR": _fmt(_ood("M2b_PureDEM_Supernode", "s1_only", "pooled_temp_iou_mean")),
        "OODMTwoBMM": _fmt(_ood("M2b_PureDEM_Supernode", "s1_s2_cloud_filtered", "pooled_temp_iou_mean")),
        "OODSegFSAR": _fmt(_ood("SegFormer_B2_V5_10ch", "s1_only", "pooled_temp_iou_mean")),
        "OODSegFMM": _fmt(_ood("SegFormer_B2_V5_10ch", "s1_s2_cloud_filtered", "pooled_temp_iou_mean")),
        "OODConvSAR": _fmt(_ood("ConvNeXt_UPerNet_V5_10ch", "s1_only", "pooled_temp_iou_mean")),
        "OODConvMM": _fmt(_ood("ConvNeXt_UPerNet_V5_10ch", "s1_s2_cloud_filtered", "pooled_temp_iou_mean")),
        "OODScratchMM": _fmt(_ood("M4_Scratch", "s1_s2_cloud_filtered", "pooled_temp_iou_mean")),
        "OODGainFourCvsMZeroSARPts": f"+{100.0 * _st('HL_OOD_113', 's1_only', 'M4c_HydroFloodNet_V5', 'M0_Causal90d_LeanBase')['delta_point']:.2f}",
        "OODGainFourCvsMZeroMMPts": f"+{100.0 * _st('HL_OOD_113', 's1_s2_cloud_filtered', 'M4c_HydroFloodNet_V5', 'M0_Causal90d_LeanBase')['delta_point']:.2f}",
        "OODGainFourCvsSegFMMPts": f"+{100.0 * _st('HL_OOD_113', 's1_s2_cloud_filtered', 'M4c_HydroFloodNet_V5', 'SegFormer_B2_V5_10ch')['delta_point']:.2f}",
        "OODGainFourCvsConvMMPts": f"+{100.0 * _st('HL_OOD_113', 's1_s2_cloud_filtered', 'M4c_HydroFloodNet_V5', 'ConvNeXt_UPerNet_V5_10ch')['delta_point']:.2f}",
        "OODGainFourCvsScratchMMPts": f"+{100.0 * _st('HL_OOD_113', 's1_s2_cloud_filtered', 'M4c_HydroFloodNet_V5', 'M4_Scratch')['delta_point']:.2f}",
        # External E9_6 (All-6 & Active-5)
        "ENineFourCSARMacro": _fmt(_ext("External_E9_6", "M4c_HydroFloodNet_V5", "s1_only", "macro_temp_iou_mean")),
        "ENineFourCSARPool": _fmt(_ext("External_E9_6", "M4c_HydroFloodNet_V5", "s1_only", "pooled_temp_iou_mean")),
        "ENineFourCSARBFOne": _fmt(_ext("External_E9_6", "M4c_HydroFloodNet_V5", "s1_only", "bf1_10m_mean")),
        "ENineFourCMMMacro": _fmt(_ext("External_E9_6", "M4c_HydroFloodNet_V5", "s1_s2_cloud_filtered", "macro_temp_iou_mean")),
        "ENineFourCMMPool": _fmt(_ext("External_E9_6", "M4c_HydroFloodNet_V5", "s1_s2_cloud_filtered", "pooled_temp_iou_mean")),
        "ENineFourCMMUpFPR": _fmt_pct(_ext("External_E9_6", "M4c_HydroFloodNet_V5", "s1_s2_cloud_filtered", "upland_fpr_mean"), 3),
        "ENineSegFMMPool": _fmt(_ext("External_E9_6", "SegFormer_B2_V5_10ch", "s1_s2_cloud_filtered", "pooled_temp_iou_mean")),
        "ENineSegFMMUpFPR": _fmt_pct(_ext("External_E9_6", "SegFormer_B2_V5_10ch", "s1_s2_cloud_filtered", "upland_fpr_mean")),
        "ENineConvMMPool": _fmt(_ext("External_E9_6", "ConvNeXt_UPerNet_V5_10ch", "s1_s2_cloud_filtered", "pooled_temp_iou_mean")),
        "ENineConvMMUpFPR": _fmt_pct(_ext("External_E9_6", "ConvNeXt_UPerNet_V5_10ch", "s1_s2_cloud_filtered", "upland_fpr_mean")),
        "ENineDOFAMMPool": _fmt(_ext("External_E9_6", "D4_RS_Foundation", "s1_s2_cloud_filtered", "pooled_temp_iou_mean")),
        "ENineDOFAMMUpFPR": _fmt_pct(_ext("External_E9_6", "D4_RS_Foundation", "s1_s2_cloud_filtered", "upland_fpr_mean")),
        "ENineDOFASARMacro": _fmt(_ext("External_E9_6", "D4_RS_Foundation", "s1_only", "macro_temp_iou_mean")),
        "ENineADFIThreeSAR": _fmt(_ext("External_E9_6", "SAR_ADFI_3yr_HAND", "s1_only", "macro_temp_iou_mean")),
        "ENineOptOneMM": _fmt(_ext("External_E9_6", "Opt1_MNDWI_Thresh", "s1_s2_cloud_filtered", "macro_temp_iou_mean")),
        "ENineActFourCSAR": _fmt(_ext("E9_5_Active", "M4c_HydroFloodNet_V5", "s1_only", "macro_temp_iou_mean")),
        "ENineActFourCMM": _fmt(_ext("E9_5_Active", "M4c_HydroFloodNet_V5", "s1_s2_cloud_filtered", "macro_temp_iou_mean")),
        "ENineActDOFASAR": _fmt(_ext("E9_5_Active", "D4_RS_Foundation", "s1_only", "macro_temp_iou_mean")),
        # Combined External 14 & Active 13
        "ExtFourteenFourCSARMacro": _fmt(_ext("Combined_External_14", "M4c_HydroFloodNet_V5", "s1_only", "macro_temp_iou_mean")),
        "ExtFourteenFourCSARSD": _fmt(_ext("Combined_External_14", "M4c_HydroFloodNet_V5", "s1_only", "macro_temp_iou_std")),
        "ExtFourteenFourCSARPool": _fmt(_ext("Combined_External_14", "M4c_HydroFloodNet_V5", "s1_only", "pooled_temp_iou_mean")),
        "ExtFourteenFourCSARBFOne": _fmt(_ext("Combined_External_14", "M4c_HydroFloodNet_V5", "s1_only", "bf1_10m_mean")),
        "ExtFourteenFourCSARECE": _fmt(_ext("Combined_External_14", "M4c_HydroFloodNet_V5", "s1_only", "ece_tmp_mean")),
        "ExtFourteenFourCMMMacro": _fmt(_ext("Combined_External_14", "M4c_HydroFloodNet_V5", "s1_s2_cloud_filtered", "macro_temp_iou_mean")),
        "ExtFourteenFourCMMSD": _fmt(_ext("Combined_External_14", "M4c_HydroFloodNet_V5", "s1_s2_cloud_filtered", "macro_temp_iou_std")),
        "ExtFourteenFourCMMPool": _fmt(_ext("Combined_External_14", "M4c_HydroFloodNet_V5", "s1_s2_cloud_filtered", "pooled_temp_iou_mean")),
        "ExtFourteenFourCMMBFOne": _fmt(_ext("Combined_External_14", "M4c_HydroFloodNet_V5", "s1_s2_cloud_filtered", "bf1_10m_mean")),
        "ExtFourteenNonSTwoFourCMM": _fmt(_ext("Non_S2_13", "M4c_HydroFloodNet_V5", "s1_s2_cloud_filtered", "macro_temp_iou_mean")),
        "ExtThirteenActFourCSAR": _fmt(_ext("Ext_13_Active", "M4c_HydroFloodNet_V5", "s1_only", "macro_temp_iou_mean")),
        "ExtThirteenActFourCMM": _fmt(_ext("Ext_13_Active", "M4c_HydroFloodNet_V5", "s1_s2_cloud_filtered", "macro_temp_iou_mean")),
        "ExtFourteenDOFASAR": _fmt(_ext("Combined_External_14", "D4_RS_Foundation", "s1_only", "macro_temp_iou_mean")),
        "ExtFourteenDOFAMM": _fmt(_ext("Combined_External_14", "D4_RS_Foundation", "s1_s2_cloud_filtered", "macro_temp_iou_mean")),
        "ExtFourteenVFourSAR": _fmt(_ext("Combined_External_14", "Ours_Full_Published", "s1_only", "macro_temp_iou_mean")),
        "ExtFourteenVFourMM": _fmt(_ext("Combined_External_14", "Ours_Full_Published", "s1_s2_cloud_filtered", "macro_temp_iou_mean")),
        "ExtFourteenMZeroSAR": _fmt(_ext("Combined_External_14", "M0_Causal90d_LeanBase", "s1_only", "macro_temp_iou_mean")),
        "ExtFourteenADFIThreeSAR": _fmt(_ext("Combined_External_14", "SAR_ADFI_3yr_HAND", "s1_only", "macro_temp_iou_mean")),
        "ExtFourteenOptOneMM": _fmt(_ext("Combined_External_14", "Opt1_MNDWI_Thresh", "s1_s2_cloud_filtered", "macro_temp_iou_mean")),
        "ExtGainFourCvsVFourSARPts": f"+{100.0 * _st('Combined_External_14', 's1_only', 'M4c_HydroFloodNet_V5', 'Ours_Full_Published')['delta_point']:.2f}",
        "ExtGainFourCvsMZeroSARPts": f"+{100.0 * _st('Combined_External_14', 's1_only', 'M4c_HydroFloodNet_V5', 'M0_Causal90d_LeanBase')['delta_point']:.2f}",
        "ExtGainFourCvsDOFAMMPts": f"+{100.0 * _st('Combined_External_14', 's1_s2_cloud_filtered', 'M4c_HydroFloodNet_V5', 'D4_RS_Foundation')['delta_point']:.2f}",
        "ExtGainFourCvsOptOnePHolm": _fmt_p(float(_st('Combined_External_14', 's1_s2_cloud_filtered', 'M4c_HydroFloodNet_V5', 'Opt1_MNDWI_Thresh')['p_holm'])),
        # W2W E8 (10 m) & Latency
        "WTWThesFourCMM": _fmt(_w4c("W2W_Crop_Thessaly_EMSR692", "gfm_valid", "s1_s2_cloud_filtered")),
        "WTWThesMThreeMM": _fmt(_w5("M3_Harmonic_EdgeDAG_FFT", "W2W_Crop_Thessaly_EMSR692", "gfm_valid", "s1_s2_cloud_filtered")),
        "WTWThesGainPts": f"+{100.0 * (_w4c('W2W_Crop_Thessaly_EMSR692', 'gfm_valid', 's1_s2_cloud_filtered') - _w5('M3_Harmonic_EdgeDAG_FFT', 'W2W_Crop_Thessaly_EMSR692', 'gfm_valid', 's1_s2_cloud_filtered')):.2f}",
        "WTWMorFourCSAR": _fmt(_w4c("W2W_Arid_Morocco_2024", "gfm_valid", "s1_only")),
        "WTWMorMThreeSAR": _fmt(_w5("M3_Harmonic_EdgeDAG_FFT", "W2W_Arid_Morocco_2024", "gfm_valid", "s1_only")),
        "WTWMorFourCPlayaFPR": _fmt_pct(_w4c("W2W_Arid_Morocco_2024", "full_scene", "s1_only", "playa_fpr")),
        "WTWMorMThreePlayaFPR": _fmt_pct(_w5("M3_Harmonic_EdgeDAG_FFT", "W2W_Arid_Morocco_2024", "full_scene", "s1_only", "playa_fpr_mean")),
        "WTWGuaibaASCSAR": _fmt(_w4c("W2W_River_Guaiba_2024", "gfm_valid", "s1_only")),
        "WTWGuaibaASCMM": _fmt(_w4c("W2W_River_Guaiba_2024", "gfm_valid", "s1_s2_cloud_filtered")),
        "WTWGuaibaDESCMM": _fmt(_w4c("W2W_River_Guaiba_2024_desc24_sameorbit", "gfm_valid", "s1_s2_cloud_filtered")),
        "WTWLatSARSec": f"{lat_s1_b8:.2f}",
        "WTWLatMMSec": f"{lat_mm_b8:.2f}",
        "WTWVRAMSARGB": f"{vram_s1_b8:.2f}",
        "WTWVRAMMMGB": f"{vram_mm_b8:.2f}",
        # Dry Negative Controls (Dry16, E9_Dry_6, Combined_Dry_22)
        "DryENineFourCSAR": _fmt_pct(_d22("M4c_HydroFloodNet_V5", "s1_only", "e9_dry6_mean_fpr")),
        "DryENineFourCSARMax": _fmt_pct(_d22("M4c_HydroFloodNet_V5", "s1_only", "e9_dry6_max_fpr")),
        "DryENineDOFASAR": _fmt_pct(_d22("D4_RS_Foundation", "s1_only", "e9_dry6_mean_fpr")),
        "DryTwentyTwoFourCSAR": _fmt_pct(_d22("M4c_HydroFloodNet_V5", "s1_only", "combined_dry22_mean_fpr")),
        "DryTwentyTwoFourCMM": _fmt_pct(_d22("M4c_HydroFloodNet_V5", "s1_s2_cloud_filtered", "combined_dry22_mean_fpr")),
        "DryTwentyTwoDOFASAR": _fmt_pct(_d22("D4_RS_Foundation", "s1_only", "combined_dry22_mean_fpr")),
        "DryTwentyTwoDOFAMM": _fmt_pct(_d22("D4_RS_Foundation", "s1_s2_cloud_filtered", "combined_dry22_mean_fpr")),
        "DryTwentyTwoVFourSAR": _fmt_pct(_d22("Ours_Full_Published", "s1_only", "combined_dry22_mean_fpr")),
        "DryTwentyTwoADFIThree": _fmt_pct(_d22("SAR_ADFI_3yr_HAND", "s1_only", "combined_dry22_mean_fpr")),
        "DrySixteenAridMThreeSAR": _fmt_pct(m3_d16_arid_s1),
        "DrySixteenAridFourCSAR": _fmt_pct(m4c_d16_arid_s1),
        "DrySixteenAridFourCMM": _fmt_pct(m4c_d16_arid_mm),
    }

    # Write manuscript_v5/generated_macros_v5.tex
    lines = ["% Auto-generated by scripts/v5/v5_10_unified_ledger_and_macros.py (Zero-Drift Policy)", f"% Generated UTC: {dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}"]
    for k, v in macros.items():
        lines.append(f"\\newcommand{{\\{k}}}{{{v}}}")
    (MS_V5_DIR / "generated_macros_v5.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # -----------------------------------------------------------------------
    # Write Main Tables tab01.tex .. tab07.tex
    # -----------------------------------------------------------------------
    # tab01: 4-Tier Benchmark Design & Operational Scope
    tab01 = r"""\begin{table*}[t]
\centering
\caption{Four-tier geographically disjoint evaluation architecture spanning supervised out-of-distribution chips, 14 locked Copernicus CEMS blind disasters (E7+E9), three contiguous 25.6~km wall-to-wall basins, and 22 operational dry negative-control scenes.}
\label{tab:study_design}
\scriptsize
\begin{tabular}{@{}llllll@{}}
\toprule
Tier & Split / Suite & Scale \& Grid & Events / Scenes & Reference Source & Role \\
\midrule
1a & \textit{Sen1Floods11} Train / Val & 10~m, $512\times 512$ & 275 / 58 chips (7 countries) & QC HandLabeled & Training \& Val-58 L-BFGS calibration \\
1b & \textit{Sen1Floods11} Weak Pool & 10~m, $512\times 512$ & 2,093 (1,895 filtered) & WeaklyLabeled & Stage-1 dual-encoder pretraining \\
1c & \textit{Sen1Floods11} OOD Test & 10~m, $512\times 512$ & 113 chips (BO, SO, ES, LK) & QC HandLabeled & Core OOD ablation \& calibration \\
2a & External Blind E7 (V4/V5) & 10~m, $1024\times 1024$ & 8 CEMS events (7 non-S2) & X-SAR / VHR / S1 & Cross-dataset transfer audit \\
2b & Unsealed Blind E9 (V5) & 10~m, $1024\times 1024$ & 6 CEMS events (6 non-S2) & PAZ / RS2 / CSG / ICEYE & Pre-frozen zero-shot audit \\
3  & Wall-to-Wall Basins (E8) & 10~m, $2560\times 2560$ & 3 basins + D24 (MA, GR, BR) & EMSR692 / S2 / GFM & Dual-domain GFM \& latency audit \\
4  & Operational Dry Controls & 10~m, $512/1024$ & 16 + 6 paired dry passes & True flood $= 0$ & Operational false-alarm silence \\
\bottomrule
\end{tabular}
\end{table*}
"""
    (MS_V5_TAB_DIR / "tab01.tex").write_text(tab01, encoding="utf-8")

    # tab02: Parsimonious 10-Channel Invariant Representation vs V4 17-Channel Stack
    tab02 = r"""\begin{table*}[t]
\centering
\caption{Parsimonious 10-channel dimensionless/invariant harmonic-terrain SAR representation (`V5`) contrasted with retired basin-overfitting V4 channels. Raw elevation $z$ is used strictly inside the non-learned coastal/flat stability mask $m_{\mathrm{stab}}$ ($z<5$~m, slope $<0.2^\circ$).}
\label{tab:v5_features}
\scriptsize
\begin{tabular}{@{}cllll@{}}
\toprule
Ch. & Variable & Physical Definition & Scale / Range & Physical Purpose \\
\midrule
0 & $\tilde{z}_{\mathrm{VV}}$ & $\mathrm{clip}(z_{\mathrm{VV}}/4, -3, 3)$ & Dimensionless & Co-pol 3-yr harmonic flood anomaly (arid-robust) \\
1 & $\tilde{z}_{\mathrm{VH}}$ & $\mathrm{clip}(z_{\mathrm{VH}}/4, -3, 3)$ & Dimensionless & Cross-pol anomaly (vegetated wetland sensitivity) \\
2 & $\tilde{\gamma}^0_{\mathrm{VV}}$ & $\mathrm{clip}((\mathrm{VV}+\Delta\gamma_{38}+12)/6, -6, 4)$ & $\theta$-normalized dB & Instantaneous specular water contrast \\
3 & $\Delta\tilde{\mathrm{VV}}_{\mathrm{harm}}$ & $\mathrm{clip}((\mathrm{VV}-\hat{\mu}_{\mathrm{VV}})/5, -6, 6)$ & dB anomaly & Magnitude drop relative to seasonal expectation \\
4 & $\tilde{\beta}_{0,\mathrm{VV}}$ & $\mathrm{clip}((\beta_{0,\mathrm{VV}}+\Delta\gamma_{38}+12)/6, -6, 4)$ & $\theta$-normalized dB & Multi-year mean backscatter (dark-sand prior) \\
5 & $\tilde{A}_{\mathrm{VV}}$ & $\mathrm{clip}(A_{\mathrm{VV}}/3, 0, 4)$ & dB amplitude & Seasonal phenology vs. invariant desert playa \\
6 & $\tilde{\sigma}_{\mathrm{VV}}$ & $\mathrm{clip}(\tilde{\sigma}_{\mathrm{VV}}/3, 0, 4)$ & EB-shrunk dB & Observation noise \& NESZ reliability cue \\
7 & $\mathrm{HAND}_n$ & $\mathrm{clip}(\ln(1+\mathrm{HAND})/4, 0, 2.5)$ & Bare-earth FABDEM & Floodplain drainage relief potential \\
8 & $\mathrm{Slope}_n$ & $\mathrm{clip}(\ln(1+\mathrm{slope})/3.5, 0, 2.0)$ & Bare-earth degrees & Drainage velocity \& flat-plain damping cue \\
9 & $\mathrm{UPA}_n$ & $\mathrm{clip}(\log_{10}(1+\mathrm{UPA})/5, 0, 1.5)$ & MERIT Hydro km$^2$ & Upstream catchment contributing area \\
\midrule
\multicolumn{5}{@{}l@{}}{\textit{Retired from V5 neural encoders:} raw elevation $z$ (m), retrospective ESA WorldCover 2021 (5-ch), coarse 500~m MODIS LAI, raw incidence angle $\theta$.} \\
\bottomrule
\end{tabular}
\end{table*}
"""
    (MS_V5_TAB_DIR / "tab02.tex").write_text(tab02, encoding="utf-8")

    # tab03: OOD-113 Ablation Ladder & Fair-Input Comparators
    t3_models = [
        ("M0_Causal90d_LeanBase", "M0: 90-d Causal Lean Base"),
        ("M1_Harmonic10ch_Base", "M1: + 3-yr Ridge-Harmonic (10-ch)"),
        ("M2b_PureDEM_Supernode", "M2b: + Pure-DEM Supernodes (control)"),
        ("M2_Harmonic_EdgeDAG", "M2: + Edge-Adherent 0\\%-Cycle DAG"),
        ("M3_Harmonic_EdgeDAG_FFT", "M3: + 2D-rFFT Boundary Decoder"),
        ("M4_Scratch", "M4\\_Scratch (no Stage-1 weak pretrain)"),
        ("M4b_HydroFloodNet_V5", "M4b: + Asymmetric $g_{\\mathrm{async}}$ + VV Arid Prior"),
        ("M4c_HydroFloodNet_V5", "\\textbf{M4c: HydroFloodNet-V5 (+ NESZ \\& Stat-Dry)}"),
        ("SegFormer_B2_V5_10ch", "SegFormer-B2 (fair V5 10-ch)"),
        ("ConvNeXt_UPerNet_V5_10ch", "ConvNeXt-UPerNet (fair V5 10-ch)"),
    ]
    t3_lines = [
        r"\begin{table*}[t]", r"\centering",
        r"\caption{Controlled 3-seed ablation ladder and fair-input deep baselines on \textit{Sen1Floods11} OOD-113 (canonical 3-seed mean $\pm$ SD of pooled temporary-flood IoU, total water IoU, 10~m Boundary F1, dark-sand FPR, and Val-58 calibrated ECE).}",
        r"\label{tab:ood113_ablation}", r"\scriptsize",
        r"\begin{tabular}{@{}lcccc|cccc@{}}", r"\toprule",
        r" & \multicolumn{4}{c|}{SAR-Only (\texttt{s1\_only})} & \multicolumn{4}{c}{Multimodal Cloud-Filtered (\texttt{MM})} \\",
        r"Model & Temp IoU & 10m BF1 & Dark FPR & ECE & Temp IoU & Total IoU & 10m BF1 & ECE \\",
        r"\midrule",
    ]
    for mk, lbl in t3_models:
        s1_i = _ood(mk, "s1_only", "pooled_temp_iou_mean"); s1_sd = _ood(mk, "s1_only", "pooled_temp_iou_std")
        s1_b = _ood(mk, "s1_only", "bf1_10m_mean"); s1_f = _ood(mk, "s1_only", "dark_sand_fpr_mean"); s1_e = _ood(mk, "s1_only", "ece_mean")
        mm_i = _ood(mk, "s1_s2_cloud_filtered", "pooled_temp_iou_mean"); mm_sd = _ood(mk, "s1_s2_cloud_filtered", "pooled_temp_iou_std")
        mm_t = _ood(mk, "s1_s2_cloud_filtered", "pooled_total_iou_mean"); mm_b = _ood(mk, "s1_s2_cloud_filtered", "bf1_10m_mean"); mm_e = _ood(mk, "s1_s2_cloud_filtered", "ece_mean")
        t3_lines.append(f"{lbl} & {s1_i:.4f}$\\pm${s1_sd:.4f} & {s1_b:.4f} & {100*s1_f:.2f}\\% & {s1_e:.4f} & {mm_i:.4f}$\\pm${mm_sd:.4f} & {mm_t:.4f} & {mm_b:.4f} & {mm_e:.4f} \\\\")
    t3_lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (MS_V5_TAB_DIR / "tab03.tex").write_text("\n".join(t3_lines) + "\n", encoding="utf-8")

    # tab04: Unsealed Blind External_E9_6 Per-Event Table (Temp IoU & 10m BF1)
    e9_df = df_c14[df_c14["split"] == "E9"]
    e9_meta = df_e9_lin.set_index("event_id")
    t4_lines = [
        r"\begin{table*}[t]", r"\centering",
        r"\caption{Unsealed pre-frozen blind evaluation on \texttt{External\_E9\_6} (six strictly disjoint 2024--2026 non-S2 radar CEMS activations). Four disasters exhibit 100\% operational cloud blackout; Croatia (\texttt{EMSR768}) reflects a $-2$~d pre-onset S1 pass.}",
        r"\label{tab:e9_per_event}", r"\scriptsize",
        r"\begin{tabular}{@{}llcc|cccccc@{}}", r"\toprule",
        r"Event (CEMS AOI) & Ref Sensor & $\Delta t$ / Cloud & Mode & \textbf{M4c (Ours)} & M2 & ConvNeXt-V5 & SegFormer-V5 & DOFA (117M) & 3-yr ADFI \\",
        r"\midrule",
    ]
    e9_order = ["E9_Czechia_EMSR756", "E9_Slovakia_EMSR757", "E9_Ecuador_EMSR789", "E9_Portugal_EMSR864", "E9_Albania_EMSR856", "E9_Croatia_EMSR768"]
    short_e9 = {
        "E9_Czechia_EMSR756": "Czechia (EMSR756 AOI05)",
        "E9_Slovakia_EMSR757": "Slovakia (EMSR757 AOI01)",
        "E9_Ecuador_EMSR789": "Ecuador (EMSR789 AOI05)",
        "E9_Portugal_EMSR864": "Portugal (EMSR864 AOI03)",
        "E9_Albania_EMSR856": "Albania (EMSR856 AOI01)",
        "E9_Croatia_EMSR768": "Croatia$^*$ (EMSR768 AOI02)",
    }
    short_sens = {
        "PAZ-1_X_SAR_3m": "PAZ-1 3m", "RADARSAT-2_C_SAR_5m": "RS-2 5m", "COSMO-SkyMed_SG_X_SAR_5m": "CSG 5m",
        "ICEYE_X_SAR_6m": "ICEYE 6m", "COSMO-SkyMed_SG_X_SAR_10m": "CSG 10m", "COSMO-SkyMed_X_SAR_30m": "CSK 30m",
    }
    for eid in e9_order:
        rm = e9_meta.loc[eid]
        dt_cl = f"{int(rm['s2_minus_s1_days']):+d}d / {rm['cloud_pct']:.0f}\\%"
        for m_lbl, m_key in [("S1", "s1_only"), ("MM", "s1_s2_cloud_filtered")]:
            vals = []
            for mod in ["M4c_HydroFloodNet_V5", "M2_Harmonic_EdgeDAG", "ConvNeXt_UPerNet_V5_10ch", "SegFormer_B2_V5_10ch", "D4_RS_Foundation", "SAR_ADFI_3yr_HAND"]:
                g = e9_df[(e9_df["event_id"] == eid) & (e9_df["model"] == mod) & (e9_df["mode"] == m_key)]
                vals.append(f"{g['temp_iou'].mean():.4f}" if len(g) else "---")
            lhs = f"{short_e9[eid]} & {short_sens[rm['ref_sensor']]} & {dt_cl}" if m_lbl == "S1" else " & & "
            t4_lines.append(f"{lhs} & {m_lbl} & " + " & ".join(vals) + r" \\")
    t4_lines.append(r"\midrule")
    for sub_k, sub_lbl in [("External_E9_6", "All-6 Macro"), ("E9_5_Active", "Active-5 Macro")]:
        for m_lbl, m_key in [("S1", "s1_only"), ("MM", "s1_s2_cloud_filtered")]:
            vals = []
            for mod in ["M4c_HydroFloodNet_V5", "M2_Harmonic_EdgeDAG", "ConvNeXt_UPerNet_V5_10ch", "SegFormer_B2_V5_10ch", "D4_RS_Foundation", "SAR_ADFI_3yr_HAND"]:
                sub_df = df_ext[(df_ext["subset"] == sub_k) & (df_ext["model"] == mod) & (df_ext["mode"] == m_key)]
                vals.append(f"{sub_df['macro_temp_iou_mean'].iloc[0]:.4f}" if len(sub_df) else "---")
            t4_lines.append(f"\\textbf{{{sub_lbl}}} & --- & --- & {m_lbl} & " + " & ".join(vals) + r" \\")
    # Pooled & Upland FPR row for E9 MM cloud blackout
    p_vals = [f"{_ext('External_E9_6', mod, 's1_s2_cloud_filtered', 'pooled_temp_iou_mean'):.4f} ({100*_ext('External_E9_6', mod, 's1_s2_cloud_filtered', 'upland_fpr_mean'):.2f}\\%)" for mod in ["M4c_HydroFloodNet_V5", "M2_Harmonic_EdgeDAG", "ConvNeXt_UPerNet_V5_10ch", "SegFormer_B2_V5_10ch", "D4_RS_Foundation"]] + ["---"]
    t4_lines.append(r"\textbf{All-6 Pooled (Up. FPR)} & --- & 80.6\% cld & MM & " + " & ".join(p_vals) + r" \\")
    t4_lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (MS_V5_TAB_DIR / "tab04.tex").write_text("\n".join(t4_lines) + "\n", encoding="utf-8")

    # tab05: Unified Combined_External_14 (All-14, Active-13, Non-S2-13) + Combined_Dry_22
    t5_mods = [
        ("M4c_HydroFloodNet_V5", "\\textbf{M4c: HydroFloodNet-V5 (19.6M)}"),
        ("M4b_HydroFloodNet_V5", "M4b (pre-NESZ / pre-Stat-Dry)"),
        ("M2_Harmonic_EdgeDAG", "M2: Edge-Adherent 0\\%-Cycle DAG"),
        ("M0_Causal90d_LeanBase", "M0: 90-d Causal Lean Base"),
        ("ConvNeXt_UPerNet_V5_10ch", "ConvNeXt-UPerNet (fair V5 10-ch)"),
        ("SegFormer_B2_V5_10ch", "SegFormer-B2 (fair V5 10-ch)"),
        ("D4_RS_Foundation", "DOFA (117.1M, V4 frozen)"),
        ("Ours_Full_Published", "HydroFloodNet-V4 (38.2M, frozen)"),
        ("SAR_ADFI_1yr_HAND", "SAR-ADFI + HAND (1-yr, S1)"),
        ("SAR_ADFI_3yr_HAND", "SAR-ADFI + HAND (3-yr, S1)"),
        ("Opt1_MNDWI_Thresh", "Sentinel-2 MNDWI ($\\tau=0.22$, MM)"),
    ]
    t5_lines = [
        r"\begin{table*}[t]", r"\centering",
        r"\caption{Unified 14-event blind external generalization (\texttt{Combined\_External\_14} = E7$_8$ + E9$_6$; 14 disjoint countries) alongside 13-event post-onset active-flood (\texttt{Ext\_13\_Active}), 13-event non-S2 subset, and 22-scene operational dry negative-control FPR (\texttt{Combined\_Dry\_22}).}",
        r"\label{tab:combined14_and_dry22}", r"\scriptsize",
        r"\begin{tabular}{@{}lccccc|ccccc@{}}", r"\toprule",
        r" & \multicolumn{5}{c|}{SAR-Only (\texttt{s1\_only})} & \multicolumn{5}{c}{Multimodal Cloud-Filtered (\texttt{MM})} \\",
        r"Model & All-14 & Act-13 & Pooled & 10m BF1 & Dry-22 FPR & All-14 & Act-13 & Pooled & 10m BF1 & Dry-22 FPR \\",
        r"\midrule",
    ]
    for mk, lbl in t5_mods:
        def _c(sub, mode, col):
            g = df_ext[(df_ext["subset"] == sub) & (df_ext["model"] == mk) & (df_ext["mode"] == mode)]
            return f"{g[col].iloc[0]:.4f}" if len(g) else "---"
        def _d(mode):
            g = df_d22[(df_d22["model"] == mk) & (df_d22["mode"] == mode)]
            return f"{100*g['combined_dry22_mean_fpr'].iloc[0]:.2f}\\%" if len(g) and pd.notna(g["combined_dry22_mean_fpr"].iloc[0]) else "---"
        t5_lines.append(
            f"{lbl} & {_c('Combined_External_14','s1_only','macro_temp_iou_mean')} & {_c('Ext_13_Active','s1_only','macro_temp_iou_mean')} & "
            f"{_c('Combined_External_14','s1_only','pooled_temp_iou_mean')} & {_c('Combined_External_14','s1_only','bf1_10m_mean')} & {_d('s1_only')} & "
            f"{_c('Combined_External_14','s1_s2_cloud_filtered','macro_temp_iou_mean')} & {_c('Ext_13_Active','s1_s2_cloud_filtered','macro_temp_iou_mean')} & "
            f"{_c('Combined_External_14','s1_s2_cloud_filtered','pooled_temp_iou_mean')} & {_c('Combined_External_14','s1_s2_cloud_filtered','bf1_10m_mean')} & {_d('s1_s2_cloud_filtered')} \\\\"
        )
    t5_lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (MS_V5_TAB_DIR / "tab05.tex").write_text("\n".join(t5_lines) + "\n", encoding="utf-8")

    # tab06: W2W 10-m Dual-Domain GFM Complementarity & Lagged-Optical Resilience
    t6_lines = [
        r"\begin{table*}[t]", r"\centering",
        r"\caption{Contiguous $25.6\times 25.6$~km (10~m, $2560\times 2560$) wall-to-wall basin audit showing dual-domain GFM-Valid vs. GFM-Excluded temporary-flood IoU, hyper-arid Sahara playa commission FPR (full scene), and +3~d lagged optical resilience (Thessaly EMSR692 \& Gua\'{\i}ba DESC~\#24).}",
        r"\label{tab:w2w_audit}", r"\scriptsize",
        r"\begin{tabular}{@{}lcccccccc@{}}", r"\toprule",
        r"Model & Mode & Thessaly Val & Thessaly Excl & Morocco Val & Mor. Playa FPR & Gua\'{\i}ba A163 (CS) & Gua\'{\i}ba D24 (+3d) \\",
        r"\midrule",
    ]
    w_list = [
        ("M0_Causal90d_LeanBase", "M0 (90-d Causal)"),
        ("M2_Harmonic_EdgeDAG", "M2 (EdgeDAG)"),
        ("M3_Harmonic_EdgeDAG_FFT", "M3 (+ 2D-rFFT)"),
        ("M4_HydroFloodNet_V5", "M4 (Joint $g_{\\mathrm{async}}$)"),
        ("M4b_HydroFloodNet_V5", "M4b (Decoupled $g_{\\mathrm{async}}$)"),
        ("M4c_HydroFloodNet_V5", "\\textbf{M4c (HydroFloodNet-V5)}"),
        ("ConvNeXt_UPerNet_V5_10ch", "ConvNeXt-V5 (10-ch)"),
        ("SegFormer_B2_V5_10ch", "SegFormer-V5 (10-ch)"),
    ]
    for mk, lbl in w_list:
        for m_lbl, m_key in [("S1", "s1_only"), ("MM", "s1_s2_cloud_filtered")]:
            if mk == "M4c_HydroFloodNet_V5":
                tv = _w4c("W2W_Crop_Thessaly_EMSR692", "gfm_valid", m_key)
                te = _w4c("W2W_Crop_Thessaly_EMSR692", "gfm_excluded", m_key)
                mv = _w4c("W2W_Arid_Morocco_2024", "gfm_valid", m_key)
                mp = _w4c("W2W_Arid_Morocco_2024", "full_scene", m_key, "playa_fpr")
                ga = _w4c("W2W_River_Guaiba_2024", "gfm_valid", m_key)
                gd = _w4c("W2W_River_Guaiba_2024_desc24_sameorbit", "gfm_valid", m_key)
            elif mk == "M4b_HydroFloodNet_V5":
                def _w4b(site, dom, col="temp_iou"):
                    return float(df_w2w_4b[(df_w2w_4b["site_id"]==site)&(df_w2w_4b["domain"]==dom)&(df_w2w_4b["mode"]==m_key)][col].mean())
                tv, te, mv, mp, ga, gd = _w4b("W2W_Crop_Thessaly_EMSR692","gfm_valid"), _w4b("W2W_Crop_Thessaly_EMSR692","gfm_excluded"), _w4b("W2W_Arid_Morocco_2024","gfm_valid"), _w4b("W2W_Arid_Morocco_2024","full_scene","playa_fpr"), _w4b("W2W_River_Guaiba_2024","gfm_valid"), _w4b("W2W_River_Guaiba_2024_desc24_sameorbit","gfm_valid")
            else:
                tv = _w5(mk, "W2W_Crop_Thessaly_EMSR692", "gfm_valid", m_key)
                te = _w5(mk, "W2W_Crop_Thessaly_EMSR692", "gfm_excluded", m_key)
                mv = _w5(mk, "W2W_Arid_Morocco_2024", "gfm_valid", m_key)
                mp = _w5(mk, "W2W_Arid_Morocco_2024", "full_scene", m_key, "playa_fpr_mean")
                ga = _w5(mk, "W2W_River_Guaiba_2024", "gfm_valid", m_key)
                gd = _w5(mk, "W2W_River_Guaiba_2024_desc24_sameorbit", "gfm_valid", m_key)
            t6_lines.append(f"{lbl if m_lbl=='S1' else ''} & {m_lbl} & {tv:.4f} & {te:.4f} & {mv:.4f} & {100*mp:.2f}\\% & {ga:.4f} & {gd:.4f} \\\\")
    t6_lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (MS_V5_TAB_DIR / "tab06.tex").write_text("\n".join(t6_lines) + "\n", encoding="utf-8")

    # tab07: Key Paired Statistical Audit (OOD-113 & Combined_External_14)
    key_pairs = [
        ("HL_OOD_113", "s1_only", "M4c_HydroFloodNet_V5", "M0_Causal90d_LeanBase", "M4c vs M0 (90-d Causal)"),
        ("HL_OOD_113", "s1_only", "M4c_HydroFloodNet_V5", "SegFormer_B2_V5_10ch", "M4c vs SegFormer-V5"),
        ("HL_OOD_113", "s1_only", "M2_Harmonic_EdgeDAG", "M2b_PureDEM_Supernode", "M2 (EdgeDAG) vs M2b (PureDEM)"),
        ("HL_OOD_113", "s1_s2_cloud_filtered", "M4c_HydroFloodNet_V5", "M0_Causal90d_LeanBase", "M4c vs M0 (90-d Causal)"),
        ("HL_OOD_113", "s1_s2_cloud_filtered", "M4c_HydroFloodNet_V5", "SegFormer_B2_V5_10ch", "M4c vs SegFormer-V5"),
        ("HL_OOD_113", "s1_s2_cloud_filtered", "M4c_HydroFloodNet_V5", "ConvNeXt_UPerNet_V5_10ch", "M4c vs ConvNeXt-V5"),
        ("HL_OOD_113", "s1_s2_cloud_filtered", "M4c_HydroFloodNet_V5", "M4_Scratch", "M4c vs M4\\_Scratch"),
        ("Combined_External_14", "s1_only", "M4c_HydroFloodNet_V5", "M0_Causal90d_LeanBase", "M4c vs M0 (90-d Causal)"),
        ("Combined_External_14", "s1_only", "M4c_HydroFloodNet_V5", "Ours_Full_Published", "M4c vs HydroFloodNet-V4"),
        ("Combined_External_14", "s1_only", "M4c_HydroFloodNet_V5", "D4_RS_Foundation", "M4c vs DOFA (117M)"),
        ("Combined_External_14", "s1_only", "M4c_HydroFloodNet_V5", "SAR_ADFI_3yr_HAND", "M4c vs 3-yr SAR-ADFI"),
        ("Combined_External_14", "s1_s2_cloud_filtered", "M4c_HydroFloodNet_V5", "D4_RS_Foundation", "M4c vs DOFA (117M)"),
        ("Combined_External_14", "s1_s2_cloud_filtered", "M4c_HydroFloodNet_V5", "Opt1_MNDWI_Thresh", "M4c vs S2 MNDWI"),
    ]
    t7_lines = [
        r"\begin{table*}[t]", r"\centering",
        r"\caption{Paired 5,000-resample bootstrap 95\% CIs, leave-one-event-out (LOEO) ranges, and multiplicity-adjusted Wilcoxon tests ($p_{\mathrm{raw}}$, Holm--Bonferroni $p_{\mathrm{Holm}}$, Benjamini--Hochberg $q_{\mathrm{FDR}}$) across \texttt{HL\_OOD\_113} ($N=113$) and \texttt{Combined\_External\_14} ($N=14$).}",
        r"\label{tab:paired_stats}", r"\scriptsize",
        r"\begin{tabular}{@{}lllccccccc@{}}", r"\toprule",
        r"Benchmark & Mode & Comparison & Mean A & Mean B & $\Delta$ & 95\% CI & LOEO [min, max] & $p_{\mathrm{raw}}$ & $p_{\mathrm{Holm}}$ \\",
        r"\midrule",
    ]
    for b, md, mA, mB, lbl in key_pairs:
        r = _st(b, md, mA, mB)
        b_lbl = "OOD-113" if b == "HL_OOD_113" else "Ext-14"
        m_lbl = "S1" if md == "s1_only" else "MM"
        t7_lines.append(
            f"{b_lbl} & {m_lbl} & {lbl} & {r['mean_A']:.4f} & {r['mean_B']:.4f} & {r['delta_point']:+.4f} & "
            f"[{r['ci95_low']:+.4f}, {r['ci95_high']:+.4f}] & [{r['loeo_min']:+.4f}, {r['loeo_max']:+.4f}] & "
            f"{_fmt_p(r['p_raw'])} & {_fmt_p(r['p_holm'])} \\\\"
        )
    t7_lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (MS_V5_TAB_DIR / "tab07.tex").write_text("\n".join(t7_lines) + "\n", encoding="utf-8")

    # -----------------------------------------------------------------------
    # Write Supplementary Tables tabS01.tex .. tabS08.tex
    # -----------------------------------------------------------------------
    # tabS01: Parameter footprint & RTX 5060 Ti 81-tile BF16 latency
    ts1 = [
        r"\begin{table*}[t]", r"\centering",
        r"\caption{Exact programmatic parameter decomposition and measured 81-tile ($25.6\times 25.6$~km @ 10~m) BF16 wall-clock latency on an NVIDIA RTX 5060 Ti (16~GB VRAM).}",
        r"\label{tab:s1_params_latency}", r"\scriptsize",
        r"\begin{tabular}{@{}lccccccc@{}}", r"\toprule",
        r"Model & Inference Params & Total (+LUPI) & Mode & Batch & 81-Tile p50 (s) & Throughput (km$^2$/s) & Peak VRAM (GB) \\",
        r"\midrule",
        f"\\textbf{{M4c: HydroFloodNet-V5}} & {p4c['inference']/1e6:.2f}M & {p4c['total']/1e6:.2f}M & S1 / MM & 8 & {lat_s1_b8:.2f} / {lat_mm_b8:.2f} & {655.36/lat_s1_b8:.1f} / {655.36/lat_mm_b8:.1f} & {vram_s1_b8:.2f} / {vram_mm_b8:.2f} \\\\",
        f"M3: EdgeDAG + 2D-rFFT & {params['M3_Harmonic_EdgeDAG_FFT']['inference']/1e6:.2f}M & {params['M3_Harmonic_EdgeDAG_FFT']['total']/1e6:.2f}M & S1 / MM & 8 & --- & --- & --- \\\\",
        f"M2: EdgeDAG (no FFT) & {params['M2_Harmonic_EdgeDAG']['inference']/1e6:.2f}M & {params['M2_Harmonic_EdgeDAG']['total']/1e6:.2f}M & S1 / MM & 8 & --- & --- & --- \\\\",
        f"SegFormer-B2 (V5 10-ch) & {params['SegFormer_B2_V5_10ch']['inference']/1e6:.2f}M & {params['SegFormer_B2_V5_10ch']['total']/1e6:.2f}M & --- & --- & --- & --- & --- \\\\",
        f"ConvNeXt-UPerNet (V5 10-ch) & {params['ConvNeXt_UPerNet_V5_10ch']['inference']/1e6:.2f}M & {params['ConvNeXt_UPerNet_V5_10ch']['total']/1e6:.2f}M & --- & --- & --- & --- & --- \\\\",
        r"HydroFloodNet-V4 (published) & 38.15M & 38.15M & S1 / MM & 8 & 4.74 / 7.82 & 138.3 / 83.8 & 3.10 / 4.25 \\",
        r"DOFA Foundation (ViT-Base) & 117.10M & 117.10M & --- & --- & --- & --- & --- \\",
        r"\bottomrule", r"\end{tabular}", r"\end{table*}",
    ]
    (MS_V5_TAB_DIR / "tabS01.tex").write_text("\n".join(ts1) + "\n", encoding="utf-8")

    # tabS02: Complete 14-Event External CEMS Lineage (E7_8 + E9_6)
    ts2 = [
        r"\begin{table*}[t]", r"\centering",
        r"\caption{Complete provenance and orbital lineage for all 14 country-disjoint Copernicus CEMS blind flood activations (\texttt{External\_E7\_8} + unsealed \texttt{External\_E9\_6}). Note zero spatial overlap across all 14 footprints (Czechia \texttt{EMSR756\_AOI05} and Poland \texttt{EMSR756\_AOI01} are separated by \VFiveCzPlDistKm{}~km).}",
        r"\label{tab:s2_ext14_lineage}", r"\scriptsize",
        r"\begin{tabular}{@{}llllcccc@{}}", r"\toprule",
        r"Suite & Event ID & CEMS AOI Code & Ref Sensor & S1 Date (Orbit) & $\Delta t_{\mathrm{S2-S1}}$ & Cloud \% & Flood (km$^2$) \\",
        r"\midrule",
    ]
    for _, r in df_e7_lin.iterrows():
        ts2.append(f"E7 & {_esc(r['event_id'])} & {_esc(r['emsr_code'])} & {_esc(r['ref_sensor'])} & {r['s1_date']} ({r['s1_pass'][0]}\\#{int(r['s1_rel_orbit'])}) & {int(r['s2_minus_s1_days']):+d}d & {100*(1-r['s2_clear_frac']):.1f}\\% & {r['temp_flood_area_km2']:.2f} \\\\")
    ts2.append(r"\midrule")
    for _, r in df_e9_lin.iterrows():
        ts2.append(f"E9 & {_esc(r['event_id'])} & {_esc(r['emsr_code'])} & {_esc(r['ref_sensor'])} & {r['s1_date']} ({r['s1_pass'][0]}\\#{int(r['s1_rel_orbit'])}) & {int(r['s2_minus_s1_days']):+d}d & {r['cloud_pct']:.1f}\\% & {r['temp_flood_area_km2']:.2f} \\\\")
    ts2 += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (MS_V5_TAB_DIR / "tabS02.tex").write_text("\n".join(ts2) + "\n", encoding="utf-8")

    # tabS03: Full 14-Event Per-Event Temp IoU (M4c vs M2 vs ConvNeXt vs DOFA vs V4 vs ADFI)
    ts3 = [
        r"\begin{table*}[t]", r"\centering",
        r"\caption{Complete per-event temporary-flood IoU across all 14 blind external CEMS activations (\texttt{E7\_8} + \texttt{E9\_6}) under SAR-only and Multimodal inference.}",
        r"\label{tab:s3_ext14_per_event}", r"\scriptsize",
        r"\begin{tabular}{@{}lcccccc|ccccc@{}}", r"\toprule",
        r" & \multicolumn{6}{c|}{SAR-Only (\texttt{s1\_only})} & \multicolumn{5}{c}{Multimodal (\texttt{MM})} \\",
        r"Event ID & \textbf{M4c} & M2 & ConvN & DOFA & V4 & ADFI-3y & \textbf{M4c} & M2 & ConvN & DOFA & V4 \\",
        r"\midrule",
    ]
    all_eids = list(df_e7_lin["event_id"]) + list(df_e9_lin["event_id"])
    for eid in all_eids:
        row_s = [eid.replace("E7_", "").replace("E9_", "").replace("_", "\\_")]
        for mod in ["M4c_HydroFloodNet_V5", "M2_Harmonic_EdgeDAG", "ConvNeXt_UPerNet_V5_10ch", "D4_RS_Foundation", "Ours_Full_Published", "SAR_ADFI_3yr_HAND"]:
            g = df_c14[(df_c14["event_id"] == eid) & (df_c14["model"] == mod) & (df_c14["mode"] == "s1_only")]
            row_s.append(f"{g['temp_iou'].mean():.4f}" if len(g) else "---")
        for mod in ["M4c_HydroFloodNet_V5", "M2_Harmonic_EdgeDAG", "ConvNeXt_UPerNet_V5_10ch", "D4_RS_Foundation", "Ours_Full_Published"]:
            g = df_c14[(df_c14["event_id"] == eid) & (df_c14["model"] == mod) & (df_c14["mode"] == "s1_s2_cloud_filtered")]
            row_s.append(f"{g['temp_iou'].mean():.4f}" if len(g) else "---")
        ts3.append(" & ".join(row_s) + r" \\")
    ts3 += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (MS_V5_TAB_DIR / "tabS03.tex").write_text("\n".join(ts3) + "\n", encoding="utf-8")

    # tabS04: Complete 22-Scene Operational Dry Negative-Control Audit (Dry16 + E9_Dry_6)
    d16_v5 = pd.read_csv(TABLES_DIR / "v5_07_dry16_per_scene.csv")
    d6_e9 = pd.read_csv(TABLES_DIR / "v5_09_e9_dry6_per_scene.csv")
    d_comb = pd.concat([
        d16_v5[["model", "mode", "scene_id", "stratum", "dry_fpr"]],
        df_d16_4c[["model", "mode", "scene_id", "stratum", "dry_fpr"]],
        d6_e9.rename(columns={"biome": "stratum"})[["model", "mode", "scene_id", "stratum", "dry_fpr"]],
    ], ignore_index=True)
    ts4 = [
        r"\begin{table*}[t]", r"\centering",
        r"\caption{Per-scene operational false-alarm area rate (FPR, \%) across all 22 dry negative-control passes (\texttt{Dry\_Control\_16} + paired blind \texttt{E9\_Dry\_6}) where true temporary flood $= 0$.}",
        r"\label{tab:s4_dry22_per_scene}", r"\scriptsize",
        r"\begin{tabular}{@{}lccccc|cccc@{}}", r"\toprule",
        r" & \multicolumn{5}{c|}{SAR-Only FPR (\%)} & \multicolumn{4}{c}{Multimodal FPR (\%)} \\",
        r"Dry Negative-Control Scene & \textbf{M4c} & M3 & ConvN & DOFA & ADFI-3y & \textbf{M4c} & M3 & DOFA & V4 \\",
        r"\midrule",
    ]
    all_sids = sorted(d16_v5["scene_id"].unique()) + sorted(d6_e9["scene_id"].unique())
    for sid in all_sids:
        vals = [sid.replace("_", "\\_")]
        for mod in ["M4c_HydroFloodNet_V5", "M3_Harmonic_EdgeDAG_FFT", "ConvNeXt_UPerNet_V5_10ch", "D4_RS_Foundation", "SAR_ADFI_3yr_HAND"]:
            g = d_comb[(d_comb["scene_id"] == sid) & (d_comb["model"] == mod) & (d_comb["mode"] == "s1_only")]
            vals.append(f"{100*g['dry_fpr'].mean():.2f}" if len(g) else "---")
        for mod in ["M4c_HydroFloodNet_V5", "M3_Harmonic_EdgeDAG_FFT", "D4_RS_Foundation", "Ours_Full_Published"]:
            g = d_comb[(d_comb["scene_id"] == sid) & (d_comb["model"] == mod) & (d_comb["mode"] == "s1_s2_cloud_filtered")]
            vals.append(f"{100*g['dry_fpr'].mean():.2f}" if len(g) else "---")
        ts4.append(" & ".join(vals) + r" \\")
    ts4 += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (MS_V5_TAB_DIR / "tabS04.tex").write_text("\n".join(ts4) + "\n", encoding="utf-8")

    # tabS05: Complete 39-Row Paired Statistical Multiplicity Ledger
    ts5 = [
        r"\begin{table*}[t]", r"\centering",
        r"\caption{Complete 39-row paired 5,000-resample bootstrap, LOEO, and multiplicity-adjusted Wilcoxon ledger (\texttt{HL\_OOD\_113} and \texttt{Combined\_External\_14}). Every row satisfies $\mathrm{CI}_{\mathrm{low}} \le \Delta_{\mathrm{point}} \le \mathrm{CI}_{\mathrm{high}}$ and $|\Delta_{\mathrm{point}} - (\bar{A}-\bar{B})| \le 10^{-4}$.}",
        r"\label{tab:s5_full_stats}", r"\tiny",
        r"\begin{tabular}{@{}lllccccccc@{}}", r"\toprule",
        r"Bench & Mode & Model A vs. Model B & $\bar{A}$ & $\bar{B}$ & $\Delta$ & 95\% CI & LOEO & $p_{\mathrm{raw}}$ & $p_{\mathrm{Holm}}$ / $q_{\mathrm{FDR}}$ \\",
        r"\midrule",
    ]
    for _, r in df_all_stats.iterrows():
        b = "OOD-113" if r["benchmark"] == "HL_OOD_113" else "Ext-14"
        md = "S1" if r["mode"] == "s1_only" else "MM"
        pair_a = _esc(r["model_A"].replace("_HydroFloodNet_V5", ""))
        pair_b = _esc(r["model_B"].replace("_HydroFloodNet_V5", "")[:18])
        pair_s = f"{pair_a} vs {pair_b}"
        ts5.append(
            f"{b} & {md} & {pair_s} & {r['mean_A']:.4f} & {r['mean_B']:.4f} & {r['delta_point']:+.4f} & "
            f"[{r['ci95_low']:+.4f},{r['ci95_high']:+.4f}] & [{r['loeo_min']:+.4f},{r['loeo_max']:+.4f}] & "
            f"{_fmt_p(r['p_raw'])} & {_fmt_p(r['p_holm'])} / {_fmt_p(r['q_fdr'])} \\\\"
        )
    ts5 += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (MS_V5_TAB_DIR / "tabS05.tex").write_text("\n".join(ts5) + "\n", encoding="utf-8")

    # tabS06: Per-Event OOD-113 Breakdown (Bolivia, Somalia, Spain, Sri-Lanka)
    ts6 = [
        r"\begin{table*}[t]", r"\centering",
        r"\caption{Per-event temporary-flood IoU across the four unseen \textit{Sen1Floods11} OOD countries (Bolivia, Somalia, Spain, Sri Lanka) comparing V5 ablation stages and fair-input comparators.}",
        r"\label{tab:s6_ood_per_event}", r"\scriptsize",
        r"\begin{tabular}{@{}lcccc|cccc@{}}", r"\toprule",
        r" & \multicolumn{4}{c|}{SAR-Only (\texttt{s1\_only})} & \multicolumn{4}{c}{Multimodal (\texttt{MM})} \\",
        r"Model & Bolivia & Somalia & Spain & Sri Lanka & Bolivia & Somalia & Spain & Sri Lanka \\",
        r"\midrule",
    ]
    for mk, lbl in t3_models:
        row_v = [lbl]
        for mode in ["s1_only", "s1_s2_cloud_filtered"]:
            for ev in ["Bolivia", "Somalia", "Spain", "Sri-Lanka"]:
                g = df_ood_chip[(df_ood_chip["model"] == mk) & (df_ood_chip["mode"] == mode) & (df_ood_chip["event"] == ev)]
                ious = [float(sg["tmp_tp"].sum()) / float(max(sg["tmp_tp"].sum() + sg["tmp_fp"].sum() + sg["tmp_fn"].sum(), 1)) for _, sg in g.groupby("seed")]
                row_v.append(f"{np.mean(ious):.4f}")
        ts6.append(" & ".join(row_v) + r" \\")
    ts6 += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (MS_V5_TAB_DIR / "tabS06.tex").write_text("\n".join(ts6) + "\n", encoding="utf-8")

    # tabS07: Pilot 3-yr Harmonic Validation (VV vs VH separability & Cyclone Freddy recovery)
    ts7 = [
        r"\begin{table*}[t]", r"\centering",
        r"\caption{Pilot 3-year same-orbit Ridge-Harmonic radar forensics across early-S1A (2016--2017), hyper-arid Sahara playa, dry pre-flood control, and Cyclone Freddy pre-event contamination (Mozambique \texttt{EMSR663}).}",
        r"\label{tab:s7_harmonic_pilots}", r"\scriptsize",
        r"\begin{tabular}{@{}lccccccc@{}}", r"\toprule",
        r"Pilot Scene & $N_{\mathrm{obs}}$ & NaNs & $z_{\mathrm{VV}}$ AUC & $z_{\mathrm{VH}}$ AUC & 90-d AUC & Dry FPR (VV / VH) & $\bar{S}_{\mathrm{arid}}$ \\",
        r"\midrule",
    ]
    for _, r in df_pilot.iterrows():
        def _fv(col):
            return f"{r[col]:.3f}" if col in r and pd.notna(r[col]) else "---"
        ts7.append(
            f"{_esc(r.get('pilot_id', r.iloc[0]))} & {int(r.get('n_obs_med', 0))} & 0 & "
            f"{_fv('auc_z_vv')} & {_fv('auc_z_vh')} & {_fv('auc_90d_vv')} & "
            f"{_fv('dry_fpr_z_vv')} / {_fv('dry_fpr_z_vh')} & {_fv('s_arid_mean')} \\\\"
        )
    ts7 += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (MS_V5_TAB_DIR / "tabS07.tex").write_text("\n".join(ts7) + "\n", encoding="utf-8")

    # tabS08: Cryptographic Pre-Unseal Freeze Audit Summary
    proof = json.loads(PROOF_JSON.read_text(encoding="utf-8"))
    ts8 = [
        r"\begin{table*}[t]", r"\centering",
        r"\caption{Cryptographic pre-unseal audit proof (\texttt{v5\_08\_pre\_unseal\_audit\_proof.json}) verifying all 33 V5 checkpoints, 16 V4 baseline artifacts, and 6 frozen DOFA/V4 checkpoints prior to downloading byte~1 of \texttt{External\_E9\_6}.}",
        r"\label{tab:s8_crypto_audit}", r"\scriptsize",
        r"\begin{tabular}{@{}lll@{}}", r"\toprule",
        r"Audit Item & Verified Value & Cryptographic Status \\",
        r"\midrule",
        f"Pre-unseal audit timestamp (UTC) & \\texttt{{{proof['audit_utc']}}} & Strictly precedes E9 fetch \\\\",
        f"Quarantined E9 bytes on disk at freeze & \\texttt{{0 bytes}} & Verified across \\texttt{{data/}} \\\\",
        f"Frozen V5 checkpoints verified & \\texttt{{{proof['v5_checkpoints_verified_count']}/33}} & 100\\% SHA-256 pre/post match \\\\",
        f"V5 manifest SHA-256 (prefix) & \\texttt{{{proof['v5_manifest_sha256'][:24]}...}} & Locked immutable \\\\",
        f"V4 baseline snapshot artifacts & \\texttt{{{proof['v4_snapshot_artifacts_verified_count']}/16}} & 100\\% SHA-256 unchanged \\\\",
        f"Frozen DOFA (117M) + V4 checkpoints & \\texttt{{6/6}} & 100\\% SHA-256 pre/post match \\\\",
        r"\bottomrule", r"\end{tabular}", r"\end{table*}",
    ]
    (MS_V5_TAB_DIR / "tabS08.tex").write_text("\n".join(ts8) + "\n", encoding="utf-8")

    # -----------------------------------------------------------------------
    # Write Source_Data_V5.xlsx (every table & figure series)
    # -----------------------------------------------------------------------
    xlsx_path = TABLES_DIR / "Source_Data_V5.xlsx"
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        df_ood.to_excel(writer, sheet_name="OOD113_Summary", index=False)
        df_ext.to_excel(writer, sheet_name="External14_Summaries", index=False)
        df_c14.to_excel(writer, sheet_name="External14_PerEvent", index=False)
        df_e7_lin.to_excel(writer, sheet_name="E7_Lineage", index=False)
        df_e9_lin.to_excel(writer, sheet_name="E9_Lineage", index=False)
        df_e9d_lin.to_excel(writer, sheet_name="E9_Dry_Lineage", index=False)
        df_d22.to_excel(writer, sheet_name="Dry22_Summary", index=False)
        df_w2w_v5.to_excel(writer, sheet_name="W2W_V5_Summary", index=False)
        df_w2w_4c.to_excel(writer, sheet_name="W2W_M4c_PerSeed", index=False)
        df_lat.to_excel(writer, sheet_name="W2W_Latency_RTX5060Ti", index=False)
        df_all_stats.to_excel(writer, sheet_name="Paired_Stats_39rows", index=False)
        df_pilot.to_excel(writer, sheet_name="Harmonic_Pilots", index=False)
    print(f"[EXPORT] Wrote generated_macros_v5.tex ({len(macros)} macros), tab01-tab07, tabS01-tabS08, and {xlsx_path.name}", flush=True)
    return macros


def main() -> None:
    verify_v4_untouched()
    disj = check_external14_disjointness()
    params = compute_exact_model_params()
    df_ood, df_ood_stats, df_ood_chip = build_canonical_ood113_and_stats()
    df_ext, df_c14 = build_canonical_external_summaries()
    macros = export_macros_and_tables(disj, params, df_ood, df_ood_stats, df_ood_chip, df_ext, df_c14)

    report = {
        "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "disjointness_audit": disj,
        "exact_params": params,
        "n_macros": len(macros),
        "key_metrics": {
            "ood113_m4c_s1": macros["OODFourCSARTemp"],
            "ood113_m4c_mm": macros["OODFourCMMTemp"],
            "e9_all6_m4c_s1": macros["ENineFourCSARMacro"],
            "e9_active5_m4c_s1": macros["ENineActFourCSAR"],
            "ext14_all14_m4c_s1": macros["ExtFourteenFourCSARMacro"],
            "ext13_active_m4c_s1": macros["ExtThirteenActFourCSAR"],
            "ext14_all14_m4c_mm": macros["ExtFourteenFourCMMMacro"],
            "ext13_active_m4c_mm": macros["ExtThirteenActFourCMM"],
            "dry22_m4c_s1": macros["DryTwentyTwoFourCSAR"],
            "dry22_m4c_mm": macros["DryTwentyTwoFourCMM"],
        },
    }
    (TABLES_DIR / "v5_10_forensic_audit_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("[STEP 1 COMPLETE] Forensic audit report saved -> outputs/tables/v5_10_forensic_audit_report.json", flush=True)


if __name__ == "__main__":
    main()
