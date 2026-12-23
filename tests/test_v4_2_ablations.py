#!/usr/bin/env python3
"""Stage V4-2 Ablations, Causal Mechanisms & Fairness Baselines Unit Tests (`tests/test_v4_2_ablations.py`).

Run strictly with:
  /home/hong1233718/miniconda3/envs/rse_flood/bin/python -m pytest tests/test_v4_2_ablations.py -v
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

WORKSPACE_ROOT = Path("/mnt/e/rse_hydro_flood_mapping")
DEDICATED_PYTHON = Path("/home/hong1233718/miniconda3/envs/rse_flood/bin/python")
TABLES_DIR = WORKSPACE_ROOT / "outputs" / "tables"

if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from scripts.v4_2_common import (
    OOD_EVENTS,
    SEEDS,
    build_controlled_graph_model,
    compute_boundary_counts_for_chip,
    cyclic_rotate_d8_tensor,
    finalize_boundary_metrics,
)
from scripts.v4_2_02_e2_e3_graph_ablations import TRAINABLE_VARIANTS


def test_dedicated_python_environment():
    assert Path(sys.executable).resolve() == DEDICATED_PYTHON.resolve()


def test_e2_e3_strict_parameter_parity_and_single_zero_init():
    """Verify ALL 7 E2/E3 graph variants have identical parameter counts & single-zero init."""
    counts = {}
    for v in TRAINABLE_VARIANTS:
        m = build_controlled_graph_model(v, a3_ckpt=None)
        counts[v] = (
            sum(p.numel() for p in m.parameters()),
            sum(p.numel() for p in m.kalman_hydro_graph.parameters()),
        )
        assert abs(float(m.kalman_hydro_graph.gamma.item()) - 0.50) < 1e-6
        assert float(m.kalman_hydro_graph.out_conv.weight.abs().max().item()) == 0.0
        assert float(m.kalman_hydro_graph.out_conv.bias.abs().max().item()) == 0.0
    assert len(set(counts.values())) == 1, f"Parameter count mismatch: {counts}"


def test_d8_cyclic_rotation_bijection_and_sink_preservation():
    """Verify cyclic D8 rotation maps valid codes bijectively and preserves sink code 0."""
    fd = torch.tensor([[[[0.0, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0]]]])
    rot = cyclic_rotate_d8_tensor(fd, 3)
    assert float(rot[0, 0, 0, 0].item()) == 0.0
    expected = [0.0, 8.0, 16.0, 32.0, 64.0, 128.0, 1.0, 2.0, 4.0]
    assert rot[0, 0, 0].tolist() == expected
    # 8-step rotation is exact identity
    assert torch.equal(cyclic_rotate_d8_tensor(fd, 8), fd)


def test_boundary_metrics_perfect_and_shifted():
    """Verify Boundary F1 and Boundary IoU return 1.0 on identical masks and degrade cleanly on shift."""
    y = np.zeros((32, 32), dtype=bool)
    y[8:24, 8:24] = True
    valid = np.ones((32, 32), dtype=bool)

    c_perf = compute_boundary_counts_for_chip(y, y, valid, tolerances=(1, 2, 3))
    for d in (1, 2, 3):
        m = finalize_boundary_metrics(c_perf[d])
        assert abs(m["boundary_f1"] - 1.0) < 1e-9
        assert abs(m["boundary_iou"] - 1.0) < 1e-9

    # Shift prediction by 2 pixels -> tol=1 misses, tol=2 & 3 catch boundary
    p_shift = np.zeros((32, 32), dtype=bool)
    p_shift[10:26, 8:24] = True
    c_sh = compute_boundary_counts_for_chip(p_shift, y, valid, tolerances=(1, 2, 3))
    bf1_1 = finalize_boundary_metrics(c_sh[1])["boundary_f1"]
    bf1_2 = finalize_boundary_metrics(c_sh[2])["boundary_f1"]
    assert bf1_2 > bf1_1


def test_e3_d8_topology_audit_schema():
    p = TABLES_DIR / "v4_2_e3_d8_topology_audit.csv"
    assert p.exists(), f"Missing {p}"
    df = pd.read_csv(p)
    req = {
        "group", "stride", "approx_res_m", "total_nodes", "valid_ptr_rate",
        "total_sink_or_oob_rate", "downhill_ge_agreement", "two_node_cycle_rate", "any_cycle_rate",
    }
    assert req.issubset(df.columns)
    assert set([4, 8, 16]).issubset(set(df["stride"].unique()))
    assert (df["valid_ptr_rate"].between(0.0, 1.0)).all()
    assert (df["downhill_ge_agreement"].between(0.0, 1.0)).all()
    assert (df["two_node_cycle_rate"].between(0.0, 1.0)).all()


def test_e4_sand_sensitivity_strictly_zero_ood_test_leakage():
    p = TABLES_DIR / "v4_2_e4_sand_sensitivity_trainval.csv"
    assert p.exists(), f"Missing {p}"
    df = pd.read_csv(p)
    scopes = set(df["split_scope"].unique())
    assert scopes == {"train", "val", "train_plus_val"}, f"Unexpected scopes (must exclude test!): {scopes}"
    # Verify exact chip counts: train=275 (or 274 non-empty), val=58, train+val=333 (<=333, never 446 or 113)
    assert int(df[df["split_scope"] == "val"]["n_chips"].iloc[0]) == 58
    assert int(df[df["split_scope"] == "train_plus_val"]["n_chips"].iloc[0]) <= 333


def test_e5_radiometry_and_era5_wind_schemas():
    p_rad = TABLES_DIR / "v4_2_e5_radiometric_angle_audit.csv"
    p_wind = TABLES_DIR / "v4_2_e5_era5_wind_mora.csv"
    assert p_rad.exists() and p_wind.exists()
    df_r = pd.read_csv(p_rad)
    assert {"raw_sigma0", "cosine_gamma0_38"} == set(df_r["radiometry"].unique())
    df_w = pd.read_csv(p_wind)
    assert "Sri-Lanka" in set(df_w["event"].unique())
    sl_co = df_w[(df_w["query_type"] == "OOD_CoEvent_S1Date") & (df_w["event"] == "Sri-Lanka")].iloc[0]
    assert np.isfinite(sl_co["wind10m_mean_ms"]) and sl_co["wind10m_mean_ms"] > 3.0


def test_e2_e3_tables_schema_and_3seed_completeness():
    p_sum = TABLES_DIR / "v4_2_e2_e3_per_seed_summary.csv"
    p_ev = TABLES_DIR / "v4_2_e2_e3_per_event.csv"
    p_ch = TABLES_DIR / "v4_2_e2_e3_per_chip.csv"
    p_bd = TABLES_DIR / "v4_2_e2_boundaries.csv"
    p_rc = TABLES_DIR / "v4_2_e2_uobs_risk_coverage.csv"
    p_co = TABLES_DIR / "v4_2_e2_uobs_correlations.csv"
    p_fl = TABLES_DIR / "v4_2_e3_flat_mask_isolation.csv"
    for p in (p_sum, p_ev, p_ch, p_bd, p_rc, p_co, p_fl):
        assert p.exists(), f"Missing {p}"

    df_s = pd.read_csv(p_sum)
    expected_vars = {
        "G0_NoGraph", "G1_Unconditional_U1", "G2_VisibilityOnly", "G3_VarianceOnly",
        "G4_Full_Reliability", "T1_Isotropic_Graph", "T2_Permuted_D8", "T3_NoFlatMask",
    }
    assert expected_vars.issubset(set(df_s["variant"].unique()))
    for v in expected_vars:
        for m in ("s1_only", "s1_s2_cloud_filtered"):
            sub = df_s[(df_s["variant"] == v) & (df_s["mode"] == m)]
            assert set(sub["seed"].tolist()) == set(SEEDS), f"Incomplete seeds for {v}/{m}"
    for col in ("pooled_temp_iou", "event_macro_temp_iou", "pooled_total_iou", "event_macro_total_iou", "ece_total", "brier_total"):
        assert col in df_s.columns and df_s[col].between(0.0, 1.0).all()

    df_b = pd.read_csv(p_bd)
    assert set([10, 20, 30]).issubset(set(df_b["tol_m"].unique()))
    assert {"clear_narrow_channel", "cloud_occluded", "dense_canopy_ndvi045"}.issubset(set(df_b["regime"].unique()))

    df_fl = pd.read_csv(p_fl)
    assert {"coastal_elev_lt5m", "inland_flat_slope_lt02", "coastal_chips", "inland_flat_chips"}.issubset(
        set(df_fl["terrain_stratum"].unique())
    )


def test_e4_e5_tables_schema_and_3seed_completeness():
    p_sum = TABLES_DIR / "v4_2_e4_e5_per_seed_summary.csv"
    p_str = TABLES_DIR / "v4_2_e4_factorial_stratified.csv"
    p_ang = TABLES_DIR / "v4_2_e5_angle_stratified.csv"
    p_mor = TABLES_DIR / "v4_2_e5_wind_mora_stratified.csv"
    for p in (p_sum, p_str, p_ang, p_mor):
        assert p.exists(), f"Missing {p}"

    df_s = pd.read_csv(p_sum)
    expected = {
        "Ref_Matched_A3", "E4_No_Gates", "E4_Sand_Only", "E4_Canopy_Only",
        "E5_RawSigma0", "E5_NoWindAug", "E5_RandomDBJitter",
    }
    assert expected.issubset(set(df_s["variant"].unique()))
    for v in expected:
        for m in ("s1_only", "s1_s2_cloud_filtered"):
            sub = df_s[(df_s["variant"] == v) & (df_s["mode"] == m)]
            assert set(sub["seed"].tolist()) == set(SEEDS), f"Incomplete seeds for {v}/{m}"

    df_st = pd.read_csv(p_str)
    assert {"LowHAND_le10m", "HighHAND_gt10m", "Stationary_absDV_lt15", "Dropping_DV_lt_m3"}.issubset(
        set(df_st["stratum"].unique())
    )
    for col in ("temp_rec", "temp_prec", "temp_pr_auc", "bare_fpr", "dark_bare_sand_fpr"):
        assert col in df_st.columns


def test_e6_tables_schema_and_completeness():
    p_oa = TABLES_DIR / "v4_2_e6_optical_adfi_summary.csv"
    p_pr = TABLES_DIR / "v4_2_e6_pretrain_isolation_summary.csv"
    p_wk = TABLES_DIR / "v4_2_e6_weak_quality_audit.csv"
    p_df = TABLES_DIR / "v4_2_e6_dofa_adapter_audit.csv"
    p_dj = TABLES_DIR / "v4_2_e6_dofa_adapter_audit.json"
    for p in (p_oa, p_pr, p_wk, p_df, p_dj):
        assert p.exists(), f"Missing {p}"

    df_oa = pd.read_csv(p_oa)
    assert {"Opt1_MNDWI_Thresh", "Opt2_S2_SegFormer_B2", "Opt2_S2_ConvNeXt_UPerNet", "SAR_ADFI_CD"}.issubset(
        set(df_oa["model"].unique())
    )
    df_pr = pd.read_csv(p_pr)
    assert {"Pretrain_Scratch_0Weak", "Pretrain_Unfiltered_2093Weak", "Pretrain_Cleanlab_2036Weak"} == set(
        df_pr["regime"].unique()
    )
    for r in df_pr["regime"].unique():
        for m in ("s1_only", "s1_s2_cloud_filtered"):
            assert set(df_pr[(df_pr["regime"] == r) & (df_pr["mode"] == m)]["seed"].tolist()) == set(SEEDS)

    dj = json.loads(p_dj.read_text(encoding="utf-8"))
    assert dj["s1_only_wavelengths_um"] == [5.405, 5.405]
    assert dj["total_params"] > 110_000_000
