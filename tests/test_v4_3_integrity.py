#!/usr/bin/env python3
"""Stage V4-3 Integrity & Reproducibility Tests (`tests/test_v4_3_integrity.py`).

Run strictly with:
  /home/hong1233718/miniconda3/envs/rse_flood/bin/python -m pytest tests/test_v4_3_integrity.py -v
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

WORKSPACE_ROOT = Path("/mnt/e/rse_hydro_flood_mapping")
DEDICATED_PYTHON = Path("/home/hong1233718/miniconda3/envs/rse_flood/bin/python")
TABLES_DIR = WORKSPACE_ROOT / "outputs" / "tables"
EXT_DIR = WORKSPACE_ROOT / "data" / "external_e7"

FORBIDDEN_COUNTRIES = {
    "Bolivia", "Cambodia", "Colombia", "Ghana", "India", "Laos", "Nigeria",
    "Pakistan", "Paraguay", "Somalia", "Spain", "Sri Lanka", "United States",
    "Vietnam", "Morocco", "Greece", "Brazil",
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def test_dedicated_python_environment():
    assert Path(sys.executable).resolve() == DEDICATED_PYTHON.resolve()


def test_p0_05_cryptographic_freeze_manifest_integrity():
    p = TABLES_DIR / "v4_3_frozen_models_manifest.json"
    assert p.exists(), f"Missing freeze manifest: {p}"
    m = json.loads(p.read_text(encoding="utf-8"))
    assert m["external_e7_preexisting_tensors_at_freeze"] is False, "Manifest must be locked BEFORE External E7 tensors exist!"
    assert m["total_frozen_deep_checkpoints"] == 30
    for mid, blk in m["deep_models"].items():
        for sd in ("42", "43", "44"):
            sb = blk["seeds"][sd]
            ck = WORKSPACE_ROOT / sb["checkpoint_path"]
            assert ck.exists(), f"Missing frozen checkpoint: {ck}"
            assert _sha256(ck) == sb["sha256"], f"Checkpoint modified after freeze: {mid} seed {sd}"
            if "s1_only" in blk["modes"]:
                assert sb["T_s1"] is not None and 0.1 < float(sb["T_s1"]) < 5.0
            if "s1_s2_cloud_filtered" in blk["modes"]:
                assert sb["T_mm"] is not None and 0.1 < float(sb["T_mm"]) < 5.0


def test_e7_external_disjoint_lineage_and_blind_tables():
    p_lin = TABLES_DIR / "v4_3_e7_lineage.csv"
    p_ev = TABLES_DIR / "v4_3_e7_per_event.csv"
    p_su = TABLES_DIR / "v4_3_e7_summary.csv"
    for p in (p_lin, p_ev, p_su):
        assert p.exists(), f"Missing {p}"

    lin = pd.read_csv(p_lin)
    assert len(lin) >= 8, f"Expected >=8 disjoint E7 events, got {len(lin)}"
    assert set(lin["country"]).isdisjoint(FORBIDDEN_COUNTRIES), f"Country overlap with Sen1Floods11/W2W: {set(lin['country']) & FORBIDDEN_COUNTRIES}"
    assert (lin["s1_pre365_same_orbit_n"] >= 2).all(), "Every E7 event must have strict same-orbit pre-flood S1!"
    for eid in lin["event_id"]:
        assert (EXT_DIR / f"{eid}.npz").exists(), f"Missing E7 tensor {eid}.npz"

    su = pd.read_csv(p_su)
    req_models = {
        "Ours_Full_Published", "G0_NoGraph", "G1_Unconditional_U1", "G3_VarianceOnly",
        "E4_Sand_Only", "D2_SegFormer_B2", "D3_ConvNeXt_UPerNet", "D1_ResUNet_Pre",
        "D4_RS_Foundation", "Opt2_S2_SegFormer_B2", "B2_BiTemp_CD", "SAR_ADFI_CD_HAND", "Opt1_MNDWI_Thresh",
    }
    assert req_models.issubset(set(su["model"].unique()))
    assert su["event_macro_temp_iou_mean"].between(0.0, 1.0).all()
    assert su["bf1_tmp_10m_macro_mean"].between(0.0, 1.0).all()


def test_e8_harmonic_arid_and_w2w_rectification_tables():
    p_h = TABLES_DIR / "v4_3_e8_harmonic_arid.csv"
    p_w = TABLES_DIR / "v4_3_e8_w2w_rectified_summary.csv"
    p_l = TABLES_DIR / "v4_3_e8_thessaly_lag_diagnostics.csv"
    for p in (p_h, p_w, p_l):
        assert p.exists(), f"Missing {p}"

    df_h = pd.read_csv(p_h)
    assert "W2W_Arid_Morocco_2024" in set(df_h["site_id"].unique())
    assert {"B2_BiTemp_CD", "SAR_ADFI_CD_HAND", "Ours_Full_Published"}.issubset(set(df_h["model"].unique()))
    assert "3yr_harmonic_plugin" in set(df_h["baseline_mode"].unique())

    df_w = pd.read_csv(p_w)
    assert "W2W_River_Guaiba_2024_SameOrbitD24" in set(df_w["run_id"].unique())
    assert {"strict_gfm_common_temp", "full_scene_temp", "gfm_excluded_only_temp"}.issubset(set(df_w["domain_task"].unique()))


def test_w2w_81tile_latency_and_hann_nan_protection():
    p = TABLES_DIR / "v4_3_w2w_latency_audit.csv"
    assert p.exists(), f"Missing {p}"
    df = pd.read_csv(p)
    assert (df["n_tiles"] == 81).all()
    assert (df["n_nan_pixels"] == 0).all()
    assert (df["n_inf_pixels"] == 0).all()
    assert (df["hann_corner_weight"] > 0.0).all()
    assert (df["total_p95_ms"] >= df["total_p50_ms"]).all()
    ours_bs = set(df[(df["model_id"] == "Ours_Full_Published") & (df["mode"] == "s1_only")]["batch_size"].tolist())
    assert {1, 4, 8}.issubset(ours_bs)


def test_unified_stats_ledger_and_multiplicity_corrections():
    p_l = TABLES_DIR / "v4_3_master_stats_ledger.csv"
    p_h = TABLES_DIR / "v4_3_hypothesis_tests.csv"
    assert p_l.exists() and p_h.exists()

    df_l = pd.read_csv(p_l)
    assert {"Sen1Floods11_OOD113", "External_E7_CEMS_Blind"}.issubset(set(df_l["dataset"].unique()))
    assert (df_l["temp_ref_flood_area_km2"] >= 0.0).all()
    assert (df_l["loeo_temp_pooled_min"] <= df_l["loeo_temp_pooled_max"] + 1e-9).all()

    df_h = pd.read_csv(p_h)
    assert {"H_V42_Mechanism", "H_E7_External_Blind"}.issubset(set(df_h["family"].unique()))
    assert (df_h["delta_pooled_ci95_lo"] <= df_h["delta_pooled_ci95_hi"] + 1e-9).all()
    assert (df_h["p_wilcoxon_raw"] <= df_h["p_holm"] + 1e-9).all()
    assert (df_h["p_wilcoxon_raw"] <= df_h["q_bh_fdr"] + 1e-9).all()
    assert (df_h["p_holm"].between(0.0, 1.0)).all()
    assert (df_h["q_bh_fdr"].between(0.0, 1.0)).all()
