"""Phase 3 Completeness, Statistical Parity & Physical Consistency Verification Tests."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

WORKSPACE_ROOT = Path("/mnt/e/rse_hydro_flood_mapping")
CONFIG_PATH = WORKSPACE_ROOT / "configs/experiment.yaml"
SPLITS_PATH = WORKSPACE_ROOT / "data/processed/ood_splits.json"
LEDGER_PATH = WORKSPACE_ROOT / "outputs/tables/ood_metrics_ledger.csv"
WILCOXON_PATH = WORKSPACE_ROOT / "outputs/tables/wilcoxon_tests.csv"
CAL_BINS_PATH = WORKSPACE_ROOT / "outputs/tables/calibration_bins.csv"
HISTORY_PATH = WORKSPACE_ROOT / "outputs/tables/training_history.csv"
SUMMARY_PATH = WORKSPACE_ROOT / "outputs/tables/phase3_summary.json"
CKPT_DIR = WORKSPACE_ROOT / "outputs/checkpoints"

EXPECTED_MODELS = ["M0", "M1", "M2", "M3"]
EXPECTED_MODES = ["s1_s2_cloud_filtered", "s1_only"]


@pytest.fixture(scope="module")
def splits_meta():
    return json.loads(SPLITS_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def ledger_df():
    assert LEDGER_PATH.exists() and LEDGER_PATH.stat().st_size > 0, f"Missing ledger: {LEDGER_PATH}"
    return pd.read_csv(LEDGER_PATH)


@pytest.fixture(scope="module")
def wilcoxon_df():
    assert WILCOXON_PATH.exists() and WILCOXON_PATH.stat().st_size > 0, f"Missing Wilcoxon table: {WILCOXON_PATH}"
    return pd.read_csv(WILCOXON_PATH)


@pytest.fixture(scope="module")
def cal_bins_df():
    assert CAL_BINS_PATH.exists() and CAL_BINS_PATH.stat().st_size > 0, f"Missing calibration bins: {CAL_BINS_PATH}"
    return pd.read_csv(CAL_BINS_PATH)


def test_config_and_checkpoints_exist():
    """Verify experiment.yaml and all M0-M3 best checkpoints exist and contain valid metadata."""
    assert CONFIG_PATH.exists()
    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    assert set(cfg["ablation_matrix"].keys()) == set(EXPECTED_MODELS)
    assert int(cfg["experiment"]["seed"]) == 42
    assert set(cfg["evaluation"]["inference_modes"]) == set(EXPECTED_MODES)

    for m in EXPECTED_MODELS:
        ckpt_path = CKPT_DIR / f"{m}_best.pt"
        assert ckpt_path.exists() and ckpt_path.stat().st_size > 0, f"Missing checkpoint {ckpt_path}"
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        assert ckpt["mode"] == m
        assert "model_state_dict" in ckpt and len(ckpt["model_state_dict"]) > 10
        assert np.isfinite(ckpt["best_val_iou"]) and 0.0 < ckpt["best_val_iou"] <= 1.0


def test_ledger_complete_ablation_and_strict_ood(ledger_df, splits_meta):
    """Verify every (model, inference_mode) has exact OOD test chips, events, overall rows, and zero leakage."""
    expected_test_events = sorted(splits_meta["splits"]["test"]["events"])
    expected_test_chips = set(splits_meta["splits"]["test"]["chips"])
    train_val_events = set(splits_meta["splits"]["train"]["events"]) | set(splits_meta["splits"]["val"]["events"])

    assert set(ledger_df["split"].unique()) == {"test"}
    assert set(ledger_df["model"].unique()) == set(EXPECTED_MODELS)
    assert set(ledger_df["inference_mode"].unique()) == set(EXPECTED_MODES)
    assert set(ledger_df["level"].unique()) == {"chip", "event", "overall"}

    # Zero train/val event leakage in OOD ledger
    observed_events = set(ledger_df["event"].unique()) - {"ALL_OOD"}
    assert observed_events == set(expected_test_events)
    assert observed_events.isdisjoint(train_val_events)

    for model in EXPECTED_MODELS:
        for mode in EXPECTED_MODES:
            sub = ledger_df[(ledger_df["model"] == model) & (ledger_df["inference_mode"] == mode)]
            chips = sub[sub["level"] == "chip"]
            events = sub[sub["level"] == "event"]
            overall = sub[sub["level"] == "overall"]

            assert len(chips) == len(expected_test_chips), f"{model}/{mode}: chip count mismatch"
            assert set(chips["chip_id"]) == expected_test_chips
            assert sorted(events["event"].tolist()) == expected_test_events
            assert len(overall) == 1
            assert int(overall["n_chips"].iloc[0]) == len(expected_test_chips)


def test_ledger_exact_micro_aggregation_and_metric_bounds(ledger_df):
    """Verify confusion counts sum exactly from chips -> events -> overall and metrics match formulas."""
    for (model, mode), grp in ledger_df.groupby(["model", "inference_mode"]):
        chips = grp[grp["level"] == "chip"]
        events = grp[grp["level"] == "event"]
        overall = grp[grp["level"] == "overall"].iloc[0]

        for ev, ev_row in events.set_index("event").iterrows():
            ev_chips = chips[chips["event"] == ev]
            for col in ("tp", "fp", "fn", "tn", "valid_px", "water_px", "n_chips"):
                assert int(ev_chips[col].sum()) == int(ev_row[col]), f"Mismatch {model}/{mode}/{ev}/{col}"

        for col in ("tp", "fp", "fn", "tn", "valid_px", "water_px", "n_chips"):
            assert int(events[col].sum()) == int(overall[col]), f"Overall mismatch {model}/{mode}/{col}"

        # Recompute micro metrics on overall row
        tp, fp, fn, tn = int(overall["tp"]), int(overall["fp"]), int(overall["fn"]), int(overall["tn"])
        assert np.isclose(overall["iou"], tp / (tp + fp + fn), atol=1e-6)
        assert np.isclose(overall["f1"], 2 * tp / (2 * tp + fp + fn), atol=1e-6)
        assert np.isclose(overall["precision"], tp / (tp + fp), atol=1e-6)
        assert np.isclose(overall["recall"], tp / (tp + fn), atol=1e-6)
        assert np.isclose(overall["oa"], (tp + tn) / (tp + fp + fn + tn), atol=1e-6)
        assert np.isclose(overall["fpr"], fp / (fp + tn), atol=1e-6)

    # Metric bounds and finiteness on event & overall rows
    agg = ledger_df[ledger_df["level"].isin(["event", "overall"])]
    for col in ("iou", "f1", "precision", "recall", "oa", "fpr", "brier", "ece"):
        vals = agg[col].to_numpy(dtype=np.float64)
        assert np.all(np.isfinite(vals)), f"Non-finite values in {col}"
        assert np.all((vals >= 0.0) & (vals <= 1.0)), f"Out-of-range values in {col}"

    assert np.all(np.isfinite(agg["mean_entropy"])) and np.all(agg["mean_entropy"] >= 0.0)
    assert np.all(np.isfinite(agg["mono_violation"])) and np.all(agg["mono_violation"] >= 0.0)


def test_m0_s1_only_invariance_and_nontrivial_convergence(ledger_df):
    """Verify M0 is strictly invariant to S2 mode and all models converged to nontrivial OOD accuracy."""
    overall = ledger_df[ledger_df["level"] == "overall"].set_index(["model", "inference_mode"])

    # M0 never uses S2 so both inference modes must match identically
    m0_mm = overall.loc[("M0", "s1_s2_cloud_filtered")]
    m0_s1 = overall.loc[("M0", "s1_only")]
    for col in ("iou", "f1", "brier", "ece", "tp", "fp", "fn", "tn"):
        assert np.isclose(m0_mm[col], m0_s1[col], atol=1e-7), f"M0 differs across modes for {col}"

    # Verify real convergence on held-out OOD events under multimodal inference
    for m in EXPECTED_MODELS:
        row = overall.loc[(m, "s1_s2_cloud_filtered")]
        assert row["iou"] > 0.35, f"{m} OOD IoU unexpectedly low: {row['iou']:.4f}"
        assert row["f1"] > 0.50, f"{m} OOD F1 unexpectedly low: {row['f1']:.4f}"
        assert row["brier"] < 0.25, f"{m} OOD Brier unexpectedly high: {row['brier']:.4f}"
        assert row["ece"] < 0.25, f"{m} OOD ECE unexpectedly high: {row['ece']:.4f}"


def test_wilcoxon_tests_completeness_and_parity(ledger_df, wilcoxon_df, splits_meta):
    """Verify paired non-parametric Wilcoxon tests exist across events and match ledger columns."""
    expected_events = set(splits_meta["splits"]["test"]["events"])
    assert {"ablation", "modality_stress_test"} == set(wilcoxon_df["comparison_type"].unique())
    assert {"chip", "event"} == set(wilcoxon_df["unit"].unique())
    assert {"iou", "f1", "brier", "ece", "fpr"}.issubset(set(wilcoxon_df["metric"].unique()))

    # Every event and ALL_OOD must have ablation chip-level tests
    abl_chip = wilcoxon_df[(wilcoxon_df["comparison_type"] == "ablation") & (wilcoxon_df["unit"] == "chip")]
    assert expected_events.union({"ALL_OOD"}).issubset(set(abl_chip["event"].unique()))

    # All p-values must be finite and in [0, 1]
    pvals = wilcoxon_df["p_value"].to_numpy(dtype=np.float64)
    assert np.all(np.isfinite(pvals))
    assert np.all((pvals >= 0.0) & (pvals <= 1.0))

    # Event & overall rows for M1-M3 in ledger must carry non-null Wilcoxon p-values vs M0 and vs prev
    agg_m13 = ledger_df[(ledger_df["level"].isin(["event", "overall"])) & (ledger_df["model"].isin(["M1", "M2", "M3"]))]
    for col in ("wilcoxon_stat_vs_m0", "wilcoxon_p_vs_m0", "wilcoxon_p_vs_prev", "wilcoxon_p_f1_vs_m0", "wilcoxon_p_brier_vs_m0"):
        vals = agg_m13[col].to_numpy(dtype=np.float64)
        assert np.all(np.isfinite(vals)), f"Missing Wilcoxon column {col} in ledger"


def test_calibration_bins_exact_ece_parity(ledger_df, cal_bins_df, splits_meta):
    """Verify calibration_bins.csv reconstructs the exact pixel-level ECE in ood_metrics_ledger.csv."""
    expected_scopes = set(splits_meta["splits"]["test"]["events"]) | {"ALL_OOD"}
    assert set(cal_bins_df["event"].unique()) == expected_scopes
    assert set(cal_bins_df["model"].unique()) == set(EXPECTED_MODELS)
    assert set(cal_bins_df["inference_mode"].unique()) == set(EXPECTED_MODES)

    agg_lookup = (
        ledger_df[ledger_df["level"].isin(["event", "overall"])]
        .set_index(["model", "inference_mode", "event"])
    )

    for (model, mode, ev), grp in cal_bins_df.groupby(["model", "inference_mode", "event"]):
        assert len(grp) == 15, f"Expected 15 ECE bins for {model}/{mode}/{ev}"
        row = agg_lookup.loc[(model, mode, ev)]
        total_px = int(grp["pixel_count"].sum())
        assert total_px == int(row["valid_px"]), f"Pixel count mismatch in calibration bins for {model}/{mode}/{ev}"
        non_empty = grp[grp["pixel_count"] > 0]
        recomputed_ece = float(
            np.sum((non_empty["pixel_count"] / total_px) * np.abs(non_empty["empirical_positive_rate"] - non_empty["mean_confidence"]))
        )
        assert np.isclose(recomputed_ece, float(row["ece"]), atol=1e-6), (
            f"ECE mismatch for {model}/{mode}/{ev}: {recomputed_ece} vs {row['ece']}"
        )


def test_training_history_and_summary_json():
    """Verify training_history.csv and phase3_summary.json exist and cover M0-M3."""
    assert HISTORY_PATH.exists() and HISTORY_PATH.stat().st_size > 0
    hist = pd.read_csv(HISTORY_PATH)
    assert set(hist["model"].unique()) == set(EXPECTED_MODELS)
    assert np.all(np.isfinite(hist["train_loss_total"]))
    assert np.all(np.isfinite(hist["val_iou"]))

    assert SUMMARY_PATH.exists() and SUMMARY_PATH.stat().st_size > 0
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    assert summary["models_evaluated"] == EXPECTED_MODELS
    assert set(summary["inference_modes"]) == set(EXPECTED_MODES)
    assert len(summary["overall_ood_test_metrics"]) == len(EXPECTED_MODELS) * len(EXPECTED_MODES)
