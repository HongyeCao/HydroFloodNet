#!/usr/bin/env python3
"""Stage V4-1 P0-01 & P0-02 Forensics Unit Tests (`tests/test_v4_p0_forensics.py`).

Run strictly with:
  /home/hong1233718/miniconda3/envs/rse_flood/bin/python -m pytest tests/test_v4_p0_forensics.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

WORKSPACE_ROOT = Path("/mnt/e/rse_hydro_flood_mapping")
DEDICATED_PYTHON = Path("/home/hong1233718/miniconda3/envs/rse_flood/bin/python")
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from scripts.models_v2 import (
    COV_V2_IDX,
    PhysicsDistillFloodLoss,
    build_v2_model,
    compute_observation_uncertainty,
    prepare_optical_inputs,
)
from tests.test_v2_model import _make_v2_synthetic_batch


def test_dedicated_rse_flood_python():
    assert Path(sys.executable).resolve() == DEDICATED_PYTHON.resolve()


def test_p0_01_single_zero_init_and_live_gradient_flow():
    """Verify actual code uses single-zero init (gamma=0.50, out_conv=0) so step-0 identity holds
    AND step-0 -> step-1 gradient flow wakes up out_conv, gamma, and upstream hydro-graph weights."""
    torch.manual_seed(42)
    model = build_v2_model(mode="OURS_FULL", pretrained=False, dec_dim=64, graph_layers=1, dropout=0.0)
    kg = model.kalman_hydro_graph
    assert kg is not None

    # Exact initial values
    assert abs(float(kg.gamma.item()) - 0.50) < 1e-7
    assert float(kg.out_conv.weight.abs().max().item()) == 0.0
    assert float(kg.out_conv.bias.abs().max().item()) == 0.0

    # Freeze base, train only kalman_hydro_graph (Phase 1 protocol)
    for n, p in model.named_parameters():
        p.requires_grad = n.startswith("kalman_hydro_graph.")

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    loss_fn = PhysicsDistillFloodLoss(lambda_sar=0.85, lambda_teacher=0.0, lambda_distill=0.0, lambda_sand=0.35, lambda_hydro=0.12)
    batch = _make_v2_synthetic_batch(batch_size=2, height=64, width=64, seed=42)

    # Step 0: exact identity at forward, non-zero grad on out_conv
    model.train()
    opt.zero_grad()
    out0 = model.forward_batch(batch, force_s1_only=False, include_teacher=False)
    assert float((out0["logits"] - out0["fused_logits_base"]).abs().max().item()) == 0.0
    assert float((out0["sar_logits"] - out0["sar_logits_base"]).abs().max().item()) == 0.0
    loss0 = loss_fn(out0, batch)["total"]
    loss0.backward()

    assert float(kg.out_conv.weight.grad.norm().item()) > 0.0
    assert float(kg.out_conv.bias.grad.norm().item()) > 0.0
    opt.step()
    assert float(kg.out_conv.weight.norm().item()) > 0.0

    # Step 1: non-zero delta unlocks non-zero gradient on gamma AND upstream graph layers
    opt.zero_grad()
    out1 = model.forward_batch(batch, force_s1_only=False, include_teacher=False)
    assert float((out1["logits"] - out1["fused_logits_base"]).abs().max().item()) > 0.0
    loss1 = loss_fn(out1, batch)["total"]
    loss1.backward()

    assert float(kg.gamma.grad.abs().item()) > 0.0
    upstream_grad = sum(
        float(p.grad.norm().item())
        for n, p in kg.named_parameters()
        if n.startswith(("graph_s4.", "graph_s8.", "graph_s16.")) and p.grad is not None
    )
    assert upstream_grad > 0.0


def test_p0_01_counterfactual_double_zero_dead_gradient():
    """Confirm empirically that literal double-zero (gamma=0 AND out_conv=0) would deadlock gradients."""
    torch.manual_seed(42)
    model = build_v2_model(mode="OURS_FULL", pretrained=False, dec_dim=64, graph_layers=1, dropout=0.0)
    kg = model.kalman_hydro_graph
    assert kg is not None
    with torch.no_grad():
        kg.gamma.fill_(0.0)

    for n, p in model.named_parameters():
        p.requires_grad = n.startswith("kalman_hydro_graph.")

    loss_fn = PhysicsDistillFloodLoss(lambda_sar=0.85, lambda_teacher=0.0, lambda_distill=0.0, lambda_sand=0.35, lambda_hydro=0.12)
    batch = _make_v2_synthetic_batch(batch_size=2, height=64, width=64, seed=42)

    out = model.forward_batch(batch, force_s1_only=False, include_teacher=False)
    loss_fn(out, batch)["total"].backward()

    for n, p in kg.named_parameters():
        g_norm = 0.0 if p.grad is None else float(p.grad.abs().max().item())
        assert g_norm == 0.0, f"Unexpected non-zero grad under double-zero on {n}: {g_norm}"


def test_p0_02_u_obs_exact_reconciled_formula():
    """Assert `compute_observation_uncertainty` matches the exact reconciled mathematical formula
    (for both SAR-only v_opt=0 and multimodal v_opt in [0, 1]) to < 1e-6."""
    batch = _make_v2_synthetic_batch(batch_size=2, height=64, width=64, seed=99)
    s1 = batch["s1"]
    cov = batch["covariates_v2"]
    g = torch.Generator().manual_seed(7)
    logits_base = torch.empty((2, 1, 64, 64)).uniform_(-5.0, 5.0, generator=g)

    for clear_vis in [None, torch.zeros((2, 1, 64, 64)), torch.ones((2, 1, 64, 64)), torch.full((2, 1, 64, 64), 0.6)]:
        u_code = compute_observation_uncertainty(s1, cov, logits_base, clear_vis_full=clear_vis)

        vis = torch.zeros_like(logits_base) if clear_vis is None else clear_vis.clamp(0.0, 1.0)
        vv_post = s1[:, 0:1]
        ndvi = cov[:, COV_V2_IDX["ndvi_pre"] : COV_V2_IDX["ndvi_pre"] + 1]
        hand = cov[:, COV_V2_IDX["hand_m"] : COV_V2_IDX["hand_m"] + 1]
        elev = cov[:, COV_V2_IDX["elevation_m"] : COV_V2_IDX["elevation_m"] + 1]

        p_base = torch.sigmoid(logits_base.detach())
        u_conf = (4.0 * p_base * (1.0 - p_base)).clamp(0.0, 1.0)
        u_canopy = torch.sigmoid((ndvi - 0.40) / 0.08)
        p_low_hand = torch.sigmoid((12.0 - hand) / 2.5)
        p_mid_sar = torch.exp(-0.5 * ((vv_post + 12.5) / 4.5).pow(2))
        u_sar_ambig = p_low_hand * torch.maximum(p_mid_sar, u_conf)
        coastal_rel = 0.35 + 0.65 * torch.sigmoid((elev - 5.0) / 2.0)

        u_no_opt = (
            torch.maximum(
                torch.maximum(u_canopy * (0.35 + 0.65 * p_low_hand), u_sar_ambig),
                0.35 * p_low_hand * (0.35 + 0.65 * u_conf),
            )
            * coastal_rel
        ).clamp(0.0, 1.0)
        u_clear_opt = ((0.20 * u_canopy * p_low_hand * u_conf + 0.10 * p_low_hand * u_conf) * coastal_rel).clamp(0.0, 0.25)
        u_exact = ((1.0 - vis) * u_no_opt + vis * u_clear_opt).clamp(0.0, 1.0)

        max_err = float((u_code - u_exact).abs().max().item())
        assert max_err < 1e-6, f"U_obs formula mismatch: max_err={max_err}"

        if clear_vis is not None and float(clear_vis.min().item()) == 1.0:
            assert float(u_code.max().item()) <= 0.25 + 1e-6


@torch.no_grad()
def test_p0_02_modality_fallback_equivalence_and_temperature_invariance():
    """Verify s1_only == s1_s2(v_opt=0) to < 1e-6 (both normal forward and explicit fusion path)
    and that positive scalar temperature T > 0 never flips p=0.5 binary decisions."""
    torch.manual_seed(42)
    model = build_v2_model(mode="OURS_FULL", pretrained=False, dec_dim=64, graph_layers=1, dropout=0.0)
    # Give out_conv non-zero weights so graph refinement is active
    nn_w = model.kalman_hydro_graph.out_conv.weight
    nn_w.uniform_(-0.1, 0.1)
    model.eval()

    batch = _make_v2_synthetic_batch(batch_size=2, height=64, width=64, seed=42)
    out_s1 = model.forward_batch(batch, force_s1_only=True, include_teacher=False)

    # Zeroed S2 + v_opt = 0
    b_zero = dict(batch)
    b_zero["s2"] = torch.zeros_like(batch["s2"])
    b_zero["s2_valid_mask"] = torch.zeros_like(batch["s2_valid_mask"])
    b_zero["s2_cloud_prob"] = torch.ones_like(batch["s2_cloud_prob"])
    out_zero = model.forward_batch(b_zero, force_s1_only=False, include_teacher=False)

    assert float((out_s1["logits"] - out_zero["logits"]).abs().max().item()) < 1e-6
    assert float((out_s1["probs"] - out_zero["probs"]).abs().max().item()) < 1e-6

    # Explicit opt_encoder + opt_fusion + kalman_hydro_graph WITHOUT bypass, using arbitrary cloud values
    b_cloud = dict(batch)
    b_cloud["s2"] = torch.full_like(batch["s2"], 0.9)
    b_cloud["s2_valid_mask"] = torch.zeros_like(batch["s2_valid_mask"])
    b_cloud["s2_cloud_prob"] = torch.ones_like(batch["s2_cloud_prob"])
    sar_embed, sar_logits_base, _ = model._encode_sar_student(
        s1=b_cloud["s1"],
        covariates_v2=b_cloud["covariates_v2"],
        hydro_scalars=b_cloud["hydro_scalars"],
        flow_dir=b_cloud["flow_dir"],
        jrc_perm_water=b_cloud["jrc_perm_water"],
    )
    opt_in, clear_vis = prepare_optical_inputs(b_cloud["s2"], b_cloud["s2_cloud_prob"], b_cloud["s2_valid_mask"])
    opt_feats, opt_hires = model.opt_encoder(opt_in)
    fused_embed, fused_logits_base, _ = model.opt_fusion(
        sar_embed=sar_embed,
        sar_logits=sar_logits_base,
        opt_feats=opt_feats,
        opt_hires=opt_hires,
        clear_vis_full=clear_vis,
        out_hw=(64, 64),
    )
    logits_nb, _, _ = model.kalman_hydro_graph(
        feat_base=fused_embed,
        logits_base=fused_logits_base,
        s1=b_cloud["s1"],
        covariates_v2=b_cloud["covariates_v2"],
        flow_dir=b_cloud["flow_dir"],
        clear_vis_full=clear_vis,
    )
    assert float((out_s1["logits"] - logits_nb).abs().max().item()) < 1e-6

    # Positive temperatures preserve p >= 0.5 binary mask identically
    z = out_s1["logits"]
    m_raw = torch.sigmoid(z) >= 0.5
    for T in (0.70148, 0.86941, 1.35):
        m_t = torch.sigmoid(z / T) >= 0.5
        assert torch.equal(m_raw, m_t), f"Binary mask flipped under T={T}"
