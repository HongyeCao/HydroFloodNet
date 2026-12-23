#!/usr/bin/env python3
"""Stage V2-2 Verification Gate Unit & Integration Tests (`tests/test_v2_model.py`).

Checks:
  1. Strict `rse_flood` interpreter isolation
  2. Zero BatchNorm layers anywhere in HydroFloodNetV2 (eliminating modality-drop stat shift)
  3. Forward & backward passes under both `s1_only` and `s1_s2` modes (all 4 V2 presets)
  4. Bit-exact normalization & missing-modality invariance when S2 is None, zeroed, or cloud-masked
  5. Physical correctness of SpecularSandSuppressionGate & CanopyDoubleBounceGate
  6. Directional anisotropy & batch isolation of AnisotropicHydroGraphLayer
  7. Real `data/processed_v2/` dataset loading + structured cloud occlusion + CUDA BF16 training step

Run strictly with:
  /home/hong1233718/miniconda3/envs/rse_flood/bin/python -m pytest tests/test_v2_model.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

WORKSPACE_ROOT = Path("/mnt/e/rse_hydro_flood_mapping")
DEDICATED_PYTHON = Path("/home/hong1233718/miniconda3/envs/rse_flood/bin/python")
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from scripts.models_v2 import (
    COV_V2_IDX,
    HYDRO_SCALAR_IDX,
    AnisotropicHydroGraphLayer,
    KalmanHydroGraphRefiner,
    MultiScaleHydroGraphBlock,
    PhysicsDistillFloodLoss,
    Sen1Floods11V2Dataset,
    build_v2_model,
    compute_canopy_double_bounce_prior,
    compute_hydro_edge_potentials,
    compute_observation_uncertainty,
    compute_specular_sand_susceptibility,
)


def _make_v2_synthetic_batch(
    batch_size: int = 2,
    height: int = 64,
    width: int = 64,
    seed: int = 42,
    device: torch.device = torch.device("cpu"),
) -> dict[str, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    s1 = torch.empty((batch_size, 2, height, width)).uniform_(-24.0, -4.0, generator=g)
    s2 = torch.empty((batch_size, 13, height, width)).uniform_(0.02, 0.45, generator=g)

    # 15-channel covariates_v2
    cov = torch.zeros((batch_size, 15, height, width), dtype=torch.float32)
    cov[:, COV_V2_IDX["s1_pre_vv"]] = torch.empty((batch_size, height, width)).uniform_(-22.0, -5.0, generator=g)
    cov[:, COV_V2_IDX["s1_pre_vh"]] = torch.empty((batch_size, height, width)).uniform_(-28.0, -10.0, generator=g)
    cov[:, COV_V2_IDX["delta_vv"]] = s1[:, 0] - cov[:, COV_V2_IDX["s1_pre_vv"]]
    cov[:, COV_V2_IDX["delta_vh"]] = s1[:, 1] - cov[:, COV_V2_IDX["s1_pre_vh"]]
    cov[:, COV_V2_IDX["s1_angle"]] = torch.full((batch_size, height, width), 38.0)
    cov[:, COV_V2_IDX["ndvi_pre"]] = torch.empty((batch_size, height, width)).uniform_(0.0, 0.75, generator=g)

    # Spatial land-cover regions: left bare upland, middle vegetated lowland, right permanent water
    cov[:, COV_V2_IDX["wc_bare_sparse"], :, : width // 3] = 1.0
    cov[:, COV_V2_IDX["wc_tree"], :, width // 3 : 2 * width // 3] = 1.0
    cov[:, COV_V2_IDX["wc_perm_water"], :, -4:] = 1.0

    # Eastward sloping terrain
    col_ramp = torch.linspace(80.0, 5.0, width).view(1, 1, width).expand(batch_size, height, width)
    cov[:, COV_V2_IDX["elevation_m"]] = col_ramp
    cov[:, COV_V2_IDX["slope_deg"]] = 2.0
    cov[:, COV_V2_IDX["upa_km2"]] = torch.linspace(0.5, 200.0, width).view(1, 1, width).expand(batch_size, height, width)
    cov[:, COV_V2_IDX["hand_m"]] = torch.linspace(25.0, 0.5, width).view(1, 1, width).expand(batch_size, height, width)

    # Basin/event hydrometeorology scalars (4,)
    hydro_scalars = torch.tensor([[35.0, 0.45, 0.22, -0.30]] * batch_size, dtype=torch.float32)

    flow_dir = torch.ones((batch_size, height, width), dtype=torch.uint8)
    flow_dir[:, :, -1] = 0

    label = torch.zeros((batch_size, height, width), dtype=torch.long)
    label[:, :, width // 2 :] = 1
    label[:, :4, :] = -1

    jrc_perm_water = torch.zeros((batch_size, height, width), dtype=torch.uint8)
    jrc_perm_water[:, :, -4:] = 1

    s1_valid_mask = torch.ones((batch_size, height, width), dtype=torch.uint8)
    s2_valid_mask = torch.ones((batch_size, height, width), dtype=torch.uint8)
    s2_cloud_prob = torch.empty((batch_size, height, width)).uniform_(0.0, 0.35, generator=g)

    return {
        "s1": s1.to(device),
        "s2": s2.to(device),
        "s2_valid_mask": s2_valid_mask.to(device),
        "s2_cloud_prob": s2_cloud_prob.to(device),
        "s2_teacher": s2.clone().to(device),
        "s2_teacher_valid": s2_valid_mask.clone().to(device),
        "s2_teacher_cloud": s2_cloud_prob.clone().to(device),
        "covariates_v2": cov.to(device),
        "hydro_scalars": hydro_scalars.to(device),
        "flow_dir": flow_dir.to(device),
        "label": label.to(device),
        "jrc_perm_water": jrc_perm_water.to(device),
        "s1_valid_mask": s1_valid_mask.to(device),
    }


def test_dedicated_rse_flood_interpreter():
    assert Path(sys.executable).resolve() == DEDICATED_PYTHON.resolve()


@pytest.mark.parametrize("mode", ["V2_M0_SAR", "V2_M1_BITEMP", "V2_M2_DISTILL_PHYS", "V2_M3_FULL"])
def test_zero_batchnorm_and_forward_backward_both_modes(mode: str):
    """Confirm ZERO BatchNorm layers and clean forward/backward passes under both s1_only and s1_s2."""
    model = build_v2_model(mode=mode, pretrained=False, dec_dim=64, graph_layers=1, dropout=0.0)
    # 1. Verify zero BatchNorm modules anywhere in the network
    bn_layers = [
        name for name, m in model.named_modules() if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d))
    ]
    assert len(bn_layers) == 0, f"{mode} contains BatchNorm layers that risk modality-drop drift: {bn_layers[:5]}"

    loss_fn = PhysicsDistillFloodLoss(
        lambda_distill=0.40 if mode in ("V2_M2_DISTILL_PHYS", "V2_M3_FULL") else 0.0,
        lambda_sand=0.35 if mode in ("V2_M2_DISTILL_PHYS", "V2_M3_FULL") else 0.0,
        lambda_hydro=0.15 if mode == "V2_M3_FULL" else 0.0,
    )
    batch = _make_v2_synthetic_batch(batch_size=2, height=64, width=64)

    # 2. Forward & backward in s1_s2 (+ privileged teacher) mode
    model.train()
    out_mm = model.forward_batch(batch, force_s1_only=False)
    assert out_mm["logits"].shape == (2, 1, 64, 64)
    assert out_mm["sar_logits"].shape == (2, 1, 64, 64)
    assert torch.isfinite(out_mm["logits"]).all()

    losses = loss_fn(out_mm, batch)
    assert torch.isfinite(losses["total"])
    losses["total"].backward()

    # Check key module gradients
    has_sar_grad = any(
        p.grad is not None and float(p.grad.abs().sum()) > 0.0 for p in model.sar_backbone.parameters()
    )
    assert has_sar_grad, f"{mode} sar_backbone received zero gradient"
    if mode == "V2_M3_FULL":
        assert float(model.physics_gate.raw_w_sand.grad.abs().item()) > 0.0
        assert float(model.kalman_hydro_graph.out_conv.weight.grad.abs().sum().item()) > 0.0
        assert "teacher_logits" in out_mm and "sar_embed_proj" in out_mm
        assert "u_obs_sar" in out_mm and "u_obs_fused" in out_mm
        assert float(losses["distill"].item()) >= 0.0

    # 3. Forward & backward in s1_only mode
    model.zero_grad(set_to_none=True)
    out_s1 = model.forward_batch(batch, force_s1_only=True, include_teacher=False)
    assert out_s1["logits"].shape == (2, 1, 64, 64)
    assert torch.isfinite(out_s1["logits"]).all()
    losses_s1 = loss_fn(out_s1, batch)
    assert torch.isfinite(losses_s1["total"])
    losses_s1["total"].backward()


def test_bit_exact_normalization_and_missing_s2_invariance():
    """Confirm zeroing S2 or setting cloud_prob=1 gives bit-exact identical output to s1_only
    with ZERO BatchNorm/LayerNorm statistics shift between train() and eval()."""
    model = build_v2_model(mode="V2_M3_FULL", pretrained=False, dec_dim=64, graph_layers=2, dropout=0.0)
    batch = _make_v2_synthetic_batch(batch_size=2, height=64, width=64)

    model.eval()
    with torch.no_grad():
        out_none = model.forward_batch(batch, force_s1_only=True, include_teacher=False)

        # Case B: s2 all zeros, s2_valid_mask=0, cloud=1
        b_zero = dict(batch)
        b_zero["s2"] = torch.zeros_like(batch["s2"])
        b_zero["s2_valid_mask"] = torch.zeros_like(batch["s2_valid_mask"])
        b_zero["s2_cloud_prob"] = torch.ones_like(batch["s2_cloud_prob"])
        out_zero = model.forward_batch(b_zero, force_s1_only=False, include_teacher=False)

        # Case C: s2 arbitrary huge garbage values, but s2_valid_mask=0, cloud=1
        b_garbage = dict(batch)
        b_garbage["s2"] = torch.randn_like(batch["s2"]) * 50.0
        b_garbage["s2_valid_mask"] = torch.zeros_like(batch["s2_valid_mask"])
        b_garbage["s2_cloud_prob"] = torch.ones_like(batch["s2_cloud_prob"])
        out_garbage = model.forward_batch(b_garbage, force_s1_only=False, include_teacher=False)

        # Case D: Partial cloud occlusion (left half completely clouded cloud=1, right half clear cloud=0)
        b_part = dict(batch)
        cprob = torch.zeros_like(batch["s2_cloud_prob"])
        cprob[:, :, :32] = 1.0
        b_part["s2_cloud_prob"] = cprob
        out_part = model.forward_batch(b_part, force_s1_only=False, include_teacher=False)

    assert float((out_none["logits"] - out_zero["logits"]).abs().max()) == 0.0
    assert float((out_none["logits"] - out_garbage["logits"]).abs().max()) == 0.0
    assert float((out_none["logits"] - out_none["sar_logits"]).abs().max()) == 0.0

    # Zero-init Kalman hydro-graph guarantees exact identity with base logits at init
    assert float((out_none["logits"] - out_none["fused_logits_base"]).abs().max()) == 0.0

    # Under partial cloud mask: clouded left half MUST equal sar_logits_base bit-exact; clear right half MUST fuse S2
    assert float((out_part["fused_logits_base"][:, :, :, :32] - out_part["sar_logits_base"][:, :, :, :32]).abs().max()) == 0.0
    assert float((out_part["logits"][:, :, :, 32:] - out_part["sar_logits"][:, :, :, 32:]).abs().max()) > 1e-4

    # Verify Kalman U_obs physics: high on s1_only / dense canopy / ambiguous SAR, near-zero on clear open-sky confident S2
    B, H, W = 1, 16, 16
    s1_u = torch.full((B, 2, H, W), -12.0)
    cov_u = torch.zeros((B, 15, H, W))
    cov_u[:, COV_V2_IDX["elevation_m"]] = 80.0
    cov_u[:, COV_V2_IDX["slope_deg"]] = 1.5
    cov_u[:, COV_V2_IDX["hand_m"]] = 3.0
    cov_u[:, COV_V2_IDX["ndvi_pre"]] = 0.05  # open bare ground (e.g. Morocco desert)
    logits_conf = torch.full((B, 1, H, W), -6.0)  # confident S2 dry prediction
    u_clear_open = compute_observation_uncertainty(s1_u, cov_u, logits_conf, clear_vis_full=torch.ones((B, 1, H, W)))
    u_s1_ambig = compute_observation_uncertainty(s1_u, cov_u, logits_conf, clear_vis_full=torch.zeros((B, 1, H, W)))
    cov_u[:, COV_V2_IDX["ndvi_pre"]] = 0.65  # dense canopy
    u_s1_canopy = compute_observation_uncertainty(s1_u, cov_u, logits_conf, clear_vis_full=torch.zeros((B, 1, H, W)))
    assert float(u_clear_open.mean()) < 0.01, f"Clear open-sky confident S2 U_obs should decay ~0, got {u_clear_open.mean()}"
    assert float(u_s1_ambig.mean()) > 0.70, f"Ambiguous SAR floodplain U_obs should be high, got {u_s1_ambig.mean()}"
    assert float(u_s1_canopy.mean()) > 0.85, f"Dense canopy s1_only U_obs should be very high, got {u_s1_canopy.mean()}"

    # Train vs Eval mode invariance with dropout=0 (proves zero BatchNorm running-stat shift!)
    model.train()
    with torch.no_grad():
        out_train_s1 = model.forward_batch(b_zero, force_s1_only=False, include_teacher=False)
    assert float((out_none["logits"] - out_train_s1["logits"]).abs().max()) == 0.0


def test_specular_sand_and_canopy_double_bounce_physics():
    """Verify microwave specular-sand suppression and flooded-vegetation double-bounce physics."""
    B, H, W = 1, 16, 16
    s1 = torch.zeros((B, 2, H, W), dtype=torch.float32)
    cov = torch.zeros((B, 15, H, W), dtype=torch.float32)
    jrc = torch.zeros((B, H, W), dtype=torch.uint8)
    hydro_dry = torch.tensor([[10.0, 0.20, 0.10, -1.2]], dtype=torch.float32)

    # Pixel (2, 2): Dry upland specular sand (s1_pre_vv=-20, delta_vv=+0.2, bare=1, HAND=25m)
    cov[0, COV_V2_IDX["s1_pre_vv"], 2, 2] = -20.0
    cov[0, COV_V2_IDX["delta_vv"], 2, 2] = 0.2
    cov[0, COV_V2_IDX["wc_bare_sparse"], 2, 2] = 1.0
    cov[0, COV_V2_IDX["hand_m"], 2, 2] = 25.0

    # Pixel (4, 4): True open-water flood (s1_pre_vv=-10, delta_vv=-8.0, bare=1, HAND=1.0m)
    cov[0, COV_V2_IDX["s1_pre_vv"], 4, 4] = -10.0
    cov[0, COV_V2_IDX["delta_vv"], 4, 4] = -8.0
    cov[0, COV_V2_IDX["wc_bare_sparse"], 4, 4] = 1.0
    cov[0, COV_V2_IDX["hand_m"], 4, 4] = 1.0

    # Pixel (6, 6): Permanent water (should NEVER be penalized as sand)
    cov[0, COV_V2_IDX["s1_pre_vv"], 6, 6] = -21.0
    cov[0, COV_V2_IDX["delta_vv"], 6, 6] = 0.0
    cov[0, COV_V2_IDX["wc_bare_sparse"], 6, 6] = 1.0
    cov[0, COV_V2_IDX["wc_perm_water"], 6, 6] = 1.0
    cov[0, COV_V2_IDX["hand_m"], 6, 6] = 20.0

    s_sand = compute_specular_sand_susceptibility(cov, hydro_scalars=hydro_dry, jrc_perm_water=jrc)
    assert float(s_sand[0, 0, 2, 2]) > 0.65, f"Expected high sand susceptibility, got {s_sand[0,0,2,2]}"
    assert float(s_sand[0, 0, 4, 4]) < 0.05, f"True flood misclassified as sand: {s_sand[0,0,4,4]}"
    assert float(s_sand[0, 0, 6, 6]) == 0.0, f"Permanent water penalized as sand: {s_sand[0,0,6,6]}"

    # Flooded-vegetation double-bounce check:
    # Pixel (8, 8): Flooded forest (wc_tree=1, ndvi_pre=0.70, HAND=1.5m, delta_vv=+4.0 dB)
    s1[0, 0, 8, 8] = -6.0
    s1[0, 1, 8, 8] = -11.0
    cov[0, COV_V2_IDX["delta_vv"], 8, 8] = 4.0
    cov[0, COV_V2_IDX["ndvi_pre"], 8, 8] = 0.70
    cov[0, COV_V2_IDX["wc_tree"], 8, 8] = 1.0
    cov[0, COV_V2_IDX["hand_m"], 8, 8] = 1.5

    # Pixel (10, 10): Dry upland forest (wc_tree=1, HAND=25m, delta_vv=0.0 dB)
    s1[0, 0, 10, 10] = -10.0
    s1[0, 1, 10, 10] = -17.0
    cov[0, COV_V2_IDX["delta_vv"], 10, 10] = 0.0
    cov[0, COV_V2_IDX["ndvi_pre"], 10, 10] = 0.70
    cov[0, COV_V2_IDX["wc_tree"], 10, 10] = 1.0
    cov[0, COV_V2_IDX["hand_m"], 10, 10] = 25.0

    # Pixel (12, 12): Built-up urban double-bounce (should be excluded by not_urban mask)
    cov[0, COV_V2_IDX["delta_vv"], 12, 12] = 4.0
    cov[0, COV_V2_IDX["wc_builtup"], 12, 12] = 1.0
    cov[0, COV_V2_IDX["hand_m"], 12, 12] = 1.5

    d_canopy = compute_canopy_double_bounce_prior(s1, cov)
    assert float(d_canopy[0, 0, 8, 8]) > 0.75, f"Flooded canopy double-bounce missed: {d_canopy[0,0,8,8]}"
    assert float(d_canopy[0, 0, 10, 10]) < 0.05, f"Dry upland forest triggered double-bounce: {d_canopy[0,0,10,10]}"
    assert float(d_canopy[0, 0, 12, 12]) == 0.0, f"Urban built-up triggered vegetation gate: {d_canopy[0,0,12,12]}"


def test_anisotropic_hydro_graph_directionality():
    """Verify downhill FABDEM elevation drop drives strictly anisotropic attention."""
    H, W = 16, 16
    # Terrain slopes strictly downward to the East (left is high, right is low)
    elev = torch.linspace(100.0, 10.0, W).view(1, 1, 1, W).expand(1, 1, H, W)
    hand = torch.full((1, 1, H, W), 2.0)
    upa = torch.linspace(1.0, 50.0, W).view(1, 1, 1, W).expand(1, 1, H, W)
    fd = torch.ones((1, 1, H, W), dtype=torch.float32)  # D8 code 1 = East

    edge_feats, valid = compute_hydro_edge_potentials(elev, hand, upa, flow_dir=fd)
    layer = AnisotropicHydroGraphLayer(channels=32, dropout=0.0)
    layer.eval()
    x = torch.randn((1, 32, H, W))
    with torch.no_grad():
        out, attn_down = layer(x, edge_feats, valid)

    assert out.shape == x.shape and torch.isfinite(out).all()
    # Neighbor index 4 is West (uphill inflow into center); index 0 is East (downhill outflow)
    west_attn = float(attn_down[0, 4, 8, 8])
    east_attn = float(attn_down[0, 0, 8, 8])
    assert west_attn > east_attn * 2.0, f"Expected uphill/D8-inflow West ({west_attn:.3f}) >> East ({east_attn:.3f})"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_real_v2_dataset_and_cuda_bf16_step():
    """Verify real data/processed_v2 loading, structured cloud occlusion, and CUDA BF16 step."""
    ds = Sen1Floods11V2Dataset(
        split="train",
        augment=True,
        crop_size=256,
        full_s2_drop_prob=0.50,
        cloud_occlude_prob=0.30,
    )
    sample = ds[0]
    assert sample["covariates_v2"].shape == (15, 256, 256)
    assert sample["hydro_scalars"].shape == (4,)
    assert sample["s2_teacher"].shape == (13, 256, 256)

    # Collate 2 real chips and run one full BF16 training step on GPU with pretrained ConvNeXt-Tiny
    items = [ds[0], ds[1]]
    batch = {
        k: torch.stack([it[k] for it in items], dim=0).cuda()
        for k in items[0]
        if isinstance(items[0][k], torch.Tensor)
    }
    model = build_v2_model(mode="V2_M3_FULL", pretrained=True, dec_dim=128, graph_layers=2).cuda()
    loss_fn = PhysicsDistillFloodLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4)

    model.train()
    opt.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = model.forward_batch(batch, force_s1_only=False)
        losses = loss_fn(out, batch)
    losses["total"].backward()
    opt.step()

    assert torch.isfinite(losses["total"]).item()
    assert float(losses["total"].item()) > 0.0
