"""Phase 2 Unit Tests: Directed Hydrological Graph, Adaptive Multimodal Fusion,
Physical Gates, PhysicsFloodLoss, Gradient Flow, and Missing-Modality Invariance.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

WORKSPACE_ROOT = Path("/mnt/e/rse_hydro_flood_mapping")
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from scripts.models import (
    COVARIATE_IDX,
    D8_OFFSETS,
    AntecedentSoilMoistureGate,
    DirectedHydroGraphBuilder,
    DirectedHydroGraphConv,
    HydroGraphBlock,
    PhysicsFloodLoss,
    Sen1Floods11Dataset,
    WaterCloudLAIGate,
    build_ablation_model,
    transform_d8_flow_dir,
)


def _make_synthetic_batch(
    batch_size: int = 2,
    height: int = 64,
    width: int = 64,
    seed: int = 42,
    device: torch.device = torch.device("cpu"),
) -> dict[str, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    s1 = torch.empty((batch_size, 2, height, width)).uniform_(-25.0, -3.0, generator=g)
    s2 = torch.empty((batch_size, 13, height, width)).uniform_(0.01, 0.5, generator=g)

    # Construct physically consistent terrain sloping eastward (col increasing)
    col_ramp = torch.linspace(100.0, 10.0, width).view(1, 1, width).expand(batch_size, height, width)
    row_var = torch.linspace(2.0, 0.0, height).view(1, height, 1).expand(batch_size, height, width)
    elev = col_ramp + row_var
    slope = torch.full((batch_size, height, width), 2.5)
    upa = torch.linspace(0.1, 50.0, width).view(1, 1, width).expand(batch_size, height, width)
    hand = torch.linspace(25.0, 0.5, width).view(1, 1, width).expand(batch_size, height, width)
    sm_pct = torch.empty((batch_size, height, width)).uniform_(0.05, 0.95, generator=g)
    sm_raw = sm_pct * 0.45
    lai = torch.empty((batch_size, height, width)).uniform_(0.1, 5.5, generator=g)

    covariates = torch.stack([elev, slope, upa, hand, sm_pct, sm_raw, lai], dim=1)

    # D8 code 1 = East (0, +1) everywhere except last column (sink=0)
    flow_dir = torch.ones((batch_size, height, width), dtype=torch.uint8)
    flow_dir[:, :, -1] = 0

    # Ground truth with -1 invalid strip, 0 dry upland, 1 flooded lowland
    label = torch.zeros((batch_size, height, width), dtype=torch.long)
    label[:, :, width // 2 :] = 1
    label[:, :4, :] = -1

    jrc_perm_water = torch.zeros((batch_size, height, width), dtype=torch.uint8)
    jrc_perm_water[:, :, -4:] = 1

    s1_valid_mask = torch.ones((batch_size, height, width), dtype=torch.uint8)
    s1_valid_mask[:, :4, :] = 0

    s2_valid_mask = torch.ones((batch_size, height, width), dtype=torch.uint8)
    s2_cloud_prob = torch.empty((batch_size, height, width)).uniform_(0.0, 0.4, generator=g)

    return {
        "s1": s1.to(device),
        "s2": s2.to(device),
        "covariates": covariates.to(device),
        "flow_dir": flow_dir.to(device),
        "label": label.to(device),
        "jrc_perm_water": jrc_perm_water.to(device),
        "s1_valid_mask": s1_valid_mask.to(device),
        "s2_valid_mask": s2_valid_mask.to(device),
        "s2_cloud_prob": s2_cloud_prob.to(device),
    }


# ---------------------------------------------------------------------------
# 1. Directed Hydrological Graph Adjacency Validity Tests
# ---------------------------------------------------------------------------


def test_d8_graph_all_8_directions_and_boundary_clipping():
    """Verify exact (dr, dc) edges for all 8 D8 codes, sink=0, and out-of-bounds clipping."""
    builder = DirectedHydroGraphBuilder()
    H, W = 5, 5
    # Place every D8 code at the center (2, 2) one by one and verify exact target node
    center_idx = 2 * W + 2
    for code, (dr, dc) in D8_OFFSETS.items():
        fd = torch.zeros((1, H, W), dtype=torch.uint8)
        fd[0, 2, 2] = code
        graph = builder.build_graph(fd)
        assert graph.num_edges == 1, f"Code {code} should produce exactly 1 edge"
        expected_dst = (2 + dr) * W + (2 + dc)
        assert int(graph.edge_index[0, 0]) == center_idx
        assert int(graph.edge_index[1, 0]) == expected_dst

        # Verify downstream propagation A_down @ H moves signal from center -> expected_dst
        h = torch.zeros((H * W, 1), dtype=torch.float32)
        h[center_idx, 0] = 3.5
        out_down = torch.sparse.mm(graph.A_down, h)
        assert torch.isclose(out_down[expected_dst, 0], torch.tensor(3.5), atol=1e-5)
        assert torch.isclose(out_down.sum(), torch.tensor(3.5), atol=1e-5)

        # Verify upstream propagation A_up @ H pulls signal from expected_dst -> center
        h2 = torch.zeros((H * W, 1), dtype=torch.float32)
        h2[expected_dst, 0] = 2.0
        out_up = torch.sparse.mm(graph.A_up, h2)
        assert torch.isclose(out_up[center_idx, 0], torch.tensor(2.0), atol=1e-5)

    # Boundary clipping: North(64) on top row, West(16) on left col, South(4) on bottom row, East(1) on right col
    fd_border = torch.zeros((1, 3, 3), dtype=torch.uint8)
    fd_border[0, 0, 1] = 64  # out of bounds North
    fd_border[0, 1, 0] = 16  # out of bounds West
    fd_border[0, 2, 1] = 4   # out of bounds South
    fd_border[0, 1, 2] = 1   # out of bounds East
    fd_border[0, 1, 1] = 0   # sink
    g_empty = builder.build_graph(fd_border)
    assert g_empty.num_edges == 0
    assert g_empty.A_down.shape == (9, 9)
    assert g_empty.A_up.shape == (9, 9)


def test_d8_graph_batch_isolation_row_normalization_and_no_self_loops():
    """Verify batched sparse adjacency has zero cross-chip edges, no self-loops, and exact row normalization."""
    builder = DirectedHydroGraphBuilder()
    B, H, W = 3, 16, 16
    HW = H * W
    g = torch.Generator().manual_seed(123)
    codes = torch.tensor([0, 1, 2, 4, 8, 16, 32, 64, 128], dtype=torch.uint8)
    fd = codes[torch.randint(0, len(codes), (B, H, W), generator=g)]
    upa = torch.empty((B, H, W)).uniform_(0.0, 500.0, generator=g)

    graph = builder.build_graph(fd, upa=upa)
    src = graph.edge_index[0]
    dst = graph.edge_index[1]

    assert graph.num_edges > 0
    # Zero self-loops
    assert bool((src != dst).all())
    # Strict batch isolation (src and dst in same chip)
    assert bool(((src // HW) == (dst // HW)).all())
    # Strict bounds
    assert int(src.min()) >= 0 and int(src.max()) < B * HW
    assert int(dst.min()) >= 0 and int(dst.max()) < B * HW
    # Every node has D8 out-degree <= 1
    out_deg_counts = torch.bincount(src, minlength=B * HW)
    assert int(out_deg_counts.max()) <= 1

    # Row-normalization check for A_down and A_up
    ones = torch.ones((B * HW, 1), dtype=torch.float32)
    down_row_sums = torch.sparse.mm(graph.A_down, ones).squeeze(1)
    up_row_sums = torch.sparse.mm(graph.A_up, ones).squeeze(1)

    has_in = down_row_sums > 0
    has_out = up_row_sums > 0
    assert torch.allclose(down_row_sums[has_in], torch.ones_like(down_row_sums[has_in]), atol=1e-5)
    assert torch.allclose(up_row_sums[has_out], torch.ones_like(up_row_sums[has_out]), atol=1e-5)
    assert torch.isfinite(graph.A_down.values()).all()
    assert bool((graph.A_down.values() >= 0).all())


def test_d8_geometric_augmentation_equivariance():
    """Verify flipping/rotating an elevation ramp + D8 grid preserves 100% downhill flow."""
    H, W = 16, 16
    r = torch.arange(H, dtype=torch.float32).view(H, 1).expand(H, W)
    c = torch.arange(W, dtype=torch.float32).view(1, W).expand(H, W)
    # Slopes strictly Southeast (+1, +1) -> D8 code 2 everywhere
    elev = 100.0 - 2.0 * r - 1.5 * c
    fd = torch.full((H, W), 2, dtype=torch.uint8)

    builder = DirectedHydroGraphBuilder()
    for hflip in (False, True):
        for vflip in (False, True):
            for rot90_k in (0, 1, 2, 3):
                e_t = elev
                if hflip:
                    e_t = torch.flip(e_t, dims=(-1,))
                if vflip:
                    e_t = torch.flip(e_t, dims=(-2,))
                if rot90_k > 0:
                    e_t = torch.rot90(e_t, k=rot90_k, dims=(-2, -1))
                fd_t = transform_d8_flow_dir(fd, hflip=hflip, vflip=vflip, rot90_k=rot90_k)

                edge_index, _, _ = builder.build_edges(fd_t)
                assert edge_index.shape[1] == (H - 1) * (W - 1)
                e_flat = e_t.reshape(-1)
                drops = e_flat[edge_index[0]] - e_flat[edge_index[1]]
                assert bool((drops > 3.0).all()), (
                    f"Downhill flow broken for hflip={hflip}, vflip={vflip}, rot90_k={rot90_k}"
                )


def test_hydro_graph_block_multiscale_shape_and_grad():
    """Verify HydroGraphBlock downsamples D8 cleanly and backpropagates gradients."""
    block = HydroGraphBlock(channels=32, num_layers=2)
    feat = torch.randn((2, 32, 16, 16), requires_grad=True)
    batch = _make_synthetic_batch(batch_size=2, height=64, width=64)
    upa = batch["covariates"][:, COVARIATE_IDX["upa_km2"]]

    out, graph = block(feat, flow_dir=batch["flow_dir"], upa=upa)
    assert out.shape == (2, 32, 16, 16)
    assert graph.height == 16 and graph.width == 16
    assert graph.num_edges > 0
    assert torch.isfinite(out).all()

    out.pow(2).mean().backward()
    assert feat.grad is not None and torch.isfinite(feat.grad).all()
    assert float(feat.grad.abs().sum()) > 0.0
    for layer in block.layers:
        assert layer.lin_down.weight.grad is not None and float(layer.lin_down.weight.grad.abs().sum()) > 0.0
        assert layer.lin_up.weight.grad is not None and float(layer.lin_up.weight.grad.abs().sum()) > 0.0


# ---------------------------------------------------------------------------
# 2. Ablation Tensor Shapes & Physical Gate Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["M0", "M1", "M2", "M3"])
def test_all_ablation_models_forward_shapes(mode: str):
    """Verify M0, M1, M2, and M3 produce exact (B, 1, H, W) finite outputs."""
    batch = _make_synthetic_batch(batch_size=2, height=64, width=64)
    model = build_ablation_model(mode=mode, channels=(16, 32, 64, 128), dropout=0.0)
    model.eval()

    with torch.no_grad():
        out = model.forward_batch(batch)

    logits = out["logits"]
    probs = out["probs"]
    assert logits.shape == (2, 1, 64, 64)
    assert probs.shape == (2, 1, 64, 64)
    assert torch.isfinite(logits).all()
    assert float(probs.min()) >= 0.0 and float(probs.max()) <= 1.0

    if mode in ("M2", "M3"):
        assert "opt_gate" in out["diagnostics"]
        assert "lai_transmissivity" in out["diagnostics"]
        assert "arid_susceptibility" in out["diagnostics"]
    if mode == "M3":
        assert int(out["diagnostics"]["graph_s3_edges"]) > 0
        assert int(out["diagnostics"]["graph_bn_edges"]) > 0


def test_water_cloud_lai_gate_and_soil_moisture_gate_physics():
    """Verify monotonic canopy attenuation with LAI and high arid susceptibility on dry uplands."""
    lai_gate = WaterCloudLAIGate(channels=16)
    lai_low = torch.zeros((1, 1, 8, 8))
    lai_mid = torch.full((1, 1, 8, 8), 2.5)
    lai_high = torch.full((1, 1, 8, 8), 6.0)

    t_low = lai_gate.compute_transmissivity(lai_low)
    t_mid = lai_gate.compute_transmissivity(lai_mid)
    t_high = lai_gate.compute_transmissivity(lai_high)

    assert torch.allclose(t_low, torch.ones_like(t_low), atol=1e-6)
    assert t_low.detach().mean().item() > t_mid.detach().mean().item() > t_high.detach().mean().item() > 0.0

    sm_gate = AntecedentSoilMoistureGate(channels=16)
    alpha_arid = sm_gate.compute_arid_susceptibility(
        sm_pct=torch.full((1, 1, 8, 8), 0.05),
        hand=torch.full((1, 1, 8, 8), 30.0),
    )
    alpha_humid = sm_gate.compute_arid_susceptibility(
        sm_pct=torch.full((1, 1, 8, 8), 0.80),
        hand=torch.full((1, 1, 8, 8), 1.0),
    )
    assert alpha_arid.detach().mean().item() > 0.85
    assert alpha_humid.detach().mean().item() < 0.01


# ---------------------------------------------------------------------------
# 3. Missing-Modality Invariance Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["M0", "M2", "M3"])
def test_missing_modality_invariance_exact(mode: str):
    """Verify exact invariance between s2=None, s2_valid_mask=0, and s2_cloud_prob=1.0,
    even when masked S2 contains arbitrary large noise, plus per-sample mixed-batch invariance."""
    torch.manual_seed(7)
    batch = _make_synthetic_batch(batch_size=2, height=64, width=64)
    model = build_ablation_model(mode=mode, channels=(16, 32, 64, 128), dropout=0.0)
    model.eval()

    garbage_s2 = torch.randn_like(batch["s2"]) * 50.0 + 10.0

    with torch.no_grad():
        # Reference: S1-only emergency inference (s2=None)
        out_none = model(
            s1=batch["s1"],
            s2=None,
            covariates=batch["covariates"],
            flow_dir=batch["flow_dir"],
        )

        # Case A: garbage S2 with s2_valid_mask == 0
        out_invalid = model(
            s1=batch["s1"],
            s2=garbage_s2,
            covariates=batch["covariates"],
            flow_dir=batch["flow_dir"],
            s2_valid_mask=torch.zeros_like(batch["s2_valid_mask"]),
            s2_cloud_prob=torch.zeros_like(batch["s2_cloud_prob"]),
        )

        # Case B: garbage S2 with 100% cloud cover (s2_cloud_prob == 1.0)
        out_cloudy = model(
            s1=batch["s1"],
            s2=garbage_s2,
            covariates=batch["covariates"],
            flow_dir=batch["flow_dir"],
            s2_valid_mask=torch.ones_like(batch["s2_valid_mask"]),
            s2_cloud_prob=torch.ones_like(batch["s2_cloud_prob"]),
        )

    assert torch.allclose(out_none["logits"], out_invalid["logits"], atol=1e-6, rtol=0.0)
    assert torch.allclose(out_none["logits"], out_cloudy["logits"], atol=1e-6, rtol=0.0)

    if mode in ("M2", "M3"):
        assert float(out_invalid["diagnostics"]["opt_gate"].abs().max()) == 0.0
        assert float(out_cloudy["diagnostics"]["opt_gate"].abs().max()) == 0.0

        # Mixed batch: sample 0 is clear optical, sample 1 is 100% cloudy with two different garbage tensors
        mixed_cloud = torch.zeros_like(batch["s2_cloud_prob"])
        mixed_cloud[1] = 1.0
        s2_a = batch["s2"].clone()
        s2_b = batch["s2"].clone()
        s2_a[1] = garbage_s2[1]
        s2_b[1] = -garbage_s2[1] * 3.0

        with torch.no_grad():
            out_a = model(
                s1=batch["s1"],
                s2=s2_a,
                covariates=batch["covariates"],
                flow_dir=batch["flow_dir"],
                s2_valid_mask=torch.ones_like(batch["s2_valid_mask"]),
                s2_cloud_prob=mixed_cloud,
            )
            out_b = model(
                s1=batch["s1"],
                s2=s2_b,
                covariates=batch["covariates"],
                flow_dir=batch["flow_dir"],
                s2_valid_mask=torch.ones_like(batch["s2_valid_mask"]),
                s2_cloud_prob=mixed_cloud,
            )

        # Sample 1 (cloudy) must be invariant to garbage S2 AND identical to s2=None
        assert torch.allclose(out_a["logits"][1], out_b["logits"][1], atol=1e-6, rtol=0.0)
        assert torch.allclose(out_a["logits"][1], out_none["logits"][1], atol=1e-6, rtol=0.0)
        # Sample 0 (clear) must actively use optical features (opt_gate > 0)
        assert float(out_a["diagnostics"]["opt_gate"][0].mean()) > 0.01


# ---------------------------------------------------------------------------
# 4. PhysicsFloodLoss Mathematical Verification Tests
# ---------------------------------------------------------------------------


def test_physics_flood_loss_ignore_index_monotonicity_and_arid_suppression():
    """Verify exact behavior of masked BCE+Dice, hydraulic monotonicity, and arid penalty."""
    loss_fn = PhysicsFloodLoss(lambda_mono=0.5, lambda_arid=0.5, tau_elev=0.02)
    batch = _make_synthetic_batch(batch_size=1, height=16, width=16)

    # A. Ignore index (-1) invariance for BCE+Dice
    logits1 = torch.zeros((1, 1, 16, 16), requires_grad=True)
    logits2 = logits1.detach().clone()
    logits2[:, :, :4, :] = 100.0  # mutate only ignored label == -1 strip
    bd1, _, _ = loss_fn.compute_bce_dice(logits1, batch["label"])
    bd2, _, _ = loss_fn.compute_bce_dice(logits2, batch["label"])
    assert torch.isclose(bd1, bd2, atol=1e-6)

    # B. Hydraulic monotonicity: flat terrain flowing East (code=1)
    fd_east = torch.ones((1, 8, 8), dtype=torch.uint8)
    fd_east[:, :, -1] = 0
    flat_elev = torch.full((1, 8, 8), 50.0)
    flat_hand = torch.full((1, 8, 8), 1.0)

    # Monotonically increasing downstream probability (valid physics -> zero loss)
    p_valid = torch.linspace(0.1, 0.9, 8).view(1, 1, 1, 8).expand(1, 1, 8, 8)
    mono_ok, n_edges = loss_fn.compute_monotonicity_loss(p_valid, fd_east, flat_elev, flat_hand)
    assert int(n_edges) == 8 * 7
    assert torch.isclose(mono_ok, torch.tensor(0.0), atol=1e-6)

    # Isolated upstream flood (p_u=0.9) draining into dry pixel (p_v=0.1) -> positive penalty
    p_bad = torch.linspace(0.9, 0.1, 8).view(1, 1, 1, 8).expand(1, 1, 8, 8)
    mono_bad, _ = loss_fn.compute_monotonicity_loss(p_bad, fd_east, flat_elev, flat_hand)
    assert float(mono_bad) > 0.1

    # Steep elevation drop margin reduces monotonicity penalty
    steep_elev = torch.linspace(100.0, 0.0, 8).view(1, 1, 8).expand(1, 8, 8)
    mono_steep, _ = loss_fn.compute_monotonicity_loss(p_bad, fd_east, steep_elev, flat_hand)
    assert float(mono_steep) < float(mono_bad)

    # C. Arid non-runoff suppression: high on dry upland, near-zero on humid floodplain, zero on JRC water
    p_const = torch.full((1, 1, 8, 8), 0.8)
    jrc_none = torch.zeros((1, 8, 8), dtype=torch.uint8)
    jrc_all = torch.ones((1, 8, 8), dtype=torch.uint8)

    arid_dry = loss_fn.compute_arid_penalty(
        p_const, sm_pct=torch.full((1, 8, 8), 0.05), hand=torch.full((1, 8, 8), 30.0), jrc_perm_water=jrc_none
    )
    arid_wet = loss_fn.compute_arid_penalty(
        p_const, sm_pct=torch.full((1, 8, 8), 0.85), hand=torch.full((1, 8, 8), 1.0), jrc_perm_water=jrc_none
    )
    arid_perm_water = loss_fn.compute_arid_penalty(
        p_const, sm_pct=torch.full((1, 8, 8), 0.05), hand=torch.full((1, 8, 8), 30.0), jrc_perm_water=jrc_all
    )
    assert float(arid_dry) > 0.5
    assert float(arid_wet) < 0.01
    assert float(arid_perm_water) == 0.0

    # D. Degenerate all-invalid labels & all-sink flow_dir must remain finite (no NaN)
    all_invalid = torch.full((1, 8, 8), -1, dtype=torch.long)
    all_sink = torch.zeros((1, 8, 8), dtype=torch.uint8)
    cov_small = torch.zeros((1, 7, 8, 8))
    logits_small = torch.zeros((1, 1, 8, 8), requires_grad=True)
    res = loss_fn(logits_small, all_invalid, covariates=cov_small, flow_dir=all_sink)
    assert torch.isfinite(res["total"])
    res["total"].backward()
    assert logits_small.grad is not None and torch.isfinite(logits_small.grad).all()


# ---------------------------------------------------------------------------
# 5. End-to-End Gradient Flow, Real FastCache Chip, and CUDA AMP Verification
# ---------------------------------------------------------------------------


def test_end_to_end_gradient_flow_full_and_s1_only():
    """Verify finite non-zero gradients reach every submodule in M3 under multimodal and S1-only passes."""
    batch = _make_synthetic_batch(batch_size=2, height=64, width=64)
    model = build_ablation_model("M3", channels=(16, 32, 64, 128), dropout=0.0)
    loss_fn = PhysicsFloodLoss(lambda_mono=0.2, lambda_arid=0.2)

    # Full multimodal backward pass
    model.zero_grad()
    out = model.forward_batch(batch)
    losses = loss_fn(
        logits=out["logits"],
        labels=batch["label"],
        covariates=batch["covariates"],
        flow_dir=batch["flow_dir"],
        jrc_perm_water=batch["jrc_perm_water"],
        s1_valid_mask=batch["s1_valid_mask"],
    )
    assert torch.isfinite(losses["total"])
    losses["total"].backward()

    checked_groups = {
        "sar_encoder": False,
        "opt_encoder": False,
        "fusion_gate": False,
        "lai_gate": False,
        "sm_gate": False,
        "hydro_graph": False,
        "decoder_head": False,
    }
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        assert p.grad is not None, f"Missing gradient for parameter: {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite gradient for parameter: {name}"
        gnorm = float(p.grad.abs().sum())
        if "sar_stages" in name and gnorm > 0:
            checked_groups["sar_encoder"] = True
        elif "opt_stages" in name and gnorm > 0:
            checked_groups["opt_encoder"] = True
        elif "fusion_gates" in name and gnorm > 0:
            checked_groups["fusion_gate"] = True
        elif "lai_gates" in name and gnorm > 0:
            checked_groups["lai_gate"] = True
        elif "sm_gates" in name and gnorm > 0:
            checked_groups["sm_gate"] = True
        elif "hydro_graph" in name and gnorm > 0:
            checked_groups["hydro_graph"] = True
        elif "head" in name and gnorm > 0:
            checked_groups["decoder_head"] = True

    for grp, ok in checked_groups.items():
        assert ok, f"Zero gradient flow in submodule group '{grp}'"

    # S1-only emergency backward pass (s2=None)
    model.zero_grad()
    out_s1 = model.forward_batch(batch, force_s1_only=True)
    losses_s1 = loss_fn(
        logits=out_s1["logits"],
        labels=batch["label"],
        covariates=batch["covariates"],
        flow_dir=batch["flow_dir"],
        jrc_perm_water=batch["jrc_perm_water"],
        s1_valid_mask=batch["s1_valid_mask"],
    )
    assert torch.isfinite(losses_s1["total"])
    losses_s1["total"].backward()
    assert model.head[-1].weight.grad is not None and float(model.head[-1].weight.grad.abs().sum()) > 0.0


def test_real_fastcache_512_chip_and_cuda_amp_step():
    """Load real 512x512 Sen1Floods11 chips from fastcache and run a full M3 AMP train step."""
    ds = Sen1Floods11Dataset(split="val", augment=True, ensure_fastcache=False)
    assert len(ds) > 0
    sample0 = ds[0]
    sample1 = ds[1]

    # Verify fastcache path resolution when fastcache exists
    resolved = ds._resolve_chip_path(ds.chip_ids[0])
    assert resolved.exists()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch = {
        k: torch.stack([sample0[k], sample1[k]], dim=0).to(device)
        for k in (
            "s1",
            "s2",
            "covariates",
            "flow_dir",
            "label",
            "jrc_perm_water",
            "s1_valid_mask",
            "s2_valid_mask",
            "s2_cloud_prob",
        )
    }

    model = build_ablation_model("M3", channels=(32, 64, 128, 256), dropout=0.1).to(device)
    loss_fn = PhysicsFloodLoss(lambda_mono=0.2, lambda_arid=0.2).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    optimizer.zero_grad(set_to_none=True)
    with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
        out = model.forward_batch(batch)
        losses = loss_fn(
            logits=out["logits"],
            labels=batch["label"],
            covariates=batch["covariates"],
            flow_dir=batch["flow_dir"],
            jrc_perm_water=batch["jrc_perm_water"],
            s1_valid_mask=batch["s1_valid_mask"],
        )

    assert out["logits"].shape == (2, 1, 512, 512)
    assert torch.isfinite(out["logits"]).all()
    assert torch.isfinite(losses["total"])
    assert int(losses["num_valid_edges"]) > 0

    scaler.scale(losses["total"]).backward()
    scaler.step(optimizer)
    scaler.update()

    # Confirm updated parameters remain completely finite
    for p in model.parameters():
        assert torch.isfinite(p).all()
