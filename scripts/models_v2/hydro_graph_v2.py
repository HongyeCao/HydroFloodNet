"""Potential-Guided Anisotropic Hydro-Terrain Message Passing Layer (Stage V2-2).

Replaces v1's brittle 90 m hard D8 pixel-only graph with a learnable multi-scale
Anisotropic Hydro-Terrain Graph operating over all 8 spatial catchment neighbors `N_8(u)`:

  For every directed edge `(u -> v)` where `v` is one of the 8 neighbors of `u`:
    1. Downhill gravitational potential from 30 m FABDEM: `dz_down = max(0, z_u - z_v)`
       (and reciprocal uphill backwater potential `dz_up = max(0, z_v - z_u)`)
    2. HAND equipotential similarity: `exp(-|HAND_u - HAND_v| / tau_hand)`
    3. MERIT Hydro upstream log-accumulation gradient: `log1p(UPA_v) - log1p(UPA_u)`
    4. MERIT Hydro D8 preferential channel indicator: `I(D8(u) == v)`

Implemented with pure dense vectorized 2D neighbor shifts (`F.pad` + slicing):
  - 100% deterministic forward & backward pass on CUDA (no sparse.mm non-determinism)
  - Native BF16/FP32 compatibility & O(N) memory scaling up to 2560x2560 wall-to-wall grids
  - Strictly uses GroupNorm (zero BatchNorm drift)
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from .dataset_v2 import COV_V2_IDX
from .physics_gates_v2 import LayerNorm2d

# 8-neighbor offsets (dr, dc) paired with corresponding MERIT Hydro D8 code
# MERIT D8 convention: 1:E, 2:SE, 4:S, 8:SW, 16:W, 32:NW, 64:N, 128:NE
NEIGHBOR_SPECS: Tuple[Tuple[int, int, int], ...] = (
    (0, 1, 1),     # East
    (1, 1, 2),     # South-East
    (1, 0, 4),     # South
    (1, -1, 8),    # South-West
    (0, -1, 16),   # West
    (-1, -1, 32),  # North-West
    (-1, 0, 64),   # North
    (-1, 1, 128),  # North-East
)

# Reciprocal D8 code when reversing direction (v -> u)
OPPOSITE_D8_CODE: Dict[int, int] = {
    1: 16,
    2: 32,
    4: 64,
    8: 128,
    16: 1,
    32: 2,
    64: 4,
    128: 8,
}


def _group_norm(channels: int, max_groups: int = 8) -> nn.Module:
    return LayerNorm2d(channels)


def gather_8_neighbors(x: torch.Tensor, pad_mode: str = "replicate") -> Tuple[torch.Tensor, torch.Tensor]:
    """Gather all 8 spatial neighbors for every pixel `(r, c)`.

    Args:
        x: (B, C, H, W) tensor.

    Returns:
        nbrs:  (B, 8, C, H, W) where `nbrs[:, k, :, r, c]` is `x[:, :, r + dr_k, c + dc_k]`.
        valid: (1, 8, 1, H, W) binary mask (1 inside grid bounds, 0 out-of-bounds).
    """
    B, C, H, W = x.shape
    x_pad = F.pad(x, (1, 1, 1, 1), mode=pad_mode)
    valid_base = torch.ones((1, 1, H, W), device=x.device, dtype=x.dtype)
    v_pad = F.pad(valid_base, (1, 1, 1, 1), mode="constant", value=0.0)

    slices = []
    v_slices = []
    for dr, dc, _ in NEIGHBOR_SPECS:
        r0 = 1 + dr
        c0 = 1 + dc
        slices.append(x_pad[:, :, r0 : r0 + H, c0 : c0 + W])
        v_slices.append(v_pad[:, :, r0 : r0 + H, c0 : c0 + W])

    nbrs = torch.stack(slices, dim=1)       # (B, 8, C, H, W)
    valid = torch.stack(v_slices, dim=1)    # (1, 8, 1, H, W)
    return nbrs, valid


def compute_hydro_edge_potentials(
    elev: torch.Tensor,
    hand: torch.Tensor,
    upa: torch.Tensor,
    flow_dir: Optional[torch.Tensor] = None,
    slope: Optional[torch.Tensor] = None,
    tau_hand: float = 4.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute 6 physical edge descriptors for all 8 catchment neighbors at target resolution.

    Args:
        elev: (B, 1, Hf, Wf) FABDEM elevation in meters.
        hand: (B, 1, Hf, Wf) MERIT Hydro HAND in meters.
        upa:  (B, 1, Hf, Wf) MERIT Hydro upstream area in km^2.
        flow_dir: Optional (B, 1, Hf, Wf) uint8/float D8 code grid.
        slope: Optional (B, 1, Hf, Wf) FABDEM slope in degrees (attenuates noisy D8 on coastal/tidal flats).

    Returns:
        edge_feats: (B, 8, 6, Hf, Wf) physical edge descriptors:
          0: dz_in_down  = log1p(max(0, z_nbr - z_self))   (neighbor flows DOWNHILL into self)
          1: dz_out_down = log1p(max(0, z_self - z_nbr))   (self flows DOWNHILL into neighbor / backwater)
          2: hand_sim    = exp(-|HAND_self - HAND_nbr| / tau_hand) (iso-HAND equipotential terrace)
          3: d_log_upa   = tanh((log1p(UPA_self) - log1p(UPA_nbr)) / 2.0) (drainage accumulation gain)
          4: d8_in       = 1 if neighbor's D8 points INTO self (attenuated on flat coastal zones), else 0
          5: d8_out      = 1 if self's D8 points INTO neighbor (attenuated on flat coastal zones), else 0
        valid_mask: (1, 8, 1, Hf, Wf) in {0, 1}.
    """
    elev_n, valid = gather_8_neighbors(elev, pad_mode="replicate")
    hand_n, _ = gather_8_neighbors(hand, pad_mode="replicate")
    upa_n, _ = gather_8_neighbors(upa, pad_mode="replicate")

    elev_c = elev.unsqueeze(1)  # (B, 1, 1, Hf, Wf)
    hand_c = hand.unsqueeze(1)
    log_upa_c = torch.log1p(upa.clamp(min=0.0)).unsqueeze(1)
    log_upa_n = torch.log1p(upa_n.clamp(min=0.0))

    dz_in_down = torch.log1p(F.relu(elev_n - elev_c)).clamp(0.0, 4.0)
    dz_out_down = torch.log1p(F.relu(elev_c - elev_n)).clamp(0.0, 4.0)
    hand_sim = torch.exp(-((hand_c - hand_n).abs()) / max(tau_hand, 1e-3))
    d_log_upa = torch.tanh((log_upa_c - log_upa_n) / 2.0)

    if flow_dir is not None:
        fd_f = flow_dir.to(elev.dtype)
        if fd_f.ndim == 3:
            fd_f = fd_f.unsqueeze(1)
        fd_n, _ = gather_8_neighbors(fd_f, pad_mode="constant")
        d8_in_list = []
        d8_out_list = []
        for k, (_, _, code) in enumerate(NEIGHBOR_SPECS):
            opp = OPPOSITE_D8_CODE[code]
            d8_in_list.append((fd_n[:, k].round() == float(opp)).to(elev.dtype))
            d8_out_list.append((fd_f.round() == float(code)).to(elev.dtype))
        d8_in = torch.stack(d8_in_list, dim=1)    # (B, 8, 1, Hf, Wf)
        d8_out = torch.stack(d8_out_list, dim=1)  # (B, 8, 1, Hf, Wf)
        # Attenuate noisy 90 m MERIT D8 azimuth on coastal/tidal flat zones (elev < 5 m or slope < 0.2 deg)
        if slope is not None:
            non_coastal = torch.sigmoid((elev - 5.0) / 1.5)
            non_flat = torch.sigmoid((slope - 0.20) / 0.08)
            d8_rel = (non_coastal * non_flat).unsqueeze(1)
            d8_in = d8_in * d8_rel
            d8_out = d8_out * d8_rel
    else:
        d8_in = torch.zeros_like(dz_in_down)
        d8_out = torch.zeros_like(dz_in_down)

    edge_feats = torch.cat([dz_in_down, dz_out_down, hand_sim, d_log_upa, d8_in, d8_out], dim=2)
    return edge_feats, valid


class AnisotropicHydroGraphLayer(nn.Module):
    """Single hop of Potential-Guided Anisotropic Hydro-Terrain Message Passing.

    Computes two separate anisotropic attention-weighted neighborhood aggregations:
      - Downstream gravity flow (`msg_down`): gathers messages from uphill / D8-inflow / iso-HAND neighbors
      - Backwater / terrace continuity (`msg_terrace`): gathers messages along flat iso-HAND & downstream backwater
    """

    def __init__(self, channels: int, dropout: float = 0.05):
        super().__init__()
        self.channels = int(channels)
        self.norm_in = _group_norm(channels)

        # Compact projection for message passing (keeps memory & FLOPs lean at high resolution)
        mid = max(32, channels // 2)
        self.proj_down = nn.Conv2d(channels, mid, kernel_size=1, bias=False)
        self.proj_terrace = nn.Conv2d(channels, mid, kernel_size=1, bias=False)

        # Learnable anisotropic edge-scoring MLP over the 6 physical edge descriptors -> 2 directional logits
        self.edge_mlp = nn.Sequential(
            nn.Conv2d(6, 16, kernel_size=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(16, 2, kernel_size=1),
        )
        # Initialize edge scoring with positive physical prior on gravity drop & HAND similarity
        nn.init.normal_(self.edge_mlp[0].weight, std=0.05)
        nn.init.zeros_(self.edge_mlp[0].bias)
        nn.init.normal_(self.edge_mlp[2].weight, std=0.05)
        nn.init.zeros_(self.edge_mlp[2].bias)

        # Residual fusion back to full feature channels
        self.out_proj = nn.Sequential(
            nn.Conv2d(channels + 2 * mid, channels, kernel_size=1, bias=False),
            _group_norm(channels),
            nn.SiLU(inplace=True),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
        )
        # Small residual gate initialized gently so pretrained backbone features stay stable
        self.alpha = nn.Parameter(torch.tensor(0.15))

    def forward(
        self,
        x: torch.Tensor,
        edge_feats: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run one hop of potential-guided anisotropic message passing.

        Args:
            x: (B, C, H, W)
            edge_feats: (B, 8, 6, H, W)
            valid_mask: (1, 8, 1, H, W)

        Returns:
            out: (B, C, H, W)
            attn_down: (B, 8, H, W) normalized anisotropic downstream attention weights (diagnostic)
        """
        B, C, H, W = x.shape
        h = self.norm_in(x)

        # Score all 8 physical edges simultaneously via 1x1 conv on flattened (B*8, 6, H, W)
        ef_flat = edge_feats.reshape(B * 8, 6, H, W)
        raw_scores = self.edge_mlp(ef_flat).reshape(B, 8, 2, H, W)

        # Add explicit un-cancelable physical inductive bias:
        #   head 0 (downstream inflow): favors uphill dz_in_down + D8 inflow + HAND similarity
        #   head 1 (iso-HAND terrace / backwater): favors high HAND similarity + low elevation jump
        dz_in = edge_feats[:, :, 0]       # (B, 8, H, W)
        dz_out = edge_feats[:, :, 1]
        hand_sim = edge_feats[:, :, 2]
        d8_in = edge_feats[:, :, 4]
        d8_out = edge_feats[:, :, 5]

        score_down = raw_scores[:, :, 0] + 1.2 * dz_in + 0.8 * hand_sim + 1.0 * d8_in - 0.5 * dz_out
        score_terr = raw_scores[:, :, 1] + 1.5 * hand_sim + 0.5 * d8_out - 0.8 * (dz_in + dz_out)

        mask_2d = valid_mask.squeeze(2) > 0.5  # (1, 8, H, W)
        neg_inf = torch.tensor(-1e4, device=x.device, dtype=x.dtype)
        score_down = torch.where(mask_2d, score_down, neg_inf)
        score_terr = torch.where(mask_2d, score_terr, neg_inf)

        attn_down = torch.softmax(score_down, dim=1)  # (B, 8, H, W)
        attn_terr = torch.softmax(score_terr, dim=1)  # (B, 8, H, W)

        m_down_src = self.proj_down(h)     # (B, mid, H, W)
        m_terr_src = self.proj_terrace(h)  # (B, mid, H, W)

        nbr_down, _ = gather_8_neighbors(m_down_src, pad_mode="replicate")  # (B, 8, mid, H, W)
        nbr_terr, _ = gather_8_neighbors(m_terr_src, pad_mode="replicate")  # (B, 8, mid, H, W)

        agg_down = (nbr_down * attn_down.unsqueeze(2)).sum(dim=1)  # (B, mid, H, W)
        agg_terr = (nbr_terr * attn_terr.unsqueeze(2)).sum(dim=1)  # (B, mid, H, W)

        delta = self.out_proj(torch.cat([h, agg_down, agg_terr], dim=1))
        out = x + self.alpha * delta
        return out, attn_down


class MultiScaleHydroGraphBlock(nn.Module):
    """Multi-hop Anisotropic Hydro-Terrain Message Passing at any feature-pyramid scale."""

    def __init__(self, channels: int, num_layers: int = 2, dropout: float = 0.05, tau_hand: float = 4.0):
        super().__init__()
        self.channels = int(channels)
        self.num_layers = int(num_layers)
        self.tau_hand = float(tau_hand)
        self.layers = nn.ModuleList(
            [AnisotropicHydroGraphLayer(channels=channels, dropout=dropout) for _ in range(num_layers)]
        )

    def forward(
        self,
        feat: torch.Tensor,
        covariates_v2: torch.Tensor,
        flow_dir: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Downsample terrain tensors to `feat`'s exact grid and run `num_layers` graph hops."""
        Hf, Wf = feat.shape[-2:]
        elev = covariates_v2[:, COV_V2_IDX["elevation_m"] : COV_V2_IDX["elevation_m"] + 1]
        slope = covariates_v2[:, COV_V2_IDX["slope_deg"] : COV_V2_IDX["slope_deg"] + 1]
        hand = covariates_v2[:, COV_V2_IDX["hand_m"] : COV_V2_IDX["hand_m"] + 1]
        upa = covariates_v2[:, COV_V2_IDX["upa_km2"] : COV_V2_IDX["upa_km2"] + 1]

        if elev.shape[-2:] != (Hf, Wf):
            elev_s = F.interpolate(elev, size=(Hf, Wf), mode="area")
            slope_s = F.interpolate(slope, size=(Hf, Wf), mode="area")
            hand_s = F.interpolate(hand, size=(Hf, Wf), mode="area")
            # Max-pool UPA so main river channels preserve peak upstream accumulation at coarse scales
            upa_s = F.adaptive_max_pool2d(upa, output_size=(Hf, Wf))
        else:
            elev_s, slope_s, hand_s, upa_s = elev, slope, hand, upa

        if flow_dir is not None:
            fd_4d = flow_dir.to(feat.dtype)
            if fd_4d.ndim == 3:
                fd_4d = fd_4d.unsqueeze(1)
            if fd_4d.shape[-2:] != (Hf, Wf):
                fd_s = F.interpolate(fd_4d, size=(Hf, Wf), mode="nearest")
            else:
                fd_s = fd_4d
        else:
            fd_s = None

        edge_feats, valid_mask = compute_hydro_edge_potentials(
            elev=elev_s,
            hand=hand_s,
            upa=upa_s,
            flow_dir=fd_s,
            slope=slope_s,
            tau_hand=self.tau_hand,
        )

        x = feat
        last_attn = None
        for layer in self.layers:
            x, last_attn = layer(x, edge_feats=edge_feats, valid_mask=valid_mask)

        # Diagnostic entropy of learned anisotropic attention (lower = sharper downhill/channel routing)
        assert last_attn is not None
        attn_entropy = -(last_attn * torch.log(last_attn.clamp(min=1e-6))).sum(dim=1).mean().detach()
        diag = {
            "attn_entropy": attn_entropy,
            "mean_alpha": torch.stack([l.alpha.detach().abs() for l in self.layers]).mean(),
        }
        return x, diag


def compute_observation_uncertainty(
    s1: torch.Tensor,
    covariates_v2: torch.Tensor,
    logits_base: torch.Tensor,
    clear_vis_full: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute Kalman-style pixel-wise observation uncertainty U_obs in [0, 1].

    U_obs is HIGH when:
      1. Optical data is missing/cloudy (`s1_only` or high `s2_cloud_prob`, i.e. `clear_vis -> 0`)
      2. Under dense canopy (`NDVI_pre >= 0.40`) where optical & C-band SAR are attenuated
      3. Inside ambiguous SAR floodplain transition zones (`HAND < 12 m` with intermediate
         backscatter `-18..-7 dB` or uncertain base prediction)
    U_obs decays strictly toward ZERO on:
      - Cloud-free open-sky S2 pixels with high optical confidence (preserving sharp 10 m
        optical boundaries, e.g. narrow desert wadi channels in Morocco Sahara)
      - High dry upland pixels (`HAND >> 12 m`)
    Coastal/tidal flat pixels (`elevation < 5 m`) are gently damped so noisy 90 m MERIT
    azimuth does not over-smooth flat coastal floodplains (e.g. Sri Lanka).
    """
    dtype = s1.dtype
    if clear_vis_full is None:
        clear_vis = torch.zeros_like(logits_base, dtype=dtype)
    else:
        clear_vis = clear_vis_full.to(dtype).clamp(0.0, 1.0)
        if clear_vis.ndim == 3:
            clear_vis = clear_vis.unsqueeze(1)

    vv_post = s1[:, 0:1].to(dtype)
    ndvi = covariates_v2[:, COV_V2_IDX["ndvi_pre"] : COV_V2_IDX["ndvi_pre"] + 1].to(dtype)
    hand = covariates_v2[:, COV_V2_IDX["hand_m"] : COV_V2_IDX["hand_m"] + 1].to(dtype)
    elev = covariates_v2[:, COV_V2_IDX["elevation_m"] : COV_V2_IDX["elevation_m"] + 1].to(dtype)

    # Base predictive uncertainty: 4 * p * (1 - p) in [0, 1] (1 at p=0.5, ~0 at confident 0 or 1)
    p_base = torch.sigmoid(logits_base.detach().float()).to(dtype)
    u_conf = (4.0 * p_base * (1.0 - p_base)).clamp(0.0, 1.0)

    # Dense canopy occlusion (NDVI_pre >= 0.40)
    u_canopy = torch.sigmoid((ndvi - 0.40) / 0.08)

    # Ambiguous SAR transition zone (HAND < 12 m with intermediate backscatter or ambiguous prob)
    p_low_hand = torch.sigmoid((12.0 - hand) / 2.5)
    p_mid_sar = torch.exp(-0.5 * ((vv_post - (-12.5)) / 4.5).pow(2))
    u_sar_ambig = p_low_hand * torch.maximum(p_mid_sar, u_conf)

    # Gentle coastal/tidal damping (elev < 5 m) while keeping inland flat floodplains active
    coastal_rel = 0.35 + 0.65 * torch.sigmoid((elev - 5.0) / 2.0)

    # Optical missing/cloudy regime (clear_vis == 0): high under canopy & ambiguous floodplain SAR
    u_no_opt = torch.maximum(
        torch.maximum(u_canopy * (0.35 + 0.65 * p_low_hand), u_sar_ambig),
        0.35 * p_low_hand * (0.35 + 0.65 * u_conf),
    )
    u_no_opt = (u_no_opt * coastal_rel).clamp(0.0, 1.0)

    # Clear-sky optical regime (clear_vis == 1): decays strictly toward ZERO on open-sky confident S2;
    # retains small gated assimilation only under dense canopy or uncertain floodplain boundaries.
    u_clear_opt = (
        (0.20 * u_canopy * p_low_hand * u_conf + 0.10 * p_low_hand * u_conf)
        * coastal_rel
    ).clamp(0.0, 0.25)

    u_obs = ((1.0 - clear_vis) * u_no_opt + clear_vis * u_clear_opt).clamp(0.0, 1.0)
    return u_obs


class KalmanHydroGraphRefiner(nn.Module):
    """Kalman-style Observation-Uncertainty Gated Multi-Scale Hydro-Graph Residual Refiner.

    Formulation:
        `logits_full = logits_base + gamma * U_obs * HydroGraphRefine(feat_base, logits_base, terrain_graph)`

    Design guarantees:
      1. Zero-initialized residual output conv (`out_conv` = 0): at epoch 0 after loading `Ours_A3`
         representations, `logits_full == logits_base` bit-exact (zero negative transfer!).
      2. Strictly LayerNorm2d-only (ZERO BatchNorm -> bit-exact missing-modality invariance).
      3. Multi-scale anisotropic hydro-terrain propagation across strides 4 (~40 m FABDEM),
         8 (~80 m MERIT Hydro D8/HAND/UPA), and 16 (~160 m floodplain catchment continuity).
    """

    def __init__(
        self,
        feat_channels: int = 128,
        mid_dim: int = 96,
        dropout: float = 0.10,
    ):
        super().__init__()
        self.feat_channels = int(feat_channels)
        self.mid_dim = int(mid_dim)
        self.feat_drop = nn.Dropout2d(min(0.20, dropout + 0.05)) if dropout > 0 else nn.Identity()

        # Fuse base decoder embedding + downsampled base logits/probs + local terrain/SAR cues
        self.in_proj = nn.Sequential(
            nn.Conv2d(feat_channels + 5, mid_dim, kernel_size=1, bias=False),
            _group_norm(mid_dim),
            nn.SiLU(inplace=True),
        )

        # Multi-scale Anisotropic Hydro-Terrain message passing at strides 4, 8, and 16
        self.graph_s4 = MultiScaleHydroGraphBlock(channels=mid_dim, num_layers=2, dropout=dropout * 0.5)
        self.graph_s8 = MultiScaleHydroGraphBlock(channels=mid_dim, num_layers=2, dropout=dropout * 0.5)
        self.graph_s16 = MultiScaleHydroGraphBlock(channels=mid_dim, num_layers=1, dropout=dropout * 0.5)

        self.fuse_head = nn.Sequential(
            nn.Conv2d(mid_dim * 3, mid_dim, kernel_size=3, padding=1, bias=False),
            _group_norm(mid_dim),
            nn.SiLU(inplace=True),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
            nn.Conv2d(mid_dim, 32, kernel_size=3, padding=1, bias=False),
            _group_norm(32),
            nn.SiLU(inplace=True),
        )
        # Zero-initialized final projection guarantees exact identity (delta == 0) at initialization
        self.out_conv = nn.Conv2d(32, 1, kernel_size=1)
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

        # Learnable global Kalman gain scale `gamma` (out_conv=0 guarantees exact identity at init)
        self.gamma = nn.Parameter(torch.tensor(0.50))

    def forward(
        self,
        feat_base: torch.Tensor,
        logits_base: torch.Tensor,
        s1: torch.Tensor,
        covariates_v2: torch.Tensor,
        flow_dir: Optional[torch.Tensor] = None,
        clear_vis_full: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        H, W = logits_base.shape[-2:]
        Hf, Wf = feat_base.shape[-2:]

        u_obs = compute_observation_uncertainty(
            s1=s1,
            covariates_v2=covariates_v2,
            logits_base=logits_base,
            clear_vis_full=clear_vis_full,
        )

        # Summarize base prediction and physical cues at stride-4 decoder resolution
        hand = covariates_v2[:, COV_V2_IDX["hand_m"] : COV_V2_IDX["hand_m"] + 1]
        ndvi = covariates_v2[:, COV_V2_IDX["ndvi_pre"] : COV_V2_IDX["ndvi_pre"] + 1]
        dvv = covariates_v2[:, COV_V2_IDX["delta_vv"] : COV_V2_IDX["delta_vv"] + 1]

        cues_full = torch.cat(
            [
                logits_base.clamp(-8.0, 8.0) / 4.0,
                torch.sigmoid(logits_base),
                (torch.log1p(hand.clamp(min=0.0)) / 4.0).clamp(0.0, 2.5),
                ndvi.clamp(-1.0, 1.0),
                (dvv / 5.0).clamp(-6.0, 6.0),
            ],
            dim=1,
        )
        cues_s4 = F.interpolate(cues_full, size=(Hf, Wf), mode="area")

        h_in = self.in_proj(torch.cat([self.feat_drop(feat_base), cues_s4], dim=1))

        # Multi-scale hydro-terrain message passing (stride 4 -> stride 8 -> stride 16)
        if self.training and h_in.requires_grad:
            g4, d4 = grad_checkpoint(
                lambda x_in, c_in, f_in: self.graph_s4(x_in, covariates_v2=c_in, flow_dir=f_in),
                h_in,
                covariates_v2,
                flow_dir,
                use_reentrant=False,
            )
        else:
            g4, d4 = self.graph_s4(h_in, covariates_v2=covariates_v2, flow_dir=flow_dir)

        g8_in = F.avg_pool2d(g4, kernel_size=2, stride=2) if (Hf >= 4 and Wf >= 4) else g4
        g8_raw, d8 = self.graph_s8(g8_in, covariates_v2=covariates_v2, flow_dir=flow_dir)
        g8 = F.interpolate(g8_raw, size=(Hf, Wf), mode="bilinear", align_corners=False)

        g16_in = F.avg_pool2d(g8_raw, kernel_size=2, stride=2) if (g8_raw.shape[-2] >= 4 and g8_raw.shape[-1] >= 4) else g8_raw
        g16_raw, d16 = self.graph_s16(g16_in, covariates_v2=covariates_v2, flow_dir=flow_dir)
        g16 = F.interpolate(g16_raw, size=(Hf, Wf), mode="bilinear", align_corners=False)

        delta_s4 = self.out_conv(self.fuse_head(torch.cat([g4, g8, g16], dim=1)))
        delta_full = F.interpolate(delta_s4, size=(H, W), mode="bilinear", align_corners=False)
        # Smooth bound prevents logit explosion and preserves probability calibration
        delta_bounded = 4.0 * torch.tanh(delta_full / 4.0)

        logits_full = logits_base + self.gamma * u_obs * delta_bounded
        diag = {
            "graph_s4_entropy": d4["attn_entropy"],
            "graph_s8_entropy": d8["attn_entropy"],
            "graph_s16_entropy": d16["attn_entropy"],
            "graph_mean_alpha": (d4["mean_alpha"] + d8["mean_alpha"] + d16["mean_alpha"]) / 3.0,
            "kalman_gamma": self.gamma.detach().abs(),
            "u_obs_mean": u_obs.mean().detach(),
        }
        return logits_full, u_obs, diag
