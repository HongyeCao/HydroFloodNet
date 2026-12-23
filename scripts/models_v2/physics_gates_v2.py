"""Physically Grounded Microwave Scattering & Land-Cover Gating Modules (Stage V2-2).

Implements:
  1. Deterministic physical input standardization (`prepare_sar_terrain_inputs`, `prepare_optical_inputs`)
     with ZERO batch-dependent statistics (guarantees modality-drop normalization invariance).
  2. `SpecularSandSuppressionGate`: True microwave specular-sand false-positive gate replacing v1's
     coarse `sm_pct < 0.20` rule. Triggers where:
       - pre-flood backscatter was ALREADY specularly low (`s1_pre_vv < -16.5 dB`)
       - backscatter did NOT drop (`|delta_vv| < 1.5 dB`)
       - 10 m WorldCover indicates bare/sparse soil (and NOT permanent water)
       - `HAND > 10 m`
       - modulated by event hydrometeorology (`precip_7d_mm` and antecedent `sm_pct_scalar`)
  3. `CanopyDoubleBounceGate`: Explicit flooded-vegetation double-bounce recognition allowing
     positive backscatter change (`delta_vv > +1.5 dB`) or elevated `VH/VV` ratio to activate
     inundation likelihood under high `NDVI_pre` / tree-cropland canopy at low `HAND`.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .dataset_v2 import COV_V2_IDX, HYDRO_SCALAR_IDX


class LayerNorm2d(nn.Module):
    """Channel-only LayerNorm over dim=1 (zero batch stats AND zero spatial mean-erasure).

    Crucial for flood mapping: unlike GroupNorm (which normalizes across HxW and erases
    absolute water reflectance/backscatter on >90%-water coastal or mega-flood chips),
    LayerNorm2d normalizes strictly per-pixel across channels while preserving 100%
    batch-independence and bit-exact missing-modality invariance.
    """

    def __init__(self, num_channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Fused CUDA LayerNorm kernel over channel dimension (zero intermediate buffers)
        return F.layer_norm(
            x.permute(0, 2, 3, 1),
            (self.weight.shape[0],),
            self.weight,
            self.bias,
            self.eps,
        ).permute(0, 3, 1, 2)


def _group_norm(channels: int, max_groups: int = 8) -> nn.Module:
    return LayerNorm2d(channels)


def prepare_sar_terrain_inputs(
    s1: torch.Tensor,
    covariates_v2: Optional[torch.Tensor] = None,
    use_bitemporal_terrain: bool = True,
    sar_feature_mode: Optional[str] = None,
) -> torch.Tensor:
    """Build deterministic physically standardized SAR (+ optional bi-temporal, terrain, LC) tensor.

    Modes (`sar_feature_mode`, or inferred from `use_bitemporal_terrain`):
      - `"post_only"` (3 ch):          [VV_post, VH_post, VH-VV]
      - `"bitemporal_terrain"` (12 ch): radiometrically incidence-angle normalized (gamma0 @ 38 deg)
                                        [VV_post_g0, VH_post_g0, VH-VV, s1_pre_vv_g0, s1_pre_vh_g0,
                                         delta_vv, delta_vh, delta_pol, rel_elev, slope, hand, upa]
                                        (uses s1_angle strictly via physical cosine gamma0 normalization,
                                        never as a raw stem channel to prevent OOD event-ID shortcuts)
      - `"full_physics"` (17 ch):      bitemporal_terrain + [ndvi_pre, wc_bare, wc_tree, wc_crop, wc_built]
                                        (excludes 2021 static wc_perm_water from raw stem to prevent
                                        temporal label-shift shortcuts; wc_perm_water is used exclusively
                                        inside compute_specular_sand_susceptibility as a non-sand guard)
    """
    mode = sar_feature_mode
    if mode is None:
        mode = "full_physics" if (use_bitemporal_terrain and covariates_v2 is not None) else "post_only"

    vv_post = s1[:, 0:1]
    vh_post = s1[:, 1:2]
    vv_n = ((vv_post + 12.0) / 6.0).clamp(-6.0, 4.0)
    vh_n = ((vh_post + 19.0) / 6.0).clamp(-6.0, 4.0)
    pol_n = (((vh_post - vv_post) + 7.0) / 4.0).clamp(-5.0, 5.0)

    if mode == "post_only" or covariates_v2 is None:
        return torch.cat([vv_n, vh_n, pol_n], dim=1)

    pre_vv = covariates_v2[:, COV_V2_IDX["s1_pre_vv"] : COV_V2_IDX["s1_pre_vv"] + 1]
    pre_vh = covariates_v2[:, COV_V2_IDX["s1_pre_vh"] : COV_V2_IDX["s1_pre_vh"] + 1]
    dvv = covariates_v2[:, COV_V2_IDX["delta_vv"] : COV_V2_IDX["delta_vv"] + 1]
    dvh = covariates_v2[:, COV_V2_IDX["delta_vh"] : COV_V2_IDX["delta_vh"] + 1]
    ang = covariates_v2[:, COV_V2_IDX["s1_angle"] : COV_V2_IDX["s1_angle"] + 1]
    elev = covariates_v2[:, COV_V2_IDX["elevation_m"] : COV_V2_IDX["elevation_m"] + 1]
    slope = covariates_v2[:, COV_V2_IDX["slope_deg"] : COV_V2_IDX["slope_deg"] + 1]
    upa = covariates_v2[:, COV_V2_IDX["upa_km2"] : COV_V2_IDX["upa_km2"] + 1]
    hand = covariates_v2[:, COV_V2_IDX["hand_m"] : COV_V2_IDX["hand_m"] + 1]

    # Physical radiometric incidence-angle normalization (sigma0 -> gamma0 referenced to 38 deg IW mid-swath)
    ang_valid = torch.where(ang > 1.0, ang, torch.full_like(ang, 38.0)).clamp(15.0, 55.0)
    cos_ratio = (torch.cos(torch.deg2rad(ang_valid)) / math.cos(math.radians(38.0))).clamp(min=0.3)
    gamma_corr_db = -10.0 * torch.log10(cos_ratio)

    vv_g0_n = (((vv_post + gamma_corr_db) + 12.0) / 6.0).clamp(-6.0, 4.0)
    vh_g0_n = (((vh_post + gamma_corr_db) + 19.0) / 6.0).clamp(-6.0, 4.0)
    pre_vv_n = (((pre_vv + gamma_corr_db) + 12.0) / 6.0).clamp(-6.0, 4.0)
    pre_vh_n = (((pre_vh + gamma_corr_db) + 19.0) / 6.0).clamp(-6.0, 4.0)
    dvv_n = (dvv / 5.0).clamp(-6.0, 6.0)
    dvh_n = (dvh / 5.0).clamp(-6.0, 6.0)
    dpol_n = ((dvh - dvv) / 4.0).clamp(-6.0, 6.0)

    elev_med = elev.flatten(2).median(dim=-1).values.view(-1, 1, 1, 1)
    rel_elev_n = (torch.asinh((elev - elev_med) / 10.0) / 3.0).clamp(-3.0, 3.0)
    slope_n = (torch.log1p(slope.clamp(min=0.0)) / 3.5).clamp(0.0, 2.0)
    hand_n = (torch.log1p(hand.clamp(min=0.0)) / 4.0).clamp(0.0, 2.5)
    upa_n = (torch.log1p(upa.clamp(min=0.0)) / 10.0).clamp(0.0, 2.0)

    if mode == "bitemporal_terrain":
        return torch.cat(
            [
                vv_g0_n,
                vh_g0_n,
                pol_n,
                pre_vv_n,
                pre_vh_n,
                dvv_n,
                dvh_n,
                dpol_n,
                rel_elev_n,
                slope_n,
                hand_n,
                upa_n,
            ],
            dim=1,
        )

    ndvi = covariates_v2[:, COV_V2_IDX["ndvi_pre"] : COV_V2_IDX["ndvi_pre"] + 1]
    wc_bare = covariates_v2[:, COV_V2_IDX["wc_bare_sparse"] : COV_V2_IDX["wc_bare_sparse"] + 1]
    wc_tree = covariates_v2[:, COV_V2_IDX["wc_tree"] : COV_V2_IDX["wc_tree"] + 1]
    wc_crop = covariates_v2[:, COV_V2_IDX["wc_cropland"] : COV_V2_IDX["wc_cropland"] + 1]
    wc_built = covariates_v2[:, COV_V2_IDX["wc_builtup"] : COV_V2_IDX["wc_builtup"] + 1]

    return torch.cat(
        [
            vv_g0_n,
            vh_g0_n,
            pol_n,
            pre_vv_n,
            pre_vh_n,
            dvv_n,
            dvh_n,
            dpol_n,
            ndvi.clamp(-1.0, 1.0),
            wc_bare,
            wc_tree,
            wc_crop,
            wc_built,
            rel_elev_n,
            slope_n,
            hand_n,
            upa_n,
        ],
        dim=1,
    )


def prepare_optical_inputs(
    s2: torch.Tensor,
    s2_cloud_prob: Optional[torch.Tensor] = None,
    s2_valid_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build deterministic 16-channel optical input tensor + clear visibility mask in [0, 1].

    Channels (16):
      0..12: 13 S2 TOA bands scaled cleanly around typical reflectance
      13:    MNDWI = (B3 - B11) / (B3 + B11 + 1e-4)
      14:    NDWI  = (B3 - B8)  / (B3 + B8  + 1e-4)
      15:    clear_visibility = s2_valid_mask * (1 - s2_cloud_prob) in [0, 1]
    """
    B, _, H, W = s2.shape
    device, dtype = s2.device, s2.dtype

    if s2_valid_mask is None:
        valid = (s2.abs().sum(dim=1, keepdim=True) > 1e-6).to(dtype)
    else:
        valid = s2_valid_mask.to(dtype)
        if valid.ndim == 3:
            valid = valid.unsqueeze(1)

    if s2_cloud_prob is None:
        cloud = (1.0 - valid).clamp(0.0, 1.0)
    else:
        cloud = s2_cloud_prob.to(dtype)
        if cloud.ndim == 3:
            cloud = cloud.unsqueeze(1)
        cloud = cloud.clamp(0.0, 1.0)

    clear_vis = (valid * (1.0 - cloud)).clamp(0.0, 1.0)

    # Zero out completely invalid pixels cleanly before computing spectral ratios
    s2_masked = s2 * valid
    b3 = s2_masked[:, 2:3]
    b8 = s2_masked[:, 7:8]
    b11 = s2_masked[:, 11:12]
    mndwi = ((b3 - b11) / (b3 + b11 + 1e-4)).clamp(-1.0, 1.0) * valid
    ndwi = ((b3 - b8) / (b3 + b8 + 1e-4)).clamp(-1.0, 1.0) * valid

    s2_scaled = (s2_masked * 3.0).clamp(0.0, 4.0)
    opt_in = torch.cat([s2_scaled, mndwi, ndwi, clear_vis], dim=1)
    return opt_in, clear_vis


def compute_specular_sand_susceptibility(
    covariates_v2: torch.Tensor,
    hydro_scalars: Optional[torch.Tensor] = None,
    jrc_perm_water: Optional[torch.Tensor] = None,
    pre_vv_thresh: float = -16.5,
    delta_vv_tol: float = 1.5,
    hand_thresh: float = 10.0,
) -> torch.Tensor:
    """Compute physically grounded specular-sand false-positive susceptibility map S_sand in [0, 1].

    High ONLY when ALL microwave & geomorphic conditions hold:
      1. Pre-flood dry baseline was ALREADY specularly dark (`s1_pre_vv < -16.5 dB`)
      2. Backscatter did NOT drop (nor double-bounce): `|delta_vv| < 1.5 dB`
      3. 10 m WorldCover bare/sparse soil (with soft low-NDVI support) and NOT permanent water
      4. Upland above drainage (`HAND > 10 m`)
      5. Modulated by event hydrometeorology (`precip_7d_mm` and antecedent `sm_pct_scalar`)
    """
    pre_vv = covariates_v2[:, COV_V2_IDX["s1_pre_vv"] : COV_V2_IDX["s1_pre_vv"] + 1]
    dvv = covariates_v2[:, COV_V2_IDX["delta_vv"] : COV_V2_IDX["delta_vv"] + 1]
    ndvi = covariates_v2[:, COV_V2_IDX["ndvi_pre"] : COV_V2_IDX["ndvi_pre"] + 1]
    wc_bare = covariates_v2[:, COV_V2_IDX["wc_bare_sparse"] : COV_V2_IDX["wc_bare_sparse"] + 1]
    wc_perm = covariates_v2[:, COV_V2_IDX["wc_perm_water"] : COV_V2_IDX["wc_perm_water"] + 1]
    hand = covariates_v2[:, COV_V2_IDX["hand_m"] : COV_V2_IDX["hand_m"] + 1]

    # 1. Pre-flood already specularly dark (smooth transition around -16.5 dB)
    p_dark_pre = torch.sigmoid((pre_vv_thresh - pre_vv) / 1.5)

    # 2. No significant backscatter change: |delta_vv| < 1.5 dB
    p_no_change = torch.sigmoid((delta_vv_tol - dvv.abs()) / 0.6)

    # 3. Bare/sparse non-permanent-water land cover
    not_perm = (1.0 - wc_perm).clamp(0.0, 1.0)
    if jrc_perm_water is not None:
        jrc_f = jrc_perm_water.to(pre_vv.dtype)
        if jrc_f.ndim == 3:
            jrc_f = jrc_f.unsqueeze(1)
        not_perm = not_perm * (1.0 - jrc_f).clamp(0.0, 1.0)
    # Full weight on WorldCover bare/sparse (class 60), soft weight on extremely low-NDVI arid ground
    p_bare = (wc_bare + 0.25 * (1.0 - wc_bare) * torch.sigmoid((0.12 - ndvi) / 0.04)) * not_perm

    # 4. Upland HAND > 10 m
    p_upland = torch.sigmoid((hand - hand_thresh) / 3.0)

    # 5. Event hydrometeorology modulation (basin/event scalars)
    if hydro_scalars is not None:
        precip_7d = hydro_scalars[:, HYDRO_SCALAR_IDX["precip_7d_mm"]].view(-1, 1, 1, 1)
        sm_pct = hydro_scalars[:, HYDRO_SCALAR_IDX["sm_pct_scalar"]].view(-1, 1, 1, 1).clamp(0.0, 1.0)
        # Drier storm + drier antecedent SM amplifies sand-FP suppression; retains >= 0.40 floor on upland dunes
        dry_storm = torch.sigmoid((60.0 - precip_7d) / 25.0)
        dry_sm = 1.0 - 0.5 * sm_pct
        m_hydro = (0.40 + 0.60 * dry_storm * dry_sm).clamp(0.40, 1.0)
    else:
        m_hydro = 1.0

    return (p_dark_pre * p_no_change * p_bare * p_upland * m_hydro).clamp(0.0, 1.0)


def compute_canopy_double_bounce_prior(
    s1: torch.Tensor,
    covariates_v2: torch.Tensor,
    delta_vv_boost_thresh: float = 1.5,
    hand_low_thresh: float = 8.0,
) -> torch.Tensor:
    """Compute physically grounded flooded-vegetation double-bounce indicator D_canopy in [0, 1].

    Activates where:
      1. Canopy/cropland vegetation is present (`wc_tree`, `wc_cropland`, or `ndvi_pre > 0.35`)
      2. Low floodplain topographic position (`HAND < 8 m`)
      3. Positive VV backscatter jump (`delta_vv > +1.5 dB`) OR elevated VH/VV ratio with positive `delta_vv`
    """
    vv_post = s1[:, 0:1]
    vh_post = s1[:, 1:2]
    vh_vv_ratio = vh_post - vv_post  # in dB (typically -8 to -5 dB under flooded canopy vs -10 to -7 dB)

    dvv = covariates_v2[:, COV_V2_IDX["delta_vv"] : COV_V2_IDX["delta_vv"] + 1]
    ndvi = covariates_v2[:, COV_V2_IDX["ndvi_pre"] : COV_V2_IDX["ndvi_pre"] + 1]
    wc_tree = covariates_v2[:, COV_V2_IDX["wc_tree"] : COV_V2_IDX["wc_tree"] + 1]
    wc_crop = covariates_v2[:, COV_V2_IDX["wc_cropland"] : COV_V2_IDX["wc_cropland"] + 1]
    wc_built = covariates_v2[:, COV_V2_IDX["wc_builtup"] : COV_V2_IDX["wc_builtup"] + 1]
    hand = covariates_v2[:, COV_V2_IDX["hand_m"] : COV_V2_IDX["hand_m"] + 1]

    # Exclude urban double-bounce (built-up) so this gate specifically targets vegetated floodplains
    not_urban = (1.0 - wc_built).clamp(0.0, 1.0)
    p_veg = (wc_tree + 0.85 * wc_crop + 0.45 * torch.sigmoid((ndvi - 0.35) / 0.10)).clamp(0.0, 1.0) * not_urban
    p_low_hand = torch.sigmoid((hand_low_thresh - hand) / 2.5)

    p_vv_rise = torch.sigmoid((dvv - delta_vv_boost_thresh) / 0.8)
    p_pol_elev = torch.sigmoid((vh_vv_ratio - (-6.0)) / 1.2) * torch.sigmoid((dvv - 0.5) / 0.8)
    p_db = torch.maximum(p_vv_rise, p_pol_elev)

    return (p_veg * p_low_hand * p_db).clamp(0.0, 1.0)


class MicrowavePhysicsGatingBlock(nn.Module):
    """Joint Specular-Sand Suppression & Canopy Double-Bounce FiLM + Logit Prior Module.

    Operates cleanly at decoder resolution using strictly GroupNorm (zero BatchNorm drift):
      - Modulates decoded SAR+Terrain features via FiLM (scale & shift) conditioned on
        `[S_sand, D_canopy, delta_vv, delta_vh, ndvi_pre, log1p(hand_m), precip_norm, sm_pct]`.
      - Produces a bounded, physically signed residual logit prior:
        `logit_bias = +w_db * D_canopy - w_sand * S_sand`
        where `w_db >= 0` and `w_sand >= 0` are learnable non-negative physical weights.
    """

    def __init__(self, feat_channels: int):
        super().__init__()
        self.feat_channels = int(feat_channels)
        # 8 physical conditioning channels:
        # [S_sand, D_canopy, dvv_n, dvh_n, ndvi_pre, hand_n, precip_n, sm_pct]
        self.cond_net = nn.Sequential(
            nn.Conv2d(8, feat_channels, kernel_size=3, padding=1, bias=False),
            _group_norm(feat_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(feat_channels, feat_channels * 2, kernel_size=1),
        )
        # Zero-init FiLM head so at epoch 0 it acts as identity on pretrained backbone features
        nn.init.zeros_(self.cond_net[-1].weight)
        nn.init.zeros_(self.cond_net[-1].bias)

        # Learnable non-negative physical prior strengths (softplus-parameterized, small init)
        self.raw_w_sand = nn.Parameter(torch.tensor(-1.5))   # softplus(-1.5) ≈ 0.20 (suppresses upland sand)
        self.raw_w_db = nn.Parameter(torch.tensor(-1.5))     # softplus(-1.5) ≈ 0.20 (boosts flooded canopy)

    def forward(
        self,
        feat: torch.Tensor,
        s1: torch.Tensor,
        covariates_v2: torch.Tensor,
        hydro_scalars: Optional[torch.Tensor] = None,
        jrc_perm_water: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """Modulate feature map and compute signed physical logit bias.

        Returns:
            gated_feat: (B, C, Hf, Wf)
            logit_bias: (B, 1, H, W) at full input resolution
            diagnostics: dict containing `s_sand` (B,1,H,W), `d_canopy` (B,1,H,W), weights
        """
        B, _, H, W = s1.shape
        Hf, Wf = feat.shape[-2:]

        s_sand = compute_specular_sand_susceptibility(
            covariates_v2=covariates_v2,
            hydro_scalars=hydro_scalars,
            jrc_perm_water=jrc_perm_water,
        )
        d_canopy = compute_canopy_double_bounce_prior(s1=s1, covariates_v2=covariates_v2)

        dvv_n = (covariates_v2[:, COV_V2_IDX["delta_vv"] : COV_V2_IDX["delta_vv"] + 1] / 5.0).clamp(-6.0, 6.0)
        dvh_n = (covariates_v2[:, COV_V2_IDX["delta_vh"] : COV_V2_IDX["delta_vh"] + 1] / 5.0).clamp(-6.0, 6.0)
        ndvi = covariates_v2[:, COV_V2_IDX["ndvi_pre"] : COV_V2_IDX["ndvi_pre"] + 1].clamp(-1.0, 1.0)
        hand_n = (torch.log1p(covariates_v2[:, COV_V2_IDX["hand_m"] : COV_V2_IDX["hand_m"] + 1].clamp(min=0.0)) / 4.0).clamp(0.0, 2.5)

        if hydro_scalars is not None:
            precip_n = (torch.log1p(hydro_scalars[:, HYDRO_SCALAR_IDX["precip_7d_mm"]].clamp(min=0.0)) / 5.0).view(B, 1, 1, 1).expand(B, 1, H, W)
            sm_pct = hydro_scalars[:, HYDRO_SCALAR_IDX["sm_pct_scalar"]].clamp(0.0, 1.0).view(B, 1, 1, 1).expand(B, 1, H, W)
        else:
            precip_n = torch.full((B, 1, H, W), 0.5, device=feat.device, dtype=feat.dtype)
            sm_pct = torch.full((B, 1, H, W), 0.5, device=feat.device, dtype=feat.dtype)

        cond_full = torch.cat([s_sand, d_canopy, dvv_n, dvh_n, ndvi, hand_n, precip_n, sm_pct], dim=1)
        if (Hf, Wf) != (H, W):
            cond = F.interpolate(cond_full, size=(Hf, Wf), mode="bilinear", align_corners=False)
        else:
            cond = cond_full

        gamma_beta = self.cond_net(cond)
        gamma, beta = gamma_beta.chunk(2, dim=1)
        gated_feat = feat * (1.0 + 0.5 * torch.tanh(gamma)) + beta

        w_sand = F.softplus(self.raw_w_sand)
        w_db = F.softplus(self.raw_w_db)
        # Physically signed bias: suppresses upland specular sand & encourages flooded canopy double-bounce
        logit_bias = (w_db * d_canopy - w_sand * s_sand).clamp(-4.0, 4.0)

        diagnostics = {
            "s_sand": s_sand,
            "d_canopy": d_canopy,
            "w_sand": w_sand.detach(),
            "w_db": w_db.detach(),
        }
        return gated_feat, logit_bias, diagnostics
