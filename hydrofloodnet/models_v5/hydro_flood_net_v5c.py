"""Stage V5-3c: M4c_HydroFloodNet_V5 — NESZ-Compensated Arid Dispersion Envelope + Two-Sided Stationary Dry-Land Prior.

Built directly atop frozen `M4b_HydroFloodNet_V5` (frozen `M3` dual encoders, Edge-Adherent 0%-cycle DAG,
2D-rFFT boundary decoder, optical base head, and trained `AsymmetricAsyncHeadV5b`) with ZERO test-set tuning:
  1. NESZ-Compensated VV-Dominant Arid/Playa Invariance Prior (`G_arid_nesz`):
       sigma_max_nesz(b0) = 2.45 + 1.35 * sigmoid((-19.5 - b0) / 1.5)
       Handles Sentinel-1 IW GRD thermal-noise dispersion inflation near the -22 dB NESZ floor on
       invariant hyper-arid sand/playas (A_VV < 1.05 dB, NDVI_pre in [0.005, 0.14], z_VV > -1.9).
  2. Two-Sided Stationary Dry-Land Log-Odds Prior (`G_stat_dry`):
       Cures positive-only training bias on unflooded low-backscatter floodplains while exempting:
         - Negative SAR flood drops (z_VV < -1.20 or z_VH < -1.30 or dVV_harm < -2.2 dB)
         - Wind-roughened flood brightening (z_VV > +1.65 or z_VH > +1.65)
         - Permanent open water (NDVI_pre <= 0.025 or beta0_VV < -17.5 dB)
         - Dense C-band-attenuating canopy (NDVI_pre >= 0.46) & bright vegetated double-bounce (beta0_VV > -12.5 dB)
  3. Exact `(1 - v_opt)` Modulation & Bit-Exact Invariants:
       - Applied with `(1 - clear_vis)`: full strength under `s1_only` / `v_opt = 0` (`max|dlogit| == 0.0` FP32 & BF16),
         smoothly vanishing to `0` under clear-sky optical SWIR (`clear_vis == 1`), while feeding physics-corrected
         `sar_logits_s1` into `AsymmetricAsyncHeadV5b` (`g_async(|dt|=0) == 1.0` bit-exact).
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .dataset_v5 import prepare_v5_optical_inputs
from .hydro_flood_net_v5 import HydroFloodNetV5
from .hydro_flood_net_v5b import AsymmetricAsyncHeadV5b


def compute_v5c_physics_priors_torch(
    beta0_vv: torch.Tensor,
    a_vv: torch.Tensor,
    sigma_tilde_vv: torch.Tensor,
    ndvi_pre: torch.Tensor,
    z_vv: torch.Tensor,
    z_vh: torch.Tensor,
    hand_m: torch.Tensor,
    delta_vv_harm: torch.Tensor,
    log1p_n_obs: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute smooth differentiable `(G_arid_nesz, G_stat_dry)` in `[0, 1]` using 3x3 speckle-averaged fields."""
    def _s3(x: torch.Tensor) -> torch.Tensor:
        return F.avg_pool2d(x.float(), kernel_size=3, stride=1, padding=1)

    b0 = _s3(beta0_vv)
    av = _s3(a_vv)
    sv = _s3(sigma_tilde_vv)
    nd = _s3(ndvi_pre)
    zv = _s3(z_vv)
    zh = _s3(z_vh)
    dvv = _s3(delta_vv_harm)
    hd = hand_m.float()
    nobs = torch.expm1(log1p_n_obs.float()).clamp(min=0.0)

    # 1. NESZ-Compensated VV-Dominant Arid/Playa Invariance Prior
    sig_max_nesz = 2.45 + 1.35 * torch.sigmoid((-19.5 - b0) / 1.5)
    p_bare = torch.sigmoid((nd - 0.005) / 0.015) * torch.sigmoid((0.14 - nd) / 0.03)
    p_upland = torch.sigmoid((-16.0 - b0) / 1.0) * torch.sigmoid((hd - 10.0) / 2.5)
    p_playa = (
        torch.sigmoid((-17.0 - b0) / 1.0)
        * torch.sigmoid((1.05 - av) / 0.25)
        * torch.sigmoid((sig_max_nesz - sv) / 0.35)
    )
    g_arid_nesz = (p_bare * torch.maximum(p_upland, p_playa) * torch.sigmoid((zv + 1.9) / 0.35)).clamp(0.0, 1.0)

    # 2. Two-Sided Stationary Dry-Land Prior (open-to-moderate cover, dark static land regime)
    b_stat = (
        torch.sigmoid((zv + 1.25) / 0.28)
        * torch.sigmoid((1.65 - zv) / 0.35)
        * torch.sigmoid((zh + 1.35) / 0.28)
        * torch.sigmoid((1.65 - zh) / 0.35)
        * torch.sigmoid((dvv + 2.2) / 0.50)
    )
    m_land = (
        torch.sigmoid((nd - 0.025) / 0.015)
        * torch.sigmoid((0.46 - nd) / 0.06)
        * torch.sigmoid((b0 + 17.5) / 1.0)
        * torch.sigmoid((-12.5 - b0) / 0.8)
        * torch.sigmoid((nobs - 5.0) / 2.0)
    )
    g_stat_dry = (b_stat * m_land).clamp(0.0, 1.0)
    return g_arid_nesz, g_stat_dry


class HydroFloodNetV5c(nn.Module):
    """M4c_HydroFloodNet_V5: Frozen M4b weights + NESZ-Compensated Arid & Two-Sided Stationary Dry-Land Priors."""

    def __init__(
        self,
        alpha_arid_phys: float = 7.5,
        alpha_stat_phys: float = 5.5,
        use_arid_nesz: bool = True,
        use_stat_dry: bool = True,
        use_async_head: bool = True,
        pretrained: bool = False,
    ):
        super().__init__()
        self.alpha_arid_phys = float(alpha_arid_phys)
        self.alpha_stat_phys = float(alpha_stat_phys)
        self.use_arid_nesz = bool(use_arid_nesz)
        self.use_stat_dry = bool(use_stat_dry)
        self.use_async_head = bool(use_async_head)

        self.base_m3 = HydroFloodNetV5(
            sar_in_ch=10,
            opt_in_ch=16,
            dec_dim=96,
            use_arid_gate=True,
            dag_mode="edge_adherent",
            use_fft=True,
            use_async=False,
            pretrained=pretrained,
        )
        self.async_head: Optional[AsymmetricAsyncHeadV5b] = AsymmetricAsyncHeadV5b(hidden=64) if self.use_async_head else None

    def load_from_m4b_ckpt(self, m4b_ckpt_path: str) -> None:
        ck = torch.load(m4b_ckpt_path, map_location="cpu", weights_only=False)
        self.load_state_dict(ck["model_state"], strict=True)
        for p in self.parameters():
            p.requires_grad = False

    def forward_batch(
        self,
        batch: Dict[str, Any],
        force_s1_only: bool = False,
        include_teacher: bool = False,
    ) -> Dict[str, Any]:
        x_sar = batch["x_sar"]
        s1_raw = batch["s1"]
        B, _, H, W = x_sar.shape

        # --- 1. Isolated SAR + Harmonic + Edge-Adherent 0%-Cycle DAG + 2D-rFFT Branch ---
        sar_feats = list(self.base_m3.sar_backbone(x_sar))
        sar_hires = self.base_m3.sar_hires(x_sar)
        f_q, f_k = self.base_m3.sar_fpn(sar_feats)
        pre_dag = batch if "dag_soft_assign_9" in batch else None
        assert self.base_m3.hydro_dag is not None and self.base_m3.fft_boundary is not None
        f_cur, dag_info = self.base_m3.hydro_dag(
            feat=f_q,
            s1_raw=s1_raw,
            elev_m=batch["elev_m"],
            hand_m=batch["hand_m"],
            slope_deg=batch["slope_deg"],
            log1p_n_obs=batch["log1p_n_obs"],
            sigma_tilde_vv=batch["sigma_tilde_VV"],
            precomputed_dag=pre_dag,
        )
        f_cur = self.base_m3.fft_boundary(f_cur, f_k)

        sar_h2 = F.interpolate(f_cur, size=sar_hires.shape[-2:], mode="bilinear", align_corners=False)
        sar_dec = self.base_m3.sar_up_fuse(torch.cat([sar_h2, sar_hires], dim=1))
        sar_logits_base = F.interpolate(self.base_m3.sar_head(sar_dec), size=(H, W), mode="bilinear", align_corners=False)

        if self.base_m3.alpha_arid_raw is not None and "S_arid_playa" in batch:
            sar_logits_base = sar_logits_base - F.softplus(self.base_m3.alpha_arid_raw) * batch["S_arid_playa"].to(sar_logits_base.dtype)

        # Compute physics-anchored log-odds prior term (positive = dry-land suppression)
        phys_penalty = torch.zeros_like(sar_logits_base)
        if (self.use_arid_nesz or self.use_stat_dry) and ("beta0_VV" in batch) and ("ndvi_pre" in batch):
            dvv_harm = batch.get("delta_VV_harm")
            if dvv_harm is None:
                # Reconstruct exact dVV_harm from x_sar ch3 (clipped dVV/5.0)
                dvv_harm = x_sar[:, 3:4] * 5.0
            g_arid_nesz, g_stat_dry = compute_v5c_physics_priors_torch(
                beta0_vv=batch["beta0_VV"],
                a_vv=batch["A_VV"],
                sigma_tilde_vv=batch["sigma_tilde_VV"],
                ndvi_pre=batch["ndvi_pre"],
                z_vv=batch["z_VV"],
                z_vh=batch["z_VH"],
                hand_m=batch["hand_m"],
                delta_vv_harm=dvv_harm,
                log1p_n_obs=batch["log1p_n_obs"],
            )
            if self.use_arid_nesz:
                phys_penalty = phys_penalty + self.alpha_arid_phys * g_arid_nesz.to(sar_logits_base.dtype)
            if self.use_stat_dry:
                phys_penalty = phys_penalty + self.alpha_stat_phys * g_stat_dry.to(sar_logits_base.dtype)

        # Full physics-anchored SAR-only logits (active when v_opt == 0 or force_s1_only == True)
        sar_logits_s1 = sar_logits_base - phys_penalty

        # --- 2. Bit-Exact S1-Only Short-Circuit ---
        has_s2 = (not force_s1_only) and (batch.get("s2") is not None)
        if has_s2:
            opt_in, clear_vis = prepare_v5_optical_inputs(
                batch["s2"],
                s2_cloud_prob=batch.get("s2_cloud_prob"),
                s2_valid_mask=batch.get("s2_valid_mask"),
            )
            all_occluded = bool((clear_vis.max() == 0.0).item())
        else:
            opt_in, clear_vis = None, None
            all_occluded = True

        fusion_diag: Dict[str, torch.Tensor] = {}
        if (not has_s2) or all_occluded:
            fused_logits = sar_logits_s1
        else:
            assert opt_in is not None and clear_vis is not None
            opt_feats = list(self.base_m3.opt_backbone(opt_in))
            opt_hires = self.base_m3.opt_hires(opt_in)
            opt_embed, _ = self.base_m3.opt_fpn(opt_feats)

            Hf, Wf = f_cur.shape[-2:]
            if opt_embed.shape[-2:] != (Hf, Wf):
                opt_embed = F.interpolate(opt_embed, size=(Hf, Wf), mode="bilinear", align_corners=False)
            vis_f = F.interpolate(clear_vis, size=(Hf, Wf), mode="area").clamp(0.0, 1.0)
            cg = self.base_m3.opt_fusion.cross_gate(torch.cat([f_cur, opt_embed, vis_f], dim=1))
            fused_f = self.base_m3.opt_fusion.opt_refine(torch.cat([f_cur, opt_embed * (vis_f * cg)], dim=1))
            h2 = F.interpolate(fused_f, size=opt_hires.shape[-2:], mode="bilinear", align_corners=False)
            vis_h2 = F.interpolate(clear_vis, size=opt_hires.shape[-2:], mode="area").clamp(0.0, 1.0)
            h2_fused = self.base_m3.opt_fusion.opt_up_fuse(torch.cat([h2, opt_hires * vis_h2], dim=1))
            opt_out = F.interpolate(self.base_m3.opt_fusion.opt_head(h2_fused), size=(H, W), mode="bilinear", align_corners=False)

            opt_full_logits = opt_out[:, 0:1]
            alpha_base = clear_vis * torch.sigmoid(opt_out[:, 1:2])

            if self.async_head is not None:
                abs_dt = batch.get("abs_dt_days")
                if abs_dt is None:
                    abs_dt = torch.zeros((B,), device=x_sar.device, dtype=x_sar.dtype)
                ndvi_t = batch.get("ndvi_pre")
                if ndvi_t is None:
                    ndvi_t = torch.full((B, 1, H, W), 0.30, device=x_sar.device, dtype=x_sar.dtype)
                # Feed physics-anchored sar_logits_s1 into async gate so dry sand/floodplains never trigger false recession!
                g_async, fusion_diag = self.async_head(
                    sar_logits=sar_logits_s1,
                    opt_full_logits=opt_full_logits,
                    abs_dt_days=abs_dt,
                    hand_n=x_sar[:, 7:8],
                    slope_n=x_sar[:, 8:9],
                    z_vv=batch["z_VV"],
                    ndvi_pre=ndvi_t,
                    feat_hw=(Hf, Wf),
                    out_hw=(H, W),
                )
            else:
                g_async = torch.ones_like(alpha_base)

            alpha_eff = alpha_base * g_async  # EXACT 0 wherever clear_vis == 0
            # Scale physics penalty by (1 - clear_vis) so clear optical SWIR (v_opt=1) is unperturbed,
            # while cloud-occluded pixels (v_opt=0) match sar_logits_s1 bit-for-bit!
            sar_logits_vis = sar_logits_base - (1.0 - clear_vis.to(sar_logits_base.dtype)) * phys_penalty
            fused_logits = (1.0 - alpha_eff) * sar_logits_vis + alpha_eff * opt_full_logits

        return {
            "logits": fused_logits,
            "probs": torch.sigmoid(fused_logits),
            "sar_logits": sar_logits_s1,
            "sar_probs": torch.sigmoid(sar_logits_s1),
            "dag_info": dag_info,
            "diagnostics": fusion_diag,
        }
