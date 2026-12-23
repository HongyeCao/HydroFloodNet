"""Stage V2-2 Physics-Guided Cross-Modal Distillation & Soft Hydraulic Consistency Loss.

Combines:
  1. Primary Segmentation Loss (`L_seg`): Unweighted BCE + Soft Dice (`0.55 BCE + 0.45 Dice`),
     applied to:
       - `fused_logits` (the multimodal/observed-S2 output under structured dropout)
       - `sar_logits`   (ALWAYS supervised on 100% of pixels, eliminating s1_only degradation)
       - `teacher_logits` (when privileged cloud-free S2 teacher is active during training)
  2. Privileged Cross-Modal Distillation Loss (`L_distill`):
       Forces the SAR+Terrain student (`sar_embed`, `sar_logits`) to align with the detached
       cloud-free Optical+SAR teacher (`teacher_embed`, `teacher_logits`) strictly on valid
       cloud-free pixels (`s2_teacher_valid & (s2_teacher_cloud < 0.5) & (label != -1)`).
  3. Microwave Specular-Sand Suppression Penalty (`L_sand`):
       Penalizes predicted flood probability on physically verified upland specular sand
       (`S_sand` from `s1_pre_vv < -16.5 dB`, `|delta_vv| < 1.5 dB`, bare/sparse non-permanent
       water, `HAND > 10 m`, modulated by event `precip_7d_mm` and `sm_pct_scalar`).
  4. Soft Edge-Aware Hydraulic Consistency Regularizer (`L_hydro`):
       Operates on 30 m FABDEM elevation drop `max(0, z_u - z_v)` & HAND equipotential across
       8 spatial neighbors (stride-2 or stride-4 grid), combining gravity-weighted downhill
       monotonicity with gentle iso-HAND terrace smoothness.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .dataset_v2 import COV_V2_IDX
from .hydro_graph_v2 import gather_8_neighbors
from .physics_gates_v2 import compute_specular_sand_susceptibility


def masked_bce_dice_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    bce_weight: float = 0.55,
    dice_weight: float = 0.45,
    ignore_index: int = -1,
) -> torch.Tensor:
    """Unweighted BCE + Soft Dice strictly over valid pixels (`target != ignore_index`)."""
    if target.ndim == 3:
        target = target.unsqueeze(1)
    valid = target != ignore_index
    if not valid.any():
        return logits.sum() * 0.0

    logits_f = logits.float()
    t_bin = torch.where(valid, target.float(), torch.zeros_like(logits_f))
    v_f = valid.float()
    denom = v_f.sum().clamp(min=1.0)

    bce_map = F.binary_cross_entropy_with_logits(logits_f, t_bin, reduction="none")
    loss_bce = (bce_map * v_f).sum() / denom

    probs = torch.sigmoid(logits_f) * v_f
    inter = (probs * t_bin).sum()
    union = probs.sum() + (t_bin * v_f).sum()
    loss_dice = 1.0 - (2.0 * inter + 1.0) / (union + 1.0)

    return bce_weight * loss_bce + dice_weight * loss_dice


def privileged_distillation_loss(
    sar_embed_proj: torch.Tensor,
    teacher_embed: torch.Tensor,
    sar_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    valid_mask: torch.Tensor,
    temperature: float = 2.0,
) -> torch.Tensor:
    """Cross-modal feature + temperature-scaled binary KL distillation (teacher detached).

    Args:
        sar_embed_proj: (B, D, Hf, Wf) projected student SAR+Terrain feature map.
        teacher_embed:  (B, D, Hf, Wf) privileged cloud-free S2+SAR teacher feature map.
        sar_logits:     (B, 1, H, W) student SAR+Terrain logits.
        teacher_logits: (B, 1, H, W) teacher logits.
        valid_mask:     (B, 1, H, W) binary float mask (valid & cloud-free teacher pixels).
    """
    if valid_mask.ndim == 3:
        valid_mask = valid_mask.unsqueeze(1)
    v_full = valid_mask.float()
    if v_full.sum() < 16.0:
        return sar_logits.sum() * 0.0

    # 1. Feature alignment at decoder stride-4 resolution (cosine + smooth L1 on L2-normalized vectors)
    Hf, Wf = sar_embed_proj.shape[-2:]
    v_feat = F.interpolate(v_full, size=(Hf, Wf), mode="area")
    v_feat = (v_feat > 0.5).float()
    denom_f = v_feat.sum().clamp(min=1.0)

    s_norm = F.normalize(sar_embed_proj.float(), p=2, dim=1, eps=1e-6)
    t_norm = F.normalize(teacher_embed.detach().float(), p=2, dim=1, eps=1e-6)
    cos_dist = (1.0 - (s_norm * t_norm).sum(dim=1, keepdim=True)) * v_feat
    loss_feat = cos_dist.sum() / denom_f

    # 2. Temperature-scaled binary KL divergence on full-res logits
    T = float(temperature)
    p_t = torch.sigmoid(teacher_logits.detach().float() / T).clamp(1e-5, 1.0 - 1e-5)
    s_scaled = sar_logits.float() / T
    # Binary KL(p_t || p_s) = BCE(s_scaled, p_t) - H(p_t)
    bce_st = F.binary_cross_entropy_with_logits(s_scaled, p_t, reduction="none")
    ent_t = -(p_t * torch.log(p_t) + (1.0 - p_t) * torch.log(1.0 - p_t))
    kl_map = (bce_st - ent_t).clamp(min=0.0) * (T * T)
    loss_kl = (kl_map * v_full).sum() / v_full.sum().clamp(min=1.0)

    return 0.5 * loss_feat + 0.5 * loss_kl


def soft_hydraulic_consistency_loss(
    probs: torch.Tensor,
    covariates_v2: torch.Tensor,
    valid_mask: torch.Tensor,
    stride: int = 4,
    tau_mono: float = 0.03,
    elev_drop_thresh: float = 0.6,
    tau_hand: float = 4.0,
) -> torch.Tensor:
    """Soft edge-aware hydraulic consistency regularizer on 30 m FABDEM + HAND.

    Evaluated over all 8 spatial neighbors at `stride` (default 4 -> ~40 m, matching 30 m FABDEM):
      1. Downhill gravity monotonicity: where neighbor `v` is significantly lower than `u`
         (`z_u - z_v > elev_drop_thresh`) on an open floodplain (`HAND_u < 20 m`, non-builtup),
         penalizes `ReLU(p_u - p_v - tau_mono)`. Softened/masked on coastal/tidal flat zones
         (`elevation < 5 m` or `slope < 0.2 deg`) where 90 m MERIT azimuth & DEM drops are noisy.
      2. Iso-HAND equipotential smoothness: where `|z_u - z_v| < 0.35 m` and `|HAND_u - HAND_v| < 0.6 m`,
         gently regularizes `(p_u - p_v)^2` on inland floodplains (`elevation >= 5 m`).
    """
    if valid_mask.ndim == 3:
        valid_mask = valid_mask.unsqueeze(1)

    p = probs.float()
    elev = covariates_v2[:, COV_V2_IDX["elevation_m"] : COV_V2_IDX["elevation_m"] + 1].float()
    slope = covariates_v2[:, COV_V2_IDX["slope_deg"] : COV_V2_IDX["slope_deg"] + 1].float()
    hand = covariates_v2[:, COV_V2_IDX["hand_m"] : COV_V2_IDX["hand_m"] + 1].float()
    built = covariates_v2[:, COV_V2_IDX["wc_builtup"] : COV_V2_IDX["wc_builtup"] + 1].float()
    v = valid_mask.float()

    if stride > 1:
        p = F.avg_pool2d(p, kernel_size=stride, stride=stride)
        elev = F.avg_pool2d(elev, kernel_size=stride, stride=stride)
        slope = F.avg_pool2d(slope, kernel_size=stride, stride=stride)
        hand = F.avg_pool2d(hand, kernel_size=stride, stride=stride)
        built = F.avg_pool2d(built, kernel_size=stride, stride=stride)
        v = F.avg_pool2d(v, kernel_size=stride, stride=stride).clamp(0.0, 1.0)

    p_n, in_bounds = gather_8_neighbors(p, pad_mode="replicate")
    elev_n, _ = gather_8_neighbors(elev, pad_mode="replicate")
    slope_n, _ = gather_8_neighbors(slope, pad_mode="replicate")
    hand_n, _ = gather_8_neighbors(hand, pad_mode="replicate")
    built_n, _ = gather_8_neighbors(built, pad_mode="replicate")
    v_n, _ = gather_8_neighbors(v, pad_mode="constant")

    edge_valid = (
        in_bounds
        * v.unsqueeze(1)
        * v_n
        * (1.0 - built.unsqueeze(1)).clamp(0.0, 1.0)
        * (1.0 - built_n).clamp(0.0, 1.0)
    )

    # Mask/soften coastal & ultra-flat tidal zones (elev < 5 m or slope < 0.2 deg)
    non_coastal = torch.sigmoid((elev - 5.0) / 1.5)
    non_coastal_n = torch.sigmoid((elev_n - 5.0) / 1.5)
    non_flat = torch.sigmoid((slope - 0.20) / 0.08)
    non_flat_n = torch.sigmoid((slope_n - 0.20) / 0.08)
    coastal_mask_edge = non_coastal.unsqueeze(1) * non_coastal_n
    mono_terrain_gate = coastal_mask_edge * non_flat.unsqueeze(1) * non_flat_n

    # 1. Downhill gravity monotonicity (u -> downhill v), masked on coastal/flat zones
    dz_down = elev.unsqueeze(1) - elev_n  # > 0 means neighbor v is lower than u
    w_grav = (
        torch.sigmoid((dz_down - elev_drop_thresh) / 0.5)
        * torch.exp(-((hand.unsqueeze(1) - hand_n).abs()) / max(tau_hand, 1e-3))
        * torch.sigmoid((20.0 - hand.unsqueeze(1)) / 4.0)
        * mono_terrain_gate
        * edge_valid
    )
    viol = F.relu(p.unsqueeze(1) - p_n - tau_mono)
    loss_mono = (w_grav * viol).sum() / w_grav.sum().clamp(min=1.0)

    # 2. Iso-HAND equipotential smoothness on inland flat floodplain terraces (masked on coastal < 5 m)
    w_eq = (
        torch.exp(-(dz_down.abs()) / 0.35)
        * torch.exp(-((hand.unsqueeze(1) - hand_n).abs()) / 0.60)
        * torch.sigmoid((12.0 - hand.unsqueeze(1)) / 3.0)
        * coastal_mask_edge
        * edge_valid
    )
    loss_eq = (w_eq * (p.unsqueeze(1) - p_n).pow(2)).sum() / w_eq.sum().clamp(min=1.0)

    return loss_mono + 0.25 * loss_eq


class PhysicsDistillFloodLoss(nn.Module):
    """Unified Stage V2-2 Loss Function for Privileged Distillation & Physical Regularization."""

    def __init__(
        self,
        bce_weight: float = 0.55,
        dice_weight: float = 0.45,
        lambda_sar: float = 0.85,
        lambda_teacher: float = 0.50,
        lambda_distill: float = 0.40,
        lambda_sand: float = 0.35,
        lambda_hydro: float = 0.15,
        distill_temp: float = 2.0,
        hydro_stride: int = 4,
        ignore_index: int = -1,
    ):
        super().__init__()
        self.bce_weight = float(bce_weight)
        self.dice_weight = float(dice_weight)
        self.lambda_sar = float(lambda_sar)
        self.lambda_teacher = float(lambda_teacher)
        self.lambda_distill = float(lambda_distill)
        self.lambda_sand = float(lambda_sand)
        self.lambda_hydro = float(lambda_hydro)
        self.distill_temp = float(distill_temp)
        self.hydro_stride = int(hydro_stride)
        self.ignore_index = int(ignore_index)

    def forward(
        self,
        outputs: Dict[str, Any],
        batch: Dict[str, Any],
    ) -> Dict[str, torch.Tensor]:
        label = batch["label"]
        valid = (label != self.ignore_index).unsqueeze(1).float()

        fused_logits = outputs["logits"]
        sar_logits = outputs.get("sar_logits", fused_logits)
        fused_probs = outputs["probs"]
        sar_probs = outputs.get("sar_probs", fused_probs)

        # 1. Primary segmentation loss on observed (potentially S2-dropped/cloudy) fused output
        loss_seg_fused = masked_bce_dice_loss(
            fused_logits, label, self.bce_weight, self.dice_weight, self.ignore_index
        )

        # 2. Dedicated SAR+Terrain supervision on 100% of samples (prevents s1_only negative transfer)
        if "sar_logits" in outputs and outputs["sar_logits"] is not fused_logits:
            loss_seg_sar = masked_bce_dice_loss(
                sar_logits, label, self.bce_weight, self.dice_weight, self.ignore_index
            )
        else:
            loss_seg_sar = fused_logits.sum() * 0.0

        # 3. Privileged Teacher segmentation & cross-modal distillation loss
        loss_seg_teacher = fused_logits.sum() * 0.0
        loss_distill = fused_logits.sum() * 0.0
        if "teacher_logits" in outputs and outputs["teacher_logits"] is not None:
            t_logits = outputs["teacher_logits"]
            loss_seg_teacher = masked_bce_dice_loss(
                t_logits, label, self.bce_weight, self.dice_weight, self.ignore_index
            )
            if self.lambda_distill > 0.0 and outputs.get("sar_embed_proj") is not None and outputs.get("teacher_embed") is not None:
                t_valid = batch.get("s2_teacher_valid")
                t_cloud = batch.get("s2_teacher_cloud")
                if t_valid is not None and t_cloud is not None:
                    if t_valid.ndim == 3:
                        t_valid = t_valid.unsqueeze(1)
                    if t_cloud.ndim == 3:
                        t_cloud = t_cloud.unsqueeze(1)
                    distill_mask = valid * (t_valid.float() > 0.5).float() * (t_cloud.float() < 0.50).float()
                else:
                    distill_mask = valid
                loss_distill = privileged_distillation_loss(
                    sar_embed_proj=outputs["sar_embed_proj"],
                    teacher_embed=outputs["teacher_embed"],
                    sar_logits=sar_logits,
                    teacher_logits=t_logits,
                    valid_mask=distill_mask,
                    temperature=self.distill_temp,
                )

        # 4. Physically grounded specular-sand suppression penalty
        loss_sand = fused_logits.sum() * 0.0
        cov = batch.get("covariates_v2")
        if self.lambda_sand > 0.0 and cov is not None:
            s_sand = outputs.get("diagnostics", {}).get("s_sand")
            if s_sand is None:
                s_sand = compute_specular_sand_susceptibility(
                    covariates_v2=cov,
                    hydro_scalars=batch.get("hydro_scalars"),
                    jrc_perm_water=batch.get("jrc_perm_water"),
                )
            # Only penalize non-water / valid pixels so we never fight true ground-truth water labels
            sand_w = s_sand.float() * valid * (label.unsqueeze(1) == 0).float()
            sand_denom = (s_sand.float() * valid).sum().clamp(min=1.0)
            p_f = fused_probs.float().clamp(1e-5, 1.0 - 1e-5)
            p_s = sar_probs.float().clamp(1e-5, 1.0 - 1e-5)
            pen_f = -(sand_w * torch.log(1.0 - p_f)).sum() / sand_denom
            pen_s = -(sand_w * torch.log(1.0 - p_s)).sum() / sand_denom
            loss_sand = 0.5 * (pen_f + pen_s)

        # 5. Soft edge-aware hydraulic consistency regularizer (30 m FABDEM + HAND, masked on coastal/flat zones)
        #    When U_obs is available, weight fused_probs regularization by U_obs so 30 m/90 m DEM smoothing
        #    NEVER blurs sharp 10 m clear-sky optical S2 boundaries.
        loss_hydro = fused_logits.sum() * 0.0
        if self.lambda_hydro > 0.0 and cov is not None:
            u_obs_f = outputs.get("u_obs_fused")
            v_fused = valid * u_obs_f.detach().float() if u_obs_f is not None else valid
            h_f = soft_hydraulic_consistency_loss(
                probs=fused_probs, covariates_v2=cov, valid_mask=v_fused, stride=self.hydro_stride
            )
            if "sar_probs" in outputs and outputs["sar_probs"] is not fused_probs:
                u_obs_s = outputs.get("u_obs_sar")
                v_sar = valid * u_obs_s.detach().float() if u_obs_s is not None else valid
                h_s = soft_hydraulic_consistency_loss(
                    probs=sar_probs, covariates_v2=cov, valid_mask=v_sar, stride=self.hydro_stride
                )
                loss_hydro = 0.5 * (h_f + h_s)
            else:
                loss_hydro = h_f

        total = (
            loss_seg_fused
            + self.lambda_sar * loss_seg_sar
            + self.lambda_teacher * loss_seg_teacher
            + self.lambda_distill * loss_distill
            + self.lambda_sand * loss_sand
            + self.lambda_hydro * loss_hydro
        )

        return {
            "total": total,
            "seg_fused": loss_seg_fused.detach(),
            "seg_sar": loss_seg_sar.detach(),
            "seg_teacher": loss_seg_teacher.detach(),
            "distill": loss_distill.detach(),
            "sand": loss_sand.detach(),
            "hydro": loss_hydro.detach(),
        }
