"""Stage V5-3 Physics-Guided Losses (Weak Symmetric Noise-Tolerant + Supervised LUPI + DAG Monotonicity)."""

from __future__ import annotations

from typing import Any, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from scripts.models_v2.physics_loss_v2 import masked_bce_dice_loss, privileged_distillation_loss


def symmetric_noise_tolerant_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    ignore_index: int = -1,
    alpha_bce: float = 0.40,
    beta_rce: float = 0.20,
    gamma_dice: float = 0.40,
) -> torch.Tensor:
    """Symmetric Cross-Entropy (BCE + Reverse CE) + Soft Dice for noisy WeaklyLabeled pretraining."""
    if target.ndim == 3:
        target = target.unsqueeze(1)
    valid = target != ignore_index
    if not valid.any():
        return logits.sum() * 0.0

    lf = logits.float()
    vf = valid.float()
    denom = vf.sum().clamp(min=1.0)
    t_bin = torch.where(valid, target.float(), torch.zeros_like(lf))

    bce = (F.binary_cross_entropy_with_logits(lf, t_bin, reduction="none") * vf).sum() / denom

    # Reverse CE: -p * log(q_clipped) - (1-p) * log(1-q_clipped) with smooth label floor 1e-4
    probs = torch.sigmoid(lf).clamp(1e-5, 1.0 - 1e-5)
    t_clip = t_bin.clamp(1e-4, 1.0 - 1e-4)
    rce_map = -(probs * torch.log(t_clip) + (1.0 - probs) * torch.log(1.0 - t_clip))
    rce = (rce_map * vf).sum() / denom

    p_m = probs * vf
    inter = (p_m * t_bin).sum()
    union = p_m.sum() + (t_bin * vf).sum()
    dice = 1.0 - (2.0 * inter + 1.0) / (union + 1.0)

    return alpha_bce * bce + beta_rce * rce + gamma_dice * dice


def dag_supernode_monotonicity_loss(
    probs: torch.Tensor,
    dag_info: Dict[str, torch.Tensor],
    tau_mono: float = 0.03,
    elev_drop_thresh: float = 0.5,
    tau_hand: float = 4.0,
) -> torch.Tensor:
    """Hydraulic monotonicity loss evaluated directly on verified 0.00%-cycle DAG supernode edges,
    strictly masked by non-learned coastal/flat stability mask m_stab (z < 5m, slope < 0.2 deg)."""
    if not dag_info or "dag_mask" not in dag_info:
        return probs.sum() * 0.0

    soft_a = dag_info["soft_assign_9"].float()  # (B, 9, Hf, Wf)
    sid = dag_info["seed_ids_9"]                # (B, 9, Hf, Wf)
    dag_mask = dag_info["dag_mask"]             # (B, K, 8)
    m_stab = dag_info["m_stab"].float()         # (B, K, 8)
    node_z = dag_info["node_z"].float()         # (B, K)
    node_hand = dag_info["node_hand"].float()   # (B, K)
    nbr_idx = dag_info["nbr_idx"]               # (K, 8)

    B, _, Hf, Wf = soft_a.shape
    K = node_z.shape[1]
    N_pix = Hf * Wf

    p_f = F.interpolate(probs.float(), size=(Hf, Wf), mode="area")  # (B, 1, Hf, Wf)
    w_flat = soft_a.reshape(B, 9 * N_pix)
    sid_flat = sid.reshape(B, 9 * N_pix)

    den = torch.zeros((B, 1, K), device=probs.device, dtype=torch.float32)
    den.scatter_add_(2, sid_flat.unsqueeze(1), w_flat.unsqueeze(1))
    pf_rep = p_f.reshape(B, 1, N_pix).unsqueeze(2).expand(B, 1, 9, N_pix).reshape(B, 1, 9 * N_pix)
    num = torch.zeros((B, 1, K), device=probs.device, dtype=torch.float32)
    num.scatter_add_(2, sid_flat.unsqueeze(1), pf_rep * w_flat.unsqueeze(1))
    node_p = (num / den.clamp(min=1e-4))[:, 0]  # (B, K)

    # Edge (u -> v) where u = nbr_idx[v, j] is UPHILL of v (z_u > z_v):
    # Gravity implies downhill v should be >= uphill u (penalize ReLU(p_u - p_v - tau_mono))
    p_v = node_p.unsqueeze(2)
    p_u = node_p[:, nbr_idx]
    z_v = node_z.unsqueeze(2)
    z_u = node_z[:, nbr_idx]
    h_v = node_hand.unsqueeze(2)
    h_u = node_hand[:, nbr_idx]

    w_edge = (
        dag_mask.float()
        * m_stab
        * torch.sigmoid((z_u - z_v - elev_drop_thresh) / 0.5)
        * torch.exp(-((h_u - h_v).abs()) / max(tau_hand, 1e-3))
        * torch.sigmoid((20.0 - h_u) / 4.0)
    )
    denom_w = w_edge.sum().clamp(min=1e-4)
    if denom_w.item() < 1e-3:
        return probs.sum() * 0.0
    viol = F.relu(p_u - p_v - tau_mono)
    return (w_edge * viol).sum() / denom_w


class V5WeakSymmetricLoss(nn.Module):
    """Stage-1 Weak Pretraining Loss (Symmetric BCE+RCE+Dice + SAR supervision + Arid penalty)."""

    def __init__(self, lambda_sar: float = 0.80, lambda_arid: float = 0.15, lambda_distill: float = 0.25):
        super().__init__()
        self.lambda_sar = float(lambda_sar)
        self.lambda_arid = float(lambda_arid)
        self.lambda_distill = float(lambda_distill)

    def forward(self, out: Dict[str, Any], batch: Dict[str, Any]) -> torch.Tensor:
        lbl = batch["label"]
        l_fused = symmetric_noise_tolerant_loss(out["logits"], lbl)
        l_sar = symmetric_noise_tolerant_loss(out["sar_logits"], lbl)
        loss = l_fused + self.lambda_sar * l_sar

        if self.lambda_arid > 0 and "S_arid_playa" in batch:
            s_a = batch["S_arid_playa"].float()
            l_arid = (s_a * torch.sigmoid(out["sar_logits"].float())).mean()
            loss = loss + self.lambda_arid * l_arid

        if self.lambda_distill > 0 and "teacher_logits" in out:
            l_t = symmetric_noise_tolerant_loss(out["teacher_logits"], lbl)
            v_t = (out["teacher_vis"].float() > 0.5).float() * (lbl.unsqueeze(1) != -1).float()
            l_d = privileged_distillation_loss(
                out["sar_embed_proj"], out["teacher_embed"], out["sar_logits"], out["teacher_logits"], v_t
            )
            loss = loss + 0.35 * l_t + self.lambda_distill * l_d
        return loss


class V5PhysicsDistillLoss(nn.Module):
    """Stage-2 Supervised Loss: BCE+SoftDice + SAR head + LUPI teacher + VV Arid + m_stab-masked DAG Mono."""

    def __init__(
        self,
        lambda_sar: float = 0.85,
        lambda_teacher: float = 0.35,
        lambda_distill: float = 0.30,
        lambda_arid: float = 0.25,
        lambda_mono: float = 0.08,
    ):
        super().__init__()
        self.lambda_sar = float(lambda_sar)
        self.lambda_teacher = float(lambda_teacher)
        self.lambda_distill = float(lambda_distill)
        self.lambda_arid = float(lambda_arid)
        self.lambda_mono = float(lambda_mono)

    def forward(self, out: Dict[str, Any], batch: Dict[str, Any], is_smp_baseline: bool = False) -> torch.Tensor:
        lbl = batch["label"]
        l_fused = masked_bce_dice_loss(out["logits"], lbl)
        if is_smp_baseline:
            return l_fused

        l_sar = masked_bce_dice_loss(out["sar_logits"], lbl)
        loss = l_fused + self.lambda_sar * l_sar

        if self.lambda_teacher > 0 and "teacher_logits" in out:
            l_t = masked_bce_dice_loss(out["teacher_logits"], lbl)
            v_t = (out["teacher_vis"].float() > 0.5).float() * (lbl.unsqueeze(1) != -1).float()
            l_d = privileged_distillation_loss(
                out["sar_embed_proj"], out["teacher_embed"], out["sar_logits"], out["teacher_logits"], v_t
            )
            loss = loss + self.lambda_teacher * l_t + self.lambda_distill * l_d

        if self.lambda_arid > 0 and "S_arid_playa" in batch:
            s_a = batch["S_arid_playa"].float()
            valid_neg = ((lbl.unsqueeze(1) == 0).float() if (lbl == 0).any() else 1.0)
            l_arid = (s_a * valid_neg * torch.sigmoid(out["sar_logits"].float())).mean()
            loss = loss + self.lambda_arid * l_arid

        if self.lambda_mono > 0 and out.get("dag_info"):
            l_mono = dag_supernode_monotonicity_loss(out["sar_probs"], out["dag_info"])
            loss = loss + self.lambda_mono * l_mono

        return loss
