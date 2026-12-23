#!/usr/bin/env python3
"""Shared Evaluation, Calibration, Boundary Metrics, and Controlled Model Wrappers for Stage V4-2.

Strictly uses `/home/hong1233718/miniconda3/envs/rse_flood/bin/python` and caches heavy reads in
`/tmp/rse_flood_fastcache`.

Every model evaluation produces BOTH:
  - Total Surface Water (`label >= 0`)
  - Temporary Flood-Only (`label >= 0` AND `JRC GSW v1.4 occurrence < 80%`)
and for BOTH task definitions reports BOTH:
  - Pooled metrics (TP/FP/FN summed across all 113 OOD test chips)
  - Event-Macro metrics (unweighted mean of per-event pooled metrics across the 4 OOD events:
    Bolivia, Somalia, Spain, Sri-Lanka)
plus Validation-only temperature-calibrated ECE and Brier score (zero OOD test leakage).
"""

from __future__ import annotations

import copy
import math
import os
import random
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint
from scipy.ndimage import binary_dilation, binary_erosion, distance_transform_edt
from scipy.optimize import minimize_scalar
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader

WORKSPACE_ROOT = Path("/mnt/e/rse_hydro_flood_mapping")
PROC_V2_DIR = WORKSPACE_ROOT / "data" / "processed_v2"
JRC_CACHE_DIR = PROC_V2_DIR / "jrc_occurrence_cache"
CKPT_V2_DIR = WORKSPACE_ROOT / "outputs" / "checkpoints_v2"
CKPT_V4_2_DIR = WORKSPACE_ROOT / "outputs" / "checkpoints_v4_2"
TABLES_DIR = WORKSPACE_ROOT / "outputs" / "tables"
FASTCACHE_DIR = Path(os.environ.get("FAST_CACHE_DIR", "/tmp/rse_flood_fastcache"))

from scripts.models_v2 import (
    COV_V2_IDX,
    HYDRO_SCALAR_IDX,
    PhysicsDistillFloodLoss,
    Sen1Floods11V2Dataset,
    build_v2_model,
    compute_canopy_double_bounce_prior,
    compute_observation_uncertainty,
    compute_specular_sand_susceptibility,
    load_a3_base_weights,
    masked_bce_dice_loss,
    mirror_v2_to_fastcache,
    prepare_optical_inputs,
)
from scripts.models_v2.hydro_graph_v2 import (
    NEIGHBOR_SPECS,
    OPPOSITE_D8_CODE,
    AnisotropicHydroGraphLayer,
    KalmanHydroGraphRefiner,
    MultiScaleHydroGraphBlock,
    compute_hydro_edge_potentials,
    gather_8_neighbors,
)
from scripts.models_v2.physics_gates_v2 import MicrowavePhysicsGatingBlock
from scripts.models_v2.physics_loss_v2 import (
    privileged_distillation_loss,
    soft_hydraulic_consistency_loss,
)
from scripts.v2_08_train_benchmark import apply_cloud_filter, seed_everything

OOD_EVENTS = ["Bolivia", "Somalia", "Spain", "Sri-Lanka"]
SEEDS = [42, 43, 44]

# Cyclic D8 code order clockwise: E(1), SE(2), S(4), SW(8), W(16), NW(32), N(64), NE(128)
D8_RING = [1, 2, 4, 8, 16, 32, 64, 128]


def cyclic_rotate_d8_tensor(flow_dir: torch.Tensor, shift_steps: int) -> torch.Tensor:
    """Cyclic-rotate valid MERIT D8 flow-direction codes by `shift_steps` (mod 8) clockwise.
    Preserves invalid/sink code 0 unchanged."""
    s = int(shift_steps) % 8
    if s == 0:
        return flow_dir
    out = flow_dir.clone()
    fd_round = flow_dir.round()
    for i, code in enumerate(D8_RING):
        new_code = D8_RING[(i + s) % 8]
        out = torch.where(fd_round == float(code), torch.full_like(out, float(new_code)), out)
    return out


def is_valid_checkpoint(
    path: Path,
    required_keys: Sequence[str] = ("model_state",),
    remove_if_corrupt: bool = True,
) -> bool:
    """Verify a saved PyTorch checkpoint loads cleanly on CPU and contains required keys.
    Removes ONLY truncated/corrupted partial files so an interrupted seed retrains cleanly."""
    tmp_path = path.with_suffix(".pt.tmp")
    if remove_if_corrupt and tmp_path.exists():
        try:
            tmp_path.unlink()
            print(f"[RECOVERY] Removed partial temp checkpoint: {tmp_path.name}", flush=True)
        except OSError:
            pass
    if not path.exists():
        return False
    if path.stat().st_size == 0:
        if remove_if_corrupt:
            path.unlink(missing_ok=True)
            print(f"[RECOVERY] Removed 0-byte corrupted checkpoint: {path.name}", flush=True)
        return False
    try:
        ck = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(ck, dict):
            raise ValueError(f"Expected dict checkpoint, got {type(ck).__name__}")
        missing = [k for k in required_keys if k not in ck]
        if missing:
            raise KeyError(f"Missing keys {missing}")
        return True
    except Exception as exc:
        print(f"[RECOVERY] Corrupted/incomplete checkpoint {path.name}: {exc}", flush=True)
        if remove_if_corrupt:
            path.unlink(missing_ok=True)
            print(f"[RECOVERY] Deleted corrupted checkpoint {path.name} for clean retrain.", flush=True)
        return False


def ensure_ood_jrc_occ() -> Dict[str, np.ndarray]:
    """Load cached JRC GSW v1.4 occurrence (0..100 uint8) for all 113 OOD test chips."""
    cat = pd.read_csv(PROC_V2_DIR / "chip_catalog_v2.csv")
    test_cids = sorted(cat[cat["split"] == "test"]["chip_id"].tolist())
    occ_map: Dict[str, np.ndarray] = {}
    for cid in test_cids:
        p = JRC_CACHE_DIR / f"{cid}_jrc_occ.npy"
        if not p.exists():
            raise FileNotFoundError(f"Missing JRC occurrence cache: {p}. Run v4_02 first.")
        occ_map[cid] = np.load(p)
    return occ_map


# ---------------------------------------------------------------------------
# Controlled Model Variants for E2 (U_obs Gating) & E3 (Topology / Flat-Mask)
# ---------------------------------------------------------------------------

def compute_variant_u_obs(
    u_mode: str,
    s1: torch.Tensor,
    covariates_v2: torch.Tensor,
    logits_base: torch.Tensor,
    clear_vis_full: Optional[torch.Tensor] = None,
    disable_coastal_damping: bool = False,
) -> torch.Tensor:
    """Compute U_obs under the 5 controlled E2 variants (+ E3 T3_NoFlatMask)."""
    dtype = s1.dtype
    if clear_vis_full is None:
        clear_vis = torch.zeros_like(logits_base, dtype=dtype)
    else:
        clear_vis = clear_vis_full.to(dtype).clamp(0.0, 1.0)
        if clear_vis.ndim == 3:
            clear_vis = clear_vis.unsqueeze(1)

    if u_mode == "G1_Unconditional_U1":
        return torch.ones_like(logits_base, dtype=dtype)

    if u_mode == "G2_VisibilityOnly":
        return (1.0 - clear_vis).clamp(0.0, 1.0)

    if u_mode == "G3_VarianceOnly":
        p_base = torch.sigmoid(logits_base.detach().float()).to(dtype)
        return (4.0 * p_base * (1.0 - p_base)).clamp(0.0, 1.0)

    if u_mode in ("G4_Full_Reliability", "T1_Isotropic_Graph", "T2_Permuted_D8", "T3_NoFlatMask"):
        if not disable_coastal_damping:
            return compute_observation_uncertainty(
                s1=s1, covariates_v2=covariates_v2, logits_base=logits_base, clear_vis_full=clear_vis
            )
        # Exact G4 formula with coastal_rel ≡ 1.0 (no low-elevation damping)
        vv_post = s1[:, 0:1].to(dtype)
        ndvi = covariates_v2[:, COV_V2_IDX["ndvi_pre"] : COV_V2_IDX["ndvi_pre"] + 1].to(dtype)
        hand = covariates_v2[:, COV_V2_IDX["hand_m"] : COV_V2_IDX["hand_m"] + 1].to(dtype)
        p_base = torch.sigmoid(logits_base.detach().float()).to(dtype)
        u_conf = (4.0 * p_base * (1.0 - p_base)).clamp(0.0, 1.0)
        u_canopy = torch.sigmoid((ndvi - 0.40) / 0.08)
        p_low_hand = torch.sigmoid((12.0 - hand) / 2.5)
        p_mid_sar = torch.exp(-0.5 * ((vv_post - (-12.5)) / 4.5).pow(2))
        u_sar_ambig = p_low_hand * torch.maximum(p_mid_sar, u_conf)

        u_no_opt = torch.maximum(
            torch.maximum(u_canopy * (0.35 + 0.65 * p_low_hand), u_sar_ambig),
            0.35 * p_low_hand * (0.35 + 0.65 * u_conf),
        ).clamp(0.0, 1.0)
        u_clear_opt = (0.20 * u_canopy * p_low_hand * u_conf + 0.10 * p_low_hand * u_conf).clamp(0.0, 0.25)
        return ((1.0 - clear_vis) * u_no_opt + clear_vis * u_clear_opt).clamp(0.0, 1.0)

    raise ValueError(f"Unknown u_mode: {u_mode}")


class ControlledAnisotropicHydroGraphLayer(AnisotropicHydroGraphLayer):
    """Exact parameter-identical subclass supporting `isotropic=True` (uniform 8-nbr smoothing)."""

    def __init__(self, channels: int, dropout: float = 0.05, isotropic: bool = False):
        super().__init__(channels=channels, dropout=dropout)
        self.isotropic = bool(isotropic)

    def forward(
        self,
        x: torch.Tensor,
        edge_feats: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if not self.isotropic:
            return super().forward(x, edge_feats=edge_feats, valid_mask=valid_mask)

        B, C, H, W = x.shape
        h = self.norm_in(x)
        # Keep edge_mlp in graph with zero weight so parameter count & DDP/optim match identically,
        # while routing attention is strictly isotropic uniform 1/deg(u) over valid 8 neighbors.
        ef_zero = torch.zeros_like(edge_feats).reshape(B * 8, 6, H, W)
        _zero_touch = 0.0 * self.edge_mlp(ef_zero).sum()

        mask_2d = valid_mask.squeeze(2) > 0.5  # (1, 8, H, W)
        v_f = mask_2d.to(x.dtype)
        attn_iso = (v_f / v_f.sum(dim=1, keepdim=True).clamp(min=1.0)).expand(B, 8, H, W)

        m_down_src = self.proj_down(h)
        m_terr_src = self.proj_terrace(h)
        nbr_down, _ = gather_8_neighbors(m_down_src, pad_mode="replicate")
        nbr_terr, _ = gather_8_neighbors(m_terr_src, pad_mode="replicate")

        agg_down = (nbr_down * attn_iso.unsqueeze(2)).sum(dim=1)
        agg_terr = (nbr_terr * attn_iso.unsqueeze(2)).sum(dim=1)
        delta = self.out_proj(torch.cat([h, agg_down, agg_terr], dim=1))
        out = x + self.alpha * delta + _zero_touch
        return out, attn_iso


class ControlledMultiScaleHydroGraphBlock(MultiScaleHydroGraphBlock):
    """Exact parameter-identical MultiScaleHydroGraphBlock with configurable topology controls:
      - `isotropic=True`: uniform 8-neighbor smoothing (T1_Isotropic_Graph)
      - `permute_d8=True`: cyclic-rotated D8 flow pointers (T2_Permuted_D8)
      - `disable_flat_mask=True`: no coastal/flat D8 attenuation (T3_NoFlatMask)
    """

    def __init__(
        self,
        channels: int,
        num_layers: int = 2,
        dropout: float = 0.05,
        tau_hand: float = 4.0,
        isotropic: bool = False,
        permute_d8: bool = False,
        disable_flat_mask: bool = False,
    ):
        super().__init__(channels=channels, num_layers=num_layers, dropout=dropout, tau_hand=tau_hand)
        self.isotropic = bool(isotropic)
        self.permute_d8 = bool(permute_d8)
        self.disable_flat_mask = bool(disable_flat_mask)
        self.layers = nn.ModuleList(
            [
                ControlledAnisotropicHydroGraphLayer(channels=channels, dropout=dropout, isotropic=self.isotropic)
                for _ in range(num_layers)
            ]
        )

    def forward(
        self,
        feat: torch.Tensor,
        covariates_v2: torch.Tensor,
        flow_dir: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        Hf, Wf = feat.shape[-2:]
        elev = covariates_v2[:, COV_V2_IDX["elevation_m"] : COV_V2_IDX["elevation_m"] + 1]
        slope = covariates_v2[:, COV_V2_IDX["slope_deg"] : COV_V2_IDX["slope_deg"] + 1]
        hand = covariates_v2[:, COV_V2_IDX["hand_m"] : COV_V2_IDX["hand_m"] + 1]
        upa = covariates_v2[:, COV_V2_IDX["upa_km2"] : COV_V2_IDX["upa_km2"] + 1]

        if elev.shape[-2:] != (Hf, Wf):
            elev_s = F.interpolate(elev, size=(Hf, Wf), mode="area")
            slope_s = F.interpolate(slope, size=(Hf, Wf), mode="area")
            hand_s = F.interpolate(hand, size=(Hf, Wf), mode="area")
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
            if self.permute_d8:
                # Deterministic non-zero cyclic rotation (+3 steps = 135 deg) per item or +3..5
                # Use per-sample deterministic non-zero shift in {1..7} derived from sample index/mean
                B = fd_s.shape[0]
                rotated = []
                for bi in range(B):
                    # Deterministic non-zero shift in 1..7 based on spatial checksum of elev_s
                    chk = int(abs(float(elev_s[bi].mean().item()) * 1000.0)) % 7 + 1
                    rotated.append(cyclic_rotate_d8_tensor(fd_s[bi : bi + 1], chk))
                fd_s = torch.cat(rotated, dim=0)
        else:
            fd_s = None

        edge_feats, valid_mask = compute_hydro_edge_potentials(
            elev=elev_s,
            hand=hand_s,
            upa=upa_s,
            flow_dir=fd_s,
            slope=None if self.disable_flat_mask else slope_s,
            tau_hand=self.tau_hand,
        )

        x = feat
        last_attn = None
        for layer in self.layers:
            x, last_attn = layer(x, edge_feats=edge_feats, valid_mask=valid_mask)
        assert last_attn is not None
        attn_entropy = -(last_attn * torch.log(last_attn.clamp(min=1e-6))).sum(dim=1).mean().detach()
        diag = {
            "attn_entropy": attn_entropy,
            "mean_alpha": torch.stack([l.alpha.detach().abs() for l in self.layers]).mean(),
        }
        return x, diag


class ControlledKalmanHydroGraphRefiner(KalmanHydroGraphRefiner):
    """Exact parameter-identical KalmanHydroGraphRefiner supporting E2 & E3 controlled variants."""

    def __init__(
        self,
        variant: str = "G4_Full_Reliability",
        feat_channels: int = 128,
        mid_dim: int = 96,
        dropout: float = 0.10,
    ):
        super().__init__(feat_channels=feat_channels, mid_dim=mid_dim, dropout=dropout)
        self.variant = str(variant)
        self.isotropic = variant == "T1_Isotropic_Graph"
        self.permute_d8 = variant == "T2_Permuted_D8"
        self.disable_flat_mask = variant == "T3_NoFlatMask"

        self.graph_s4 = ControlledMultiScaleHydroGraphBlock(
            channels=mid_dim,
            num_layers=2,
            dropout=dropout * 0.5,
            isotropic=self.isotropic,
            permute_d8=self.permute_d8,
            disable_flat_mask=self.disable_flat_mask,
        )
        self.graph_s8 = ControlledMultiScaleHydroGraphBlock(
            channels=mid_dim,
            num_layers=2,
            dropout=dropout * 0.5,
            isotropic=self.isotropic,
            permute_d8=self.permute_d8,
            disable_flat_mask=self.disable_flat_mask,
        )
        self.graph_s16 = ControlledMultiScaleHydroGraphBlock(
            channels=mid_dim,
            num_layers=1,
            dropout=dropout * 0.5,
            isotropic=self.isotropic,
            permute_d8=self.permute_d8,
            disable_flat_mask=self.disable_flat_mask,
        )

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

        u_obs = compute_variant_u_obs(
            u_mode=self.variant,
            s1=s1,
            covariates_v2=covariates_v2,
            logits_base=logits_base,
            clear_vis_full=clear_vis_full,
            disable_coastal_damping=self.disable_flat_mask,
        )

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

        g16_in = (
            F.avg_pool2d(g8_raw, kernel_size=2, stride=2)
            if (g8_raw.shape[-2] >= 4 and g8_raw.shape[-1] >= 4)
            else g8_raw
        )
        g16_raw, d16 = self.graph_s16(g16_in, covariates_v2=covariates_v2, flow_dir=flow_dir)
        g16 = F.interpolate(g16_raw, size=(Hf, Wf), mode="bilinear", align_corners=False)

        delta_s4 = self.out_conv(self.fuse_head(torch.cat([g4, g8, g16], dim=1)))
        delta_full = F.interpolate(delta_s4, size=(H, W), mode="bilinear", align_corners=False)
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


def build_controlled_graph_model(variant: str, a3_ckpt: Optional[Path] = None) -> nn.Module:
    """Build exact `Ours_Full` with `kalman_hydro_graph` replaced by ControlledKalmanHydroGraphRefiner."""
    model = build_v2_model(
        mode="OURS_FULL",
        backbone_name="convnext_tiny.fb_in22k_ft_in1k_384",
        pretrained=False,
        dec_dim=128,
        graph_layers=2,
        dropout=0.10,
    )
    model.kalman_hydro_graph = ControlledKalmanHydroGraphRefiner(
        variant=variant,
        feat_channels=128,
        mid_dim=96,
        dropout=0.10,
    )
    if a3_ckpt is not None:
        load_a3_base_weights(model, a3_ckpt)
    return model


def soft_hydraulic_consistency_loss_no_flat_mask(
    probs: torch.Tensor,
    covariates_v2: torch.Tensor,
    valid_mask: torch.Tensor,
    stride: int = 4,
    tau_mono: float = 0.03,
    elev_drop_thresh: float = 0.6,
    tau_hand: float = 4.0,
) -> torch.Tensor:
    """Exact replica of `soft_hydraulic_consistency_loss` WITHOUT the coastal/flat mask
    (`elev < 5 m` or `slope < 0.2 deg` gating disabled -> coastal_mask_edge ≡ 1, mono_terrain_gate ≡ 1)."""
    if valid_mask.ndim == 3:
        valid_mask = valid_mask.unsqueeze(1)

    p = probs.float()
    elev = covariates_v2[:, COV_V2_IDX["elevation_m"] : COV_V2_IDX["elevation_m"] + 1].float()
    hand = covariates_v2[:, COV_V2_IDX["hand_m"] : COV_V2_IDX["hand_m"] + 1].float()
    built = covariates_v2[:, COV_V2_IDX["wc_builtup"] : COV_V2_IDX["wc_builtup"] + 1].float()
    v = valid_mask.float()

    if stride > 1:
        p = F.avg_pool2d(p, kernel_size=stride, stride=stride)
        elev = F.avg_pool2d(elev, kernel_size=stride, stride=stride)
        hand = F.avg_pool2d(hand, kernel_size=stride, stride=stride)
        built = F.avg_pool2d(built, kernel_size=stride, stride=stride)
        v = F.avg_pool2d(v, kernel_size=stride, stride=stride).clamp(0.0, 1.0)

    p_n, in_bounds = gather_8_neighbors(p, pad_mode="replicate")
    elev_n, _ = gather_8_neighbors(elev, pad_mode="replicate")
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

    dz_down = elev.unsqueeze(1) - elev_n
    w_grav = (
        torch.sigmoid((dz_down - elev_drop_thresh) / 0.5)
        * torch.exp(-((hand.unsqueeze(1) - hand_n).abs()) / max(tau_hand, 1e-3))
        * torch.sigmoid((20.0 - hand.unsqueeze(1)) / 4.0)
        * edge_valid
    )
    viol = F.relu(p.unsqueeze(1) - p_n - tau_mono)
    loss_mono = (w_grav * viol).sum() / w_grav.sum().clamp(min=1.0)

    w_eq = (
        torch.exp(-(dz_down.abs()) / 0.35)
        * torch.exp(-((hand.unsqueeze(1) - hand_n).abs()) / 0.60)
        * torch.sigmoid((12.0 - hand.unsqueeze(1)) / 3.0)
        * edge_valid
    )
    loss_eq = (w_eq * (p.unsqueeze(1) - p_n).pow(2)).sum() / w_eq.sum().clamp(min=1.0)
    return loss_mono + 0.25 * loss_eq


class ControlledPhysicsDistillFloodLoss(PhysicsDistillFloodLoss):
    """Exact PhysicsDistillFloodLoss with optional `disable_flat_mask=True` for T3_NoFlatMask."""

    def __init__(self, disable_flat_mask: bool = False, **kwargs):
        super().__init__(**kwargs)
        self.disable_flat_mask = bool(disable_flat_mask)

    def forward(self, outputs: Dict[str, Any], batch: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        if not self.disable_flat_mask:
            return super().forward(outputs, batch)

        # Call parent with lambda_hydro=0, then add unmasked L_hydro cleanly
        saved_lh = self.lambda_hydro
        self.lambda_hydro = 0.0
        res = super().forward(outputs, batch)
        self.lambda_hydro = saved_lh

        cov = batch.get("covariates_v2")
        if saved_lh > 0.0 and cov is not None:
            label = batch["label"]
            valid = (label != self.ignore_index).unsqueeze(1).float()
            fused_probs = outputs["probs"]
            sar_probs = outputs.get("sar_probs", fused_probs)
            u_obs_f = outputs.get("u_obs_fused")
            v_fused = valid * u_obs_f.detach().float() if u_obs_f is not None else valid
            h_f = soft_hydraulic_consistency_loss_no_flat_mask(
                probs=fused_probs, covariates_v2=cov, valid_mask=v_fused, stride=self.hydro_stride
            )
            if "sar_probs" in outputs and outputs["sar_probs"] is not fused_probs:
                u_obs_s = outputs.get("u_obs_sar")
                v_sar = valid * u_obs_s.detach().float() if u_obs_s is not None else valid
                h_s = soft_hydraulic_consistency_loss_no_flat_mask(
                    probs=sar_probs, covariates_v2=cov, valid_mask=v_sar, stride=self.hydro_stride
                )
                loss_hydro = 0.5 * (h_f + h_s)
            else:
                loss_hydro = h_f
            res["hydro"] = loss_hydro.detach()
            res["total"] = res["total"] + saved_lh * loss_hydro
        return res


# ---------------------------------------------------------------------------
# Controlled Microwave Gate Subclass for E4 (2x2 Factorial)
# ---------------------------------------------------------------------------

class FactorialMicrowavePhysicsGatingBlock(MicrowavePhysicsGatingBlock):
    """Parameter-identical MicrowavePhysicsGatingBlock allowing independent toggle of
    `enable_sand_gate` and `enable_canopy_gate` for the E4 2x2 factorial ablation."""

    def __init__(self, feat_channels: int, enable_sand_gate: bool = True, enable_canopy_gate: bool = True):
        super().__init__(feat_channels=feat_channels)
        self.enable_sand_gate = bool(enable_sand_gate)
        self.enable_canopy_gate = bool(enable_canopy_gate)

    def forward(
        self,
        feat: torch.Tensor,
        s1: torch.Tensor,
        covariates_v2: torch.Tensor,
        hydro_scalars: Optional[torch.Tensor] = None,
        jrc_perm_water: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        B, _, H, W = s1.shape
        Hf, Wf = feat.shape[-2:]

        if self.enable_sand_gate:
            s_sand = compute_specular_sand_susceptibility(
                covariates_v2=covariates_v2,
                hydro_scalars=hydro_scalars,
                jrc_perm_water=jrc_perm_water,
            )
        else:
            s_sand = torch.zeros((B, 1, H, W), device=feat.device, dtype=feat.dtype)

        if self.enable_canopy_gate:
            d_canopy = compute_canopy_double_bounce_prior(s1=s1, covariates_v2=covariates_v2)
        else:
            d_canopy = torch.zeros((B, 1, H, W), device=feat.device, dtype=feat.dtype)

        dvv_n = (covariates_v2[:, COV_V2_IDX["delta_vv"] : COV_V2_IDX["delta_vv"] + 1] / 5.0).clamp(-6.0, 6.0)
        dvh_n = (covariates_v2[:, COV_V2_IDX["delta_vh"] : COV_V2_IDX["delta_vh"] + 1] / 5.0).clamp(-6.0, 6.0)
        ndvi = covariates_v2[:, COV_V2_IDX["ndvi_pre"] : COV_V2_IDX["ndvi_pre"] + 1].clamp(-1.0, 1.0)
        hand_n = (
            torch.log1p(covariates_v2[:, COV_V2_IDX["hand_m"] : COV_V2_IDX["hand_m"] + 1].clamp(min=0.0)) / 4.0
        ).clamp(0.0, 2.5)

        if hydro_scalars is not None:
            precip_n = (
                (torch.log1p(hydro_scalars[:, HYDRO_SCALAR_IDX["precip_7d_mm"]].clamp(min=0.0)) / 5.0)
                .view(B, 1, 1, 1)
                .expand(B, 1, H, W)
            )
            sm_pct = (
                hydro_scalars[:, HYDRO_SCALAR_IDX["sm_pct_scalar"]].clamp(0.0, 1.0).view(B, 1, 1, 1).expand(B, 1, H, W)
            )
        else:
            precip_n = torch.full((B, 1, H, W), 0.5, device=feat.device, dtype=feat.dtype)
            sm_pct = torch.full((B, 1, H, W), 0.5, device=feat.device, dtype=feat.dtype)

        cond_full = torch.cat([s_sand, d_canopy, dvv_n, dvh_n, ndvi, hand_n, precip_n, sm_pct], dim=1)
        cond = (
            F.interpolate(cond_full, size=(Hf, Wf), mode="bilinear", align_corners=False)
            if (Hf, Wf) != (H, W)
            else cond_full
        )

        if not self.enable_sand_gate and not self.enable_canopy_gate:
            # No-Gates: strictly disable FiLM modulation & logit bias while keeping identical param count
            _touch = 0.0 * self.cond_net(cond).sum() + 0.0 * (self.raw_w_sand + self.raw_w_db)
            gated_feat = feat + _touch
            logit_bias = torch.zeros((B, 1, H, W), device=feat.device, dtype=feat.dtype)
            w_sand = torch.tensor(0.0, device=feat.device)
            w_db = torch.tensor(0.0, device=feat.device)
        else:
            gamma_beta = self.cond_net(cond)
            gamma, beta = gamma_beta.chunk(2, dim=1)
            gated_feat = feat * (1.0 + 0.5 * torch.tanh(gamma)) + beta
            w_sand = F.softplus(self.raw_w_sand) if self.enable_sand_gate else torch.tensor(0.0, device=feat.device)
            w_db = F.softplus(self.raw_w_db) if self.enable_canopy_gate else torch.tensor(0.0, device=feat.device)
            logit_bias = (w_db * d_canopy - w_sand * s_sand).clamp(-4.0, 4.0)

        return gated_feat, logit_bias, {
            "s_sand": s_sand,
            "d_canopy": d_canopy,
            "w_sand": w_sand.detach(),
            "w_db": w_db.detach(),
        }


# ---------------------------------------------------------------------------
# E6 Sentinel-2 Only Deep Baseline (Zero SAR, Zero Terrain)
# ---------------------------------------------------------------------------

class S2OnlyDeepBaseline(nn.Module):
    """Sentinel-2-only deep segmentation baseline (ZERO SAR, ZERO terrain) using `smp`."""

    def __init__(self, arch: str = "segformer", encoder_name: str = "mit_b2", pretrained: bool = True):
        super().__init__()
        self.arch = arch.lower()
        self.encoder_name = encoder_name
        if self.arch == "segformer":
            self.net = smp.Segformer(
                encoder_name=encoder_name,
                encoder_weights="imagenet" if pretrained else None,
                in_channels=16,
                classes=1,
            )
        elif self.arch == "upernet":
            self.net = smp.UPerNet(
                encoder_name=encoder_name,
                encoder_weights=True if pretrained else None,
                in_channels=16,
                classes=1,
            )
        else:
            raise ValueError(f"Unsupported S2-only arch: {arch}")

    def forward_batch(
        self,
        batch: Dict[str, Any],
        force_s1_only: bool = False,
        include_teacher: bool = False,
    ) -> Dict[str, Any]:
        s2 = batch["s2"]
        B, _, H, W = s2.shape
        if force_s1_only:
            opt16 = torch.zeros((B, 16, H, W), device=s2.device, dtype=s2.dtype)
        else:
            opt16, _ = prepare_optical_inputs(
                s2,
                s2_cloud_prob=batch.get("s2_cloud_prob"),
                s2_valid_mask=batch.get("s2_valid_mask"),
            )
        logits = self.net(opt16)
        if logits.shape[-2:] != (H, W):
            logits = F.interpolate(logits, size=(H, W), mode="bilinear", align_corners=False)
        probs = torch.sigmoid(logits)
        return {"logits": logits, "probs": probs, "sar_logits": logits, "sar_probs": probs, "diagnostics": {}}


# ---------------------------------------------------------------------------
# Validation-Only Temperature Calibration & Dual-Task OOD Evaluation
# ---------------------------------------------------------------------------

def compute_ece_from_bins(cnt: np.ndarray, psum: np.ndarray, ysum: np.ndarray) -> float:
    n = int(cnt.sum())
    if n <= 0:
        return 0.0
    ece = 0.0
    for i in range(len(cnt)):
        if cnt[i] > 0:
            ece += (cnt[i] / n) * abs((ysum[i] / cnt[i]) - (psum[i] / cnt[i]))
    return float(ece)


@torch.no_grad()
def fit_validation_temperature(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    force_s1_only: bool,
    t_bounds: Tuple[float, float] = (0.25, 8.0),
) -> Dict[str, float]:
    """Fit a single scalar temperature `T` strictly on geographic Validation split (`Pakistan + Mekong`)."""
    model.eval()
    zs, ys = [], []
    for batch in val_loader:
        b = {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
        if not force_s1_only:
            b = apply_cloud_filter(b)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model.forward_batch(b, force_s1_only=force_s1_only, include_teacher=False)
        lbl = b["label"]
        valid = lbl >= 0
        if valid.any():
            zs.append(out["logits"].squeeze(1).float()[valid].cpu())
            ys.append((lbl[valid] == 1).float().cpu())
    z_all = torch.cat(zs, dim=0)
    y_all = torch.cat(ys, dim=0)

    def _nll(t_val: float) -> float:
        return float(F.binary_cross_entropy_with_logits(z_all / float(t_val), y_all, reduction="mean").item())

    raw_nll = _nll(1.0)
    opt = minimize_scalar(_nll, bounds=t_bounds, method="bounded", options={"xatol": 1e-4})
    return {
        "temperature": float(opt.x),
        "val_nll_raw": float(raw_nll),
        "val_nll_cal": float(opt.fun),
        "val_valid_pixels": int(z_all.numel()),
    }


def _metrics_from_conf(tp: int, fp: int, fn: int, tn: int = 0) -> Dict[str, float]:
    iou = tp / max(1, tp + fp + fn)
    f1 = (2 * tp) / max(1, 2 * tp + fp + fn)
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    fpr = fp / max(1, fp + tn)
    return {"iou": float(iou), "f1": float(f1), "precision": float(prec), "recall": float(rec), "fpr": float(fpr)}


def aggregate_dual_task_metrics(per_chip_rows: List[Dict[str, Any]]) -> Tuple[Dict[str, float], List[Dict[str, Any]]]:
    """Compute Pooled AND Event-Macro metrics for BOTH Total Water and Temporary Flood-Only."""
    df = pd.DataFrame(per_chip_rows)
    ev_rows: List[Dict[str, Any]] = []
    for ev in OOD_EVENTS:
        sub = df[df["event"] == ev]
        tot_m = _metrics_from_conf(int(sub["tot_tp"].sum()), int(sub["tot_fp"].sum()), int(sub["tot_fn"].sum()), int(sub["tot_tn"].sum()))
        tmp_m = _metrics_from_conf(int(sub["tmp_tp"].sum()), int(sub["tmp_fp"].sum()), int(sub["tmp_fn"].sum()), int(sub["tmp_tn"].sum()))
        up_fpr = float(sub["upland_fp"].sum() / max(1, sub["upland_neg"].sum()))
        sand_fpr = float(sub["sand_fp"].sum() / max(1, sub["sand_neg"].sum()))
        bare_fpr = float(sub["bare_fp"].sum() / max(1, sub["bare_neg"].sum()))
        ev_rows.append(
            {
                "event": ev,
                "n_chips": int(len(sub)),
                "total_water_iou": tot_m["iou"],
                "total_water_f1": tot_m["f1"],
                "total_water_prec": tot_m["precision"],
                "total_water_rec": tot_m["recall"],
                "temp_flood_iou": tmp_m["iou"],
                "temp_flood_f1": tmp_m["f1"],
                "temp_flood_prec": tmp_m["precision"],
                "temp_flood_rec": tmp_m["recall"],
                "upland_fpr": up_fpr,
                "sand_fpr": sand_fpr,
                "bare_fpr": bare_fpr,
            }
        )

    tot_pool = _metrics_from_conf(int(df["tot_tp"].sum()), int(df["tot_fp"].sum()), int(df["tot_fn"].sum()), int(df["tot_tn"].sum()))
    tmp_pool = _metrics_from_conf(int(df["tmp_tp"].sum()), int(df["tmp_fp"].sum()), int(df["tmp_fn"].sum()), int(df["tmp_tn"].sum()))
    ev_df = pd.DataFrame(ev_rows)

    summary = {
        "pooled_total_iou": tot_pool["iou"],
        "pooled_total_f1": tot_pool["f1"],
        "pooled_total_prec": tot_pool["precision"],
        "pooled_total_rec": tot_pool["recall"],
        "event_macro_total_iou": float(ev_df["total_water_iou"].mean()),
        "event_macro_total_f1": float(ev_df["total_water_f1"].mean()),
        "event_macro_total_prec": float(ev_df["total_water_prec"].mean()),
        "event_macro_total_rec": float(ev_df["total_water_rec"].mean()),
        "pooled_temp_iou": tmp_pool["iou"],
        "pooled_temp_f1": tmp_pool["f1"],
        "pooled_temp_prec": tmp_pool["precision"],
        "pooled_temp_rec": tmp_pool["recall"],
        "event_macro_temp_iou": float(ev_df["temp_flood_iou"].mean()),
        "event_macro_temp_f1": float(ev_df["temp_flood_f1"].mean()),
        "event_macro_temp_prec": float(ev_df["temp_flood_prec"].mean()),
        "event_macro_temp_rec": float(ev_df["temp_flood_rec"].mean()),
        "upland_fpr": float(df["upland_fp"].sum() / max(1, df["upland_neg"].sum())),
        "sand_fpr": float(df["sand_fp"].sum() / max(1, df["sand_neg"].sum())),
        "bare_fpr": float(df["bare_fp"].sum() / max(1, df["bare_neg"].sum())),
        "bare_sand_v4_fpr": float(df["bare_sand_v4_fp"].sum() / max(1, df["bare_sand_v4_neg"].sum())),
    }
    return summary, ev_rows


def compute_boundary_counts_for_chip(
    pred: np.ndarray,
    y: np.ndarray,
    valid: np.ndarray,
    region_mask: Optional[np.ndarray] = None,
    tolerances: Sequence[int] = (1, 2, 3),
) -> Dict[int, Dict[str, int]]:
    """Compute exact accumulable Boundary F1 & Boundary IoU pixel counts at tolerances d in {1,2,3} px.

    Definitions:
      - 1-px internal boundary of mask M: `B(M) = M & (~binary_erosion(M))` restricted to `valid`.
      - Boundary F1 counts at tolerance d:
          * `bp_hit`: |B_P & region & (EDT(~B_G) <= d)|
          * `bp_tot`: |B_P & region|
          * `bg_hit`: |B_G & region & (EDT(~B_P) <= d)|
          * `bg_tot`: |B_G & region|
      - Boundary IoU (Cheng et al., CVPR 2021) at band width d:
          * `G_d = y & valid & (EDT(y) <= d)` (water pixels within distance d of boundary)
          * `P_d = pred & valid & (EDT(pred) <= d)`
          * `biou_inter`: |(G_d & P_d) & region|
          * `biou_union`: |(G_d | P_d) & region|
    """
    reg = valid if region_mask is None else (valid & region_mask)
    y_v = y & valid
    p_v = pred & valid

    # Internal 1-px contours (4-connected erosion via default structure)
    bg = y_v & (~binary_erosion(y_v, border_value=0))
    bp = p_v & (~binary_erosion(p_v, border_value=0))

    dt_to_bg = distance_transform_edt(~bg) if bg.any() else np.full(y.shape, 1e6, dtype=np.float32)
    dt_to_bp = distance_transform_edt(~bp) if bp.any() else np.full(y.shape, 1e6, dtype=np.float32)

    # Distance from interior to exterior (for Boundary IoU band of width d)
    dt_in_y = distance_transform_edt(y_v) if y_v.any() else np.zeros(y.shape, dtype=np.float32)
    dt_in_p = distance_transform_edt(p_v) if p_v.any() else np.zeros(y.shape, dtype=np.float32)

    bg_reg = bg & reg
    bp_reg = bp & reg
    bg_tot = int(bg_reg.sum())
    bp_tot = int(bp_reg.sum())

    out: Dict[int, Dict[str, int]] = {}
    for d in tolerances:
        d_f = float(d)
        bp_hit = int((bp_reg & (dt_to_bg <= d_f)).sum())
        bg_hit = int((bg_reg & (dt_to_bp <= d_f)).sum())

        g_band = y_v & (dt_in_y <= d_f) & reg
        p_band = p_v & (dt_in_p <= d_f) & reg
        biou_inter = int((g_band & p_band).sum())
        biou_union = int((g_band | p_band).sum())

        out[int(d)] = {
            "bp_hit": bp_hit,
            "bp_tot": bp_tot,
            "bg_hit": bg_hit,
            "bg_tot": bg_tot,
            "biou_inter": biou_inter,
            "biou_union": biou_union,
        }
    return out


def finalize_boundary_metrics(counts: Dict[str, int]) -> Dict[str, float]:
    prec = counts["bp_hit"] / max(1, counts["bp_tot"])
    rec = counts["bg_hit"] / max(1, counts["bg_tot"])
    bf1 = (2.0 * prec * rec) / max(1e-12, prec + rec) if (prec + rec) > 0 else 0.0
    biou = counts["biou_inter"] / max(1, counts["biou_union"])
    return {
        "boundary_f1": float(bf1),
        "boundary_prec": float(prec),
        "boundary_rec": float(rec),
        "boundary_iou": float(biou),
        "gt_boundary_px": int(counts["bg_tot"]),
        "pred_boundary_px": int(counts["bp_tot"]),
    }


@torch.no_grad()
def evaluate_dual_ood(
    model: nn.Module,
    test_loader: DataLoader,
    ood_occ: Dict[str, np.ndarray],
    device: torch.device,
    force_s1_only: bool,
    temperature: float = 1.0,
    compute_boundaries: bool = False,
    compute_uobs_stats: bool = False,
    ece_bins: int = 15,
) -> Dict[str, Any]:
    """Comprehensive Stage V4-2 Dual-Task OOD Evaluator (Total Water + Temporary Flood-Only,
    Pooled + Event-Macro, Calibrated ECE/Brier, optional Boundary F1/IoU & U_obs risk-coverage)."""
    model.eval()
    per_chip: List[Dict[str, Any]] = []

    cal_cnt_tot = np.zeros(ece_bins, dtype=np.int64)
    cal_psum_tot = np.zeros(ece_bins, dtype=np.float64)
    cal_ysum_tot = np.zeros(ece_bins, dtype=np.float64)
    brier_tot_sum = 0.0
    n_val_tot = 0

    cal_cnt_tmp = np.zeros(ece_bins, dtype=np.int64)
    cal_psum_tmp = np.zeros(ece_bins, dtype=np.float64)
    cal_ysum_tmp = np.zeros(ece_bins, dtype=np.float64)
    brier_tmp_sum = 0.0
    n_val_tmp = 0

    # Optional boundary accumulators: task -> regime -> tol -> dict
    regimes = ("all_valid", "clear_narrow_channel", "cloud_occluded", "dense_canopy_ndvi045")
    tols = (1, 2, 3)
    b_acc: Dict[str, Dict[str, Dict[int, Dict[str, int]]]] = {}
    if compute_boundaries:
        for task in ("total_water", "temp_flood"):
            b_acc[task] = {
                rg: {
                    d: {"bp_hit": 0, "bp_tot": 0, "bg_hit": 0, "bg_tot": 0, "biou_inter": 0, "biou_union": 0}
                    for d in tols
                }
                for rg in regimes
            }

    # Optional U_obs risk-coverage / correlation subsample (stride 8 -> ~400k pixels across 113 chips)
    u_samples: List[np.ndarray] = []
    err_samples: List[np.ndarray] = []
    sqerr_samples: List[np.ndarray] = []
    base_err_samples: List[np.ndarray] = []
    u_obs_sum = 0.0
    u_obs_n = 0

    for batch in test_loader:
        b = {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
        if not force_s1_only:
            b = apply_cloud_filter(b)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model.forward_batch(b, force_s1_only=force_s1_only, include_teacher=False)

        logits_f = out["logits"].float()
        probs_cal = torch.sigmoid(logits_f / float(temperature)).squeeze(1).cpu().numpy()
        p_base_np = (
            torch.sigmoid(out["fused_logits_base"].float()).squeeze(1).cpu().numpy()
            if "fused_logits_base" in out and out["fused_logits_base"] is not None
            else torch.sigmoid(logits_f).squeeze(1).cpu().numpy()
        )
        u_obs_t = out.get("u_obs_fused")
        u_obs_np = u_obs_t.float().squeeze(1).cpu().numpy() if u_obs_t is not None else None

        cov_t = b["covariates_v2"].float()
        s_sand_np = (
            compute_specular_sand_susceptibility(
                cov_t, hydro_scalars=b["hydro_scalars"].float(), jrc_perm_water=b["jrc_perm_water"]
            )
            .squeeze(1)
            .cpu()
            .numpy()
        )
        lbl_np = b["label"].cpu().numpy()
        cov_np = cov_t.cpu().numpy()
        vis_np = (
            ((b["s2_valid_mask"].cpu().numpy() > 0) & (b["s2_cloud_prob"].cpu().numpy() < 0.5))
            if not force_s1_only
            else np.zeros_like(lbl_np, dtype=bool)
        )

        for i in range(probs_cal.shape[0]):
            cid = str(batch["chip_id"][i])
            ev = str(batch["event"][i])
            p = probs_cal[i]
            pred = p >= 0.50
            lbl = lbl_np[i]
            valid = lbl >= 0
            y = lbl == 1
            occ80 = ood_occ[cid] >= 80
            valid_tmp = valid & (~occ80)

            tot_tp = int((pred & y & valid).sum())
            tot_fp = int((pred & (~y) & valid).sum())
            tot_fn = int(((~pred) & y & valid).sum())
            tot_tn = int(((~pred) & (~y) & valid).sum())

            tmp_tp = int((pred & y & valid_tmp).sum())
            tmp_fp = int((pred & (~y) & valid_tmp).sum())
            tmp_fn = int(((~pred) & y & valid_tmp).sum())
            tmp_tn = int(((~pred) & (~y) & valid_tmp).sum())

            hand = cov_np[i, COV_V2_IDX["hand_m"]]
            elev = cov_np[i, COV_V2_IDX["elevation_m"]]
            slope = cov_np[i, COV_V2_IDX["slope_deg"]]
            ndvi = cov_np[i, COV_V2_IDX["ndvi_pre"]]
            pre_vv = cov_np[i, COV_V2_IDX["s1_pre_vv"]]
            wc_bare = cov_np[i, COV_V2_IDX["wc_bare_sparse"]] > 0.5
            sand_risk = s_sand_np[i] > 0.25

            up_neg = valid & (hand > 15.0) & (~y)
            sand_neg = valid & sand_risk & (~y)
            bare_neg = valid & wc_bare & (hand > 10.0) & (~y)
            bare_sand_v4_neg = valid & wc_bare & (pre_vv < -16.0) & (hand > 5.0) & (~y)

            per_chip.append(
                {
                    "chip_id": cid,
                    "event": ev,
                    "median_elev_m": float(np.median(elev[valid])) if valid.any() else float("nan"),
                    "frac_elev_lt5": float((elev[valid] < 5.0).mean()) if valid.any() else 0.0,
                    "frac_slope_lt02": float((slope[valid] < 0.2).mean()) if valid.any() else 0.0,
                    "tot_tp": tot_tp,
                    "tot_fp": tot_fp,
                    "tot_fn": tot_fn,
                    "tot_tn": tot_tn,
                    "tot_iou": tot_tp / max(1, tot_tp + tot_fp + tot_fn),
                    "tmp_tp": tmp_tp,
                    "tmp_fp": tmp_fp,
                    "tmp_fn": tmp_fn,
                    "tmp_tn": tmp_tn,
                    "tmp_iou": tmp_tp / max(1, tmp_tp + tmp_fp + tmp_fn),
                    "upland_fp": int((pred & up_neg).sum()),
                    "upland_neg": int(up_neg.sum()),
                    "sand_fp": int((pred & sand_neg).sum()),
                    "sand_neg": int(sand_neg.sum()),
                    "bare_fp": int((pred & bare_neg).sum()),
                    "bare_neg": int(bare_neg.sum()),
                    "bare_sand_v4_fp": int((pred & bare_sand_v4_neg).sum()),
                    "bare_sand_v4_neg": int(bare_sand_v4_neg.sum()),
                }
            )

            # Calibration on Total Water valid pixels
            if valid.any():
                pv = p[valid]
                yv = y[valid].astype(np.float64)
                brier_tot_sum += float(((pv - yv) ** 2).sum())
                n_val_tot += int(pv.size)
                bidx = np.clip((pv * ece_bins).astype(np.int64), 0, ece_bins - 1)
                cal_cnt_tot += np.bincount(bidx, minlength=ece_bins)
                cal_psum_tot += np.bincount(bidx, weights=pv, minlength=ece_bins)
                cal_ysum_tot += np.bincount(bidx, weights=yv, minlength=ece_bins)

            # Calibration on Temporary Flood-Only valid pixels
            if valid_tmp.any():
                pv_t = p[valid_tmp]
                yv_t = y[valid_tmp].astype(np.float64)
                brier_tmp_sum += float(((pv_t - yv_t) ** 2).sum())
                n_val_tmp += int(pv_t.size)
                bidx_t = np.clip((pv_t * ece_bins).astype(np.int64), 0, ece_bins - 1)
                cal_cnt_tmp += np.bincount(bidx_t, minlength=ece_bins)
                cal_psum_tmp += np.bincount(bidx_t, weights=pv_t, minlength=ece_bins)
                cal_ysum_tmp += np.bincount(bidx_t, weights=yv_t, minlength=ece_bins)

            if compute_boundaries:
                y_v = y & valid
                if y_v.any():
                    dt_w = distance_transform_edt(y_v)
                    narrow_w = y_v & (dt_w <= 3.0)
                    narrow_clear = binary_dilation(narrow_w, iterations=3) & vis_np[i]
                else:
                    narrow_clear = np.zeros_like(valid, dtype=bool)
                cloud_reg = ~vis_np[i]
                canopy_reg = ndvi >= 0.45

                reg_masks = {
                    "all_valid": None,
                    "clear_narrow_channel": narrow_clear,
                    "cloud_occluded": cloud_reg,
                    "dense_canopy_ndvi045": canopy_reg,
                }
                for task_name, v_mask in (("total_water", valid), ("temp_flood", valid_tmp)):
                    for rg, rmask in reg_masks.items():
                        c_map = compute_boundary_counts_for_chip(pred, y, v_mask, region_mask=rmask, tolerances=tols)
                        for d in tols:
                            for k, val in c_map[d].items():
                                b_acc[task_name][rg][d][k] += val

            if compute_uobs_stats and u_obs_np is not None:
                ui = u_obs_np[i]
                if valid.any():
                    u_obs_sum += float(ui[valid].sum())
                    u_obs_n += int(valid.sum())
                # Deterministic 8x8 spatial subsample for risk-coverage & Spearman/AUROC
                sub_v = valid[::8, ::8]
                if sub_v.any():
                    u_s = ui[::8, ::8][sub_v].astype(np.float32)
                    y_s = y[::8, ::8][sub_v].astype(np.float32)
                    p_s = p[::8, ::8][sub_v].astype(np.float32)
                    pb_s = p_base_np[i][::8, ::8][sub_v].astype(np.float32)
                    u_samples.append(u_s)
                    err_samples.append(((p_s >= 0.5) != (y_s > 0.5)).astype(np.float32))
                    sqerr_samples.append(((pb_s - y_s) ** 2).astype(np.float32))
                    base_err_samples.append(((pb_s >= 0.5) != (y_s > 0.5)).astype(np.float32))

    summary, event_rows = aggregate_dual_task_metrics(per_chip)
    summary["ece_total"] = compute_ece_from_bins(cal_cnt_tot, cal_psum_tot, cal_ysum_tot)
    summary["brier_total"] = float(brier_tot_sum / max(1, n_val_tot))
    summary["ece_temp"] = compute_ece_from_bins(cal_cnt_tmp, cal_psum_tmp, cal_ysum_tmp)
    summary["brier_temp"] = float(brier_tmp_sum / max(1, n_val_tmp))
    summary["temperature"] = float(temperature)
    if u_obs_n > 0:
        summary["u_obs_mean_valid"] = float(u_obs_sum / u_obs_n)

    out_dict: Dict[str, Any] = {
        "summary": summary,
        "per_event": event_rows,
        "per_chip": per_chip,
    }

    if compute_boundaries:
        b_final: Dict[str, Dict[str, Dict[int, Dict[str, float]]]] = {}
        for task in ("total_water", "temp_flood"):
            b_final[task] = {}
            for rg in regimes:
                b_final[task][rg] = {d: finalize_boundary_metrics(b_acc[task][rg][d]) for d in tols}
        out_dict["boundaries"] = b_final

    if compute_uobs_stats and u_samples:
        u_all = np.concatenate(u_samples)
        e_base = np.concatenate(base_err_samples)
        sq_base = np.concatenate(sqerr_samples)
        e_full = np.concatenate(err_samples)

        u_std = float(np.std(u_all))
        if u_std > 1e-8 and float(np.std(e_base)) > 1e-8:
            rho_err = float(spearmanr(u_all, e_base).statistic)
            r_err = float(pearsonr(u_all, e_base).statistic)
            rho_sq = float(spearmanr(u_all, sq_base).statistic)
            auroc_err = float(roc_auc_score(e_base.astype(np.int32), u_all))
        else:
            rho_err = r_err = rho_sq = 0.0
            auroc_err = 0.5

        # Risk-coverage curve (ascending U_obs: lowest uncertainty = highest reliability first)
        order = np.argsort(u_all, kind="mergesort")
        e_sorted = e_base[order]
        sq_sorted = sq_base[order]
        n = len(e_sorted)
        cov_grid = np.linspace(0.1, 1.0, 10)
        rc_points = []
        risks_err = []
        risks_sq = []
        for cov in cov_grid:
            k = max(1, int(round(cov * n)))
            rk = float(e_sorted[:k].mean())
            rk_sq = float(sq_sorted[:k].mean())
            risks_err.append(rk)
            risks_sq.append(rk_sq)
            rc_points.append({"coverage": round(float(cov), 2), "selective_err_rate": rk, "selective_brier": rk_sq})

        # Compute AURC over fine 100-point grid & Excess-AURC vs oracle
        fine_cov = np.linspace(0.01, 1.0, 100)
        cum_e = np.cumsum(e_sorted)
        idxs = np.clip((fine_cov * n).astype(np.int64) - 1, 0, n - 1)
        fine_risk = cum_e[idxs] / (idxs + 1)
        aurc = float(np.trapezoid(fine_risk, fine_cov))
        # Oracle AURC (all 0-error pixels first)
        e_oracle = np.sort(e_base)
        cum_o = np.cumsum(e_oracle)
        oracle_aurc = float(np.trapezoid(cum_o[idxs] / (idxs + 1), fine_cov))
        e_aurc = aurc - oracle_aurc

        out_dict["u_obs_diagnostics"] = {
            "spearman_base_err": rho_err,
            "pearson_base_err": r_err,
            "spearman_base_sqerr": rho_sq,
            "auroc_base_err": auroc_err,
            "aurc_base_err": aurc,
            "oracle_aurc": oracle_aurc,
            "e_aurc_base_err": e_aurc,
            "overall_base_err_rate": float(e_base.mean()),
            "overall_full_err_rate": float(e_full.mean()),
            "n_subsampled_px": int(n),
            "rc_curve": rc_points,
        }

    return out_dict
