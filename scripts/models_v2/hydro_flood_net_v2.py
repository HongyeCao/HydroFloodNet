"""Stage V2-2: Physics-Guided Multimodal Hydrological Graph Network with Privileged Distillation.

Key architectural guarantees:
  1. Pretrained multi-scale backbone (`timm` ConvNeXt-Tiny default, LayerNorm-only -> ZERO BatchNorm).
  2. Strict modality isolation: the SAR+Terrain student branch (`sar_encoder` -> `sar_fpn` ->
     `MicrowavePhysicsGatingBlock` -> `MultiScaleHydroGraphBlock` -> `sar_head`) NEVER touches S2.
  3. Cloud-Gated Residual Optical Fusion: `fused_logits = sar_logits + clear_vis * opt_delta_logits`.
     When S2 is absent or fully masked (`clear_vis == 0`), `fused_logits == sar_logits` bit-exact
     with zero normalization drift.
  4. Privileged Cross-Modal Distillation (LUPI): during training, clean un-dropped `s2_teacher`
     drives an asynchronous Optical Teacher Branch (with detached SAR features so the SAR encoder
     cannot cheat), producing `teacher_embed` and `teacher_logits` to distill into the SAR student.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from .hydro_graph_v2 import KalmanHydroGraphRefiner, MultiScaleHydroGraphBlock
from .physics_gates_v2 import (
    MicrowavePhysicsGatingBlock,
    _group_norm,
    prepare_optical_inputs,
    prepare_sar_terrain_inputs,
)


class GNConvBlock(nn.Module):
    """Modality-safe residual convolution block using strictly GroupNorm + SiLU."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, dropout: float = 0.0):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.gn1 = _group_norm(out_ch)
        self.act = nn.SiLU(inplace=True)
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.gn2 = _group_norm(out_ch)
        if stride != 1 or in_ch != out_ch:
            self.skip = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                _group_norm(out_ch),
            )
        else:
            self.skip = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.gn1(self.conv1(x)))
        h = self.drop(h)
        h = self.gn2(self.conv2(h))
        return self.act(h + self.skip(x))


def _adapt_timm_stem_in_chans(backbone: nn.Module, in_chans: int) -> None:
    """Adapt a timm ConvNeXt / ResNet / MiT first Conv2d from 3 channels to `in_chans`
    while preserving exact pretrained RGB weights in channels 0..2."""
    if in_chans == 3:
        return

    # Locate the first Conv2d layer in the backbone
    first_parent = None
    first_name = None
    first_conv = None
    for parent_name, parent in backbone.named_modules():
        for child_name, child in parent.named_children():
            if isinstance(child, nn.Conv2d) and child.in_channels == 3:
                first_parent = parent
                first_name = child_name
                first_conv = child
                break
        if first_conv is not None:
            break

    if first_conv is None or first_parent is None or first_name is None:
        raise RuntimeError(f"Could not locate 3-channel stem Conv2d in backbone {type(backbone)}")

    new_conv = nn.Conv2d(
        in_channels=in_chans,
        out_channels=first_conv.out_channels,
        kernel_size=first_conv.kernel_size,
        stride=first_conv.stride,
        padding=first_conv.padding,
        dilation=first_conv.dilation,
        groups=first_conv.groups,
        bias=first_conv.bias is not None,
    )
    with torch.no_grad():
        # Copy pretrained RGB weights into the first 3 channels (VV, VH, VH-VV)
        new_conv.weight[:, :3].copy_(first_conv.weight)
        if in_chans > 3:
            # Initialize extra bi-temporal + terrain channels with gentle variance matching stem scale
            w_std = float(first_conv.weight.std().item())
            extra_scale = w_std * (3.0 / float(in_chans)) ** 0.5
            nn.init.normal_(new_conv.weight[:, 3:], mean=0.0, std=extra_scale)
        if first_conv.bias is not None and new_conv.bias is not None:
            new_conv.bias.copy_(first_conv.bias)

    setattr(first_parent, first_name, new_conv)


class OpticalEncoderV2(nn.Module):
    """Pretrained LayerNorm-only multi-scale S2 optical encoder (`convnext_atto.d2_in1k`, 3.4M params)
    paired with a 10 m high-resolution optical skip branch (GroupNorm-only, ZERO BatchNorm).

    Outputs `(feats_4scales, opt_hires_s2)` aligned to strides `[4, 8, 16, 32]` and stride `2`.
    """

    def __init__(self, in_chans: int = 16, pretrained: bool = True, dropout: float = 0.05):
        super().__init__()
        self.backbone = timm.create_model(
            "convnext_atto.d2_in1k",
            pretrained=pretrained,
            features_only=True,
            in_chans=3,
        )
        _adapt_timm_stem_in_chans(self.backbone, in_chans)
        self.out_channels = list(self.backbone.feature_info.channels())  # [40, 80, 160, 320]
        self.hires_stem = nn.Sequential(
            GNConvBlock(in_chans, 32, stride=1, dropout=0.0),
            GNConvBlock(32, 32, stride=2, dropout=0.0),
        )

    def forward(self, opt_in: torch.Tensor) -> Tuple[List[torch.Tensor], torch.Tensor]:
        feats = list(self.backbone(opt_in))
        hires = self.hires_stem(opt_in)
        return feats, hires


class PyramidPoolingV2(nn.Module):
    """LayerNorm2d Pyramid Pooling Module (UPerNet global context, ZERO BatchNorm)."""

    def __init__(self, in_ch: int, out_ch: int, bins: Sequence[int] = (1, 2, 3, 6)):
        super().__init__()
        mid = max(32, out_ch // len(bins))
        self.stages = nn.ModuleList(
            [
                nn.Sequential(
                    nn.AdaptiveAvgPool2d(b),
                    nn.Conv2d(in_ch, mid, kernel_size=1, bias=False),
                    _group_norm(mid),
                    nn.SiLU(inplace=True),
                )
                for b in bins
            ]
        )
        self.bottleneck = nn.Sequential(
            nn.Conv2d(in_ch + mid * len(bins), out_ch, kernel_size=3, padding=1, bias=False),
            _group_norm(out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hw = x.shape[-2:]
        outs = [x]
        for st in self.stages:
            outs.append(F.interpolate(st(x), size=hw, mode="bilinear", align_corners=False))
        return self.bottleneck(torch.cat(outs, dim=1))


class FPNDecoderV2(nn.Module):
    """LayerNorm2d UPerNet-PPM + FPN decoder merging 4 pyramid scales `[4, 8, 16, 32]` -> stride-4 embedding."""

    def __init__(self, in_channels: Sequence[int], dec_dim: int = 128, dropout: float = 0.1, use_ppm: bool = True):
        super().__init__()
        self.dec_dim = int(dec_dim)
        self.use_ppm = bool(use_ppm)
        if self.use_ppm:
            self.ppm = PyramidPoolingV2(in_channels[3], dec_dim, bins=(1, 2, 3, 6))
            lat_chans = in_channels[:3]
        else:
            self.ppm = None
            lat_chans = in_channels
        self.lat = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(ch, dec_dim, kernel_size=1, bias=False),
                    _group_norm(dec_dim),
                    nn.SiLU(inplace=True),
                )
                for ch in lat_chans
            ]
        )
        self.smooth = nn.ModuleList(
            [GNConvBlock(dec_dim, dec_dim, stride=1, dropout=dropout if i >= 2 else 0.0) for i in range(4)]
        )
        self.merge = nn.Sequential(
            nn.Conv2d(dec_dim * 4, dec_dim, kernel_size=3, padding=1, bias=False),
            _group_norm(dec_dim),
            nn.SiLU(inplace=True),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
        )

    def forward(self, feats: Sequence[torch.Tensor]) -> torch.Tensor:
        if self.use_ppm and self.ppm is not None:
            p4 = self.smooth[3](self.ppm(feats[3]))
        else:
            p4 = self.smooth[3](self.lat[3](feats[3]))
        p3 = self.smooth[2](
            self.lat[2](feats[2]) + F.interpolate(p4, size=feats[2].shape[-2:], mode="bilinear", align_corners=False)
        )
        p2 = self.smooth[1](
            self.lat[1](feats[1]) + F.interpolate(p3, size=feats[1].shape[-2:], mode="bilinear", align_corners=False)
        )
        p1 = self.smooth[0](
            self.lat[0](feats[0]) + F.interpolate(p2, size=feats[0].shape[-2:], mode="bilinear", align_corners=False)
        )

        target_hw = p1.shape[-2:]
        cat = torch.cat(
            [
                p1,
                F.interpolate(p2, size=target_hw, mode="bilinear", align_corners=False),
                F.interpolate(p3, size=target_hw, mode="bilinear", align_corners=False),
                F.interpolate(p4, size=target_hw, mode="bilinear", align_corners=False),
            ],
            dim=1,
        )
        return self.merge(cat)


class CloudGatedOpticalFusionDecoder(nn.Module):
    """Convex Cloud-Gated Optical Fusion Decoder (LayerNorm2d-only, ZERO BatchNorm).

    Computes a full high-resolution multimodal prediction `opt_full_logits` and a learned
    spatial trust weight `alpha_opt = clear_vis * sigmoid(trust_logit) in [0, 1]`, yielding:
        `fused_logits = (1 - alpha_opt) * sar_logits + alpha_opt * opt_full_logits`

    Dual mathematical guarantees:
      1. Whenever `clear_vis == 0` (`s1_only` mode or opaque clouds): `alpha_opt == 0` EXACTLY,
         so `fused_logits == sar_logits` bit-for-bit (ZERO negative transfer!).
      2. Whenever `clear_vis == 1` (clear optical S2): `alpha_opt` can cleanly trust the
         optical+SAR multimodal head (`~0.9+`) without being overridden by a wrong SAR logit
         on wind-roughened ocean or shallow turbid floodplains!
    """

    def __init__(
        self,
        sar_channels: Sequence[int],
        opt_channels: Sequence[int],
        dec_dim: int = 128,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.dec_dim = int(dec_dim)
        self.opt_fpn = FPNDecoderV2(opt_channels, dec_dim=dec_dim, dropout=dropout)

        # Cross-modal spatial gate predicting optical trust weight from [sar_embed, opt_embed, clear_vis]
        self.gate_conv = nn.Sequential(
            nn.Conv2d(dec_dim * 2 + 1, dec_dim // 2, kernel_size=3, padding=1, bias=False),
            _group_norm(dec_dim // 2),
            nn.SiLU(inplace=True),
            nn.Conv2d(dec_dim // 2, dec_dim, kernel_size=1),
            nn.Sigmoid(),
        )
        self.opt_refine = GNConvBlock(dec_dim * 2, dec_dim, stride=1, dropout=dropout)

        # High-resolution stride-2 optical+SAR fusion head predicting BOTH full multimodal logit & trust logit
        self.opt_up_fuse = GNConvBlock(dec_dim + 32, 64, stride=1, dropout=0.0)
        self.opt_head = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=3, padding=1, bias=False),
            _group_norm(32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 2, kernel_size=1),  # ch0: opt_full_logit, ch1: trust_logit
        )
        # Initialize trust bias positively (+1.5 -> sigmoid ≈ 0.82) when clear S2 is available
        with torch.no_grad():
            self.opt_head[-1].bias[1] = 1.5

    def forward(
        self,
        sar_embed: torch.Tensor,
        sar_logits: torch.Tensor,
        opt_feats: Sequence[torch.Tensor],
        opt_hires: torch.Tensor,
        clear_vis_full: torch.Tensor,
        out_hw: Tuple[int, int],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fuse optical pyramid onto `sar_embed` & `sar_logits` with convex cloud-visibility gating.

        Returns:
            fused_embed:   (B, dec_dim, H/4, W/4)
            fused_logits:  (B, 1, H, W) — bit-exact `sar_logits` wherever `clear_vis_full == 0`
            opt_gate_mean: scalar diagnostic tensor
        """
        Hf, Wf = sar_embed.shape[-2:]
        opt_embed = self.opt_fpn(opt_feats)
        if opt_embed.shape[-2:] != (Hf, Wf):
            opt_embed = F.interpolate(opt_embed, size=(Hf, Wf), mode="bilinear", align_corners=False)

        vis_f = F.interpolate(clear_vis_full, size=(Hf, Wf), mode="area").clamp(0.0, 1.0)
        gate = self.gate_conv(torch.cat([sar_embed, opt_embed, vis_f], dim=1))
        eff_gate = vis_f * gate  # EXACTLY 0 when vis_f == 0

        delta_embed = self.opt_refine(torch.cat([sar_embed, opt_embed * eff_gate], dim=1))
        fused_embed = sar_embed + eff_gate * delta_embed

        vis_s2 = F.interpolate(clear_vis_full, size=opt_hires.shape[-2:], mode="area").clamp(0.0, 1.0)
        up2 = F.interpolate(fused_embed, size=opt_hires.shape[-2:], mode="bilinear", align_corners=False)
        dec2 = self.opt_up_fuse(torch.cat([up2, opt_hires * vis_s2], dim=1))
        head_out = self.opt_head(dec2)
        head_full = F.interpolate(head_out, size=out_hw, mode="bilinear", align_corners=False)

        opt_full_logits = head_full[:, 0:1]
        trust_logit = head_full[:, 1:2]
        # Hard clear_vis multiplication guarantees alpha_opt == 0.0 bit-exact on S1-only / clouded pixels
        alpha_opt = clear_vis_full * torch.sigmoid(trust_logit)
        fused_logits = sar_logits + alpha_opt * (opt_full_logits - sar_logits)
        return fused_embed, fused_logits, alpha_opt.mean().detach()


class HydroFloodNetV2(nn.Module):
    """Stage V2-2 Physics-Guided Multimodal Hydrological Graph Network."""

    def __init__(
        self,
        backbone_name: str = "convnext_tiny.fb_in22k_ft_in1k_384",
        pretrained: bool = True,
        dec_dim: int = 128,
        use_bitemporal_terrain: bool = True,
        sar_feature_mode: Optional[str] = None,
        use_s2: bool = True,
        use_distillation: bool = True,
        use_physics_gates: bool = True,
        use_hydro_graph: bool = True,
        graph_layers: int = 2,
        dropout: float = 0.10,
        mode_name: str = "V2_M3_FULL",
    ):
        super().__init__()
        self.mode_name = str(mode_name)
        self.backbone_name = str(backbone_name)
        self.dec_dim = int(dec_dim)
        self.use_bitemporal_terrain = bool(use_bitemporal_terrain)
        if sar_feature_mode is None:
            self.sar_feature_mode = "full_physics" if self.use_bitemporal_terrain else "post_only"
        else:
            self.sar_feature_mode = str(sar_feature_mode)
        self.use_s2 = bool(use_s2)
        self.use_distillation = bool(use_distillation) and self.use_s2
        self.use_physics_gates = bool(use_physics_gates) and (self.sar_feature_mode == "full_physics")
        self.use_hydro_graph = bool(use_hydro_graph) and (self.sar_feature_mode != "post_only")

        in_chan_map = {"post_only": 3, "bitemporal_terrain": 12, "full_physics": 17}
        self.sar_in_chans = in_chan_map[self.sar_feature_mode]

        # 1. Pretrained Multi-Scale SAR+Terrain Backbone (LayerNorm-based ConvNeXt -> zero BatchNorm)
        self.sar_backbone = timm.create_model(
            self.backbone_name,
            pretrained=pretrained,
            features_only=True,
            in_chans=3,
        )
        _adapt_timm_stem_in_chans(self.sar_backbone, self.sar_in_chans)
        sar_chs = list(self.sar_backbone.feature_info.channels())
        if len(sar_chs) > 4:
            # For 5-stage backbones (e.g. ResNet), take last 4 pyramid stages [4, 8, 16, 32]
            self._take_last4 = True
            sar_chs = sar_chs[-4:]
        else:
            self._take_last4 = False
        self.sar_channels = sar_chs

        # Lightweight high-res 10 m spatial detail branch (stride 1 -> stride 2, GroupNorm-only)
        self.hires_stem = nn.Sequential(
            GNConvBlock(self.sar_in_chans, 32, stride=1, dropout=0.0),
            GNConvBlock(32, 32, stride=2, dropout=0.0),
        )

        # 2. Kalman-Style Observation-Uncertainty Gated Hydro-Graph Refiner (post-base residual)
        #    Initialized identically to `Ours_A3` base representations (zero-init residual head ->
        #    bit-exact zero negative transfer on cloud-free open-sky S2 pixels).
        if self.use_hydro_graph:
            self.kalman_hydro_graph = KalmanHydroGraphRefiner(
                feat_channels=dec_dim,
                mid_dim=max(64, min(96, dec_dim)),
                dropout=dropout,
            )
        else:
            self.kalman_hydro_graph = None
        self.hydro_graph_s8 = None
        self.hydro_graph_s16 = None

        # 3. Standalone SAR+Terrain FPN Decoder & Physics Gates
        self.sar_fpn = FPNDecoderV2(sar_chs, dec_dim=dec_dim, dropout=dropout)

        if self.use_physics_gates:
            self.physics_gate = MicrowavePhysicsGatingBlock(feat_channels=dec_dim)
        else:
            self.physics_gate = None

        # High-res SAR head merging stride-4 SAR embedding + stride-2 10 m detail skip -> full 10 m logits
        self.sar_up_fuse = GNConvBlock(dec_dim + 32, 64, stride=1, dropout=0.0)
        self.sar_head = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=3, padding=1, bias=False),
            _group_norm(32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 1, kernel_size=1),
        )

        # 4. Asynchronous Optical Encoder & Cloud-Gated Residual Fusion (Pretrained LayerNorm + GroupNorm)
        if self.use_s2:
            self.opt_encoder = OpticalEncoderV2(in_chans=16, pretrained=pretrained, dropout=dropout * 0.5)
            self.opt_fusion = CloudGatedOpticalFusionDecoder(
                sar_channels=sar_chs,
                opt_channels=self.opt_encoder.out_channels,
                dec_dim=dec_dim,
                dropout=dropout,
            )
            # Projection head aligning SAR student embedding -> Teacher embedding space for L_distill
            self.distill_proj = nn.Sequential(
                nn.Conv2d(dec_dim, dec_dim, kernel_size=1, bias=False),
                _group_norm(dec_dim),
                nn.SiLU(inplace=True),
                nn.Conv2d(dec_dim, dec_dim, kernel_size=1),
            )
        else:
            self.opt_encoder = None
            self.opt_fusion = None
            self.distill_proj = None

    def _encode_sar_student(
        self,
        s1: torch.Tensor,
        covariates_v2: Optional[torch.Tensor],
        hydro_scalars: Optional[torch.Tensor],
        flow_dir: Optional[torch.Tensor],
        jrc_perm_water: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """Run the completely optical-independent SAR+Terrain student pipeline."""
        H, W = s1.shape[-2:]
        sar_in = prepare_sar_terrain_inputs(
            s1=s1,
            covariates_v2=covariates_v2,
            use_bitemporal_terrain=self.use_bitemporal_terrain,
            sar_feature_mode=self.sar_feature_mode,
        )

        feats = list(self.sar_backbone(sar_in))
        if self._take_last4:
            feats = feats[-4:]

        diagnostics: Dict[str, torch.Tensor] = {}

        sar_embed = self.sar_fpn(feats)  # (B, dec_dim, H/4, W/4)

        # Physically grounded Specular-Sand Suppression & Canopy Double-Bounce Gating
        if self.use_physics_gates and self.physics_gate is not None:
            if covariates_v2 is None:
                raise ValueError("covariates_v2 required when use_physics_gates=True")
            sar_embed, logit_bias, p_diag = self.physics_gate(
                feat=sar_embed,
                s1=s1,
                covariates_v2=covariates_v2,
                hydro_scalars=hydro_scalars,
                jrc_perm_water=jrc_perm_water,
            )
            diagnostics.update(p_diag)
        else:
            logit_bias = None

        # High-res 10 m skip decoding
        hires = self.hires_stem(sar_in)  # (B, 32, H/2, W/2)
        up2 = F.interpolate(sar_embed, size=hires.shape[-2:], mode="bilinear", align_corners=False)
        dec2 = self.sar_up_fuse(torch.cat([up2, hires], dim=1))
        sar_logits = self.sar_head(dec2)
        if sar_logits.shape[-2:] != (H, W):
            sar_logits = F.interpolate(sar_logits, size=(H, W), mode="bilinear", align_corners=False)

        if logit_bias is not None:
            sar_logits = sar_logits + logit_bias

        return sar_embed, sar_logits, diagnostics

    def forward(
        self,
        s1: torch.Tensor,
        s2: Optional[torch.Tensor] = None,
        covariates_v2: Optional[torch.Tensor] = None,
        hydro_scalars: Optional[torch.Tensor] = None,
        flow_dir: Optional[torch.Tensor] = None,
        s2_cloud_prob: Optional[torch.Tensor] = None,
        s2_valid_mask: Optional[torch.Tensor] = None,
        jrc_perm_water: Optional[torch.Tensor] = None,
        s2_teacher: Optional[torch.Tensor] = None,
        s2_teacher_cloud: Optional[torch.Tensor] = None,
        s2_teacher_valid: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        H, W = s1.shape[-2:]

        # 1. Optical-independent SAR+Terrain base student forward pass (100% invariant to S2 presence)
        sar_embed, sar_logits_base, diagnostics = self._encode_sar_student(
            s1=s1,
            covariates_v2=covariates_v2,
            hydro_scalars=hydro_scalars,
            flow_dir=flow_dir,
            jrc_perm_water=jrc_perm_water,
        )

        # 2. Observed Optical Fusion (skipped cleanly if use_s2=False or s2 is None)
        clear_vis: Optional[torch.Tensor] = None
        is_exact_s1_only = True
        if self.use_s2 and self.opt_encoder is not None and self.opt_fusion is not None and s2 is not None:
            opt_in, clear_vis = prepare_optical_inputs(s2, s2_cloud_prob, s2_valid_mask)
            # Fast exact bypass when entire batch has zero optical visibility (s1_only mode)
            if float(clear_vis.max().item()) == 0.0 and not self.training:
                fused_embed = sar_embed
                fused_logits_base = sar_logits_base
                is_exact_s1_only = True
                diagnostics["opt_gate_mean"] = torch.tensor(0.0, device=s1.device)
            else:
                opt_feats, opt_hires = self.opt_encoder(opt_in)
                fused_embed, fused_logits_base, opt_gate_mean = self.opt_fusion(
                    sar_embed=sar_embed,
                    sar_logits=sar_logits_base,
                    opt_feats=opt_feats,
                    opt_hires=opt_hires,
                    clear_vis_full=clear_vis,
                    out_hw=(H, W),
                )
                is_exact_s1_only = float(clear_vis.max().item()) == 0.0
                diagnostics["opt_gate_mean"] = opt_gate_mean
            diagnostics["clear_vis_mean"] = clear_vis.mean().detach()
        else:
            fused_embed = sar_embed
            fused_logits_base = sar_logits_base
            is_exact_s1_only = True
            diagnostics["opt_gate_mean"] = torch.tensor(0.0, device=s1.device)
            diagnostics["clear_vis_mean"] = torch.tensor(0.0, device=s1.device)

        # 3. Kalman-Style Observation-Uncertainty Gated Hydro-Graph Residual Refinement
        u_obs_sar: Optional[torch.Tensor] = None
        u_obs_fused: Optional[torch.Tensor] = None
        if self.use_hydro_graph and self.kalman_hydro_graph is not None:
            if covariates_v2 is None:
                raise ValueError("covariates_v2 required when use_hydro_graph=True")
            zeros_vis = torch.zeros_like(sar_logits_base)
            sar_logits, u_obs_sar, g_diag_sar = self.kalman_hydro_graph(
                feat_base=sar_embed,
                logits_base=sar_logits_base,
                s1=s1,
                covariates_v2=covariates_v2,
                flow_dir=flow_dir,
                clear_vis_full=zeros_vis,
            )
            diagnostics.update({f"sar_{k}": v for k, v in g_diag_sar.items()})
            if is_exact_s1_only:
                fused_logits = sar_logits
                u_obs_fused = u_obs_sar
                diagnostics.update(g_diag_sar)
            else:
                fused_logits, u_obs_fused, g_diag_fused = self.kalman_hydro_graph(
                    feat_base=fused_embed,
                    logits_base=fused_logits_base,
                    s1=s1,
                    covariates_v2=covariates_v2,
                    flow_dir=flow_dir,
                    clear_vis_full=clear_vis,
                )
                diagnostics.update(g_diag_fused)
        else:
            sar_logits = sar_logits_base
            fused_logits = fused_logits_base

        sar_probs = torch.sigmoid(sar_logits)
        fused_probs = torch.sigmoid(fused_logits)

        out: Dict[str, Any] = {
            "logits": fused_logits,
            "probs": fused_probs,
            "sar_logits": sar_logits,
            "sar_probs": sar_probs,
            "sar_logits_base": sar_logits_base,
            "fused_logits_base": fused_logits_base,
            "u_obs_sar": u_obs_sar,
            "u_obs_fused": u_obs_fused,
            "sar_embed": sar_embed,
            "fused_embed": fused_embed,
            "diagnostics": diagnostics,
        }

        # 4. Privileged Cross-Modal Teacher Branch (training only, when clean s2_teacher is supplied)
        if (
            self.use_distillation
            and self.training
            and self.opt_encoder is not None
            and self.opt_fusion is not None
            and self.distill_proj is not None
            and s2_teacher is not None
        ):
            t_opt_in, t_clear_vis = prepare_optical_inputs(s2_teacher, s2_teacher_cloud, s2_teacher_valid)
            t_opt_feats, t_opt_hires = self.opt_encoder(t_opt_in)
            # Detach SAR student features in teacher pass so SAR backbone cannot cheat via clean S2
            t_embed, t_logits, _ = self.opt_fusion(
                sar_embed=sar_embed.detach(),
                sar_logits=sar_logits_base.detach(),
                opt_feats=t_opt_feats,
                opt_hires=t_opt_hires,
                clear_vis_full=t_clear_vis,
                out_hw=(H, W),
            )
            out["teacher_embed"] = t_embed
            out["teacher_logits"] = t_logits
            out["teacher_probs"] = torch.sigmoid(t_logits)
            out["sar_embed_proj"] = self.distill_proj(sar_embed)

        return out

    def forward_batch(
        self,
        batch: Dict[str, Any],
        force_s1_only: bool = False,
        include_teacher: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Convenience wrapper accepting a Sen1Floods11V2Dataset batch dict."""
        use_teacher = self.training if include_teacher is None else bool(include_teacher)
        return self.forward(
            s1=batch["s1"],
            s2=None if force_s1_only else batch.get("s2"),
            covariates_v2=batch.get("covariates_v2"),
            hydro_scalars=batch.get("hydro_scalars"),
            flow_dir=batch.get("flow_dir"),
            s2_cloud_prob=None if force_s1_only else batch.get("s2_cloud_prob"),
            s2_valid_mask=None if force_s1_only else batch.get("s2_valid_mask"),
            jrc_perm_water=batch.get("jrc_perm_water"),
            s2_teacher=batch.get("s2_teacher") if use_teacher else None,
            s2_teacher_cloud=batch.get("s2_teacher_cloud") if use_teacher else None,
            s2_teacher_valid=batch.get("s2_teacher_valid") if use_teacher else None,
        )


V2_ABLATION_PRESETS: Dict[str, Dict[str, Any]] = {
    "V2_M0_SAR": {
        "use_bitemporal_terrain": False,
        "sar_feature_mode": "post_only",
        "use_s2": False,
        "use_distillation": False,
        "use_physics_gates": False,
        "use_hydro_graph": False,
    },
    "V2_M1_BITEMP": {
        "use_bitemporal_terrain": True,
        "sar_feature_mode": "bitemporal_terrain",
        "use_s2": True,
        "use_distillation": False,
        "use_physics_gates": False,
        "use_hydro_graph": False,
    },
    "V2_M2_DISTILL_PHYS": {
        "use_bitemporal_terrain": True,
        "sar_feature_mode": "full_physics",
        "use_s2": True,
        "use_distillation": True,
        "use_physics_gates": True,
        "use_hydro_graph": False,
    },
    "V2_M3_FULL": {
        "use_bitemporal_terrain": True,
        "sar_feature_mode": "full_physics",
        "use_s2": True,
        "use_distillation": True,
        "use_physics_gates": True,
        "use_hydro_graph": True,
    },
    # Exact Stage V2-3 Physics-Guided Ablation Ladder (Ours_A0 -> A1 -> A2 -> A3 -> Full)
    "OURS_A0": {
        "use_bitemporal_terrain": False,
        "sar_feature_mode": "post_only",
        "use_s2": True,
        "use_distillation": False,
        "use_physics_gates": False,
        "use_hydro_graph": False,
    },
    "OURS_A1": {
        "use_bitemporal_terrain": True,
        "sar_feature_mode": "bitemporal_terrain",
        "use_s2": True,
        "use_distillation": False,
        "use_physics_gates": False,
        "use_hydro_graph": False,
    },
    "OURS_A2": {
        "use_bitemporal_terrain": True,
        "sar_feature_mode": "full_physics",
        "use_s2": True,
        "use_distillation": False,
        "use_physics_gates": True,
        "use_hydro_graph": False,
    },
    "OURS_A3": {
        "use_bitemporal_terrain": True,
        "sar_feature_mode": "full_physics",
        "use_s2": True,
        "use_distillation": True,
        "use_physics_gates": True,
        "use_hydro_graph": False,
    },
    "OURS_FULL": {
        "use_bitemporal_terrain": True,
        "sar_feature_mode": "full_physics",
        "use_s2": True,
        "use_distillation": True,
        "use_physics_gates": True,
        "use_hydro_graph": True,
    },
}


def load_a3_base_weights(
    model: HydroFloodNetV2,
    ckpt_path: str | Path,
) -> Tuple[int, int]:
    """Initialize all base `Ours_A3` representations in `Ours_Full` while leaving
    `kalman_hydro_graph` freshly zero-initialized for exact zero-negative-transfer start."""
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "model_state" in state:
        state = state["model_state"]
    own = model.state_dict()
    loaded = 0
    skipped = 0
    for k, v in state.items():
        if k in own and own[k].shape == v.shape and not k.startswith("kalman_hydro_graph."):
            own[k].copy_(v)
            loaded += 1
        else:
            skipped += 1
    model.load_state_dict(own)
    return loaded, skipped


def load_stageA_pretrained_weights(
    model: HydroFloodNetV2,
    ckpt_path: str | Path,
    encoder_only: bool = True,
) -> Tuple[int, int]:
    """Load Stage-A weakly-supervised pretrained backbone representations into `model`.

    When `encoder_only=True` (recommended), loads ONLY encoder representation weights
    (`sar_backbone.*`, `opt_encoder.*`), leaving decoder & segmentation heads freshly
    initialized for curated HandLabeled QC fine-tuning (avoiding weak-label head bias).
    Adapts the first stem Conv2d gracefully from 3 -> 12 or 17 channels.
    """
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "model_state" in state:
        state = state["model_state"]
    own = model.state_dict()
    loaded = 0
    adapted = 0
    allowed_prefixes = ("sar_backbone.", "opt_encoder.backbone.")
    for k, v in state.items():
        if k not in own:
            continue
        if encoder_only and not k.startswith(allowed_prefixes):
            continue
        if own[k].shape == v.shape:
            own[k].copy_(v)
            loaded += 1
        elif own[k].ndim == 4 and v.ndim == 4 and own[k].shape[0] == v.shape[0] and own[k].shape[2:] == v.shape[2:]:
            c_min = min(own[k].shape[1], v.shape[1])
            own[k][:, :c_min].copy_(v[:, :c_min])
            adapted += 1
    model.load_state_dict(own)
    return loaded, adapted


def build_v2_model(
    mode: str = "V2_M3_FULL",
    backbone_name: str = "convnext_tiny.fb_in22k_ft_in1k_384",
    pretrained: bool = True,
    dec_dim: int = 128,
    graph_layers: int = 2,
    dropout: float = 0.10,
) -> HydroFloodNetV2:
    """Factory for standardized Stage V2-2 ablation & full models."""
    key = mode.upper()
    if key not in V2_ABLATION_PRESETS:
        raise ValueError(f"Unknown V2 mode '{mode}'. Expected one of {list(V2_ABLATION_PRESETS)}")
    cfg = V2_ABLATION_PRESETS[key]
    return HydroFloodNetV2(
        backbone_name=backbone_name,
        pretrained=pretrained,
        dec_dim=dec_dim,
        graph_layers=graph_layers,
        dropout=dropout,
        mode_name=key,
        **cfg,
    )
