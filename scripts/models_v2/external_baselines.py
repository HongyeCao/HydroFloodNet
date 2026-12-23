"""External Pretrained SOTA Deep Learning & Earth Observation Foundation Baselines (Stage V2-3).

Implements 4 external baselines with a unified `.forward_batch(batch, force_s1_only=...)` interface:
  - D1_ResUNet_Pre     : ImageNet-pretrained ResNet34-UNet (`segmentation_models_pytorch`)
  - D2_SegFormer_B2    : ImageNet-pretrained MiT-B2 SegFormer (`segmentation_models_pytorch`)
  - D3_ConvNeXt_UPerNet: ImageNet-22k/1k-pretrained ConvNeXt-Tiny + UPerNet (`smp`)
  - D4_RS_Foundation   : Official `earthflow/DOFA` (`DOFA_ViT_base_e100.pth`) Multimodal EO
                         Foundation Model with wavelength-conditioned Dynamic Patch Embedding
                         (C-band SAR 5.405 cm + Sentinel-2 0.49-2.19 um) + multi-scale FPN/UPerNet head.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence

import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from timm.models.vision_transformer import Block

from .dataset_v2 import COV_V2_IDX
from .hydro_flood_net_v2 import FPNDecoderV2, GNConvBlock
from .physics_gates_v2 import _group_norm, prepare_optical_inputs, prepare_sar_terrain_inputs


def _prepare_external_multimodal_tensor(
    batch: Dict[str, Any],
    force_s1_only: bool = False,
) -> torch.Tensor:
    """Standard 23-channel multimodal input for external CNN/Transformer baselines:
      - 3 ch post-flood SAR (`VV_post`, `VH_post`, `VH-VV`)
      - 16 ch observed Sentinel-2 (`13 bands + MNDWI + NDWI + clear_vis`, zeroed when S1-only)
      - 4 ch terrain (`rel_elev`, `slope`, `hand`, `upa`)
    """
    s1 = batch["s1"]
    cov = batch["covariates_v2"]
    B, _, H, W = s1.shape

    sar3 = prepare_sar_terrain_inputs(s1=s1, covariates_v2=None, sar_feature_mode="post_only")

    if force_s1_only or batch.get("s2") is None:
        opt16 = torch.zeros((B, 16, H, W), device=s1.device, dtype=s1.dtype)
    else:
        opt16, _ = prepare_optical_inputs(
            batch["s2"],
            s2_cloud_prob=batch.get("s2_cloud_prob"),
            s2_valid_mask=batch.get("s2_valid_mask"),
        )

    elev = cov[:, COV_V2_IDX["elevation_m"] : COV_V2_IDX["elevation_m"] + 1]
    slope = cov[:, COV_V2_IDX["slope_deg"] : COV_V2_IDX["slope_deg"] + 1]
    hand = cov[:, COV_V2_IDX["hand_m"] : COV_V2_IDX["hand_m"] + 1]
    upa = cov[:, COV_V2_IDX["upa_km2"] : COV_V2_IDX["upa_km2"] + 1]

    elev_med = elev.flatten(2).median(dim=-1).values.view(-1, 1, 1, 1)
    rel_elev_n = (torch.asinh((elev - elev_med) / 10.0) / 3.0).clamp(-3.0, 3.0)
    slope_n = (torch.log1p(slope.clamp(min=0.0)) / 3.5).clamp(0.0, 2.0)
    hand_n = (torch.log1p(hand.clamp(min=0.0)) / 4.0).clamp(0.0, 2.5)
    upa_n = (torch.log1p(upa.clamp(min=0.0)) / 10.0).clamp(0.0, 2.0)

    return torch.cat([sar3, opt16, rel_elev_n, slope_n, hand_n, upa_n], dim=1)


class SMPMultimodalBaseline(nn.Module):
    """Unified wrapper around `segmentation_models_pytorch` pretrained architectures."""

    def __init__(
        self,
        arch: str,
        encoder_name: str,
        in_channels: int = 23,
        encoder_weights: Optional[str] = "imagenet",
        mode_name: str = "D1_ResUNet_Pre",
    ):
        super().__init__()
        self.mode_name = mode_name
        self.in_channels = int(in_channels)

        arch_l = arch.lower()
        if arch_l == "unet":
            self.net = smp.Unet(
                encoder_name=encoder_name,
                encoder_weights=encoder_weights,
                in_channels=in_channels,
                classes=1,
            )
        elif arch_l == "segformer":
            self.net = smp.Segformer(
                encoder_name=encoder_name,
                encoder_weights=encoder_weights,
                in_channels=in_channels,
                classes=1,
            )
        elif arch_l == "upernet":
            self.net = smp.UPerNet(
                encoder_name=encoder_name,
                encoder_weights=encoder_weights,
                in_channels=in_channels,
                classes=1,
            )
        else:
            raise ValueError(f"Unsupported smp arch: {arch}")

    def forward_batch(
        self,
        batch: Dict[str, Any],
        force_s1_only: bool = False,
        include_teacher: bool = False,
    ) -> Dict[str, Any]:
        x = _prepare_external_multimodal_tensor(batch, force_s1_only=force_s1_only)
        H, W = x.shape[-2:]
        logits = self.net(x)
        if logits.shape[-2:] != (H, W):
            logits = F.interpolate(logits, size=(H, W), mode="bilinear", align_corners=False)
        probs = torch.sigmoid(logits)
        return {
            "logits": logits,
            "probs": probs,
            "sar_logits": logits,
            "sar_probs": probs,
            "diagnostics": {},
        }


# ---------------------------------------------------------------------------
# Official DOFA Multimodal EO Foundation Model (Xiong et al., 2024, earthflow/DOFA)
# ---------------------------------------------------------------------------

def _dofa_sincos_wavelength_embed(waves: torch.Tensor, embed_dim: int = 128) -> torch.Tensor:
    """Official DOFA sinusoidal wavelength encoding (wavelengths in micrometers, scaled * 1000)."""
    # Official DOFA scales wavelengths by 1000 before standard Transformer sin/cos encoding
    pos = waves.float() * 1000.0
    half = embed_dim // 2
    omega = torch.arange(half, device=waves.device, dtype=torch.float32) / float(half)
    omega = 1.0 / (10000.0**omega)
    out = torch.einsum("n,d->nd", pos, omega)
    return torch.cat([torch.sin(out), torch.cos(out)], dim=1)


class _DOFAFCResLayer(nn.Module):
    def __init__(self, dim: int = 128):
        super().__init__()
        self.w1 = nn.Linear(dim, dim)
        self.w2 = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.w2(F.relu(self.w1(x)))) + x


class _DOFATransformerWeightGenerator(nn.Module):
    def __init__(self, input_dim: int = 128, output_dim: int = 196608, embed_dim: int = 768):
        super().__init__()
        self.weight_tokens = nn.Parameter(torch.empty(128, input_dim))
        self.bias_token = nn.Parameter(torch.empty(1, input_dim))
        enc_layer = nn.TransformerEncoderLayer(
            d_model=input_dim,
            nhead=8,
            dim_feedforward=2048,
            dropout=0.0,
            activation="relu",
            batch_first=False,
        )
        self.transformer_encoder = nn.TransformerEncoder(enc_layer, num_layers=1)
        self.fc_weight = nn.Linear(input_dim, output_dim)
        self.fc_bias = nn.Linear(input_dim, embed_dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: (N_bands, 128)
        n_bands = x.shape[0]
        # Concatenate [wave_embeds, weight_tokens, bias_token] -> (N_bands + 129, 1, 128)
        seq = torch.cat([x, self.weight_tokens, self.bias_token], dim=0).unsqueeze(1)
        out = self.transformer_encoder(seq).squeeze(1)
        w_out = self.fc_weight(out[:n_bands])          # (N_bands, 768 * 16 * 16)
        b_out = self.fc_bias(out[-1])                  # (768,)
        return w_out, b_out


class _DOFADynamicPatchEmbed(nn.Module):
    def __init__(self, wv_planes: int = 128, embed_dim: int = 768, kernel_size: int = 16):
        super().__init__()
        self.wv_planes = wv_planes
        self.embed_dim = embed_dim
        self.kernel_size = kernel_size
        self.weight_generator = _DOFATransformerWeightGenerator(
            input_dim=wv_planes,
            output_dim=embed_dim * kernel_size * kernel_size,
            embed_dim=embed_dim,
        )
        self.fclayer = _DOFAFCResLayer(wv_planes)

    def forward(self, x: torch.Tensor, waves: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H, W); waves: (C,) wavelengths in micrometers (5.405 for C-band S1, 0.49..2.19 for S2)
        inplanes = x.shape[1]
        wv_feat = _dofa_sincos_wavelength_embed(waves, self.wv_planes).to(x.dtype)
        wv_feat = self.fclayer(wv_feat)
        weights, bias = self.weight_generator(wv_feat)
        # Reshape generated weights to Conv2d kernel (embed_dim, C, 16, 16)
        dyn_w = weights.view(inplanes, self.embed_dim, self.kernel_size, self.kernel_size).permute(1, 0, 2, 3).contiguous()
        dyn_w = dyn_w / math.sqrt(float(inplanes))
        return F.conv2d(x, dyn_w.to(x.dtype), bias=bias.to(x.dtype), stride=self.kernel_size)


class DOFAFoundationSegModel(nn.Module):
    """Fine-tuned Official DOFA ViT-Base EO Foundation Model (`earthflow/DOFA`) + Multi-Scale FPN Head.

    Natively handles BOTH:
      - `s1_only` mode: C-band SAR `[VV, VH]` at wavelength `[5.405, 5.405]` um
      - `s1_s2` mode:   Joint `[VV, VH, B2, B3, B4, B5, B6, B7, B8, B8A, B11, B12]` (12 EO bands)
                        at their exact physical wavelengths!
    """

    # Physical wavelengths in micrometers (DOFA convention: Sentinel-1 C-band = 5.405, S2 = 0.49..2.19)
    S1_WAVES = [5.405, 5.405]
    # Indices in Sen1Floods11 13-band S2: B2(1), B3(2), B4(3), B5(4), B6(5), B7(6), B8(7), B8A(8), B11(11), B12(12)
    S2_BAND_INDICES = [1, 2, 3, 4, 5, 6, 7, 8, 11, 12]
    S2_WAVES = [0.490, 0.560, 0.665, 0.705, 0.740, 0.783, 0.842, 0.865, 1.610, 2.190]

    def __init__(self, pretrained: bool = True, dec_dim: int = 128, dropout: float = 0.10):
        super().__init__()
        self.mode_name = "D4_RS_Foundation"
        self.embed_dim = 768
        self.patch_size = 16

        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, 197, self.embed_dim))
        self.patch_embed = _DOFADynamicPatchEmbed(wv_planes=128, embed_dim=self.embed_dim, kernel_size=16)
        self.blocks = nn.ModuleList(
            [Block(dim=self.embed_dim, num_heads=12, mlp_ratio=4.0, qkv_bias=True) for _ in range(12)]
        )
        self.norm = nn.LayerNorm(self.embed_dim)

        if pretrained:
            ckpt = hf_hub_download(repo_id="earthflow/DOFA", filename="DOFA_ViT_base_e100.pth")
            sd = torch.load(ckpt, map_location="cpu", weights_only=False)
            if isinstance(sd, dict) and "model" in sd:
                sd = sd["model"]
            # Filter out MAE pretraining-only decoder/projector keys (`mask_token`, `projector.*`)
            enc_sd = {k: v for k, v in sd.items() if k in self.state_dict()}
            missing, unexpected = self.load_state_dict(enc_sd, strict=False)
            if len(enc_sd) < 160:
                raise RuntimeError(f"DOFA load mismatch: loaded only {len(enc_sd)} keys (missing={missing[:5]})")

        # Multi-scale ViT -> FPN neck (extracts blocks 2, 5, 8, 11 into strides [4, 8, 16, 32])
        self.up4 = nn.Sequential(
            nn.ConvTranspose2d(self.embed_dim, 256, kernel_size=2, stride=2, bias=False),
            _group_norm(256),
            nn.SiLU(inplace=True),
            nn.ConvTranspose2d(256, 192, kernel_size=2, stride=2, bias=False),
            _group_norm(192),
            nn.SiLU(inplace=True),
        )
        self.up2 = nn.Sequential(
            nn.ConvTranspose2d(self.embed_dim, 256, kernel_size=2, stride=2, bias=False),
            _group_norm(256),
            nn.SiLU(inplace=True),
        )
        self.same16 = nn.Sequential(
            nn.Conv2d(self.embed_dim, 256, kernel_size=1, bias=False),
            _group_norm(256),
            nn.SiLU(inplace=True),
        )
        self.down32 = nn.Sequential(
            nn.Conv2d(self.embed_dim, 256, kernel_size=3, stride=2, padding=1, bias=False),
            _group_norm(256),
            nn.SiLU(inplace=True),
        )
        self.fpn = FPNDecoderV2([192, 256, 256, 256], dec_dim=dec_dim, dropout=dropout)
        self.head = nn.Sequential(
            GNConvBlock(dec_dim, 64, stride=1, dropout=0.0),
            nn.Conv2d(64, 1, kernel_size=1),
        )

    def _interpolate_pos_embed(self, gh: int, gw: int) -> torch.Tensor:
        pos_patch = self.pos_embed[:, 1:, :]  # (1, 196, 768)
        orig_sz = int(math.sqrt(pos_patch.shape[1]))
        if orig_sz == gh and orig_sz == gw:
            return pos_patch
        p2d = pos_patch.reshape(1, orig_sz, orig_sz, self.embed_dim).permute(0, 3, 1, 2)
        p2d = F.interpolate(p2d.float(), size=(gh, gw), mode="bicubic", align_corners=False).to(pos_patch.dtype)
        return p2d.permute(0, 2, 3, 1).reshape(1, gh * gw, self.embed_dim)

    def forward_batch(
        self,
        batch: Dict[str, Any],
        force_s1_only: bool = False,
        include_teacher: bool = False,
    ) -> Dict[str, Any]:
        s1 = batch["s1"]
        B, _, H, W = s1.shape
        vv_n = ((s1[:, 0:1] + 12.0) / 6.0).clamp(-6.0, 4.0)
        vh_n = ((s1[:, 1:2] + 19.0) / 6.0).clamp(-6.0, 4.0)
        s1_norm = torch.cat([vv_n, vh_n], dim=1)

        use_s2_now = (not force_s1_only) and (batch.get("s2") is not None)
        if use_s2_now:
            s2_valid = batch.get("s2_valid_mask")
            if s2_valid is not None and float(s2_valid.max().item()) == 0.0:
                use_s2_now = False

        if use_s2_now:
            s2 = batch["s2"]
            s2_sel = (s2[:, self.S2_BAND_INDICES] * 3.0).clamp(0.0, 4.0)
            # Zero clouded pixels cleanly
            cprob = batch.get("s2_cloud_prob")
            s2_vm = batch.get("s2_valid_mask")
            if cprob is not None and s2_vm is not None:
                vis = ((s2_vm.float() > 0.5) & (cprob.float() < 0.50)).unsqueeze(1).to(s2_sel.dtype)
                s2_sel = s2_sel * vis
            x_in = torch.cat([s1_norm, s2_sel], dim=1)
            waves = torch.tensor(self.S1_WAVES + self.S2_WAVES, device=s1.device, dtype=torch.float32)
        else:
            x_in = s1_norm
            waves = torch.tensor(self.S1_WAVES, device=s1.device, dtype=torch.float32)

        # Pad to multiple of 16 if needed
        pad_h = (16 - (H % 16)) % 16
        pad_w = (16 - (W % 16)) % 16
        if pad_h > 0 or pad_w > 0:
            x_in = F.pad(x_in, (0, pad_w, 0, pad_h), mode="reflect")

        tokens_2d = self.patch_embed(x_in, waves)  # (B, 768, gh, gw)
        gh, gw = tokens_2d.shape[-2:]
        tokens = tokens_2d.flatten(2).transpose(1, 2)  # (B, gh*gw, 768)
        tokens = tokens + self._interpolate_pos_embed(gh, gw).to(tokens.dtype)

        # Prepend cls_token as in pretrained DOFA
        cls = (self.cls_token + self.pos_embed[:, :1, :]).expand(B, -1, -1).to(tokens.dtype)
        x = torch.cat([cls, tokens], dim=1)

        taps: List[torch.Tensor] = []
        for idx, blk in enumerate(self.blocks):
            x = blk(x)
            if idx in (2, 5, 8, 11):
                feat_t = self.norm(x[:, 1:, :]) if idx == 11 else x[:, 1:, :]
                taps.append(feat_t.transpose(1, 2).reshape(B, self.embed_dim, gh, gw))

        p1 = self.up4(taps[0])
        p2 = self.up2(taps[1])
        p3 = self.same16(taps[2])
        p4 = self.down32(taps[3])

        dec = self.fpn([p1, p2, p3, p4])
        logits = self.head(dec)
        logits = F.interpolate(logits, size=(H + pad_h, W + pad_w), mode="bilinear", align_corners=False)
        if pad_h > 0 or pad_w > 0:
            logits = logits[:, :, :H, :W]

        probs = torch.sigmoid(logits)
        return {
            "logits": logits,
            "probs": probs,
            "sar_logits": logits,
            "sar_probs": probs,
            "diagnostics": {},
        }


def build_external_baseline(name: str, pretrained: bool = True) -> nn.Module:
    """Instantiate one of the 4 standardized external SOTA / EO Foundation baselines."""
    if name == "D1_ResUNet_Pre":
        return SMPMultimodalBaseline(
            arch="unet",
            encoder_name="resnet34",
            in_channels=23,
            encoder_weights="imagenet" if pretrained else None,
            mode_name=name,
        )
    if name == "D2_SegFormer_B2":
        return SMPMultimodalBaseline(
            arch="segformer",
            encoder_name="mit_b2",
            in_channels=23,
            encoder_weights="imagenet" if pretrained else None,
            mode_name=name,
        )
    if name == "D3_ConvNeXt_UPerNet":
        return SMPMultimodalBaseline(
            arch="upernet",
            encoder_name="tu-convnext_tiny.fb_in22k_ft_in1k_384",
            in_channels=23,
            encoder_weights=True if pretrained else None,
            mode_name=name,
        )
    if name == "D4_RS_Foundation":
        return DOFAFoundationSegModel(pretrained=pretrained, dec_dim=128, dropout=0.10)
    raise ValueError(f"Unknown external baseline: {name}")
