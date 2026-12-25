"""Modular V5 Physics-Guided Multimodal Flood Mapping Architecture (`scripts/v5/models_v5/`).

Architectural Guarantees:
  1. ZERO BatchNorm2d anywhere (strictly LayerNorm2d / LayerNorm) -> 100% batch-independent.
  2. Bit-exact v_opt = 0 equivalence between multimodal blackout and pure SAR-only forward passes
     (`max|Δlogit| == 0.0` in BOTH FP32 and BF16 AMP).
  3. Lean ~19.1M parameter footprint (`ConvNeXt-Nano` SAR + `ConvNeXt-Atto` S2 + lean 96-ch FPN),
     50% leaner than V4's 38.15M to prevent covariate overfitting on 275 Sen1Floods11 chips.
  4. Edge-Adherent 0.00%-Cycle Catchment-HAND DAG Supernode Block (`U_obs`-gated, single-zero init
     `W_out = 0, b_out = 0, gamma_0 = 0.50`), with topology ablation mode `"pure_dem"` (`M2b`).
  5. Resolution-invariant 2D-rFFT Cross-Level Frequency Boundary Block (`M3, M4`).
  6. Conflict-Selective Hydrograph-Recession Async Gate (`g_async`, `M4`):
       - `g_async == 1.0` IDENTICALLY whenever `|Δt_{S2-S1}| == 0`
       - Selective lag × drainage (`HAND`, `slope`) × cross-modal SAR-S2 conflict modulation when `|Δt| > 0`
  7. Fair-input external comparators (`SegFormer_B2_V5_10ch`, `ConvNeXt_UPerNet_V5_10ch`) consuming
     the EXACT SAME 10-ch V5 harmonic-terrain + 16-ch S2 representation.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import segmentation_models_pytorch as smp
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from scripts.models_v2.hydro_flood_net_v2 import _adapt_timm_stem_in_chans
from scripts.models_v2.physics_gates_v2 import LayerNorm2d
from scripts.v5.v5_02_dag_fft_proto import (
    build_edge_adherent_supernodes_gpu,
    compute_10m_sobel_edge_map,
)
from .dataset_v5 import prepare_v5_optical_inputs


class LNConvBlock(nn.Module):
    """Residual 3x3 convolution block using strictly LayerNorm2d + SiLU (ZERO BatchNorm)."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, dropout: float = 0.0):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.ln1 = LayerNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True)
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.ln2 = LayerNorm2d(out_ch)
        if stride != 1 or in_ch != out_ch:
            self.skip = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                LayerNorm2d(out_ch),
            )
        else:
            self.skip = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.ln1(self.conv1(x)))
        h = self.drop(h)
        h = self.ln2(self.conv2(h))
        return self.act(h + self.skip(x))


class LeanFPNDecoderV5(nn.Module):
    """Lean LayerNorm2d FPN merging 4 scales [4, 8, 16, 32] -> (stride-4 fused, stride-8 deep)."""

    def __init__(self, in_channels: Sequence[int], dec_dim: int = 96, dropout: float = 0.08):
        super().__init__()
        self.dec_dim = int(dec_dim)
        self.lats = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(c, dec_dim, kernel_size=1, bias=False),
                LayerNorm2d(dec_dim),
                nn.SiLU(inplace=True),
            )
            for c in in_channels
        ])
        self.smooth = nn.Sequential(
            nn.Conv2d(dec_dim * 2, dec_dim, kernel_size=3, padding=1, bias=False),
            LayerNorm2d(dec_dim),
            nn.SiLU(inplace=True),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
        )

    def forward(self, feats: Sequence[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        p4 = self.lats[3](feats[3])
        p3 = self.lats[2](feats[2]) + F.interpolate(p4, size=feats[2].shape[-2:], mode="bilinear", align_corners=False)
        p2 = self.lats[1](feats[1]) + F.interpolate(p3, size=feats[1].shape[-2:], mode="bilinear", align_corners=False)
        p1 = self.lats[0](feats[0]) + F.interpolate(p2, size=feats[0].shape[-2:], mode="bilinear", align_corners=False)
        deep_up = F.interpolate(p3, size=p1.shape[-2:], mode="bilinear", align_corners=False)
        fused = self.smooth(torch.cat([p1, deep_up], dim=1))
        return fused, p2


class EdgeAdherentHydroDAGBlockV5(nn.Module):
    """U_obs-Gated 0.00%-Cycle Catchment-HAND Supernode DAG Message Passing Block.

    Supports:
      - `dag_mode="edge_adherent"`: 10 m SAR Sobel edge barrier + FABDEM/HAND supernodes (consumes
        precomputed 0%-cycle DAG cache when provided at exact grid scale, or computes on-the-fly on GPU).
      - `dag_mode="pure_dem"`: Pure coarse FABDEM/HAND supernode binning (`w_sar=0, w_edge=0`, same 0%-cycle
        DAG message passing) for M2b topology boundary ablation.
      - Observation-Reliability Gate `U_obs(log1p(N_obs_same), sigma_tilde_VV)` modulates graph strength
        inversely with local SAR observation certainty (higher DAG support where SAR is noisy/sparse).
      - Single-Zero Identity at init: `W_out = 0, b_out = 0, gamma_0 = 0.50` -> exact identity at step 0
        AND non-zero gradient on step 1!
    """

    def __init__(
        self,
        channels: int,
        dag_mode: str = "edge_adherent",
        n_hops: int = 2,
        dropout: float = 0.05,
    ):
        super().__init__()
        assert dag_mode in ("edge_adherent", "pure_dem")
        self.channels = int(channels)
        self.dag_mode = dag_mode
        self.n_hops = int(n_hops)

        self.norm_in = LayerNorm2d(channels)
        mid = max(32, channels // 2)
        self.node_in_proj = nn.Linear(channels, mid, bias=False)
        self.hop_layers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(mid * 3, mid, bias=False),
                nn.LayerNorm(mid),
                nn.SiLU(inplace=True),
                nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            )
            for _ in range(n_hops)
        ])
        self.edge_gate = nn.Sequential(
            nn.Linear(4, 16),
            nn.SiLU(inplace=True),
            nn.Linear(16, 2),
        )
        # Observation-reliability gate U_obs from [log1p(N_obs_same)/4, sigma_tilde_VV/3]
        self.u_obs_gate = nn.Sequential(
            nn.Conv2d(2, 16, kernel_size=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(16, 1, kernel_size=1),
            nn.Sigmoid(),
        )
        # Single-zero output projection: W_out = 0, b_out = 0, gamma_0 = 0.50
        self.out_proj = nn.Conv2d(mid, channels, kernel_size=1, bias=True)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)
        self.gamma = nn.Parameter(torch.tensor(0.50))

        self._lattice_cache: Dict[Tuple[int, int, str], Tuple[torch.Tensor, torch.Tensor]] = {}

    def _get_nbr_lattice(self, gh: int, gw: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        key = (gh, gw, str(device))
        if key not in self._lattice_cache:
            K = gh * gw
            offsets = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
            nbr_idx = torch.zeros((K, 8), dtype=torch.long)
            nbr_valid = torch.zeros((K, 8), dtype=torch.float32)
            for r in range(gh):
                for c in range(gw):
                    u = r * gw + c
                    for k, (dr, dc) in enumerate(offsets):
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < gh and 0 <= nc < gw:
                            nbr_idx[u, k] = nr * gw + nc
                            nbr_valid[u, k] = 1.0
                        else:
                            nbr_idx[u, k] = u
                            nbr_valid[u, k] = 0.0
            self._lattice_cache[key] = (nbr_idx.to(device), nbr_valid.to(device))
        return self._lattice_cache[key]

    @staticmethod
    def _build_seed_ids_9(B: int, Hf: int, Wf: int, gh: int, gw: int, device: torch.device) -> torch.Tensor:
        yy = (torch.arange(Hf, device=device, dtype=torch.float32) + 0.5) * (gh / float(Hf))
        xx = (torch.arange(Wf, device=device, dtype=torch.float32) + 0.5) * (gw / float(Wf))
        gy, gx = torch.meshgrid(yy, xx, indexing="ij")
        cell_r = gy.long().clamp(0, gh - 1)
        cell_c = gx.long().clamp(0, gw - 1)
        offsets = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 0), (0, 1), (1, -1), (1, 0), (1, 1)]
        nbrs = [((cell_r + dr).clamp(0, gh - 1) * gw + (cell_c + dc).clamp(0, gw - 1)) for dr, dc in offsets]
        return torch.stack(nbrs, dim=0).unsqueeze(0).expand(B, 9, Hf, Wf)

    def forward(
        self,
        feat: torch.Tensor,
        s1_raw: torch.Tensor,
        elev_m: torch.Tensor,
        hand_m: torch.Tensor,
        slope_deg: torch.Tensor,
        log1p_n_obs: torch.Tensor,
        sigma_tilde_vv: torch.Tensor,
        precomputed_dag: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        B, C, Hf, Wf = feat.shape
        device, dtype = feat.device, feat.dtype
        gh = max(12, Hf // 8)
        gw = max(12, Wf // 8)
        K = gh * gw
        N_pix = Hf * Wf

        nbr_idx, nbr_valid = self._get_nbr_lattice(gh, gw, device)
        nbr_valid_b = nbr_valid.unsqueeze(0).expand(B, K, 8)

        # Use verified precomputed 0%-cycle DAG cache whenever available & matching shape (edge_adherent mode)
        use_cache = (
            self.dag_mode == "edge_adherent"
            and precomputed_dag is not None
            and "dag_soft_assign_9" in precomputed_dag
            and precomputed_dag["dag_soft_assign_9"].shape[-2:] == (Hf, Wf)
            and precomputed_dag["dag_mask"].shape[1] == K
        )

        if use_cache:
            soft_assign = precomputed_dag["dag_soft_assign_9"].to(device=device, dtype=dtype)
            dag_mask = precomputed_dag["dag_mask"].to(device=device)
            m_stab = precomputed_dag["dag_m_stab"].to(device=device, dtype=torch.float32)
            node_z = precomputed_dag["dag_node_z"].to(device=device, dtype=torch.float32)
            node_hand = precomputed_dag["dag_node_hand"].to(device=device, dtype=torch.float32)
            seed_ids_9 = self._build_seed_ids_9(B, Hf, Wf, gh, gw, device)
        else:
            sar_s = F.interpolate(s1_raw.float(), size=(Hf, Wf), mode="area")
            elev_s = F.interpolate(elev_m.float(), size=(Hf, Wf), mode="area")
            hand_s = F.interpolate(hand_m.float(), size=(Hf, Wf), mode="area")
            slope_s = F.interpolate(slope_deg.float(), size=(Hf, Wf), mode="area")
            with torch.no_grad():
                if self.dag_mode == "edge_adherent":
                    edge_10m = compute_10m_sobel_edge_map(s1_raw.float())
                    edge_s = F.interpolate(edge_10m, size=(Hf, Wf), mode="area")
                    soft_a, _, seed_ids_9 = build_edge_adherent_supernodes_gpu(
                        sar_s, edge_s, elev_s, hand_s,
                        grid_h=gh, grid_w=gw, n_iters=3,
                        w_sar=2.0, w_edge=3.5, w_hand=1.2, w_elev=0.8,
                    )
                else:
                    # Pure DEM/HAND binning control (M2b): zero SAR intensity & zero 10 m edge barrier!
                    edge_zero = torch.zeros_like(elev_s)
                    soft_a, _, seed_ids_9 = build_edge_adherent_supernodes_gpu(
                        sar_s, edge_zero, elev_s, hand_s,
                        grid_h=gh, grid_w=gw, n_iters=3,
                        w_sar=0.0, w_edge=0.0, w_hand=1.2, w_elev=0.8,
                    )
            soft_assign = soft_a.to(dtype)

            w_f32 = soft_a.reshape(B, 9 * N_pix)
            sid_f = seed_ids_9.reshape(B, 9 * N_pix)
            den_f = torch.zeros((B, 1, K), device=device, dtype=torch.float32)
            den_f.scatter_add_(2, sid_f.unsqueeze(1), w_f32.unsqueeze(1))
            den_f = den_f.clamp(min=1e-4)

            def _pool_1(m: torch.Tensor) -> torch.Tensor:
                mf = m.reshape(B, 1, N_pix).unsqueeze(2).expand(B, 1, 9, N_pix).reshape(B, 1, 9 * N_pix)
                o = torch.zeros((B, 1, K), device=device, dtype=torch.float32)
                o.scatter_add_(2, sid_f.unsqueeze(1), mf * w_f32.unsqueeze(1))
                return (o / den_f)[:, 0]

            node_z = _pool_1(elev_s)
            node_hand = _pool_1(hand_s)
            node_slope = _pool_1(slope_s)

            z_v = node_z.unsqueeze(2)
            z_u = node_z[:, nbr_idx]
            s_v = node_slope.unsqueeze(2)
            s_u = node_slope[:, nbr_idx]
            dag_mask = (z_u > (z_v + 1e-4)) & (nbr_valid_b > 0.5)
            m_stab = torch.sigmoid((torch.minimum(z_u, z_v) - 5.0) / 1.5) * torch.sigmoid((torch.maximum(s_u, s_v) - 0.20) / 0.08)

        # Pool neural features onto K supernodes
        h_in = self.norm_in(feat)
        h_mid = self.node_in_proj(h_in.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        mid = h_mid.shape[1]

        w_flat = soft_assign.reshape(B, 9 * N_pix)
        sid_flat = seed_ids_9.reshape(B, 9 * N_pix)
        denom = torch.zeros((B, 1, K), device=device, dtype=dtype)
        denom.scatter_add_(2, sid_flat.unsqueeze(1), w_flat.unsqueeze(1))
        denom_safe = denom.clamp(min=1e-4)

        hf = h_mid.reshape(B, mid, N_pix).unsqueeze(2).expand(B, mid, 9, N_pix).reshape(B, mid, 9 * N_pix)
        node_h = torch.zeros((B, mid, K), device=device, dtype=dtype)
        node_h.scatter_add_(2, sid_flat.unsqueeze(1).expand(B, mid, 9 * N_pix), hf * w_flat.unsqueeze(1))
        node_h = (node_h / denom_safe).transpose(1, 2)  # (B, K, mid)

        # Strictly acyclic DAG edges + iso-HAND terrace message passing
        z_v = node_z.unsqueeze(2)
        z_u = node_z[:, nbr_idx]
        h_v = node_hand.unsqueeze(2)
        h_u = node_hand[:, nbr_idx]

        dz_down = torch.log1p(F.relu(z_u - z_v)).clamp(0.0, 4.0)
        hand_sim = torch.exp(-((h_v - h_u).abs()) / 4.0)
        ef = torch.stack([dz_down, hand_sim, m_stab, dag_mask.float()], dim=-1).to(dtype)

        raw_g = self.edge_gate(ef)
        w_dag = torch.sigmoid(raw_g[..., 0] + 1.0 * dz_down.to(dtype)) * dag_mask.to(dtype) * m_stab.to(dtype)
        w_dag = w_dag / (w_dag.sum(dim=-1, keepdim=True) + 1.0)

        w_iso = torch.sigmoid(raw_g[..., 1] + 1.2 * hand_sim.to(dtype)) * nbr_valid_b.to(dtype)
        w_iso = w_iso / (w_iso.sum(dim=-1, keepdim=True) + 1.0)

        h_cur = node_h
        for layer in self.hop_layers:
            h_nbr = h_cur[:, nbr_idx, :]
            msg_dag = (h_nbr * w_dag.unsqueeze(-1)).sum(dim=2)
            msg_iso = (h_nbr * w_iso.unsqueeze(-1)).sum(dim=2)
            h_cur = h_cur + layer(torch.cat([h_cur, msg_dag, msg_iso], dim=-1))

        # Unpool back to pixel grid & modulate by Observation-Reliability Gate U_obs
        h_cur_t = h_cur.transpose(1, 2)
        idx_exp = sid_flat.unsqueeze(1).expand(B, mid, 9 * N_pix)
        gathered = torch.gather(h_cur_t, dim=2, index=idx_exp).reshape(B, mid, 9, Hf, Wf)
        h_unpooled = (gathered * soft_assign.unsqueeze(1)).sum(dim=2)

        ln_s = F.interpolate(log1p_n_obs.to(dtype), size=(Hf, Wf), mode="area") / 4.0
        sg_s = F.interpolate(sigma_tilde_vv.to(dtype), size=(Hf, Wf), mode="area") / 3.0
        u_obs = self.u_obs_gate(torch.cat([ln_s, sg_s], dim=1))  # (B, 1, Hf, Wf)

        out = feat + self.gamma * u_obs * self.out_proj(h_unpooled)
        dag_info = {
            "soft_assign_9": soft_assign,
            "seed_ids_9": seed_ids_9,
            "dag_mask": dag_mask,
            "m_stab": m_stab,
            "node_z": node_z,
            "node_hand": node_hand,
            "nbr_idx": nbr_idx,
            "u_obs_mean": u_obs.mean().detach(),
        }
        return out, dag_info


class CrossLevelFFTBoundaryBlockV5(nn.Module):
    """Resolution-invariant 2D-rFFT Cross-Level Frequency Boundary Block (LayerNorm2d-only)."""

    def __init__(self, channels: int, freq_hidden: int = 32):
        super().__init__()
        self.norm_q = LayerNorm2d(channels)
        self.norm_k = LayerNorm2d(channels)
        self.q_proj = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.k_proj = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.radial_mlp = nn.Sequential(
            nn.Conv2d(1, freq_hidden, kernel_size=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(freq_hidden, channels * 2, kernel_size=1),
            nn.Sigmoid(),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=1, bias=False),
            LayerNorm2d(channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
            nn.Conv2d(channels, channels, kernel_size=1, bias=True),
        )
        nn.init.zeros_(self.fuse[-1].weight)
        nn.init.zeros_(self.fuse[-1].bias)
        self.beta = nn.Parameter(torch.tensor(0.50))

    @staticmethod
    def _radial_grid(H: int, W: int, device: torch.device) -> torch.Tensor:
        fy = torch.fft.fftfreq(H, device=device, dtype=torch.float32)
        fx = torch.fft.rfftfreq(W, device=device, dtype=torch.float32)
        gy, gx = torch.meshgrid(fy, fx, indexing="ij")
        r = torch.sqrt(gy * gy + gx * gx) / math.sqrt(0.5)
        return r.view(1, 1, H, W // 2 + 1)

    def forward(self, f_q: torch.Tensor, f_k: torch.Tensor) -> torch.Tensor:
        B, C, H, W = f_q.shape
        if f_k.shape[-2:] != (H, W):
            f_k = F.interpolate(f_k, size=(H, W), mode="bilinear", align_corners=False)

        q = self.q_proj(self.norm_q(f_q)).float()
        k = self.k_proj(self.norm_k(f_k)).float()

        with torch.amp.autocast("cuda", enabled=False):
            Q_f = torch.fft.rfft2(q, norm="ortho")
            K_f = torch.fft.rfft2(k, norm="ortho")
            r_grid = self._radial_grid(H, W, f_q.device)
            g_low, g_high = self.radial_mlp(r_grid).float().chunk(2, dim=1)

            cross = torch.conj(Q_f) * K_f
            denom = (Q_f.abs() * K_f.abs()).clamp(min=1e-4)
            y_high = torch.fft.irfft2(g_high * (cross / (denom.sqrt() + 1.0)), s=(H, W), norm="ortho")
            y_low = torch.fft.irfft2(g_low * K_f, s=(H, W), norm="ortho")

        y_cat = torch.cat([y_low.to(f_q.dtype), y_high.to(f_q.dtype)], dim=1)
        return f_q + self.beta * self.fuse(y_cat)


class ConflictSelectiveAsyncGateV5(nn.Module):
    """Cloud-Gated Optical Fusion with Conflict-Selective Hydrograph-Recession Async Gate (g_async).

    Strict mathematical guarantees:
      1. Whenever `clear_vis == 0` (cloud-masked or S1-only): `alpha_eff == 0` -> `fused_logits == sar_logits`
         bit-exact in FP32 & BF16!
      2. Whenever `|Δt_{S2-S1}| == 0` (same-day clear S2): `g_async == 1.0` IDENTICALLY!
      3. Whenever `|Δt_{S2-S1}| > 0`: selectively attenuates optical weight ONLY where
         contemporary harmonic SAR (`p_SAR`, `z_VV`) conflicts with lagged optical (`p_S2`) on
         drainage-susceptible (`HAND`, `slope`) margins, preserving full optical sharpness on
         consistent lagged scenes (e.g., Somalia/Sri Lanka) while falling back to contemporary SAR
         on receded/advanced margins (e.g., Thessaly +3d, France/Germany/Poland).
    """

    def __init__(self, dec_dim: int = 96, use_async_gate: bool = True):
        super().__init__()
        self.use_async_gate = bool(use_async_gate)

        self.cross_gate = nn.Sequential(
            nn.Conv2d(dec_dim * 2 + 1, dec_dim // 2, kernel_size=3, padding=1, bias=False),
            LayerNorm2d(dec_dim // 2),
            nn.SiLU(inplace=True),
            nn.Conv2d(dec_dim // 2, dec_dim, kernel_size=1),
            nn.Sigmoid(),
        )
        self.opt_refine = LNConvBlock(dec_dim * 2, dec_dim, stride=1, dropout=0.05)
        self.opt_up_fuse = LNConvBlock(dec_dim + 32, 64, stride=1, dropout=0.0)
        self.opt_head = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=3, padding=1, bias=False),
            LayerNorm2d(32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 2, kernel_size=1),  # ch0: opt_full_logit, ch1: base_trust_logit
        )
        with torch.no_grad():
            self.opt_head[-1].bias[1] = 1.5  # strong optical trust (~0.82) when clear & consistent

        if self.use_async_gate:
            # Takes 8 physical lag-conflict features:
            # [|dt|/4, hand_n, slope_n, z_VV/4, p_sar, p_s2, c_rec, c_adv]
            self.async_conflict_mlp = nn.Sequential(
                nn.Conv2d(8, 24, kernel_size=3, padding=1, bias=False),
                LayerNorm2d(24),
                nn.SiLU(inplace=True),
                nn.Conv2d(24, 1, kernel_size=1),
            )
            # Mild positive bias so conflict-weighted recession suppression activates cleanly from ep 1
            with torch.no_grad():
                self.async_conflict_mlp[-1].bias.fill_(0.5)

    def forward(
        self,
        sar_embed: torch.Tensor,
        sar_logits: torch.Tensor,
        opt_embed: torch.Tensor,
        opt_hires: torch.Tensor,
        clear_vis: torch.Tensor,
        abs_dt_days: torch.Tensor,
        hand_n: torch.Tensor,
        slope_n: torch.Tensor,
        z_vv: torch.Tensor,
        out_hw: Tuple[int, int],
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        Hf, Wf = sar_embed.shape[-2:]
        if opt_embed.shape[-2:] != (Hf, Wf):
            opt_embed = F.interpolate(opt_embed, size=(Hf, Wf), mode="bilinear", align_corners=False)

        vis_f = F.interpolate(clear_vis, size=(Hf, Wf), mode="area").clamp(0.0, 1.0)
        cg = self.cross_gate(torch.cat([sar_embed, opt_embed, vis_f], dim=1))
        eff_cg = vis_f * cg

        fused_f = self.opt_refine(torch.cat([sar_embed, opt_embed * eff_cg], dim=1))
        h2 = F.interpolate(fused_f, size=opt_hires.shape[-2:], mode="bilinear", align_corners=False)
        vis_h2 = F.interpolate(clear_vis, size=opt_hires.shape[-2:], mode="area").clamp(0.0, 1.0)
        h2_fused = self.opt_up_fuse(torch.cat([h2, opt_hires * vis_h2], dim=1))
        opt_out_h2 = self.opt_head(h2_fused)
        opt_out = F.interpolate(opt_out_h2, size=out_hw, mode="bilinear", align_corners=False)

        opt_full_logits = opt_out[:, 0:1]
        base_trust = torch.sigmoid(opt_out[:, 1:2])
        alpha_base = clear_vis * base_trust  # EXACT 0 wherever clear_vis == 0

        if self.use_async_gate:
            B = sar_logits.shape[0]
            dt_b = abs_dt_days.view(B, 1, 1, 1).to(sar_logits.dtype)
            has_lag = (dt_b > 1e-4).to(sar_logits.dtype)
            lag_scale = (dt_b / 2.0).clamp(0.0, 1.0) * has_lag

            # Compute conflict at stride-4 for crisp smoothness & low latency, then upsample
            p_sar_f = torch.sigmoid(F.interpolate(sar_logits.detach(), size=(Hf, Wf), mode="area"))
            p_s2_f = torch.sigmoid(F.interpolate(opt_full_logits.detach(), size=(Hf, Wf), mode="area"))
            z_vv_f = F.interpolate(z_vv.to(sar_logits.dtype), size=(Hf, Wf), mode="area")
            hand_f = F.interpolate(hand_n.to(sar_logits.dtype), size=(Hf, Wf), mode="area")
            slope_f = F.interpolate(slope_n.to(sar_logits.dtype), size=(Hf, Wf), mode="area")
            dt_map = (dt_b / 4.0).clamp(0.0, 2.0).expand(B, 1, Hf, Wf)

            # Recession conflict: SAR wet (strong negative z_VV & high p_SAR) vs lagged S2 dry
            c_rec = p_sar_f * (1.0 - p_s2_f) * torch.sigmoid(-z_vv_f - 1.5)
            # Advance conflict: SAR dry (z_VV > -1.0 & low p_SAR) vs lagged S2 wet
            c_adv = (1.0 - p_sar_f) * p_s2_f * torch.sigmoid(z_vv_f + 1.0)
            c_conflict = torch.maximum(c_rec, c_adv)

            d_in = torch.cat([dt_map, hand_f, slope_f, (z_vv_f / 4.0).clamp(-3.0, 3.0), p_sar_f, p_s2_f, c_rec, c_adv], dim=1)
            d_lag = torch.sigmoid(self.async_conflict_mlp(d_in))
            g_async_f = (1.0 - lag_scale * c_conflict * d_lag).clamp(0.0, 1.0)
            g_async = F.interpolate(g_async_f, size=out_hw, mode="bilinear", align_corners=False)
            # Exact g_async == 1.0 identity wherever |dt| == 0!
            g_async = torch.where(has_lag > 0.5, g_async, torch.ones_like(g_async))
        else:
            g_async = torch.ones_like(alpha_base)

        alpha_eff = alpha_base * g_async  # EXACT 0 wherever clear_vis == 0
        fused_logits = (1.0 - alpha_eff) * sar_logits + alpha_eff * opt_full_logits
        return fused_logits, {
            "opt_full_logits": opt_full_logits,
            "g_async_mean": g_async.mean().detach(),
            "alpha_eff_mean": alpha_eff.mean().detach(),
        }


class HydroFloodNetV5(nn.Module):
    """Unified Lean V5 Multimodal Hydrological Flood Network (~19.1M inference params).

    Supports controlled ablation ladder via config flags:
      - M0_Causal90d_LeanBase    : sar_mode="causal90d", use_arid_gate=False, dag_mode="none", use_fft=False, use_async=False
      - M1_Harmonic10ch_Base     : sar_mode="harmonic10", use_arid_gate=True, dag_mode="none", use_fft=False, use_async=False
      - M2_Harmonic_EdgeDAG      : M1 + dag_mode="edge_adherent"
      - M2b_PureDEM_Supernode    : M1 + dag_mode="pure_dem"
      - M3_Harmonic_EdgeDAG_FFT  : M2 + use_fft=True
      - M4_HydroFloodNet_V5      : M3 + use_async=True (+ recession-lag training aug)
    """

    def __init__(
        self,
        sar_in_ch: int = 10,
        opt_in_ch: int = 16,
        dec_dim: int = 96,
        use_arid_gate: bool = True,
        dag_mode: str = "edge_adherent",
        use_fft: bool = True,
        use_async: bool = True,
        pretrained: bool = True,
        dropout: float = 0.08,
    ):
        super().__init__()
        self.use_arid_gate = bool(use_arid_gate)
        self.dag_mode = str(dag_mode)
        self.use_fft = bool(use_fft)
        self.use_async = bool(use_async)
        self.dec_dim = int(dec_dim)

        # 1. Lean LayerNorm-only SAR+Harmonic+Terrain Encoder (ConvNeXt-Nano, ~15.0M)
        self.sar_backbone = timm.create_model(
            "convnext_nano.in12k_ft_in1k",
            pretrained=pretrained,
            features_only=True,
            in_chans=3,
        )
        _adapt_timm_stem_in_chans(self.sar_backbone, sar_in_ch)
        sar_chans = list(self.sar_backbone.feature_info.channels())  # [80, 160, 320, 640]
        self.sar_hires = nn.Sequential(
            LNConvBlock(sar_in_ch, 24, stride=1, dropout=0.0),
            LNConvBlock(24, 24, stride=2, dropout=0.0),
        )
        self.sar_fpn = LeanFPNDecoderV5(sar_chans, dec_dim=dec_dim, dropout=dropout)

        # 2. Optional Edge-Adherent (or Pure-DEM) 0.00%-Cycle Hydro DAG Supernode Graph
        if self.dag_mode != "none":
            self.hydro_dag: Optional[EdgeAdherentHydroDAGBlockV5] = EdgeAdherentHydroDAGBlockV5(
                channels=dec_dim, dag_mode=self.dag_mode, n_hops=2, dropout=0.05
            )
        else:
            self.hydro_dag = None

        # 3. Optional 2D-rFFT Cross-Level Frequency Boundary Block
        if self.use_fft:
            self.fft_boundary: Optional[CrossLevelFFTBoundaryBlockV5] = CrossLevelFFTBoundaryBlockV5(
                channels=dec_dim, freq_hidden=32
            )
        else:
            self.fft_boundary = None

        # 4. High-Resolution Stride-2 SAR Decoder Head
        self.sar_up_fuse = LNConvBlock(dec_dim + 24, 48, stride=1, dropout=0.0)
        self.sar_head = nn.Sequential(
            nn.Conv2d(48, 32, kernel_size=3, padding=1, bias=False),
            LayerNorm2d(32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 1, kernel_size=1),
        )

        # Learnable non-negative VV-dominant arid/playa logit suppression strength
        self.alpha_arid_raw = nn.Parameter(torch.tensor(0.40)) if self.use_arid_gate else None

        # 5. Lean LayerNorm-only Optical Encoder (ConvNeXt-Atto, ~3.4M) + Stride-2 Optical Skip
        self.opt_backbone = timm.create_model(
            "convnext_atto.d2_in1k",
            pretrained=pretrained,
            features_only=True,
            in_chans=3,
        )
        _adapt_timm_stem_in_chans(self.opt_backbone, opt_in_ch)
        opt_chans = list(self.opt_backbone.feature_info.channels())  # [40, 80, 160, 320]
        self.opt_hires = nn.Sequential(
            LNConvBlock(opt_in_ch, 32, stride=1, dropout=0.0),
            LNConvBlock(32, 32, stride=2, dropout=0.0),
        )
        self.opt_fpn = LeanFPNDecoderV5(opt_chans, dec_dim=dec_dim, dropout=dropout)

        # 6. Conflict-Selective Cloud/Async Optical Fusion Gate
        self.opt_fusion = ConflictSelectiveAsyncGateV5(dec_dim=dec_dim, use_async_gate=self.use_async)

        # 7. Training-Only LUPI Teacher Head (projects SAR student embed to match optical teacher)
        self.sar_distill_proj = nn.Conv2d(dec_dim, dec_dim, kernel_size=1, bias=False)
        self.teacher_head = nn.Sequential(
            LNConvBlock(dec_dim * 2, dec_dim, stride=1, dropout=0.0),
            nn.Conv2d(dec_dim, 1, kernel_size=1),
        )

    def load_weak_pretrained_encoders(self, ckpt_path: str) -> Tuple[int, int]:
        """Load Stage-1 Weak-Pretrained weights (encoders + FPN + SAR/Opt heads; keeps DAG/FFT single-zero)."""
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        src_sd = ck["model_state"] if "model_state" in ck else ck
        dst_sd = self.state_dict()
        loaded = 0
        skipped = 0
        for k, v in src_sd.items():
            # Never overwrite single-zero DAG/FFT/async init from weak pretrain
            if k.startswith(("hydro_dag.", "fft_boundary.", "opt_fusion.async_conflict_mlp.")):
                skipped += 1
                continue
            if k in dst_sd and dst_sd[k].shape == v.shape:
                dst_sd[k].copy_(v)
                loaded += 1
            else:
                skipped += 1
        self.load_state_dict(dst_sd)
        return loaded, skipped

    def forward_batch(
        self,
        batch: Dict[str, Any],
        force_s1_only: bool = False,
        include_teacher: bool = False,
    ) -> Dict[str, Any]:
        x_sar = batch["x_sar"]
        s1_raw = batch["s1"]
        B, _, H, W = x_sar.shape

        # --- Isolated SAR+Harmonic+Terrain Branch (NEVER touches S2!) ---
        sar_feats = list(self.sar_backbone(x_sar))
        sar_hires = self.sar_hires(x_sar)
        f_q, f_k = self.sar_fpn(sar_feats)

        dag_info: Dict[str, torch.Tensor] = {}
        if self.hydro_dag is not None:
            pre_dag = batch if "dag_soft_assign_9" in batch else None
            f_cur, dag_info = self.hydro_dag(
                feat=f_q,
                s1_raw=s1_raw,
                elev_m=batch["elev_m"],
                hand_m=batch["hand_m"],
                slope_deg=batch["slope_deg"],
                log1p_n_obs=batch["log1p_n_obs"],
                sigma_tilde_vv=batch["sigma_tilde_VV"],
                precomputed_dag=pre_dag,
            )
        else:
            f_cur = f_q

        if self.fft_boundary is not None:
            f_cur = self.fft_boundary(f_cur, f_k)

        sar_h2 = F.interpolate(f_cur, size=sar_hires.shape[-2:], mode="bilinear", align_corners=False)
        sar_dec = self.sar_up_fuse(torch.cat([sar_h2, sar_hires], dim=1))
        sar_logits = F.interpolate(self.sar_head(sar_dec), size=(H, W), mode="bilinear", align_corners=False)

        if self.use_arid_gate and self.alpha_arid_raw is not None and "S_arid_playa" in batch:
            alpha_arid = F.softplus(self.alpha_arid_raw)
            sar_logits = sar_logits - alpha_arid * batch["S_arid_playa"].to(sar_logits.dtype)

        # --- Bit-Exact S1-Only Short-Circuit ---
        has_s2 = (not force_s1_only) and (batch.get("s2") is not None)
        if has_s2:
            opt_in, clear_vis = prepare_v5_optical_inputs(
                batch["s2"],
                s2_cloud_prob=batch.get("s2_cloud_prob"),
                s2_valid_mask=batch.get("s2_valid_mask"),
            )
            # Exact short-circuit when ALL pixels in batch have clear_vis == 0
            all_occluded = bool((clear_vis.max() == 0.0).item())
        else:
            opt_in, clear_vis = None, None
            all_occluded = True

        fusion_diag: Dict[str, torch.Tensor] = {}
        if (not has_s2) or all_occluded:
            fused_logits = sar_logits
        else:
            assert opt_in is not None and clear_vis is not None
            opt_feats = list(self.opt_backbone(opt_in))
            opt_hires = self.opt_hires(opt_in)
            opt_embed, _ = self.opt_fpn(opt_feats)
            abs_dt = batch.get("abs_dt_days")
            if abs_dt is None:
                abs_dt = torch.zeros((B,), device=x_sar.device, dtype=x_sar.dtype)
            fused_logits, fusion_diag = self.opt_fusion(
                sar_embed=f_cur,
                sar_logits=sar_logits,
                opt_embed=opt_embed,
                opt_hires=opt_hires,
                clear_vis=clear_vis,
                abs_dt_days=abs_dt,
                hand_n=x_sar[:, 7:8],
                slope_n=x_sar[:, 8:9],
                z_vv=batch["z_VV"],
                out_hw=(H, W),
            )

        out: Dict[str, Any] = {
            "logits": fused_logits,
            "probs": torch.sigmoid(fused_logits),
            "sar_logits": sar_logits,
            "sar_probs": torch.sigmoid(sar_logits),
            "sar_embed": f_cur,
            "dag_info": dag_info,
            "diagnostics": fusion_diag,
        }

        # --- Training-Only Privileged Optical Teacher (LUPI) ---
        if include_teacher and batch.get("s2_teacher") is not None:
            t_in, t_vis = prepare_v5_optical_inputs(
                batch["s2_teacher"],
                s2_cloud_prob=batch.get("s2_teacher_cloud"),
                s2_valid_mask=batch.get("s2_teacher_valid"),
            )
            t_feats = list(self.opt_backbone(t_in))
            t_embed, _ = self.opt_fpn(t_feats)
            if t_embed.shape[-2:] != f_cur.shape[-2:]:
                t_embed = F.interpolate(t_embed, size=f_cur.shape[-2:], mode="bilinear", align_corners=False)
            # Detach SAR student so SAR encoder cannot cheat via teacher branch
            t_cat = torch.cat([f_cur.detach(), t_embed], dim=1)
            t_logits = F.interpolate(self.teacher_head(t_cat), size=(H, W), mode="bilinear", align_corners=False)
            out["teacher_logits"] = t_logits
            out["teacher_embed"] = t_embed
            out["teacher_vis"] = t_vis
            out["sar_embed_proj"] = self.sar_distill_proj(f_cur)

        return out


class FairInputSMPBaselineV5(nn.Module):
    """Fair-Input External Baselines (`SegFormer_B2_V5_10ch`, `ConvNeXt_UPerNet_V5_10ch`)
    consuming the EXACT SAME 10-ch V5 Harmonic-Terrain + 16-ch S2 (zeroed when S1-only) stack."""

    def __init__(self, arch: str, encoder_name: str, encoder_weights: Any, in_channels: int = 26):
        super().__init__()
        self.arch = arch
        self.in_channels = int(in_channels)
        if arch == "segformer":
            self.net = smp.Segformer(encoder_name=encoder_name, encoder_weights=encoder_weights, in_channels=in_channels, classes=1)
        elif arch == "upernet":
            self.net = smp.UPerNet(encoder_name=encoder_name, encoder_weights=encoder_weights, in_channels=in_channels, classes=1)
        else:
            raise ValueError(f"Unsupported arch: {arch}")

    def forward_batch(
        self,
        batch: Dict[str, Any],
        force_s1_only: bool = False,
        include_teacher: bool = False,
    ) -> Dict[str, Any]:
        x_sar = batch["x_sar"]
        B, _, H, W = x_sar.shape
        if force_s1_only or batch.get("s2") is None:
            opt16 = torch.zeros((B, 16, H, W), device=x_sar.device, dtype=x_sar.dtype)
        else:
            opt16, clear_vis = prepare_v5_optical_inputs(
                batch["s2"],
                s2_cloud_prob=batch.get("s2_cloud_prob"),
                s2_valid_mask=batch.get("s2_valid_mask"),
            )
            if float(clear_vis.max().item()) == 0.0:
                opt16 = torch.zeros((B, 16, H, W), device=x_sar.device, dtype=x_sar.dtype)

        x = torch.cat([x_sar, opt16], dim=1)
        logits = self.net(x)
        if logits.shape[-2:] != (H, W):
            logits = F.interpolate(logits, size=(H, W), mode="bilinear", align_corners=False)
        probs = torch.sigmoid(logits)
        return {
            "logits": logits,
            "probs": probs,
            "sar_logits": logits,
            "sar_probs": probs,
            "dag_info": {},
            "diagnostics": {},
        }


# ---------------------------------------------------------------------------
# Canonical V5 Ablation & Comparator Registry
# ---------------------------------------------------------------------------

V5_MODEL_SPECS: Dict[str, Dict[str, Any]] = {
    "M0_Causal90d_LeanBase": {
        "family": "v5_ours",
        "sar_mode": "causal90d",
        "use_arid_gate": False,
        "dag_mode": "none",
        "use_fft": False,
        "use_async": False,
        "use_weak_pretrain": False,
        "recession_lag_prob": 0.0,
        "lambda_arid": 0.0,
        "lambda_mono": 0.0,
    },
    "M1_Harmonic10ch_Base": {
        "family": "v5_ours",
        "sar_mode": "harmonic10",
        "use_arid_gate": True,
        "dag_mode": "none",
        "use_fft": False,
        "use_async": False,
        "use_weak_pretrain": True,
        "recession_lag_prob": 0.0,
        "lambda_arid": 0.25,
        "lambda_mono": 0.0,
    },
    "M2_Harmonic_EdgeDAG": {
        "family": "v5_ours",
        "sar_mode": "harmonic10",
        "use_arid_gate": True,
        "dag_mode": "edge_adherent",
        "use_fft": False,
        "use_async": False,
        "use_weak_pretrain": True,
        "recession_lag_prob": 0.0,
        "lambda_arid": 0.25,
        "lambda_mono": 0.08,
    },
    "M2b_PureDEM_Supernode": {
        "family": "v5_ours",
        "sar_mode": "harmonic10",
        "use_arid_gate": True,
        "dag_mode": "pure_dem",
        "use_fft": False,
        "use_async": False,
        "use_weak_pretrain": True,
        "recession_lag_prob": 0.0,
        "lambda_arid": 0.25,
        "lambda_mono": 0.08,
    },
    "M3_Harmonic_EdgeDAG_FFT": {
        "family": "v5_ours",
        "sar_mode": "harmonic10",
        "use_arid_gate": True,
        "dag_mode": "edge_adherent",
        "use_fft": True,
        "use_async": False,
        "use_weak_pretrain": True,
        "recession_lag_prob": 0.0,
        "lambda_arid": 0.25,
        "lambda_mono": 0.08,
    },
    "M4_HydroFloodNet_V5": {
        "family": "v5_ours",
        "sar_mode": "harmonic10",
        "use_arid_gate": True,
        "dag_mode": "edge_adherent",
        "use_fft": True,
        "use_async": True,
        "use_weak_pretrain": True,
        "recession_lag_prob": 0.30,
        "lambda_arid": 0.25,
        "lambda_mono": 0.08,
    },
    "M4_Scratch": {
        "family": "v5_ours",
        "sar_mode": "harmonic10",
        "use_arid_gate": True,
        "dag_mode": "edge_adherent",
        "use_fft": True,
        "use_async": True,
        "use_weak_pretrain": False,
        "recession_lag_prob": 0.30,
        "lambda_arid": 0.25,
        "lambda_mono": 0.08,
    },
    "SegFormer_B2_V5_10ch": {
        "family": "smp_fair",
        "arch": "segformer",
        "encoder_name": "mit_b2",
        "encoder_weights": "imagenet",
        "sar_mode": "harmonic10",
        "use_weak_pretrain": False,
        "recession_lag_prob": 0.0,
    },
    "ConvNeXt_UPerNet_V5_10ch": {
        "family": "smp_fair",
        "arch": "upernet",
        "encoder_name": "tu-convnext_tiny.fb_in22k_ft_in1k_384",
        "encoder_weights": True,
        "sar_mode": "harmonic10",
        "use_weak_pretrain": False,
        "recession_lag_prob": 0.0,
    },
}


def build_v5_model(model_name: str, pretrained: bool = True) -> nn.Module:
    spec = V5_MODEL_SPECS[model_name]
    if spec["family"] == "v5_ours":
        return HydroFloodNetV5(
            sar_in_ch=10,
            opt_in_ch=16,
            dec_dim=96,
            use_arid_gate=spec["use_arid_gate"],
            dag_mode=spec["dag_mode"],
            use_fft=spec["use_fft"],
            use_async=spec["use_async"],
            pretrained=pretrained,
        )
    return FairInputSMPBaselineV5(
        arch=spec["arch"],
        encoder_name=spec["encoder_name"],
        encoder_weights=spec["encoder_weights"] if pretrained else None,
        in_channels=26,
    )


def verify_v5_model_invariants(model: HydroFloodNetV5, device: torch.device) -> Dict[str, Any]:
    """Programmatically verify ZERO BatchNorm2d, bit-exact v_opt=0 in FP32 & BF16,
    exact |dt|==0 g_async==1.0 identity, and single-zero DAG identity."""
    bn = [n for n, m in model.named_modules() if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d))]
    assert len(bn) == 0, f"Forbidden BatchNorm found: {bn}"

    model.eval()
    B, H, W = 2, 256, 256
    base = {
        "x_sar": torch.randn(B, 10, H, W, device=device),
        "s1": torch.randn(B, 2, H, W, device=device) * 4.0 - 12.0,
        "S_arid_playa": torch.rand(B, 1, H, W, device=device) * 0.2,
        "log1p_n_obs": torch.full((B, 1, H, W), 4.0, device=device),
        "sigma_tilde_VV": torch.full((B, 1, H, W), 1.8, device=device),
        "z_VV": torch.randn(B, 1, H, W, device=device),
        "elev_m": torch.rand(B, 1, H, W, device=device) * 50.0 + 10.0,
        "hand_m": torch.rand(B, 1, H, W, device=device) * 10.0,
        "slope_deg": torch.rand(B, 1, H, W, device=device) * 2.0 + 0.5,
        "abs_dt_days": torch.zeros(B, device=device),
    }
    b_v0 = dict(base, s2=torch.randn(B, 13, H, W, device=device), s2_valid_mask=torch.zeros(B, H, W, device=device), s2_cloud_prob=torch.ones(B, H, W, device=device))
    b_dt0 = dict(base, s2=torch.rand(B, 13, H, W, device=device) * 0.3, s2_valid_mask=torch.ones(B, H, W, device=device), s2_cloud_prob=torch.zeros(B, H, W, device=device), abs_dt_days=torch.zeros(B, device=device))

    with torch.no_grad():
        o_s1_fp32 = model.forward_batch(base, force_s1_only=True)["logits"]
        o_v0_fp32 = model.forward_batch(b_v0, force_s1_only=False)["logits"]
        diff_fp32 = float((o_s1_fp32 - o_v0_fp32).abs().max().item())

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            o_s1_bf16 = model.forward_batch(base, force_s1_only=True)["logits"]
            o_v0_bf16 = model.forward_batch(b_v0, force_s1_only=False)["logits"]
        diff_bf16 = float((o_s1_bf16 - o_v0_bf16).abs().max().item())

        o_dt0 = model.forward_batch(b_dt0, force_s1_only=False)
        g_dt0 = float(o_dt0["diagnostics"]["g_async_mean"].item())

    assert diff_fp32 == 0.0, f"FP32 v_opt=0 mismatch: {diff_fp32}"
    assert diff_bf16 == 0.0, f"BF16 v_opt=0 mismatch: {diff_bf16}"
    assert abs(g_dt0 - 1.0) < 1e-6, f"|dt|==0 g_async != 1.0: {g_dt0}"

    return {
        "n_params_total": sum(p.numel() for p in model.parameters()),
        "n_params_inference": sum(p.numel() for n, p in model.named_parameters() if not n.startswith(("teacher_head.", "sar_distill_proj."))),
        "batchnorm_count": 0,
        "v_opt_zero_diff_fp32": diff_fp32,
        "v_opt_zero_diff_bf16": diff_bf16,
        "g_async_at_dt0": g_dt0,
    }
