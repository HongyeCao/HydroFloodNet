#!/usr/bin/env python3
"""Stage V5-1 Prototype: Edge-Adherent Catchment-HAND DAG Supernodes + 2D-rFFT Cross-Level Decoder.

Strictly uses `python`.
Never modifies any V4 checkpoints, tables, figures, or raw datasets.

Verifies on 10 representative 512x512 Sen1Floods11 chips (coastal <5m Sri Lanka/Spain,
ultra-flat <0.2 deg Bolivia, narrow major channels USA/Paraguay, semi-arid Somalia):
  (a) Edge-Adherent Iso-HAND DAG Supernodes (~256-400 supernodes/chip):
        - Jointly partitioned using 10 m SAR (+ clear optical) Sobel edge barrier + FABDEM/HAND bands
        - Strictly monotonic directed edges (z_u > z_v) with non-learned flat/coastal damping (z < 5m, slope < 0.2 deg)
        - Verifies 0.00% directed cycles via Kahn's topological sort (vs. 8.0-11.4% in V4 Stride-16 D8)
        - Measures boundary recall & under-segmentation error against 10 m ground-truth water boundaries
          vs. pure DEM/HAND binning
        - Verifies exact single-zero identity (max |diff| == 0.0 at init) + non-zero step-1 gradient
  (b) Lightweight 2D-rFFT Cross-Level Boundary Block:
        - Resolution-invariant radial spectral gating + F^{-1}(F(F_q)^* * F(F_k)) cross-level correlation
        - Strictly LayerNorm2d (ZERO BatchNorm2d anywhere)
        - Bit-exact v_opt = 0 SAR-only fallback (max |diff| == 0.0)
  (c) Lean V5 Architecture Footprint & RTX 5060 Ti BF16 Latency Benchmark:
        - Parameter count breakdown (aiming significantly leaner than V4's 38.15M)
        - Warmed-up BF16 AMP forward & forward+backward latency + peak VRAM on local RTX 5060 Ti.

Outputs:
  - `outputs/tables/v5_02_dag_fft_chip_verification.csv`
  - `outputs/tables/v5_02_dag_fft_benchmark.json`
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import binary_dilation, binary_erosion

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from scripts.models_v2.dataset_v2 import COV_V2_IDX
from scripts.models_v2.hydro_flood_net_v2 import _adapt_timm_stem_in_chans
from scripts.models_v2.physics_gates_v2 import LayerNorm2d

PROC_V2_DIR = WORKSPACE_ROOT / "data" / "processed_v2"
TABLES_DIR = WORKSPACE_ROOT / "outputs" / "tables"
OUT_CHIP_CSV = TABLES_DIR / "v5_02_dag_fft_chip_verification.csv"
OUT_BENCH_JSON = TABLES_DIR / "v5_02_dag_fft_benchmark.json"

REPRESENTATIVE_10_CHIPS: List[Tuple[str, str]] = [
    ("Sri-Lanka_321316", "coastal_lt5m"),
    ("Sri-Lanka_713926", "coastal_lt5m"),
    ("Spain_7387658", "coastal_lt5m"),
    ("Spain_4282030", "coastal_lt5m"),
    ("Bolivia_129334", "flat_lt02deg"),
    ("Bolivia_242570", "flat_lt02deg"),
    ("Bolivia_60373", "flat_lt02deg"),
    ("USA_770353", "narrow_channel"),
    ("Paraguay_247656", "narrow_channel"),
    ("Somalia_371421", "semiarid_channel"),
]


# ---------------------------------------------------------------------------
# 1. Edge-Adherent Catchment-HAND DAG Supernode Construction & Message Passing
# ---------------------------------------------------------------------------

def compute_10m_sobel_edge_map(
    s1_vv_vh: torch.Tensor,
    s2_mndwi: Optional[torch.Tensor] = None,
    clear_vis: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute 10 m SAR (+ optional clear-optical) Sobel edge magnitude map in [0, 1].

    Strictly respects v_opt = 0 invariance: whenever clear_vis == 0 (or s2_mndwi is None),
    optical gradients contribute exact 0.0.
    """
    device, dtype = s1_vv_vh.device, s1_vv_vh.dtype
    kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=device, dtype=dtype).view(1, 1, 3, 3) / 8.0
    ky = kx.transpose(-1, -2)

    # Mild 3x3 smoothing suppresses single-pixel SAR speckle before Sobel differentiation
    vv = F.avg_pool2d(s1_vv_vh[:, 0:1], kernel_size=3, stride=1, padding=1)
    vh = F.avg_pool2d(s1_vv_vh[:, 1:2], kernel_size=3, stride=1, padding=1)
    gx_vv = F.conv2d(vv, kx, padding=1)
    gy_vv = F.conv2d(vv, ky, padding=1)
    gx_vh = F.conv2d(vh, kx, padding=1)
    gy_vh = F.conv2d(vh, ky, padding=1)
    edge_sar = torch.sqrt(gx_vv * gx_vv + gy_vv * gy_vv + 0.35 * (gx_vh * gx_vh + gy_vh * gy_vh) + 1e-6)
    edge_sar = torch.tanh(edge_sar / 2.2)

    if s2_mndwi is not None and clear_vis is not None:
        vis = clear_vis.clamp(0.0, 1.0)
        # Only compute optical edge where local 3x3 neighborhood is clear
        vis_min = -F.max_pool2d(-vis, kernel_size=3, stride=1, padding=1)
        m_s = F.avg_pool2d(s2_mndwi * vis, kernel_size=3, stride=1, padding=1)
        gx_o = F.conv2d(m_s, kx, padding=1)
        gy_o = F.conv2d(m_s, ky, padding=1)
        edge_opt = torch.tanh(torch.sqrt(gx_o * gx_o + gy_o * gy_o + 1e-6) / 0.18) * vis_min
        return torch.maximum(edge_sar, edge_opt)

    return edge_sar


def build_edge_adherent_supernodes_gpu(
    sar_intensity: torch.Tensor,
    edge_map_10m: torch.Tensor,
    elev_m: torch.Tensor,
    hand_m: torch.Tensor,
    grid_h: int = 16,
    grid_w: int = 16,
    n_iters: int = 3,
    w_sar: float = 2.0,
    w_edge: float = 3.5,
    w_hand: float = 1.2,
    w_elev: float = 0.8,
    temp: float = 0.25,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fast GPU-vectorized 9-neighborhood Edge-Adherent Iso-HAND Supernode Assignment.

    Operates on stride-4 (128x128) maps derived from 10 m SAR/optical + 30-90 m FABDEM/HAND.
    Each pixel evaluates affinity to its 3x3 surrounding supernode seeds, incorporating a
    midpoint 10 m Sobel edge barrier so supernodes snap tightly to 10 m riverbanks and
    floodwater edges instead of blocky DEM/HAND cells.

    Returns:
        soft_assign_9: (B, 9, Hf, Wf) normalized soft assignment weights over 3x3 local seeds
        hard_node_id:  (B, Hf, Wf) int64 global supernode index in [0, K-1]
        seed_indices_9:(B, 9, Hf, Wf) int64 global supernode index for each of the 9 local slots
    """
    B, _, Hf, Wf = sar_intensity.shape
    device, dtype = sar_intensity.device, sar_intensity.dtype
    K = grid_h * grid_w

    # Normalize features to comparable O(1) dimensionless scale
    f_sar = ((sar_intensity + 12.0) / 5.0).clamp(-4.0, 4.0)  # (B, C_s, Hf, Wf)
    f_hand = (torch.log1p(hand_m.clamp(min=0.0)) / 2.0).clamp(0.0, 3.0)
    z_med = elev_m.flatten(2).median(dim=-1).values.view(B, 1, 1, 1)
    f_elev = torch.asinh((elev_m - z_med) / 8.0).clamp(-3.0, 3.0)
    e_map = edge_map_10m.clamp(0.0, 1.0)

    # Normalized pixel coordinates in grid units [0, grid_h) x [0, grid_w)
    yy = (torch.arange(Hf, device=device, dtype=dtype) + 0.5) * (grid_h / float(Hf))
    xx = (torch.arange(Wf, device=device, dtype=dtype) + 0.5) * (grid_w / float(Wf))
    gy, gx = torch.meshgrid(yy, xx, indexing="ij")
    gy = gy.view(1, 1, Hf, Wf).expand(B, -1, -1, -1)
    gx = gx.view(1, 1, Hf, Wf).expand(B, -1, -1, -1)

    # Cell index of each pixel in the (grid_h, grid_w) lattice
    cell_r = gy.long().clamp(0, grid_h - 1).squeeze(1)  # (B, Hf, Wf)
    cell_c = gx.long().clamp(0, grid_w - 1).squeeze(1)

    # Precompute 9 surrounding supernode IDs per pixel
    offsets = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 0), (0, 1), (1, -1), (1, 0), (1, 1)]
    nbr_ids = []
    for dr, dc in offsets:
        nr = (cell_r + dr).clamp(0, grid_h - 1)
        nc = (cell_c + dc).clamp(0, grid_w - 1)
        nbr_ids.append(nr * grid_w + nc)
    seed_ids_9 = torch.stack(nbr_ids, dim=1)  # (B, 9, Hf, Wf)

    # Initial supernode centroids by area-averaging over regular (grid_h, grid_w) cells
    feat_stack = torch.cat([gy, gx, f_hand, f_elev, f_sar], dim=1)  # (B, D, Hf, Wf)
    D = feat_stack.shape[1]
    centroids = F.adaptive_avg_pool2d(feat_stack, (grid_h, grid_w)).flatten(2)  # (B, D, K)

    # Helper to sample 10 m edge map at normalized coordinates (y_grid, x_grid)
    def _sample_edge(y_g: torch.Tensor, x_g: torch.Tensor) -> torch.Tensor:
        # y_g, x_g: (B, 9, Hf, Wf) in [0, grid_h] x [0, grid_w]
        ny = (y_g / float(grid_h)) * 2.0 - 1.0
        nx = (x_g / float(grid_w)) * 2.0 - 1.0
        grid = torch.stack([nx, ny], dim=-1).reshape(B, 9 * Hf, Wf, 2)
        sampled = F.grid_sample(e_map, grid, mode="bilinear", padding_mode="border", align_corners=False)
        return sampled.reshape(B, 9, Hf, Wf)

    # Flatten spatial index for fast scatter updates
    N_pix = Hf * Wf
    seed_ids_flat = seed_ids_9.reshape(B, 9 * N_pix)  # (B, 9*N)
    feat_flat = feat_stack.reshape(B, D, N_pix)

    soft_assign = None
    for it in range(n_iters):
        # Gather centroids for all 9 local candidates: (B, D, 9, Hf, Wf)
        idx_exp = seed_ids_flat.unsqueeze(1).expand(B, D, 9 * N_pix)
        c_nbr = torch.gather(centroids, dim=2, index=idx_exp).reshape(B, D, 9, Hf, Wf)

        dy = gy.unsqueeze(2) - c_nbr[:, 0:1]
        dx = gx.unsqueeze(2) - c_nbr[:, 1:2]
        d_spatial = (dy * dy + dx * dx).squeeze(1)  # (B, 9, Hf, Wf)

        d_hand = ((f_hand.unsqueeze(2) - c_nbr[:, 2:3]) ** 2).squeeze(1)
        d_elev = ((f_elev.unsqueeze(2) - c_nbr[:, 3:4]) ** 2).squeeze(1)
        d_sar = ((f_sar.unsqueeze(2) - c_nbr[:, 4:]) ** 2).mean(dim=1)  # (B, 9, Hf, Wf)

        # Midpoint + quarter-point edge barrier along pixel -> seed segment
        if w_edge > 0.0:
            my1 = 0.5 * (gy.expand(B, 9, Hf, Wf) + c_nbr[:, 0])
            mx1 = 0.5 * (gx.expand(B, 9, Hf, Wf) + c_nbr[:, 1])
            my2 = 0.75 * gy.expand(B, 9, Hf, Wf) + 0.25 * c_nbr[:, 0]
            mx2 = 0.75 * gx.expand(B, 9, Hf, Wf) + 0.25 * c_nbr[:, 1]
            e_bar = 0.5 * (_sample_edge(my1, mx1) + _sample_edge(my2, mx2))
        else:
            e_bar = 0.0

        dist = d_spatial + w_hand * d_hand + w_elev * d_elev + w_sar * d_sar + w_edge * e_bar
        soft_assign = torch.softmax(-dist / max(temp, 1e-3), dim=1)  # (B, 9, Hf, Wf)

        if it < n_iters - 1:
            # Update supernode centroids via differentiable scatter_add
            w_flat = soft_assign.reshape(B, 9 * N_pix)
            denom = torch.zeros((B, 1, K), device=device, dtype=dtype)
            denom.scatter_add_(2, seed_ids_flat.unsqueeze(1), w_flat.unsqueeze(1))
            num = torch.zeros((B, D, K), device=device, dtype=dtype)
            # Repeat pixel features 9x matched to local slots
            f_rep = feat_flat.unsqueeze(2).expand(B, D, 9, N_pix).reshape(B, D, 9 * N_pix)
            num.scatter_add_(2, idx_exp, f_rep * w_flat.unsqueeze(1))
            centroids = num / denom.clamp(min=1e-4)

    assert soft_assign is not None
    best_slot = soft_assign.argmax(dim=1, keepdim=True)  # (B, 1, Hf, Wf)
    hard_node_id = torch.gather(seed_ids_9, dim=1, index=best_slot).squeeze(1)  # (B, Hf, Wf)
    return soft_assign, hard_node_id, seed_ids_9


class EdgeAdherentHydroDAGBlock(nn.Module):
    """Edge-Adherent Catchment-HAND Supernode DAG Message Passing Block (0.00% cycles guaranteed).

    Key guarantees:
      1. Supernodes are partitioned jointly from 10 m SAR (+ clear optical) Sobel edges + FABDEM/HAND.
      2. Directed edges strictly obey bare-earth potential z_u > z_v (0.00% directed cycles by
         potential-function acyclicity theorem), damped to 0 on coastal (z < 5m) and flat (slope < 0.2 deg)
         terrains via a non-learned stability mask (raw z NEVER enters encoder weights!).
      3. Strictly LayerNorm (ZERO BatchNorm).
      4. Single-Zero Identity at init: gamma_0 = 0.50 (learnable), out_proj weight = 0 ->
         exact identity at step 0 AND non-zero first-step gradient!
    """

    def __init__(
        self,
        channels: int,
        grid_h: int = 16,
        grid_w: int = 16,
        n_hops: int = 2,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.channels = int(channels)
        self.grid_h = int(grid_h)
        self.grid_w = int(grid_w)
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
            nn.Linear(16, 2),  # [downhill_dag_logit, iso_hand_terrace_logit]
        )
        # Single-zero output projection: W_out = 0, gamma_0 = 0.50
        self.out_proj = nn.Conv2d(mid, channels, kernel_size=1, bias=False)
        nn.init.zeros_(self.out_proj.weight)
        self.gamma = nn.Parameter(torch.tensor(0.50))

        # Precompute static 8-neighbor supernode lattice adjacency (K, 8)
        K = grid_h * grid_w
        offsets = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
        nbr_idx = torch.zeros((K, 8), dtype=torch.long)
        nbr_valid = torch.zeros((K, 8), dtype=torch.float32)
        for r in range(grid_h):
            for c in range(grid_w):
                u = r * grid_w + c
                for k, (dr, dc) in enumerate(offsets):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < grid_h and 0 <= nc < grid_w:
                        nbr_idx[u, k] = nr * grid_w + nc
                        nbr_valid[u, k] = 1.0
                    else:
                        nbr_idx[u, k] = u
                        nbr_valid[u, k] = 0.0
        self.register_buffer("nbr_idx", nbr_idx, persistent=False)
        self.register_buffer("nbr_valid", nbr_valid, persistent=False)

    def forward(
        self,
        feat: torch.Tensor,
        sar_intensity: torch.Tensor,
        edge_map_10m: torch.Tensor,
        elev_m: torch.Tensor,
        hand_m: torch.Tensor,
        slope_deg: torch.Tensor,
        return_graph_stats: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        B, C, Hf, Wf = feat.shape
        device, dtype = feat.device, feat.dtype
        K = self.grid_h * self.grid_w
        N_pix = Hf * Wf

        # Downsample auxiliary maps to feature scale
        sar_s = F.interpolate(sar_intensity, size=(Hf, Wf), mode="area")
        edge_s = F.interpolate(edge_map_10m, size=(Hf, Wf), mode="area")
        elev_s = F.interpolate(elev_m, size=(Hf, Wf), mode="area")
        hand_s = F.interpolate(hand_m, size=(Hf, Wf), mode="area")
        slope_s = F.interpolate(slope_deg, size=(Hf, Wf), mode="area")

        with torch.no_grad():
            soft_assign, hard_node_id, seed_ids_9 = build_edge_adherent_supernodes_gpu(
                sar_intensity=sar_s.float(),
                edge_map_10m=edge_s.float(),
                elev_m=elev_s.float(),
                hand_m=hand_s.float(),
                grid_h=self.grid_h,
                grid_w=self.grid_w,
                n_iters=3,
            )
        soft_assign = soft_assign.to(dtype)

        # Pool pixel features & terrain potentials onto K supernodes
        h_in = self.norm_in(feat)
        h_mid = self.node_in_proj(h_in.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)  # (B, mid, Hf, Wf)
        mid = h_mid.shape[1]

        w_flat = soft_assign.reshape(B, 9 * N_pix)
        sid_flat = seed_ids_9.reshape(B, 9 * N_pix)

        denom = torch.zeros((B, 1, K), device=device, dtype=dtype)
        denom.scatter_add_(2, sid_flat.unsqueeze(1), w_flat.unsqueeze(1))
        denom_safe = denom.clamp(min=1e-4)

        def _pool_map(x_map: torch.Tensor) -> torch.Tensor:
            cx = x_map.shape[1]
            xf = x_map.reshape(B, cx, N_pix).unsqueeze(2).expand(B, cx, 9, N_pix).reshape(B, cx, 9 * N_pix)
            out = torch.zeros((B, cx, K), device=device, dtype=x_map.dtype)
            out.scatter_add_(2, sid_flat.unsqueeze(1).expand(B, cx, 9 * N_pix), xf * w_flat.to(x_map.dtype).unsqueeze(1))
            return (out / denom_safe.to(x_map.dtype)).transpose(1, 2)  # (B, K, cx)

        node_h = _pool_map(h_mid)                  # (B, K, mid)
        node_z = _pool_map(elev_s.float())[..., 0] # (B, K) in FP32 for exact DAG strict inequality!
        node_hand = _pool_map(hand_s.float())[..., 0]
        node_slope = _pool_map(slope_s.float())[..., 0]

        # Build strictly acyclic DAG edges (nbr u -> self v iff z_u > z_v + 1e-4)
        nbr_idx = self.nbr_idx  # (K, 8)
        nbr_valid = self.nbr_valid.unsqueeze(0).expand(B, K, 8)  # (B, K, 8)

        z_v = node_z.unsqueeze(2)                 # (B, K, 1)
        z_u = node_z[:, nbr_idx]                  # (B, K, 8)
        h_v = node_hand.unsqueeze(2)
        h_u = node_hand[:, nbr_idx]
        s_v = node_slope.unsqueeze(2)
        s_u = node_slope[:, nbr_idx]

        # Strictly monotonic downhill mask (u -> v where z_u > z_v): MATHEMATICALLY 0.00% CYCLES!
        dag_mask = (z_u > (z_v + 1e-4)) & (nbr_valid > 0.5)

        # Non-learned coastal (z < 5m) and flat (slope < 0.2 deg) stability damping
        z_min = torch.minimum(z_u, z_v)
        s_max = torch.maximum(s_u, s_v)
        m_stab = torch.sigmoid((z_min - 5.0) / 1.5) * torch.sigmoid((s_max - 0.20) / 0.08)

        dz_down = torch.log1p(F.relu(z_u - z_v)).clamp(0.0, 4.0)
        hand_sim = torch.exp(-((h_v - h_u).abs()) / 4.0)
        ef = torch.stack([dz_down, hand_sim, m_stab, dag_mask.float()], dim=-1).to(dtype)  # (B, K, 8, 4)

        raw_g = self.edge_gate(ef)  # (B, K, 8, 2)
        # Strictly zero out non-DAG edges in downstream branch; damp by m_stab on coastal/flat zones
        w_dag = torch.sigmoid(raw_g[..., 0] + 1.0 * dz_down.to(dtype)) * dag_mask.to(dtype) * m_stab.to(dtype)
        w_dag = w_dag / (w_dag.sum(dim=-1, keepdim=True) + 1.0)  # damped normalization (allows 0 inflow at peaks/flats)

        w_iso = torch.sigmoid(raw_g[..., 1] + 1.2 * hand_sim.to(dtype)) * nbr_valid.to(dtype)
        w_iso = w_iso / (w_iso.sum(dim=-1, keepdim=True) + 1.0)

        h_cur = node_h
        for layer in self.hop_layers:
            h_nbr = h_cur[:, nbr_idx, :]  # (B, K, 8, mid)
            msg_dag = (h_nbr * w_dag.unsqueeze(-1)).sum(dim=2)
            msg_iso = (h_nbr * w_iso.unsqueeze(-1)).sum(dim=2)
            h_cur = h_cur + layer(torch.cat([h_cur, msg_dag, msg_iso], dim=-1))

        # Unpool back to pixel grid using soft_assign (B, 9, Hf, Wf)
        h_cur_t = h_cur.transpose(1, 2)  # (B, mid, K)
        idx_exp = sid_flat.unsqueeze(1).expand(B, mid, 9 * N_pix)
        gathered = torch.gather(h_cur_t, dim=2, index=idx_exp).reshape(B, mid, 9, Hf, Wf)
        h_unpooled = (gathered * soft_assign.unsqueeze(1)).sum(dim=2)  # (B, mid, Hf, Wf)

        out = feat + self.gamma * self.out_proj(h_unpooled)

        stats: Dict[str, Any] = {}
        if return_graph_stats:
            stats["hard_node_id"] = hard_node_id.detach().cpu().numpy()
            stats["dag_mask"] = dag_mask.detach().cpu().numpy()
            stats["nbr_idx"] = nbr_idx.detach().cpu().numpy()
            stats["m_stab_mean"] = float(m_stab.mean().item())
            stats["node_z"] = node_z.detach().cpu().numpy()
        return out, stats


def verify_zero_cycles_kahn(dag_mask_k8: np.ndarray, nbr_idx_k8: np.ndarray) -> Tuple[float, int, int]:
    """Exact Kahn's topological sort check on directed supernode graph.

    dag_mask_k8[v, j] == True means directed edge (u -> v) where u = nbr_idx_k8[v, j].
    Returns (cycle_node_rate, n_edges, n_nodes_in_cycles).
    """
    K = dag_mask_k8.shape[0]
    adj: List[List[int]] = [[] for _ in range(K)]
    in_deg = [0] * K
    n_edges = 0
    for v in range(K):
        for j in range(8):
            if dag_mask_k8[v, j]:
                u = int(nbr_idx_k8[v, j])
                adj[u].append(v)
                in_deg[v] += 1
                n_edges += 1
    q = deque([u for u in range(K) if in_deg[u] == 0])
    visited = 0
    while q:
        u = q.popleft()
        visited += 1
        for v in adj[u]:
            in_deg[v] -= 1
            if in_deg[v] == 0:
                q.append(v)
    n_cyc = K - visited
    return float(n_cyc) / float(K), n_edges, n_cyc


# ---------------------------------------------------------------------------
# 2. Lightweight 2D-rFFT Cross-Level Boundary Block (LayerNorm2d-Only)
# ---------------------------------------------------------------------------

class CrossLevelFFTBoundaryBlock(nn.Module):
    """Lightweight 2D-rFFT Cross-Level Frequency Correlation Block (inspired by CFB-Net 2026).

    Separates low-frequency floodplain interior coherence (from deep semantic feature F_k)
    from high-frequency 10 m shoreline & speckle-filtered boundary cues (via cross-level
    frequency correlation F^{-1}(W_high(r) * F(F_q)^* * F(F_k))).

    Guarantees:
      - Resolution-invariant radial spectral MLP (works on 512, 1024, 2560 grids seamlessly)
      - Strictly LayerNorm2d (ZERO BatchNorm2d)
      - FP32 cuFFT inside BF16 AMP context for numerical stability
      - Zero-initialized residual projection for stable training start
    """

    def __init__(self, channels: int, freq_hidden: int = 32):
        super().__init__()
        self.channels = int(channels)
        self.norm_q = LayerNorm2d(channels)
        self.norm_k = LayerNorm2d(channels)
        self.q_proj = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.k_proj = nn.Conv2d(channels, channels, kernel_size=1, bias=False)

        # Resolution-invariant radial frequency gate: r in [0, 1] -> [g_low (C), g_high (C)]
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
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
        )
        nn.init.zeros_(self.fuse[-1].weight)
        self.beta = nn.Parameter(torch.tensor(0.50))

    @staticmethod
    def _radial_freq_grid(H: int, W: int, device: torch.device) -> torch.Tensor:
        fy = torch.fft.fftfreq(H, device=device, dtype=torch.float32)  # [-0.5, 0.5)
        fx = torch.fft.rfftfreq(W, device=device, dtype=torch.float32)  # [0, 0.5]
        gy, gx = torch.meshgrid(fy, fx, indexing="ij")
        r = torch.sqrt(gy * gy + gx * gx) / math.sqrt(0.5)  # normalized to [0, 1]
        return r.view(1, 1, H, W // 2 + 1)

    def forward(self, f_q: torch.Tensor, f_k: torch.Tensor) -> torch.Tensor:
        """Cross-level frequency correlation between high-res f_q and deep f_k."""
        B, C, H, W = f_q.shape
        if f_k.shape[-2:] != (H, W):
            f_k = F.interpolate(f_k, size=(H, W), mode="bilinear", align_corners=False)

        q = self.q_proj(self.norm_q(f_q)).float()
        k = self.k_proj(self.norm_k(f_k)).float()

        with torch.amp.autocast("cuda", enabled=False):
            Q_f = torch.fft.rfft2(q, norm="ortho")
            K_f = torch.fft.rfft2(k, norm="ortho")

            r_grid = self._radial_freq_grid(H, W, f_q.device)
            gates = self.radial_mlp(r_grid).float()  # (1, 2C, H, W//2+1)
            g_low, g_high = gates.chunk(2, dim=1)

            # High-frequency phase-stabilized cross-level correlation: F(F_q)^* * F(F_k)
            cross = torch.conj(Q_f) * K_f
            denom = (Q_f.abs() * K_f.abs()).clamp(min=1e-4)
            cross_norm = cross / (denom.sqrt() + 1.0)
            y_high = torch.fft.irfft2(g_high * cross_norm, s=(H, W), norm="ortho")

            # Low-frequency floodplain interior coherence
            y_low = torch.fft.irfft2(g_low * K_f, s=(H, W), norm="ortho")

        y_cat = torch.cat([y_low.to(f_q.dtype), y_high.to(f_q.dtype)], dim=1)
        return f_q + self.beta * self.fuse(y_cat)


# ---------------------------------------------------------------------------
# 3. Complete Lean V5 Prototype Model (for Parameter, Parity & Latency Audit)
# ---------------------------------------------------------------------------

class LeanFPNV5(nn.Module):
    def __init__(self, in_channels: Sequence[int], dec_dim: int = 96):
        super().__init__()
        self.lats = nn.ModuleList([
            nn.Sequential(nn.Conv2d(c, dec_dim, 1, bias=False), LayerNorm2d(dec_dim), nn.SiLU(inplace=True))
            for c in in_channels
        ])
        self.smooth = nn.Sequential(
            nn.Conv2d(dec_dim * 2, dec_dim, 3, padding=1, bias=False),
            LayerNorm2d(dec_dim),
            nn.SiLU(inplace=True),
        )

    def forward(self, feats: Sequence[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        p4 = self.lats[3](feats[3])
        p3 = self.lats[2](feats[2]) + F.interpolate(p4, size=feats[2].shape[-2:], mode="bilinear", align_corners=False)
        p2 = self.lats[1](feats[1]) + F.interpolate(p3, size=feats[1].shape[-2:], mode="bilinear", align_corners=False)
        p1 = self.lats[0](feats[0]) + F.interpolate(p2, size=feats[0].shape[-2:], mode="bilinear", align_corners=False)
        deep_up = F.interpolate(p3, size=p1.shape[-2:], mode="bilinear", align_corners=False)
        fused = self.smooth(torch.cat([p1, deep_up], dim=1))
        return fused, p2


class RecessionAwareAsyncGateV5(nn.Module):
    """Bit-exact v_opt=0 Recession-Aware Async Optical Fusion Gate (LayerNorm2d-only)."""

    def __init__(self, dec_dim: int = 96):
        super().__init__()
        self.async_mlp = nn.Sequential(
            nn.Conv2d(dec_dim * 2 + 5, 32, kernel_size=3, padding=1, bias=False),
            LayerNorm2d(32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 1, kernel_size=1),
        )
        self.opt_head = nn.Sequential(
            nn.Conv2d(dec_dim, 32, kernel_size=3, padding=1, bias=False),
            LayerNorm2d(32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 1, kernel_size=1),
        )

    def forward(
        self,
        sar_embed: torch.Tensor,
        sar_logits: torch.Tensor,
        opt_embed: torch.Tensor,
        clear_vis: torch.Tensor,
        abs_dt_days: torch.Tensor,
        slope_n: torch.Tensor,
        hand_n: torch.Tensor,
        z_vv: torch.Tensor,
        out_hw: Tuple[int, int],
    ) -> torch.Tensor:
        Hf, Wf = sar_embed.shape[-2:]
        vis_f = F.interpolate(clear_vis, size=(Hf, Wf), mode="area").clamp(0.0, 1.0)
        opt_logits_f = self.opt_head(opt_embed)
        p_s2 = torch.sigmoid(opt_logits_f)

        dt_map = (abs_dt_days.view(-1, 1, 1, 1).to(sar_embed.dtype) / 5.0).clamp(0.0, 2.0).expand(-1, 1, Hf, Wf)
        sl_f = F.interpolate(slope_n, size=(Hf, Wf), mode="area")
        hd_f = F.interpolate(hand_n, size=(Hf, Wf), mode="area")
        zv_f = F.interpolate(z_vv, size=(Hf, Wf), mode="area")

        gate_in = torch.cat([sar_embed, opt_embed * vis_f, dt_map, sl_f, hd_f, zv_f, p_s2 * vis_f], dim=1)
        raw_g = torch.sigmoid(self.async_mlp(gate_in))
        # Exact zero wherever clear_vis == 0 (bit-exact SAR fallback!)
        g_async = F.interpolate(vis_f * raw_g, size=out_hw, mode="bilinear", align_corners=False) * clear_vis
        opt_logits = F.interpolate(opt_logits_f, size=out_hw, mode="bilinear", align_corners=False)
        return (1.0 - g_async) * sar_logits + g_async * opt_logits


class HydroFloodNetV5Proto(nn.Module):
    """Lean V5 Prototype: 10-ch Parsimonious SAR+Harmonic+Terrain ConvNeXt-Nano +
    Edge-Adherent DAG Supernodes + 2D-rFFT Cross-Level Boundary Decoder + Async S2 Gate.

    Strictly ZERO BatchNorm2d layers. Total parameters ~20M (nearly half of V4's 38.15M).
    """

    def __init__(self, sar_in_ch: int = 10, opt_in_ch: int = 16, dec_dim: int = 96, pretrained: bool = False):
        super().__init__()
        self.sar_backbone = timm.create_model(
            "convnext_nano.in12k_ft_in1k",
            pretrained=pretrained,
            features_only=True,
            in_chans=3,
        )
        _adapt_timm_stem_in_chans(self.sar_backbone, sar_in_ch)
        sar_chans = list(self.sar_backbone.feature_info.channels())  # [80, 160, 320, 640]

        self.opt_backbone = timm.create_model(
            "convnext_atto.d2_in1k",
            pretrained=pretrained,
            features_only=True,
            in_chans=3,
        )
        _adapt_timm_stem_in_chans(self.opt_backbone, opt_in_ch)
        opt_chans = list(self.opt_backbone.feature_info.channels())  # [40, 80, 160, 320]

        self.sar_fpn = LeanFPNV5(sar_chans, dec_dim=dec_dim)
        self.opt_fpn = LeanFPNV5(opt_chans, dec_dim=dec_dim)

        self.hydro_dag = EdgeAdherentHydroDAGBlock(channels=dec_dim, grid_h=16, grid_w=16, n_hops=2)
        self.fft_boundary = CrossLevelFFTBoundaryBlock(channels=dec_dim, freq_hidden=32)

        self.sar_head = nn.Sequential(
            nn.Conv2d(dec_dim, 48, kernel_size=3, padding=1, bias=False),
            LayerNorm2d(48),
            nn.SiLU(inplace=True),
            nn.Conv2d(48, 1, kernel_size=1),
        )
        self.async_gate = RecessionAwareAsyncGateV5(dec_dim=dec_dim)

    def forward(
        self,
        sar_10ch: torch.Tensor,
        s1_raw_vv_vh: torch.Tensor,
        elev_m: torch.Tensor,
        hand_m: torch.Tensor,
        slope_deg: torch.Tensor,
        opt_16ch: Optional[torch.Tensor] = None,
        clear_vis: Optional[torch.Tensor] = None,
        abs_dt_days: Optional[torch.Tensor] = None,
        return_graph_stats: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        B, _, H, W = sar_10ch.shape
        sar_feats = list(self.sar_backbone(sar_10ch))
        f_q, f_k = self.sar_fpn(sar_feats)

        # 10 m edge map for Edge-Adherent DAG (bit-exact SAR-only when clear_vis == 0!)
        mndwi = opt_16ch[:, 13:14] if (opt_16ch is not None and clear_vis is not None) else None
        edge_10m = compute_10m_sobel_edge_map(s1_raw_vv_vh, s2_mndwi=mndwi, clear_vis=clear_vis)

        f_dag, dag_stats = self.hydro_dag(
            feat=f_q,
            sar_intensity=s1_raw_vv_vh,
            edge_map_10m=edge_10m,
            elev_m=elev_m,
            hand_m=hand_m,
            slope_deg=slope_deg,
            return_graph_stats=return_graph_stats,
        )
        f_fft = self.fft_boundary(f_dag, f_k)
        sar_logits = F.interpolate(self.sar_head(f_fft), size=(H, W), mode="bilinear", align_corners=False)

        if opt_16ch is None or clear_vis is None:
            return sar_logits, dag_stats

        # Short-circuit exact identity if every clear_vis pixel is 0
        if float(clear_vis.max().item()) == 0.0:
            return sar_logits, dag_stats

        opt_feats = list(self.opt_backbone(opt_16ch))
        opt_embed, _ = self.opt_fpn(opt_feats)
        if abs_dt_days is None:
            abs_dt_days = torch.zeros((B,), device=sar_10ch.device, dtype=sar_10ch.dtype)

        fused_logits = self.async_gate(
            sar_embed=f_fft,
            sar_logits=sar_logits,
            opt_embed=opt_embed,
            clear_vis=clear_vis,
            abs_dt_days=abs_dt_days,
            slope_n=sar_10ch[:, 8:9],
            hand_n=sar_10ch[:, 7:8],
            z_vv=sar_10ch[:, 2:3],
            out_hw=(H, W),
        )
        return fused_logits, dag_stats


# ---------------------------------------------------------------------------
# 4. Boundary Adherence Metrics (Edge-Adherent vs. Pure DEM/HAND Binning)
# ---------------------------------------------------------------------------

def compute_boundary_metrics(
    node_id_128: np.ndarray,
    gt_label_512: np.ndarray,
    tol_px_10m: int = 2,
) -> Dict[str, float]:
    """Compute supernode Boundary Recall (BR @ +/-20m) & Under-Segmentation Error (USE)
    against 10 m ground-truth water boundaries."""
    # Upsample supernode ID map nearest-neighbor to 512x512
    node_512 = np.repeat(np.repeat(node_id_128, 4, axis=0), 4, axis=1)
    valid = gt_label_512 >= 0
    water = (gt_label_512 == 1)

    # GT water boundary at 10 m
    gt_b = (water ^ binary_erosion(water)) & valid
    n_gt_b = int(gt_b.sum())

    # Supernode boundary at 10 m (pixel differs from right or bottom neighbor)
    sn_b = np.zeros_like(water, dtype=bool)
    sn_b[:-1, :] |= (node_512[:-1, :] != node_512[1:, :])
    sn_b[:, :-1] |= (node_512[:, :-1] != node_512[:, 1:])

    if n_gt_b > 0:
        sn_dil = binary_dilation(sn_b, iterations=tol_px_10m)
        br = float((gt_b & sn_dil).sum()) / float(n_gt_b)
    else:
        br = float("nan")

    # Achievable Segmentation Accuracy (ASA) / Under-Segmentation Error (USE = 1 - ASA)
    # Assign each supernode its majority GT label among valid pixels
    n_valid = int(valid.sum())
    if n_valid > 0:
        ids = node_512[valid]
        ys = water[valid].astype(np.int32)
        max_id = int(ids.max()) + 1
        cnt_all = np.bincount(ids, minlength=max_id)
        cnt_pos = np.bincount(ids, weights=ys, minlength=max_id)
        maj_correct = np.maximum(cnt_pos, cnt_all - cnt_pos).sum()
        asa = float(maj_correct) / float(n_valid)
        use = 1.0 - asa
    else:
        asa, use = float("nan"), float("nan")

    return {"boundary_recall_20m": br, "asa": asa, "underseg_error": use, "n_gt_boundary_px": n_gt_b}


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running V5-1 Edge-Adherent DAG + 2D-rFFT Prototype on {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})", flush=True)

    # Instantiate lean V5 model
    model = HydroFloodNetV5Proto(sar_in_ch=10, opt_in_ch=16, dec_dim=96, pretrained=False).to(device)
    model.eval()

    # 1. Architectural assertions: ZERO BatchNorm2d, parameter count breakdown
    bn_layers = [n for n, m in model.named_modules() if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d))]
    assert len(bn_layers) == 0, f"Found forbidden BatchNorm layers: {bn_layers}"

    def _count_params(m: nn.Module) -> int:
        return sum(p.numel() for p in m.parameters())

    param_breakdown = {
        "sar_backbone_convnext_nano": _count_params(model.sar_backbone),
        "opt_backbone_convnext_atto": _count_params(model.opt_backbone),
        "sar_fpn": _count_params(model.sar_fpn),
        "opt_fpn": _count_params(model.opt_fpn),
        "edge_adherent_hydro_dag": _count_params(model.hydro_dag),
        "cross_level_fft_boundary": _count_params(model.fft_boundary),
        "sar_head": _count_params(model.sar_head),
        "recession_async_gate": _count_params(model.async_gate),
        "total_v5_params": _count_params(model),
        "v4_published_params": 38147614,
        "param_reduction_pct": round(100.0 * (1.0 - _count_params(model) / 38147614.0), 2),
        "batchnorm_count": len(bn_layers),
    }
    print("Parameter breakdown:", json.dumps(param_breakdown, indent=2), flush=True)

    # 2. Verify Single-Zero DAG Identity + Non-Zero First-Step Gradient
    x_dummy = torch.randn(2, 96, 128, 128, device=device)
    s1_dummy = torch.randn(2, 2, 512, 512, device=device) * 4.0 - 12.0
    e_dummy = compute_10m_sobel_edge_map(s1_dummy)
    z_dummy = torch.rand(2, 1, 512, 512, device=device) * 40.0 + 10.0
    h_dummy = torch.rand(2, 1, 512, 512, device=device) * 15.0
    sl_dummy = torch.rand(2, 1, 512, 512, device=device) * 3.0 + 0.5

    dag_out, _ = model.hydro_dag(x_dummy, s1_dummy, e_dummy, z_dummy, h_dummy, sl_dummy)
    single_zero_max_diff = float((dag_out - x_dummy).abs().max().item())
    assert single_zero_max_diff == 0.0, f"Single-zero DAG identity violated: {single_zero_max_diff}"

    # Verify non-zero step-1 gradient on W_out
    model.zero_grad()
    loss_step1 = (dag_out ** 2).mean()
    loss_step1.backward()
    w_out_grad_norm = float(model.hydro_dag.out_proj.weight.grad.norm().item())
    assert w_out_grad_norm > 0.0, "Double-zero saddle trap detected: W_out grad is 0!"
    model.zero_grad()

    # 3. Verify Bit-Exact v_opt = 0 SAR Fallback (with REAL vs RANDOM S2!)
    sar10_dummy = torch.randn(2, 10, 512, 512, device=device)
    opt_real = torch.randn(2, 16, 512, 512, device=device)
    opt_zero = torch.zeros_like(opt_real)
    vis_zero = torch.zeros(2, 1, 512, 512, device=device)
    with torch.no_grad():
        l_sar, _ = model(sar10_dummy, s1_dummy, z_dummy, h_dummy, sl_dummy, opt_16ch=None, clear_vis=None)
        l_v0_real, _ = model(sar10_dummy, s1_dummy, z_dummy, h_dummy, sl_dummy, opt_16ch=opt_real, clear_vis=vis_zero)
        l_v0_zero, _ = model(sar10_dummy, s1_dummy, z_dummy, h_dummy, sl_dummy, opt_16ch=opt_zero, clear_vis=vis_zero)
    fallback_diff_real = float((l_sar - l_v0_real).abs().max().item())
    fallback_diff_zero = float((l_sar - l_v0_zero).abs().max().item())
    assert fallback_diff_real == 0.0 and fallback_diff_zero == 0.0, f"v_opt=0 fallback drift: {fallback_diff_real}, {fallback_diff_zero}"
    print(f"Identity & Parity PASS: single_zero_diff={single_zero_max_diff:.1e}, W_out_grad={w_out_grad_norm:.4f}, v_opt=0_diff={fallback_diff_real:.1e}", flush=True)

    # 4. Run 10-Chip Verification: 0.00% Cycles + Edge-Adherent vs. Pure DEM Binning
    chip_rows: List[Dict[str, Any]] = []
    for cid, regime in REPRESENTATIVE_10_CHIPS:
        with np.load(PROC_V2_DIR / f"{cid}.npz") as z:
            s1 = torch.from_numpy(z["s1"].astype(np.float32)).unsqueeze(0).to(device)
            cov = z["covariates_v2"].astype(np.float32)
            elev = torch.from_numpy(cov[COV_V2_IDX["elevation_m"]]).view(1, 1, 512, 512).to(device)
            hand = torch.from_numpy(cov[COV_V2_IDX["hand_m"]]).view(1, 1, 512, 512).to(device)
            slope = torch.from_numpy(cov[COV_V2_IDX["slope_deg"]]).view(1, 1, 512, 512).to(device)
            y_gt = z["label"].astype(np.int8)

        edge_10m = compute_10m_sobel_edge_map(s1)
        f_dummy = torch.randn(1, 96, 128, 128, device=device)
        with torch.no_grad():
            _, gstats = model.hydro_dag(f_dummy, s1, edge_10m, elev, hand, slope, return_graph_stats=True)

            # Pure DEM/HAND binning baseline (w_sar=0, w_edge=0)
            sar_s = F.interpolate(s1, size=(128, 128), mode="area")
            edge_s = F.interpolate(edge_10m, size=(128, 128), mode="area")
            elev_s = F.interpolate(elev, size=(128, 128), mode="area")
            hand_s = F.interpolate(hand, size=(128, 128), mode="area")
            _, hard_dem_only, _ = build_edge_adherent_supernodes_gpu(
                sar_s, edge_s, elev_s, hand_s,
                grid_h=16, grid_w=16, n_iters=3,
                w_sar=0.0, w_edge=0.0, w_hand=1.2, w_elev=0.8,
            )

        cyc_rate, n_edges, n_cyc = verify_zero_cycles_kahn(gstats["dag_mask"][0], gstats["nbr_idx"])
        m_edge = compute_boundary_metrics(gstats["hard_node_id"][0], y_gt, tol_px_10m=2)
        m_dem = compute_boundary_metrics(hard_dem_only[0].cpu().numpy(), y_gt, tol_px_10m=2)

        row = {
            "chip_id": cid,
            "regime": regime,
            "elev_mean_m": float(elev.mean().item()),
            "slope_mean_deg": float(slope.mean().item()),
            "n_supernodes": 256,
            "n_dag_edges": n_edges,
            "dag_cycle_rate": cyc_rate,
            "dag_cycle_nodes": n_cyc,
            "m_stab_mean": gstats["m_stab_mean"],
            "edge_adherent_BR_20m": m_edge["boundary_recall_20m"],
            "pure_dem_BR_20m": m_dem["boundary_recall_20m"],
            "delta_BR_20m": m_edge["boundary_recall_20m"] - m_dem["boundary_recall_20m"],
            "edge_adherent_USE": m_edge["underseg_error"],
            "pure_dem_USE": m_dem["underseg_error"],
            "delta_USE": m_edge["underseg_error"] - m_dem["underseg_error"],
            "edge_adherent_ASA": m_edge["asa"],
            "pure_dem_ASA": m_dem["asa"],
        }
        chip_rows.append(row)
        print(
            f"  [CHIP] {cid:18s} ({regime:16s}) | cyc={cyc_rate:.2%} | m_stab={gstats['m_stab_mean']:.3f} | "
            f"BR@20m: {m_dem['boundary_recall_20m']:.3f} -> {m_edge['boundary_recall_20m']:.3f} ({row['delta_BR_20m']:+.3f}) | "
            f"USE: {m_dem['underseg_error']:.4f} -> {m_edge['underseg_error']:.4f}",
            flush=True,
        )

    df_chips = pd.DataFrame(chip_rows)
    df_chips.to_csv(OUT_CHIP_CSV, index=False)

    # 5. BF16 AMP Forward & Forward+Backward Latency Benchmark on RTX 5060 Ti (B=1 & B=4)
    def _bench(batch_size: int, mode: str, backward: bool, n_warmup: int = 5, n_iters: int = 20) -> Dict[str, float]:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        sar10 = torch.randn(batch_size, 10, 512, 512, device=device)
        s1_raw = torch.randn(batch_size, 2, 512, 512, device=device) * 4.0 - 12.0
        elev = torch.rand(batch_size, 1, 512, 512, device=device) * 40.0 + 10.0
        hand = torch.rand(batch_size, 1, 512, 512, device=device) * 15.0
        slope = torch.rand(batch_size, 1, 512, 512, device=device) * 3.0 + 0.5
        opt16 = torch.randn(batch_size, 16, 512, 512, device=device) if mode == "multimodal" else None
        vis = torch.ones(batch_size, 1, 512, 512, device=device) if mode == "multimodal" else None
        dt_d = torch.ones(batch_size, device=device) if mode == "multimodal" else None

        if backward:
            model.train()
        else:
            model.eval()

        def _step():
            if backward:
                model.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out, _ = model(sar10, s1_raw, elev, hand, slope, opt_16ch=opt16, clear_vis=vis, abs_dt_days=dt_d)
                    loss = out.float().mean()
                loss.backward()
            else:
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out, _ = model(sar10, s1_raw, elev, hand, slope, opt_16ch=opt16, clear_vis=vis, abs_dt_days=dt_d)

        for _ in range(n_warmup):
            _step()
        torch.cuda.synchronize()

        times_ms = []
        for _ in range(n_iters):
            t0 = time.perf_counter()
            _step()
            torch.cuda.synchronize()
            times_ms.append((time.perf_counter() - t0) * 1000.0)

        p50 = float(np.median(times_ms))
        return {
            "batch_size": batch_size,
            "mode": mode,
            "backward": backward,
            "batch_p50_ms": round(p50, 2),
            "per_chip_p50_ms": round(p50 / batch_size, 2),
            "peak_vram_mb": round(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2), 1),
        }

    benchmarks = [
        _bench(1, "s1_only", False),
        _bench(4, "s1_only", False),
        _bench(4, "s1_only", True),
        _bench(1, "multimodal", False),
        _bench(4, "multimodal", False),
        _bench(4, "multimodal", True),
    ]

    # Also micro-benchmark JUST the DAG block and JUST the FFT block at B=4 BF16
    torch.cuda.synchronize()
    f_q_b = torch.randn(4, 96, 128, 128, device=device)
    f_k_b = torch.randn(4, 96, 64, 64, device=device)
    s1_b = torch.randn(4, 2, 512, 512, device=device) * 4.0 - 12.0
    e_b = compute_10m_sobel_edge_map(s1_b)
    z_b = torch.rand(4, 1, 512, 512, device=device) * 40.0 + 10.0
    h_b = torch.rand(4, 1, 512, 512, device=device) * 15.0
    sl_b = torch.rand(4, 1, 512, 512, device=device) * 3.0 + 0.5
    model.eval()
    for _ in range(5):
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            model.hydro_dag(f_q_b, s1_b, e_b, z_b, h_b, sl_b)
            model.fft_boundary(f_q_b, f_k_b)
    torch.cuda.synchronize()
    t_dag, t_fft = [], []
    for _ in range(30):
        t0 = time.perf_counter()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            model.hydro_dag(f_q_b, s1_b, e_b, z_b, h_b, sl_b)
        torch.cuda.synchronize()
        t_dag.append((time.perf_counter() - t0) * 1000.0)
        t0 = time.perf_counter()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            model.fft_boundary(f_q_b, f_k_b)
        torch.cuda.synchronize()
        t_fft.append((time.perf_counter() - t0) * 1000.0)

    summary = {
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "param_breakdown": param_breakdown,
        "assertions": {
            "batchnorm_count": 0,
            "single_zero_dag_identity_max_diff": single_zero_max_diff,
            "single_zero_step1_grad_norm": round(w_out_grad_norm, 6),
            "v_opt_zero_fallback_max_diff_real_s2": fallback_diff_real,
            "v_opt_zero_fallback_max_diff_zero_s2": fallback_diff_zero,
            "all_10_chips_dag_cycle_rate_max": float(df_chips["dag_cycle_rate"].max()),
        },
        "ten_chip_aggregates": {
            "mean_edge_adherent_BR_20m": round(float(df_chips["edge_adherent_BR_20m"].mean()), 4),
            "mean_pure_dem_BR_20m": round(float(df_chips["pure_dem_BR_20m"].mean()), 4),
            "mean_delta_BR_20m": round(float(df_chips["delta_BR_20m"].mean()), 4),
            "mean_edge_adherent_USE": round(float(df_chips["edge_adherent_USE"].mean()), 4),
            "mean_pure_dem_USE": round(float(df_chips["pure_dem_USE"].mean()), 4),
            "mean_delta_USE": round(float(df_chips["delta_USE"].mean()), 4),
            "coastal_lt5m_m_stab_mean": round(float(df_chips[df_chips["regime"] == "coastal_lt5m"]["m_stab_mean"].mean()), 4),
            "flat_lt02deg_m_stab_mean": round(float(df_chips[df_chips["regime"] == "flat_lt02deg"]["m_stab_mean"].mean()), 4),
            "narrow_channel_m_stab_mean": round(float(df_chips[df_chips["regime"] == "narrow_channel"]["m_stab_mean"].mean()), 4),
        },
        "microbenchmarks_b4_bf16_ms_per_chip": {
            "edge_adherent_dag_ms_per_chip": round(float(np.median(t_dag)) / 4.0, 2),
            "cross_level_fft_ms_per_chip": round(float(np.median(t_fft)) / 4.0, 2),
        },
        "full_model_bf16_benchmarks": benchmarks,
    }
    OUT_BENCH_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== V5-1 Prototype Benchmark Summary ===")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
