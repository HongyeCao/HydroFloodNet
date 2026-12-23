"""Stage V2-2 Multimodal + Physical Covariates PyTorch Dataset (`data/processed_v2/`).

Features:
  - Reads 15-channel native 10 m - 90 m `covariates_v2` + 4-scalar `hydro_scalars`.
  - Exact D8 flow-direction remapping under geometric augmentations (flips / 90-deg rotations).
  - Structured Modality Dropout for zero-negative-transfer privileged distillation:
      * 50% full-S2 dropout (`s2_obs = 0`, `s2_obs_cloud_prob = 1`, `s2_obs_valid_mask = 0`)
      * 30% realistic spatial cloud-mask occlusion (multi-scale smooth cloud blobs covering 20%-75%)
      * 20% clean original S2
    Always preserves un-dropped `s2_teacher`, `s2_teacher_cloud_prob`, and `s2_teacher_valid_mask`
    so the privileged optical teacher can supervise the SAR+Terrain student on every batch.
"""

from __future__ import annotations

import os
import random
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from scripts.models.hydro_graph import transform_d8_flow_dir

DEFAULT_PROCESSED_V2_DIR = Path("/mnt/e/rse_hydro_flood_mapping/data/processed_v2")
DEFAULT_FASTCACHE_V2_DIR = Path(os.environ.get("FAST_CACHE_DIR", "/tmp/rse_flood_fastcache")) / "processed_v2_pt"

COV_V2_NAMES: List[str] = [
    "s1_pre_vv",
    "s1_pre_vh",
    "delta_vv",
    "delta_vh",
    "s1_angle",
    "ndvi_pre",
    "wc_bare_sparse",
    "wc_perm_water",
    "wc_tree",
    "wc_cropland",
    "wc_builtup",
    "elevation_m",
    "slope_deg",
    "upa_km2",
    "hand_m",
]
COV_V2_IDX: Dict[str, int] = {name: i for i, name in enumerate(COV_V2_NAMES)}

HYDRO_SCALAR_NAMES: List[str] = [
    "precip_7d_mm",
    "sm_pct_scalar",
    "sm_raw_scalar",
    "sm_anom_z",
]
HYDRO_SCALAR_IDX: Dict[str, int] = {name: i for i, name in enumerate(HYDRO_SCALAR_NAMES)}


def mirror_v2_to_fastcache(
    processed_dir: Path = DEFAULT_PROCESSED_V2_DIR,
    fastcache_dir: Path = DEFAULT_FASTCACHE_V2_DIR,
    chip_ids: Optional[Sequence[str]] = None,
) -> int:
    """Unpack compressed `.npz` tensors into fast uncompressed `.pt` files in `/tmp` NVMe."""
    fastcache_dir.mkdir(parents=True, exist_ok=True)
    if chip_ids is None:
        src_files = sorted(processed_dir.glob("*.npz"))
    else:
        src_files = [processed_dir / f"{cid}.npz" for cid in chip_ids]

    copied = 0
    for src in src_files:
        if not src.exists():
            continue
        cid = src.stem
        dst = fastcache_dir / f"{cid}.pt"
        if dst.exists() and dst.stat().st_size > 0:
            continue
        with np.load(src) as z:
            payload = {
                "s1": torch.from_numpy(z["s1"].astype(np.float32)),
                "s2": torch.from_numpy(z["s2"].astype(np.float32)),
                "covariates_v2": torch.from_numpy(z["covariates_v2"].astype(np.float32)),
                "hydro_scalars": torch.from_numpy(z["hydro_scalars"].astype(np.float32)),
                "flow_dir": torch.from_numpy(z["flow_dir"].astype(np.uint8)),
                "label": torch.from_numpy(z["label"].astype(np.int8)),
                "jrc_perm_water": torch.from_numpy(z["jrc_perm_water"].astype(np.uint8)),
                "worldcover": torch.from_numpy(z["worldcover"].astype(np.uint8)),
                "s1_valid_mask": torch.from_numpy(z["s1_valid_mask"].astype(np.uint8)),
                "s2_valid_mask": torch.from_numpy(z["s2_valid_mask"].astype(np.uint8)),
                "s2_cloud_prob": torch.from_numpy(z["s2_cloud_prob"].astype(np.float32)),
            }
        tmp = fastcache_dir / f".{cid}.pt.tmp"
        torch.save(payload, tmp)
        os.replace(tmp, dst)
        copied += 1
    return copied


def generate_realistic_cloud_mask(
    height: int,
    width: int,
    min_cover: float = 0.20,
    max_cover: float = 0.75,
    rng: Optional[random.Random] = None,
) -> torch.Tensor:
    """Synthesize a spatially coherent multi-scale cloud probability mask in [0, 1].

    Combines low-frequency stratus fields (4x4 / 8x8 upsampled) with medium-frequency
    cumulus structure (16x16 upsampled) and thresholds to achieve target cloud cover
    with soft feathered cloud edges (matching real optical cloud probabilities).
    """
    r = rng if rng is not None else random
    target_cover = r.uniform(min_cover, max_cover)

    seed_val = r.randint(0, 2**31 - 1)
    g = torch.Generator().manual_seed(seed_val)

    def _smooth_noise(grid_sz: int) -> torch.Tensor:
        raw = torch.randn((1, 1, grid_sz, grid_sz), generator=g)
        return F.interpolate(raw, size=(height, width), mode="bicubic", align_corners=False).squeeze(0).squeeze(0)

    field = 0.55 * _smooth_noise(4) + 0.30 * _smooth_noise(8) + 0.15 * _smooth_noise(16)
    flat = field.reshape(-1)
    q_idx = int(max(0, min(flat.numel() - 1, round((1.0 - target_cover) * flat.numel()))))
    thresh = torch.kthvalue(flat, q_idx + 1).values
    sharpness = r.uniform(2.5, 5.5)
    cloud_mask = torch.sigmoid((field - thresh) * sharpness)
    return cloud_mask.clamp(0.0, 1.0).to(torch.float32)


class Sen1Floods11V2Dataset(Dataset):
    """V2 OOD-split aware multimodal + physics dataset with structured modality dropout."""

    def __init__(
        self,
        split: str = "train",
        catalog_path: Path = DEFAULT_PROCESSED_V2_DIR / "chip_catalog_v2.csv",
        processed_dir: Path = DEFAULT_PROCESSED_V2_DIR,
        fastcache_dir: Optional[Path] = DEFAULT_FASTCACHE_V2_DIR,
        events: Optional[Sequence[str]] = None,
        augment: bool = False,
        crop_size: Optional[int] = None,
        full_s2_drop_prob: float = 0.50,
        cloud_occlude_prob: float = 0.30,
        bragg_wind_aug_prob: float = 0.15,
        force_s1_only: bool = False,
        skip_empty_train: bool = True,
        ensure_fastcache: bool = False,
    ):
        super().__init__()
        self.split = str(split)
        self.processed_dir = Path(processed_dir)
        self.fastcache_dir = Path(fastcache_dir) if fastcache_dir is not None else None
        self.augment = bool(augment)
        self.crop_size = int(crop_size) if crop_size is not None else None
        self.full_s2_drop_prob = float(full_s2_drop_prob)
        self.cloud_occlude_prob = float(cloud_occlude_prob)
        self.bragg_wind_aug_prob = float(bragg_wind_aug_prob)
        self.force_s1_only = bool(force_s1_only)

        if self.full_s2_drop_prob + self.cloud_occlude_prob > 1.0 + 1e-6:
            raise ValueError("full_s2_drop_prob + cloud_occlude_prob must be <= 1.0")

        df = pd.read_csv(catalog_path)
        if split != "all":
            df = df[df["split"] == split].copy()
        if events is not None:
            df = df[df["event"].isin(list(events))].copy()
        if skip_empty_train and split == "train" and "valid_px" in df.columns:
            df = df[df["valid_px"] > 0].copy()
        df = df.sort_values("chip_id").reset_index(drop=True)
        if len(df) == 0:
            raise ValueError(f"No chips found for split='{split}', events={events}")

        self.catalog = df
        self.chip_ids: List[str] = df["chip_id"].tolist()
        self.events: List[str] = df["event"].tolist()

        if ensure_fastcache and self.fastcache_dir is not None:
            mirror_v2_to_fastcache(
                processed_dir=self.processed_dir,
                fastcache_dir=self.fastcache_dir,
                chip_ids=self.chip_ids,
            )

    def _resolve_chip_path(self, chip_id: str) -> Path:
        if self.fastcache_dir is not None:
            cached_pt = self.fastcache_dir / f"{chip_id}.pt"
            if cached_pt.exists():
                return cached_pt
            cached_npz = self.fastcache_dir / f"{chip_id}.npz"
            if cached_npz.exists():
                return cached_npz
        return self.processed_dir / f"{chip_id}.npz"

    def __len__(self) -> int:
        return len(self.chip_ids)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        chip_id = self.chip_ids[idx]
        event = self.events[idx]
        chip_path = self._resolve_chip_path(chip_id)

        if chip_path.suffix == ".pt":
            d = torch.load(chip_path, map_location="cpu", weights_only=True)
            s1 = d["s1"].float()
            s2 = d["s2"].float()
            covariates_v2 = d["covariates_v2"].float()
            hydro_scalars = d["hydro_scalars"].float()
            flow_dir = d["flow_dir"].to(torch.uint8)
            label = d["label"].to(torch.int64)
            jrc_perm_water = d["jrc_perm_water"].to(torch.uint8)
            worldcover = d["worldcover"].to(torch.uint8)
            s1_valid_mask = d["s1_valid_mask"].to(torch.uint8)
            s2_valid_mask = d["s2_valid_mask"].to(torch.uint8)
            s2_cloud_prob = d["s2_cloud_prob"].float()
        else:
            with np.load(chip_path) as z:
                s1 = torch.from_numpy(z["s1"].astype(np.float32))
                s2 = torch.from_numpy(z["s2"].astype(np.float32))
                covariates_v2 = torch.from_numpy(z["covariates_v2"].astype(np.float32))
                hydro_scalars = torch.from_numpy(z["hydro_scalars"].astype(np.float32))
                flow_dir = torch.from_numpy(z["flow_dir"].astype(np.uint8))
                label = torch.from_numpy(z["label"].astype(np.int64))
                jrc_perm_water = torch.from_numpy(z["jrc_perm_water"].astype(np.uint8))
                worldcover = torch.from_numpy(z["worldcover"].astype(np.uint8))
                s1_valid_mask = torch.from_numpy(z["s1_valid_mask"].astype(np.uint8))
                s2_valid_mask = torch.from_numpy(z["s2_valid_mask"].astype(np.uint8))
                s2_cloud_prob = torch.from_numpy(z["s2_cloud_prob"].astype(np.float32))

        if self.crop_size is not None:
            H, W = label.shape
            cs = self.crop_size
            if cs < H and cs < W:
                if self.augment:
                    r0 = random.randint(0, H - cs)
                    c0 = random.randint(0, W - cs)
                else:
                    r0 = (H - cs) // 2
                    c0 = (W - cs) // 2
                s1 = s1[:, r0 : r0 + cs, c0 : c0 + cs].contiguous()
                s2 = s2[:, r0 : r0 + cs, c0 : c0 + cs].contiguous()
                covariates_v2 = covariates_v2[:, r0 : r0 + cs, c0 : c0 + cs].contiguous()
                flow_dir = flow_dir[r0 : r0 + cs, c0 : c0 + cs].contiguous()
                label = label[r0 : r0 + cs, c0 : c0 + cs].contiguous()
                jrc_perm_water = jrc_perm_water[r0 : r0 + cs, c0 : c0 + cs].contiguous()
                worldcover = worldcover[r0 : r0 + cs, c0 : c0 + cs].contiguous()
                s1_valid_mask = s1_valid_mask[r0 : r0 + cs, c0 : c0 + cs].contiguous()
                s2_valid_mask = s2_valid_mask[r0 : r0 + cs, c0 : c0 + cs].contiguous()
                s2_cloud_prob = s2_cloud_prob[r0 : r0 + cs, c0 : c0 + cs].contiguous()

        if self.augment:
            hflip = random.random() < 0.5
            vflip = random.random() < 0.5
            rot90_k = random.randint(0, 3)

            def _apply_geom(t: torch.Tensor) -> torch.Tensor:
                if hflip:
                    t = torch.flip(t, dims=(-1,))
                if vflip:
                    t = torch.flip(t, dims=(-2,))
                if rot90_k > 0:
                    t = torch.rot90(t, k=rot90_k, dims=(-2, -1))
                return t.contiguous()

            s1 = _apply_geom(s1)
            s2 = _apply_geom(s2)
            covariates_v2 = _apply_geom(covariates_v2)
            flow_dir = transform_d8_flow_dir(flow_dir, hflip=hflip, vflip=vflip, rot90_k=rot90_k).contiguous()
            label = _apply_geom(label)
            jrc_perm_water = _apply_geom(jrc_perm_water)
            worldcover = _apply_geom(worldcover)
            s1_valid_mask = _apply_geom(s1_valid_mask)
            s2_valid_mask = _apply_geom(s2_valid_mask)
            s2_cloud_prob = _apply_geom(s2_cloud_prob)

            # Physics-based C-band Bragg wind-roughening augmentation on open calm water:
            # Storm winds brighten co-pol VV (+3..+9.5 dB -> positive delta_vv!) while cross-pol VH
            # stays near the specular noise floor (+0..+1.2 dB), teaching bi-temporal SAR encoders
            # to recognize wind-roughened water via VH darkness & depolarization rather than rejecting
            # positive delta_vv as dry land during tropical cyclones.
            if self.bragg_wind_aug_prob > 0.0 and random.random() < self.bragg_wind_aug_prob:
                calm_water = (label == 1) & (s1_valid_mask > 0) & (s1[1] < -22.0)
                if bool(calm_water.any()):
                    h_cur, w_cur = label.shape
                    dvv_base = random.uniform(3.0, 8.5)
                    dvh_base = random.uniform(0.0, 1.2)
                    gust = torch.empty((1, 1, 8, 8), dtype=torch.float32).uniform_(-0.8, 0.8)
                    gust = torch.nn.functional.interpolate(
                        gust, size=(h_cur, w_cur), mode="bilinear", align_corners=False
                    )[0, 0]
                    dvv_field = (dvv_base + gust).clamp(min=1.5)
                    dvh_field = (dvh_base + 0.25 * gust).clamp(min=0.0, max=2.0)

                    s1 = s1.clone()
                    covariates_v2 = covariates_v2.clone()
                    new_vv = (s1[0] + dvv_field).clamp(-30.0, -3.0)
                    new_vh = (s1[1] + dvh_field).clamp(-35.0, -8.0)
                    eff_dvv = new_vv - s1[0]
                    eff_dvh = new_vh - s1[1]
                    s1[0] = torch.where(calm_water, new_vv, s1[0])
                    s1[1] = torch.where(calm_water, new_vh, s1[1])
                    covariates_v2[COV_V2_IDX["delta_vv"]] = torch.where(
                        calm_water,
                        covariates_v2[COV_V2_IDX["delta_vv"]] + eff_dvv,
                        covariates_v2[COV_V2_IDX["delta_vv"]],
                    )
                    covariates_v2[COV_V2_IDX["delta_vh"]] = torch.where(
                        calm_water,
                        covariates_v2[COV_V2_IDX["delta_vh"]] + eff_dvh,
                        covariates_v2[COV_V2_IDX["delta_vh"]],
                    )

        # Preserve clean optical inputs for privileged teacher supervision during training
        s2_teacher = s2.clone()
        s2_teacher_valid = s2_valid_mask.clone()
        s2_teacher_cloud = s2_cloud_prob.clone()

        # Structured modality dropout on the observed S2 input
        s2_obs = s2
        s2_obs_valid = s2_valid_mask
        s2_obs_cloud = s2_cloud_prob
        drop_mode = "clean"

        if self.force_s1_only:
            s2_obs = torch.zeros_like(s2)
            s2_obs_valid = torch.zeros_like(s2_valid_mask)
            s2_obs_cloud = torch.ones_like(s2_cloud_prob)
            drop_mode = "full"
        elif self.augment and (self.full_s2_drop_prob > 0.0 or self.cloud_occlude_prob > 0.0):
            u = random.random()
            if u < self.full_s2_drop_prob:
                s2_obs = torch.zeros_like(s2)
                s2_obs_valid = torch.zeros_like(s2_valid_mask)
                s2_obs_cloud = torch.ones_like(s2_cloud_prob)
                drop_mode = "full"
            elif u < self.full_s2_drop_prob + self.cloud_occlude_prob:
                H, W = label.shape
                synth_cloud = generate_realistic_cloud_mask(H, W)
                s2_obs_cloud = torch.maximum(s2_cloud_prob, synth_cloud)
                # Attenuate occluded S2 pixels realistically toward bright cloud reflectance / masked out
                clear_w = (1.0 - synth_cloud).unsqueeze(0)
                s2_obs = s2 * clear_w + 0.65 * synth_cloud.unsqueeze(0)
                s2_obs = torch.where(s2_valid_mask.unsqueeze(0) > 0, s2_obs, torch.zeros_like(s2_obs))
                s2_obs_valid = (s2_valid_mask.bool() & (synth_cloud < 0.85)).to(torch.uint8)
                drop_mode = "cloud"

        return {
            "chip_id": chip_id,
            "event": event,
            "drop_mode": drop_mode,
            "s1": s1,
            "s2": s2_obs,
            "s2_valid_mask": s2_obs_valid,
            "s2_cloud_prob": s2_obs_cloud,
            "s2_teacher": s2_teacher,
            "s2_teacher_valid": s2_teacher_valid,
            "s2_teacher_cloud": s2_teacher_cloud,
            "covariates_v2": covariates_v2,
            "hydro_scalars": hydro_scalars,
            "flow_dir": flow_dir,
            "label": label,
            "jrc_perm_water": jrc_perm_water,
            "worldcover": worldcover,
            "s1_valid_mask": s1_valid_mask,
        }
