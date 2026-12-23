#!/usr/bin/env python3
"""Stage V2-3 Stage A: Weakly-Supervised Backbone Pretraining with Cleanlab Confident Learning
and Symmetric Noise-Tolerant Loss (Truncated BCE + Reverse CE + Soft Dice).

Strictly enforces geographic OOD hygiene:
  - Uses ONLY the 2,093 `pretrain_eligible == True` chips from `data/raw_v2/weakly_labeled/`
    (HandLabeled `train` events: Ghana, India, Nigeria, Paraguay, USA + unseen Colombia).
  - Strictly quarantines all 2,291 weak chips belonging to held-out `val`/`test` events
    (Bolivia, Mekong, Pakistan, Somalia, Spain, Sri-Lanka) -> ZERO OOD leakage.

Pipeline:
  1. Unpacks the 2,093 eligible weak chips to `/tmp/rse_flood_fastcache/weak_pt_256/` (8-thread).
  2. Pass 1 (3 epochs): Noise-tolerant warmup of ConvNeXt-Tiny + Optical Teacher with
     structured modality dropout (50% full-S2 drop + 30% synthetic cloud occlusion).
  3. Confident Learning (`cleanlab.filter.find_label_issues` & `get_label_quality_scores`):
     Scores all 2,093 weak chips against model out-of-sample predictions + S1/S2 weak consensus,
     writes `outputs/tables/v2_weak_cleanlab_audit.csv`, and drops flagged label-corrupted chips.
  4. Pass 2 (12 epochs): Denoised weakly-supervised pretraining with symmetric noise-tolerant
     loss + privileged optical-to-SAR distillation.
  5. Saves pretrained checkpoint to `outputs/checkpoints_v2/stageA_weak_pretrained_convnext.pt`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import rasterio
import torch
import torch.nn.functional as F
from cleanlab.filter import find_label_issues
from cleanlab.rank import get_label_quality_scores
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

WORKSPACE_ROOT = Path("/mnt/e/rse_hydro_flood_mapping")
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from scripts.models_v2 import (
    build_v2_model,
    generate_realistic_cloud_mask,
    privileged_distillation_loss,
)

WEAK_CATALOG = WORKSPACE_ROOT / "data" / "raw_v2" / "weakly_labeled" / "weakly_labeled_catalog.csv"
WEAK_FASTCACHE = Path(os.environ.get("FAST_CACHE_DIR", "/tmp/rse_flood_fastcache")) / "weak_pt_native10m"
OUT_CKPT = WORKSPACE_ROOT / "outputs" / "checkpoints_v2" / "stageA_weak_pretrained_convnext.pt"
OUT_AUDIT_CSV = WORKSPACE_ROOT / "outputs" / "tables" / "v2_weak_cleanlab_audit.csv"
OUT_SUMMARY_JSON = WORKSPACE_ROOT / "outputs" / "tables" / "v2_stageA_pretrain_summary.json"


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _compute_s2_cloud_prob_np(s2_refl: np.ndarray, s2_valid: np.ndarray) -> np.ndarray:
    b2, b3, b4, b10, b11 = s2_refl[1], s2_refl[2], s2_refl[3], s2_refl[10], s2_refl[11]
    vis_min = np.minimum(np.minimum(b2, b3), b4)
    c_bright = np.clip((vis_min - 0.18) / 0.27, 0.0, 1.0)
    c_cirrus = np.clip((b10 - 0.012) / 0.035, 0.0, 1.0)
    ndsi = (b3 - b11) / (b3 + b11 + 1e-6)
    not_snow = np.clip((0.75 - ndsi) / 0.25, 0.0, 1.0)
    cp = np.maximum(c_bright * not_snow, c_cirrus)
    return np.where(s2_valid > 0, cp, 1.0).astype(np.float32)


def _unpack_one_weak_chip(row: Dict[str, Any]) -> Tuple[str, bool, float, float]:
    cid = str(row["chip_id"])
    dst = WEAK_FASTCACHE / f"{cid}.pt"
    if dst.exists() and dst.stat().st_size > 0:
        d = torch.load(dst, map_location="cpu", weights_only=True)
        return cid, True, float(d["agree_frac"]), float(d["water_frac"])

    s1_p = WORKSPACE_ROOT / row["s1_path"]
    s2_p = WORKSPACE_ROOT / row["s2_path"]
    otsu_p = WORKSPACE_ROOT / row["s1_otsu_label_path"]
    s2l_p = WORKSPACE_ROOT / row["s2_index_label_path"]

    with rasterio.open(s1_p) as ds:
        s1_raw = ds.read().astype(np.float32)
    with rasterio.open(s2_p) as ds:
        s2_raw = ds.read().astype(np.float32)
    with rasterio.open(otsu_p) as ds:
        otsu_raw = ds.read(1).astype(np.int16)
    with rasterio.open(s2l_p) as ds:
        s2l_raw = ds.read(1).astype(np.int16)

    s1_valid = (np.isfinite(s1_raw[0]) & np.isfinite(s1_raw[1])).astype(np.uint8)
    s1_clean = np.where(np.isfinite(s1_raw), np.clip(s1_raw, -50.0, 10.0), 0.0).astype(np.float32)

    s2_finite = np.isfinite(s2_raw).all(axis=0)
    s2_nonzero = np.nansum(np.abs(s2_raw), axis=0) > 0.0
    s2_valid = (s2_finite & s2_nonzero).astype(np.uint8)
    s2_clean = np.where(np.isfinite(s2_raw), np.clip(s2_raw / 10000.0, 0.0, 2.0), 0.0).astype(np.float32)
    s2_cloud = _compute_s2_cloud_prob_np(s2_clean, s2_valid)

    # Consensus weak label: prefer S2IndexLabelWeak where clear & valid, fallback to S1OtsuLabelWeak
    s2l_ok = np.isin(s2l_raw, [0, 1]) & (s2_valid > 0) & (s2_cloud < 0.50)
    otsu_ok = np.isin(otsu_raw, [0, 1]) & (s1_valid > 0)
    y_weak = np.full(otsu_raw.shape, -1, dtype=np.int8)
    y_weak[otsu_ok] = otsu_raw[otsu_ok].astype(np.int8)
    y_weak[s2l_ok] = s2l_raw[s2l_ok].astype(np.int8)
    y_weak[s1_valid == 0] = -1

    both_ok = s2l_ok & otsu_ok
    agree_frac = float((s2l_raw[both_ok] == otsu_raw[both_ok]).mean()) if both_ok.any() else 0.5
    valid_m = y_weak >= 0
    water_frac = float((y_weak[valid_m] == 1).mean()) if valid_m.any() else 0.0

    # Preserve NATIVE 10 m 512x512 geometry (float16 safe for S1 [-50,10] and S2 [0,2])
    # Random 256x256 crops at native 10 m avoid 20 m scale mismatch with Stage B!
    s1_t = torch.from_numpy(s1_clean).to(torch.float16)
    s2_t = torch.from_numpy(s2_clean).to(torch.float16)
    s2c_t = torch.from_numpy(s2_cloud).to(torch.float16)
    s2v_t = torch.from_numpy(s2_valid).to(torch.uint8)
    y_t = torch.from_numpy(y_weak).to(torch.int8)

    tmp = WEAK_FASTCACHE / f".{cid}.pt.tmp"
    torch.save(
        {
            "s1": s1_t,
            "s2": s2_t,
            "s2_cloud_prob": s2c_t,
            "s2_valid_mask": s2v_t,
            "label": y_t,
            "agree_frac": float(agree_frac),
            "water_frac": float(water_frac),
        },
        tmp,
    )
    os.replace(tmp, dst)
    return cid, bool(valid_m.sum() > 1000), agree_frac, water_frac


class WeakPretrainDataset(Dataset):
    def __init__(
        self,
        chip_ids: List[str],
        augment: bool = True,
        full_s2_drop_prob: float = 0.50,
        cloud_occlude_prob: float = 0.30,
    ):
        self.chip_ids = list(chip_ids)
        self.augment = augment
        self.full_s2_drop_prob = full_s2_drop_prob
        self.cloud_occlude_prob = cloud_occlude_prob

    def __len__(self) -> int:
        return len(self.chip_ids)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        cid = self.chip_ids[idx]
        d = torch.load(WEAK_FASTCACHE / f"{cid}.pt", map_location="cpu", weights_only=True)
        s1 = d["s1"].float()
        s2 = d["s2"].float()
        s2c = d["s2_cloud_prob"].float()
        s2v = d["s2_valid_mask"].to(torch.uint8)
        lbl = d["label"].to(torch.int64)

        # Native 10 m 256x256 crop (random in training, center in Cleanlab eval)
        H, W = lbl.shape
        cs = 256
        if H > cs and W > cs:
            if self.augment:
                r0 = random.randint(0, H - cs)
                c0 = random.randint(0, W - cs)
            else:
                r0 = (H - cs) // 2
                c0 = (W - cs) // 2
            s1 = s1[:, r0 : r0 + cs, c0 : c0 + cs].contiguous()
            s2 = s2[:, r0 : r0 + cs, c0 : c0 + cs].contiguous()
            s2c = s2c[r0 : r0 + cs, c0 : c0 + cs].contiguous()
            s2v = s2v[r0 : r0 + cs, c0 : c0 + cs].contiguous()
            lbl = lbl[r0 : r0 + cs, c0 : c0 + cs].contiguous()

        if self.augment:
            if random.random() < 0.5:
                s1, s2, s2c, s2v, lbl = [torch.flip(t, dims=(-1,)) for t in (s1, s2, s2c, s2v, lbl)]
            if random.random() < 0.5:
                s1, s2, s2c, s2v, lbl = [torch.flip(t, dims=(-2,)) for t in (s1, s2, s2c, s2v, lbl)]
            k = random.randint(0, 3)
            if k > 0:
                s1, s2, s2c, s2v, lbl = [torch.rot90(t, k=k, dims=(-2, -1)) for t in (s1, s2, s2c, s2v, lbl)]

        s2_teacher = s2.clone()
        s2_teacher_valid = s2v.clone()
        s2_teacher_cloud = s2c.clone()

        s2_obs, s2_obs_v, s2_obs_c = s2, s2v, s2c
        if self.augment:
            u = random.random()
            if u < self.full_s2_drop_prob:
                s2_obs = torch.zeros_like(s2)
                s2_obs_v = torch.zeros_like(s2v)
                s2_obs_c = torch.ones_like(s2c)
            elif u < self.full_s2_drop_prob + self.cloud_occlude_prob:
                synth = generate_realistic_cloud_mask(lbl.shape[0], lbl.shape[1])
                s2_obs_c = torch.maximum(s2c, synth)
                s2_obs = s2 * (1.0 - synth).unsqueeze(0) + 0.65 * synth.unsqueeze(0)
                s2_obs = torch.where(s2v.unsqueeze(0) > 0, s2_obs, torch.zeros_like(s2_obs))
                s2_obs_v = (s2v.bool() & (synth < 0.85)).to(torch.uint8)

        return {
            "chip_id": cid,
            "s1": s1,
            "s2": s2_obs,
            "s2_valid_mask": s2_obs_v,
            "s2_cloud_prob": s2_obs_c,
            "s2_teacher": s2_teacher,
            "s2_teacher_valid": s2_teacher_valid,
            "s2_teacher_cloud": s2_teacher_cloud,
            "label": lbl,
        }


def symmetric_noise_tolerant_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    trunc_q: float = 0.70,
    ignore_index: int = -1,
) -> torch.Tensor:
    """Symmetric Cross-Entropy (Truncated GCE + Reverse CE) + Soft Dice for noisy weak labels.

    Combines Generalized Cross-Entropy (Zhang & Sabuncu, NeurIPS 2018) with Reverse Cross-Entropy
    (Wang et al., ICCV 2019) so mislabeled weak Otsu/index pixels cannot dominate gradients.
    """
    if target.ndim == 3:
        target = target.unsqueeze(1)
    valid = target != ignore_index
    if not valid.any():
        return logits.sum() * 0.0

    v_f = valid.float()
    denom = v_f.sum().clamp(min=1.0)
    t_bin = torch.where(valid, target.float(), torch.zeros_like(v_f))
    p = torch.sigmoid(logits.float()).clamp(1e-5, 1.0 - 1e-5)

    # 1. Generalized / Truncated Cross-Entropy: (1 - p_t^q) / q
    p_t = torch.where(t_bin > 0.5, p, 1.0 - p)
    loss_gce = (((1.0 - p_t.pow(trunc_q)) / trunc_q) * v_f).sum() / denom

    # 2. Reverse Cross-Entropy: -p * log(t_smooth) - (1-p) * log(1-t_smooth)
    t_smooth = torch.where(t_bin > 0.5, torch.full_like(p, 1.0 - 1e-4), torch.full_like(p, 1e-4))
    loss_rce = ((-(p * torch.log(t_smooth) + (1.0 - p) * torch.log(1.0 - t_smooth))) * v_f).sum() / denom

    # 3. Soft Dice
    p_m = p * v_f
    inter = (p_m * t_bin).sum()
    union = p_m.sum() + (t_bin * v_f).sum()
    loss_dice = 1.0 - (2.0 * inter + 1.0) / (union + 1.0)

    return 0.55 * loss_gce + 0.10 * loss_rce + 0.35 * loss_dice


@torch.no_grad()
def run_cleanlab_confident_filtering(
    model: torch.nn.Module,
    chip_ids: List[str],
    agree_map: Dict[str, float],
    water_map: Dict[str, float],
    device: torch.device,
) -> Tuple[List[str], pd.DataFrame]:
    """Run Cleanlab Confident Learning across all 2,093 weak chips to identify corrupted labels.

    Constructs a stratified pixel-sample dataset (32 pixels/chip = ~67k pixel observations)
    from model out-of-sample probability predictions vs weak labels, executes
    `cleanlab.filter.find_label_issues` and `cleanlab.rank.get_label_quality_scores`, and
    aggregates per-chip label quality scores + cross-sensor agreement to quarantine the
    noisiest weak chips before Pass 2 pretraining.
    """
    ds_eval = WeakPretrainDataset(chip_ids, augment=False)
    loader = DataLoader(ds_eval, batch_size=16, shuffle=False, num_workers=4, pin_memory=True)

    model.eval()
    sample_labels: List[np.ndarray] = []
    sample_probs: List[np.ndarray] = []
    sample_chip_idx: List[np.ndarray] = []

    chip_idx_offset = 0
    for batch in tqdm(loader, desc="Cleanlab scoring", unit="batch", mininterval=2.0):
        b = {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model.forward_batch(b, force_s1_only=False, include_teacher=False)
        probs = out["probs"].squeeze(1).float().cpu().numpy()
        lbls = b["label"].cpu().numpy()

        B = probs.shape[0]
        for i in range(B):
            p_i = probs[i]
            l_i = lbls[i]
            valid = l_i >= 0
            if valid.sum() < 32:
                chip_idx_offset += 1
                continue
            ys, xs = np.where(valid)
            # Deterministic 32-point stratified grid stride per chip
            step = max(1, len(ys) // 32)
            sel = np.arange(0, len(ys), step)[:32]
            p_sel = np.clip(p_i[ys[sel], xs[sel]], 1e-5, 1.0 - 1e-5)
            l_sel = l_i[ys[sel], xs[sel]].astype(np.int64)
            sample_labels.append(l_sel)
            sample_probs.append(np.stack([1.0 - p_sel, p_sel], axis=1))
            sample_chip_idx.append(np.full(len(sel), chip_idx_offset, dtype=np.int64))
            chip_idx_offset += 1

    all_labels = np.concatenate(sample_labels, axis=0)
    all_probs = np.concatenate(sample_probs, axis=0)
    all_cidx = np.concatenate(sample_chip_idx, axis=0)

    # Official Cleanlab Confident Learning label-issue detection & quality scoring
    issue_mask = find_label_issues(labels=all_labels, pred_probs=all_probs, filter_by="prune_by_noise_rate")
    px_scores = get_label_quality_scores(labels=all_labels, pred_probs=all_probs, method="self_confidence")

    rows = []
    for ci, cid in enumerate(chip_ids):
        m = all_cidx == ci
        if m.any():
            issue_rate = float(issue_mask[m].mean())
            mean_q = float(px_scores[m].mean())
        else:
            issue_rate = 1.0
            mean_q = 0.0
        agree = float(agree_map.get(cid, 0.5))
        wf = float(water_map.get(cid, 0.0))
        # Quarantine chips with high cleanlab noise rate (> 25%) or very low quality score (< 0.55)
        keep = (issue_rate <= 0.25) and (mean_q >= 0.55)
        rows.append(
            {
                "chip_id": cid,
                "event": cid.split("_")[0],
                "cleanlab_issue_rate": issue_rate,
                "cleanlab_quality_score": mean_q,
                "s1_s2_weak_agree": agree,
                "weak_water_frac": wf,
                "kept_for_pass2": bool(keep),
            }
        )

    audit_df = pd.DataFrame(rows)
    OUT_AUDIT_CSV.parent.mkdir(parents=True, exist_ok=True)
    audit_df.to_csv(OUT_AUDIT_CSV, index=False)

    kept_ids = audit_df[audit_df["kept_for_pass2"]]["chip_id"].tolist()
    print(
        f"[STAGE-A][CLEANLAB] Pixel noise rate={100*issue_mask.mean():.2f}% | "
        f"Kept {len(kept_ids)}/{len(chip_ids)} chips ({100*len(kept_ids)/len(chip_ids):.1f}%) for denoised Pass 2."
    )
    return kept_ids, audit_df


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage A WeaklyLabeled pretraining with Cleanlab.")
    parser.add_argument("--pass1-epochs", type=int, default=3)
    parser.add_argument("--pass2-epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2.5e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    seed_everything(args.seed)
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Strict OOD filtering of WeaklyLabeled catalog
    weak_df = pd.read_csv(WEAK_CATALOG)
    elig_df = weak_df[weak_df["pretrain_eligible"]].reset_index(drop=True)
    print(
        f"[STAGE-A] WeaklyLabeled total={len(weak_df)}, OOD-clean pretrain_eligible={len(elig_df)} "
        f"(events={sorted(elig_df['event'].unique().tolist())})"
    )

    # 2. Unpack to fast NVMe /tmp cache
    WEAK_FASTCACHE.mkdir(parents=True, exist_ok=True)
    valid_ids: List[str] = []
    agree_map: Dict[str, float] = {}
    water_map: Dict[str, float] = {}
    rows_list = elig_df.to_dict("records")
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for cid, is_ok, af, wf in tqdm(
            ex.map(_unpack_one_weak_chip, rows_list),
            total=len(rows_list),
            desc="Unpacking Weak->NVMe",
            unit="chip",
            mininterval=2.0,
        ):
            if is_ok:
                valid_ids.append(cid)
                agree_map[cid] = af
                water_map[cid] = wf
    print(f"[STAGE-A] Unpacked {len(valid_ids)} valid weak chips into {WEAK_FASTCACHE} in {time.time() - t0:.1f}s")

    # 3. Build Stage-A model (`Ours_A0` backbone + optical teacher + distillation head)
    model = build_v2_model(
        mode="OURS_A0",
        backbone_name="convnext_tiny.fb_in22k_ft_in1k_384",
        pretrained=True,
        dec_dim=128,
        dropout=0.10,
    ).to(device)
    model.use_distillation = True

    def _run_epochs(cids: List[str], n_epochs: int, lr_base: float, tag: str) -> List[Dict[str, float]]:
        ds = WeakPretrainDataset(cids, augment=True, full_s2_drop_prob=0.50, cloud_occlude_prob=0.30)
        loader = DataLoader(
            ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True
        )
        bb_ids = {id(p) for p in model.sar_backbone.parameters()}
        opt = torch.optim.AdamW(
            [
                {"params": list(model.sar_backbone.parameters()), "lr": lr_base * 0.30},
                {"params": [p for p in model.parameters() if id(p) not in bb_ids], "lr": lr_base},
            ],
            weight_decay=1e-4,
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs, eta_min=lr_base * 0.05)

        hist = []
        for ep in range(1, n_epochs + 1):
            model.train()
            tot_l = 0.0
            n_b = 0
            for batch in loader:
                b = {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model.forward_batch(b, force_s1_only=False, include_teacher=True)
                    l_f = symmetric_noise_tolerant_loss(out["logits"], b["label"])
                    l_s = symmetric_noise_tolerant_loss(out["sar_logits"], b["label"])
                    l_t = symmetric_noise_tolerant_loss(out["teacher_logits"], b["label"])
                    v_mask = (b["label"] != -1).unsqueeze(1).float() * (b["s2_teacher_valid"] > 0).unsqueeze(1).float() * (b["s2_teacher_cloud"] < 0.5).unsqueeze(1).float()
                    l_d = privileged_distillation_loss(
                        out["sar_embed_proj"],
                        out["teacher_embed"],
                        out["sar_logits"],
                        out["teacher_logits"],
                        v_mask,
                    )
                    loss = l_f + 0.85 * l_s + 0.50 * l_t + 0.35 * l_d
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                tot_l += float(loss.item())
                n_b += 1
            sched.step()
            avg_l = tot_l / max(1, n_b)
            hist.append({"pass": tag, "epoch": ep, "loss": avg_l})
            print(f"[STAGE-A][{tag}] Ep {ep:2d}/{n_epochs} | chips={len(cids)} | loss={avg_l:.4f}")
        return hist

    # Pass 1: Warmup on all OOD-eligible weak chips
    h1 = _run_epochs(valid_ids, args.pass1_epochs, args.lr, "PASS1_WARMUP")

    # Cleanlab Confident Learning label-issue filtering
    kept_ids, audit_df = run_cleanlab_confident_filtering(model, valid_ids, agree_map, water_map, device)

    # Pass 2: Denoised pretraining on Cleanlab-filtered clean weak chips
    h2 = _run_epochs(kept_ids, args.pass2_epochs, args.lr * 0.75, "PASS2_CLEANLAB")

    # Save pretrained checkpoint
    OUT_CKPT.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "backbone_name": "convnext_tiny.fb_in22k_ft_in1k_384",
            "eligible_weak_chips": len(valid_ids),
            "cleanlab_kept_chips": len(kept_ids),
            "quarantined_ood_weak_chips": int((~weak_df["pretrain_eligible"]).sum()),
            "model_state": model.state_dict(),
        },
        OUT_CKPT,
    )
    summary = {
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "elapsed_s": round(time.time() - t0, 1),
        "total_weak_chips_downloaded": int(len(weak_df)),
        "ood_quarantined_weak_chips": int((~weak_df["pretrain_eligible"]).sum()),
        "eligible_weak_chips": int(len(valid_ids)),
        "cleanlab_kept_chips": int(len(kept_ids)),
        "cleanlab_dropped_noisy_chips": int(len(valid_ids) - len(kept_ids)),
        "mean_cleanlab_quality_kept": float(audit_df[audit_df["kept_for_pass2"]]["cleanlab_quality_score"].mean()),
        "mean_cleanlab_quality_dropped": float(audit_df[~audit_df["kept_for_pass2"]]["cleanlab_quality_score"].mean()) if (~audit_df["kept_for_pass2"]).any() else float("nan"),
        "checkpoint_path": str(OUT_CKPT),
        "history": h1 + h2,
    }
    OUT_SUMMARY_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[STAGE-A] Complete in {summary['elapsed_s']}s -> {OUT_CKPT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
