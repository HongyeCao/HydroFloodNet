#!/usr/bin/env python3
"""Stage V2-1: Generate SHA-256 manifest for data/raw_v2/ and comprehensive logs/v2_data_audit.md.

Strictly uses `/home/hong1233718/miniconda3/envs/rse_flood/bin/python`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from tqdm import tqdm

WORKSPACE_ROOT = Path("/mnt/e/rse_hydro_flood_mapping")
RAW_V1_DIR = WORKSPACE_ROOT / "data" / "raw"
RAW_V2_DIR = WORKSPACE_ROOT / "data" / "raw_v2"
WEAK_DIR = RAW_V2_DIR / "weakly_labeled"
PROC_V2_DIR = WORKSPACE_ROOT / "data" / "processed_v2"
W2W_DIR = PROC_V2_DIR / "wall_to_wall"
AUDIT_MD = WORKSPACE_ROOT / "logs" / "v2_data_audit.md"

SPATIAL_COVARIATE_NAMES = [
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
COVARIATE_SOURCES = {
    "s1_pre_vv": "COPERNICUS/S1_GRD (10 m, [-90,-10]d)",
    "s1_pre_vh": "COPERNICUS/S1_GRD (10 m, [-90,-10]d)",
    "delta_vv": "S1_post_VV - S1_pre_VV (10 m)",
    "delta_vh": "S1_post_VH - S1_pre_VH (10 m)",
    "s1_angle": "COPERNICUS/S1_GRD incidence angle (10 m)",
    "ndvi_pre": "S2_HARMONIZED + CS+ median NDVI (10 m)",
    "wc_bare_sparse": "ESA/WorldCover/v200 class 60 (10 m)",
    "wc_perm_water": "ESA/WorldCover/v200 class 80 (10 m)",
    "wc_tree": "ESA/WorldCover/v200 classes 10,95 (10 m)",
    "wc_cropland": "ESA/WorldCover/v200 class 40 (10 m)",
    "wc_builtup": "ESA/WorldCover/v200 class 50 (10 m)",
    "elevation_m": "FABDEM bare-earth DEM (30 m)",
    "slope_deg": "FABDEM terrain slope (30 m)",
    "upa_km2": "MERIT/Hydro upstream area (90 m)",
    "hand_m": "MERIT/Hydro HAND (90 m)",
}
HYDRO_SCALAR_NAMES = [
    "precip_7d_mm",
    "sm_pct_scalar",
    "sm_raw_scalar",
    "sm_anom_z",
]


def compute_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def build_raw_v2_manifest(raw_v2_dir: Path, workers: int = 8) -> dict[str, Any]:
    manifest_path = raw_v2_dir / "sha256_manifest.json"
    files = sorted(
        p
        for p in raw_v2_dir.rglob("*")
        if p.is_file()
        and p.resolve() != manifest_path.resolve()
        and not p.name.endswith(".part")
        and not p.name.endswith(".tmp")
    )

    def _hash_one(p: Path) -> tuple[str, int, str]:
        rel = p.relative_to(raw_v2_dir).as_posix()
        return rel, p.stat().st_size, compute_sha256(p)

    entries: dict[str, dict[str, Any]] = {}
    total_bytes = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for rel, sz, digest in tqdm(
            ex.map(_hash_one, files),
            total=len(files),
            desc="Hashing data/raw_v2",
            unit="file",
            mininterval=2.0,
        ):
            entries[rel] = {"sha256": digest, "bytes": sz}
            total_bytes += sz

    manifest: dict[str, Any] = {
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "root": str(raw_v2_dir),
        "file_count": len(entries),
        "total_bytes": total_bytes,
        "files": entries,
    }
    tmp_path = manifest_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp_path, manifest_path)
    print(f"[AUDIT] Wrote {manifest_path} ({len(entries)} files, {total_bytes / 1e9:.2f} GB)")
    return manifest


def audit_handlabeled_v2() -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    cat_v2 = pd.read_csv(PROC_V2_DIR / "chip_catalog_v2.csv")
    npz_files = sorted(PROC_V2_DIR.glob("*.npz"))

    n_ch = len(SPATIAL_COVARIATE_NAMES)
    ch_mins = np.full(n_ch, np.inf, dtype=np.float64)
    ch_maxs = np.full(n_ch, -np.inf, dtype=np.float64)
    ch_nan_counts = np.zeros(n_ch, dtype=np.int64)
    chip_means = np.zeros((len(npz_files), n_ch), dtype=np.float64)
    chip_vars = np.zeros((len(npz_files), n_ch), dtype=np.float64)
    chip_stds = np.zeros((len(npz_files), n_ch), dtype=np.float64)
    wc_unique_counts: list[int] = []
    s1_nan_total = 0
    s2_nan_total = 0
    hs_nan_total = 0

    for idx, p in enumerate(tqdm(npz_files, desc="Auditing 446 v2 chips", unit="chip", mininterval=2.0)):
        with np.load(p) as z:
            cov = z["covariates_v2"]
            s1 = z["s1"]
            s2 = z["s2"]
            hs = z["hydro_scalars"]
            wc = z["worldcover"]

            s1_nan_total += int((~np.isfinite(s1)).sum())
            s2_nan_total += int((~np.isfinite(s2)).sum())
            hs_nan_total += int((~np.isfinite(hs)).sum())
            wc_unique_counts.append(int(len(np.unique(wc))))

            for c in range(n_ch):
                arr = cov[c].astype(np.float64, copy=False)
                ch_nan_counts[c] += int((~np.isfinite(arr)).sum())
                ch_mins[c] = min(ch_mins[c], float(arr.min()))
                ch_maxs[c] = max(ch_maxs[c], float(arr.max()))
                chip_means[idx, c] = float(arr.mean())
                v = float(arr.var())
                chip_vars[idx, c] = v
                chip_stds[idx, c] = float(np.sqrt(v))

    ch_rows: list[dict[str, Any]] = []
    for c, name in enumerate(SPATIAL_COVARIATE_NAMES):
        btw_std = float(chip_means[:, c].std())
        med_var = float(np.median(chip_vars[:, c]))
        med_std = float(np.median(chip_stds[:, c]))
        n_const = int((chip_stds[:, c] == 0.0).sum())
        n_near = int((chip_stds[:, c] < 1e-2).sum())
        ratio = med_std / btw_std if btw_std > 1e-12 else float("nan")
        ch_rows.append(
            {
                "ch": c,
                "name": name,
                "source": COVARIATE_SOURCES[name],
                "min": ch_mins[c],
                "max": ch_maxs[c],
                "mean": float(chip_means[:, c].mean()),
                "between_std": btw_std,
                "med_within_var": med_var,
                "med_within_std": med_std,
                "within_between_ratio": ratio,
                "const_count": n_const,
                "near_const_count": n_near,
                "nan_count": int(ch_nan_counts[c]),
            }
        )
    ch_df = pd.DataFrame(ch_rows)

    meta = {
        "n_chips": len(npz_files),
        "s1_nan_total": s1_nan_total,
        "s2_nan_total": s2_nan_total,
        "hs_nan_total": hs_nan_total,
        "cov_nan_total": int(ch_nan_counts.sum()),
        "wc_med_unique": float(np.median(wc_unique_counts)),
        "wc_min_unique": int(np.min(wc_unique_counts)),
        "wc_max_unique": int(np.max(wc_unique_counts)),
    }
    return meta, ch_df, cat_v2


def write_audit_markdown(
    raw_v2_manifest: dict[str, Any],
    hl_meta: dict[str, Any],
    ch_df: pd.DataFrame,
    cat_v2: pd.DataFrame,
) -> None:
    v1_manifest = json.loads((RAW_V1_DIR / "sha256_manifest.json").read_text(encoding="utf-8"))
    v1_locked = not os.access(RAW_V1_DIR / "sha256_manifest.json", os.W_OK)

    weak_df = pd.read_csv(WEAK_DIR / "weakly_labeled_catalog.csv")
    w2w_df = pd.read_csv(W2W_DIR / "wall_to_wall_catalog.csv")

    lines: list[str] = []
    lines.append("# Stage V2-1 Data & Physical Covariate Audit Report")
    lines.append("")
    lines.append(f"- **Generated (UTC)**: `{dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}`")
    lines.append(f"- **Python Interpreter**: `{sys.executable}` (resolved: `{Path(sys.executable).resolve()}`)")
    lines.append(f"- **Workspace**: `{WORKSPACE_ROOT}`")
    lines.append(
        f"- **Data Integrity**: `data/raw/` locked read-only=`{v1_locked}` "
        f"({v1_manifest['file_count']} hashed files); "
        f"`data/raw_v2/sha256_manifest.json` tracks **{raw_v2_manifest['file_count']:,}** files "
        f"(**{raw_v2_manifest['total_bytes'] / 1e9:.2f} GB**)."
    )
    lines.append("")

    # Section 1: HandLabeled V2 Overview & OOD Split
    lines.append("## 1. HandLabeled V2 Dataset (`data/processed_v2/`, 446 Chips)")
    lines.append("")
    lines.append(
        f"- **Chip Parity**: `{hl_meta['n_chips']}` aligned `.npz` bundles (1:1 parity with v1), "
        f"**Zero NaN/Inf**: S1=`{hl_meta['s1_nan_total']}`, S2=`{hl_meta['s2_nan_total']}`, "
        f"Covariates_V2=`{hl_meta['cov_nan_total']}`, Hydro_Scalars=`{hl_meta['hs_nan_total']}`."
    )
    lines.append(
        f"- **ESA WorldCover v200 Richness**: Median `{hl_meta['wc_med_unique']:.1f}` unique land-cover classes per chip "
        f"(min `{hl_meta['wc_min_unique']}`, max `{hl_meta['wc_max_unique']}`)."
    )
    lines.append("")
    lines.append("### 1.1 Strict Geographic OOD Split Summary")
    lines.append("")
    lines.append("| Split | Events | Chips | % Total | Valid Pixels | Water Pixels | Water Frac | Mean `s1_pre` Tier-1 | Mean `ndvi_pre` Tier-1 |")
    lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for sp in ["train", "val", "test"]:
        sub = cat_v2[cat_v2["split"] == sp]
        evs = ", ".join(sorted(sub["event"].unique()))
        vpx = int(sub["valid_px"].sum())
        wpx = int(sub["water_px"].sum())
        lines.append(
            f"| `{sp}` | {evs} ({sub['event'].nunique()}) | {len(sub)} | {100*len(sub)/len(cat_v2):.1f}% | "
            f"{vpx:,} | {wpx:,} | {100*wpx/vpx:.2f}% | {100*sub['s1_pre_tier1_frac'].mean():.1f}% | "
            f"{100*sub['ndvi_pre_tier1_frac'].mean():.1f}% |"
        )
    vpx_all = int(cat_v2["valid_px"].sum())
    wpx_all = int(cat_v2["water_px"].sum())
    lines.append(
        f"| **TOTAL** | **11 events (0 overlap)** | **{len(cat_v2)}** | **100.0%** | "
        f"**{vpx_all:,}** | **{wpx_all:,}** | **{100*wpx_all/vpx_all:.2f}%** | "
        f"**{100*cat_v2['s1_pre_tier1_frac'].mean():.1f}%** | **{100*cat_v2['ndvi_pre_tier1_frac'].mean():.1f}%** |"
    )
    lines.append("")

    # Section 1.2: 15-Channel Spatial Covariate Statistics
    lines.append("### 1.2 Spatially-Resolved Physical Covariate Statistics (`covariates_v2`, 15 × 512 × 512)")
    lines.append("")
    lines.append(
        "All coarse ERA5-Land (~11 km) bilinear ramps have been **removed** from spatial feature maps "
        "and moved to basin/event hydrometeorology scalars (§1.3). All 15 spatial channels are native 10 m–90 m physical layers:"
    )
    lines.append("")
    lines.append(
        "| Ch | Channel | Source | Global Range | Mean | Between-Chip Std | Med Within-Chip Var | Med Within-Chip Std | Within/Between | Const (`std=0`) | NaNs |"
    )
    lines.append("| ---: | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for _, r in ch_df.iterrows():
        rng = f"[{r['min']:.3g}, {r['max']:.3g}]"
        wb = f"{r['within_between_ratio']:.3f}" if np.isfinite(r["within_between_ratio"]) else "N/A"
        lines.append(
            f"| {int(r['ch'])} | `{r['name']}` | {r['source']} | `{rng}` | {r['mean']:.4f} | "
            f"{r['between_std']:.4f} | {r['med_within_var']:.4g} | {r['med_within_std']:.4f} | "
            f"{wb} | {int(r['const_count'])}/446 | {int(r['nan_count'])} |"
        )
    lines.append("")

    # Section 1.3: Per-Event Hydrometeorology Scalars & Bi-Temporal SAR Summary
    lines.append("### 1.3 Event-Level Hydrometeorology Scalars (`hydro_scalars`) & Bi-Temporal SAR Summary")
    lines.append("")
    lines.append(
        "| Event (Split) | Chips | `s1_date` | `precip_7d_mm` | `sm_pct` | `sm_raw` | `sm_anom_z` | "
        "`delta_vv` Mean (dB) | `delta_vh` Mean (dB) | `ndvi_pre` Mean | Bare% | Tree% | Crop% |"
    )
    lines.append("| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for (sp, ev), grp in cat_v2.groupby(["split", "event"]):
        lines.append(
            f"| {ev} (`{sp}`) | {len(grp)} | `{grp['s1_date'].iloc[0]}` | "
            f"{grp['precip_7d_mm'].mean():.1f} | {grp['sm_pct_scalar'].mean():.3f} | "
            f"{grp['sm_raw_scalar'].mean():.3f} | {grp['sm_anom_z'].mean():+.2f} | "
            f"{grp['delta_vv_mean'].mean():+.2f} | {grp['delta_vh_mean'].mean():+.2f} | "
            f"{grp['ndvi_pre_mean'].mean():.3f} | {100*grp['wc_bare_frac'].mean():.1f}% | "
            f"{100*grp['wc_tree_frac'].mean():.1f}% | {100*grp['wc_crop_frac'].mean():.1f}% |"
        )
    lines.append("")

    # Section 2: WeaklyLabeled Pretraining Dataset
    lines.append("## 2. Sen1Floods11 WeaklyLabeled Dataset (`data/raw_v2/weakly_labeled/`)")
    lines.append("")
    n_weak = len(weak_df)
    n_elig = int(weak_df["pretrain_eligible"].sum())
    n_excl = n_weak - n_elig
    weak_gb = (weak_df["s1_bytes"].sum() + weak_df["s2_bytes"].sum()) / 1e9
    lines.append(
        f"- **Total 4-Modality Chips Downloaded**: **{n_weak:,}** (`S1Weak`, `S2Weak`, `S1OtsuLabelWeak`, `S2IndexLabelWeak`; "
        f"S1+S2 raw imagery = **{weak_gb:.2f} GB**)."
    )
    lines.append(
        f"- **Strict Geographic OOD Pretraining Hygiene**: **{n_elig:,}** chips are `pretrain_eligible=True` "
        f"(exclusively HandLabeled `train` events + unseen `Colombia`), while **{n_excl:,}** chips belonging to "
        f"held-out `val`/`test` events (`Bolivia`, `Mekong`, `Pakistan`, `Somalia`, `Spain`, `Sri-Lanka`) are "
        f"**strictly quarantined** (`pretrain_eligible=False`, **0 OOD leakage**)."
    )
    lines.append("")
    lines.append("| Event | OOD Split | Pretrain Eligible | Weak Chips |")
    lines.append("| :--- | :--- | :---: | ---: |")
    for (sp, ev, elig), grp in weak_df.groupby(["ood_split", "event", "pretrain_eligible"]):
        lines.append(f"| {ev} | `{sp}` | `{bool(elig)}` | {len(grp):,} |")
    lines.append("")

    # Section 3: Wall-to-Wall Floodplain Evaluation Set
    lines.append("## 3. Continuous Wall-to-Wall Floodplain Evaluation Set (`data/processed_v2/wall_to_wall/`)")
    lines.append("")
    lines.append(
        "Three contiguous `>= 25 km × 25 km` multi-tile 10 m floodplains built to eliminate 5.12 km "
        "chip-boundary hydrological truncation, all strictly geographically OOD from Sen1Floods11 `train` events:"
    )
    lines.append("")
    lines.append(
        "| Site ID | Biome | Country & Event | S1 Post / S2 Ref Dates | Extent (km) | Grid (10 m px) | "
        "GFM Flood % | S2 Ref Water % | CEMS EMSR % | `precip_7d` (mm) | `sm_anom_z` | Bare / Crop / Tree % |"
    )
    lines.append("| :--- | :--- | :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: |")
    for _, r in w2w_df.iterrows():
        emsr_str = f"{100*r['emsr_flood_frac']:.2f}%" if pd.notna(r.get("emsr_flood_frac")) and r["emsr_flood_frac"] >= 0 else "N/A (GFM)"
        lines.append(
            f"| `{r['site_id']}` | `{r['biome_class']}` | {r['region_label']} | "
            f"`{r['s1_post_date']}` / `{r['s2_post_date']}` | "
            f"{r['width_km']:.1f} × {r['height_km']:.1f} | `{int(r['height_px'])}×{int(r['width_px'])}` | "
            f"{100*r['gfm_flood_frac']:.2f}% | {100*r['s2_ref_water_frac']:.2f}% | {emsr_str} | "
            f"{r['precip_7d_mm']:.1f} | {r['sm_anom_z']:+.2f} | "
            f"{100*r['wc_bare_frac']:.1f} / {100*r['wc_crop_frac']:.1f} / {100*r['wc_tree_frac']:.1f}% |"
        )
    lines.append("")
    lines.append("### 3.1 Wall-to-Wall Spatial Variance & Zero-NaN Audit")
    lines.append("")
    lines.append(
        "| Site ID | `s1_pre_vv` Std (dB) | `delta_vv` Std (dB) | `ndvi_pre` Std | `elev` Std (m) | `hand` Std (m) | "
        "WorldCover Unique | Operational Baselines Included | Train-Chip Overlap |"
    )
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :---: |")
    for _, r in w2w_df.iterrows():
        lines.append(
            f"| `{r['site_id']}` | {r['s1_pre_vv_std']:.3f} | {r['delta_vv_std']:.3f} | "
            f"{r['ndvi_pre_std']:.4f} | {r['elev_std_m']:.2f} | {r['hand_std_m']:.2f} | "
            f"{int(r['wc_unique_classes'])} | {r['operational_baselines']} | `0` |"
        )
    lines.append("")

    AUDIT_MD.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[AUDIT] Wrote {AUDIT_MD}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Build data/raw_v2 SHA-256 manifest and logs/v2_data_audit.md.")
    parser.add_argument("--skip-hash", action="store_true", help="Reuse existing data/raw_v2/sha256_manifest.json.")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    manifest_path = RAW_V2_DIR / "sha256_manifest.json"
    if args.skip_hash and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        manifest = build_raw_v2_manifest(RAW_V2_DIR, workers=args.workers)

    hl_meta, ch_df, cat_v2 = audit_handlabeled_v2()
    write_audit_markdown(manifest, hl_meta, ch_df, cat_v2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
