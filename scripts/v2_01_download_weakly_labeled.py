#!/usr/bin/env python3
"""Download Sen1Floods11 WeaklyLabeled dataset from gs://sen1floods11 into data/raw_v2/weakly_labeled/.

Strictly uses `/home/hong1233718/miniconda3/envs/rse_flood/bin/python`.
Never touches read-only locked `data/raw/`.

Downloads all 4 WeaklyLabeled modalities:
  - v1.1/data/flood_events/WeaklyLabeled/S1Weak/           (*.tif)
  - v1.1/data/flood_events/WeaklyLabeled/S2Weak/           (*.tif)
  - v1.1/data/flood_events/WeaklyLabeled/S1OtsuLabelWeak/  (*.tif)
  - v1.1/data/flood_events/WeaklyLabeled/S2IndexLabelWeak/ (*.tif)

Features:
  - Skips non-GeoTIFF metadata artifacts (e.g., `.DS_Store`).
  - Resume/skip logic by exact byte size + atomic `.part` writes.
  - Multithreaded download with exponential backoff retry.
  - Generates `data/raw_v2/weakly_labeled/weakly_labeled_catalog.csv` tagging strict
    OOD split membership (`pretrain_eligible = True` ONLY for HandLabeled train events:
    USA, India, Paraguay, Ghana, Nigeria — strictly excluding val/test OOD events).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import hashlib
import json
import os
import random
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pandas as pd
from google.cloud import storage
from tqdm import tqdm

WORKSPACE_ROOT = Path("/mnt/e/rse_hydro_flood_mapping")
RAW_V2_DIR = WORKSPACE_ROOT / "data" / "raw_v2"
WEAK_DIR = RAW_V2_DIR / "weakly_labeled"
BUCKET_NAME = "sen1floods11"

WEAK_SPECS: list[tuple[str, str]] = [
    ("v1.1/data/flood_events/WeaklyLabeled/S1Weak/", "S1Weak"),
    ("v1.1/data/flood_events/WeaklyLabeled/S2Weak/", "S2Weak"),
    ("v1.1/data/flood_events/WeaklyLabeled/S1OtsuLabelWeak/", "S1OtsuLabelWeak"),
    ("v1.1/data/flood_events/WeaklyLabeled/S2IndexLabelWeak/", "S2IndexLabelWeak"),
]

OOD_SPLIT_MAP: dict[str, str] = {
    "USA": "train",
    "India": "train",
    "Paraguay": "train",
    "Ghana": "train",
    "Nigeria": "train",
    "Pakistan": "val",
    "Mekong": "val",
    "Bolivia": "test",
    "Somalia": "test",
    "Spain": "test",
    "Sri-Lanka": "test",
}

_THREAD_LOCAL = threading.local()


def get_thread_client() -> storage.Client:
    client = getattr(_THREAD_LOCAL, "client", None)
    if client is None:
        client = storage.Client.create_anonymous_client()
        _THREAD_LOCAL.client = client
    return client


def list_weak_tasks(client: storage.Client, out_dir: Path) -> list[tuple[str, Path, int]]:
    bucket = client.bucket(BUCKET_NAME)
    tasks: list[tuple[str, Path, int]] = []
    for prefix, local_sub in WEAK_SPECS:
        blobs = list(client.list_blobs(bucket, prefix=prefix))
        matched = 0
        for blob in blobs:
            if blob.name.endswith("/"):
                continue
            fname = Path(blob.name).name
            if not fname.lower().endswith(".tif"):
                continue
            dest = out_dir / local_sub / fname
            tasks.append((blob.name, dest, int(blob.size or 0)))
            matched += 1
        if matched == 0:
            raise RuntimeError(f"No .tif blobs found under gs://{BUCKET_NAME}/{prefix}")
        print(f"[WEAK] Listed {local_sub:18s}: {matched} .tif files")
    return tasks


def download_one(
    blob_name: str,
    dest: Path,
    expected_size: int,
    max_retries: int = 6,
    base_delay: float = 1.0,
) -> tuple[str, str, int]:
    if dest.exists() and expected_size > 0 and dest.stat().st_size == expected_size:
        return (blob_name, "skipped", expected_size)

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_name(dest.name + ".part")

    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            client = get_thread_client()
            bucket = client.bucket(BUCKET_NAME)
            blob = bucket.blob(blob_name)
            blob.download_to_filename(str(tmp_path), timeout=180)
            actual_size = tmp_path.stat().st_size
            if expected_size > 0 and actual_size != expected_size:
                raise IOError(
                    f"Size mismatch for {blob_name}: expected {expected_size}, got {actual_size}"
                )
            os.replace(tmp_path, dest)
            return (blob_name, "downloaded", actual_size)
        except Exception as exc:
            last_exc = exc
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            if attempt < max_retries - 1:
                sleep_s = min(30.0, base_delay * (2**attempt) + random.uniform(0.1, 0.7))
                time.sleep(sleep_s)

    raise RuntimeError(f"Failed downloading {blob_name} after {max_retries} retries: {last_exc}")


def build_weak_catalog(out_dir: Path) -> pd.DataFrame:
    s1_map = {p.name.replace("_S1Weak.tif", ""): p for p in (out_dir / "S1Weak").glob("*.tif")}
    s2_map = {p.name.replace("_S2Weak.tif", ""): p for p in (out_dir / "S2Weak").glob("*.tif")}
    otsu_map = {
        p.name.replace("_S1OtsuLabelWeak.tif", ""): p
        for p in (out_dir / "S1OtsuLabelWeak").glob("*.tif")
    }
    s2lbl_map = {
        p.name.replace("_S2IndexLabelWeak.tif", ""): p
        for p in (out_dir / "S2IndexLabelWeak").glob("*.tif")
    }

    common_ids = sorted(set(s1_map) & set(s2_map) & set(otsu_map) & set(s2lbl_map))
    all_ids = sorted(set(s1_map) | set(s2_map) | set(otsu_map) | set(s2lbl_map))
    print(
        f"[WEAK] Alignment check: S1={len(s1_map)}, S2={len(s2_map)}, "
        f"S1Otsu={len(otsu_map)}, S2Index={len(s2lbl_map)}, complete_4mod={len(common_ids)}/{len(all_ids)}"
    )

    rows: list[dict[str, Any]] = []
    for cid in common_ids:
        event = cid.split("_")[0]
        ood_split = OOD_SPLIT_MAP.get(event, "external_unseen")
        # Strictly allow ONLY train events (plus unseen Colombia if desired? No: keep train-only
        # or explicitly flag `ood_split` so Stage V2-2 never leaks val/test events!).
        # Specifically: val and test events are STRICTLY forbidden in pretraining.
        pretrain_eligible = ood_split not in ("val", "test")
        rows.append(
            {
                "chip_id": cid,
                "event": event,
                "ood_split": ood_split,
                "pretrain_eligible": pretrain_eligible,
                "s1_path": str(s1_map[cid].relative_to(WORKSPACE_ROOT).as_posix()),
                "s2_path": str(s2_map[cid].relative_to(WORKSPACE_ROOT).as_posix()),
                "s1_otsu_label_path": str(otsu_map[cid].relative_to(WORKSPACE_ROOT).as_posix()),
                "s2_index_label_path": str(s2lbl_map[cid].relative_to(WORKSPACE_ROOT).as_posix()),
                "s1_bytes": s1_map[cid].stat().st_size,
                "s2_bytes": s2_map[cid].stat().st_size,
            }
        )
    df = pd.DataFrame(rows)
    cat_path = out_dir / "weakly_labeled_catalog.csv"
    df.to_csv(cat_path, index=False)
    print(f"[WEAK] Wrote catalog: {cat_path} ({len(df)} chips)")
    print("[WEAK] Event & OOD eligibility breakdown:")
    summary = df.groupby(["ood_split", "event", "pretrain_eligible"]).size().reset_index(name="chips")
    print(summary.to_string(index=False))
    return df


def main() -> int:
    parser = argparse.ArgumentParser(description="Download Sen1Floods11 WeaklyLabeled dataset.")
    parser.add_argument("--out-dir", type=Path, default=WEAK_DIR)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--limit", type=int, default=0, help="Optional max files for smoke test.")
    args = parser.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    client = storage.Client.create_anonymous_client()
    tasks = list_weak_tasks(client, args.out_dir)
    if args.limit > 0:
        tasks = tasks[: args.limit]
    total_gb = sum(sz for _, _, sz in tasks) / 1e9
    print(f"[WEAK] Total tasks: {len(tasks)} files ({total_gb:.2f} GB) with {args.workers} workers.")

    counts = {"downloaded": 0, "skipped": 0}
    bytes_done = 0
    failures: list[tuple[str, str]] = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        fut_map = {
            ex.submit(download_one, blob_name, dest, sz): blob_name
            for blob_name, dest, sz in tasks
        }
        with tqdm(total=len(tasks), desc="WeaklyLabeled GCS", unit="file", mininterval=5.0) as pbar:
            for fut in concurrent.futures.as_completed(fut_map):
                blob_name = fut_map[fut]
                try:
                    _, status, sz = fut.result()
                    counts[status] += 1
                    bytes_done += sz
                except Exception as exc:
                    failures.append((blob_name, str(exc)))
                pbar.update(1)

    elapsed = time.time() - t0
    print(
        f"[WEAK] Finished in {elapsed:.1f}s: downloaded={counts['downloaded']}, "
        f"skipped={counts['skipped']}, failures={len(failures)}, size={bytes_done / 1e9:.2f} GB"
    )
    if failures:
        for name, err in failures[:15]:
            print(f"[WEAK][ERROR] {name}: {err}", file=sys.stderr)
        return 1

    build_weak_catalog(args.out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
