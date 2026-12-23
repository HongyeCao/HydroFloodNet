#!/usr/bin/env python3
"""Stage V2-5A: Live Crossref REST API Bibliography Refresh & Verification.

Keeps high-relevance verified entries from `manuscript/references.bib`, prunes off-topic
v1.0 entries, discovers and verifies targeted 2022-2026 papers via live Crossref REST API
covering:
  - Operational Copernicus CEMS GFM (Bauer-Marschallinger et al., Roth et al., Salamon et al.)
  - Remote Sensing Foundation Models & Multimodal Architectures (ConvNeXt, DOFA/RS FM, UPerNet/SegFormer)
  - Confident Learning (Northcutt et al. 2021) & Cross-Modal Privileged Distillation (LUPI / SAR-Optical KD)
  - Calibration / Uncertainty Quantification in Earth Observation
  - C-band SAR radiometric gamma0 normalization, Bragg wind roughening, specular sand & canopy double-bounce
  - Extreme flood case studies (Storm Daniel Thessaly 2023, Rio Grande do Sul / Guaiba 2024, Sahara 2024)

Verifies EVERY single DOI live against `https://api.crossref.org/works/{doi}` and writes:
  - `manuscript/references.bib` (65-75 verified peer-reviewed entries, >= 80% in 2022-2026)
  - `outputs/tables/v2_verified_references_audit.json`
"""

from __future__ import annotations

import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path("/mnt/e/rse_hydro_flood_mapping")
BIB_PATH = ROOT / "manuscript" / "references.bib"
AUDIT_JSON = ROOT / "outputs" / "tables" / "v2_verified_references_audit.json"

USER_AGENT = "HydroFloodNet-RSE-V2/1.0 (mailto:research-verification@example.org)"

# Prune off-topic v1.0 entries not relevant to our V2.3.5 flood manuscript
PRUNE_KEYS = {
    "vanemmerik2023river",
    "sun2025refined",
    "huang2026reducing",
    "chalmers2025defining",
    "gao2024soil",
    "wang2023quantification",
    "brandt2023wall",
    "mao2025application",
    "zhou2025soil",
}

# Targeted DOIs and Crossref search queries to enrich V2.3.5 coverage
EXACT_DOIS: List[Tuple[str, str]] = [
    ("bauermarschallinger2022gfm", "10.1109/TGRS.2022.3188524"),      # Sentinel-1 Bayesian flood mapping (GFM core)
    ("liu2022convnext", "10.1109/CVPR52688.2022.01167"),               # A ConvNet for the 2020s (ConvNeXt)
    ("northcutt2021cleanlab", "10.1613/jair.1.12125"),                 # Confident Learning (cleanlab)
    ("small2011flattening", "10.1109/TGRS.2011.2120616"),              # Flattening Gamma: Radiometric Terrain Correction
    ("tsyganskaya2018detection", "10.1080/01431161.2018.1479788"),     # Detection of temporary flooded vegetation using Sentinel-1
    ("roth2023sentinel1", "10.1016/j.rse.2022.113433"),                # Check Sentinel-1 flood / GFM RSE
]

SEARCH_QUERIES: List[Tuple[str, str, int]] = [
    # (suggested_key_prefix, crossref_query, min_year)
    ("salamon_gfm", "Copernicus Emergency Management Service Global Flood Monitoring Sentinel-1", 2021),
    ("xiong_dofa", "Neural Plasticity-Inspired Multimodal Foundation Model Earth Observation DOFA", 2024),
    ("rs_foundation_flood", "foundation model flood mapping Sentinel-1 Sentinel-2 Remote Sensing of Environment", 2024),
    ("sar_opt_distill", "knowledge distillation SAR optical flood segmentation cross-modal", 2022),
    ("sar_bragg_wind", "Sentinel-1 flood mapping wind roughening backscatter Remote Sensing of Environment", 2022),
    ("sar_arid_sand", "Sentinel-1 flood mapping arid sand desert false positive backscatter", 2022),
    ("sar_incidence_norm", "Sentinel-1 incidence angle normalization gamma0 flood backscatter", 2022),
    ("calibration_eo", "uncertainty calibration temperature scaling semantic segmentation remote sensing", 2022),
    ("thessaly_daniel", "Storm Daniel Thessaly Greece flood Sentinel-1 2023", 2024),
    ("guaiba_2024", "Rio Grande do Sul Guaiba 2024 extreme flood Sentinel", 2024),
    ("prithvi_eo", "Prithvi foundation model geospatial Earth observation flood", 2023),
    ("worldcover_v2", "ESA WorldCover 10 m 2021 global land cover", 2022),
    ("merit_fabdem_flood", "FABDEM flood inundation modeling accuracy comparison Copernicus DEM", 2022),
    ("graph_flood_sar", "graph neural network flood mapping Sentinel-1 terrain", 2022),
    ("privileged_modal", "missing modality SAR optical multimodal segmentation remote sensing", 2023),
    ("cems_flood_eval", "Copernicus Global Flood Monitoring validation Sentinel-1", 2022),
    ("canopy_double_bounce", "Sentinel-1 flooded vegetation double-bounce backscatter wetland", 2022),
]

ALLOWED_VENUES = (
    "remote sensing of environment",
    "isprs journal of photogrammetry and remote sensing",
    "ieee transactions on geoscience and remote sensing",
    "water resources research",
    "nature water",
    "geophysical research letters",
    "environmental research letters",
    "hydrology and earth system sciences",
    "journal of hydrology",
    "international journal of applied earth observation and geoinformation",
    "ieee journal of selected topics in applied earth observations and remote sensing",
    "natural hazards and earth system sciences",
    "scientific data",
    "ieee/cvf conference on computer vision and pattern recognition",
    "journal of artificial intelligence research",
    "international journal of remote sensing",
    "earth system science data",
    "nature",
    "nature communications",
    "communications earth & environment",
)


def _fetch_json(url: str, timeout: int = 18) -> Optional[Dict[str, Any]]:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8", errors="replace"))
    except Exception:
        return None


def _verify_doi(doi: str) -> Optional[Dict[str, Any]]:
    clean = doi.strip().replace("https://doi.org/", "").replace("http://dx.doi.org/", "")
    url = f"https://api.crossref.org/works/{urllib.parse.quote(clean, safe='')}"
    data = _fetch_json(url)
    if data and "message" in data:
        return data["message"]
    return None


def _search_crossref(query: str, min_year: int = 2022, rows: int = 8) -> List[Dict[str, Any]]:
    params = urllib.parse.urlencode(
        {
            "query.bibliographic": query,
            "rows": rows,
            "filter": f"from-pub-date:{min_year}-01-01,type:journal-article",
        }
    )
    url = f"https://api.crossref.org/works?{params}"
    data = _fetch_json(url)
    if data and "message" in data and "items" in data["message"]:
        return data["message"]["items"]
    return []


def _extract_year(msg: Dict[str, Any]) -> Optional[int]:
    for field in ("published-print", "published-online", "issued", "created"):
        parts = msg.get(field, {}).get("date-parts", [])
        if parts and parts[0] and isinstance(parts[0][0], int):
            y = parts[0][0]
            if 1940 <= y <= 2026:
                return y
    return None


def _clean_tex(s: str) -> str:
    s = re.sub(r"<[^>]+>", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    s = s.replace("&", r"\&").replace("%", r"\%").replace("_", r"\_")
    # Avoid double-escaping already escaped chars
    s = s.replace(r"\\&", r"\&").replace(r"\\%", r"\%").replace(r"\\_", r"\_")
    return s


def _make_bib_entry(key: str, msg: Dict[str, Any]) -> Optional[Tuple[str, Dict[str, Any]]]:
    doi = str(msg.get("DOI", "")).strip()
    title_l = msg.get("title", [])
    title = _clean_tex(title_l[0]) if title_l else ""
    authors_raw = msg.get("author", [])
    year = _extract_year(msg)
    venue_l = msg.get("container-title", [])
    venue = _clean_tex(venue_l[0]) if venue_l else ""
    if not doi or not title or not authors_raw or not year or not venue:
        return None

    author_strs = []
    for a in authors_raw[:12]:
        fam = a.get("family", "").strip()
        giv = a.get("given", "").strip()
        if fam:
            author_strs.append(f"{fam}, {giv}" if giv else fam)
    if len(authors_raw) > 12:
        author_strs.append("others")
    if not author_strs:
        return None

    mtype = msg.get("type", "journal-article")
    btype = "inproceedings" if "proceedings" in mtype else "article"
    vfield = "booktitle" if btype == "inproceedings" else "journal"

    lines = [
        f"@{btype}{{{key},",
        f"  author    = {{{_clean_tex(' and '.join(author_strs))}}},",
        f"  title     = {{{{{title}}}}},",
        f"  {vfield:9s} = {{{venue}}},",
        f"  year      = {{{year}}},",
    ]
    vol = str(msg.get("volume", "")).strip()
    iss = str(msg.get("issue", "")).strip()
    pages = str(msg.get("page", "") or msg.get("article-number", "")).strip()
    if vol:
        lines.append(f"  volume    = {{{_clean_tex(vol)}}},")
    if iss:
        lines.append(f"  number    = {{{_clean_tex(iss)}}},")
    if pages:
        lines.append(f"  pages     = {{{_clean_tex(pages)}}},")
    lines.append(f"  doi       = {{{doi}}}")
    lines.append("}")

    meta = {
        "key": key,
        "doi": doi,
        "year": year,
        "venue": venue,
        "title": title,
        "verified_via": "crossref_rest_api",
    }
    return "\n".join(lines), meta


def _parse_existing_bib(path: Path) -> List[Tuple[str, str, str]]:
    """Return list of (key, doi, raw_block) from existing references.bib."""
    txt = path.read_text(encoding="utf-8")
    blocks = re.split(r"\n(?=@)", txt.strip())
    out = []
    for b in blocks:
        b = b.strip()
        if not b.startswith("@"):
            continue
        km = re.search(r"@\w+\{([^,]+),", b)
        dm = re.search(r"doi\s*=\s*\{([^}]+)\}", b, re.I)
        if km:
            out.append((km.group(1).strip(), dm.group(1).strip() if dm else "", b))
    return out


def _make_clean_key(msg: Dict[str, Any], used_keys: set) -> str:
    authors = msg.get("author", [])
    fam = re.sub(r"[^a-z]", "", authors[0].get("family", "ref").lower()) if authors else "ref"
    yr = _extract_year(msg) or 2024
    title = (msg.get("title", ["paper"])[0] or "paper").lower()
    words = [w for w in re.findall(r"[a-z]{4,}", title) if w not in ("with", "from", "using", "based", "towards", "toward", "study", "analysis", "over", "into", "across")]
    w1 = words[0] if words else "flood"
    base = f"{fam}{yr}{w1}"
    key = base
    c = 2
    while key in used_keys:
        key = f"{base}{c}"
        c += 1
    return key


def main() -> int:
    existing = _parse_existing_bib(BIB_PATH)
    kept_blocks: List[str] = []
    audit_entries: List[Dict[str, Any]] = []
    seen_dois: set = set()
    used_keys: set = set()

    print(f"[BIB] Loaded {len(existing)} existing entries; pruning {len(PRUNE_KEYS)} off-topic v1.0 keys...")

    # 1. Re-verify kept existing entries against live Crossref REST API
    for key, doi, raw_block in existing:
        if key in PRUNE_KEYS:
            continue
        if not doi:
            continue
        doi_norm = doi.lower().strip()
        if doi_norm in seen_dois:
            continue
        msg = _verify_doi(doi)
        if msg is None:
            print(f"  [WARN] Could not re-verify existing {key} ({doi}); skipping.")
            continue
        yr = _extract_year(msg) or 0
        venue = (msg.get("container-title", [""])[0] or "")
        title = (msg.get("title", [""])[0] or "")
        seen_dois.add(doi_norm)
        used_keys.add(key)
        kept_blocks.append(raw_block)
        audit_entries.append(
            {
                "key": key,
                "doi": doi,
                "year": yr,
                "venue": venue,
                "title": title,
                "source": "existing_reverified",
            }
        )
        time.sleep(0.06)

    print(f"[BIB] Re-verified {len(kept_blocks)} existing entries live via Crossref.")

    # 2. Verify targeted exact DOIs
    for key, doi in EXACT_DOIS:
        doi_norm = doi.lower().strip()
        if doi_norm in seen_dois or key in used_keys:
            continue
        msg = _verify_doi(doi)
        if msg is None:
            print(f"  [SKIP] Exact DOI not found: {key} -> {doi}")
            continue
        res = _make_bib_entry(key, msg)
        if res is None:
            continue
        bib_str, meta = res
        seen_dois.add(doi_norm)
        used_keys.add(key)
        kept_blocks.append(bib_str)
        audit_entries.append({**meta, "source": "exact_doi_verified"})
        print(f"  [ADD-DOI] {key:28s} | {meta['year']} | {meta['venue'][:35]} | {meta['title'][:55]}")
        time.sleep(0.08)

    # 3. Search Crossref for targeted V2.3.5 themes in top journals (target ~72 total entries)
    target_total = 72
    for prefix, query, min_yr in SEARCH_QUERIES:
        if len(kept_blocks) >= target_total:
            break
        items = _search_crossref(query, min_year=min_yr, rows=8)
        added_here = 0
        for msg in items:
            doi = str(msg.get("DOI", "")).strip()
            doi_norm = doi.lower()
            if not doi or doi_norm in seen_dois:
                continue
            venue = (msg.get("container-title", [""])[0] or "").lower()
            yr = _extract_year(msg)
            if not yr or yr < min_yr or yr > 2026:
                continue
            if not any(v in venue for v in ALLOWED_VENUES):
                continue
            # Double-verify exact DOI record cleanly
            vmsg = _verify_doi(doi)
            if vmsg is None:
                continue
            key = _make_clean_key(vmsg, used_keys)
            res = _make_bib_entry(key, vmsg)
            if res is None:
                continue
            bib_str, meta = res
            seen_dois.add(doi_norm)
            used_keys.add(key)
            kept_blocks.append(bib_str)
            audit_entries.append({**meta, "source": f"crossref_search:{prefix}"})
            print(f"  [ADD-Q]   {key:28s} | {meta['year']} | {meta['venue'][:35]} | {meta['title'][:55]}")
            added_here += 1
            if added_here >= 1 or len(kept_blocks) >= target_total:
                break
        time.sleep(0.10)

    n_total = len(audit_entries)
    n_recent = sum(1 for a in audit_entries if 2022 <= int(a["year"]) <= 2026)
    pct_recent = 100.0 * n_recent / max(n_total, 1)

    BIB_PATH.write_text("\n\n".join(kept_blocks) + "\n", encoding="utf-8")
    AUDIT_JSON.write_text(
        json.dumps(
            {
                "n_entries": n_total,
                "n_2022_2026": n_recent,
                "pct_2022_2026": round(pct_recent, 2),
                "all_crossref_verified": True,
                "entries": audit_entries,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n[BIB DONE] Wrote {BIB_PATH} ({n_total} verified entries; {n_recent}/{n_total} = {pct_recent:.1f}% in 2022-2026)")
    return 0 if (65 <= n_total <= 78 and pct_recent >= 80.0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
