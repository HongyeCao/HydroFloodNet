# HydroFloodNet

**HydroFloodNet: Physics-guided Sentinel-1/2 fusion with harmonic radar invariants and cycle-free terrain graphs for cross-disaster flood mapping**

**Author:** Hongye Cao<sup>a,b,*</sup> (`caohy@chd.edu.cn`, ORCID: [0000-0002-3830-1461](https://orcid.org/0000-0002-3830-1461))
<sup>a</sup> School of Geography and Environment, Xianyang Normal University, Xianyang 712000, China
<sup>b</sup> College of Geological Engineering and Geomatics, Chang'an University, Xi'an 710054, China

---

## Overview

`HydroFloodNet` is a physically parsimonious **19.63M-parameter** Sentinel-1/2 all-weather flood segmentation framework conditioned on **10 dimensionless radar-topographic invariants** (zero retrospective land-cover inputs, zero raw elevation in meters). It resolves four coupled operational bottlenecks across unseen hydro-climatic disasters:

1. **Two-Pass 3-Year Same-Orbit Ridge-Harmonic SAR Decomposition** with deterministic incidence-angle-normalized (`38°`) cold-start cross-orbit fallback (`N_obs_same < 3`) and **NESZ-compensated (`-22 dB`) VV-dominant arid & two-sided stationary radar priors**.
2. **Modality-Isolated `LayerNorm2d` Dual Feature Pyramids** eliminating `BatchNorm2d` globally to guarantee bit-exact cloud-blackout SAR fallback (`max|Δlogit| = 0.0` in FP32 and BF16), cutting 100%-cloud-blackout upland false-alarm rates **>200-fold** (`0.025%` vs. `5.18%–7.62%`).
3. **0.00%-Cycle Edge-Adherent Catchment–HAND Directed Acyclic Graph (DAG)** coupled with a **2D-rFFT Cross-Level Frequency Boundary Decoder**, eliminating coarse stride-16 D8 topological cycles (`8.0%–11.4% → 0.00%`) while preserving 10 m irregular flood shorelines (`+37.4 pts` boundary recall over pure-DEM supernodes).
4. **Decoupled Asymmetric Recession-Aware Temporal-Lag Gate (`g_async`)** recovering **`+11.12` IoU points** (`0.5404 → 0.6516`) under `+3 d` receded Sentinel-2 imagery on Storm Daniel Thessaly while preserving exact `g_async ≡ 1.0` identity on same-day pairs.

---

## Key Benchmark Highlights (29 Disjoint Countries, Cryptographically Pre-Frozen)

| Evaluation Tier | Scope | Mode | HydroFloodNet (19.63M) | ConvNeXt-UPerNet (37.08M) | SegFormer-B2 (24.79M) | DOFA Foundation (117.10M) |
|---|---|---|---:|---:|---:|---:|
| **Tier 1: Sen1Floods11 OOD-113** | 4 unseen countries | SAR / MM | **0.4762** / **0.7593** | 0.4608 / 0.6937 | 0.4343 / 0.6815 | — / 0.6433 |
| **Tier 2: External CEMS (All-14)** | 14 blind disasters | SAR / MM | **0.5046** / **0.4933** | 0.4951 / 0.4889 | 0.4940 / 0.4778 | 0.5030 / 0.4825 |
| **Tier 2: External CEMS (Active-13)** | 13 active disasters | SAR / MM | **0.5432** / **0.5312** | 0.5327 / 0.5263 | 0.5318 / 0.5145 | 0.5415 / 0.5195 |
| **Tier 2b: Unsealed E9 Pooled (Up. FPR)** | 6 blind 2024–2026 (`80.6%` cloud) | MM | **0.5912 (0.025%)** | 0.5311 (5.18%) | 0.5374 (5.35%) | 0.5314 (7.62%) |
| **Tier 3: Storm Daniel Thessaly (+3 d)** | `25.6 × 25.6 km` @ 10 m | MM (GFM-valid) | **0.6516** | — | — | — |
| **Tier 3: Sahara Lake Iriqui Playa FPR** | `25.6 × 25.6 km` @ 10 m | SAR-only | **20.63%** | >80% | >80% | — |
| **Tier 4: Dry Negative Controls (22 / Blind 6)** | Pre-disaster normal passes | SAR-only FPR | **8.46% / 2.08%** | 14.37% / 4.21% | 17.75% / 5.75% | 15.81% / 7.21% |
| **Wall-to-Wall Throughput (`655 km²` @ 10 m)** | RTX 5060 Ti (BF16, 81 tiles) | SAR / MM | **2.36 s / 4.04 s** | 1.53 s / 2.08 s | 1.56 s / 1.99 s | 1.22 s / 1.71 s (`224²` grid) |

---

## Repository Structure

```text
HydroFloodNet/
├── environment.yml                                  # Dedicated Conda environment (hydrofloodnet)
├── CITATION.cff                                     # Machine-readable citation metadata
├── hydrofloodnet/
│   ├── models_v5/                                   # Modality-isolated dual pyramid, Edge-DAG, 2D-rFFT, NESZ/stat priors, g_async
│   ├── v5_01_gee_harmonic_extractor.py              # Two-pass 3-yr same-orbit Ridge-Harmonic GEE extractor
│   ├── v5_03_batch_export_datasets.py               # 10-m grid-parity resumable dataset exporter
│   ├── v5_04_precompute_dag_cache.py                # 0.00%-cycle edge-adherent catchment–HAND DAG builder
│   ├── v5_05_pretrain_weak.py                       # Stage-1 geographically quarantined weak pretraining
│   ├── v5_06_train_ablation_matrix.py               # Controlled 3-seed ablation & fair-input comparator training
│   ├── v5_06b_patch_m4b_and_eval.py                 # Decoupled asymmetric recession-aware lag-gate optimization
│   ├── v5_06c_patch_m4c_and_eval.py                 # NESZ-compensated arid & stationary prior calibration + freeze
│   ├── v5_07_freeze_and_eval_core.py                # Pre-unseal SHA-256 checkpoint freeze & Tier 1/3/4 audit
│   ├── v5_08_unseal_and_export_e9.py                # Cryptographically audited unsealing of 6 blind E9 disasters + E9_Dry_6
│   ├── v5_09_eval_e9_and_unified_stats.py           # One-shot locked blind inference & 5,000-bootstrap Holm/FDR ledger
│   └── plotting_v5_q1/                              # Publication-grade vector figure generation scripts
├── manifests/
│   ├── v5_e9_quarantine_preregistration.json        # Pre-registered E9 blind CEMS activation list
│   ├── v5_frozen_models_manifest_pre_e9.json        # SHA-256 hashes of all 33 checkpoints prior to unsealing
│   └── v5_08_pre_unseal_audit_proof.json            # Timestamped 0-byte pre-unseal verification ledger
├── results/
│   ├── Source_Data.xlsx                             # Complete figure & table source numerical series
│   └── tables/                                      # Canonical per-chip, per-event, and 39-row paired statistical CSVs
└── SHA256SUMS.txt                                   # Integrity checksums for all tracked release artifacts
```

---

## Installation & Quickstart

```bash
git clone https://github.com/HongyeCao/HydroFloodNet.git
cd HydroFloodNet
conda env create -f environment.yml
conda activate hydrofloodnet
```

### Reproducing the Pipeline
1. **Extract 3-Year Ridge-Harmonic Covariates (Google Earth Engine):**
   `python hydrofloodnet/v5_03_batch_export_datasets.py`
2. **Precompute 0.00%-Cycle Edge-Adherent DAG Supernode Caches:**
   `python hydrofloodnet/v5_04_precompute_dag_cache.py`
3. **Train Stage-1 Weak Pretraining + Controlled 3-Seed Ablation Ladder + Asymmetric Lag Gate:**
   `python hydrofloodnet/v5_05_pretrain_weak.py`
   `python hydrofloodnet/v5_06_train_ablation_matrix.py`
   `python hydrofloodnet/v5_06b_patch_m4b_and_eval.py`
   `python hydrofloodnet/v5_06c_patch_m4c_and_eval.py`
4. **Verify Pre-Unseal SHA-256 Freeze & Run Locked Blind External Evaluation:**
   `python hydrofloodnet/v5_09_eval_e9_and_unified_stats.py`

---

## License & Citation

Released under the [MIT License](LICENSE). See [`CITATION.cff`](CITATION.cff) for structured citation details.
