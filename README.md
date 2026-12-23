# HydroFloodNet: Observation-Reliability-Gated Hydro-Terrain Graph Learning

Official code, cryptographic freeze manifest, evaluation ledgers, and 35-sheet Source Data for:

> **Observation-reliability-gated hydro-terrain graph learning for cross-event flood mapping with Sentinel-1 and Sentinel-2**  
> Hongye Cao (ORCID: 0009-0005-9729-1207; caohy@chd.edu.cn)  
> School of Geography and Environment, Xianyang Normal University; College of Geological Engineering and Geomatics, Chang'an University

## Contents
- `configs/`: Experiment & data YAML configurations.
- `scripts/models_v2/`: PyTorch implementation of `HydroFloodNet` (LayerNorm2d dual-stream encoders, microwave specular-sand gate, privileged optical LUPI distillation, single-zero initialized $U_{\mathrm{obs}}$-gated multi-scale terrain-potential graph, and coastal-flat stability masking).
- `scripts/v4_*.py` & `scripts/v2_*.py`: End-to-end training, cryptographic checkpoint freeze (`v4_3_frozen_models_manifest.json`), controlled H1/H2 ablations (`E2`–`E6`), locked external CEMS blind validation (`E7`), multi-year 3-yr harmonic arid SAR resolution & dual-domain W2W audit (`E8`), empirical 81-tile latency benchmark, unified statistical engine, table/macro exporter, and automated parity/prose linters.
- `scripts/plotting_v4/`: Nature/NPG publication cartography & analytical figure renderers (29 vector PDFs: 16 Main + 12 SI + 1 Graphical Abstract).
- `outputs/tables/`: Master statistical ledger (`v4_3_master_stats_ledger.csv`), 31-test multiplicity ledger (`v4_3_hypothesis_tests.csv`), frozen checkpoint SHA-256 manifest, print QC report, zero-drift parity audit, and 35-sheet `Source_Data.xlsx`.
- `tests/`: Automated unit and integrity tests (`pytest`).

## Funding
Supported by the Shaanxi Provincial Science and Technology Program (Grant Nos. 2025ZC-KJXX-150, 2026SF-YBXM-754) and institutional research funds (Grant No. ZDZX2025-04).
