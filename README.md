Leakage-audited, out-of-distribution (OOD) benchmark comparing tabular (XGBoost/RF on Zeo++ + RDKit + TF-IDF) and 3D periodic crystal-graph neural networks (`MOF_CGCNN`, `MOF_GINE`, `MOF_Transformer`) for MOF gravimetric surface area (`surface_area_m2g`) prediction.
- **Source:** Curated MOFdb subset (`N = 127,631` unique structures after `StructureMatcher` deduplication; 5,493 exact duplicates removed, 6,169 polymorphs retained).
- **Frozen OOD Splits:** `mofid_core`, `topology_OOD` (120 unseen nets), `metal_OOD`, and `source_hMOF->tobmof`.

## Key Results
| Split | Model | R² | RMSE (m²/g) | MAE (m²/g) |
| :--- | :--- | :---: | :---: | :---: |
| `mofid_core` (5-fold CV) | `XGB_Zeo+++Chem+RDKit` | `0.9802 ± 0.0005` | `271.98 ± 3.32` | `190.52 ± 1.30` |
| `mofid_core` (5-fold CV) | `XGB_Chem_TFIDF+RDKit` | `0.5398 ± 0.0031` | `1311.62 ± 3.67` | `1051.27 ± 3.68` |
| `topology_OOD` | `MOF_GINE` | `0.9689` | `451.70` | `327.98` |
| `source_hMOF->tobmof` | `MOF_GINE` | `0.4626` | `1496.67` | `1273.26` |

## Data Quality Note
The top-5 tail errors (`hMOF-5056558`, `5056568`, `5056572`, `5056561`, `5056584`) are upstream `hMOF` records with `surface_area_m2g = 0.0` despite `void_fraction = 0.82–0.92` and `PLD = 10.75–19.75 Å` (failed upstream Zeo++ calculations).
## Citation
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25748411.svg)](https://doi.org/10.5281/zenodo.25748411)

Sherikar, S. P. (2026). *Project DENOTION: Leakage-Audited OOD Benchmarking of Tabular and 3D Crystal-Graph Models for MOF Surface Area* (v1.0.0). Zenodo. https://doi.org/10.5281/zenodo.25748411
