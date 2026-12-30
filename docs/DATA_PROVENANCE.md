# Data Provenance & Harmonization Protocol (Project DENOTION v1.1.0)

**Target Journal:** ACS *Journal of Chemical Information and Modeling* (JCIM) — Research Data Policy Level 2  
**Repository / Tag:** `https://github.com/rudra6363/DENOTION` (`v1.1.0`, commit `eab54c4`)  
**Archive DOI:** `10.5281/zenodo.25753219`  
**Audit & Generation Date:** 2026-12-29

---

## 1. Upstream Sources & Scope (Hypothetical vs. Experimental)

All structures in the canonical DENOTION v1.1.0 dataset are **computationally generated (hypothetical)** MOFs; no experimental CoRE MOF structures are included in the canonical deduplicated benchmark.

| Source | Role | Canonical Kept MOFs | Share | `surface_area_m2g` | `co2_uptake_2p5bar` |
| --- | --- | ---: | ---: | ---: | ---: |
| **hMOF** | Hypothetical MOFs | 114,711 | 89.9% | 100.0% non-null | 100.0% non-null (114,711 / 114,711) |
| **ToBMOF** (`tobmof`) | Hypothetical MOFs | 12,920 | 10.1% | 100.0% non-null | 0.0% non-null (0 / 12,920) |
| **Total** | Canonical Deduplicated | **127,631** | **100.0%** | **100.0%** | **89.9% (114,711 / 127,631)** |

*Upstream access dates & original database release tags should be verified against your raw download logs before final submission if not recorded in `README.md`.*

---

## 2. Structural Deduplication Protocol

Deduplication was executed with `scripts/dedup_mofs.py` (full tolerance log in `docs/DEDUPLICATION_TOLERANCE_LOG.md`; cluster mapping in `results/duplicate_cluster_map.csv`):

- **Input entries:** 133,124
- **Kept unique entries:** 127,631
- **Duplicates removed:** 5,493
- **Multi-entry buckets:** 6,064 (of which **4,879** are polymorph buckets with ≥ 2 distinct kept structures)
- **Grouping key:** `mofid_core = mofid.split(";")[0].strip()`, hashed via `chem_hash = md5(mofid_core)[:16]`
- **Matching parameters:** `pymatgen.analysis.structure_matcher.StructureMatcher(ltol=0.2, stol=0.3, angle_tol=5, primitive_cell=True, scale=True)`

---

## 3. Target Harmonization & Missingness Audit

1. **Geometric Targets (`canonical_dedup.parquet`, 127,631 × 14):**
   - `surface_area_m2g`, `void_fraction`, `pld`, and `lcd` are **100.0% non-null** across both hMOF and ToBMOF.
2. **Chemical Adsorption Target (`canonical_dedup_co2.parquet`, 127,631 × 15):**
   - Local audit across 17 CSV/Parquet files confirmed **`co2_uptake_2p5bar`** is the only populated adsorption target (`co2_uptake_1bar` is 0.0% non-null; no CH₄, N₂, H₂, or Henry constant columns present).
   - Direct join from `co2_uptake_master.parquet` on `mof_id == name` yielded 0 hits; values were harmonized via `mof_ml_co2_ready.parquet` (192,742 rows, 168,256 unique `mof_id`, 32,648 duplicate rows, **0 conflicting CO₂ values**).
   - Summary stats on non-null hMOF rows (`N = 114,711`): min `0.00`, 25% `67.44`, median `105.56`, mean `113.05`, 75% `152.90`, max `517.06`, std `61.07`.
3. **Leakage Prevention:**
   - `surface_area_m2g` is **strictly excluded** from all CO₂ uptake model feature matrices.
   - Feature standardization for neural fusion models (`Hybrid 3D GINE + Chem+ 45`) is fit on the training split only.

---

## 4. Frozen Splits & Integrity Checksums

All benchmarks evaluate on the exact same frozen splits verified by `evaluate_denotion.py` against `splits_checksums.sha256` (6/6 `[OK]`):

| Split File | GSA Train / Test | CO₂ Train / Test | Notes |
| --- | ---: | ---: | --- |
| `split_group_mofid.parquet` | 102,053 / 25,578 | 91,732 / 22,979 | Grouped by `mofid_core` |
| `split_ood_topology.parquet` | 112,011 / 15,620 | 107,714 / 6,997 | Unseen topology OOD |
| `split_ood_metal.parquet` | 126,638 / 993 | 114,711 / 0 | Test rows in `tobmof` lack CO₂ |
| `split_ood_source.parquet` | 114,711 / 12,920 | 114,711 / 0 | `hMOF → tobmof`; target lacks CO₂ |

SHA-256 verification prefixes recorded in `splits_checksums.sha256`:
- `canonical_dedup.parquet`: `f79e992dabf7...`
- `canonical_dedup_co2.parquet`: `0fa2734764b1...`
- `split_group_mofid.parquet`: `825b77541037...`
- `split_ood_topology.parquet`: `3131f1fd560c...`
- `split_ood_metal.parquet`: `558ae9e4f7d9...`
- `split_ood_source.parquet`: `6d39048ab24c...`

---

## 5. Featurization Artifacts

- **RDKit 14-feature cache:** `hmof_co2_rdkit_features.parquet` (114,678 / 114,711 SMILES parsed OK)
- **Chem+ 45-feature cache:** `hmof_co2_chemplus_features.parquet` (shape `114,711 × 54`; 45 modeling features, excluding `surface_area_m2g`)

> **Target unit verification (raw `hMOF-10`, isotherm `5105131`):** `co2_uptake_2p5bar` is simulated CO₂ uptake in **`cm³(STP)/g`** at **2.5 bar and 298 K** (`UFF` framework / `TraPPE` CO₂ force field; `mofdb_version: dc8a0295db`; DOI `10.1039/C2EE23201D`).
