# Results and Discussion (Draft — Project DENOTION v3.0)

## 1. Structural Deduplication and Leakage Tax on Gravimetric Surface Area

Applying `StructureMatcher(ltol=0.2, stol=0.3, angle_tol=5, primitive_cell=True, scale=True)` inside chemically grouped `mofid_core` buckets reduced 133,124 input entries to **127,631 unique MOFs** (114,711 hMOF [89.9%] and 12,920 ToBMOF [10.1%]), removing 5,493 near-duplicates while preserving **4,879 polymorph buckets** containing ≥2 distinct structures (`docs/DEDUPLICATION_TOLERANCE_LOG.md`, `results/duplicate_cluster_map.csv`).

Using an XGBoost baseline trained strictly on three geometric pore descriptors (`void_fraction`, `pld`, `lcd`) for gravimetric surface area (GSA, `surface_area_m2g`), moving from raw random 80/20 (`R² = 0.9060`, RMSE `594.56` m²/g) to deduplicated random (`R² = 0.8947`, Δ`R² = −0.0113`), `mofid_core`-grouped (`R² = 0.8949`, Δ`R² = −0.0111`), and unseen-metal (`R² = 0.8700`, Δ`R² = −0.0360`) splits produced modest degradation. On **cross-source transfer (`hMOF → ToBMOF`)**, however, XGBoost collapsed to **`R² = 0.2549` (Δ`R² = −0.6511`, RMSE `1762.27` m²/g)**, while 3D GINE partially recovered to `R² = 0.4626` (vs. `0.3853` MOF_Transformer, `0.2464` CGCNN). Unseen-topology GSA remained deceptively high (`0.9165` XGBoost; `0.9672–0.9689` 3D GNNs), confirming that geometry-dominated GSA understates chemical OOD failure (**Figure 1**).

## 2. Geometric vs. Chemical OOD Contrast: CO₂ Uptake @ 2.5 bar

We harmonized `co2_uptake_2p5bar` onto all **114,711 hMOF structures** (ToBMOF lacks CO₂ labels; `surface_area_m2g` was **strictly excluded** from all CO₂ features) and evaluated the full model ladder across frozen splits (`evaluate_denotion.py`, `splits_checksums.sha256`):

| Model | Representation | `split_group_mofid` (R² / RMSE / MAE) | `split_ood_topology` (R² / RMSE / MAE) |
| --- | --- | --- | --- |
| XGBoost (`pore_only_3`) | 3 pore | 0.5825 / 39.25 / 28.85 | 0.5982 / 35.07 / 24.55 |
| 3D CGCNN (15 epochs) | 3D graph | 0.8075 / 26.65 / 18.13 | 0.6513 / 32.67 / 24.94 |
| 3D GINE (15 epochs) | 3D graph | 0.8143 / 26.18 / 17.73 | 0.6838 / 31.11 / 23.52 |
| XGBoost (`14-feat`) | Pore + phys + RDKit | 0.9364 / 15.31 / 10.93 | 0.8656 / 20.29 / 14.14 |
| XGBoost (`chemplus_45`) | Pore + metal + CO₂-philic | 0.9584 / 12.38 / 8.78 | 0.8854 / 18.73 / 12.84 |
| **Hybrid 3D GINE + Chem+ 45** | **3D graph + 45 chem** | **0.9655 / 11.28 / 7.96** | **0.9052 / 17.03 / 11.70** |

The **Hybrid 3D GINE + Chem+ 45** fusion architecture (checkpoints archived in `models/` with `SHA256SUMS.txt`) outperformed every single-modality baseline on both grouped (`R² = 0.9655`) and unseen-topology OOD (`R² = 0.9052`), reducing RMSE by **51.4%** relative to pore-only XGBoost on unseen topologies. Top topology-OOD importance drivers included `vol_per_atom` (`0.1887`), `void_fraction` (`0.1063`), `fg_halogen` (`0.0816`), `metal_EN` (`0.0442`), and `fg_carbonyl` (`0.0438`).

## 3. Uncertainty Quantification, Failure Atlas & Design Rules

Cross-model disagreement across XGBoost (`14-feat`), 3D CGCNN, and 3D GINE tracked real OOD error far better than single-model variance: on `split_ood_topology` (`N = 6,997`), Spearman `ρ = 0.3358` (`p = 5.03e−184`, Pearson `r = 0.4285`) versus `ρ = 0.0728` for XGBoost alone (**Figure 2**). The worst 5% tail-error cluster (`N = 350`, `abs error ≥ 48.38`) exhibited systematically higher uptake (`163.03` vs. `104.61`), molecular weight (`484.39` vs. `358.38`), `NumAromaticRings` (`3.97` vs. `1.71`), and disagreement (`23.39` vs. `11.80`).

For GSA across all 127,631 MOFs (`results/task8_design_rules.txt`), void fraction partitioned capacity cleanly from `86.5` m²/g (`VF 0.0–0.3`) to `5,492.3` m²/g (`VF 0.85–1.0`). Top-5% high-SA MOFs (`SA ≥ 6,123.0` m²/g, `n = 6,383`) occupied an ultra-light regime (median `VF = 0.950`, `PLD = 21.70 Å`, `density = 0.136 g/cm³`), whereas ultra-light structures (`density < 0.5 g/cm³`, `n = 33,817`) averaged `5,324.3` m²/g (max `9,810.0` m²/g).

## 4. Inverse Screening & Multi-Metal De-Novo MOF Generation (v2.0–v3.0)

Beyond forward benchmarking, DENOTION exposes two interactive FastAPI endpoints (`portal/app.py`): **`POST /recommend`** (`scripts/recommend_mofs.py`) for multi-objective retrieval paired with chemistry-matched reticular synthesis templates, and **`POST /generate`** (`scripts/denovo_ga_mofs.py`) for property-conditioned de-novo MOF generation via a Genetic Algorithm over clean `mofid_core` SBUs (`len ≤ 35`), RDKit-valid coordinating linkers, and valid topologies.

Across 15 generations (pop=160), best predicted CO₂@2.5 bar improved from **`212.51` to `381.82`** (mean top-20: **`174.94 → 374.49`**, **Figure 3A**). Enforcing balanced per-metal selection and strictly unique linkers yielded **8 novel blueprints across 4 clean metals (16 unique linkers)** verified absent from the 127,631-MOF catalog (**Figure 3B**): **Zn** (`F[Zn][O]([Zn])([Zn])[Zn]`, `pcu.cat1`, `379.84`), **Cu** (`[Cu][Cu]`, `pcu.cat1`, `372.44`), **V** (`[V]1[V]O1`, `pcu`, `325.98`), and **Zr** (`[Zr][O]([Zr])[Zr]`, `pcu.cat1`, `269.77`). Note: these are *in silico* building-block blueprints scored by the XGBoost surrogate; experimental validation, 3D crystal assembly, and GCMC verification remain required prior to synthesis.

## 5. Data & Code Availability

Code, checksummed frozen splits, `.pt` checkpoints (`models/SHA256SUMS.txt`), provenance logs (`docs/DATA_PROVENANCE.md`), and the containerized FastAPI/3Dmol.js portal are released at `https://github.com/rudra6363/DENOTION` (Zenodo DOI: `10.5281/zenodo.25753219`).
