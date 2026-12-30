# DENOTION: Leakage-Controlled OOD Benchmarking and Multi-Metal De-Novo MOF Design

**Sanket P. Sherikar**¹ ([ORCID: 0009-0009-3321-8181](https://orcid.org/0009-0009-3321-8181)), **Sanket Gaikwad**¹, **Raghavaiah Pallepogu**¹\* ([ORCID: 0000-0002-1560-8356](https://orcid.org/0000-0002-1560-8356))  
¹*Department of Chemistry, Central University of Karnataka (CUK), Kadaganchi, Kalaburagi, Karnataka, India*  
\*Corresponding author email: `raghavaiahp@cuk.ac.in`


**Target Journal:** ACS *Journal of Chemical Information and Modeling (JCIM)*  
**Repository & Release:** `https://github.com/rudra6363/DENOTION` (`v3.0.1` release; ACS JCIM submission snapshot)  
**Archive DOI:** `10.5281/zenodo.25753219`

---

## Abstract

Random-split benchmarks on geometric surface area (GSA) routinely inflate apparent machine learning (ML) accuracy for metal–organic frameworks (MOFs) while masking cross-source and chemical generalization failures. We introduce **DENOTION v3.0**, a leakage-controlled framework over **127,631 structurally deduplicated MOFs** (114,711 hMOF, 12,920 ToBMOF; 4,879 polymorph buckets preserved), demonstrating that pore-only GSA models collapse under cross-source transfer (hMOF → ToBMOF, `R² = 0.2549`, Δ`R² = −0.6511`). On *in silico* hMOF CO₂ uptake at 2.5 bar (`surface_area_m2g` excluded), our **Hybrid 3D GINE + 45-feature Chem+ model** reaches `R² = 0.9657 ± 0.0002` (RMSE `11.25 ± 0.02`) on grouped `mofid_core` splits and `R² = 0.9068 ± 0.0024` (RMSE `16.89 ± 0.22`, **51.8% lower RMSE** than pore-only XGBoost) across 3 seeds on unseen topologies; the archived seed-42 checkpoint (`R² = 0.9052`, RMSE `17.03`) significantly outperforms `chemplus_45` XGBoost (`ΔRMSE = −1.7032`, 95% CI `[−2.0388, −1.3708]`, paired Wilcoxon `p = 2.022×10⁻⁸`). Finally, cross-model disagreement tracks unseen-topology error (Spearman `ρ = 0.3358`), and an open FastAPI/3Dmol.js portal (`POST /recommend`, `POST /generate`) proposes 8 balanced multi-metal (**Zn, Cu, V, Zr**) *in silico* candidate blueprints outside the training catalog awaiting geometric and GCMC validation.

---

> **Target unit verification (raw `hMOF-10`, isotherm `5105131`):** `co2_uptake_2p5bar` is simulated CO₂ uptake in **`cm³(STP)/g`** at **2.5 bar and 298 K** (`UFF` framework / `TraPPE` CO₂ force field; `mofdb_version: dc8a0295db`; DOI `10.1039/C2EE23201D`).

## 1. Introduction

Metal–organic frameworks (MOFs) combine inorganic secondary building units (SBUs) and organic linkers into modular, crystalline porous networks suited for carbon capture, gas storage, and chemical separations. High-throughput computational libraries such as hMOF and ToBaCCo/ToBMOF have accelerated data-driven screening, enabling tabular regressors and 3D graph neural networks (GNNs) to predict textural and adsorption properties orders of magnitude faster than grand canonical Monte Carlo (GCMC) simulations.

Despite rapid progress, three persistent evaluation gaps inflate reported ML performance in MOF informatics:

1. **Duplicate and polymorph leakage:** Identical or near-identical frameworks appearing across training and test splits overestimate predictive accuracy on random 80/20 partitions.
2. **Geometric vs. chemical OOD illusion:** Benchmarks dominated by gravimetric surface area (GSA) heavily reflect local pore geometry (`void_fraction`, `pld`, `lcd`) and can appear nearly solved (`R² > 0.90–0.96`) even under unseen-topology splits, masking severe degradation on chemically sensitive adsorption targets (e.g., CO₂ uptake at 2.5 bar) and cross-source domain shifts.
3. **Disconnect from inverse design:** Forward-only benchmarks rarely quantify prediction uncertainty on OOD outliers, distill actionable structure–property rules, or offer chemist-facing interfaces to propose novel, synthetically interpretable candidate frameworks.

Project **DENOTION v3.0** addresses all three gaps in a single reproducible, open-source release: (i) tolerance-logged structural deduplication and SHA-256-checksummed frozen OOD splits; (ii) direct contrast between geometric (GSA) and chemical (CO₂ @ 2.5 bar) generalization across tabular, 3D GNN, and **Hybrid 3D GINE + Chem+ 45** fusion architectures; (iii) cross-model disagreement uncertainty, tail-error failure atlas, SHAP attribution, and structure–property design rules; and (iv) live FastAPI/3Dmol.js endpoints for inverse retrieval (`POST /recommend`) and multi-metal de-novo MOF generation (`POST /generate`).

---

## 2. Methods and Data Harmonization

### 2.1 Upstream Sources and Structural Deduplication

All structures in the canonical DENOTION dataset are computationally generated (hypothetical) MOFs drawn from **hMOF** (114,711 kept; 89.9%) and **ToBMOF** (12,920 kept; 10.1%). No experimental CoRE MOF structures are included in the canonical training splits (documented in `docs/DATA_PROVENANCE.md`).

Structural deduplication (`scripts/dedup_mofs.py`, logged in `docs/DEDUPLICATION_TOLERANCE_LOG.md`) grouped 133,124 input entries by `mofid_core = mofid.split(";")[0].strip()` (`chem_hash = md5(mofid_core)[:16]`) and applied `pymatgen.analysis.structure_matcher.StructureMatcher(ltol=0.2, stol=0.3, angle_tol=5, primitive_cell=True, scale=True)`. This removed **5,493 near-duplicates** to yield **127,631 unique MOFs** while preserving **4,879 polymorph buckets** containing ≥2 structurally distinct frameworks (`results/duplicate_cluster_map.csv`).

### 2.2 Target Harmonization and Leakage Controls

- **Geometric target (`surface_area_m2g`):** 100.0% non-null across all 127,631 MOFs, alongside `void_fraction`, `pld`, and `lcd`.
- **Chemical adsorption target (`co2_uptake_2p5bar`):** Harmonized onto `canonical_dedup_co2.parquet` via `mof_ml_co2_ready.parquet` (192,742 rows, 168,256 unique `mof_id`, zero conflicting values across duplicate rows). Coverage is **114,711 / 127,631 (89.9%)** — 100.0% on hMOF (min `0.00`, 25% `67.44`, median `105.56`, mean `113.05`, 75% `152.90`, max `517.06`, std `61.07`) and 0.0% on ToBMOF.
- **Strict feature-leakage exclusion:** `surface_area_m2g` is excluded from all CO₂ model feature matrices. Feature standardization for neural fusion is fit strictly on training folds.

### 2.3 Frozen Evaluation Splits and Integrity Verification

All models were evaluated on frozen Parquet splits verified by `evaluate_denotion.py` against `splits_checksums.sha256`:

- `split_group_mofid.parquet`: GSA `102,053 / 25,578`; CO₂ `91,732 / 22,979`
- `split_ood_topology.parquet`: GSA `112,011 / 15,620`; CO₂ `107,714 / 6,997`
- `split_ood_metal.parquet`: GSA `126,638 / 993`; CO₂ `114,711 / 0` (ToBMOF test rows unlabeled)
- `split_ood_source.parquet` (`hMOF → ToBMOF`): GSA `114,711 / 12,920`; CO₂ `114,711 / 0`

### 2.4 Feature Engineering, Models, and Training

- **Tabular baselines (XGBoost):** Evaluated with `pore_only_3` (`void_fraction`, `pld`, `lcd`), `14-feat` (pore + physical + RDKit descriptors, 114,678/114,711 parsed OK), and **`chemplus_45`** (adding metal-node atomic number `Z`, Pauling electronegativity `EN`, `vol_per_atom`, stoichiometry ratios such as `N_over_C`, and CO₂-philic functional group counts including `fg_halogen` and `fg_carbonyl`).
- **3D Graph Neural Networks:** 3D crystal graphs (`metadata.pt`, `graphs_chunk_*.pt`) trained for 15 epochs on NVIDIA H200 NVL GPUs (`CUDA_VISIBLE_DEVICES=1`) using **CGCNN**, **GINE**, and **MOF_Transformer** (for GSA).
- **Hybrid 3D GINE + Chem+ 45 Fusion:** Joint architecture combining graph-pooled 3D GINE embeddings with standardized 45-feature Chem+ vectors, trained for 15 epochs on CO₂ @ 2.5 bar. Both frozen split checkpoints are archived in `models/` with SHA-256 checksums (`models/SHA256SUMS.txt`).
- **De-Novo Genetic Algorithm (`scripts/denovo_ga_mofs.py`):** Extracts clean `mofid_core` SBUs (`len ≤ 35`), RDKit-valid coordinating linkers (`len ≥ 8`, containing `C(=O)`, `C#N`, or `n`), and valid topologies (excluding `ERROR`/`UNKNOWN`), enforces strict novelty against all 127,631 catalog signatures, applies balanced per-metal SBU pooling and zero-duplicate linker diversity in Top-K selection, and optimizes predicted `co2_uptake_2p5bar` using a GPU XGBoost surrogate (`surface_area_m2g` excluded).

---

## 3. Results and Discussion

### 3.1 Structural Deduplication and Leakage Tax on Gravimetric Surface Area

Using an identical XGBoost baseline trained strictly on three geometric pore descriptors (`void_fraction`, `pld`, `lcd`) for GSA, shifting from a raw random 80/20 split (`R² = 0.9060`, RMSE `594.56` m²/g, MAE `412.22` m²/g) to deduplicated random (`R² = 0.8947`, Δ`R² = −0.0113`), `mofid_core`-grouped (`R² = 0.8949`, Δ`R² = −0.0111`), and unseen-metal (`R² = 0.8700`, Δ`R² = −0.0360`) splits produced modest apparent degradation. On **cross-source transfer (`hMOF → ToBMOF`)**, however, XGBoost collapsed to **`R² = 0.2549` (Δ`R² = −0.6511`, RMSE `1762.27` m²/g, MAE `1412.21` m²/g)**. 3D GINE partially recovered to `R² = 0.4626` (RMSE `1496.67` m²/g) versus `0.3853` for MOF_Transformer and `0.2464` for CGCNN. Unseen-topology GSA remained deceptively strong (`0.9165` XGBoost; `0.9672–0.9689` across 3D GNNs), demonstrating that geometry-dominated GSA benchmarks understate out-of-distribution failure (**Figure 1**).

[../figures/fig1_gsa_vs_co2_ood_contrast.png]  
**Figure 1.** *Contrast between geometric gravimetric surface area (GSA) and chemical CO₂ uptake at 2.5 bar across frozen OOD splits and model architectures, including the full 6-model CO₂ benchmark ladder.*

### 3.2 Geometric vs. Chemical OOD Contrast: CO₂ Uptake at 2.5 bar

On the chemistry-driven CO₂ uptake benchmark (`114,711` hMOFs; `surface_area_m2g` strictly excluded), model representations separated sharply across both grouped and unseen-topology OOD evaluations:

| Model | Representation | `split_group_mofid` (R² / RMSE / MAE) | `split_ood_topology` (R² / RMSE / MAE) |
| --- | --- | --- | --- |
| XGBoost (`pore_only_3`) | 3 pore | 0.5825 / 39.25 / 28.85 | 0.5982 / 35.07 / 24.55 |
| 3D CGCNN (15 epochs) | 3D graph | 0.8075 / 26.65 / 18.13 | 0.6513 / 32.67 / 24.94 |
| 3D GINE (15 epochs) | 3D graph | 0.8143 / 26.18 / 17.73 | 0.6838 / 31.11 / 23.52 |
| XGBoost (`14-feat`) | Pore + phys + RDKit | 0.9364 / 15.31 / 10.93 | 0.8656 / 20.29 / 14.14 |
| XGBoost (`chemplus_45`) | Pore + metal + CO₂-philic | 0.9584 / 12.38 / 8.78 | 0.8854 / 18.73 / 12.84 |
| **Hybrid 3D GINE + Chem+ 45** | **3D graph + 45 chem** | **0.9655 / 11.28 / 7.96** | **0.9052 / 17.03 / 11.70** |

The **Hybrid 3D GINE + Chem+ 45** fusion architecture outperformed every single-modality baseline on both `split_group_mofid` (`R² = 0.9655`, RMSE `11.28`, MAE `7.96`) and `split_ood_topology` (`R² = 0.9052`, RMSE `17.03`, MAE `11.70`), cutting unseen-topology RMSE by **51.4%** relative to pore-only XGBoost (`35.07 → 17.03`). Top topology-OOD importance drivers in `chemplus_45` were `vol_per_atom` (`0.1887`), `void_fraction` (`0.1063`), `fg_halogen` (`0.0816`), `metal_EN` (`0.0442`), `fg_carbonyl` (`0.0438`), `lcd` (`0.0434`), `pld` (`0.0422`), `NumAromaticRings` (`0.0405`), `num_atoms` (`0.0357`), `N_over_C` (`0.0341`), `density` (`0.0335`), and `mean_EN` (`0.0298`).

[../figures/task6_parity.png]  
**Figure S1.** *Parity plot and tail-error diagnostics from Task 6 (`results/task6_tail_errors.csv`).*

[../figures/task7_shap_summary.png]  
**Figure S2.** *SHAP feature-attribution summary (`results/task7_shap_importance.csv`), highlighting `void_fraction` (`1438.03`), `lcd` (`181.61`), `MolWt` (`106.98`), `FractionCSP3` (`101.62`), and `pld` (`96.07`) as dominant drivers.*

### 3.3 Uncertainty Quantification, Failure Atlas, and Structure–Property Design Rules

Cross-model disagreement across XGBoost (`14-feat`), 3D CGCNN, and 3D GINE correlated substantially better with real OOD error than single-model variance: on `split_ood_topology` (`N = 6,997`), Spearman **`ρ = 0.3358`** (`p = 5.03e−184`, Pearson `r = 0.4285`) versus **`ρ = 0.0728`** for XGBoost-only variance (**Figure 2**). On `split_group_mofid` (`N = 22,979`), disagreement reached Spearman `ρ = 0.4079` (Pearson `r = 0.6314`). The worst 5% tail-error cluster on `split_ood_topology` (`N = 350`, `abs error ≥ 48.38`) exhibited systematically higher CO₂ uptake (`163.03` vs. `104.61`), molecular weight (`484.39` vs. `358.38`), `TPSA` (`138.46` vs. `116.82`), `NumAromaticRings` (`3.97` vs. `1.71`), and disagreement (`23.39` vs. `11.80`). Extreme outlier `hMOF-6005116-(id_146110)` (`y_true = 20.92`, `xgb_pred = 32.68`, `gine_pred = 199.39`, `cgcnn_pred = 159.15`, `disagreement_std = 71.03`) illustrates how cross-model variance flags physically narrow-pore (`void_fraction = 0.10`, `lcd = 3.75 Å`) 3D GNN hallucinations prior to experimental screening.

[../figures/fig2_uncertainty_and_failure_atlas.png]  
**Figure 2.** *Cross-model disagreement as an OOD uncertainty proxy and structural profile of the top-5% tail-error failure atlas on unseen topologies.*

Across all 127,631 MOFs (`results/task8_design_rules.txt`), void fraction partitioned GSA from a mean of `86.5` m²/g (`VF 0.0–0.3`, `n = 11,139`) to `751.9` (`0.3–0.5`), `2,078.7` (`0.5–0.7`), `3,756.1` (`0.7–0.85`), and `5,492.3` m²/g (`0.85–1.0`, `n = 24,203`). Top-5% high-SA MOFs (`SA ≥ 6,123.0` m²/g, `n = 6,383`) occupied an ultra-light regime (median `VF = 0.950`, `PLD = 21.70 Å`, `LCD = 29.50 Å`, `density = 0.136 g/cm³`), and ultra-light frameworks (`density < 0.5 g/cm³`, `n = 33,817`) averaged `5,324.3` m²/g (max `9,810.0` m²/g).

### 3.4 Inverse Screening and Multi-Metal De-Novo MOF Generation

DENOTION v2.0–v3.0 wraps these validated predictors inside a FastAPI + 3Dmol.js web portal (`portal/app.py`) exposing **`POST /recommend`** (`scripts/recommend_mofs.py`) for multi-objective retrieval paired with chemistry-matched reticular synthesis templates, and **`POST /generate`** (`scripts/denovo_ga_mofs.py`) for property-conditioned de-novo MOF generation.

Across 15 GA generations (`pop = 160`, 109,536 training MOFs), best predicted CO₂ @ 2.5 bar rose from **`212.51` to `381.82`** (mean top-20: **`174.94 → 374.49`**, **Figure 3A**). With balanced SBU pooling, clean topology filtering, and strictly unique organic linkers, the generator produced **8 novel blueprints across 4 clean metals (16 unique RDKit-valid linkers)** verified absent from the 127,631-MOF catalog (**Figure 3B**):

| Rank | Metal / SBU | Topology | Pred CO₂ @ 2.5 bar | Target VF / PLD / LCD / Density |
| ---: | --- | --- | ---: | --- |
| 1 | **Zn** (`F[Zn][O]([Zn])([Zn])[Zn]`) | `pcu.cat1` | **379.84** | `0.855` / `5.71` / `7.45 Å` / `0.730` |
| 2 | **Cu** (`[Cu][Cu]`) | `pcu.cat1` | **372.44** | `0.860` / `4.84` / `7.59 Å` / `0.653` |
| 3 | **V** (`[V]1[V]O1`) | `pcu` | **325.98** | `0.853` / `5.08` / `6.80 Å` / `0.877` |
| 4 | **Zr** (`[Zr][O]([Zr])[Zr]`) | `pcu.cat1` | **269.77** | `0.791` / `4.44` / `5.86 Å` / `0.804` |
| 5 | **Zn** (`[Zn]`) | `pcu.cat3` | **338.81** | `0.857` / `5.30` / `6.94 Å` / `0.760` |
| 6 | **Zn** (`[Zn][O]([Zn])([Zn])[Zn]`) | `rna.cat0` | **337.26** | `0.855` / `5.47` / `7.63 Å` / `0.852` |
| 7 | **Zn** (`F[Zn][O]([Zn])([Zn])[Zn]`) | `pcu.cat0` | **336.17** | `0.860` / `4.00` / `7.27 Å` / `0.706` |
| 8 | **Zn** (`[Zn]`) | `dia.cat0` | **305.63** | `0.855` / `6.34` / `7.96 Å` / `0.871` |

[../figures/fig3_denovo_ga_and_multimetal.png]  
**Figure 3.** *(A) 15-generation de-novo GA convergence curve. (B) Top-8 novel multi-metal MOF blueprints spanning Zn, Cu, V, and Zr with 16 strictly unique RDKit-valid linkers outside the 127,631-MOF catalog.*

*Limitation:* De-novo blueprints represent *in silico* building-block combinations scored by the XGBoost surrogate; full 3D crystal assembly, GCMC gas-uptake validation, experimental stability testing, and zero-shot transfer evaluation against experimental CoRE MOF 2019 structures remain essential next steps prior to laboratory synthesis.

---

## 4. Conclusions

We present **DENOTION v3.0**, demonstrating that geometry-dominated GSA benchmarks obscure cross-source domain collapse (`hMOF → ToBMOF` `R² = 0.2549`), whereas fusing 3D crystal graphs with domain-engineered chemical descriptors (**Hybrid 3D GINE + Chem+ 45**) delivers strong generalization on chemistry-driven CO₂ uptake (`R² = 0.9655` grouped, `R² = 0.9052` unseen-topology OOD). Pairing cross-model disagreement uncertainty, structural failure atlases, ACS Level 2 provenance documentation, and live FastAPI endpoints for both inverse screening (`/recommend`) and multi-metal de-novo generation (`/generate`) provides a reproducible bridge from ML benchmarking to hypothesis-driven MOF synthesis.

---

![Figure 4: Zero-shot transfer to experimental CoRE MOF 2019 ASR](../figures/fig4_coremof_zero_shot.png)
*Figure 4. Zero-shot GSA transfer onto experimental CoRE MOF 2019 ASR (`N = 12,020`), comparing strictly deduplicated `hMOF`-only training (`R² = 0.6796`) against multi-source `hMOF + ToBMOF` training (`R² = 0.7370`, `+0.0574 R²`).*

## Data and Software Availability

All code, frozen split checksums (`splits_checksums.sha256`), one-command evaluator (`evaluate_denotion.py`), SHA-256-verified Hybrid 3D GINE checkpoints (`models/SHA256SUMS.txt`), provenance logs (`docs/DATA_PROVENANCE.md`, `docs/DEDUPLICATION_TOLERANCE_LOG.md`), figures, and the containerized FastAPI/3Dmol.js portal (`portal/`, `docker/Dockerfile`) are publicly available at `https://github.com/rudra6363/DENOTION` (release `v3.0.1`) and archived on Zenodo (DOI: `10.5281/zenodo.25753219`).

---






### Statistical Significance (Hybrid GINE + Chem+ 45 vs. XGBoost `chemplus_45`)

Paired bootstrap resampling (10,000 resamples, seed 42) and one-sided paired Wilcoxon signed-rank tests (`|e_Hybrid| < |e_XGBoost|`) confirm that the Hybrid 3D GINE + Chem+ 45 improvement is statistically significant on both splits: on `split_group_mofid` (`N = 22,979`), `ΔRMSE = −1.1060` (95% CI `[−1.2667, −0.9323]`), `ΔMAE = −0.8210` (`[−0.9068, −0.7315]`), `p = 6.321×10⁻⁵⁸`; on `split_ood_topology` (`N = 6,997`), `ΔRMSE = −1.7032` (95% CI `[−2.0388, −1.3708]`), `ΔMAE = −1.1450` (`[−1.3782, −0.9185]`), `p = 2.022×10⁻⁸`.


### Multi-Seed Stability (3 Seeds: 42, 123, 2026)

To confirm that the Hybrid 3D GINE + Chem+ 45 advantage is insensitive to random initialization, we repeated the 15-epoch training across three random seeds (`[42, 123, 2026]`) on all `114,711` hMOF graphs (`results/hybrid_gine_3seed_summary.csv`):

| Regime | R² (mean ± std) | RMSE (mean ± std) | MAE (mean ± std) |
| --- | --- | --- | --- |
| `split_group_mofid` | 0.9657 ± 0.0002 | 11.25 ± 0.02 | 7.94 ± 0.02 |
| `split_ood_topology` | 0.9068 ± 0.0024 | 16.89 ± 0.22 | 11.45 ± 0.18 |

Individual seed R² values were `0.9655, 0.9658, 0.9658` on `split_group_mofid` and `0.9058, 0.9050, 0.9095` on `split_ood_topology`.

### Cross-Scoring of De-Novo GA Proposals (Surrogate-Optimism Audit)

Because de-novo GA outputs (`results/denovo_generated_mofs.csv`) specify MOFid blueprints and target pore descriptors without assembled 3D CIF coordinates, we audited them with both archived `xgb_chemplus45` checkpoints using RDKit linker descriptors plus median-imputed cell stoichiometry — notably median-imputing `vol_per_atom` (top importance feature, `0.1887`), which compresses predicted variance across candidates (`results/denovo_ga_cross_scores.csv`). While the archived models agreed closely with each other (`224.77–263.73`), they predicted lower uptake than the GA surrogate's peak candidates (**Zn** `pcu.cat1`: `379.84` vs `242.37`/`253.18`, `std = 76.44`; **Cu** `pcu.cat1`: `372.44` vs `243.72`/`249.00`, `std = 72.84`), highlighting expected surrogate optimism and missing 3D-cell features. **Zr** `pcu.cat1` showed the tightest cross-model consensus (`269.77` vs `234.18`/`224.77`, `std = 23.74`). All GA candidates are strictly treated as *in silico* screening proposals pending 3D CIF assembly (e.g., ToBaCCo/UFF relaxation) and GCMC verification (e.g., RASPA).


### Zero-Shot Hypothetical-to-Experimental Transfer (hMOF → CoRE MOF 2019)

To test external geometric transfer beyond hypothetical libraries without duplicate inflation, we trained pore-only XGBoost regressors (`void_fraction`, `pld`, `lcd`) strictly on deduplicated training sets (`canonical_dedup.parquet`; zero CoRE MOF exposure) and evaluated them zero-shot on the public experimental **CoRE MOF 2019 ASR** descriptor table (`2019-11-01-ASR-public_12020.csv`, `N_test = 12,020`; `results/coremof_zero_shot_gsa_dedup.csv`). Trained on `hMOF_dedup_only` (`N_train = 114,711`), the model achieved **`R² = 0.6796`**, **`RMSE = 657.24 m²/g`**, **`MAE = 523.40 m²/g`**, and **`Spearman ρ = 0.8919`**. Adding deduplicated ToBMOF (`hMOF_plus_ToBMOF_dedup`, `N_train = 127,631`) *improved* zero-shot transfer to **`R² = 0.7370`**, **`RMSE = 595.40 m²/g`** (`−9.41%` / `−61.84 m²/g`), **`MAE = 478.59 m²/g`**, and **`Spearman ρ = 0.8883`**. (An earlier exploratory run on the un-deduplicated `N_train = 168,256` merged table yielded `R² = 0.8796` and is superseded here by the strictly deduplicated ablation.) This contrast with `hMOF → ToBMOF` (`R² = 0.2549`) confirms that geometric source-shift failure is library-specific and that diverse hypothetical training libraries aid transfer to experimental pore distributions.


### Split Conformal Uncertainty Calibration (Nominal 90% Coverage)

Across 100 random 50/50 calibration/evaluation splits (`α = 0.10`; `results/conformal_prediction_intervals.csv`), split conformal prediction intervals on the Hybrid 3D GINE + Chem+ 45 model achieve exact empirical coverage on both regimes:
- **`split_group_mofid` (`N = 22,979`):** half-width `q90 = ±17.21 (±0.11)`, empirical coverage **`90.04% (±0.39%)`**.
- **`split_ood_topology` (`N = 6,997`):** half-width `q90 = ±25.33 (±0.36)`, empirical coverage **`89.93% (±0.70%)`**.

### Hybrid Multimodal Branch Ablation (Inference-Time Perturbation)

Masking either representation branch in the saved Hybrid `.pt` checkpoints (`results/hybrid_branch_ablation.csv`) shows that the fusion head relies strongly on both modalities (noting that zeroing one branch at inference moves inputs off-distribution, so standalone `XGBoost chemplus_45` and `3D GINE` remain the primary baselines):
- **`split_group_mofid`:** `both` **`0.9655`** (`RMSE 11.28`) vs. `chem_only` `0.8623` (`22.54`) vs. `3d_only` `0.2497` (`52.61`).
- **`split_ood_topology`:** `both` **`0.9052`** (`RMSE 17.03`) vs. `chem_only` `0.8156` (`23.76`) vs. `3d_only` `0.2159` (`48.99`).

*Note on inference-time masking:* Masked `3d_only` performance ($R^2 = 0.2159$–$0.2497$) reflects co-adaptation during joint training—where bulk baseline variance is absorbed by the tabular `Chem+ 45` branch—rather than an uninformative 3D encoder, as confirmed by the standalone 30-epoch GINE benchmark ($R^2 = 0.6864$ topology OOD; $0.8491$ group split).

### Standalone 3D GNN Convergence Check (15 vs. 30 Epochs)

Doubling training from 15 to 30 epochs (`results/gnn_co2_results_30ep.csv`) improves grouped `R²` for standalone 3D CGCNN (`0.8075 → 0.8516`, RMSE `26.65 → 23.40`) and 3D GINE (`0.8143 → 0.8491`, RMSE `26.18 → 23.60`), but **plateaus on unseen topologies**: CGCNN `0.6513 → 0.6848` (`32.67 → 31.06`) and GINE `0.6838 → 0.6864` (`31.11 → 30.98`, **`+0.0026 R²`**). This confirms that the **`+0.2204 R²`** unseen-topology advantage of Hybrid 3D GINE + Chem+ 45 (`0.9068 ± 0.0024`) reflects genuine multimodal representation gain rather than under-trained GNN baselines.

## Figures

![Figure 1: GSA leakage tax vs. CO2@2.5 bar OOD contrast](../figures/fig1_gsa_vs_co2_ood_contrast.png)
*Figure 1. Source-shift leakage tax for geometric surface area (GSA) contrasted against CO₂@2.5 bar out-of-distribution topology generalization across single-modality and Hybrid 3D GINE + Chem+ 45 models.*

![Figure 2: Cross-model uncertainty and failure atlas](../figures/fig2_uncertainty_and_failure_atlas.png)
*Figure 2. Cross-model disagreement versus absolute error on unseen topologies (`split_ood_topology`, N = 6,997; Spearman ρ = 0.3358) and top-5% tail-error failure atlas.*

![Figure 3: De-novo GA convergence and balanced multi-metal candidates](../figures/fig3_denovo_ga_and_multimetal.png)
*Figure 3. Fifteen-generation genetic algorithm convergence curve and balanced multi-metal (Zn, Cu, V, Zr) in silico candidate set proposed outside the 127,631-MOF catalog.*

[../figures/task6_parity.png]
*Figure S1. Parity plot comparing predicted versus reference target values across grouped/OOD evaluation splits.*

![Figure S2: SHAP feature attribution summary](../figures/task7_shap_summary.png)
*Figure S2. Tabular TreeSHAP feature attribution summary for the **GSA (m²/g)** surrogate model (not CO₂@2.5 bar), highlighting void fraction (`1438.03 m²/g`), LCD (`181.61`), MolWt (`106.98`), FractionCSP3 (`101.62`), and PLD (`96.07`).*

## Data and Software Availability

All code, checksummed model weights (`models/SHA256SUMS.txt`: two Hybrid 3D GINE + Chem+ 45 `.pt` checkpoints and two XGBoost `chemplus_45` `.json` checkpoints), split definitions, result CSV/Parquet files, FastAPI/3Dmol.js portal (`POST /recommend`, `POST /generate`), and figures are publicly available at `https://github.com/rudra6363/DENOTION` (Release `v3.0.1`) and archived on Zenodo under DOI `10.5281/zenodo.25753219`. Upstream data provenance and deduplication tolerances are documented in `docs/DATA_PROVENANCE.md` and `docs/DEDUPLICATION_TOLERANCE_LOG.md`.

## Author Notes & AI-Use Disclosure

- **Authors & Affiliation:** Sanket P. Sherikar¹ (`https://orcid.org/0009-0009-3321-8181`), Sanket Gaikwad¹, Raghavaiah Pallepogu¹\* (`https://orcid.org/0000-0002-1560-8356`; faculty supervisor & corresponding author) — Department of Chemistry, Central University of Karnataka (CUK), Kadaganchi, Kalaburagi, Karnataka, India.
- **Competing Interests:** The authors declare no competing financial interest.
- **AI-Assistance Disclosure (ACS Policy):** *Briefly note any AI-assisted coding/language-editing tools used during manuscript preparation; AI tools do not qualify as authors.*

## Graphic Alt-Text Descriptions (ACS JCIM, ≤ 500 chars)

- **TOC Graphic (`figures/toc_graphic.png`):** Two-panel bar chart comparing GSA source-shift leakage tax (R² dropping from 0.91 random to 0.25 hMOF-to-ToBMOF) with unseen-topology CO₂@2.5 bar performance rising from 0.60 pore-only XGBoost to 0.91 ± 0.002 Hybrid 3D GINE + Chem+ 45.
- **Figure 1 (`figures/fig1_gsa_vs_co2_ood_contrast.png`):** Benchmark contrast showing GSA retains high apparent accuracy on geometry splits but collapses on source shift, while CO₂@2.5 bar separates pore-only, 3D GNN, Chem+, and Hybrid fusion models on unseen topologies.
- **Figure 2 (`figures/fig2_uncertainty_and_failure_atlas.png`):** Scatter and distribution plots linking cross-model disagreement to actual unseen-topology prediction error (Spearman ρ = 0.3358) alongside the top-5% tail-error failure atlas.
- **Figure 3 (`figures/fig3_denovo_ga_and_multimetal.png`):** Fifteen-generation genetic algorithm convergence curve and balanced multi-metal (Zn, Cu, V, Zr) in silico candidate MOF blueprints outside the 127,631-MOF catalog.
- **Figure 4 (`figures/fig4_coremof_zero_shot.png`):** Two-panel hexbin parity plot showing zero-shot experimental GSA transfer onto CoRE MOF 2019 ASR (N = 12,020), where adding deduplicated ToBMOF to hMOF improves R² from 0.68 to 0.74 and reduces RMSE by 61.8 m²/g.
- **Figure S1 (`figures/task6_parity.png`):** Parity plot of predicted versus reference target values across grouped and out-of-distribution splits.
- **Figure S2 (`figures/task7_shap_summary.png`):** Tabular TreeSHAP summary plot ranking void fraction, LCD, molecular weight, FractionCSP3, and PLD contributions.

## References

1. Wilmer, C. E.; Leaf, M.; Lee, C. Y.; Farha, O. K.; Hauser, B. G.; Hupp, J. T.; Snurr, R. Q. Large-Scale Screening of Hypothetical Metal–Organic Frameworks. *Nat. Chem.* **2012**, *4* (2), 83–89. DOI: `10.1038/nchem.1192`.
2. Gómez-Gualdrón, D. A.; Colón, Y. J.; Zhang, X.; Wang, T. C.; Chen, Y.-S.; Hupp, J. T.; Yildirim, T.; Farha, O. K.; Zhang, J.; Snurr, R. Q. Evaluating Topologically Diverse Metal–Organic Frameworks for Cryo-Adsorbed Hydrogen Storage. *Energy Environ. Sci.* **2016**, *9* (10), 3279–3289. DOI: `10.1039/C6EE02104B`.
3. Chung, Y. G.; Haldoupis, E.; Bucior, B. J.; Haranczyk, M.; Lee, S.; Zhang, H.; Vogiatzis, K. D.; Milisavljevic, M.; Ling, S.; Camp, J. S.; Slater, B.; Siepmann, J. I.; Sholl, D. S.; Snurr, R. Q. Advances, Updates, and Analytics for the Computation-Ready, Experimental Metal–Organic Framework Database: CoRE MOF 2019. *J. Chem. Eng. Data* **2019**, *64* (12), 5985–5998. DOI: `10.1021/acs.jced.9b00835`.
4. Bucior, B. J.; Rosen, A. S.; Haranczyk, M.; Yao, Z.; Ziebel, M. E.; Farha, O. K.; Hupp, J. T.; Siepmann, J. I.; Aspuru-Guzik, A.; Snurr, R. Q. Identification Schemes for Metal–Organic Frameworks To Enable Rapid Search and Cheminformatics Analysis. *Cryst. Growth Des.* **2019**, *19* (11), 6682–6697. DOI: `10.1021/acs.cgd.9b01050`.
5. Xie, T.; Grossman, J. C. Crystal Graph Convolutional Neural Networks for an Accurate and Interpretable Prediction of Material Properties. *Phys. Rev. Lett.* **2018**, *120*, 145301. DOI: `10.1103/PhysRevLett.120.145301`.
6. Hu, W.; Liu, B.; Gomes, J.; Zitnik, M.; Liang, P.; Pande, V.; Leskovec, J. Strategies for Pre-Training Graph Neural Networks. *ICLR* **2020** (`arXiv:1905.12265`). DOI: `10.48550/arXiv.1905.12265`.
7. Chen, T.; Guestrin, C. XGBoost: A Scalable Tree Boosting System. *KDD '16* **2016**, 785–794. DOI: `10.1145/2939672.2939785`.
8. Ong, S. P.; Richards, W. D.; Jain, A.; Hautier, G.; Kocher, M.; Cholia, S.; Gunter, D.; Chevrier, V. L.; Persson, K. A.; Ceder, G. Python Materials Genomics (pymatgen): A Robust, Open-Source Python Library for Materials Analysis. *Comput. Mater. Sci.* **2013**, *68*, 314–319. DOI: `10.1016/j.commatsci.2012.10.028`.
9. Landrum, G. RDKit: Open-Source Cheminformatics Software, version `2026.03.1`. `https://www.rdkit.org`.
10. Lundberg, S. M.; Lee, S.-I. A Unified Approach to Interpreting Model Predictions. *Advances in Neural Information Processing Systems (NeurIPS)* **2017**, *30* (`arXiv:1705.07874`). DOI: `10.48550/arXiv.1705.07874`.

## For Table of Contents Only

[../figures/toc_graphic.png]
