# DENOTION: Leakage-Controlled Out-of-Distribution Benchmarking, Multimodal Hybrid Fusion, and Multi-Metal De-Novo Design of Metal–Organic Frameworks

**Sanket P. Sherikar**¹\* *(and co-authors — add full author list, affiliations, and corresponding email before submission)*  
¹*Department of Chemistry, Kalaburagi, Karnataka, India*

**Target Journal:** ACS *Journal of Chemical Information and Modeling (JCIM)*  
**Repository & Release:** `https://github.com/rudra6363/DENOTION` (`v3.0.0`, commit `984c198`)  
**Archive DOI:** `10.5281/zenodo.25753219`

---

## Abstract

Machine learning (ML) models for metal–organic frameworks (MOFs) routinely report high random-split accuracy on geometric properties such as gravimetric surface area (GSA), yet their generalization to unseen chemical regimes and adsorption targets remains poorly audited. Here, we introduce **DENOTION v3.0**, a leakage-controlled, multi-target benchmark and inverse-design framework spanning **127,631 structurally deduplicated MOFs** (114,711 hMOF and 12,920 ToBMOF; 5,493 near-duplicates removed while preserving 4,879 polymorph buckets). On GSA, a pore-only XGBoost baseline (`void_fraction`, `pld`, `lcd`) retains deceptive apparent accuracy across random (`R² = 0.9060`), grouped (`R² = 0.8949`), unseen-metal (`R² = 0.8700`), and unseen-topology (`R² = 0.9165`) splits, yet collapses on cross-source transfer (`hMOF → ToBMOF`, `R² = 0.2549`, Δ`R² = −0.6511`). Switching to chemistry-driven **CO₂ uptake at 2.5 bar** (114,711 hMOFs; `surface_area_m2g` strictly excluded) exposes severe separation between representations: on unseen-topology out-of-distribution (OOD) splits, pore-only XGBoost (`R² = 0.5982`), 3D CGCNN (`R² = 0.6513`), and 3D GINE (`R² = 0.6838`) trail engineered chemical descriptors (`14-feat` XGBoost: `R² = 0.8656`; `chemplus_45` XGBoost: `R² = 0.8854`), while our **Hybrid 3D GINE + 45-feature Chem+ fusion model** achieves **`R² = 0.9655` (RMSE `11.28`, MAE `7.96`)** on grouped `mofid_core` splits and **`R² = 0.9052` (RMSE `17.03`, MAE `11.70`)** on unseen-topology OOD. Cross-model disagreement correlates strongly with actual OOD error (Spearman `ρ = 0.3358`, vs. `0.0728` for XGBoost-only variance). Finally, we extend DENOTION into an interactive inverse-design platform (`POST /recommend` and `POST /generate`) pairing a balanced multi-metal Genetic Algorithm with chemistry-matched reticular synthesis templates, generating 8 novel blueprints across **Zn, Cu, V, and Zr** (16 unique RDKit-valid linkers) verified absent from the 127,631-MOF catalog.

---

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

## Data and Software Availability

All code, frozen split checksums (`splits_checksums.sha256`), one-command evaluator (`evaluate_denotion.py`), SHA-256-verified Hybrid 3D GINE checkpoints (`models/SHA256SUMS.txt`), provenance logs (`docs/DATA_PROVENANCE.md`, `docs/DEDUPLICATION_TOLERANCE_LOG.md`), figures, and the containerized FastAPI/3Dmol.js portal (`portal/`, `docker/Dockerfile`) are publicly available at `https://github.com/rudra6363/DENOTION` (release `v3.0.0`, commit `984c198`) and archived on Zenodo (DOI: `10.5281/zenodo.25753219`).

---





## Figures

![Figure 1: GSA leakage tax vs. CO2@2.5 bar OOD contrast](../figures/fig1_gsa_vs_co2_ood_contrast.png)
*Figure 1. Source-shift leakage tax for geometric surface area (GSA) contrasted against CO₂@2.5 bar out-of-distribution topology generalization across single-modality and Hybrid 3D GINE + Chem+ 45 models.*

![Figure 2: Cross-model uncertainty and failure atlas](../figures/fig2_uncertainty_and_failure_atlas.png)
*Figure 2. Cross-model disagreement versus absolute error on unseen topologies (`split_ood_topology`, N = 6,997; Spearman ρ = 0.3358) and top-5% tail-error failure atlas.*

![Figure 3: De-novo GA convergence and balanced multi-metal candidates](../figures/fig3_denovo_ga_and_multimetal.png)
*Figure 3. Fifteen-generation genetic algorithm convergence curve and balanced multi-metal (Zn, Cu, V, Zr) in silico candidate set proposed outside the 127,631-MOF catalog.*

![Figure S1: Parity plot](../figures/task6_parity.png)
*Figure S1. Parity plot comparing predicted versus reference target values across grouped/OOD evaluation splits.*

![Figure S2: SHAP feature attribution summary](../figures/task7_shap_summary.png)
*Figure S2. Tabular SHAP feature attribution summary highlighting pore geometry and chemical descriptor contributions.*

## References

1. Wilmer, C. E.; Leaf, M.; Lee, C. Y.; Farha, O. K.; Hauser, B. G.; Hupp, J. T.; Snurr, R. Q. Large-Scale Screening of Hypothetical Metal–Organic Frameworks. *Nature Chemistry* **2012**.
2. Gómez-Gualdrón, D. A.; Colón, Y. J.; Zhang, X.; Wang, T. C.; Chen, Y.-S.; Hupp, J. T.; Yildirim, T.; Farha, O. K.; Zhang, J.; Snurr, R. Q. Evaluating Topologically Diverse Metal–Organic Frameworks for Cryo-Adsorbed Hydrogen Storage. *Energy & Environmental Science* **2016**.
3. Chung, Y. G. et al. Advances, Updates, and Analytics for the Computation-Ready, Experimental Metal–Organic Framework Database: CoRE MOF 2019. *J. Chem. Eng. Data* **2019**, 64 (12), 5985–5998.
4. Bucior, B. J. et al. Identification Schemes for Metal–Organic Frameworks To Enable Rapid Search and Cheminformatics Analysis. *Crystal Growth & Design* **2019**.
5. Xie, T.; Grossman, J. C. Crystal Graph Convolutional Neural Networks for an Accurate and Interpretable Prediction of Material Properties. *Phys. Rev. Lett.* **2018**.
6. Hu, W. et al. Strategies for Pre-Training Graph Neural Networks (GINE). *ICLR* **2020**.
7. Chen, T.; Guestrin, C. XGBoost: A Scalable Tree Boosting System. *KDD* **2016**.
8. Ong, S. P. et al. Python Materials Genomics (pymatgen): A Robust, Open-Source Python Library for Materials Analysis. *Comput. Mater. Sci.* **2013**.
9. Landrum, G. RDKit: Open-Source Cheminformatics Software. `https://www.rdkit.org`.
10. Lundberg, S. M.; Lee, S.-I. A Unified Approach to Interpreting Model Predictions. *NeurIPS* **2017**.
