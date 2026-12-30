import ast, os
from pathlib import Path
import numpy as np
import pandas as pd
import xgboost as xgb
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors

FEAT_PATH = "/home/chem_sanket/mofdb_cleaned/database/hmof_co2_chemplus_features.parquet"
GA_CSV = Path("results/denovo_generated_mofs.csv")
OUT_CSV = Path("results/denovo_ga_cross_scores.csv")

FEATS_45 = [
    "void_fraction", "pld", "lcd", "density", "volume", "num_atoms",
    "MolWt", "MolLogP", "TPSA", "NumHAcceptors",
    "NumHDonors", "NumAromaticRings", "FractionCSP3", "NumRotatableBonds",
    "pld_over_lcd", "lcd_minus_pld", "vol_per_atom",
    "frac_C","frac_H","frac_O","frac_N","frac_hal","frac_metal",
    "O_over_C","N_over_C","H_over_C","hal_over_C","metal_over_C",
    "mean_EN","mean_Z","metal_Z","metal_EN",
    "HeavyAtomCount","NumHeteroatoms","RingCount","NumAliphaticRings",
    "NumAromaticHeterocycles","BertzCT","LabuteASA",
    "fg_amine","fg_nitro","fg_hydroxyl","fg_carbonyl","fg_halogen","fg_arom_N",
]

METAL_PROPS = {
    "Zn": (30, 1.65), "Cu": (29, 1.90), "V": (23, 1.63), "Zr": (40, 1.33),
    "Fe": (26, 1.83), "Al": (13, 1.61), "Mg": (12, 1.31), "Co": (27, 1.88),
    "Ni": (28, 1.91), "Mn": (25, 1.55), "Cr": (24, 1.66),
}

feat_df = pd.read_parquet(FEAT_PATH)
med = feat_df[FEATS_45].median()

ga = pd.read_csv(GA_CSV)

def featurize_row(row):
    d = med.to_dict()
    vf = float(row["target_vf"])
    pld = float(row["target_pld_A"])
    lcd = float(row["target_lcd_A"])
    dens = float(row["target_density_gcm3"])
    d.update({
        "void_fraction": vf, "pld": pld, "lcd": lcd, "density": dens,
        "pld_over_lcd": pld / max(lcd, 1e-6), "lcd_minus_pld": lcd - pld,
        "fg_halogen": float(row.get("fg_halogen", 0)),
        "fg_carbonyl": float(row.get("fg_carbonyl", 0)),
    })
    metal = str(row["metals"]).split(",")[0].strip()
    if metal in METAL_PROPS:
        d["metal_Z"], d["metal_EN"] = METAL_PROPS[metal]
    try:
        linkers = ast.literal_eval(str(row["linkers"]))
    except Exception:
        linkers = []
    mols = [Chem.MolFromSmiles(s) for s in linkers]
    mols = [m for m in mols if m is not None]
    if mols:
        d["MolWt"] = float(np.mean([Descriptors.MolWt(m) for m in mols]))
        d["MolLogP"] = float(np.mean([Descriptors.MolLogP(m) for m in mols]))
        d["TPSA"] = float(np.mean([Descriptors.TPSA(m) for m in mols]))
        d["NumHAcceptors"] = float(np.mean([rdMolDescriptors.CalcNumHBA(m) for m in mols]))
        d["NumHDonors"] = float(np.mean([rdMolDescriptors.CalcNumHBD(m) for m in mols]))
        d["NumAromaticRings"] = float(np.mean([rdMolDescriptors.CalcNumAromaticRings(m) for m in mols]))
        d["FractionCSP3"] = float(np.mean([rdMolDescriptors.CalcFractionCSP3(m) for m in mols]))
        d["NumRotatableBonds"] = float(np.mean([rdMolDescriptors.CalcNumRotatableBonds(m) for m in mols]))
        d["HeavyAtomCount"] = float(np.mean([m.GetNumHeavyAtoms() for m in mols]))
        d["NumHeteroatoms"] = float(np.mean([rdMolDescriptors.CalcNumHeteroatoms(m) for m in mols]))
        d["RingCount"] = float(np.mean([rdMolDescriptors.CalcNumRings(m) for m in mols]))
        d["NumAliphaticRings"] = float(np.mean([rdMolDescriptors.CalcNumAliphaticRings(m) for m in mols]))
        d["NumAromaticHeterocycles"] = float(np.mean([rdMolDescriptors.CalcNumAromaticHeterocycles(m) for m in mols]))
        d["BertzCT"] = float(np.mean([Descriptors.BertzCT(m) for m in mols]))
        d["LabuteASA"] = float(np.mean([Descriptors.LabuteASA(m) for m in mols]))
    return [d[f] for f in FEATS_45]

X = pd.DataFrame([featurize_row(r) for _, r in ga.iterrows()], columns=FEATS_45)

m_grp = xgb.XGBRegressor()
m_grp.load_model("models/xgb_chemplus45_split_group_mofid.json")
m_ood = xgb.XGBRegressor()
m_ood.load_model("models/xgb_chemplus45_split_ood_topology.json")

out = ga[["rank", "metals", "topology", "pred_co2_2p5bar", "target_vf", "target_pld_A", "target_lcd_A", "in_catalog"]].copy()
out["xgb_group_pred"] = np.round(m_grp.predict(X), 2)
out["xgb_ood_topo_pred"] = np.round(m_ood.predict(X), 2)
out["disagreement_std"] = np.round(out[["pred_co2_2p5bar", "xgb_group_pred", "xgb_ood_topo_pred"]].std(axis=1), 2)
out["status"] = "in_silico_proposal_needs_3D_CIF_and_GCMC"
out.to_csv(OUT_CSV, index=False)
print("=== De-Novo GA Cross-Scoring (Archived XGBoost Checkpoints; Proxy Tabular Check) ===")
print(out.to_string(index=False))
print(f"\nSaved -> {OUT_CSV}")
