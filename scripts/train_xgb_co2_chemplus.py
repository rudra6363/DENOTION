import re
from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from xgboost import XGBRegressor

RDLogger.DisableLog("rdApp.*")

db = Path.home() / "mofdb_cleaned/database"
res_dir = Path.home() / "denotion-mof/results"
res_dir.mkdir(parents=True, exist_ok=True)

TARGET = "co2_uptake_2p5bar"
BASE_14 = [
    "void_fraction", "pld", "lcd", "density", "volume", "num_atoms",
    "MolWt", "MolLogP", "TPSA", "NumHAcceptors",
    "NumHDonors", "NumAromaticRings", "FractionCSP3", "NumRotatableBonds",
]

# Fast Pauling EN and atomic number lookup for common MOF elements
Z_MAP = {
    "H":1,"He":2,"Li":3,"Be":4,"B":5,"C":6,"N":7,"O":8,"F":9,"Na":11,"Mg":12,
    "Al":13,"Si":14,"P":15,"S":16,"Cl":17,"K":19,"Ca":20,"Sc":21,"Ti":22,"V":23,
    "Cr":24,"Mn":25,"Fe":26,"Co":27,"Ni":28,"Cu":29,"Zn":30,"Ga":31,"Ge":32,
    "As":33,"Se":34,"Br":35,"Sr":38,"Y":39,"Zr":40,"Nb":41,"Mo":42,"Ag":47,
    "Cd":48,"In":49,"Sn":50,"I":53,"Ba":56,"La":57,"Ce":58,"Nd":60,"Sm":62,
    "Eu":63,"Gd":64,"Tb":65,"Dy":66,"Er":68,"Yb":70,"Hf":72,"W":74,"Pt":78,
    "Au":79,"Pb":82,"Bi":83,"U":92,
}
EN_MAP = {
    "H":2.20,"Li":0.98,"Be":1.57,"B":2.04,"C":2.55,"N":3.04,"O":3.44,"F":3.98,
    "Na":0.93,"Mg":1.31,"Al":1.61,"Si":1.90,"P":2.19,"S":2.58,"Cl":3.16,"K":0.82,
    "Ca":1.00,"Sc":1.36,"Ti":1.54,"V":1.63,"Cr":1.66,"Mn":1.55,"Fe":1.83,"Co":1.88,
    "Ni":1.91,"Cu":1.90,"Zn":1.65,"Ga":1.81,"Ge":2.01,"As":2.18,"Se":2.55,"Br":2.96,
    "Sr":0.95,"Y":1.22,"Zr":1.33,"Nb":1.60,"Mo":2.16,"Ag":1.93,"Cd":1.69,"In":1.78,
    "Sn":1.96,"I":2.66,"Ba":0.89,"La":1.10,"Ce":1.12,"Nd":1.14,"Sm":1.17,"Eu":1.20,
    "Gd":1.20,"Tb":1.20,"Dy":1.22,"Er":1.24,"Yb":1.10,"Hf":1.30,"W":2.36,"Pt":2.28,
    "Au":2.54,"Pb":2.33,"Bi":2.02,"U":1.38,
}
NON_METALS = {"H","He","B","C","N","O","F","Si","P","S","Cl","As","Se","Br","I","Te"}
HALOGENS = {"F","Cl","Br","I"}
ELEM_RE = re.compile(r"([A-Z][a-z]?)(\d*\.?\d*)")

SMARTS_PATTERNS = {
    "fg_amine": Chem.MolFromSmarts("[NX3;H2,H1;!$(NC=O)]"),
    "fg_nitro": Chem.MolFromSmarts("[$([NX3](=O)=O),$([NX3+](=O)[O-])]"),
    "fg_hydroxyl": Chem.MolFromSmarts("[OX2H]"),
    "fg_carbonyl": Chem.MolFromSmarts("[CX3]=[OX1]"),
    "fg_halogen": Chem.MolFromSmarts("[F,Cl,Br,I]"),
    "fg_arom_N": Chem.MolFromSmarts("[n]"),
}

cache_path = db / "hmof_co2_chemplus_features.parquet"

if cache_path.exists():
    print(f"Loading cached chem+ features from {cache_path}...")
    df = pd.read_parquet(cache_path)
else:
    print("Loading hmof_co2_rdkit_features.parquet...")
    df = pd.read_parquet(db / "hmof_co2_rdkit_features.parquet").copy()

    # 1. Pore-geometry interaction ratios
    df["pld_over_lcd"] = df["pld"] / np.maximum(df["lcd"], 1e-6)
    df["lcd_minus_pld"] = df["lcd"] - df["pld"]
    df["vol_per_atom"] = df["volume"] / np.maximum(df["num_atoms"], 1.0)

    # 2. Fast formula stoichiometry & electronegativity
    stoich_cols = [
        "frac_C","frac_H","frac_O","frac_N","frac_hal","frac_metal",
        "O_over_C","N_over_C","H_over_C","hal_over_C","metal_over_C",
        "mean_EN","mean_Z","metal_Z","metal_EN",
    ]
    def parse_formula(fstr):
        if not isinstance(fstr, str):
            return [np.nan] * len(stoich_cols)
        counts = {}
        for el, num in ELEM_RE.findall(fstr):
            if el not in Z_MAP:
                continue
            counts[el] = counts.get(el, 0.0) + (float(num) if num else 1.0)
        tot = sum(counts.values())
        if tot <= 0:
            return [np.nan] * len(stoich_cols)
        c_cnt = counts.get("C", 0.0)
        h_cnt = counts.get("H", 0.0)
        o_cnt = counts.get("O", 0.0)
        n_cnt = counts.get("N", 0.0)
        hal_cnt = sum(counts.get(e, 0.0) for e in HALOGENS)
        metals = {e: v for e, v in counts.items() if e not in NON_METALS}
        m_cnt = sum(metals.values())
        mean_en = sum(EN_MAP.get(e, 2.0) * v for e, v in counts.items()) / tot
        mean_z = sum(Z_MAP.get(e, 6) * v for e, v in counts.items()) / tot
        if metals:
            dom_m = max(metals, key=metals.get)
            m_z, m_en = float(Z_MAP.get(dom_m, np.nan)), float(EN_MAP.get(dom_m, np.nan))
        else:
            m_z, m_en = np.nan, np.nan
        denom_c = max(c_cnt, 1.0)
        return [
            c_cnt/tot, h_cnt/tot, o_cnt/tot, n_cnt/tot, hal_cnt/tot, m_cnt/tot,
            o_cnt/denom_c, n_cnt/denom_c, h_cnt/denom_c, hal_cnt/denom_c, m_cnt/denom_c,
            mean_en, mean_z, m_z, m_en,
        ]

    print("Parsing formula stoichiometry & metal node properties...")
    stoich_df = pd.DataFrame([parse_formula(s) for s in df["formula"]], columns=stoich_cols)

    # 3. Richer RDKit linker descriptors + CO2-philic functional groups
    rd2_cols = [
        "HeavyAtomCount","NumHeteroatoms","RingCount","NumAliphaticRings",
        "NumAromaticHeterocycles","BertzCT","LabuteASA",
        "fg_amine","fg_nitro","fg_hydroxyl","fg_carbonyl","fg_halogen","fg_arom_N",
    ]
    def extract_rd2(mofid_str):
        if not isinstance(mofid_str, str) or not mofid_str.strip():
            return [np.nan] * len(rd2_cols)
        frags = [f for f in mofid_str.split()[0].split(".") if f and f != "*"]
        best_mol, best_hc = None, -1
        for f in frags:
            mol = Chem.MolFromSmiles(f)
            if mol is not None and mol.GetNumHeavyAtoms() > best_hc:
                best_mol, best_hc = mol, mol.GetNumHeavyAtoms()
        if best_mol is None:
            return [np.nan] * len(rd2_cols)
        vals = [
            Descriptors.HeavyAtomCount(best_mol),
            Descriptors.NumHeteroatoms(best_mol),
            Descriptors.RingCount(best_mol),
            Descriptors.NumAliphaticRings(best_mol),
            Descriptors.NumAromaticHeterocycles(best_mol),
            Descriptors.BertzCT(best_mol),
            Descriptors.LabuteASA(best_mol),
        ]
        for key in ["fg_amine","fg_nitro","fg_hydroxyl","fg_carbonyl","fg_halogen","fg_arom_N"]:
            pat = SMARTS_PATTERNS[key]
            vals.append(len(best_mol.GetSubstructMatches(pat)) if pat is not None else 0)
        return vals

    print("Computing richer RDKit + CO2-philic functional group features...")
    rd2_df = pd.DataFrame([extract_rd2(s) for s in df["mofid"]], columns=rd2_cols)

    df = pd.concat([df.reset_index(drop=True), stoich_df, rd2_df], axis=1)
    df.to_parquet(cache_path, index=False)
    print(f"Cached enriched dataset to {cache_path} | shape={df.shape}")

ALL_FEATS = BASE_14 + [
    "pld_over_lcd", "lcd_minus_pld", "vol_per_atom",
    "frac_C","frac_H","frac_O","frac_N","frac_hal","frac_metal",
    "O_over_C","N_over_C","H_over_C","hal_over_C","metal_over_C",
    "mean_EN","mean_Z","metal_Z","metal_EN",
    "HeavyAtomCount","NumHeteroatoms","RingCount","NumAliphaticRings",
    "NumAromaticHeterocycles","BertzCT","LabuteASA",
    "fg_amine","fg_nitro","fg_hydroxyl","fg_carbonyl","fg_halogen","fg_arom_N",
]
print(f"Total features: {len(ALL_FEATS)} (surface_area_m2g strictly EXCLUDED)\n")

base_ref = {"split_group_mofid": 0.9364, "split_ood_topology": 0.8656}
rows, pred_frames = [], []

for sp_name in ["split_group_mofid", "split_ood_topology"]:
    sp = pd.read_parquet(db / "ood_splits" / f"{sp_name}.parquet")
    scol = [c for c in sp.columns if c != "mof_id"][-1]
    m = df.merge(sp[["mof_id", scol]], on="mof_id", how="inner")
    tr = m[m[scol] == "train"].copy()
    te = m[m[scol] == "test"].copy()

    med = tr[ALL_FEATS].median()
    X_tr = tr[ALL_FEATS].fillna(med)
    X_te = te[ALL_FEATS].fillna(med)
    y_tr = tr[TARGET].values
    y_te = te[TARGET].values

    model = XGBRegressor(
        n_estimators=1000,
        max_depth=8,
        learning_rate=0.04,
        subsample=0.8,
        colsample_bytree=0.8,
        tree_method="hist",
        device="cuda",
        random_state=42,
        n_jobs=8,
    )
    model.fit(X_tr, y_tr)
    model_dir = Path.home() / "denotion-mof/models"
    model_dir.mkdir(parents=True, exist_ok=True)
    model.save_model(str(model_dir / f"xgb_chemplus45_{sp_name}.json"))
    pred = model.predict(X_te)
    r2 = float(r2_score(y_te, pred))
    rmse = float(np.sqrt(mean_squared_error(y_te, pred)))
    mae = float(mean_absolute_error(y_te, pred))
    delta = r2 - base_ref[sp_name]

    rows.append({
        "Regime": sp_name, "N_features": len(ALL_FEATS),
        "N_train": len(tr), "N_test": len(te),
        "R2": r2, "Delta_vs_14feat": delta, "RMSE": rmse, "MAE": mae,
    })

    pf = te[["mof_id", TARGET]].copy()
    pf["regime"] = sp_name
    pf["xgb_chemplus_pred"] = pred
    pred_frames.append(pf)

    if sp_name == "split_ood_topology":
        imp = pd.Series(model.feature_importances_, index=ALL_FEATS).sort_values(ascending=False)
        print("=== Top 12 Features on split_ood_topology ===")
        for feat, val in imp.head(12).items():
            print(f"  {feat:24s}: {val:.4f}")
        print()

res = pd.DataFrame(rows)
res.to_csv(res_dir / "xgb_co2_chemplus_results.csv", index=False)
pd.concat(pred_frames, ignore_index=True).to_parquet(res_dir / "xgb_co2_chemplus_preds.parquet", index=False)

print("=== XGBoost CO2 @ 2.5 bar: 45-Feature Chem+ Upgrade ===")
print(res.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
