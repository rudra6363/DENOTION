from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

RDLogger.DisableLog("rdApp.*")

db = Path.home() / "mofdb_cleaned/database"
res_dir = Path.home() / "denotion-mof/results"
res_dir.mkdir(parents=True, exist_ok=True)

TARGET = "co2_uptake_2p5bar"
PORE_FEATS = ["void_fraction", "pld", "lcd"]
PHYS_FEATS = ["density", "volume", "num_atoms"]
RDKIT_FEATS = [
    "MolWt", "MolLogP", "TPSA", "NumHAcceptors",
    "NumHDonors", "NumAromaticRings", "FractionCSP3", "NumRotatableBonds"
]

feat_cache = db / "hmof_co2_rdkit_features.parquet"

if feat_cache.exists():
    print(f"Loading cached RDKit features from {feat_cache}...")
    df = pd.read_parquet(feat_cache)
else:
    print("Loading canonical_dedup_co2.parquet & filtering to labeled hMOF rows...")
    raw = pd.read_parquet(db / "canonical_dedup_co2.parquet")
    df = raw[raw[TARGET].notna()].copy().reset_index(drop=True)
    print(f"Labeled CO2 rows: {len(df):,}")

    def extract_linker_desc(mofid_str):
        if not isinstance(mofid_str, str) or not mofid_str.strip():
            return [np.nan] * len(RDKIT_FEATS)
        smiles_part = mofid_str.split()[0]
        frags = [f for f in smiles_part.split(".") if f and f != "*"]
        best_mol, best_heavy = None, -1
        for f in frags:
            mol = Chem.MolFromSmiles(f)
            if mol is not None:
                hc = mol.GetNumHeavyAtoms()
                if hc > best_heavy:
                    best_mol, best_heavy = mol, hc
        if best_mol is None:
            return [np.nan] * len(RDKIT_FEATS)
        return [
            Descriptors.MolWt(best_mol),
            Descriptors.MolLogP(best_mol),
            Descriptors.TPSA(best_mol),
            Descriptors.NumHAcceptors(best_mol),
            Descriptors.NumHDonors(best_mol),
            Descriptors.NumAromaticRings(best_mol),
            Descriptors.FractionCSP3(best_mol),
            Descriptors.NumRotatableBonds(best_mol),
        ]

    print("Computing RDKit descriptors for largest organic linker fragment...")
    desc_vals = [extract_linker_desc(s) for s in df["mofid"]]
    desc_df = pd.DataFrame(desc_vals, columns=RDKIT_FEATS)
    df = pd.concat([df, desc_df], axis=1)
    n_valid = df["MolWt"].notna().sum()
    print(f"RDKit parsed OK: {n_valid:,} / {len(df):,} ({n_valid/len(df)*100:.1f}%)")
    df.to_parquet(feat_cache, index=False)
    print(f"Cached to {feat_cache}")

ALL_FEATS = PORE_FEATS + PHYS_FEATS + RDKIT_FEATS

def fit_eval(df_tr, df_te, feats, label, regime):
    # Fill rare missing RDKit values with TRAIN median (zero leakage)
    med = df_tr[feats].median()
    X_tr = df_tr[feats].fillna(med)
    X_te = df_te[feats].fillna(med)
    y_tr = df_tr[TARGET].values
    y_te = df_te[TARGET].values

    model = XGBRegressor(
        n_estimators=600,
        max_depth=8,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        tree_method="hist",
        device="cuda",
        random_state=42,
        n_jobs=8,
    )
    model.fit(X_tr, y_tr)
    pred = model.predict(X_te)
    return {
        "Regime": regime,
        "Feature_Set": label,
        "N_train": len(df_tr),
        "N_test": len(df_te),
        "R2": r2_score(y_te, pred),
        "RMSE": float(np.sqrt(mean_squared_error(y_te, pred))),
        "MAE": float(mean_absolute_error(y_te, pred)),
    }, pred

results = []
pred_frames = []

# 1. Random 80/20 on labeled hMOF (for CO2 Leakage Tax reference)
tr_idx, te_idx = train_test_split(df.index, test_size=0.2, random_state=42)
tr_r, te_r = df.loc[tr_idx], df.loc[te_idx]
for label, feats in [("pore_only_3", PORE_FEATS), ("pore_phys_rdkit_14", ALL_FEATS)]:
    row, _ = fit_eval(tr_r, te_r, feats, label, "dedup_random_80_20")
    results.append(row)

# 2–3. Frozen OOD splits with non-null CO2 test sets
for sp_name in ["split_group_mofid", "split_ood_topology"]:
    sp = pd.read_parquet(db / "ood_splits" / f"{sp_name}.parquet")
    scol = [c for c in sp.columns if c != "mof_id"][-1]
    m = df.merge(sp[["mof_id", scol]], on="mof_id", how="inner")
    tr = m[m[scol] == "train"].copy()
    te = m[m[scol] == "test"].copy()
    for label, feats in [("pore_only_3", PORE_FEATS), ("pore_phys_rdkit_14", ALL_FEATS)]:
        row, pred = fit_eval(tr, te, feats, label, sp_name)
        results.append(row)
        if label == "pore_phys_rdkit_14":
            pf = te[["mof_id", "mofid_core", "void_fraction", "pld", "lcd", TARGET]].copy()
            pf["regime"] = sp_name
            pf["xgb_pred"] = pred
            pf["abs_err"] = np.abs(pf[TARGET] - pf["xgb_pred"])
            pred_frames.append(pf)

res = pd.DataFrame(results)
res_path = res_dir / "xgb_co2_results.csv"
res.to_csv(res_path, index=False)

preds_all = pd.concat(pred_frames, ignore_index=True)
preds_path = res_dir / "xgb_co2_preds.parquet"
preds_all.to_parquet(preds_path, index=False)

print("\n=== XGBoost CO2 @ 2.5 bar Results ===")
print(res.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
print(f"\nSaved metrics to: {res_path}")
print(f"Saved test preds to: {preds_path} ({len(preds_all):,} rows)")
