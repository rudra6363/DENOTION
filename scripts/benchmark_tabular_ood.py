import os
import numpy as np
import pandas as pd
import xgboost as xgb
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

DEDUP_PATH = "/home/chem_sanket/mofdb_cleaned/database/canonical_dedup.parquet"
SPLIT_DIR = "/home/chem_sanket/mofdb_cleaned/database/ood_splits"

df = pd.read_parquet(DEDUP_PATH)
df["chem_only"] = df["mofid"].astype(str).str.split(";").str[0].str.split(" ").str[0]

print("Computing RDKit linker descriptors...", flush=True)
def rdkit_feats(smiles_str):
    frags = [f for f in str(smiles_str).split(".") if len(f) > 2]
    mols = [Chem.MolFromSmiles(f) for f in frags]
    mols = [m for m in mols if m is not None]
    if not mols:
        return [0.0]*7
    return [
        np.mean([Descriptors.MolWt(m) for m in mols]),
        np.mean([Descriptors.MolLogP(m) for m in mols]),
        np.mean([Descriptors.TPSA(m) for m in mols]),
        np.mean([Descriptors.FractionCSP3(m) for m in mols]),
        np.mean([Descriptors.NumAromaticRings(m) for m in mols]),
        np.mean([Descriptors.NumHAcceptors(m) for m in mols]),
        np.mean([Descriptors.NumHDonors(m) for m in mols]),
    ]

rd_arr = np.vstack([rdkit_feats(s) for s in df["chem_only"]])
geom_arr = df[["void_fraction", "pld", "lcd"]].values
y_all = df["surface_area_m2g"].values

xgb_params = {
    "device": "cuda", "tree_method": "hist",
    "learning_rate": 0.05, "max_depth": 8,
    "objective": "reg:squarederror", "eval_metric": "rmse"
}

splits = [
    ("mofid_core", "split_group_mofid.parquet"),
    ("topology_OOD", "split_ood_topology.parquet"),
    ("metal_OOD", "split_ood_metal.parquet"),
    ("source_hMOF->tobmof", "split_ood_source.parquet"),
]

results = []
for sname, sfname in splits:
    sp = pd.read_parquet(os.path.join(SPLIT_DIR, sfname))
    tr_mask = (sp["split"] == "train").values
    te_mask = (sp["split"] == "test").values

    vec = TfidfVectorizer(max_features=1000, token_pattern=r'(?u)\b\w+\b|[.\-\*\[\]\(\)=+]')
    M_tr = vec.fit_transform(df.loc[tr_mask, "chem_only"])
    M_te = vec.transform(df.loc[te_mask, "chem_only"])
    y_tr, y_te = y_all[tr_mask], y_all[te_mask]

    configs = [
        ("XGB_Chem_TFIDF", M_tr, M_te),
        ("XGB_Chem_TFIDF+RDKit", hstack([M_tr, csr_matrix(rd_arr[tr_mask])]).tocsr(),
                                 hstack([M_te, csr_matrix(rd_arr[te_mask])]).tocsr()),
        ("XGB_Zeo+++Chem+RDKit", hstack([csr_matrix(geom_arr[tr_mask]), csr_matrix(rd_arr[tr_mask]), M_tr]).tocsr(),
                                 hstack([csr_matrix(geom_arr[te_mask]), csr_matrix(rd_arr[te_mask]), M_te]).tocsr()),
    ]
    for mname, X_tr, X_te in configs:
        model = xgb.train(xgb_params, xgb.DMatrix(X_tr, label=y_tr), num_boost_round=600, verbose_eval=False)
        preds = model.predict(xgb.DMatrix(X_te))
        results.append((sname, mname, r2_score(y_te, preds), np.sqrt(mean_squared_error(y_te, preds)), mean_absolute_error(y_te, preds)))

    rf = RandomForestRegressor(n_estimators=200, max_depth=20, n_jobs=32, random_state=42)
    rf.fit(np.hstack([geom_arr[tr_mask], rd_arr[tr_mask]]), y_tr)
    p_rf = rf.predict(np.hstack([geom_arr[te_mask], rd_arr[te_mask]]))
    results.append((sname, "RF_Zeo+++RDKit", r2_score(y_te, p_rf), np.sqrt(mean_squared_error(y_te, p_rf)), mean_absolute_error(y_te, p_rf)))

print("\n=== Task 5 Tabular OOD Benchmark ===")
for sname, mname, r2, rmse, mae in results:
    print(f"{sname:20s} | {mname:22s} | R2={r2:7.4f} | RMSE={rmse:7.2f} | MAE={mae:7.2f}")
