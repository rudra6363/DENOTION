import numpy as np
import pandas as pd
import xgboost as xgb
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from rdkit import Chem
from rdkit.Chem import Descriptors

DEDUP_PATH = "/home/chem_sanket/mofdb_cleaned/database/canonical_dedup.parquet"
OUT_PNG = "/home/chem_sanket/task7_shap_summary.png"
OUT_CSV = "/home/chem_sanket/task7_shap_importance.csv"

print("Loading canonical_dedup.parquet...", flush=True)
df = pd.read_parquet(DEDUP_PATH)
df["chem_only"] = df["mofid"].astype(str).str.split(";").str[0].str.split(" ").str[0]

def rdkit_feats(smiles_str):
    frags = [f for f in str(smiles_str).split(".") if len(f) > 2]
    mols = [Chem.MolFromSmiles(f) for f in frags]
    mols = [m for m in mols if m is not None]
    if not mols:
        return [0.0] * 7
    return [
        np.mean([Descriptors.MolWt(m) for m in mols]),
        np.mean([Descriptors.MolLogP(m) for m in mols]),
        np.mean([Descriptors.TPSA(m) for m in mols]),
        np.mean([Descriptors.FractionCSP3(m) for m in mols]),
        np.mean([Descriptors.NumAromaticRings(m) for m in mols]),
        np.mean([Descriptors.NumHAcceptors(m) for m in mols]),
        np.mean([Descriptors.NumHDonors(m) for m in mols]),
    ]

feat_names = [
    "void_fraction", "pld", "lcd",
    "MolWt", "MolLogP", "TPSA", "FractionCSP3",
    "NumAromaticRings", "NumHAcceptors", "NumHDonors"
]
print("Computing RDKit descriptors...", flush=True)
rd_arr = np.vstack([rdkit_feats(s) for s in df["chem_only"]])
geom_arr = df[["void_fraction", "pld", "lcd"]].values
X = pd.DataFrame(np.hstack([geom_arr, rd_arr]), columns=feat_names)
y = df["surface_area_m2g"].values

print("Training XGBoost surrogate on Zeo++ + RDKit...", flush=True)
model = xgb.XGBRegressor(
    n_estimators=400, max_depth=8, learning_rate=0.05,
    tree_method="hist", device="cuda", random_state=42
)
model.fit(X, y)

# Subsample 10,000 MOFs for exact, fast TreeSHAP
idx = np.random.RandomState(42).choice(len(X), size=min(10000, len(X)), replace=False)
X_sub = X.iloc[idx]
print(f"Computing TreeSHAP on {len(X_sub)} samples...", flush=True)
contribs = model.get_booster().predict(xgb.DMatrix(X_sub), pred_contribs=True)
shap_values = contribs[:, :-1]  # last column is base_value (bias)

mean_abs = np.abs(shap_values).mean(axis=0)
imp = pd.DataFrame({"feature": feat_names, "mean_abs_shap": mean_abs}).sort_values("mean_abs_shap", ascending=False)
imp.to_csv(OUT_CSV, index=False)

print("\n=== Task 7: Mean |SHAP| Feature Importance (m2/g) ===")
print(imp.to_string(index=False))

plt.figure(figsize=(10, 6), dpi=150)
shap.summary_plot(shap_values, X_sub, show=False)
plt.tight_layout()
plt.savefig(OUT_PNG, dpi=300, bbox_inches="tight")
print(f"\nSaved SHAP plot -> {OUT_PNG}")
print(f"Saved importance CSV -> {OUT_CSV}")
