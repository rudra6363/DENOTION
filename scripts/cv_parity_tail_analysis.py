import os
import numpy as np
import pandas as pd
import xgboost as xgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

DEDUP_PATH = "/home/chem_sanket/mofdb_cleaned/database/canonical_dedup.parquet"
OUT_CSV = "/home/chem_sanket/task6_tail_errors.csv"
OUT_PNG = "/home/chem_sanket/task6_parity.png"

print("Loading canonical_dedup.parquet...", flush=True)
df = pd.read_parquet(DEDUP_PATH)
df["chem_only"] = df["mofid"].astype(str).str.split(";").str[0].str.split(" ").str[0]

print("Computing RDKit linker descriptors...", flush=True)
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

rd_arr = np.vstack([rdkit_feats(s) for s in df["chem_only"]])
geom_arr = df[["void_fraction", "pld", "lcd"]].values
y_all = df["surface_area_m2g"].values
groups = df["mofid_core"].astype(str).values

xgb_params = {
    "device": "cuda", "tree_method": "hist",
    "learning_rate": 0.05, "max_depth": 8,
    "objective": "reg:squarederror", "eval_metric": "rmse"
}

gkf = GroupKFold(n_splits=5)
models = ["XGB_Chem_TFIDF+RDKit", "XGB_Zeo+++Chem+RDKit"]
metrics = {m: {"r2": [], "rmse": [], "mae": []} for m in models}
oof_preds = {m: np.zeros(len(df)) for m in models}

for fold, (tr_idx, te_idx) in enumerate(gkf.split(df, y_all, groups), 1):
    vec = TfidfVectorizer(max_features=1000, token_pattern=r'(?u)\b\w+\b|[.\-\*\[\]\(\)=+]')
    M_tr = vec.fit_transform(df.iloc[tr_idx]["chem_only"])
    M_te = vec.transform(df.iloc[te_idx]["chem_only"])
    y_tr, y_te = y_all[tr_idx], y_all[te_idx]

    X_configs = {
        "XGB_Chem_TFIDF+RDKit": (
            hstack([M_tr, csr_matrix(rd_arr[tr_idx])]).tocsr(),
            hstack([M_te, csr_matrix(rd_arr[te_idx])]).tocsr(),
        ),
        "XGB_Zeo+++Chem+RDKit": (
            hstack([csr_matrix(geom_arr[tr_idx]), csr_matrix(rd_arr[tr_idx]), M_tr]).tocsr(),
            hstack([csr_matrix(geom_arr[te_idx]), csr_matrix(rd_arr[te_idx]), M_te]).tocsr(),
        ),
    }
    for mname, (X_tr, X_te) in X_configs.items():
        bst = xgb.train(xgb_params, xgb.DMatrix(X_tr, label=y_tr), num_boost_round=600, verbose_eval=False)
        preds = bst.predict(xgb.DMatrix(X_te))
        oof_preds[mname][te_idx] = preds
        r2 = r2_score(y_te, preds)
        rmse = np.sqrt(mean_squared_error(y_te, preds))
        mae = mean_absolute_error(y_te, preds)
        metrics[mname]["r2"].append(r2)
        metrics[mname]["rmse"].append(rmse)
        metrics[mname]["mae"].append(mae)
        print(f"Fold {fold} | {mname:22s} | R2={r2:.4f} | RMSE={rmse:.2f} | MAE={mae:.2f}", flush=True)

print("\n=== Task 6: 5-Fold GroupKFold (mofid_core) Summary ===")
for mname in models:
    r2_m, r2_s = np.mean(metrics[mname]["r2"]), np.std(metrics[mname]["r2"])
    rmse_m, rmse_s = np.mean(metrics[mname]["rmse"]), np.std(metrics[mname]["rmse"])
    mae_m, mae_s = np.mean(metrics[mname]["mae"]), np.std(metrics[mname]["mae"])
    print(f"{mname:22s} | R2={r2_m:.4f} ± {r2_s:.4f} | RMSE={rmse_m:.2f} ± {rmse_s:.2f} | MAE={mae_m:.2f} ± {mae_s:.2f}")

# Top-5% tail error analysis on full OOF predictions (XGB_Zeo+++Chem+RDKit)
abs_err = np.abs(y_all - oof_preds["XGB_Zeo+++Chem+RDKit"])
thresh = np.percentile(abs_err, 95)
tail_mask = abs_err >= thresh
tail_df = df.loc[tail_mask, ["mof_id", "mofid_core", "surface_area_m2g", "void_fraction", "pld", "lcd", "density"]].copy()
tail_df["pred_zeo_chem"] = oof_preds["XGB_Zeo+++Chem+RDKit"][tail_mask]
tail_df["abs_error"] = abs_err[tail_mask]
tail_df = tail_df.sort_values("abs_error", ascending=False)
tail_df.to_csv(OUT_CSV, index=False)
print(f"\nTop-5% tail error threshold: {thresh:.2f} m2/g | n={tail_mask.sum()} | Mean tail MAE={abs_err[tail_mask].mean():.2f} m2/g")
print(f"Saved tail errors -> {OUT_CSV}")

# Parity plots
fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=150)
for ax, mname in zip(axes, models):
    preds = oof_preds[mname]
    ax.hexbin(y_all, preds, gridsize=60, cmap="viridis", mincnt=1, bins="log")
    lims = [0, max(y_all.max(), preds.max())]
    ax.plot(lims, lims, "r--", lw=1.2)
    ax.set_title(f"{mname}\nR²={np.mean(metrics[mname]['r2']):.4f} ± {np.std(metrics[mname]['r2']):.4f}")
    ax.set_xlabel("True Surface Area (m²/g)")
    ax.set_ylabel("Predicted Surface Area (m²/g)")
plt.tight_layout()
plt.savefig(OUT_PNG, dpi=300, bbox_inches='tight')
print(f"Saved parity plot -> {OUT_PNG}")
