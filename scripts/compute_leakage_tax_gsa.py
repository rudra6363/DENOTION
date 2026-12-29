from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

db = Path.home() / "mofdb_cleaned/database"
TARGET = "surface_area_m2g"
FEATURES = ["density", "volume", "num_atoms", "void_fraction", "pld", "lcd"]

raw = pd.read_parquet(db / "json_targets_master.parquet")
dedup = pd.read_parquet(db / "canonical_dedup.parquet")

common_feats = [c for c in FEATURES if c in raw.columns and c in dedup.columns]
print(f"Target: {TARGET} | Features ({len(common_feats)}): {common_feats}")

raw_valid = raw.dropna(subset=[TARGET] + common_feats).copy()
dedup_valid = dedup.dropna(subset=[TARGET] + common_feats).copy()
print(f"Raw valid rows: {len(raw_valid):,} | Dedup valid rows: {len(dedup_valid):,}\n")

def fit_eval(name, X_tr, y_tr, X_te, y_te):
    model = XGBRegressor(
        n_estimators=400,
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
    r2 = r2_score(y_te, pred)
    rmse = float(np.sqrt(mean_squared_error(y_te, pred)))
    mae = float(mean_absolute_error(y_te, pred))
    return {
        "Regime": name,
        "N_train": len(X_tr),
        "N_test": len(X_te),
        "R2": r2,
        "RMSE": rmse,
        "MAE": mae,
    }

rows = []

# 1. Raw random 80/20 (maximum leakage)
tr_idx, te_idx = train_test_split(raw_valid.index, test_size=0.2, random_state=42)
rows.append(fit_eval(
    "raw_random_80_20",
    raw_valid.loc[tr_idx, common_feats], raw_valid.loc[tr_idx, TARGET],
    raw_valid.loc[te_idx, common_feats], raw_valid.loc[te_idx, TARGET],
))

# 2. Deduped 127k random 80/20
tr_idx, te_idx = train_test_split(dedup_valid.index, test_size=0.2, random_state=42)
rows.append(fit_eval(
    "dedup_random_80_20",
    dedup_valid.loc[tr_idx, common_feats], dedup_valid.loc[tr_idx, TARGET],
    dedup_valid.loc[te_idx, common_feats], dedup_valid.loc[te_idx, TARGET],
))

# 3–6. Frozen OOD splits on canonical_dedup
for sp_name in ["split_group_mofid", "split_ood_topology", "split_ood_metal", "split_ood_source"]:
    sp = pd.read_parquet(db / "ood_splits" / f"{sp_name}.parquet")
    scol = [c for c in sp.columns if c != "mof_id"][-1]
    m = dedup_valid.merge(sp[["mof_id", scol]], on="mof_id", how="inner")
    tr = m[m[scol] == "train"]
    te = m[m[scol] == "test"]
    rows.append(fit_eval(
        sp_name,
        tr[common_feats], tr[TARGET],
        te[common_feats], te[TARGET],
    ))

res = pd.DataFrame(rows)
base_r2 = res.loc[res["Regime"] == "raw_random_80_20", "R2"].iloc[0]
res["Leakage_Tax_R2"] = res["R2"] - base_r2

out_csv = Path.home() / "denotion-mof/results/leakage_tax_gsa.csv"
out_csv.parent.mkdir(parents=True, exist_ok=True)
res.to_csv(out_csv, index=False)

print("=== GSA Leakage Tax Table (XGBoost, same geometric features) ===")
print(res.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
print(f"\nSaved to: {out_csv}")
