from pathlib import Path
import numpy as np, pandas as pd, xgboost as xgb
from scipy.stats import spearmanr
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

CORE_CSV = Path.home() / "mofdb_cleaned/coremof/2019-11-01-ASR-public_12020.csv"
DEDUP = Path.home() / "mofdb_cleaned/database/canonical_dedup.parquet"
OUT_CSV = Path("results/coremof_zero_shot_gsa_dedup.csv")

core = pd.read_csv(CORE_CSV)
c_df = core[["AV_VF", "PLD", "LCD", "ASA_m2_g"]].copy()
c_df.columns = ["void_fraction", "pld", "lcd", "surface_area_m2g"]
c_df = c_df.apply(pd.to_numeric, errors="coerce").dropna()
c_df = c_df[c_df["surface_area_m2g"] >= 0]

dedup = pd.read_parquet(DEDUP)
is_hmof = dedup["mof_id"].astype(str).str.lower().str.startswith("hmof")
hmof_only = dedup[is_hmof][["void_fraction", "pld", "lcd", "surface_area_m2g"]].dropna()
both_df = dedup[["void_fraction", "pld", "lcd", "surface_area_m2g"]].dropna()

rows = []
for name, tr in [("hMOF_dedup_only", hmof_only), ("hMOF_plus_ToBMOF_dedup", both_df)]:
    m = xgb.XGBRegressor(n_estimators=500, max_depth=8, learning_rate=0.05,
                         subsample=0.8, colsample_bytree=0.8, tree_method="hist",
                         random_state=42, n_jobs=8)
    m.fit(tr[["void_fraction", "pld", "lcd"]], tr["surface_area_m2g"])
    pred = m.predict(c_df[["void_fraction", "pld", "lcd"]])
    r2 = float(r2_score(c_df["surface_area_m2g"], pred))
    rmse = float(np.sqrt(mean_squared_error(c_df["surface_area_m2g"], pred)))
    mae = float(mean_absolute_error(c_df["surface_area_m2g"], pred))
    rho, _ = spearmanr(c_df["surface_area_m2g"], pred)
    print(f"{name:24s} | N_tr={len(tr):6,} -> CoRE={len(c_df):6,} | R2={r2:.4f} | RMSE={rmse:.2f} | MAE={mae:.2f} | rho={rho:.4f}")
    rows.append({"train_set": name, "N_train": len(tr), "N_test": len(c_df),
                 "R2": r2, "RMSE": rmse, "MAE": mae, "spearman_rho": rho})

pd.DataFrame(rows).to_csv(OUT_CSV, index=False)
print(f"Saved -> {OUT_CSV}")
