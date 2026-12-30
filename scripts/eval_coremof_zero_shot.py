from pathlib import Path
import numpy as np, pandas as pd, xgboost as xgb
from scipy.stats import spearmanr
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

CORE_CSV = Path.home() / "mofdb_cleaned/coremof/2019-11-01-ASR-public_12020.csv"
MASTER = Path.home() / "mofdb_cleaned/database/mof_master_table.parquet"
TARGETS = Path.home() / "mofdb_cleaned/database/json_targets_master.parquet"
OUT_CSV = Path("results/coremof_zero_shot_gsa.csv")

core = pd.read_csv(CORE_CSV)
print(f"Loaded CoRE MOF 2019: {len(core):,} rows x {len(core.columns)} cols")
print("Columns:", list(core.columns))

def find_col(df, candidates):
    low = {c.lower().strip(): c for c in df.columns}
    for cand in candidates:
        for k, v in low.items():
            if cand in k:
                return v
    return None

c_vf  = find_col(core, ["vf", "void_fraction", "voidfrac", "av_volume_fraction", "nasa"])
c_pld = find_col(core, ["pld", "largest_free_sphere", "lfs"])
c_lcd = find_col(core, ["lcd", "largest_included_sphere", "lis"])
c_gsa = find_col(core, ["asa_m2_g", "asa_m2g", "gsa", "surface_area_m2g", "sa_m2_g", "asa_gravimetric"])

print(f"\nMapped columns -> VF={c_vf} | PLD={c_pld} | LCD={c_lcd} | GSA={c_gsa}")
if not all([c_vf, c_pld, c_lcd, c_gsa]):
    raise SystemExit("Could not auto-map all 4 columns — paste the printed column list above and I'll pin them exactly.")

c_df = core[[c_vf, c_pld, c_lcd, c_gsa]].copy()
c_df.columns = ["void_fraction", "pld", "lcd", "surface_area_m2g"]
c_df = c_df.apply(pd.to_numeric, errors="coerce").dropna()
c_df = c_df[c_df["surface_area_m2g"] >= 0]
print(f"Clean CoRE MOF test rows: {len(c_df):,}")

hmof = pd.merge(pd.read_parquet(MASTER), pd.read_parquet(TARGETS), on="mof_id", how="inner")
if "source" in hmof.columns:
    hmof = hmof[hmof["source"].str.lower().str.contains("hmof", na=False)]
hmof = hmof[["void_fraction", "pld", "lcd", "surface_area_m2g"]].dropna()
print(f"hMOF training rows: {len(hmof):,}")

X_tr, y_tr = hmof[["void_fraction", "pld", "lcd"]], hmof["surface_area_m2g"]
X_te, y_te = c_df[["void_fraction", "pld", "lcd"]], c_df["surface_area_m2g"]

model = xgb.XGBRegressor(
    n_estimators=500, max_depth=8, learning_rate=0.05,
    subsample=0.8, colsample_bytree=0.8, tree_method="hist", random_state=42, n_jobs=8
)
model.fit(X_tr, y_tr)
pred = model.predict(X_te)

r2 = float(r2_score(y_te, pred))
rmse = float(np.sqrt(mean_squared_error(y_te, pred)))
mae = float(mean_absolute_error(y_te, pred))
rho, pval = spearmanr(y_te, pred)

print("\n=== ZERO-SHOT TRANSFER: hMOF -> Experimental CoRE MOF 2019 (GSA, pore_only_3) ===")
print(f"  N_train (hMOF)     : {len(X_tr):,}")
print(f"  N_test (CoRE 2019) : {len(X_te):,}")
print(f"  R²                 : {r2:.4f}")
print(f"  RMSE (m²/g)        : {rmse:.2f}")
print(f"  MAE (m²/g)         : {mae:.2f}")
print(f"  Spearman ρ         : {rho:.4f} (p={pval:.2e})")
print(f"  GSA mean/median    : hMOF={y_tr.mean():.1f}/{y_tr.median():.1f} vs CoRE={y_te.mean():.1f}/{y_te.median():.1f}")

pd.DataFrame([{
    "train_source": "hMOF", "test_source": "CoRE_MOF_2019_ASR",
    "model": "XGBoost_pore_only_3", "N_train": len(X_tr), "N_test": len(X_te),
    "R2": r2, "RMSE": rmse, "MAE": mae, "spearman_rho": rho, "spearman_p": pval,
}]).to_csv(OUT_CSV, index=False)
print(f"Saved -> {OUT_CSV}")
