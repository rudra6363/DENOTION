import os, time
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

FEAT_PATH = "/home/chem_sanket/mofdb_cleaned/database/hmof_co2_chemplus_features.parquet"
SPLIT_DIR = "/home/chem_sanket/mofdb_cleaned/database/ood_splits"
OUT_CSV = "/home/chem_sanket/denotion-mof/results/xgb_baseline_tuning.csv"

TARGET = "co2_uptake_2p5bar"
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

CONFIGS = [
    {"name": "xgb_d8_n500",    "max_depth": 8,  "n_estimators": 500,  "lr": 0.05, "subsample": 0.8, "colsample": 0.8, "reg_lambda": 1.0},
    {"name": "xgb_d10_n1500",  "max_depth": 10, "n_estimators": 1500, "lr": 0.03, "subsample": 0.8, "colsample": 0.7, "reg_lambda": 5.0},
    {"name": "xgb_d12_n2000",  "max_depth": 12, "n_estimators": 2000, "lr": 0.02, "subsample": 0.8, "colsample": 0.7, "reg_lambda": 10.0},
]

feat_df = pd.read_parquet(FEAT_PATH).set_index("mof_id")
rows = []

for split_name, split_file in [
    ("split_group_mofid", "split_group_mofid.parquet"),
    ("split_ood_topology", "split_ood_topology.parquet"),
]:
    sp = pd.read_parquet(os.path.join(SPLIT_DIR, split_file))
    tr_ids = [m for m in sp.loc[sp["split"] == "train", "mof_id"] if m in feat_df.index]
    te_ids = [m for m in sp.loc[sp["split"] == "test", "mof_id"] if m in feat_df.index]

    X_tr = feat_df.loc[tr_ids, FEATS_45].copy()
    med = X_tr.median()
    X_tr = X_tr.fillna(med)
    X_te = feat_df.loc[te_ids, FEATS_45].fillna(med)
    y_tr = feat_df.loc[tr_ids, TARGET].values.astype(np.float32)
    y_te = feat_df.loc[te_ids, TARGET].values.astype(np.float32)

    for cfg in CONFIGS:
        t0 = time.time()
        m = xgb.XGBRegressor(
            n_estimators=cfg["n_estimators"],
            max_depth=cfg["max_depth"],
            learning_rate=cfg["lr"],
            subsample=cfg["subsample"],
            colsample_bytree=cfg["colsample"],
            reg_lambda=cfg["reg_lambda"],
            tree_method="hist",
            device="cuda",
            random_state=42,
        )
        m.fit(X_tr, y_tr)
        pred = m.predict(X_te)
        r2 = float(r2_score(y_te, pred))
        rmse = float(np.sqrt(mean_squared_error(y_te, pred)))
        mae = float(mean_absolute_error(y_te, pred))
        dt = time.time() - t0
        print(f"{split_name:18s} | {cfg['name']:15s} | R2={r2:.4f} | RMSE={rmse:.2f} | MAE={mae:.2f} | {dt:.1f}s", flush=True)
        rows.append({"regime": split_name, "config": cfg["name"], "R2": r2, "RMSE": rmse, "MAE": mae, "seconds": round(dt, 1)})

pd.DataFrame(rows).to_csv(OUT_CSV, index=False)
print(f"Saved: {OUT_CSV}", flush=True)
