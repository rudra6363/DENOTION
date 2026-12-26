import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import hstack

geom_df = pd.read_parquet('/home/chem_sanket/mofdb_cleaned/database/mof_master_table.parquet')
json_df = pd.read_parquet('/home/chem_sanket/mofdb_cleaned/database/json_targets_master.parquet')
df = pd.merge(geom_df, json_df, on='mof_id', how='inner')
df = df.dropna(subset=['surface_area_m2g', 'density', 'volume', 'num_atoms', 'mofid']).reset_index(drop=True)

print(f"Cleaned N = {len(df):,} | Unique mofid = {df['mofid'].nunique():,}")
print("Sample mofid strings:")
for s in df['mofid'].head(3):
    print(" ", str(s)[:140])

y = df['surface_area_m2g'].values
idx = np.arange(len(df))
tr_idx, te_idx = train_test_split(idx, test_size=0.2, random_state=42)

tr_mofid = set(df.iloc[tr_idx]['mofid'])
overlap = df.iloc[te_idx]['mofid'].isin(tr_mofid).sum()
print(f"Random-split test rows with exact mofid in train: {overlap:,} / {len(te_idx):,} ({overlap/len(te_idx)*100:.2f}%)")

params = {
    'device': 'cuda', 'tree_method': 'hist',
    'learning_rate': 0.05, 'max_depth': 8,
    'objective': 'reg:squarederror', 'eval_metric': 'rmse'
}

def eval_xgb(X_tr, y_tr, X_te, y_te, name, feat_names=None):
    model = xgb.train(params, xgb.DMatrix(X_tr, label=y_tr), num_boost_round=600, verbose_eval=False)
    preds = model.predict(xgb.DMatrix(X_te))
    rmse = np.sqrt(mean_squared_error(y_te, preds))
    mae = mean_absolute_error(y_te, preds)
    r2 = r2_score(y_te, preds)
    print(f"[{name}] R2={r2:.4f} | RMSE={rmse:.2f} | MAE={mae:.2f}")
    if feat_names is not None:
        scores = model.get_score(importance_type='gain')
        top = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:10]
        print("  Top 10 features by gain:", [(feat_names[int(k[1:])], round(v, 1)) for k, v in top])

# 1. Reproduce baseline (density + volume + num_atoms + TF-IDF)
vec1 = TfidfVectorizer(max_features=1000, token_pattern=r'(?u)\b\w+\b|[.\-\*\[\]\(\)=+]')
M_tr1 = vec1.fit_transform(df.iloc[tr_idx]['mofid'])
M_te1 = vec1.transform(df.iloc[te_idx]['mofid'])
num_tr = df.iloc[tr_idx][['density', 'volume', 'num_atoms']].values
num_te = df.iloc[te_idx][['density', 'volume', 'num_atoms']].values
fnames1 = ['density', 'volume', 'num_atoms'] + list(vec1.get_feature_names_out())
eval_xgb(hstack([num_tr, M_tr1]).tocsr(), y[tr_idx], hstack([num_te, M_te1]).tocsr(), y[te_idx],
         "1. Baseline (+density/vol/atoms)", fnames1)

# 2. Strip density/volume/num_atoms (TF-IDF fit on train only, random split)
eval_xgb(M_tr1, y[tr_idx], M_te1, y[te_idx], "2. Pure mofid TF-IDF (random split)")

# 3. Strip mofid metadata suffix (keep only chemistry before ';')
chem_only = df['mofid'].astype(str).str.split(';').str[0]
vec3 = TfidfVectorizer(max_features=1000, token_pattern=r'(?u)\b\w+\b|[.\-\*\[\]\(\)=+]')
C_tr = vec3.fit_transform(chem_only.iloc[tr_idx])
C_te = vec3.transform(chem_only.iloc[te_idx])
eval_xgb(C_tr, y[tr_idx], C_te, y[te_idx], "3. Chemistry-only mofid (no ';' tags)")

# 4. Grouped split by mofid (no density/vol/atoms, no ';' tags)
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
gtr, gte = next(gss.split(idx, y, groups=df['mofid']))
vec4 = TfidfVectorizer(max_features=1000, token_pattern=r'(?u)\b\w+\b|[.\-\*\[\]\(\)=+]')
G_tr = vec4.fit_transform(chem_only.iloc[gtr])
G_te = vec4.transform(chem_only.iloc[gte])
eval_xgb(G_tr, y[gtr], G_te, y[gte], "4. Grouped by mofid + chem-only")
