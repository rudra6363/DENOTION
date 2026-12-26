import pandas as pd
import numpy as np

geom_df = pd.read_parquet('/home/chem_sanket/mofdb_cleaned/database/mof_master_table.parquet')
json_df = pd.read_parquet('/home/chem_sanket/mofdb_cleaned/database/json_targets_master.parquet')

print(f"geom_df rows: {len(geom_df):,} | cols: {list(geom_df.columns)}")
print(f"json_df rows: {len(json_df):,} | cols: {list(json_df.columns)}")

df = pd.merge(geom_df, json_df, on='mof_id', how='inner')
print(f"\nInner-merged N: {len(df):,} (unique mof_id: {df['mof_id'].nunique():,})")

print("\n=== Null counts per column ===")
nulls = df.isna().sum()
print(nulls[nulls > 0].sort_values(ascending=False))

# Endpoint sanity check: surface_area_m2g
sa = df['surface_area_m2g']
print("\n=== Target endpoint: surface_area_m2g ===")
print(f"Non-null: {sa.notna().sum():,} | <= 0: {(sa <= 0).sum():,} | < 0: {(sa < 0).sum():,}")
print(sa.describe(percentiles=[0.01, 0.05, 0.5, 0.95, 0.99]))

# MOFid validity check
mofid_str = df['mofid'].fillna('').astype(str).str.strip()
chem_part = mofid_str.str.split(' ').str[0]
bad_mofid = (mofid_str == '') | (mofid_str.str.startswith('- ')) | (chem_part == '-') | (mofid_str.str.contains('NA.NA', regex=False))
print(f"\n=== MOFid validity ===")
print(f"Unparsed/placeholder mofid rows: {bad_mofid.sum():,}")
print("Top 5 placeholder mofid strings:")
print(mofid_str[bad_mofid].value_counts().head(5))

# Canonical intersection: valid target + valid geometry + valid mofid
geom_cols = [c for c in ['void_fraction', 'pld', 'lcd', 'density', 'volume', 'num_atoms'] if c in df.columns]
valid_mask = df['surface_area_m2g'].notna() & (df['surface_area_m2g'] >= 0) & (~bad_mofid)
for c in geom_cols:
    valid_mask &= df[c].notna()

print(f"\n=== Canonical Intersection Summary ===")
print(f"Valid for ALL models (Unified + QSAR + GNN): {valid_mask.sum():,} rows")
print(f"Unique mofid in canonical intersection: {df.loc[valid_mask, 'mofid'].nunique():,}")
