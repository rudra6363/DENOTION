import re
import os
import pandas as pd
import numpy as np
from sklearn.model_selection import GroupShuffleSplit

IN_PATH = "/home/chem_sanket/mofdb_cleaned/database/canonical_dedup.parquet"
SPLIT_DIR = "/home/chem_sanket/mofdb_cleaned/database/ood_splits"
os.makedirs(SPLIT_DIR, exist_ok=True)

df = pd.read_parquet(IN_PATH)

def get_topo(s):
    m = re.search(r'MOFid-v1\.([^.;\s]+)', str(s))
    return m.group(1) if m else 'UNKNOWN'

METALS = {
    'Li','Be','Na','Mg','Al','K','Ca','Sc','Ti','V','Cr','Mn','Fe','Co','Ni','Cu','Zn','Ga',
    'Rb','Sr','Y','Zr','Nb','Mo','Tc','Ru','Rh','Pd','Ag','Cd','In','Sn','Cs','Ba',
    'La','Ce','Pr','Nd','Pm','Sm','Eu','Gd','Tb','Dy','Ho','Er','Tm','Yb','Lu',
    'Hf','Ta','W','Re','Os','Ir','Pt','Au','Hg','Tl','Pb','Bi','Th','U'
}
def get_metals(s):
    chem = str(s).split(' ')[0]
    tokens = re.findall(r'[A-Z][a-z]?', chem)
    metals = sorted(t for t in set(tokens) if t in METALS)
    return '+'.join(metals) if metals else 'NONE'

def get_source(mid):
    return re.split(r'[-_\s]', str(mid).strip())[0]

df['topology'] = df['mofid'].apply(get_topo)
df['metal_group'] = df['mofid'].apply(get_metals)
df['source_group'] = df['mof_id'].apply(get_source)

print("Top 10 Metal Groups (cleaned):")
print(df['metal_group'].value_counts().head(10))
print("\nSource Databases:")
print(df['source_group'].value_counts().head(15))

def save_split(mask_test, group_col, fname):
    out = df[['mof_id', group_col]].copy()
    out['split'] = np.where(mask_test, 'test', 'train')
    out.to_parquet(os.path.join(SPLIT_DIR, fname), index=False)
    tr_n = (out['split'] == 'train').sum()
    te_n = (out['split'] == 'test').sum()
    tr_g = out.loc[out['split'] == 'train', group_col].nunique()
    te_g = out.loc[out['split'] == 'test', group_col].nunique()
    print(f"Saved {fname}: train={tr_n:,} ({tr_g} groups) | test={te_n:,} ({te_g} unseen groups)")

# 1. Grouped by mofid_core (~80/20)
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
_, te_mofid = next(gss.split(df, groups=df['mofid_core']))
m_mofid = np.zeros(len(df), dtype=bool); m_mofid[te_mofid] = True
save_split(m_mofid, 'mofid_core', 'split_group_mofid.parquet')

# 2. Topology-OOD: keep pcu/ERROR/UNKNOWN in train, hold out ~65% of remaining nets (~16-20% total)
non_pcu = df[~df['topology'].isin(['pcu', 'ERROR', 'UNKNOWN'])]
_, te_topo_sub = next(GroupShuffleSplit(n_splits=1, test_size=0.75, random_state=42).split(non_pcu, groups=non_pcu['topology']))
held_nets = set(non_pcu.iloc[te_topo_sub]['topology'].unique())
save_split(df['topology'].isin(held_nets), 'topology', 'split_ood_topology.parquet')

# 3. Metal-OOD: hold out ~20% by metal_group
_, te_metal = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42).split(df, groups=df['metal_group']))
m_metal = np.zeros(len(df), dtype=bool); m_metal[te_metal] = True
save_split(m_metal, 'metal_group', 'split_ood_metal.parquet')

# 4. Source-DB OOD: hold out the largest non-hMOF source (or leave-one-db-out)
src_counts = df['source_group'].value_counts()
if len(src_counts) >= 2:
    # Hold out second-largest source (e.g., tobmof) if it's >=5% of data, else combine smaller DBs
    held_src = src_counts.index[1]
    save_split(df['source_group'] == held_src, 'source_group', 'split_ood_source.parquet')
