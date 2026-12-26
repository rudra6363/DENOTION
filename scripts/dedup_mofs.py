import os
import hashlib
import pandas as pd
from concurrent.futures import ProcessPoolExecutor
from pymatgen.core import Structure
from pymatgen.analysis.structure_matcher import StructureMatcher

CIF_DIR = "/scratch/chem_sanket/mof_project/server/cif"
IN_PATH = "/home/chem_sanket/mofdb_cleaned/database/canonical_benchmark_133124.parquet"
OUT_PATH = "/home/chem_sanket/mofdb_cleaned/database/canonical_dedup.parquet"

df = pd.read_parquet(IN_PATH)
df["mofid_core"] = df["mofid"].astype(str).str.split(";").str[0].str.strip()
df["chem_hash"] = df["mofid_core"].apply(lambda s: hashlib.md5(s.encode()).hexdigest()[:16])

counts = df["mofid_core"].value_counts()
multi_keys = counts[counts > 1].index.tolist()
single_df = df[~df["mofid_core"].isin(multi_keys)].copy()

print(f"Total canonical rows: {len(df):,}", flush=True)
print(f"Unique mofid_core keys: {len(counts):,} | Singletons: {len(single_df):,} | Multi-entry buckets: {len(multi_keys):,}", flush=True)

def dedup_bucket(sub_df):
    matcher = StructureMatcher(ltol=0.2, stol=0.3, angle_tol=5, primitive_cell=True, scale=True)
    kept_indices = []
    kept_structs = []
    polymorph_kept = 0
    dups_removed = 0
    cif_missing = 0

    for idx, row in sub_df.iterrows():
        cif_path = os.path.join(CIF_DIR, f"{row['mof_id']}.cif")
        if not os.path.exists(cif_path):
            cif_missing += 1
            continue
        try:
            s = Structure.from_file(cif_path)
        except Exception:
            cif_missing += 1
            continue

        is_dup = False
        for ks in kept_structs:
            if matcher.fit(ks, s):
                is_dup = True
                break
        if is_dup:
            dups_removed += 1
        else:
            if len(kept_structs) > 0:
                polymorph_kept += 1
            kept_structs.append(s)
            kept_indices.append(idx)

    return kept_indices, dups_removed, polymorph_kept, cif_missing

buckets = [g for _, g in df[df["mofid_core"].isin(multi_keys)].groupby("mofid_core")]
kept_all = []
total_dups = total_poly = total_missing = 0

with ProcessPoolExecutor(max_workers=32) as ex:
    for i, (k_idx, d_rem, p_kept, c_miss) in enumerate(ex.map(dedup_bucket, buckets, chunksize=20), 1):
        kept_all.extend(k_idx)
        total_dups += d_rem
        total_poly += p_kept
        total_missing += c_miss
        if i % 500 == 0:
            print(f"  Processed {i}/{len(buckets)} buckets...", flush=True)

dedup_df = pd.concat([single_df, df.loc[kept_all]], ignore_index=True)
dedup_df.to_parquet(OUT_PATH, index=False)

print("\n=== Structural Deduplication Log ===", flush=True)
print(f"Input rows:               {len(df):,}")
print(f"Exact crystal dups rem:   {total_dups:,}")
print(f"Distinct polymorphs kept: {total_poly:,}")
print(f"Missing/unreadable CIFs:  {total_missing:,}")
print(f"Final deduplicated N:     {len(dedup_df):,} -> saved to {OUT_PATH}")
