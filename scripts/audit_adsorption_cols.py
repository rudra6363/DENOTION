from pathlib import Path
import pandas as pd

SEARCH_DIRS = [Path.home() / "mofdb_cleaned", Path.home()]
KEYWORDS = (
    "co2", "ch4", "n2", "h2", "henry", "uptake", "ads", "isotherm",
    "load", "selectiv", "heat", "qst", "void", "lcd", "pld", "gsa", "vsa", "asa"
)

dedup_path = Path.home() / "mofdb_cleaned/database/canonical_dedup.parquet"
dedup_ids = None
id_col_ref = None
if dedup_path.exists():
    df_ref = pd.read_parquet(dedup_path)
    for c in ("mof_id", "mofid", "name", "filename", "id"):
        if c in df_ref.columns:
            id_col_ref = c
            dedup_ids = set(df_ref[c].astype(str))
            break
    print(f"[REF] {dedup_path} | rows={len(df_ref):,} | id_col={id_col_ref}")
    print(f"      cols={list(df_ref.columns)}\n")

seen = set()
files = []
for root in SEARCH_DIRS:
    if not root.exists():
        continue
    for ext in ("*.parquet", "*.csv"):
        for p in root.rglob(ext):
            rp = p.resolve()
            if rp not in seen and ".cache" not in rp.parts and "conda" not in str(rp):
                seen.add(rp)
                files.append(rp)

files.sort()
print(f"Found {len(files)} CSV/Parquet files:\n")

for p in files:
    try:
        if p.suffix == ".parquet":
            df = pd.read_parquet(p)
        else:
            df = pd.read_csv(p, nrows=50000, low_memory=False)
            note = " (sampled first 50k rows)" if len(df) == 50000 else ""
        cols = list(df.columns)
        hits = [c for c in cols if any(k in c.lower() for k in KEYWORDS)]
        if not hits and "mofdb_cleaned" not in str(p):
            continue

        print(f"--- {p}")
        print(f"    rows={len(df):,}{'' if p.suffix == '.parquet' else note} | n_cols={len(cols)}")
        if hits:
            print("    matching cols (non-null %):")
            for c in hits:
                pct = df[c].notna().mean() * 100
                print(f"      - {c}: {pct:.1f}% non-null | dtype={df[c].dtype}")
        if dedup_ids is not None:
            for c in ("mof_id", "mofid", "name", "filename", "id"):
                if c in df.columns:
                    overlap = len(dedup_ids.intersection(set(df[c].astype(str))))
                    if overlap > 0:
                        print(f"    ID overlap via '{c}': {overlap:,} / {len(dedup_ids):,} ({overlap/len(dedup_ids)*100:.1f}%)")
                        break
        print()
    except Exception as e:
        print(f"--- {p} [ERROR: {e}]\n")
