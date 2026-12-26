import numpy as np
import pandas as pd

DEDUP_PATH = "/home/chem_sanket/mofdb_cleaned/database/canonical_dedup.parquet"
TAIL_PATH = "/home/chem_sanket/task6_tail_errors.csv"

df = pd.read_parquet(DEDUP_PATH)
tail = pd.read_csv(TAIL_PATH)

print("=== Task 8: Structure-Property Design Rules ===")
print(f"Total dataset N = {len(df)} | Global SA mean = {df['surface_area_m2g'].mean():.1f}, median = {df['surface_area_m2g'].median():.1f}, P95 = {df['surface_area_m2g'].quantile(0.95):.1f} m2/g")

# Rule 1: Void fraction regimes
bins_vf = [0.0, 0.3, 0.5, 0.7, 0.85, 1.0]
df["vf_bin"] = pd.cut(df["void_fraction"], bins=bins_vf)
print("\n[1] Surface Area by Void Fraction Regime:")
print(df.groupby("vf_bin", observed=False)["surface_area_m2g"].agg(["count", "mean", "median", "std"]).round(1))

# Rule 2: PLD/LCD ratio (bottleneck vs open-channel regime)
df["pld_lcd_ratio"] = df["pld"] / (df["lcd"] + 1e-6)
high_sa = df[df["surface_area_m2g"] >= df["surface_area_m2g"].quantile(0.95)]
print(f"\n[2] Top-5% High-SA MOFs (SA >= {df['surface_area_m2g'].quantile(0.95):.1f} m2/g, n={len(high_sa)}):")
print(f"    void_fraction median={high_sa['void_fraction'].median():.3f} vs global={df['void_fraction'].median():.3f}")
print(f"    pld median={high_sa['pld'].median():.2f} A vs global={df['pld'].median():.2f} A")
print(f"    lcd median={high_sa['lcd'].median():.2f} A vs global={df['lcd'].median():.2f} A")
print(f"    density median={high_sa['density'].median():.3f} g/cm3 vs global={df['density'].median():.3f} g/cm3")
print(f"    pld/lcd ratio median={high_sa['pld_lcd_ratio'].median():.3f} vs global={df['pld_lcd_ratio'].median():.3f}")

# Rule 3: Tail-error regime (where Zeo++ + RDKit breaks down)
print(f"\n[3] Top-5% Tail-Error MOFs (n={len(tail)}):")
print(f"    void_fraction median={tail['void_fraction'].median():.3f} | pld median={tail['pld'].median():.2f} A | lcd median={tail['lcd'].median():.2f} A | density median={tail['density'].median():.3f} g/cm3")
print(f"    True SA median={tail['surface_area_m2g'].median():.1f} | Abs error mean={tail['abs_error'].mean():.1f} m2/g")

# Rule 4: Density < 0.5 g/cm3 ultra-light regime
ultra = df[df["density"] < 0.5]
print(f"\n[4] Ultra-light Regime (density < 0.5 g/cm3, n={len(ultra)}):")
print(f"    SA mean={ultra['surface_area_m2g'].mean():.1f}, median={ultra['surface_area_m2g'].median():.1f}, max={ultra['surface_area_m2g'].max():.1f} m2/g")
