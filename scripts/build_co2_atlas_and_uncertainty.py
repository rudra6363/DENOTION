from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr

res_dir = Path.home() / "denotion-mof/results"
feat_path = Path.home() / "mofdb_cleaned/database/hmof_co2_rdkit_features.parquet"

xgb = pd.read_parquet(res_dir / "xgb_co2_preds.parquet")
gnn = pd.read_parquet(res_dir / "gnn_co2_preds.parquet")
feats = pd.read_parquet(feat_path)

# Pivot GNN preds wide: cgcnn_pred, gine_pred
gnn_w = gnn.pivot_table(
    index=["regime", "mof_id"],
    columns="arch",
    values="y_pred",
    aggfunc="first",
).reset_index().rename(columns={"cgcnn": "cgcnn_pred", "gine": "gine_pred"})

m = xgb.merge(gnn_w, on=["regime", "mof_id"], how="inner")
m["y_true"] = m["co2_uptake_2p5bar"]
m["ens_pred"] = m[["xgb_pred", "cgcnn_pred", "gine_pred"]].mean(axis=1)
m["ens_abs_err"] = np.abs(m["y_true"] - m["ens_pred"])
m["xgb_abs_err"] = np.abs(m["y_true"] - m["xgb_pred"])
m["gine_abs_err"] = np.abs(m["y_true"] - m["gine_pred"])
m["disagreement_std"] = m[["xgb_pred", "cgcnn_pred", "gine_pred"]].std(axis=1, ddof=0)
m["xgb_vs_gine_gap"] = np.abs(m["xgb_pred"] - m["gine_pred"])

print("=== Week 2 Item 4: Cross-Model Disagreement vs Actual Error (CO2 @ 2.5 bar) ===")
unc_rows = []
for reg, g in m.groupby("regime"):
    rho, p_rho = spearmanr(g["disagreement_std"], g["ens_abs_err"])
    r, p_r = pearsonr(g["disagreement_std"], g["ens_abs_err"])
    rho_x, _ = spearmanr(g["disagreement_std"], g["xgb_abs_err"])
    print(f"\nRegime: {reg} (N={len(g):,})")
    print(f"  Spearman rho(std, ens_abs_err) = {rho:.4f} (p={p_rho:.2e})")
    print(f"  Pearson  r  (std, ens_abs_err) = {r:.4f} (p={p_r:.2e})")
    print(f"  Spearman rho(std, xgb_abs_err) = {rho_x:.4f}")

    g = g.copy()
    g["unc_quartile"] = pd.qcut(g["disagreement_std"], 4, labels=["Q1 (low)", "Q2", "Q3", "Q4 (high)"])
    cal = g.groupby("unc_quartile", observed=True).agg(
        N=("ens_abs_err", "size"),
        mean_std=("disagreement_std", "mean"),
        mean_ens_err=("ens_abs_err", "mean"),
        mean_xgb_err=("xgb_abs_err", "mean"),
        mean_gine_err=("gine_abs_err", "mean"),
    ).reset_index()
    print(cal.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    cal["regime"] = reg
    cal["spearman_rho_ens"] = rho
    cal["pearson_r_ens"] = r
    unc_rows.append(cal)

unc_df = pd.concat(unc_rows, ignore_index=True)
unc_path = res_dir / "co2_cross_model_uncertainty.csv"
unc_df.to_csv(unc_path, index=False)

# Week 2 Item 3: Tail-Error Structural Failure Atlas (worst 5% on topology_OOD)
topo = m[m["regime"] == "split_ood_topology"].copy()
extra_cols = [c for c in [
    "mof_id", "density", "volume", "num_atoms", "MolWt", "MolLogP",
    "TPSA", "NumHAcceptors", "NumHDonors", "NumAromaticRings", "FractionCSP3"
] if c in feats.columns]
topo = topo.merge(feats[extra_cols], on="mof_id", how="left")

thresh = topo["ens_abs_err"].quantile(0.95)
topo["is_tail5"] = topo["ens_abs_err"] >= thresh
tail = topo[topo["is_tail5"]].sort_values("ens_abs_err", ascending=False)
rest = topo[~topo["is_tail5"]]

atlas_cols = [
    "co2_uptake_2p5bar", "void_fraction", "pld", "lcd", "density",
    "MolWt", "TPSA", "NumAromaticRings", "disagreement_std", "ens_abs_err"
]
atlas_cols = [c for c in atlas_cols if c in topo.columns]

print(f"\n=== Week 2 Item 3: CO2 topology_OOD Failure Atlas (worst 5%, err >= {thresh:.2f}, N={len(tail):,}) ===")
comp = pd.DataFrame({
    "Tail_5pct_Mean": tail[atlas_cols].mean(),
    "Other_95pct_Mean": rest[atlas_cols].mean(),
})
comp["Ratio_or_Diff"] = comp["Tail_5pct_Mean"] - comp["Other_95pct_Mean"]
print(comp.to_string(float_format=lambda x: f"{x:.2f}"))

print("\nTop 10 worst CO2 topology_OOD failures:")
show_c = ["mof_id", "y_true", "xgb_pred", "gine_pred", "cgcnn_pred", "ens_abs_err", "disagreement_std", "void_fraction", "lcd"]
print(tail[show_c].head(10).to_string(index=False, float_format=lambda x: f"{x:.2f}"))

tail_path = res_dir / "co2_failure_atlas_topology_top5pct.csv"
tail.to_csv(tail_path, index=False)
print(f"\nSaved: {unc_path}")
print(f"Saved: {tail_path}")
