from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

res_dir = Path.home() / "denotion-mof/results"
fig_dir = Path.home() / "denotion-mof/figures"
fig_dir.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
})

# ---------- FIGURE 1: Leakage Tax & GSA vs CO2 Contrast ----------
tax = pd.read_csv(res_dir / "leakage_tax_gsa.csv")
xgb_co2 = pd.read_csv(res_dir / "xgb_co2_results.csv")
gnn_co2 = pd.read_csv(res_dir / "gnn_co2_results.csv")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8), gridspec_kw={"width_ratios": [1.05, 1.15]})

# Panel A: GSA Leakage Tax
labels_a = ["Raw\nrandom", "Dedup\nrandom", "Group\nMOFid", "Topology\nOOD", "Metal\nOOD", "Source\nOOD"]
colors_a = ["#475569", "#3b82f6", "#3b82f6", "#0ea5e9", "#f59e0b", "#dc2626"]
x_a = np.arange(len(tax))
bars = ax1.bar(x_a, tax["R2"], color=colors_a, width=0.62, edgecolor="white", linewidth=0.8)
ax1.set_xticks(x_a)
ax1.set_xticklabels(labels_a, fontsize=9)
ax1.set_ylabel("Test $R^2$ (surface_area_m2g)")
ax1.set_ylim(0, 1.08)
ax1.axhline(0.9060, color="#64748b", linestyle="--", linewidth=0.9, alpha=0.6)
ax1.set_title("A. GSA Leakage Tax (XGBoost, 3 pore features)")

for b, r2, rmse in zip(bars, tax["R2"], tax["RMSE"]):
    ax1.text(b.get_x() + b.get_width()/2, r2 + 0.018, f"{r2:.3f}\n({rmse:.0f})",
             ha="center", va="bottom", fontsize=7.5, color="#1e293b")

# Panel B: Geometric (GSA) vs Chemical (CO2) on frozen splits
def get_r2(df, col_reg, reg, col_mod, mod):
    return float(df.loc[(df[col_reg] == reg) & (df[col_mod] == mod), "R2"].iloc[0])

cats = ["GSA\n(group_mofid)", "GSA\n(topology_OOD)", "CO$_2$ @ 2.5 bar\n(group_mofid)", "CO$_2$ @ 2.5 bar\n(topology_OOD)"]
# GSA GNN values from gnn_ood_results.txt
vals_cgcnn = [0.9665, 0.9672, get_r2(gnn_co2, "regime", "split_group_mofid", "arch", "cgcnn"), get_r2(gnn_co2, "regime", "split_ood_topology", "arch", "cgcnn")]
vals_gine  = [0.9658, 0.9689, get_r2(gnn_co2, "regime", "split_group_mofid", "arch", "gine"),  get_r2(gnn_co2, "regime", "split_ood_topology", "arch", "gine")]
vals_xgb_p = [
    float(tax.loc[tax["Regime"] == "split_group_mofid", "R2"].iloc[0]),
    float(tax.loc[tax["Regime"] == "split_ood_topology", "R2"].iloc[0]),
    get_r2(xgb_co2, "Regime", "split_group_mofid", "Feature_Set", "pore_only_3"),
    get_r2(xgb_co2, "Regime", "split_ood_topology", "Feature_Set", "pore_only_3"),
]
vals_xgb_c = [
    np.nan, np.nan,
    get_r2(xgb_co2, "Regime", "split_group_mofid", "Feature_Set", "pore_phys_rdkit_14"),
    get_r2(xgb_co2, "Regime", "split_ood_topology", "Feature_Set", "pore_phys_rdkit_14"),
]

x_b = np.arange(len(cats))
w = 0.20
ax2.bar(x_b - 1.5*w, vals_xgb_p, width=w, color="#94a3b8", label="XGBoost (pore-3)")
ax2.bar(x_b - 0.5*w, [0 if np.isnan(v) else v for v in vals_xgb_c], width=w, color="#0f766e", label="XGBoost (pore+phys+RDKit)")
ax2.bar(x_b + 0.5*w, vals_gine, width=w, color="#2563eb", label="3D GINE (15 ep)")
ax2.bar(x_b + 1.5*w, vals_cgcnn, width=w, color="#7c3aed", label="3D CGCNN (15 ep)")

ax2.set_xticks(x_b)
ax2.set_xticklabels(cats, fontsize=9)
ax2.set_ylabel("Test $R^2$")
ax2.set_ylim(0.45, 1.09)
ax2.axvline(1.5, color="#cbd5e1", linestyle=":", linewidth=1.2)
ax2.set_title("B. Geometric (GSA) vs. Chemical (CO$_2$) OOD Contrast")
ax2.legend(fontsize=7.8, loc="lower left", frameon=True, facecolor="white", edgecolor="#e2e8f0")

plt.tight_layout()
for ext in ("png", "pdf"):
    plt.savefig(fig_dir / f"fig1_gsa_vs_co2_ood_contrast.{ext}", bbox_inches="tight")
plt.close()

# ---------- FIGURE 2: Uncertainty Calibration & Failure Atlas ----------
unc = pd.read_csv(res_dir / "co2_cross_model_uncertainty.csv")
topo_unc = unc[unc["regime"] == "split_ood_topology"].copy()
tail = pd.read_csv(res_dir / "co2_failure_atlas_topology_top5pct.csv")

# Recompute non-tail mean from full predictions + features
xgb_p = pd.read_parquet(res_dir / "xgb_co2_preds.parquet")
gnn_p = pd.read_parquet(res_dir / "gnn_co2_preds.parquet")
feats = pd.read_parquet(Path.home() / "mofdb_cleaned/database/hmof_co2_rdkit_features.parquet")
gnn_w = gnn_p.pivot_table(index=["regime", "mof_id"], columns="arch", values="y_pred", aggfunc="first").reset_index()
full_topo = xgb_p[xgb_p["regime"] == "split_ood_topology"].merge(gnn_w, on=["regime", "mof_id"], how="inner")
full_topo["ens_pred"] = full_topo[["xgb_pred", "cgcnn", "gine"]].mean(axis=1)
full_topo["ens_abs_err"] = np.abs(full_topo["co2_uptake_2p5bar"] - full_topo["ens_pred"])
full_topo["disagreement_std"] = full_topo[["xgb_pred", "cgcnn", "gine"]].std(axis=1, ddof=0)
extra = [c for c in ["mof_id", "density", "MolWt", "TPSA", "NumAromaticRings"] if c in feats.columns]
full_topo = full_topo.merge(feats[extra], on="mof_id", how="left")

tail_ids = set(tail["mof_id"])
rest = full_topo[~full_topo["mof_id"].isin(tail_ids)]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), gridspec_kw={"width_ratios": [1.0, 1.1]})

# Panel A: Quartile calibration on topology_OOD
qx = np.arange(len(topo_unc))
ax1.plot(qx, topo_unc["mean_gine_err"], marker="s", color="#2563eb", linewidth=2, label="GINE abs error")
ax1.plot(qx, topo_unc["mean_ens_err"], marker="o", color="#0f766e", linewidth=2.2, label="Ensemble abs error")
ax1.plot(qx, topo_unc["mean_xgb_err"], marker="^", color="#f59e0b", linewidth=2, label="XGBoost abs error")
ax1.set_xticks(qx)
ax1.set_xticklabels([f"{q}\n(std={s:.1f})" for q, s in zip(topo_unc["unc_quartile"], topo_unc["mean_std"])], fontsize=8.5)
ax1.set_ylabel("Mean Absolute Error (CO$_2$ @ 2.5 bar)")
ax1.set_title("A. Disagreement Calibration (topology_OOD, $\\rho=0.336$)")
ax1.legend(fontsize=8.5, frameon=True, facecolor="white", edgecolor="#e2e8f0")
ax1.grid(axis="y", alpha=0.25)

# Panel B: Fold-change Failure Atlas
metrics = [
    ("NumAromaticRings", "Aromatic rings"),
    ("disagreement_std", "Model disagreement"),
    ("co2_uptake_2p5bar", "True CO$_2$ uptake"),
    ("MolWt", "Linker MolWt"),
    ("void_fraction", "Void fraction"),
    ("TPSA", "Linker TPSA"),
    ("lcd", "LCD"),
    ("density", "Crystal density"),
]
labels_m, fc_vals = [], []
for col, lab in metrics:
    fc = float(tail[col].mean() / rest[col].mean())
    labels_m.append(lab)
    fc_vals.append(fc)

y_pos = np.arange(len(labels_m))[::-1]
cols_b = ["#dc2626" if v >= 1.0 else "#2563eb" for v in fc_vals]
bars_b = ax2.barh(y_pos, fc_vals, color=cols_b, height=0.62, edgecolor="white")
ax2.axvline(1.0, color="#334155", linestyle="--", linewidth=1.0)
ax2.set_yticks(y_pos)
ax2.set_yticklabels(labels_m, fontsize=9)
ax2.set_xlabel("Fold-change: Worst 5% / Remaining 95% (mean)")
ax2.set_xlim(0.5, 2.7)
ax2.set_title("B. CO$_2$ topology_OOD Tail-Error Failure Atlas ($N=350$)")
for b, v in zip(bars_b, fc_vals):
    ax2.text(v + 0.03, b.get_y() + b.get_height()/2, f"{v:.2f}$\\times$",
             va="center", fontsize=8.3, color="#1e293b")

plt.tight_layout()
for ext in ("png", "pdf"):
    plt.savefig(fig_dir / f"fig2_uncertainty_and_failure_atlas.{ext}", bbox_inches="tight")
plt.close()

print("Saved figures:")
for p in sorted(fig_dir.glob("fig*")):
    print(f"  {p} ({p.stat().st_size:,} bytes)")
