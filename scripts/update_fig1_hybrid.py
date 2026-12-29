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
    "font.size": 9.5,
    "axes.titlesize": 11.2,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
})

tax = pd.read_csv(res_dir / "leakage_tax_gsa.csv")
xgb14 = pd.read_csv(res_dir / "xgb_co2_results.csv")
xgb45 = pd.read_csv(res_dir / "xgb_co2_chemplus_results.csv")
gnn = pd.read_csv(res_dir / "gnn_co2_results.csv")
hyb = pd.read_csv(res_dir / "hybrid_gine_chemplus_results.csv")

def g(df, c1, v1, c2=None, v2=None):
    sub = df[df[c1] == v1]
    if c2: sub = sub[sub[c2] == v2]
    return float(sub["R2"].iloc[0])

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.9), gridspec_kw={"width_ratios": [1.0, 1.25]})

# Panel A: GSA Leakage Tax
labels_a = ["Raw\nrandom", "Dedup\nrandom", "Group\nMOFid", "Topology\nOOD", "Metal\nOOD", "Source\nOOD"]
colors_a = ["#475569", "#3b82f6", "#3b82f6", "#0ea5e9", "#f59e0b", "#dc2626"]
x_a = np.arange(len(tax))
bars = ax1.bar(x_a, tax["R2"], color=colors_a, width=0.62, edgecolor="white")
ax1.set_xticks(x_a)
ax1.set_xticklabels(labels_a, fontsize=8.8)
ax1.set_ylabel("Test $R^2$ (surface_area_m2g)")
ax1.set_ylim(0, 1.09)
ax1.axhline(0.9060, color="#64748b", linestyle="--", linewidth=0.9, alpha=0.6)
ax1.set_title("A. GSA Leakage Tax (XGBoost, 3 pore features)")
for b, r2, rmse in zip(bars, tax["R2"], tax["RMSE"]):
    ax1.text(b.get_x() + b.get_width()/2, r2 + 0.018, f"{r2:.3f}\n({rmse:.0f})",
             ha="center", va="bottom", fontsize=7.5, color="#1e293b")

# Panel B: Full 6-model CO2 @ 2.5 bar ladder
models = [
    ("XGB\npore-3", "#94a3b8", g(xgb14, "Regime", "split_group_mofid", "Feature_Set", "pore_only_3"), g(xgb14, "Regime", "split_ood_topology", "Feature_Set", "pore_only_3")),
    ("3D CGCNN\n(15 ep)", "#7c3aed", g(gnn, "regime", "split_group_mofid", "arch", "cgcnn"), g(gnn, "regime", "split_ood_topology", "arch", "cgcnn")),
    ("3D GINE\n(15 ep)", "#2563eb", g(gnn, "regime", "split_group_mofid", "arch", "gine"), g(gnn, "regime", "split_ood_topology", "arch", "gine")),
    ("XGB\n14-feat", "#14b8a6", g(xgb14, "Regime", "split_group_mofid", "Feature_Set", "pore_phys_rdkit_14"), g(xgb14, "Regime", "split_ood_topology", "Feature_Set", "pore_phys_rdkit_14")),
    ("XGB\nChem+ 45", "#0f766e", g(xgb45, "Regime", "split_group_mofid"), g(xgb45, "Regime", "split_ood_topology")),
    ("Hybrid GINE\n+ Chem+ 45", "#dc2626", g(hyb, "regime", "split_group_mofid"), g(hyb, "regime", "split_ood_topology")),
]

x_b = np.arange(len(models))
w = 0.36
v_grp = [m[2] for m in models]
v_top = [m[3] for m in models]
b1 = ax2.bar(x_b - w/2, v_grp, width=w, color="#1e3a8a", label="split_group_mofid")
b2 = ax2.bar(x_b + w/2, v_top, width=w, color="#dc2626", label="split_ood_topology")

for bars_grp in (b1, b2):
    for b in bars_grp:
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width()/2, h + 0.012, f"{h:.3f}",
                 ha="center", va="bottom", fontsize=7.0, rotation=90, color="#1e293b")

ax2.set_xticks(x_b)
ax2.set_xticklabels([m[0] for m in models], fontsize=8.3)
ax2.set_ylabel("Test $R^2$ (CO$_2$ @ 2.5 bar)")
ax2.set_ylim(0.45, 1.13)
ax2.set_title("B. Multimodal CO$_2$ @ 2.5 bar Benchmark Ladder")
ax2.legend(fontsize=8.5, loc="upper left", frameon=True, facecolor="white", edgecolor="#e2e8f0")

plt.tight_layout()
for ext in ("png", "pdf"):
    plt.savefig(fig_dir / f"fig1_gsa_vs_co2_ood_contrast.{ext}", bbox_inches="tight")
plt.close()
print("Updated fig1_gsa_vs_co2_ood_contrast.{png,pdf}")
