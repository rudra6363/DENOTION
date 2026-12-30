import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 6.2,
    "axes.linewidth": 0.6,
})

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(3.25, 1.75), dpi=600,
                                gridspec_kw={"width_ratios": [1.0, 1.25], "wspace": 0.36})
fig.patch.set_facecolor("white")

# Left panel: GSA Leakage Tax
labels1 = ["Random", "Group", "Topo\nOOD", "Source\nOOD"]
vals1 = [0.9060, 0.8949, 0.9165, 0.2549]
cols1 = ["#64748b", "#64748b", "#0ea5e9", "#dc2626"]
bars1 = ax1.bar(labels1, vals1, color=cols1, width=0.62, edgecolor="#1e293b", linewidth=0.35)
ax1.set_ylim(0, 1.12)
ax1.set_ylabel("R² (GSA)", fontsize=6.0, fontweight="bold", labelpad=1.5)
ax1.set_title("GSA Leakage Tax", fontsize=6.6, fontweight="bold", pad=3)
ax1.tick_params(axis="both", labelsize=5.1, length=2, width=0.5, pad=1.5)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)
for b, v in zip(bars1, vals1):
    ax1.text(b.get_x() + b.get_width()/2, v + 0.03, f"{v:.2f}", ha="center", va="bottom", fontsize=4.6, fontweight="bold")
ax1.annotate("−0.65", xy=(3, 0.27), xytext=(2.25, 0.56),
             arrowprops=dict(arrowstyle="->", color="#dc2626", lw=0.7),
             fontsize=5.0, color="#dc2626", fontweight="bold")

# Right panel: CO2 @ 2.5 bar (Unseen Topology OOD)
labels2 = ["Pore\nXGB", "3D\nGINE", "XGB\nChem+", "Hybrid\nGINE+C+"]
vals2 = [0.5982, 0.6838, 0.8854, 0.9068]
cols2 = ["#94a3b8", "#3b82f6", "#f59e0b", "#059669"]
bars2 = ax2.bar(labels2, vals2, color=cols2, width=0.62, edgecolor="#1e293b", linewidth=0.35)
ax2.set_ylim(0, 1.12)
ax2.set_ylabel("R² (CO₂, Topo OOD)", fontsize=5.8, fontweight="bold", labelpad=1.5)
ax2.set_title("CO₂ @ 2.5 bar (OOD)", fontsize=6.6, fontweight="bold", pad=3)
ax2.tick_params(axis="both", labelsize=5.0, length=2, width=0.5, pad=1.5)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)
for b, v in zip(bars2, vals2):
    ax2.text(b.get_x() + b.get_width()/2, v + 0.03, f"{v:.2f}", ha="center", va="bottom", fontsize=4.6, fontweight="bold")
ax2.text(3, 0.98, "±0.002", ha="center", va="bottom", fontsize=4.2, color="#065f46")

fig.suptitle("DENOTION: Leakage-Controlled MOF Benchmarking & Hybrid Fusion",
             fontsize=6.9, fontweight="bold", y=0.98, color="#0f172a")
fig.subplots_adjust(left=0.13, right=0.98, bottom=0.22, top=0.78)
fig.savefig("figures/toc_graphic.png", dpi=600)
fig.savefig("figures/toc_graphic.pdf")
print("Saved figures/toc_graphic.png and figures/toc_graphic.pdf (3.25 x 1.75 in @ 600 dpi)")
