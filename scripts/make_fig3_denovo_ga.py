#!/usr/bin/env python3
"""
Figure 3 (DENOTION v3.0): Conditional De-Novo GA Evolution & Multi-Metal Top-8 Blueprints.
Saves vector PDF and 300 DPI PNG into ~/denotion-mof/figures/.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

OUT_DIR = "/home/chem_sanket/denotion-mof/figures"
CSV_PATH = "/home/chem_sanket/denotion-mof/results/denovo_generated_mofs.csv"
os.makedirs(OUT_DIR, exist_ok=True)

# Verified 15-generation GA convergence curve (log from scripts/denovo_ga_mofs.py)
gens = np.arange(1, 16)
best_co2 = np.array([
    212.51, 245.78, 306.43, 311.05, 325.32,
    332.17, 336.96, 359.87, 359.87, 371.39,
    371.39, 373.87, 375.43, 381.82, 381.82
])
mean_top20 = np.array([
    174.94, 204.75, 229.30, 265.22, 297.29,
    311.10, 323.61, 336.57, 349.10, 358.01,
    361.05, 366.76, 369.59, 372.17, 374.49
])

# Read verified Top-8 multi-metal novel blueprints
df = pd.read_csv(CSV_PATH).sort_values("pred_co2_2p5bar", ascending=True)

METAL_COLORS = {
    "Zn": "#2563eb",  # Royal blue
    "Cu": "#d97706",  # Copper/amber
    "V":  "#7c3aed",  # Violet
    "Zr": "#059669",  # Emerald
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0), gridspec_kw={"width_ratios": [1.0, 1.25]})

# --- Panel A: GA Evolution Curve ---
ax1.fill_between(gens, mean_top20, best_co2, color="#2563eb", alpha=0.12)
ax1.plot(gens, best_co2, "-o", color="#1d4ed8", lw=2.3, ms=5, label="Best novel candidate")
ax1.plot(gens, mean_top20, "--s", color="#0f766e", lw=2.0, ms=4.5, label="Mean of Top-20 novel")

ax1.annotate(f"{best_co2[0]:.1f}", (gens[0], best_co2[0]), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5, color="#1d4ed8")
ax1.annotate(f"{best_co2[-1]:.1f}", (gens[-1], best_co2[-1]), textcoords="offset points", xytext=(-10, 8), ha="center", fontsize=9, fontweight="bold", color="#1d4ed8")
ax1.annotate(f"+{best_co2[-1] - best_co2[0]:.1f} gain", xy=(8.5, 290), fontsize=9, fontweight="bold", color="#1e3a8a",
             bbox=dict(boxstyle="round,pad=0.3", fc="#eff6ff", ec="#bfdbfe"))

ax1.set_title("A. De-Novo GA Convergence (15 Generations)", fontweight="bold", pad=10, loc="left")
ax1.set_xlabel("Generation")
ax1.set_ylabel("Predicted CO₂ Uptake @ 2.5 bar")
ax1.set_xticks(range(1, 16, 2))
ax1.set_ylim(150, 415)
ax1.grid(axis="y", linestyle=":", alpha=0.5)
ax1.legend(loc="lower right", frameon=True, fontsize=8.8)

# --- Panel B: Multi-Metal Top-8 Novel Blueprints ---
labels = [f"[{int(r['rank'])}] {r['metals']} | {r['topology']}" for _, r in df.iterrows()]
vals = df["pred_co2_2p5bar"].values
colors = [METAL_COLORS.get(str(r["metals"]).split(",")[0], "#64748b") for _, r in df.iterrows()]

bars = ax2.barh(labels, vals, color=colors, height=0.66, edgecolor="white", linewidth=0.8)
for bar, v, (_, r) in zip(bars, vals, df.iterrows()):
    ax2.text(v + 4, bar.get_y() + bar.get_height()/2,
             f"{v:.1f}  (VF {r['target_vf']:.2f}, PLD {r['target_pld_A']:.1f} Å)",
             va="center", fontsize=8.2, color="#1e293b", fontweight="medium")

ax2.set_title("B. Top-8 Novel Multi-Metal MOFs (16 Unique Linkers)", fontweight="bold", pad=10, loc="left")
ax2.set_xlabel("Predicted CO₂ Uptake @ 2.5 bar (XGBoost Surrogate)")
ax2.set_xlim(0, 495)
ax2.grid(axis="x", linestyle=":", alpha=0.5)

legend_handles = [mpatches.Patch(color=c, label=m) for m, c in METAL_COLORS.items()]
ax2.legend(handles=legend_handles, title="Metal Node", loc="lower right", frameon=True, fontsize=8.5, title_fontsize=8.5)

fig.suptitle("Project DENOTION v3.0 — Conditional De-Novo MOF Generation (Outside 127,631-MOF Catalog)",
             fontsize=12.5, fontweight="bold", y=1.01)
plt.tight_layout()

for ext in ("pdf", "png"):
    p = os.path.join(OUT_DIR, f"fig3_denovo_ga_and_multimetal.{ext}")
    fig.savefig(p, dpi=300, bbox_inches="tight")
    print(f"Saved: {p} ({os.path.getsize(p):,} bytes)")
