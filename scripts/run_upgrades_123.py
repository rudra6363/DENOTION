import os, glob
from pathlib import Path
import numpy as np, pandas as pd
import torch, torch.nn as nn
from torch_geometric.nn import GINEConv, global_mean_pool
from torch_geometric.loader import DataLoader
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import xgboost as xgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ==========================================================
# UPGRADE 1: Split Conformal 90% Prediction Intervals
# ==========================================================
print("=== [1/3] Split Conformal Prediction (alpha=0.10, nominal 90% coverage) ===", flush=True)
hyb = pd.read_parquet("results/hybrid_gine_chemplus_preds.parquet")
conf_rows = []
rng = np.random.default_rng(42)

for reg in ["split_group_mofid", "split_ood_topology"]:
    sub = hyb[hyb["regime"] == reg].reset_index(drop=True)
    y = sub["y_true"].to_numpy()
    p = sub["y_pred"].to_numpy()
    abs_err = np.abs(y - p)
    # 50/50 calibration/evaluation split (repeated 100 times for stable estimate)
    covs, q90s = [], []
    for _ in range(100):
        idx = rng.permutation(len(y))
        mid = len(y) // 2
        cal, ev = idx[:mid], idx[mid:]
        n_cal = len(cal)
        level = np.ceil((n_cal + 1) * 0.90) / n_cal
        q = float(np.quantile(abs_err[cal], min(level, 1.0)))
        cov = float(np.mean(abs_err[ev] <= q))
        q90s.append(q); covs.append(cov)
    print(f"  {reg:18s} | N={len(y):5d} | q90=±{np.mean(q90s):.2f} (±{np.std(q90s):.2f}) | Emp. Coverage={np.mean(covs)*100:.2f}% (±{np.std(covs)*100:.2f}%)")
    conf_rows.append({
        "regime": reg, "N": len(y), "nominal_coverage": 0.90,
        "half_width_q90_mean": round(np.mean(q90s), 3),
        "half_width_q90_std": round(np.std(q90s), 3),
        "empirical_coverage_mean": round(np.mean(covs), 4),
        "empirical_coverage_std": round(np.std(covs), 4),
        "full_width_median_pct_of_range": round(2 * np.mean(q90s) / (y.max() - y.min()) * 100, 2),
    })
pd.DataFrame(conf_rows).to_csv("results/conformal_prediction_intervals.csv", index=False)

# ==========================================================
# UPGRADE 2: Hybrid Branch Ablation (3D-only vs Chem+-only vs Both)
# ==========================================================
print("\n=== [2/3] Hybrid Branch Ablation (saved .pt checkpoints) ===", flush=True)
DATA_DIR = "/scratch/chem_sanket/mof_project/gnn_data"
FEAT_PATH = "/home/chem_sanket/mofdb_cleaned/database/hmof_co2_chemplus_features.parquet"
SPLIT_DIR = "/home/chem_sanket/mofdb_cleaned/database/ood_splits"
TARGET = "co2_uptake_2p5bar"
FEATS_45 = [
    "void_fraction", "pld", "lcd", "density", "volume", "num_atoms",
    "MolWt", "MolLogP", "TPSA", "NumHAcceptors",
    "NumHDonors", "NumAromaticRings", "FractionCSP3", "NumRotatableBonds",
    "pld_over_lcd", "lcd_minus_pld", "vol_per_atom",
    "frac_C","frac_H","frac_O","frac_N","frac_hal","frac_metal",
    "O_over_C","N_over_C","H_over_C","hal_over_C","metal_over_C",
    "mean_EN","mean_Z","metal_Z","metal_EN",
    "HeavyAtomCount","NumHeteroatoms","RingCount","NumAliphaticRings",
    "NumAromaticHeterocycles","BertzCT","LabuteASA",
    "fg_amine","fg_nitro","fg_hydroxyl","fg_carbonyl","fg_halogen","fg_arom_N",
]

class GaussianRBF(nn.Module):
    def __init__(self, start=0.0, stop=6.0, num_gaussians=40):
        super().__init__()
        self.register_buffer("offset", torch.linspace(start, stop, num_gaussians))
        self.coeff = -0.5 / ((stop - start) / num_gaussians) ** 2
    def forward(self, dist):
        return torch.exp(self.coeff * (dist.view(-1, 1) - self.offset.view(1, -1)) ** 2)

class HybridGINE(nn.Module):
    def __init__(self, n_glob, hidden_dim=128, num_rbf=40, num_layers=4):
        super().__init__()
        self.emb = nn.Embedding(119, hidden_dim)
        self.rbf = GaussianRBF(0.0, 6.0, num_rbf)
        self.convs = nn.ModuleList([
            GINEConv(nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim)), edge_dim=num_rbf)
            for _ in range(num_layers)
        ])
        self.norms = nn.ModuleList([nn.BatchNorm1d(hidden_dim) for _ in range(num_layers)])
        self.glob_mlp = nn.Sequential(
            nn.Linear(n_glob, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, 64), nn.SiLU(),
            nn.Linear(64, 1),
        )
    def forward_mode(self, data, mode="both"):
        h = self.emb(data.z)
        e = self.rbf(data.edge_attr)
        for conv, norm in zip(self.convs, self.norms):
            h = h + norm(conv(h, data.edge_index, e))
        h_graph = global_mean_pool(h, data.batch)
        h_glob = self.glob_mlp(data.glob_feat.view(h_graph.size(0), -1))
        if mode == "3d_only":
            h_glob = torch.zeros_like(h_glob)
        elif mode == "chem_only":
            h_graph = torch.zeros_like(h_graph)
        return self.head(torch.cat([h_graph, h_glob], dim=-1)).squeeze(-1)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
meta = torch.load(os.path.join(DATA_DIR, "metadata.pt"), weights_only=False)
if "mof_ids" in meta:
    idx_to_mofid = {i: mid for i, mid in enumerate(meta["mof_ids"])}
else:
    geom_df = pd.read_parquet("/home/chem_sanket/mofdb_cleaned/database/mof_master_table.parquet")
    json_df = pd.read_parquet("/home/chem_sanket/mofdb_cleaned/database/json_targets_master.parquet")
    m_df = pd.merge(geom_df, json_df, on="mof_id", how="inner").dropna(
        subset=["surface_area_m2g", "density", "volume", "num_atoms", "mofid"]
    ).reset_index(drop=True)
    idx_to_mofid = dict(enumerate(m_df["mof_id"].tolist()))

feat_df = pd.read_parquet(FEAT_PATH).set_index("mof_id")
valid_ids = set(feat_df.index)
# Only load test-set graphs to keep this blazingly fast!
splits = {}
needed_ids = set()
for sname in ["split_group_mofid", "split_ood_topology"]:
    sp = pd.read_parquet(os.path.join(SPLIT_DIR, f"{sname}.parquet"))
    tr = [m for m in sp.loc[sp["split"] == "train", "mof_id"] if m in valid_ids]
    te = [m for m in sp.loc[sp["split"] == "test", "mof_id"] if m in valid_ids]
    splits[sname] = (tr, te)
    needed_ids.update(te)

graph_by_id = {}
for cf in sorted(glob.glob(os.path.join(DATA_DIR, "graphs_chunk_*.pt"))):
    for g in torch.load(cf, weights_only=False):
        mid = idx_to_mofid.get(int(g.idx.item()))
        if mid in needed_ids:
            g.num_nodes = int(g.z.size(0))
            g.y = torch.tensor([float(feat_df.at[mid, TARGET])], dtype=torch.float32)
            graph_by_id[mid] = g

abl_rows = []
for sname in ["split_group_mofid", "split_ood_topology"]:
    tr_ids, te_ids = splits[sname]
    te_ids = [m for m in te_ids if m in graph_by_id]
    X_tr_raw = feat_df.loc[tr_ids, FEATS_45]
    med = X_tr_raw.median()
    X_tr_imp = X_tr_raw.fillna(med)
    mu, sd = X_tr_imp.mean(), X_tr_imp.std().replace(0, 1.0)
    X_te_norm = ((feat_df.loc[te_ids, FEATS_45].fillna(med) - mu) / sd).values.astype(np.float32)

    y_tr_vals = feat_df.loc[tr_ids, TARGET].to_numpy(dtype=np.float32)
    y_mean_fb, y_std_fb = float(y_tr_vals.mean()), float(y_tr_vals.std())

    te_list = []
    for i, m in enumerate(te_ids):
        g = graph_by_id[m]
        g.glob_feat = torch.from_numpy(X_te_norm[i]).unsqueeze(0)
        te_list.append(g)
    loader = DataLoader(te_list, batch_size=512, shuffle=False, num_workers=4)

    ckpt_path = f"models/hybrid_gine_chemplus45_{sname}.pt"
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = HybridGINE(n_glob=len(FEATS_45)).to(device)
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        model.load_state_dict(ckpt["state_dict"])
        y_mean = float(ckpt.get("y_mean", y_mean_fb))
        y_std = float(ckpt.get("y_std", y_std_fb))
    elif isinstance(ckpt, dict) and "model_state" in ckpt:
        model.load_state_dict(ckpt["model_state"])
        y_mean = float(ckpt.get("y_mean", y_mean_fb))
        y_std = float(ckpt.get("y_std", y_std_fb))
    else:
        model.load_state_dict(ckpt)
        y_mean, y_std = y_mean_fb, y_std_fb
    model.eval()

    for mode in ["both", "chem_only", "3d_only"]:
        preds, trues = [], []
        with torch.no_grad():
            for batch in loader:
                batch = batch.to(device)
                preds.append((model.forward_mode(batch, mode=mode) * y_std + y_mean).cpu().numpy())
                trues.append(batch.y.view(-1).cpu().numpy())
        preds, trues = np.concatenate(preds), np.concatenate(trues)
        r2 = float(r2_score(trues, preds))
        rmse = float(np.sqrt(mean_squared_error(trues, preds)))
        mae = float(mean_absolute_error(trues, preds))
        print(f"  {sname:18s} | {mode:9s} | R2={r2:7.4f} | RMSE={rmse:6.2f} | MAE={mae:6.2f}")
        abl_rows.append({"regime": sname, "branch": mode, "R2": round(r2, 4), "RMSE": round(rmse, 2), "MAE": round(mae, 2)})

pd.DataFrame(abl_rows).to_csv("results/hybrid_branch_ablation.csv", index=False)

# ==========================================================
# UPGRADE 3: Figure 4 — CoRE MOF 2019 Zero-Shot Transfer (300 dpi)
# ==========================================================
print("\n=== [3/3] Generating Figure 4 (CoRE MOF 2019 Zero-Shot Transfer, 300 dpi) ===", flush=True)
core = pd.read_csv(Path.home() / "mofdb_cleaned/coremof/2019-11-01-ASR-public_12020.csv")
c_df = core[["AV_VF", "PLD", "LCD", "ASA_m2_g"]].copy()
c_df.columns = ["void_fraction", "pld", "lcd", "surface_area_m2g"]
c_df = c_df.apply(pd.to_numeric, errors="coerce").dropna()
c_df = c_df[c_df["surface_area_m2g"] >= 0]

dedup = pd.read_parquet(Path.home() / "mofdb_cleaned/database/canonical_dedup.parquet")
is_hmof = dedup["mof_id"].astype(str).str.lower().str.startswith("hmof")
hmof_only = dedup[is_hmof][["void_fraction", "pld", "lcd", "surface_area_m2g"]].dropna()
both_df = dedup[["void_fraction", "pld", "lcd", "surface_area_m2g"]].dropna()

fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.0), dpi=300, sharex=True, sharey=True)
for ax, (title, tr, col) in zip(axes, [
    ("Train: hMOF dedup only (N = 114,711)", hmof_only, "#2563eb"),
    ("Train: hMOF + ToBMOF dedup (N = 127,631)", both_df, "#059669"),
]):
    m = xgb.XGBRegressor(n_estimators=500, max_depth=8, learning_rate=0.05,
                         subsample=0.8, colsample_bytree=0.8, tree_method="hist", random_state=42, n_jobs=8)
    m.fit(tr[["void_fraction", "pld", "lcd"]], tr["surface_area_m2g"])
    y_te = c_df["surface_area_m2g"].to_numpy()
    p_te = m.predict(c_df[["void_fraction", "pld", "lcd"]])
    r2 = r2_score(y_te, p_te)
    rmse = np.sqrt(mean_squared_error(y_te, p_te))
    ax.hexbin(y_te, p_te, gridsize=45, bins="log", cmap="viridis", mincnt=1)
    lim = 6500
    ax.plot([0, lim], [0, lim], "r--", lw=1.0, label="y = x")
    ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.set_xlabel("CoRE MOF 2019 Experimental GSA (m²/g)", fontsize=9)
    ax.text(0.04, 0.88, f"R² = {r2:.4f}\nRMSE = {rmse:.1f} m²/g", transform=ax.transAxes,
            fontsize=9, fontweight="bold", bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cbd5e1", alpha=0.9))
    ax.grid(alpha=0.25)
axes[0].set_ylabel("Zero-Shot Predicted GSA (m²/g)", fontsize=9)
fig.suptitle("Zero-Shot Transfer to Experimental CoRE MOF 2019 ASR (N = 12,020)", fontsize=11.5, fontweight="bold", y=1.01)
fig.tight_layout()
fig.savefig("figures/fig4_coremof_zero_shot.png", dpi=300, bbox_inches="tight")
fig.savefig("figures/fig4_coremof_zero_shot.pdf", bbox_inches="tight")
print("Saved -> figures/fig4_coremof_zero_shot.{png,pdf}")
