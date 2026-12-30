import os, glob, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch_geometric.nn import GINEConv, global_mean_pool
from torch_geometric.loader import DataLoader
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

DATA_DIR = "/scratch/chem_sanket/mof_project/gnn_data"
FEAT_PATH = "/home/chem_sanket/mofdb_cleaned/database/hmof_co2_chemplus_features.parquet"
SPLIT_DIR = "/home/chem_sanket/mofdb_cleaned/database/ood_splits"
OUT_DIR = "/home/chem_sanket/denotion-mof/results"
CKPT_DIR = "/home/chem_sanket/denotion-mof/models/scaling"
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(CKPT_DIR, exist_ok=True)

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

CONFIGS = [
    {"name": "base_128x4_ep15",   "hidden_dim": 128, "num_layers": 4, "num_rbf": 40, "dropout": 0.00, "epochs": 15, "lr": 1e-3, "wd": 1e-4, "bs": 512},
    {"name": "mid_256x6_ep25",    "hidden_dim": 256, "num_layers": 6, "num_rbf": 64, "dropout": 0.10, "epochs": 25, "lr": 8e-4, "wd": 2e-4, "bs": 512},
    {"name": "large_384x8_ep30",  "hidden_dim": 384, "num_layers": 8, "num_rbf": 80, "dropout": 0.15, "epochs": 30, "lr": 5e-4, "wd": 3e-4, "bs": 512},
    {"name": "xlarge_512x8_ep30", "hidden_dim": 512, "num_layers": 8, "num_rbf": 80, "dropout": 0.15, "epochs": 30, "lr": 4e-4, "wd": 5e-4, "bs": 512},
]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}", flush=True)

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

t0 = time.time()
graph_by_id = {}
for cf in sorted(glob.glob(os.path.join(DATA_DIR, "graphs_chunk_*.pt"))):
    for g in torch.load(cf, weights_only=False):
        mid = idx_to_mofid.get(int(g.idx.item()))
        if mid in valid_ids:
            g.num_nodes = int(g.z.size(0))
            g.y = torch.tensor([float(feat_df.at[mid, TARGET])], dtype=torch.float32)
            graph_by_id[mid] = g
print(f"Loaded {len(graph_by_id):,} graphs in {time.time()-t0:.1f}s", flush=True)

class GaussianRBF(nn.Module):
    def __init__(self, start=0.0, stop=6.0, num_gaussians=40):
        super().__init__()
        offset = torch.linspace(start, stop, num_gaussians)
        self.register_buffer("offset", offset)
        self.coeff = -0.5 / ((stop - start) / num_gaussians) ** 2
    def forward(self, dist):
        return torch.exp(self.coeff * (dist.view(-1, 1) - self.offset.view(1, -1)) ** 2)

class HybridGINEScaled(nn.Module):
    def __init__(self, n_glob, hidden_dim=128, num_rbf=40, num_layers=4, dropout=0.0):
        super().__init__()
        self.emb = nn.Embedding(119, hidden_dim)
        self.rbf = GaussianRBF(0.0, 6.0, num_rbf)
        self.convs = nn.ModuleList([
            GINEConv(
                nn.Sequential(
                    nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim, hidden_dim),
                ),
                edge_dim=num_rbf,
            )
            for _ in range(num_layers)
        ])
        self.norms = nn.ModuleList([nn.BatchNorm1d(hidden_dim) for _ in range(num_layers)])
        self.drop = nn.Dropout(dropout)
        self.glob_mlp = nn.Sequential(
            nn.Linear(n_glob, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim), nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2), nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, data):
        h = self.emb(data.z)
        e = self.rbf(data.edge_attr)
        for conv, norm in zip(self.convs, self.norms):
            h = h + self.drop(norm(conv(h, data.edge_index, e)))
        h_graph = global_mean_pool(h, data.batch)
        h_glob = self.glob_mlp(data.glob_feat.view(h_graph.size(0), -1))
        return self.head(torch.cat([h_graph, h_glob], dim=-1)).squeeze(-1)

results = []

def run_split(split_name, split_file):
    sp = pd.read_parquet(os.path.join(SPLIT_DIR, split_file))
    tr_ids = [m for m in sp.loc[sp["split"] == "train", "mof_id"] if m in graph_by_id]
    te_ids = [m for m in sp.loc[sp["split"] == "test", "mof_id"] if m in graph_by_id]

    X_tr_raw = feat_df.loc[tr_ids, FEATS_45].copy()
    med = X_tr_raw.median()
    X_tr_imp = X_tr_raw.fillna(med)
    X_te_imp = feat_df.loc[te_ids, FEATS_45].fillna(med)
    mu = X_tr_imp.mean()
    sd = X_tr_imp.std().replace(0, 1.0)
    X_tr_norm = ((X_tr_imp - mu) / sd).values.astype(np.float32)
    X_te_norm = ((X_te_imp - mu) / sd).values.astype(np.float32)

    tr_list, te_list = [], []
    for i, m in enumerate(tr_ids):
        g = graph_by_id[m]
        g.glob_feat = torch.from_numpy(X_tr_norm[i]).unsqueeze(0)
        tr_list.append(g)
    for i, m in enumerate(te_ids):
        g = graph_by_id[m]
        g.glob_feat = torch.from_numpy(X_te_norm[i]).unsqueeze(0)
        te_list.append(g)

    y_tr = np.array([g.y.item() for g in tr_list], dtype=np.float32)
    y_mean, y_std = float(y_tr.mean()), float(y_tr.std())

    for cfg in CONFIGS:
        t_s = time.time()
        torch.manual_seed(42)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        tr_loader = DataLoader(tr_list, batch_size=cfg["bs"], shuffle=True, num_workers=4, pin_memory=True)
        te_loader = DataLoader(te_list, batch_size=cfg["bs"], shuffle=False, num_workers=4, pin_memory=True)

        model = HybridGINEScaled(
            n_glob=len(FEATS_45),
            hidden_dim=cfg["hidden_dim"],
            num_rbf=cfg["num_rbf"],
            num_layers=cfg["num_layers"],
            dropout=cfg["dropout"],
        ).to(device)
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

        opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"], eta_min=1e-5)
        crit = nn.MSELoss()

        for ep in range(cfg["epochs"]):
            model.train()
            for batch in tr_loader:
                batch = batch.to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
                    pred = model(batch)
                    loss = crit(pred, (batch.y.view(-1) - y_mean) / y_std)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()

        model.eval()
        preds, trues = [], []
        with torch.no_grad():
            for batch in te_loader:
                batch = batch.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
                    p_out = model(batch)
                preds.append((p_out.float() * y_std + y_mean).cpu().numpy())
                trues.append(batch.y.view(-1).cpu().numpy())
        preds = np.concatenate(preds)
        trues = np.concatenate(trues)
        r2 = float(r2_score(trues, preds))
        rmse = float(np.sqrt(mean_squared_error(trues, preds)))
        mae = float(mean_absolute_error(trues, preds))
        elapsed = time.time() - t_s
        vram_gb = (torch.cuda.max_memory_allocated() / 1e9) if torch.cuda.is_available() else 0.0

        torch.save(model.state_dict(), os.path.join(CKPT_DIR, f"{cfg['name']}_{split_name}.pt"))
        print(
            f"{split_name:18s} | {cfg['name']:18s} | params={n_params:9,d} | "
            f"R2={r2:7.4f} | RMSE={rmse:6.2f} | MAE={mae:6.2f} | vram={vram_gb:4.1f}GB | {elapsed:5.0f}s",
            flush=True,
        )
        results.append({
            "regime": split_name, "config": cfg["name"], "params": n_params,
            "hidden_dim": cfg["hidden_dim"], "num_layers": cfg["num_layers"],
            "num_rbf": cfg["num_rbf"], "dropout": cfg["dropout"], "epochs": cfg["epochs"],
            "R2": r2, "RMSE": rmse, "MAE": mae, "vram_gb": round(vram_gb, 2), "seconds": round(elapsed, 1),
        })

print("\n=== Hybrid 3D GINE + Chem+ 45 Capacity Scaling Ablation (CO2 @ 2.5 bar, BF16) ===", flush=True)
for sname, sfile in [
    ("split_group_mofid", "split_group_mofid.parquet"),
    ("split_ood_topology", "split_ood_topology.parquet"),
]:
    run_split(sname, sfile)

out_csv = os.path.join(OUT_DIR, "hybrid_scaling_ablation.csv")
pd.DataFrame(results).to_csv(out_csv, index=False)
print(f"\nSaved: {out_csv}", flush=True)
