import os, glob, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch_geometric.nn import CGConv, GINEConv, global_mean_pool
from torch_geometric.loader import DataLoader
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

DATA_DIR = "/scratch/chem_sanket/mof_project/gnn_data"
CO2_PATH = "/home/chem_sanket/mofdb_cleaned/database/canonical_dedup_co2.parquet"
SPLIT_DIR = "/home/chem_sanket/mofdb_cleaned/database/ood_splits"
OUT_DIR = "/home/chem_sanket/denotion-mof/results"
os.makedirs(OUT_DIR, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}", flush=True)

# Map g.idx -> mof_id (exact same logic as Task 5)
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

co2_df = pd.read_parquet(CO2_PATH)
co2_df = co2_df[co2_df["co2_uptake_2p5bar"].notna()].copy()
co2_map = dict(zip(co2_df["mof_id"], co2_df["co2_uptake_2p5bar"].astype(np.float32)))
print(f"Labeled CO2 targets available: {len(co2_map):,}", flush=True)

print("Loading graph shards & assigning CO2 @ 2.5 bar target...", flush=True)
t0 = time.time()
graph_by_id = {}
for cf in sorted(glob.glob(os.path.join(DATA_DIR, "graphs_chunk_*.pt"))):
    for g in torch.load(cf, weights_only=False):
        mid = idx_to_mofid.get(int(g.idx.item()))
        if mid in co2_map:
            g.num_nodes = int(g.z.size(0))
            g.y = torch.tensor([co2_map[mid]], dtype=torch.float32)
            graph_by_id[mid] = g
print(f"Loaded {len(graph_by_id):,} CO2-labeled graphs in {time.time()-t0:.1f}s", flush=True)

class GaussianRBF(nn.Module):
    def __init__(self, start=0.0, stop=6.0, num_gaussians=40):
        super().__init__()
        offset = torch.linspace(start, stop, num_gaussians)
        self.register_buffer("offset", offset)
        self.coeff = -0.5 / ((stop - start) / num_gaussians) ** 2
    def forward(self, dist):
        return torch.exp(self.coeff * (dist.view(-1, 1) - self.offset.view(1, -1)) ** 2)

class CrystalGNN(nn.Module):
    def __init__(self, arch="cgcnn", hidden_dim=128, num_rbf=40, num_layers=4):
        super().__init__()
        self.arch = arch
        self.emb = nn.Embedding(119, hidden_dim)
        self.rbf = GaussianRBF(0.0, 6.0, num_rbf)
        if arch == "cgcnn":
            self.convs = nn.ModuleList([CGConv(hidden_dim, dim=num_rbf, batch_norm=True) for _ in range(num_layers)])
        elif arch == "gine":
            self.convs = nn.ModuleList([
                GINEConv(
                    nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim)),
                    edge_dim=num_rbf,
                )
                for _ in range(num_layers)
            ])
        self.norms = nn.ModuleList([nn.BatchNorm1d(hidden_dim) for _ in range(num_layers)])
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, 64), nn.SiLU(),
            nn.Linear(64, 1),
        )

    def forward(self, data):
        h = self.emb(data.z)
        e = self.rbf(data.edge_attr)
        for conv, norm in zip(self.convs, self.norms):
            if self.arch == "cgcnn":
                h = h + conv(h, data.edge_index, e)
            else:
                h = h + norm(conv(h, data.edge_index, e))
        return self.head(global_mean_pool(h, data.batch)).squeeze(-1)

results = []
pred_frames = []

def run_exp(arch, split_name, split_file, epochs=30, batch_size=512):
    t_start = time.time()
    sp = pd.read_parquet(os.path.join(SPLIT_DIR, split_file))
    tr_ids = [m for m in sp.loc[sp["split"] == "train", "mof_id"] if m in graph_by_id]
    te_ids = [m for m in sp.loc[sp["split"] == "test", "mof_id"] if m in graph_by_id]
    tr_list = [graph_by_id[m] for m in tr_ids]
    te_list = [graph_by_id[m] for m in te_ids]

    y_tr = np.array([g.y.item() for g in tr_list], dtype=np.float32)
    y_mean, y_std = float(y_tr.mean()), float(y_tr.std())

    tr_loader = DataLoader(tr_list, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)
    te_loader = DataLoader(te_list, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)

    torch.manual_seed(42)
    model = CrystalGNN(arch=arch).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    crit = nn.MSELoss()

    for ep in range(epochs):
        model.train()
        for batch in tr_loader:
            batch = batch.to(device, non_blocking=True)
            opt.zero_grad()
            loss = crit(model(batch), (batch.y.view(-1) - y_mean) / y_std)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for batch in te_loader:
            batch = batch.to(device, non_blocking=True)
            p = model(batch) * y_std + y_mean
            preds.append(p.cpu().numpy())
            trues.append(batch.y.view(-1).cpu().numpy())
    preds = np.concatenate(preds)
    trues = np.concatenate(trues)
    r2 = float(r2_score(trues, preds))
    rmse = float(np.sqrt(mean_squared_error(trues, preds)))
    mae = float(mean_absolute_error(trues, preds))
    elapsed = time.time() - t_start
    print(f"{split_name:18s} | {arch:6s} | N_tr={len(tr_ids):6d} N_te={len(te_ids):5d} | R2={r2:7.4f} | RMSE={rmse:6.2f} | MAE={mae:6.2f} | {elapsed:.0f}s", flush=True)

    results.append({
        "regime": split_name, "arch": arch,
        "N_train": len(tr_ids), "N_test": len(te_ids),
        "R2": r2, "RMSE": rmse, "MAE": mae, "seconds": round(elapsed, 1),
    })
    pred_frames.append(pd.DataFrame({
        "regime": split_name, "arch": arch,
        "mof_id": te_ids, "y_true": trues, "y_pred": preds,
    }))

print("\n=== Week 2: 3D Crystal-Graph CO2 @ 2.5 bar Benchmark (30 epochs) ===", flush=True)
for sname, sfile in [
    ("split_group_mofid", "split_group_mofid.parquet"),
    ("split_ood_topology", "split_ood_topology.parquet"),
]:
    for arch in ["cgcnn", "gine"]:
        run_exp(arch, sname, sfile, epochs=30)

pd.DataFrame(results).to_csv(os.path.join(OUT_DIR, "gnn_co2_results_30ep.csv"), index=False)
preds_all = pd.concat(pred_frames, ignore_index=True)
preds_all.to_parquet(os.path.join(OUT_DIR, "gnn_co2_preds_30ep.parquet"), index=False)
print(f"\nSaved: {OUT_DIR}/gnn_co2_results_30ep.csv")
print(f"Saved: {OUT_DIR}/gnn_co2_preds_30ep.parquet ({len(preds_all):,} rows)")
