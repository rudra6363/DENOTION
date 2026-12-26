import os, glob, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch_geometric.nn import CGConv, GINEConv, TransformerConv, global_mean_pool
from torch_geometric.loader import DataLoader
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

DATA_DIR = "/scratch/chem_sanket/mof_project/gnn_data"
DEDUP_PATH = "/home/chem_sanket/mofdb_cleaned/database/canonical_dedup.parquet"
SPLIT_DIR = "/home/chem_sanket/mofdb_cleaned/database/ood_splits"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}", flush=True)

# Map g.idx -> mof_id using metadata.pt or original 140,704 cleaned order
meta = torch.load(os.path.join(DATA_DIR, "metadata.pt"), weights_only=False)
if "mof_ids" in meta:
    idx_to_mofid = {i: mid for i, mid in enumerate(meta["mof_ids"])}
else:
    geom_df = pd.read_parquet('/home/chem_sanket/mofdb_cleaned/database/mof_master_table.parquet')
    json_df = pd.read_parquet('/home/chem_sanket/mofdb_cleaned/database/json_targets_master.parquet')
    m_df = pd.merge(geom_df, json_df, on='mof_id', how='inner').dropna(
        subset=['surface_area_m2g', 'density', 'volume', 'num_atoms', 'mofid']
    ).reset_index(drop=True)
    idx_to_mofid = dict(enumerate(m_df["mof_id"].tolist()))

dedup_df = pd.read_parquet(DEDUP_PATH)
valid_mofids = set(dedup_df["mof_id"])

print("Loading graph shards & filtering to canonical_dedup (127,631)...", flush=True)
t0 = time.time()
graph_by_id = {}
for cf in sorted(glob.glob(os.path.join(DATA_DIR, "graphs_chunk_*.pt"))):
    for g in torch.load(cf, weights_only=False):
        mid = idx_to_mofid.get(int(g.idx.item()))
        if mid in valid_mofids:
            g.num_nodes = int(g.z.size(0)); graph_by_id[mid] = g
print(f"Loaded {len(graph_by_id):,} dedup graphs in {time.time()-t0:.1f}s", flush=True)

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
                GINEConv(nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim)),
                         edge_dim=num_rbf)
                for _ in range(num_layers)
            ])
        elif arch == "transformer":
            self.convs = nn.ModuleList([
                TransformerConv(hidden_dim, hidden_dim // 4, heads=4, edge_dim=num_rbf, dropout=0.0)
                for _ in range(num_layers)
            ])
        self.norms = nn.ModuleList([nn.BatchNorm1d(hidden_dim) for _ in range(num_layers)])
        self.head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 64), nn.SiLU(), nn.Linear(64, 1))

    def forward(self, data):
        h = self.emb(data.z)
        e = self.rbf(data.edge_attr)
        for conv, norm in zip(self.convs, self.norms):
            if self.arch == "cgcnn":
                h = h + conv(h, data.edge_index, e)
            else:
                h = h + norm(conv(h, data.edge_index, e))
        return self.head(global_mean_pool(h, data.batch)).squeeze(-1)

def run_exp(arch, split_name, split_file, epochs=15, batch_size=512):
    sp = pd.read_parquet(os.path.join(SPLIT_DIR, split_file))
    tr_ids = sp.loc[sp["split"] == "train", "mof_id"]
    te_ids = sp.loc[sp["split"] == "test", "mof_id"]
    tr_list = [graph_by_id[m] for m in tr_ids if m in graph_by_id]
    te_list = [graph_by_id[m] for m in te_ids if m in graph_by_id]

    y_tr = np.array([g.y.item() for g in tr_list], dtype=np.float32)
    y_mean, y_std = float(y_tr.mean()), float(y_tr.std())

    tr_loader = DataLoader(tr_list, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)
    te_loader = DataLoader(te_list, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)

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
    r2 = r2_score(trues, preds)
    rmse = np.sqrt(mean_squared_error(trues, preds))
    mae = mean_absolute_error(trues, preds)
    print(f"{split_name:20s} | {arch:12s} | R2={r2:7.4f} | RMSE={rmse:7.2f} | MAE={mae:7.2f}", flush=True)

print("\n=== Task 5 3D Crystal-Graph OOD Benchmark (15 epochs) ===", flush=True)
for sname, sfile in [
    ("mofid_core", "split_group_mofid.parquet"),
    ("topology_OOD", "split_ood_topology.parquet"),
    ("source_hMOF->tobmof", "split_ood_source.parquet"),
]:
    for arch in ["cgcnn", "gine", "transformer"]:
        run_exp(arch, sname, sfile, epochs=15)
