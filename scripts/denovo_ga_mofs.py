#!/usr/bin/env python3
"""
DENOTION v3.0 (Phase 1) — Conditional De-Novo MOF Generator via Genetic Algorithm.
Recombines real metal-node SBUs and RDKit-validated organic linkers from hMOF,
enforces strict novelty against the 127,631-MOF catalog, and optimizes toward
researcher-specified CO2 @ 2.5 bar, pore, density, and metal constraints.
"""
import argparse, json, os, random, re, time
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors
from xgboost import XGBRegressor

RDLogger.DisableLog("rdApp.*")

DEDUP_CO2_PATH = "/home/chem_sanket/mofdb_cleaned/database/canonical_dedup_co2.parquet"
OUT_DIR = "/home/chem_sanket/denotion-mof/results"

EN_MAP = {
    "H":2.20,"Li":0.98,"Be":1.57,"B":2.04,"C":2.55,"N":3.04,"O":3.44,"F":3.98,
    "Na":0.93,"Mg":1.31,"Al":1.61,"Si":1.90,"P":2.19,"S":2.58,"Cl":3.16,"K":0.82,
    "Ca":1.00,"Sc":1.36,"Ti":1.54,"V":1.63,"Cr":1.66,"Mn":1.55,"Fe":1.83,"Co":1.88,
    "Ni":1.91,"Cu":1.90,"Zn":1.65,"Ga":1.81,"Sr":0.95,"Y":1.22,"Zr":1.33,"Nb":1.60,
    "Mo":2.16,"Ag":1.93,"Cd":1.69,"In":1.78,"Sn":1.96,"I":2.66,"Br":2.96,"Ba":0.89,
    "La":1.10,"Ce":1.12,"Hf":1.30,"W":2.36,"Pb":2.33,"Bi":2.02,"U":1.38
}
Z_MAP = {
    "H":1,"Li":3,"Be":4,"B":5,"C":6,"N":7,"O":8,"F":9,"Na":11,"Mg":12,"Al":13,
    "Si":14,"P":15,"S":16,"Cl":17,"K":19,"Ca":20,"Sc":21,"Ti":22,"V":23,"Cr":24,
    "Mn":25,"Fe":26,"Co":27,"Ni":28,"Cu":29,"Zn":30,"Ga":31,"Sr":38,"Y":39,"Zr":40,
    "Nb":41,"Mo":42,"Ag":47,"Cd":48,"In":49,"Sn":50,"Br":35,"I":53,"Ba":56,"La":57,
    "Ce":58,"Hf":72,"W":74,"Pb":82,"Bi":83,"U":92
}
METALS = set(Z_MAP.keys()) - {"H","B","C","N","O","F","Si","P","S","Cl","Br","I"}

def parse_mofid_core(s: str):
    if not isinstance(s, str) or "MOFid-v1" not in s:
        return [], [], "pcu.cat0"
    parts = s.split(" MOFid-v1.")
    body = parts[0].strip()
    tag = parts[1].strip() if len(parts) > 1 else "pcu.cat0"
    frags = [f.strip() for f in body.split(".") if f.strip()]
    nodes, linkers = [], []
    for f in frags:
        elems = set(re.findall(r"[A-Z][a-z]?", f))
        if elems & METALS:
            nodes.append(f)
        else:
            linkers.append(f)
    return nodes, linkers, tag

def extract_metal_elems(node_str: str):
    return [e for e in re.findall(r"[A-Z][a-z]?", node_str) if e in METALS]

def linker_feats(smiles_list):
    joined = ".".join(smiles_list)
    mol = Chem.MolFromSmiles(joined)
    if mol is None:
        return None
    n_hal = sum(1 for a in mol.GetAtoms() if a.GetSymbol() in ("F", "Cl", "Br", "I"))
    n_n = sum(1 for a in mol.GetAtoms() if a.GetSymbol() == "N")
    n_c = max(1, sum(1 for a in mol.GetAtoms() if a.GetSymbol() == "C"))
    n_o = sum(1 for a in mol.GetAtoms() if a.GetSymbol() == "O")
    return {
        "MolWt": Descriptors.MolWt(mol),
        "MolLogP": Descriptors.MolLogP(mol),
        "TPSA": Descriptors.TPSA(mol),
        "FractionCSP3": Descriptors.FractionCSP3(mol),
        "NumAromaticRings": rdMolDescriptors.CalcNumAromaticRings(mol),
        "NumHAcceptors": rdMolDescriptors.CalcNumHBA(mol),
        "NumHDonors": rdMolDescriptors.CalcNumHBD(mol),
        "fg_halogen": float(n_hal),
        "fg_carbonyl": float(joined.count("C(=O)")),
        "fg_nitrile": float(joined.count("C#N")),
        "N_over_C": n_n / n_c,
        "O_over_C": n_o / n_c,
    }

def node_feats(node_str: str):
    ms = extract_metal_elems(node_str)
    if not ms:
        return {"metal_Z": 0.0, "metal_EN": 0.0}
    return {
        "metal_Z": float(np.mean([Z_MAP.get(m, 0) for m in ms])),
        "metal_EN": float(np.mean([EN_MAP.get(m, 0.0) for m in ms])),
    }

def featurize_candidate(node_str, linkers, vf, pld, lcd, density):
    lf = linker_feats(linkers)
    if lf is None:
        return None
    nf = node_feats(node_str)
    rec = {
        "void_fraction": vf, "pld": pld, "lcd": lcd, "density": density,
        **nf, **lf
    }
    return rec

FEATS = [
    "void_fraction", "pld", "lcd", "density", "metal_Z", "metal_EN",
    "MolWt", "MolLogP", "TPSA", "FractionCSP3", "NumAromaticRings",
    "NumHAcceptors", "NumHDonors", "fg_halogen", "fg_carbonyl",
    "fg_nitrile", "N_over_C", "O_over_C",
]

def build_library_and_train(df, allowed_metals, max_train=114711):
    t0 = time.time()
    existing_sigs = set()
    node_pool, linker_pool, topo_pool = {}, {}, {}
    rows, ys = [], []

    for _, r in df.iterrows():
        nodes, linkers, tag = parse_mofid_core(r["mofid_core"])
        if nodes and linkers:
            sig = ".".join(sorted(linkers)) + "||" + ".".join(sorted(nodes))
            existing_sigs.add(sig)
        if pd.isna(r["co2_uptake_2p5bar"]):
            continue
        if not nodes or not linkers:
            continue
        # Only add allowed metals to generative pool
        m_elems = set(extract_metal_elems(nodes[0]))
        if m_elems and m_elems.issubset(allowed_metals):
            node_pool[nodes[0]] = node_pool.get(nodes[0], 0) + 1
            for lk in linkers:
                if 3 <= len(lk) <= 90:
                    linker_pool[lk] = linker_pool.get(lk, 0) + 1
            topo_pool[tag] = topo_pool.get(tag, 0) + 1

        if len(rows) < max_train:
            f = featurize_candidate(
                nodes[0], linkers,
                float(r["void_fraction"]), float(r["pld"]),
                float(r["lcd"]), float(r["density"])
            )
            if f is not None:
                rows.append(f)
                ys.append(float(r["co2_uptake_2p5bar"]))

    X = pd.DataFrame(rows)[FEATS]
    y = np.array(ys, dtype=np.float32)

    # Filter linker pool to RDKit-valid top building blocks for fast clean evolution
    valid_linkers = [lk for lk, _ in sorted(linker_pool.items(), key=lambda kv: -kv[1])[:1000] if len(lk) >= 8 and ("C(=O)" in lk or "C#N" in lk or "n" in lk) and Chem.MolFromSmiles(lk) is not None]
    clean_nodes = [(nd, cnt) for nd, cnt in sorted(node_pool.items(), key=lambda kv: -kv[1]) if len(nd) <= 35]
    # Balance pool: keep up to 4 clean SBUs per metal so rare metals stay active in evolution
    per_m_cnt, valid_nodes = {}, []
    for nd, cnt in clean_nodes:
        ms = tuple(sorted(set(extract_metal_elems(nd))))
        if not ms:
            continue
        k = ms[0]
        if per_m_cnt.get(k, 0) < 4:
            valid_nodes.append(nd)
            per_m_cnt[k] = per_m_cnt.get(k, 0) + 1
    print("Clean SBU pool by metal:", dict(sorted(per_m_cnt.items())))
    valid_topos = [tp for tp, _ in sorted(topo_pool.items(), key=lambda kv: -kv[1]) if "ERROR" not in tp.upper() and "UNKNOWN" not in tp.upper()][:10]

    model = XGBRegressor(
        n_estimators=500, max_depth=7, learning_rate=0.05,
        subsample=0.85, colsample_bytree=0.85,
        tree_method="hist", device="cuda", random_state=42
    )
    model.fit(X, y)
    print(f"Trained surrogate XGBoost on {len(X):,} MOFs in {time.time()-t0:.1f}s | Pool: {len(valid_nodes)} nodes, {len(valid_linkers)} RDKit-valid linkers, {len(valid_topos)} topos")
    return model, existing_sigs, valid_nodes, valid_linkers, valid_topos

def sig_of(node, linkers):
    return ".".join(sorted(linkers)) + "||" + node

def main():
    p = argparse.ArgumentParser(description="DENOTION v3.0 De-Novo GA MOF Generator")
    p.add_argument("--target-co2", type=float, default=None, help="If omitted, maximizes CO2@2.5bar")
    p.add_argument("--min-pld", type=float, default=4.0)
    p.add_argument("--max-pld", type=float, default=14.0)
    p.add_argument("--min-vf", type=float, default=0.55)
    p.add_argument("--max-vf", type=float, default=0.86)
    p.add_argument("--min-density", type=float, default=0.50)
    p.add_argument("--max-density", type=float, default=1.20)
    p.add_argument("--metals", type=str, default="Zn,Cu,Fe,Al,Mg,Zr,Co,Ni,Cr,V,Mn,Ti,Ca,Sc,In,Ga,Mo,Hf,Y,La,Ce,Cd,Ag,Ba,Sr,W")
    p.add_argument("--pop-size", type=int, default=160)
    p.add_argument("--generations", type=int, default=15)
    p.add_argument("--top-k", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    rng = random.Random(args.seed)
    np.random.seed(args.seed)
    allowed = {m.strip() for m in args.metals.split(",") if m.strip()}

    print(f"Loading catalog from {DEDUP_CO2_PATH} ...")
    df = pd.read_parquet(DEDUP_CO2_PATH)
    model, existing_sigs, nodes, linkers, topos = build_library_and_train(df, allowed)

    def random_ind():
        n_lk = rng.choice([2, 3])
        lks = sorted(rng.sample(linkers, n_lk))
        nd = rng.choice(nodes)
        tp = rng.choice(topos)
        pld = round(rng.uniform(args.min_pld, args.max_pld), 2)
        lcd = round(min(30.0, pld + rng.uniform(1.0, 6.0)), 2)
        vf = round(rng.uniform(args.min_vf, args.max_vf), 3)
        dens = round(rng.uniform(args.min_density, args.max_density), 3)
        return {"node": nd, "linkers": lks, "topo": tp, "pld": pld, "lcd": lcd, "vf": vf, "density": dens}

    def mutate(ind):
        c = {"node": ind["node"], "linkers": list(ind["linkers"]), "topo": ind["topo"],
             "pld": ind["pld"], "lcd": ind["lcd"], "vf": ind["vf"], "density": ind["density"]}
        op = rng.random()
        if op < 0.35:
            idx = rng.randrange(len(c["linkers"]))
            c["linkers"][idx] = rng.choice(linkers)
            c["linkers"] = sorted(set(c["linkers"]))
            if len(c["linkers"]) < 2:
                c["linkers"].append(rng.choice(linkers))
        elif op < 0.55:
            c["node"] = rng.choice(nodes)
        elif op < 0.70:
            c["topo"] = rng.choice(topos)
        else:
            c["pld"] = round(float(np.clip(c["pld"] + rng.uniform(-1.5, 1.5), args.min_pld, args.max_pld)), 2)
            c["lcd"] = round(float(np.clip(c["pld"] + rng.uniform(1.0, 5.5), c["pld"] + 0.5, 30.0)), 2)
            c["vf"] = round(float(np.clip(c["vf"] + rng.uniform(-0.08, 0.08), args.min_vf, args.max_vf)), 3)
            c["density"] = round(float(np.clip(c["density"] + rng.uniform(-0.12, 0.12), args.min_density, args.max_density)), 3)
        return c

    def crossover(a, b):
        lks = sorted(set([rng.choice(a["linkers"]), rng.choice(b["linkers"])]))
        if len(lks) < 2:
            lks.append(rng.choice(linkers))
        return {
            "node": rng.choice([a["node"], b["node"]]),
            "linkers": lks,
            "topo": rng.choice([a["topo"], b["topo"]]),
            "pld": round(0.5 * (a["pld"] + b["pld"]), 2),
            "lcd": round(0.5 * (a["lcd"] + b["lcd"]), 2),
            "vf": round(0.5 * (a["vf"] + b["vf"]), 3),
            "density": round(0.5 * (a["density"] + b["density"]), 3),
        }

    def score_pop(pop):
        feats, valid = [], []
        for ind in pop:
            sig = sig_of(ind["node"], ind["linkers"])
            if sig in existing_sigs:
                continue  # Strict novelty enforcement
            f = featurize_candidate(ind["node"], ind["linkers"], ind["vf"], ind["pld"], ind["lcd"], ind["density"])
            if f is None:
                continue
            feats.append(f)
            valid.append(ind)
        if not valid:
            return []
        X_p = pd.DataFrame(feats)[FEATS]
        preds = model.predict(X_p)
        scored = []
        for ind, pred, f in zip(valid, preds, feats):
            pred = float(pred)
            fit = -abs(pred - args.target_co2) if args.target_co2 is not None else pred
            scored.append((fit, pred, ind, f))
        scored.sort(key=lambda x: -x[0])
        return scored

    pop = [random_ind() for _ in range(args.pop_size)]
    best_ever = {}

    print(f"\n=== Evolving De-Novo MOFs ({args.generations} generations, pop={args.pop_size}) ===")
    for gen in range(1, args.generations + 1):
        scored = score_pop(pop)
        for fit, pred, ind, f in scored[:120]:
            s = sig_of(ind["node"], ind["linkers"])
            if s not in best_ever or fit > best_ever[s][0]:
                best_ever[s] = (fit, pred, ind, f)
        top = scored[:max(20, args.pop_size // 5)]
        print(f"  Gen {gen:2d}/{args.generations} | Novel scored: {len(scored):3d} | Best pred CO2@2.5bar: {top[0][1]:6.2f} | Mean top-20: {np.mean([x[1] for x in top]):6.2f}")
        elites = [x[2] for x in top[:15]]
        next_pop = list(elites)
        while len(next_pop) < args.pop_size:
            if rng.random() < 0.5:
                next_pop.append(mutate(rng.choice(top)[2]))
            else:
                next_pop.append(mutate(crossover(rng.choice(top)[2], rng.choice(top)[2])))
        pop = next_pop

    pool_ranked = sorted(best_ever.values(), key=lambda x: -x[0])
    ranked, used_linkers, used_metals = [], set(), set()
    # Pass 1: strictly 1 novel candidate per unique metal + zero duplicate linkers
    for item in pool_ranked:
        ms = tuple(sorted(set(extract_metal_elems(item[2]["node"]))))
        lks = set(item[2]["linkers"])
        if not ms or ms[0] in used_metals or (lks & used_linkers):
            continue
        ranked.append(item)
        used_metals.add(ms[0])
        used_linkers.update(lks)
        if len(ranked) >= args.top_k:
            break
    # Pass 2: fill remaining slots with unique linkers if fewer than top_k metals exist
    if len(ranked) < args.top_k:
        for item in pool_ranked:
            lks = set(item[2]["linkers"])
            if lks & used_linkers:
                continue
            ranked.append(item)
            used_linkers.update(lks)
            if len(ranked) >= args.top_k:
                break
    out_recs = []
    print(f"\n=== Top {len(ranked)} NOVEL De-Novo MOF Blueprints (Verified NOT in 127,631-MOF Catalog) ===")
    for rank, (fit, pred, ind, f) in enumerate(ranked, 1):
        metals = sorted(set(extract_metal_elems(ind["node"])))
        mofid_new = ".".join(ind["linkers"] + [ind["node"]]) + f" MOFid-v1.{ind['topo']}"
        rec = {
            "rank": rank,
            "novel_mofid": mofid_new,
            "metals": ",".join(metals),
            "metal_node_sbu": ind["node"],
            "linkers": ind["linkers"],
            "topology": ind["topo"],
            "pred_co2_2p5bar": round(pred, 2),
            "target_vf": ind["vf"],
            "target_pld_A": ind["pld"],
            "target_lcd_A": ind["lcd"],
            "target_density_gcm3": ind["density"],
            "fg_halogen": int(f["fg_halogen"]),
            "fg_carbonyl": int(f["fg_carbonyl"]),
            "in_catalog": False,
        }
        out_recs.append(rec)
        print(f"\n[{rank}] NOVEL | Pred CO2@2.5bar: {rec['pred_co2_2p5bar']} | Metals: {rec['metals']} | Topo: {rec['topology']}")
        print(f"    Node SBU: {rec['metal_node_sbu']}")
        print(f"    Linkers ({len(rec['linkers'])}): {' . '.join(rec['linkers'])}")
        print(f"    Target pore: VF={rec['target_vf']} | PLD/LCD={rec['target_pld_A']}/{rec['target_lcd_A']} A | Density={rec['target_density_gcm3']} g/cm3 | Halogens={rec['fg_halogen']}")

    os.makedirs(OUT_DIR, exist_ok=True)
    pd.DataFrame(out_recs).to_csv(os.path.join(OUT_DIR, "denovo_generated_mofs.csv"), index=False)
    with open(os.path.join(OUT_DIR, "denovo_generated_mofs.json"), "w") as f:
        json.dump(out_recs, f, indent=2)
    print(f"\nSaved -> {OUT_DIR}/denovo_generated_mofs.{{csv,json}}")

if __name__ == "__main__":
    main()
