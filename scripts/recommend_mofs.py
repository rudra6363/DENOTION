#!/usr/bin/env python3
"""
DENOTION v2.0 — Inverse MOF Screening & Synthesis Methodology Recommender.
Given researcher target requirements, ranks candidate MOFs from the canonical
deduplicated database and attaches chemistry-matched reticular synthesis templates.
"""
import argparse
import json
import os
import re
import numpy as np
import pandas as pd

DEDUP_CO2_PATH = "/home/chem_sanket/mofdb_cleaned/database/canonical_dedup_co2.parquet"
CHEMPLUS_PATH = "/home/chem_sanket/mofdb_cleaned/database/hmof_co2_chemplus_features.parquet"
UNC_PATH = "/home/chem_sanket/denotion-mof/results/co2_cross_model_uncertainty.csv"

METALS = {
    "Li","Be","Na","Mg","Al","K","Ca","Sc","Ti","V","Cr","Mn","Fe","Co","Ni","Cu","Zn",
    "Ga","Sr","Y","Zr","Nb","Mo","Ag","Cd","In","Sn","Ba","La","Ce","Nd","Sm","Eu","Gd",
    "Tb","Dy","Er","Yb","Hf","W","Pt","Au","Pb","Bi","U"
}

def extract_metals(formula: str):
    if not isinstance(formula, str):
        return []
    tokens = re.findall(r"([A-Z][a-z]?)", formula)
    seen = []
    for t in tokens:
        if t in METALS and t not in seen:
            seen.append(t)
    return seen

def recommend_synthesis(metals, row):
    """Rule-based reticular synthesis template matched to metal node + linker chemistry."""
    mset = set(metals)
    linker = str(row.get("mofid_core", "")).lower()
    fg_amine = float(row.get("fg_amine", 0) or 0)
    fg_carb = float(row.get("fg_carbonyl", 0) or 0)
    fg_halo = float(row.get("fg_halogen", 0) or 0)
    vf = float(row.get("void_fraction", 0) or 0)
    dens = float(row.get("density", 0) or 0)

    # Primary metal-node route selection
    if mset & {"Zr", "Hf", "Ti"}:
        route = "Modulated solvothermal synthesis"
        conditions = "DMF solvent, acetic/benzoic/formic acid modulator (10–30 eq), 120 °C, 24–48 h, sealed vial/autoclave."
        activation = "Solvent exchange with dry methanol/acetone (3×), vacuum activation at 120–150 °C."
    elif ("n1" in linker or "cn" in linker) and (mset & {"Zn", "Co"}) and fg_carb == 0:
        route = "Room-temperature precipitation or mechanochemical (ZIF-like route)"
        conditions = "Methanol or aqueous base (TEA/NaOH), 25–60 °C, 1–24 h; optional liquid-assisted grinding."
        activation = "Wash with methanol, vacuum dry at 80–120 °C."
    elif mset & {"Cu", "Zn", "Co", "Ni", "Fe", "Mn", "Cr", "Al", "Mg", "V"}:
        route = "Classic solvothermal synthesis"
        conditions = "DMF/DEF (or DMF:EtOH:H2O co-solvent), 85–120 °C, 24–72 h under autogenous pressure."
        activation = "Sequential DMF -> MeOH/CH2Cl2 solvent exchange (3 days), mild vacuum activation (80–120 °C)."
    else:
        route = "Exploratory solvothermal screening"
        conditions = "High-throughput 24-well screening in DMF, DMA, and H2O/EtOH across 80–140 °C."
        activation = "Low-boiling solvent exchange prior to vacuum degas."

    notes = []
    if fg_amine > 0:
        notes.append("Linker contains amine/N-donor groups: watch for unintended metal-amine coordination; consider acidic modulator or post-synthetic modification (PSM).")
    if fg_halo > 0:
        notes.append("Halogenated linker: improves CO2 quadrupolar affinity; monitor solubility in polar aprotic solvents.")
    if dens > 0 and dens < 0.50:
        notes.append("Ultra-light framework (density < 0.5 g/cm3): prone to pore collapse on direct vacuum drying; consider supercritical CO2 activation.")
    if vf > 0.85:
        notes.append("Very high void fraction (> 0.85): verify catenation/interpenetration control via linker concentration and temperature.")

    return {
        "route": route,
        "conditions": conditions,
        "activation": activation,
        "chemistry_notes": notes,
        "characterization_checklist": [
            "PXRD vs. simulated CIF pattern (phase purity)",
            "77 K N2 sorption isotherm (experimental BET surface area)",
            "TGA under N2/air (thermal stability & activation window)",
            "CO2 adsorption isotherm at 298 K up to 2.5 bar (target validation)",
        ],
        "caveat": "Hypothetical hMOF candidate: template matched to metal-node & linker class, not a verified lab yield.",
    }

def load_catalog():
    df = pd.read_parquet(DEDUP_CO2_PATH)
    chem = pd.read_parquet(CHEMPLUS_PATH)
    keep_chem = [c for c in chem.columns if c not in df.columns or c == "mof_id"]
    df = df.merge(chem[keep_chem], on="mof_id", how="left")
    if os.path.exists(UNC_PATH):
        unc = pd.read_csv(UNC_PATH)
        # Keep available uncertainty column gracefully
        ucol = next((c for c in unc.columns if "std" in c.lower() or "disagree" in c.lower()), None)
        if ucol and "mof_id" in unc.columns:
            df = df.merge(unc[["mof_id", ucol]].rename(columns={ucol: "uncertainty_std"}), on="mof_id", how="left")
    if "uncertainty_std" not in df.columns:
        df["uncertainty_std"] = np.nan
    df["metals_list"] = df["formula"].apply(extract_metals)
    df["metals_str"] = df["metals_list"].apply(lambda xs: ",".join(xs) if xs else "Unknown")
    return df

def search_candidates(args, df):
    sub = df.copy()
    if args.min_co2 is not None:
        sub = sub[sub["co2_uptake_2p5bar"] >= args.min_co2]
    if args.min_gsa is not None:
        sub = sub[sub["surface_area_m2g"] >= args.min_gsa]
    if args.max_gsa is not None:
        sub = sub[sub["surface_area_m2g"] <= args.max_gsa]
    if args.min_pld is not None:
        sub = sub[sub["pld"] >= args.min_pld]
    if args.max_pld is not None:
        sub = sub[sub["pld"] <= args.max_pld]
    if args.min_lcd is not None:
        sub = sub[sub["lcd"] >= args.min_lcd]
    if args.max_lcd is not None:
        sub = sub[sub["lcd"] <= args.max_lcd]
    if args.min_vf is not None:
        sub = sub[sub["void_fraction"] >= args.min_vf]
    if args.max_vf is not None:
        sub = sub[sub["void_fraction"] <= args.max_vf]
    if args.min_density is not None:
        sub = sub[sub["density"] >= args.min_density]
    if args.max_uncertainty is not None:
        sub = sub[sub["uncertainty_std"].isna() | (sub["uncertainty_std"] <= args.max_uncertainty)]
    if args.metals:
        allowed = {m.strip() for m in args.metals.split(",") if m.strip()}
        sub = sub[sub["metals_list"].apply(lambda ms: bool(ms) and set(ms).issubset(allowed))]
    if args.exclude_metals:
        banned = {m.strip() for m in args.exclude_metals.split(",") if m.strip()}
        sub = sub[sub["metals_list"].apply(lambda ms: not bool(set(ms) & banned))]
    if args.require_fg and args.require_fg in sub.columns:
        sub = sub[sub[args.require_fg] > 0]

    if len(sub) == 0:
        return sub

    # Normalized multi-objective desirability score
    def norm01(s):
        s = s.astype(float)
        rng = s.max() - s.min()
        return (s - s.min()) / rng if rng > 1e-9 else pd.Series(1.0, index=s.index)

    co2_n = norm01(sub["co2_uptake_2p5bar"].fillna(0))
    gsa_n = norm01(sub["surface_area_m2g"].fillna(0))
    sub["desirability"] = (args.w_co2 * co2_n + args.w_gsa * gsa_n).round(4)
    return sub.sort_values("desirability", ascending=False).head(args.top_k)

def main():
    p = argparse.ArgumentParser(description="DENOTION v2.0 Inverse MOF Recommender")
    p.add_argument("--min-co2", type=float, default=None)
    p.add_argument("--min-gsa", type=float, default=None)
    p.add_argument("--max-gsa", type=float, default=None)
    p.add_argument("--min-pld", type=float, default=None)
    p.add_argument("--max-pld", type=float, default=None)
    p.add_argument("--min-lcd", type=float, default=None)
    p.add_argument("--max-lcd", type=float, default=None)
    p.add_argument("--min-vf", type=float, default=None)
    p.add_argument("--max-vf", type=float, default=None)
    p.add_argument("--min-density", type=float, default=None)
    p.add_argument("--metals", type=str, default=None, help="Allowed metals CSV, e.g. Zn,Cu,Fe,Al")
    p.add_argument("--exclude-metals", type=str, default="Cd,Pb,U")
    p.add_argument("--require-fg", type=str, default=None, help="e.g. fg_halogen, fg_carbonyl, fg_amine")
    p.add_argument("--max-uncertainty", type=float, default=None)
    p.add_argument("--w-co2", type=float, default=0.6)
    p.add_argument("--w-gsa", type=float, default=0.4)
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--json-out", type=str, default=None)
    args = p.parse_args()

    df = load_catalog()
    hits = search_candidates(args, df)
    print(f"\n=== DENOTION v2.0 Inverse Design Engine | Catalog: {len(df):,} MOFs | Returned: {len(hits)} ===")
    results = []
    for rank, (_, r) in enumerate(hits.iterrows(), 1):
        synth = recommend_synthesis(r["metals_list"], r)
        rec = {
            "rank": rank,
            "mof_id": r["mof_id"],
            "formula": r["formula"],
            "metals": r["metals_str"],
            "co2_uptake_2p5bar": round(float(r["co2_uptake_2p5bar"]), 2) if pd.notna(r["co2_uptake_2p5bar"]) else None,
            "surface_area_m2g": round(float(r["surface_area_m2g"]), 1) if pd.notna(r["surface_area_m2g"]) else None,
            "pld_A": round(float(r["pld"]), 2),
            "lcd_A": round(float(r["lcd"]), 2),
            "void_fraction": round(float(r["void_fraction"]), 3),
            "density_gcm3": round(float(r["density"]), 3),
            "desirability": float(r["desirability"]),
            "uncertainty_std": round(float(r["uncertainty_std"]), 2) if pd.notna(r["uncertainty_std"]) else None,
            "synthesis_template": synth,
        }
        results.append(rec)
        print(f"\n[{rank}] {rec['mof_id']} | Metals: {rec['metals']} | Score: {rec['desirability']:.3f}")
        print(f"    CO2@2.5bar: {rec['co2_uptake_2p5bar']} | GSA: {rec['surface_area_m2g']} m2/g | PLD/LCD: {rec['pld_A']}/{rec['lcd_A']} A | VF: {rec['void_fraction']} | Density: {rec['density_gcm3']} g/cm3")
        print(f"    Route: {synth['route']}")
        print(f"    Conditions: {synth['conditions']}")
        print(f"    Activation: {synth['activation']}")
        for n in synth["chemistry_notes"]:
            print(f"    Note: {n}")

    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nSaved JSON -> {args.json_out}")

if __name__ == "__main__":
    main()
