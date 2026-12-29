#!/usr/bin/env python3
"""
One-command benchmark evaluator for Project DENOTION.
Verifies SHA-256 checksums of frozen splits & scores a prediction file
against canonical_dedup_co2.parquet (or canonical_dedup.parquet for GSA).

Usage:
  python evaluate_denotion.py --verify-only
  python evaluate_denotion.py --preds results/xgb_co2_preds.parquet --pred-col xgb_pred --target co2_uptake_2p5bar --split split_ood_topology
"""
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

DB_DIR = Path.home() / "mofdb_cleaned/database"
SPLIT_DIR = DB_DIR / "ood_splits"
CHECKSUM_FILE = Path(__file__).resolve().parent / "splits_checksums.sha256"

TRACKED_FILES = [
    DB_DIR / "canonical_dedup.parquet",
    DB_DIR / "canonical_dedup_co2.parquet",
    SPLIT_DIR / "split_group_mofid.parquet",
    SPLIT_DIR / "split_ood_topology.parquet",
    SPLIT_DIR / "split_ood_metal.parquet",
    SPLIT_DIR / "split_ood_source.parquet",
]

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def write_checksums():
    lines = []
    for p in TRACKED_FILES:
        if p.exists():
            lines.append(f"{sha256_file(p)}  {p.name}")
    CHECKSUM_FILE.write_text("\n".join(lines) + "\n")
    print(f"Wrote {len(lines)} SHA-256 checksums to {CHECKSUM_FILE}")

def verify_checksums():
    if not CHECKSUM_FILE.exists():
        print("No checksum file found. Run with --write-checksums first.")
        return False
    expected = {}
    for line in CHECKSUM_FILE.read_text().splitlines():
        if line.strip():
            digest, name = line.split(None, 1)
            expected[name.strip()] = digest.strip()
    ok = True
    for p in TRACKED_FILES:
        if p.name not in expected:
            print(f"[MISSING IN MANIFEST] {p.name}")
            ok = False
        elif not p.exists():
            print(f"[FILE NOT FOUND] {p}")
            ok = False
        else:
            actual = sha256_file(p)
            status = "OK" if actual == expected[p.name] else "MISMATCH"
            if status != "OK":
                ok = False
            print(f"[{status:8s}] {p.name} ({actual[:12]}...)")
    return ok

def evaluate(preds_path: Path, pred_col: str, target: str, split_name: str, regime_filter: str = None):
    gt_file = DB_DIR / ("canonical_dedup_co2.parquet" if target == "co2_uptake_2p5bar" else "canonical_dedup.parquet")
    gt = pd.read_parquet(gt_file)[["mof_id", target]].dropna()
    sp = pd.read_parquet(SPLIT_DIR / f"{split_name}.parquet")
    scol = [c for c in sp.columns if c != "mof_id"][-1]
    test_ids = set(sp.loc[sp[scol] == "test", "mof_id"])

    preds = pd.read_parquet(preds_path) if preds_path.suffix == ".parquet" else pd.read_csv(preds_path)
    if regime_filter and "regime" in preds.columns:
        preds = preds[preds["regime"] == regime_filter]

    df = gt[gt["mof_id"].isin(test_ids)].merge(preds[["mof_id", pred_col]], on="mof_id", how="inner")
    y_true = df[target].to_numpy()
    y_pred = df[pred_col].to_numpy()
    out = {
        "split": split_name,
        "target": target,
        "pred_col": pred_col,
        "n_scored": int(len(df)),
        "R2": round(float(r2_score(y_true, y_pred)), 4),
        "RMSE": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 4),
        "MAE": round(float(mean_absolute_error(y_true, y_pred)), 4),
    }
    print(json.dumps(out, indent=2))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-checksums", action="store_true")
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--preds", type=Path)
    ap.add_argument("--pred-col", type=str, default="y_pred")
    ap.add_argument("--target", type=str, default="co2_uptake_2p5bar")
    ap.add_argument("--split", type=str, default="split_ood_topology")
    ap.add_argument("--regime", type=str, default=None)
    args = ap.parse_args()

    if args.write_checksums:
        write_checksums()
        return
    if args.verify_only:
        sys.exit(0 if verify_checksums() else 1)
    if not verify_checksums():
        sys.exit(1)
    evaluate(args.preds, args.pred_col, args.target, args.split, args.regime)

if __name__ == "__main__":
    main()
