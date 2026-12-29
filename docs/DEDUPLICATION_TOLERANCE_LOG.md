# Structural Deduplication Tolerance Log — Project DENOTION

## Method & Script
- **Script:** `scripts/dedup_mofs.py`
- **Input:** `canonical_benchmark_133124.parquet` (`N = 133,124`)
- **Output:** `canonical_dedup.parquet` (`N = 127,631`)
- **Bucket key:** `mofid_core = mofid.split(";")[0].strip()` hashed via `md5(mofid_core)[:16]` (`chem_hash`)
- **Parallelism:** `ProcessPoolExecutor(max_workers=32)`

## Exact `pymatgen.analysis.structure_matcher.StructureMatcher` Parameters
| Parameter | Value |
| --- | --- |
| `ltol` (fractional length tolerance) | `0.2` |
| `stol` (site tolerance) | `0.3` |
| `angle_tol` (angle tolerance, degrees) | `5` |
| `primitive_cell` | `True` |
| `scale` | `True` |

## Deduplication Summary Counts
| Metric | Count |
| --- | ---: |
| Input canonical structures | 133,124 |
| Unique `mofid_core` (`chem_hash`) buckets | 121,462 |
| Multi-entry buckets (`cluster_size > 1`) | 6,064 |
| Kept canonical structures | 127,631 |
| Removed exact duplicates (or unreadable/missing CIFs) | 5,493 |
| Buckets with >= 2 distinct polymorphs retained | 4,879 |

## Accompanying Artifacts
- Cluster mapping table: `results/duplicate_cluster_map.csv` (`133,124` rows: `mof_id`, `chem_hash`, `cluster_size`, `status`).
- SHA-256 manifest: `splits_checksums.sha256` (verified via `evaluate_denotion.py --verify-only`).
