#!/usr/bin/env python3
"""Create the fixed DEV/LOCKED-HOLDOUT split used by evaluation."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path


SEED = 20261206
HOLDOUT_ROWS = 700


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("a_csv", type=Path)
    parser.add_argument("key_csv", type=Path)
    parser.add_argument("--out-dir", type=Path, default=Path("."))
    args = parser.parse_args()

    a_rows = read_rows(args.a_csv)
    key_rows = read_rows(args.key_csv)
    key_by_a: dict[str, set[str]] = defaultdict(set)
    for row in key_rows:
        key_by_a[row["a_record_id"].strip()].add(row.get("b_record_id", "").strip())
    a_by_id = {row["record_id"].strip(): row for row in a_rows}
    sample_ids = sorted(key_by_a)
    missing = sorted(set(sample_ids) - set(a_by_id))
    if missing:
        raise ValueError(f"sample key contains A IDs absent from register A: {missing[:3]}")
    if HOLDOUT_ROWS >= len(sample_ids):
        raise ValueError("holdout must be smaller than the sample")

    strata: dict[tuple[str, str], list[str]] = defaultdict(list)
    for a_id in sample_ids:
        row = a_by_id[a_id]
        jurisdiction = (row.get("jurisdiction") or "").strip().upper() or "(missing)"
        matched = "matched" if any(key_by_a[a_id]) else "unmatched"
        strata[(jurisdiction, matched)].append(a_id)

    # Largest-remainder allocation gives exactly HOLDOUT_ROWS while preserving
    # every jurisdiction x matched-status proportion as closely as possible.
    total = len(sample_ids)
    allocation: dict[tuple[str, str], int] = {}
    fractional: list[tuple[float, tuple[str, str]]] = []
    for stratum, ids in sorted(strata.items()):
        exact = HOLDOUT_ROWS * len(ids) / total
        allocation[stratum] = int(exact)
        fractional.append((exact - allocation[stratum], stratum))
    remainder = HOLDOUT_ROWS - sum(allocation.values())
    for _, stratum in sorted(fractional, key=lambda item: (-item[0], item[1]))[:remainder]:
        allocation[stratum] += 1

    rng = random.Random(SEED)
    holdout: set[str] = set()
    for stratum, ids in sorted(strata.items()):
        shuffled = sorted(ids)
        rng.shuffle(shuffled)
        holdout.update(shuffled[: allocation[stratum]])
    dev = set(sample_ids) - holdout
    if len(holdout) != HOLDOUT_ROWS or len(dev) != total - HOLDOUT_ROWS:
        raise AssertionError("split allocation did not produce the requested sizes")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    split_path = args.out_dir / "evaluation_split.csv"
    with split_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["a_record_id", "split", "jurisdiction", "match_status"])
        for a_id in sample_ids:
            row = a_by_id[a_id]
            jurisdiction = (row.get("jurisdiction") or "").strip().upper() or "(missing)"
            status = "matched" if any(key_by_a[a_id]) else "unmatched"
            writer.writerow([a_id, "holdout" if a_id in holdout else "dev", jurisdiction, status])

    holdout_path = args.out_dir / "locked_holdout_ids.txt"
    if holdout_path.exists():
        holdout_path.chmod(0o644)
    holdout_path.write_text("\n".join(sorted(holdout)) + "\n", encoding="utf-8")
    holdout_path.chmod(0o444)

    dev_key_path = args.out_dir / "dev_key.csv"
    with dev_key_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["a_record_id", "b_record_id"])
        for row in key_rows:
            if row["a_record_id"].strip() in dev:
                writer.writerow([row["a_record_id"].strip(), row.get("b_record_id", "").strip()])

    digest = hashlib.sha256(holdout_path.read_bytes()).hexdigest()
    metadata = {
        "seed": SEED,
        "sample_a_rows": total,
        "dev_a_rows": len(dev),
        "locked_holdout_a_rows": len(holdout),
        "target_holdout_a_rows": HOLDOUT_ROWS,
        "holdout_ids_sha256": digest,
        "strata": {
            f"{jurisdiction}|{status}": {
                "total": len(strata[(jurisdiction, status)]),
                "dev": sum(a_id in dev for a_id in strata[(jurisdiction, status)]),
                "holdout": sum(a_id in holdout for a_id in strata[(jurisdiction, status)]),
            }
            for jurisdiction, status in sorted(strata)
        },
        "files": {
            "split": str(split_path),
            "dev_key": str(dev_key_path),
            "locked_holdout_ids": str(holdout_path),
        },
    }
    (args.out_dir / "evaluation_split.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(metadata, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
