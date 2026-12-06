#!/usr/bin/env python3
"""Evaluate matches only for A IDs present in sample_key.csv."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def read_pairs(path: Path, allow_header: bool = False) -> set[tuple[str, str]]:
    pairs: set[tuple[str, str]] = set()
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        for line_number, row in enumerate(csv.reader(handle), start=1):
            if not row or all(not cell.strip() for cell in row):
                continue
            if allow_header and line_number == 1 and row[:2] == ["a_record_id", "b_record_id"]:
                continue
            if len(row) != 2:
                raise ValueError(f"{path}:{line_number}: expected 2 columns")
            pairs.add((row[0].strip(), row[1].strip()))
    return pairs


def evaluate(matches_path: Path, key_path: Path) -> dict[str, float | int]:
    key_rows = read_pairs(key_path, allow_header=True)
    sample_a_ids = {a_id for a_id, _ in key_rows}
    predicted_all = read_pairs(matches_path, allow_header=False)
    predicted = {(a_id, b_id) for a_id, b_id in predicted_all if a_id in sample_a_ids}
    true_pairs = {(a_id, b_id) for a_id, b_id in key_rows if b_id}
    true_positive = len(predicted & true_pairs)
    false_positive = len(predicted - true_pairs)
    false_negative = len(true_pairs - predicted)
    precision = true_positive / len(predicted) if predicted else 0.0
    recall = true_positive / len(true_pairs) if true_pairs else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "sample_a_rows": len(sample_a_ids),
        "true_pairs": len(true_pairs),
        "predicted_pairs_restricted": len(predicted),
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matches_csv", type=Path)
    parser.add_argument("sample_key_csv", type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.matches_csv, args.sample_key_csv), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
