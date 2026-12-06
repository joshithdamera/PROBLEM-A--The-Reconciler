#!/usr/bin/env python3
"""One-time final evaluation of the frozen matcher on the locked holdout."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


SEED = 20261206
BOOTSTRAP_REPS = 10000


def read_pairs(path: Path) -> set[tuple[str, str]]:
    pairs: set[tuple[str, str]] = set()
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        for row in csv.reader(handle):
            if len(row) >= 2 and row[0] and row[1]:
                pairs.add((row[0].strip(), row[1].strip()))
    return pairs


def read_key(path: Path, holdout: set[str]) -> tuple[set[str], set[tuple[str, str]]]:
    ids: set[str] = set()
    pairs: set[tuple[str, str]] = set()
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            a_id = (row.get("a_record_id") or "").strip()
            b_id = (row.get("b_record_id") or "").strip()
            if a_id in holdout:
                ids.add(a_id)
                if b_id:
                    pairs.add((a_id, b_id))
    return ids, pairs


def metric_values(tp: float, fp: float, fn: float) -> dict[str, float]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def bootstrap(
    a_ids: list[str],
    truth: set[tuple[str, str]],
    predicted: set[tuple[str, str]],
) -> dict[str, object]:
    truth_by_a: Counter[str] = Counter(a_id for a_id, _ in truth)
    predicted_by_a: Counter[str] = Counter(a_id for a_id, _ in predicted)
    tp_by_a: Counter[str] = Counter(a_id for a_id, _ in predicted & truth)
    row_tp = np.asarray([tp_by_a[a_id] for a_id in a_ids], dtype=np.float64)
    row_fp = np.asarray([predicted_by_a[a_id] - tp_by_a[a_id] for a_id in a_ids], dtype=np.float64)
    row_fn = np.asarray([truth_by_a[a_id] - tp_by_a[a_id] for a_id in a_ids], dtype=np.float64)
    point = metric_values(float(row_tp.sum()), float(row_fp.sum()), float(row_fn.sum()))
    rng = np.random.default_rng(SEED)
    indices = rng.integers(0, len(a_ids), size=(BOOTSTRAP_REPS, len(a_ids)))
    tp = row_tp[indices].sum(axis=1)
    fp = row_fp[indices].sum(axis=1)
    fn = row_fn[indices].sum(axis=1)
    precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) != 0)
    recall = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) != 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros_like(tp), where=(precision + recall) != 0)
    return {
        "a_rows": len(a_ids),
        "predicted_pairs": len(predicted),
        "true_pairs": len(truth),
        **{
            name: {"value": point[name], "ci95": [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]}
            for name, values in (("precision", precision), ("recall", recall), ("f1", f1))
        },
    }


def verify_freeze(root: Path, manifest_path: Path) -> None:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for relative, expected in manifest["sha256"].items():
        actual = hashlib.sha256((root / relative).read_bytes()).hexdigest()
        if actual != expected:
            raise RuntimeError(f"frozen file changed before holdout evaluation: {relative}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("sample_key", type=Path)
    parser.add_argument("holdout_ids", type=Path)
    parser.add_argument("dev_report", type=Path)
    parser.add_argument("--report", type=Path, default=Path("holdout_evaluation_report.json"))
    parser.add_argument("--markdown", type=Path, default=Path("HOLDOUT_REPORT.md"))
    parser.add_argument("--freeze", type=Path, default=Path("FINAL_FREEZE.json"))
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    verify_freeze(root, args.freeze)
    holdout = {line.strip() for line in args.holdout_ids.read_text(encoding="utf-8").splitlines() if line.strip()}
    if len(holdout) != 700:
        raise ValueError(f"expected 700 locked holdout IDs, got {len(holdout)}")
    holdout_ids, truth = read_key(args.sample_key, holdout)
    if holdout_ids != holdout:
        raise ValueError("sample key does not contain exactly the locked holdout A IDs")
    predictions = {pair for pair in read_pairs(args.predictions) if pair[0] in holdout}
    ordered_ids = sorted(holdout)
    metrics = bootstrap(ordered_ids, truth, predictions)
    dev_report = json.loads(args.dev_report.read_text(encoding="utf-8"))
    dev = dev_report["conditions"]["learned_variants"]["metrics"]
    report = {
        "evaluation": "one-time locked holdout",
        "holdout_a_rows": len(holdout),
        "holdout_true_pairs": len(truth),
        "holdout_predictions": len(predictions),
        "bootstrap_replicates": BOOTSTRAP_REPS,
        "bootstrap_resampling_unit": "A record_id, preserving all pairs for sampled A",
        "holdout_metrics": metrics,
        "dev_cv_metrics": dev,
        "gap_f1_points_holdout_minus_dev": (metrics["f1"]["value"] - dev["f1"]["value"]) * 100.0,
        "frozen_threshold": 0.97,
        "retuned_on_holdout": False,
    }
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    lines = [
        "# Final locked-holdout evaluation", "",
        "The frozen matcher was run once. No threshold, route, normalization, feature, or model change was made after the freeze.", "",
        "| Split | A rows | True pairs | Predictions | Precision | Recall | F1 |", "|---|---:|---:|---:|---:|---:|---:|",
        f"| DEV grouped CV | {dev_report['protocol']['dev_a_rows']:,} | {dev_report['protocol']['true_pairs']:,} | — | {dev['precision']['value']:.4f} [{dev['precision']['ci95'][0]:.4f}, {dev['precision']['ci95'][1]:.4f}] | {dev['recall']['value']:.4f} [{dev['recall']['ci95'][0]:.4f}, {dev['recall']['ci95'][1]:.4f}] | {dev['f1']['value']:.4f} [{dev['f1']['ci95'][0]:.4f}, {dev['f1']['ci95'][1]:.4f}] |",
        f"| Locked holdout | {len(holdout):,} | {len(truth):,} | {len(predictions):,} | {metrics['precision']['value']:.4f} [{metrics['precision']['ci95'][0]:.4f}, {metrics['precision']['ci95'][1]:.4f}] | {metrics['recall']['value']:.4f} [{metrics['recall']['ci95'][0]:.4f}, {metrics['recall']['ci95'][1]:.4f}] | {metrics['f1']['value']:.4f} [{metrics['f1']['ci95'][0]:.4f}, {metrics['f1']['ci95'][1]:.4f}] |",
        "",
        f"Holdout F1 minus DEV F1: {report['gap_f1_points_holdout_minus_dev']:+.2f} percentage points.",
        "The holdout was not used for tuning or model selection.",
    ]
    args.markdown.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
