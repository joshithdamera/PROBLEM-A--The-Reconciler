#!/usr/bin/env python3
"""Train/evaluate the bounded hybrid scorer with grouped CV and hard negatives."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from evaluation_guard import assert_dev_key
from matcher.candidates import CharTfidfIndex
from matcher.features import FEATURE_NAMES, make_feature_matrix
from matcher.hybrid import hybrid_candidates
from matcher.model import LogisticPairModel
from matcher.normalize import normalize_name


FIELDS = ["record_id", "name", "jurisdiction", "city", "address_line", "incorporated", "registry_ref"]


def read_register(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        return [{field: (row.get(field) or "").strip() for field in FIELDS} for row in csv.DictReader(handle)]


def read_key(path: Path) -> tuple[set[str], set[tuple[str, str]]]:
    assert_dev_key(path, purpose="training")
    sample, pairs = set(), set()
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            sample.add(row["a_record_id"])
            if row["b_record_id"]:
                pairs.add((row["a_record_id"], row["b_record_id"]))
    return sample, pairs


def metrics(predicted: set[tuple[str, str]], truth: set[tuple[str, str]]) -> dict[str, float | int]:
    tp, fp, fn = len(predicted & truth), len(predicted - truth), len(truth - predicted)
    precision = tp / len(predicted) if predicted else 0.0
    recall = tp / len(truth) if truth else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"predicted": len(predicted), "tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1}


def hard_negative_rows(
    candidates: list[tuple[int, int, float]],
    a_ids: list[str],
    b_ids: list[str],
    truth: set[tuple[str, str]],
    selected_a: set[str],
    limit: int,
) -> set[int]:
    by_a: dict[int, list[tuple[float, int]]] = defaultdict(list)
    for row, (a_i, b_i, cosine) in enumerate(candidates):
        if a_ids[a_i] in selected_a and (a_ids[a_i], b_ids[b_i]) not in truth:
            by_a[a_i].append((cosine, row))
    result: set[int] = set()
    for values in by_a.values():
        values.sort(reverse=True)
        result.update(row for _, row in values[:limit])
    return result


def train_one(features: np.ndarray, labels: np.ndarray, rows: list[int]) -> LogisticPairModel:
    x, y = features[rows], labels[rows]
    positives = max(1, int(y.sum()))
    negatives = max(1, len(y) - positives)
    weights = np.where(y > 0, 0.5 / positives, 0.5 / negatives)
    return LogisticPairModel.fit(x, y, sample_weight=weights, l2=1.0, steps=160, learning_rate=0.18)


def run(args: argparse.Namespace) -> None:
    started = time.perf_counter()
    a_rows, b_rows = read_register(args.a_csv), read_register(args.b_csv)
    sample_ids, truth = read_key(args.key_csv)
    a_indices = [i for i, row in enumerate(a_rows) if row["record_id"] in sample_ids]
    sampled_a = [a_rows[i] for i in a_indices]
    a_ids = [row["record_id"] for row in sampled_a]
    b_ids = [row["record_id"] for row in b_rows]
    index = CharTfidfIndex(min_n=5, max_n=5, max_df_ratio=0.02)
    index.fit([normalize_name(row["name"]) for row in b_rows])
    candidates, candidate_profile = hybrid_candidates(sampled_a, b_rows, index, top_k=args.top_k, max_query_terms=args.max_query_terms)
    triples = [(a_indices[a_i], b_i, cosine) for a_i, b_i, cosine in ((c.a_index, c.b_index, c.cosine) for c in candidates)]
    # Convert candidate row indices back to the sampled-A index for features.
    feature_candidates = [(a_i, b_i, cosine) for a_i, b_i, cosine in [(c.a_index, c.b_index, c.cosine) for c in candidates]]
    feature_started = time.perf_counter()
    features = make_feature_matrix(sampled_a, b_rows, feature_candidates)
    feature_seconds = time.perf_counter() - feature_started
    candidate_pairs = {(a_ids[a_i], b_ids[b_i]) for a_i, b_i, _ in feature_candidates}
    reached_truth = len(candidate_pairs & truth)
    labels = np.asarray([1.0 if (a_ids[a_i], b_ids[b_i]) in truth else 0.0 for a_i, b_i, _ in feature_candidates])
    folds = {a_id: i % args.folds for i, a_id in enumerate(sorted(sample_ids))}
    row_folds = np.asarray([folds[a_ids[a_i]] for a_i, _, _ in feature_candidates])
    oof_prob = np.full(len(labels), np.nan, dtype=np.float64)
    fold_stats = []
    for fold in range(args.folds):
        train_ids = {a_id for a_id in sample_ids if folds[a_id] != fold}
        valid_ids = {a_id for a_id in sample_ids if folds[a_id] == fold}
        hard = hard_negative_rows(feature_candidates, a_ids, b_ids, truth, train_ids, args.hard_negatives)
        positive_rows = {i for i, label in enumerate(labels) if label > 0 and a_ids[feature_candidates[i][0]] in train_ids}
        train_rows = sorted(positive_rows | hard)
        valid_rows = np.flatnonzero(np.isin(row_folds, [fold])).tolist()
        model = train_one(features, labels, train_rows)
        oof_prob[valid_rows] = model.predict_proba(features[valid_rows])
        fold_stats.append({"fold": fold, "train_rows": len(train_rows), "train_positives": len(positive_rows), "valid_rows": len(valid_rows)})
    valid_rows = np.flatnonzero(~np.isnan(oof_prob))
    # Use a fixed probability cutoff. The model is class-balanced in training;
    # no threshold is selected from the validation labels.
    predicted = {
        (a_ids[feature_candidates[i][0]], b_ids[feature_candidates[i][1]])
        for i in valid_rows
        if oof_prob[i] >= args.threshold
    }
    result = metrics(predicted, truth)
    threshold_grid = []
    for cutoff in np.arange(0.90, 0.991, 0.005):
        grid_predicted = {
            (a_ids[feature_candidates[i][0]], b_ids[feature_candidates[i][1]])
            for i in valid_rows
            if oof_prob[i] >= cutoff
        }
        grid_metrics = metrics(grid_predicted, truth)
        threshold_grid.append({"threshold": float(cutoff), **grid_metrics})
    all_ids = set(sample_ids)
    hard_all = hard_negative_rows(feature_candidates, a_ids, b_ids, truth, all_ids, args.hard_negatives)
    positive_all = {i for i, label in enumerate(labels) if label > 0}
    final_model = train_one(features, labels, sorted(positive_all | hard_all))
    args.model_out.write_text(json.dumps({"feature_names": FEATURE_NAMES, "threshold": args.threshold, "model": final_model.to_json()}, indent=2) + "\n", encoding="utf-8")
    report = {
        "top_k": args.top_k,
        "hard_negatives_per_a": args.hard_negatives,
        "folds": args.folds,
        "candidate_count": len(candidates),
        "candidate_generation_recall": reached_truth / len(truth),
        "true_pairs_not_candidates": len(truth - candidate_pairs),
        "feature_seconds": feature_seconds,
        "candidate_profile": candidate_profile,
        "oof_metrics": result,
        "threshold_grid": threshold_grid,
        "folds_detail": fold_stats,
        "total_seconds": time.perf_counter() - started,
    }
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("a_csv", type=Path)
    parser.add_argument("b_csv", type=Path)
    parser.add_argument("key_csv", type=Path)
    parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument("--hard-negatives", type=int, default=10)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--max-query-terms", type=int, default=12)
    parser.add_argument("--model-out", type=Path, default=Path("hybrid_model.json"))
    parser.add_argument("--report", type=Path, default=Path("hybrid_cv_report.json"))
    args = parser.parse_args()
    try:
        run(args)
    except (OSError, PermissionError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
