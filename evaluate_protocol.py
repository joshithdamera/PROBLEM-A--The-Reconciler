#!/usr/bin/env python3
"""Evaluate the current matcher with DEV-only repeated grouped CV.

This script intentionally accepts only dev_key.csv. It never reads the locked
holdout IDs or the full sample key. Candidate generation and feature creation
are the production routes; only the learned scorer is refit inside each fold.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import time
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np

from evaluation_guard import assert_dev_key
from matcher.candidates import CharTfidfIndex
from matcher.features import make_feature_matrix
from matcher.hybrid import hybrid_candidates
from matcher.model import LogisticPairModel
from matcher.normalize import normalize_name
from run import read_register


SEED = 20261206
BOOTSTRAP_REPS = 1000
THRESHOLDS = tuple(round(value, 3) for value in np.arange(0.94, 0.991, 0.005))
YEAR_RE = re.compile(r"(?:18|19|20)\d{2}")


def read_dev_key(path: Path) -> tuple[set[str], set[tuple[str, str]]]:
    assert_dev_key(path, purpose="protocol evaluation")
    sample_ids: set[str] = set()
    pairs: set[tuple[str, str]] = set()
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            a_id = (row.get("a_record_id") or "").strip()
            b_id = (row.get("b_record_id") or "").strip()
            if a_id:
                sample_ids.add(a_id)
            if a_id and b_id:
                pairs.add((a_id, b_id))
    return sample_ids, pairs


def year(value: str) -> str:
    match = YEAR_RE.search(value or "")
    return match.group(0) if match else ""


def noise_type(a_name: str, b_name: str) -> str:
    """Assign a broad, reproducible descriptive category to a true pair."""
    a_norm, b_norm = normalize_name(a_name), normalize_name(b_name)
    if a_norm == b_norm:
        if a_name == b_name:
            return "exact_raw"
        return "case_punctuation_accent"
    a_tokens, b_tokens = a_norm.split(), b_norm.split()
    if sorted(a_tokens) == sorted(b_tokens):
        return "word_order"
    a_set, b_set = set(a_tokens), set(b_tokens)
    if a_set and b_set and (a_set <= b_set or b_set <= a_set):
        return "added_dropped_words"
    ratio = SequenceMatcher(None, a_norm.replace(" ", ""), b_norm.replace(" ", "")).ratio()
    if ratio >= 0.84:
        return "abbreviation_or_typo"
    if a_norm and b_norm:
        return "transliteration_or_other"
    return "missing_name"


def primary_noise_by_a(
    a_rows: list[dict[str, str]],
    b_by_id: dict[str, dict[str, str]],
    truth: set[tuple[str, str]],
) -> dict[str, str]:
    categories: dict[str, list[str]] = defaultdict(list)
    a_by_id = {row["record_id"]: row for row in a_rows}
    for a_id, b_id in sorted(truth):
        if a_id in a_by_id and b_id in b_by_id:
            categories[a_id].append(noise_type(a_by_id[a_id]["name"], b_by_id[b_id]["name"]))
    result = {}
    for a_id, values in categories.items():
        counts = Counter(values)
        result[a_id] = sorted(counts, key=lambda value: (-counts[value], value))[0]
    return result


def assign_folds(
    a_rows: list[dict[str, str]],
    sample_ids: set[str],
    truth: set[tuple[str, str]],
    repeat: int,
    folds: int,
) -> dict[str, int]:
    a_by_id = {row["record_id"]: row for row in a_rows}
    matched = {a_id for a_id, _ in truth}
    strata: dict[tuple[str, bool], list[str]] = defaultdict(list)
    for a_id in sorted(sample_ids):
        row = a_by_id[a_id]
        jurisdiction = (row.get("jurisdiction") or "").strip().upper() or "(missing)"
        strata[(jurisdiction, a_id in matched)].append(a_id)
    rng = random.Random(SEED + 1009 * repeat)
    result: dict[str, int] = {}
    for stratum, ids in sorted(strata.items()):
        shuffled = sorted(ids)
        rng.shuffle(shuffled)
        for index, a_id in enumerate(shuffled):
            result[a_id] = index % folds
    return result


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
    selected: set[int] = set()
    for values in by_a.values():
        values.sort(reverse=True)
        selected.update(row for _, row in values[:limit])
    return selected


def train_model(features: np.ndarray, labels: np.ndarray, rows: list[int]) -> LogisticPairModel:
    x, y = features[rows], labels[rows]
    positives = max(1, int(y.sum()))
    negatives = max(1, len(y) - positives)
    weights = np.where(y > 0, 0.5 / positives, 0.5 / negatives)
    return LogisticPairModel.fit(x, y, sample_weight=weights, l2=1.0, steps=160, learning_rate=0.18)


def metric_values(tp: float, fp: float, fn: float) -> dict[str, float]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def bootstrap_metrics(
    row_tp: np.ndarray,
    row_fp: np.ndarray,
    row_fn: np.ndarray,
    seed: int,
    reps: int = BOOTSTRAP_REPS,
) -> dict[str, object]:
    point = metric_values(float(row_tp.sum()), float(row_fp.sum()), float(row_fn.sum()))
    if len(row_tp) == 0:
        return {name: {"value": value, "ci95": [value, value]} for name, value in point.items()}
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(row_tp), size=(reps, len(row_tp)))
    tp = row_tp[indices].sum(axis=1)
    fp = row_fp[indices].sum(axis=1)
    fn = row_fn[indices].sum(axis=1)
    precision = np.divide(tp, tp + fp, out=np.zeros_like(tp, dtype=float), where=(tp + fp) != 0)
    recall = np.divide(tp, tp + fn, out=np.zeros_like(tp, dtype=float), where=(tp + fn) != 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros_like(tp, dtype=float), where=(precision + recall) != 0)
    samples = {"precision": precision, "recall": recall, "f1": f1}
    return {
        name: {"value": point[name], "ci95": [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]}
        for name, values in samples.items()
    }


def bundle_for_ids(
    ids: list[str],
    id_to_row: dict[str, int],
    row_tp: np.ndarray,
    row_fp: np.ndarray,
    row_fn: np.ndarray,
    seed: int,
) -> dict[str, object]:
    indices = np.asarray([id_to_row[a_id] for a_id in ids], dtype=np.int64)
    return {"a_rows": len(ids), **bootstrap_metrics(row_tp[indices], row_fp[indices], row_fn[indices], seed)}


def candidate_recall_bundle(
    ids: list[str],
    id_to_row: dict[str, int],
    reached: np.ndarray,
    truth_counts: np.ndarray,
    seed: int,
) -> dict[str, object]:
    indices = np.asarray([id_to_row[a_id] for a_id in ids], dtype=np.int64)
    reached = reached[indices]
    truth_counts = truth_counts[indices]
    value = float(reached.sum() / truth_counts.sum()) if truth_counts.sum() else 0.0
    rng = np.random.default_rng(seed)
    samples = rng.integers(0, len(indices), size=(BOOTSTRAP_REPS, len(indices)))
    numerator = reached[samples].sum(axis=1)
    denominator = truth_counts[samples].sum(axis=1)
    values = np.divide(numerator, denominator, out=np.zeros_like(numerator, dtype=float), where=denominator != 0)
    return {"value": value, "ci95": [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]}


def run(args: argparse.Namespace) -> dict[str, object]:
    started = time.perf_counter()
    sample_ids, truth = read_dev_key(args.dev_key)
    a_rows = read_register(args.a_csv)
    b_rows = read_register(args.b_csv)
    a_by_id = {row["record_id"]: row for row in a_rows}
    b_by_id = {row["record_id"]: row for row in b_rows}
    missing_a = sample_ids - set(a_by_id)
    if missing_a:
        raise ValueError(f"DEV key contains A IDs absent from register A: {sorted(missing_a)[:3]}")
    dev_a = [a_by_id[a_id] for a_id in sorted(sample_ids)]
    a_ids = [row["record_id"] for row in dev_a]
    b_ids = [row["record_id"] for row in b_rows]

    index = CharTfidfIndex(min_n=5, max_n=5, max_df_ratio=0.02)
    index.fit([normalize_name(row["name"]) for row in b_rows])
    candidates, candidate_profile = hybrid_candidates(dev_a, b_rows, index, top_k=20, max_query_terms=8)
    feature_candidates = [(item.a_index, item.b_index, item.cosine) for item in candidates]
    features = make_feature_matrix(dev_a, b_rows, feature_candidates)
    candidate_pairs = {(a_ids[a_i], b_ids[b_i]) for a_i, b_i, _ in feature_candidates}
    reached_truth = truth & candidate_pairs
    labels = np.asarray([1.0 if (a_ids[a_i], b_ids[b_i]) in truth else 0.0 for a_i, b_i, _ in feature_candidates])
    row_a_ids = np.asarray([a_ids[a_i] for a_i, _, _ in feature_candidates])
    id_to_row = {a_id: index for index, a_id in enumerate(a_ids)}
    candidate_a_rows = np.asarray([id_to_row[a_id] for a_id in row_a_ids], dtype=np.int64)
    truth_counts = np.zeros(len(a_ids), dtype=np.float64)
    reached_counts = np.zeros(len(a_ids), dtype=np.float64)
    for a_id, _ in truth:
        truth_counts[id_to_row[a_id]] += 1
    for a_id, _ in reached_truth:
        reached_counts[id_to_row[a_id]] += 1

    repeated_probabilities = []
    repeat_metrics = {threshold: [] for threshold in THRESHOLDS}
    fold_details = []
    for repeat in range(3):
        fold_map = assign_folds(dev_a, sample_ids, truth, repeat, 5)
        repeat_probabilities = np.full(len(labels), np.nan, dtype=np.float64)
        for fold in range(5):
            train_ids = {a_id for a_id in sample_ids if fold_map[a_id] != fold}
            valid_ids = {a_id for a_id in sample_ids if fold_map[a_id] == fold}
            hard = hard_negative_rows(feature_candidates, a_ids, b_ids, truth, train_ids, 10)
            positive = {
                row
                for row, label in enumerate(labels)
                if label > 0 and row_a_ids[row] in train_ids
            }
            train_rows = sorted(positive | hard)
            valid_rows = np.asarray([row for row, a_id in enumerate(row_a_ids) if a_id in valid_ids], dtype=np.int64)
            model = train_model(features, labels, train_rows)
            repeat_probabilities[valid_rows] = model.predict_proba(features[valid_rows])
            fold_details.append({"repeat": repeat, "fold": fold, "train_rows": len(train_rows), "valid_rows": len(valid_rows)})
        repeated_probabilities.append(repeat_probabilities)
        for threshold in THRESHOLDS:
            selected = repeat_probabilities >= threshold
            tp = np.bincount(candidate_a_rows[selected], weights=labels[selected], minlength=len(a_ids))
            predicted_count = np.bincount(candidate_a_rows[selected], minlength=len(a_ids)).astype(np.float64)
            fp = predicted_count - tp
            fn = truth_counts - tp
            values = metric_values(float(tp.sum()), float(fp.sum()), float(fn.sum()))
            repeat_metrics[threshold].append(values)

    probabilities = np.nanmean(np.vstack(repeated_probabilities), axis=0)
    baseline_threshold = args.threshold

    def counts_for_threshold(threshold: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        selected = probabilities >= threshold
        tp = np.bincount(candidate_a_rows[selected], weights=labels[selected], minlength=len(a_ids))
        predicted_count = np.bincount(candidate_a_rows[selected], minlength=len(a_ids)).astype(np.float64)
        return tp, predicted_count - tp, truth_counts - tp

    row_tp, row_fp, row_fn = counts_for_threshold(baseline_threshold)

    ordered_ids = sorted(sample_ids)
    by_jurisdiction: dict[str, object] = {}
    for jurisdiction in sorted({(a_by_id[a_id].get("jurisdiction") or "").strip().upper() or "(missing)" for a_id in sample_ids}):
        ids = [a_id for a_id in ordered_ids if ((a_by_id[a_id].get("jurisdiction") or "").strip().upper() or "(missing)") == jurisdiction]
        by_jurisdiction[jurisdiction] = bundle_for_ids(ids, id_to_row, row_tp, row_fp, row_fn, SEED + len(by_jurisdiction))

    primary_noise = primary_noise_by_a(dev_a, b_by_id, truth)
    by_noise: dict[str, object] = {}
    for category in sorted(set(primary_noise.values())):
        ids = [a_id for a_id in ordered_ids if primary_noise.get(a_id) == category]
        by_noise[category] = bundle_for_ids(ids, id_to_row, row_tp, row_fp, row_fn, SEED + 100 + len(by_noise))

    threshold_report = []
    for threshold in THRESHOLDS:
        values = repeat_metrics[threshold]
        threshold_tp, threshold_fp, threshold_fn = counts_for_threshold(threshold)
        threshold_report.append({
            "threshold": threshold,
            "mean_f1": float(np.mean([item["f1"] for item in values])),
            "repeat_f1": [item["f1"] for item in values],
            "aggregated_metrics": bootstrap_metrics(threshold_tp, threshold_fp, threshold_fn, SEED + 1000 + int(threshold * 1000)),
        })
    selected_threshold = max(threshold_report, key=lambda item: (item["mean_f1"], item["threshold"]))["threshold"]

    report: dict[str, object] = {
        "protocol": {
            "seed": SEED,
            "dev_a_rows": len(sample_ids),
            "grouped_folds": 5,
            "repeats": 3,
            "bootstrap_replicates": BOOTSTRAP_REPS,
            "threshold_frozen_for_baseline": baseline_threshold,
            "threshold_selected_by_dev_cv_for_future_use": selected_threshold,
        },
        "candidate_generation": {
            "recall": candidate_recall_bundle(ordered_ids, id_to_row, reached_counts, truth_counts, SEED),
            "candidate_pairs": len(candidate_pairs),
            "true_pairs": len(truth),
            "true_pairs_reached": len(reached_truth),
            "profile": candidate_profile,
        },
        "baseline_metrics": bundle_for_ids(ordered_ids, id_to_row, row_tp, row_fp, row_fn, SEED + 1),
        "by_jurisdiction": by_jurisdiction,
        "by_name_noise": by_noise,
        "name_noise_pair_counts": dict(Counter(noise_type(a_by_id[a_id]["name"], b_by_id[b_id]["name"]) for a_id, b_id in truth if a_id in a_by_id and b_id in b_by_id)),
        "threshold_cv": threshold_report,
        "folds": fold_details,
        "runtime_seconds": time.perf_counter() - started,
    }
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("a_csv", type=Path)
    parser.add_argument("b_csv", type=Path)
    parser.add_argument("dev_key", type=Path)
    parser.add_argument("--threshold", type=float, default=0.97)
    parser.add_argument("--report", type=Path, default=Path("dev_protocol_report.json"))
    args = parser.parse_args()
    report = run(args)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
