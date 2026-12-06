#!/usr/bin/env python3
"""Evaluate leakage-safe normalized-name retrieval and features on DEV.

Each repeated grouped-CV fold learns token equivalences from that fold's
training positive pairs only. The locked holdout is rejected by the shared
evaluation guard. The script measures baseline, learned variants,
transliteration, and their combination under the frozen 0.970 scorer cutoff.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from evaluation_guard import assert_dev_key
from evaluate_protocol import (
    BOOTSTRAP_REPS,
    SEED,
    assign_folds,
    bootstrap_metrics,
    hard_negative_rows,
    metric_values,
    read_dev_key,
)
from matcher.candidates import CandidateResult, CharTfidfIndex
from matcher.hybrid import hybrid_candidates
from matcher.model import LogisticPairModel
from matcher.normalize import normalize_name
from matcher.normalize_variants import LearnedRules, learn_rules, variant_rows
from matcher.variant_candidates import exact_variant_candidates, transliteration_candidates
from matcher.variant_features import make_variant_feature_matrix, variant_feature_names
from run import read_register


THRESHOLD = 0.970
FOLDS = 5
REPEATS = 3
CONDITIONS = ("baseline", "learned_variants", "transliteration", "combined")


def train_model(features: np.ndarray, labels: np.ndarray, rows: list[int]) -> LogisticPairModel:
    x, y = features[rows], labels[rows]
    positives = max(1, int(y.sum()))
    negatives = max(1, len(y) - positives)
    weights = np.where(y > 0, 0.5 / positives, 0.5 / negatives)
    return LogisticPairModel.fit(x, y, sample_weight=weights, l2=1.0, steps=160, learning_rate=0.18)


def merge_candidates(
    base: list[CandidateResult],
    exact_pairs: set[tuple[int, int]] | None = None,
    translit: list[CandidateResult] | None = None,
) -> list[tuple[int, int, float, float]]:
    scores: dict[tuple[int, int], list[float]] = {}
    for item in base:
        scores[(item.a_index, item.b_index)] = [float(item.cosine), 0.0]
    for a_index, b_index in exact_pairs or ():
        scores.setdefault((a_index, b_index), [0.0, 0.0])
    for item in translit or ():
        scores.setdefault((item.a_index, item.b_index), [0.0, 0.0])
        scores[(item.a_index, item.b_index)][1] = max(scores[(item.a_index, item.b_index)][1], float(item.cosine))
    return [
        (a_index, b_index, values[0], values[1])
        for (a_index, b_index), values in sorted(scores.items())
    ]


def truth_positive_names(
    truth: set[tuple[str, str]],
    a_by_id: dict[str, dict[str, str]],
    b_by_id: dict[str, dict[str, str]],
) -> list[tuple[str, str]]:
    return [
        (a_by_id[a_id].get("name", ""), b_by_id[b_id].get("name", ""))
        for a_id, b_id in sorted(truth)
        if a_id in a_by_id and b_id in b_by_id
    ]


def pair_labels(
    candidates: list[tuple[int, int, float, float]],
    a_ids: list[str],
    b_ids: list[str],
    truth: set[tuple[str, str]],
) -> np.ndarray:
    return np.asarray(
        [1.0 if (a_ids[a_i], b_ids[b_i]) in truth else 0.0 for a_i, b_i, _, _ in candidates],
        dtype=np.float64,
    )


def aggregate_predictions(
    predictions: dict[tuple[int, int], list[float]],
    a_ids: list[str],
    b_ids: list[str],
    truth: set[tuple[str, str]],
) -> tuple[set[tuple[str, str]], np.ndarray, np.ndarray, np.ndarray]:
    predicted = {
        (a_ids[a_i], b_ids[b_i])
        for (a_i, b_i), values in predictions.items()
        if float(np.mean(values)) >= THRESHOLD
    }
    tp = np.zeros(len(a_ids), dtype=np.float64)
    fp = np.zeros(len(a_ids), dtype=np.float64)
    fn = np.zeros(len(a_ids), dtype=np.float64)
    a_to_index = {a_id: index for index, a_id in enumerate(a_ids)}
    predicted_by_a: Counter[str] = Counter()
    true_positive_by_a: Counter[str] = Counter()
    for a_id, b_id in predicted:
        predicted_by_a[a_id] += 1
        if (a_id, b_id) in truth:
            true_positive_by_a[a_id] += 1
    truth_by_a: Counter[str] = Counter(a_id for a_id, _ in truth)
    for a_id, index in a_to_index.items():
        tp[index] = true_positive_by_a[a_id]
        fp[index] = predicted_by_a[a_id] - true_positive_by_a[a_id]
        fn[index] = truth_by_a[a_id] - true_positive_by_a[a_id]
    return predicted, tp, fp, fn


def build_fold_candidates(
    condition: str,
    a_rows: list[dict[str, str]],
    b_rows: list[dict[str, str]],
    base_candidates: list[CandidateResult],
    generic_a_variants,
    generic_b_variants,
    train_rules: LearnedRules | None,
    static_translit: list[CandidateResult] | None,
) -> tuple[list[tuple[int, int, float, float]], object, object]:
    if condition == "baseline":
        candidates = merge_candidates(base_candidates)
        return candidates, generic_a_variants, generic_b_variants
    if condition == "transliteration":
        exact, _ = exact_variant_candidates(generic_a_variants, generic_b_variants, ("transliterated",))
        candidates = merge_candidates(base_candidates, exact_pairs=exact, translit=static_translit)
        return candidates, generic_a_variants, generic_b_variants
    if train_rules is None:
        raise ValueError("learned conditions require fold rules")
    a_variants = variant_rows(a_rows, train_rules)
    b_variants = variant_rows(b_rows, train_rules)
    exact, _ = exact_variant_candidates(
        a_variants,
        b_variants,
        ("suffix_stripped", "abbreviation_expanded", "acronym"),
    )
    candidates = merge_candidates(
        base_candidates,
        exact_pairs=exact,
        translit=static_translit if condition == "combined" else None,
    )
    return candidates, a_variants, b_variants


def run_condition(
    condition: str,
    a_rows: list[dict[str, str]],
    b_rows: list[dict[str, str]],
    a_ids: list[str],
    b_ids: list[str],
    sample_ids: set[str],
    truth: set[tuple[str, str]],
    a_by_id: dict[str, dict[str, str]],
    b_by_id: dict[str, dict[str, str]],
) -> dict[str, object]:
    started = time.perf_counter()
    base_index = CharTfidfIndex(min_n=5, max_n=5, max_df_ratio=0.02)
    base_index.fit([normalize_name(row.get("name", "")) for row in b_rows])
    base_candidates, base_profile = hybrid_candidates(a_rows, b_rows, base_index, top_k=20, max_query_terms=8)

    generic_rules = learn_rules([])
    generic_a_variants = variant_rows(a_rows, generic_rules)
    generic_b_variants = variant_rows(b_rows, generic_rules)
    static_translit: list[CandidateResult] = []
    static_translit_profile: dict[str, float] = {}
    if condition in ("transliteration", "combined"):
        static_translit, static_translit_profile = transliteration_candidates(
            generic_a_variants, generic_b_variants, top_k=20, max_query_terms=8
        )

    a_by_index = {row["record_id"]: index for index, row in enumerate(a_rows)}
    b_by_id_local = {row["record_id"]: index for index, row in enumerate(b_rows)}
    all_repeat_predictions: list[dict[tuple[int, int], list[float]]] = []
    repeat_recalls: list[float] = []
    fold_details: list[dict[str, object]] = []
    learned_counts: list[int] = []

    for repeat in range(REPEATS):
        fold_map = assign_folds(a_rows, sample_ids, truth, repeat, FOLDS)
        repeat_predictions: dict[tuple[int, int], list[float]] = defaultdict(list)
        repeat_candidate_truth: set[tuple[str, str]] = set()
        for fold in range(FOLDS):
            train_ids = {a_id for a_id in sample_ids if fold_map[a_id] != fold}
            valid_ids = {a_id for a_id in sample_ids if fold_map[a_id] == fold}
            train_positive_names = truth_positive_names(truth, a_by_id, b_by_id)
            if condition in ("learned_variants", "combined"):
                train_positive_names = truth_positive_names(
                    {(a_id, b_id) for a_id, b_id in truth if a_id in train_ids},
                    a_by_id,
                    b_by_id,
                )
                rules = learn_rules(train_positive_names)
                learned_counts.append(len(rules.learned_pairs))
            else:
                rules = None
            candidates, a_variants, b_variants = build_fold_candidates(
                condition,
                a_rows,
                b_rows,
                base_candidates,
                generic_a_variants,
                generic_b_variants,
                rules,
                static_translit,
            )
            candidate_a_ids = {a_ids[a_i] for a_i, _, _, _ in candidates}
            repeat_candidate_truth.update(
                (a_ids[a_i], b_ids[b_i])
                for a_i, b_i, _, _ in candidates
                if (a_ids[a_i], b_ids[b_i]) in truth
            )
            include_views: tuple[str, ...]
            if condition == "learned_variants":
                include_views = (
                    "suffix_exact", "abbreviation_exact", "acronym_exact",
                    "suffix_token_jaccard", "abbreviation_token_jaccard",
                )
            elif condition == "transliteration":
                include_views = (
                    "transliterated_exact", "transliterated_token_jaccard",
                    "acronym_length_ratio", "transliterated_cosine",
                )
            elif condition == "combined":
                include_views = (
                    "suffix_exact", "abbreviation_exact", "acronym_exact",
                    "transliterated_exact", "suffix_token_jaccard",
                    "abbreviation_token_jaccard", "transliterated_token_jaccard",
                    "acronym_length_ratio", "transliterated_cosine",
                )
            else:
                include_views = ()
            features = make_variant_feature_matrix(
                a_rows, b_rows, a_variants, b_variants, candidates, include_views
            )
            labels = pair_labels(candidates, a_ids, b_ids, truth)
            triples = [(a_i, b_i, max(base_cosine, translit_cosine)) for a_i, b_i, base_cosine, translit_cosine in candidates]
            hard = hard_negative_rows(triples, a_ids, b_ids, truth, train_ids, 10)
            positive_rows = {
                index
                for index, label in enumerate(labels)
                if label > 0 and a_ids[candidates[index][0]] in train_ids
            }
            train_rows = sorted(positive_rows | hard)
            valid_rows = [
                index for index, (a_i, _, _, _) in enumerate(candidates)
                if a_ids[a_i] in valid_ids
            ]
            model = train_model(features, labels, train_rows)
            probabilities = model.predict_proba(features[valid_rows])
            for index, probability in zip(valid_rows, probabilities):
                key = (candidates[index][0], candidates[index][1])
                repeat_predictions[key].append(float(probability))
            fold_details.append({
                "condition": condition,
                "repeat": repeat,
                "fold": fold,
                "train_rows": len(train_rows),
                "valid_rows": len(valid_rows),
                "candidates": len(candidates),
                "candidate_a_rows": len(candidate_a_ids),
            })
        all_repeat_predictions.append(repeat_predictions)
        repeat_recalls.append(len(repeat_candidate_truth) / len(truth) if truth else 0.0)

    combined_predictions: dict[tuple[int, int], list[float]] = defaultdict(list)
    repeat_metrics: list[dict[str, float]] = []
    for repeat_predictions in all_repeat_predictions:
        for key, values in repeat_predictions.items():
            combined_predictions[key].extend(values)
        predicted, tp, fp, fn = aggregate_predictions(repeat_predictions, a_ids, b_ids, truth)
        repeat_metrics.append(metric_values(float(tp.sum()), float(fp.sum()), float(fn.sum())))
    predicted, row_tp, row_fp, row_fn = aggregate_predictions(combined_predictions, a_ids, b_ids, truth)
    metrics = bootstrap_metrics(row_tp, row_fp, row_fn, SEED + 2000 + CONDITIONS.index(condition))
    result = {
        "condition": condition,
        "metrics": metrics,
        "repeat_f1_mean": float(np.mean([item["f1"] for item in repeat_metrics])),
        "repeat_recall_mean": float(np.mean([item["recall"] for item in repeat_metrics])),
        "repeat_metrics": repeat_metrics,
        "candidate_recall_mean": float(np.mean(repeat_recalls)),
        "candidate_recall_by_repeat": repeat_recalls,
        "candidate_pairs_last_fold": fold_details[-1]["candidates"] if fold_details else 0,
        "predicted_pairs": len(predicted),
        "feature_names": variant_feature_names(include_views),
        "base_candidate_profile": base_profile,
        "transliteration_profile": static_translit_profile,
        "learned_pairs_mean_per_fold": float(np.mean(learned_counts)) if learned_counts else 0.0,
        "runtime_seconds": time.perf_counter() - started,
        "folds": fold_details,
    }
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("a_csv", type=Path)
    parser.add_argument("b_csv", type=Path)
    parser.add_argument("dev_key", type=Path)
    parser.add_argument("--report", type=Path, default=Path("normalization_experiment_report.json"))
    args = parser.parse_args()
    assert_dev_key(args.dev_key, purpose="normalization evaluation")
    sample_ids, truth = read_dev_key(args.dev_key)
    a_all = read_register(args.a_csv)
    b_rows = read_register(args.b_csv)
    a_by_id = {row["record_id"]: row for row in a_all}
    b_by_id = {row["record_id"]: row for row in b_rows}
    a_rows = [a_by_id[a_id] for a_id in sorted(sample_ids)]
    a_ids = [row["record_id"] for row in a_rows]
    b_ids = [row["record_id"] for row in b_rows]
    if not truth:
        raise ValueError("DEV key has no positive pairs")

    report: dict[str, object] = {
        "protocol": {
            "seed": SEED,
            "dev_a_rows": len(a_rows),
            "true_pairs": len(truth),
            "grouped_folds": FOLDS,
            "repeats": REPEATS,
            "threshold": THRESHOLD,
            "bootstrap_replicates": BOOTSTRAP_REPS,
            "learned_rules_source": "training positive pairs inside each fold; no holdout rows",
        },
        "conditions": {},
    }
    for condition in CONDITIONS:
        print(f"running {condition}...", flush=True)
        result = run_condition(condition, a_rows, b_rows, a_ids, b_ids, sample_ids, truth, a_by_id, b_by_id)
        report["conditions"][condition] = result
        print(
            f"{condition}: F1={result['metrics']['f1']['value']:.4f} "
            f"recall={result['metrics']['recall']['value']:.4f} "
            f"candidate_recall={result['candidate_recall_mean']:.4f} "
            f"runtime={result['runtime_seconds']:.2f}s",
            flush=True,
        )
    baseline_runtime = report["conditions"]["baseline"]["runtime_seconds"]
    for result in report["conditions"].values():
        result["runtime_delta_seconds"] = float(result["runtime_seconds"] - baseline_runtime)
        result["f1_delta_points"] = float((result["metrics"]["f1"]["value"] - report["conditions"]["baseline"]["metrics"]["f1"]["value"]) * 100.0)
        result["decision"] = "BASELINE" if result["condition"] == "baseline" else "USE_ONE_PASS_BENCHMARK"
    report["final_dev_rules"] = {
        "learned_pairs": [list(item) for item in learn_rules(truth_positive_names(truth, a_by_id, b_by_id)).learned_pairs],
        "positive_pairs": len(truth),
    }
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({name: {
        "f1": value["metrics"]["f1"],
        "recall": value["metrics"]["recall"],
        "candidate_recall_mean": value["candidate_recall_mean"],
        "runtime_seconds": value["runtime_seconds"],
        "runtime_delta_seconds": value["runtime_delta_seconds"],
        "f1_delta_points": value["f1_delta_points"],
        "decision": value["decision"],
    } for name, value in report["conditions"].items()}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
