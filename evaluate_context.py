#!/usr/bin/env python3
"""Grouped-CV evaluation of candidate-set features and relative thresholds."""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from evaluation_guard import assert_dev_key
from evaluate_normalization import (
    CONDITIONS,
    FOLDS,
    REPEATS,
    THRESHOLD,
    aggregate_predictions,
    pair_labels,
    train_model,
    truth_positive_names,
)
from evaluate_protocol import SEED, assign_folds, bootstrap_metrics, hard_negative_rows, metric_values, read_dev_key
from matcher.context_features import CONTEXT_FEATURE_NAMES, make_candidate_context_features, relative_select
from matcher.normalize import normalize_name
from matcher.normalize_variants import learn_rules, variant_rows
from matcher.variant_features import make_variant_feature_matrix, variant_feature_names
from run import read_register
from matcher.candidates import CharTfidfIndex
from matcher.hybrid import hybrid_candidates
from evaluate_normalization import build_fold_candidates


VIEW_FEATURES = (
    "suffix_exact", "abbreviation_exact", "acronym_exact",
    "suffix_token_jaccard", "abbreviation_token_jaccard",
)
RELATIVE_DELTA = 0.020


def selected_metrics(
    predicted: set[tuple[str, str]],
    truth: set[tuple[str, str]],
    a_ids: list[str],
    subset: set[str] | None = None,
) -> dict[str, object]:
    a_to_index = {a_id: index for index, a_id in enumerate(a_ids)}
    ids = [a_id for a_id in a_ids if subset is None or a_id in subset]
    indices = {a_to_index[a_id] for a_id in ids}
    tp = np.zeros(len(a_ids), dtype=np.float64)
    fp = np.zeros(len(a_ids), dtype=np.float64)
    fn = np.zeros(len(a_ids), dtype=np.float64)
    predicted_by_a: Counter[str] = Counter()
    tp_by_a: Counter[str] = Counter()
    truth_by_a: Counter[str] = Counter(a_id for a_id, _ in truth)
    for a_id, b_id in predicted:
        if a_id not in a_to_index:
            continue
        predicted_by_a[a_id] += 1
        if (a_id, b_id) in truth:
            tp_by_a[a_id] += 1
    for a_id, index in a_to_index.items():
        if index not in indices:
            continue
        tp[index] = tp_by_a[a_id]
        fp[index] = predicted_by_a[a_id] - tp_by_a[a_id]
        fn[index] = truth_by_a[a_id] - tp_by_a[a_id]
    return {
        "a_rows": len(ids),
        **bootstrap_metrics(tp[sorted(indices)], fp[sorted(indices)], fn[sorted(indices)], SEED + len(ids)),
        "predicted_pairs": sum(predicted_by_a[a_id] for a_id in ids),
    }


def run(args: argparse.Namespace) -> dict[str, object]:
    started = time.perf_counter()
    sample_ids, truth = read_dev_key(args.dev_key)
    a_all = read_register(args.a_csv)
    b_rows = read_register(args.b_csv)
    a_by_id = {row["record_id"]: row for row in a_all}
    b_by_id = {row["record_id"]: row for row in b_rows}
    a_rows = [a_by_id[a_id] for a_id in sorted(sample_ids)]
    a_ids = [row["record_id"] for row in a_rows]
    b_ids = [row["record_id"] for row in b_rows]
    b_normalized_names = [normalize_name(row.get("name", "")) for row in b_rows]
    multi_match_ids = {a_id for a_id in a_ids if sum(pair[0] == a_id for pair in truth) >= 2}

    all_predictions: dict[str, dict[tuple[int, int], list[float]]] = {
        "current": defaultdict(list),
        "context_features": defaultdict(list),
        "relative_threshold": defaultdict(list),
    }
    repeat_metrics: dict[str, list[dict[str, float]]] = {key: [] for key in all_predictions}
    candidate_recalls: list[float] = []
    fold_details: list[dict[str, object]] = []

    base_index = CharTfidfIndex(min_n=5, max_n=5, max_df_ratio=0.02)
    base_index.fit(b_normalized_names)
    base_candidates, _ = hybrid_candidates(a_rows, b_rows, base_index, top_k=20, max_query_terms=8)

    for repeat in range(REPEATS):
        fold_map = assign_folds(a_rows, sample_ids, truth, repeat, FOLDS)
        repeat_predictions: dict[str, dict[tuple[int, int], float]] = {
            key: {} for key in all_predictions
        }
        repeat_relative_selected: set[tuple[int, int]] = set()
        reached: set[tuple[str, str]] = set()
        for fold in range(FOLDS):
            train_ids = {a_id for a_id in sample_ids if fold_map[a_id] != fold}
            valid_ids = {a_id for a_id in sample_ids if fold_map[a_id] == fold}
            positive_names = truth_positive_names(
                {(a_id, b_id) for a_id, b_id in truth if a_id in train_ids},
                a_by_id,
                b_by_id,
            )
            rules = learn_rules(positive_names)
            candidates, a_variants, b_variants = build_fold_candidates(
                "learned_variants",
                a_rows,
                b_rows,
                base_candidates,
                variant_rows(a_rows, learn_rules([])),
                variant_rows(b_rows, learn_rules([])),
                rules,
                None,
            )
            reached.update(
                (a_ids[a_i], b_ids[b_i])
                for a_i, b_i, _, _ in candidates
                if (a_ids[a_i], b_ids[b_i]) in truth
            )
            features = make_variant_feature_matrix(
                a_rows, b_rows, a_variants, b_variants, candidates, VIEW_FEATURES
            )
            labels = pair_labels(candidates, a_ids, b_ids, truth)
            retrieval_triples = [(a_i, b_i, cosine) for a_i, b_i, cosine, _ in candidates]
            hard = hard_negative_rows(retrieval_triples, a_ids, b_ids, truth, train_ids, 10)
            positive_rows = {
                row for row, label in enumerate(labels)
                if label > 0 and a_ids[candidates[row][0]] in train_ids
            }
            train_rows = sorted(positive_rows | hard)
            valid_rows = [
                row for row, (a_i, _, _, _) in enumerate(candidates)
                if a_ids[a_i] in valid_ids
            ]

            base_model = train_model(features, labels, train_rows)
            base_scores = base_model.predict_proba(features)
            context = make_candidate_context_features(candidates, base_scores, b_normalized_names)
            extended_features = np.column_stack([features, context])
            context_model = train_model(extended_features, labels, train_rows)
            context_scores = context_model.predict_proba(extended_features)
            relative_mask = relative_select(candidates, context_scores, THRESHOLD, RELATIVE_DELTA)

            for row in valid_rows:
                key = (candidates[row][0], candidates[row][1])
                repeat_predictions["current"][key] = float(base_scores[row])
                repeat_predictions["context_features"][key] = float(context_scores[row])
                repeat_predictions["relative_threshold"][key] = float(context_scores[row])
                if relative_mask[row]:
                    repeat_relative_selected.add(key)
            fold_details.append({
                "repeat": repeat,
                "fold": fold,
                "train_rows": len(train_rows),
                "valid_rows": len(valid_rows),
                "candidates": len(candidates),
                "learned_pairs": len(rules.learned_pairs),
            })
        candidate_recalls.append(len(reached) / len(truth) if truth else 0.0)
        for condition, values in repeat_predictions.items():
            predicted = (
                {(a_ids[a_i], b_ids[b_i]) for a_i, b_i in repeat_relative_selected}
                if condition == "relative_threshold"
                else {
                    (a_ids[a_i], b_ids[b_i])
                    for (a_i, b_i), score in values.items()
                    if score >= THRESHOLD
                }
            )
            repeat_metrics[condition].append(metric_values(
                float(len(predicted & truth)), float(len(predicted - truth)), float(len(truth - predicted))
            ))
            for key, score in values.items():
                all_predictions[condition][key].append(score)

    final_predictions: dict[str, set[tuple[str, str]]] = {}
    for condition, values in all_predictions.items():
        if condition == "relative_threshold":
            candidates = [(a_i, b_i, 0.0, 0.0) for a_i, b_i in values]
            scores = np.asarray([float(np.mean([value for value in score_values if value >= 0.0])) if any(value >= 0.0 for value in score_values) else 0.0 for score_values in values.values()])
            selected = relative_select(candidates, scores, THRESHOLD, RELATIVE_DELTA)
            final_predictions[condition] = {
                (a_ids[a_i], b_ids[b_i])
                for selected_value, (a_i, b_i, _, _) in zip(selected, candidates)
                if selected_value
            }
        else:
            final_predictions[condition] = {
                (a_ids[a_i], b_ids[b_i])
                for (a_i, b_i), values_for_pair in values.items()
                if float(np.mean(values_for_pair)) >= THRESHOLD
            }

    report: dict[str, object] = {
        "protocol": {
            "dev_a_rows": len(a_rows),
            "true_pairs": len(truth),
            "grouped_folds": FOLDS,
            "repeats": REPEATS,
            "threshold": THRESHOLD,
            "relative_delta": RELATIVE_DELTA,
            "learned_rules_inside_fold": True,
            "global_one_to_one_assignment": False,
            "context_features": CONTEXT_FEATURE_NAMES,
        },
        "candidate_recall_mean": float(np.mean(candidate_recalls)),
        "candidate_recall_by_repeat": candidate_recalls,
        "conditions": {},
        "folds": fold_details,
        "runtime_seconds": time.perf_counter() - started,
    }
    for condition, predicted in final_predictions.items():
        report["conditions"][condition] = {
            "metrics": selected_metrics(predicted, truth, a_ids),
            "multi_match_a_rows": selected_metrics(predicted, truth, a_ids, multi_match_ids),
            "repeat_metrics": repeat_metrics[condition],
            "predicted_pairs": len(predicted),
            "predicted_multi_match_a_rows": sum(
                1 for a_id in multi_match_ids if any(pair[0] == a_id for pair in predicted)
            ),
        }
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        name: {
            "metrics": value["metrics"],
            "multi_match_a_rows": value["multi_match_a_rows"],
            "predicted_pairs": value["predicted_pairs"],
        }
        for name, value in report["conditions"].items()
    }, indent=2, sort_keys=True))
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("a_csv", type=Path)
    parser.add_argument("b_csv", type=Path)
    parser.add_argument("dev_key", type=Path)
    parser.add_argument("--report", type=Path, default=Path("context_feature_report.json"))
    args = parser.parse_args()
    assert_dev_key(args.dev_key, purpose="candidate-context evaluation")
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
