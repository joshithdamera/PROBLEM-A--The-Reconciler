#!/usr/bin/env python3
"""Benchmark one-pass DEV normalization routes and train final DEV models."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from evaluate_normalization import merge_candidates, pair_labels, train_model
from evaluate_protocol import read_dev_key, hard_negative_rows
from matcher.candidates import CharTfidfIndex
from matcher.hybrid import hybrid_candidates
from matcher.normalize import normalize_name
from matcher.normalize_variants import learn_rules, variant_rows
from matcher.variant_candidates import exact_variant_candidates, transliteration_candidates
from matcher.variant_features import make_variant_feature_matrix, variant_feature_names
from run import read_register


def fit_one(
    name: str,
    a_rows: list[dict[str, str]],
    b_rows: list[dict[str, str]],
    a_ids: list[str],
    b_ids: list[str],
    truth: set[tuple[str, str]],
) -> dict[str, object]:
    started = time.perf_counter()
    index = CharTfidfIndex(min_n=5, max_n=5, max_df_ratio=0.02)
    index.fit([normalize_name(row.get("name", "")) for row in b_rows])
    base, base_profile = hybrid_candidates(a_rows, b_rows, index, top_k=20, max_query_terms=8)
    rules = learn_rules(
        [(a_rows[a_ids.index(a_id)].get("name", ""), b_rows[b_ids.index(b_id)].get("name", "")) for a_id, b_id in sorted(truth)]
    )
    a_variants = variant_rows(a_rows, rules)
    b_variants = variant_rows(b_rows, rules)
    translit_candidates = []
    translit_profile = {}
    if name in ("transliteration", "combined"):
        translit_candidates, translit_profile = transliteration_candidates_fn(a_variants, b_variants)
    if name == "baseline":
        candidates = merge_candidates(base)
        include = ()
    elif name == "learned_variants":
        exact, exact_profile = exact_variant_candidates(a_variants, b_variants, ("suffix_stripped", "abbreviation_expanded", "acronym"))
        candidates = merge_candidates(base, exact_pairs=exact)
        include = ("suffix_exact", "abbreviation_exact", "acronym_exact", "suffix_token_jaccard", "abbreviation_token_jaccard")
    elif name == "transliteration":
        exact, exact_profile = exact_variant_candidates(a_variants, b_variants, ("transliterated",))
        candidates = merge_candidates(base, exact_pairs=exact, translit=translit_candidates)
        include = ("transliterated_exact", "transliterated_token_jaccard", "acronym_length_ratio", "transliterated_cosine")
    else:
        exact, exact_profile = exact_variant_candidates(a_variants, b_variants, ("suffix_stripped", "abbreviation_expanded", "acronym"))
        translit_exact, translit_exact_profile = exact_variant_candidates(a_variants, b_variants, ("transliterated",))
        exact.update(translit_exact)
        candidates = merge_candidates(base, exact_pairs=exact, translit=translit_candidates)
        include = ("suffix_exact", "abbreviation_exact", "acronym_exact", "transliterated_exact", "suffix_token_jaccard", "abbreviation_token_jaccard", "transliterated_token_jaccard", "acronym_length_ratio", "transliterated_cosine")
    features = make_variant_feature_matrix(a_rows, b_rows, a_variants, b_variants, candidates, include)
    labels = pair_labels(candidates, a_ids, b_ids, truth)
    triples = [(a_i, b_i, max(base_cosine, translit_cosine)) for a_i, b_i, base_cosine, translit_cosine in candidates]
    hard = hard_negative_rows(triples, a_ids, b_ids, truth, set(a_ids), 10)
    positives = {index for index, label in enumerate(labels) if label > 0}
    model = train_model(features, labels, sorted(positives | hard))
    probabilities = model.predict_proba(features)
    selected = probabilities >= 0.970
    predicted = {(a_ids[candidates[i][0]], b_ids[candidates[i][1]]) for i in np.flatnonzero(selected)}
    tp = len(predicted & truth)
    fp = len(predicted - truth)
    fn = len(truth - predicted)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "condition": name,
        "runtime_seconds": time.perf_counter() - started,
        "candidate_pairs": len(candidates),
        "candidate_recall": len({pair for pair in truth if pair in {(a_ids[a_i], b_ids[b_i]) for a_i, b_i, _, _ in candidates}}) / len(truth),
        "predicted_pairs": len(predicted),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "learned_pairs": [list(item) for item in rules.learned_pairs],
        "feature_names": variant_feature_names(include),
        "base_profile": base_profile,
        "transliteration_profile": translit_profile,
        "model": model.to_json(),
    }


def transliteration_candidates_fn(a_variants, b_variants):
    return transliteration_candidates(a_variants, b_variants, top_k=20, max_query_terms=8)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("a_csv", type=Path)
    parser.add_argument("b_csv", type=Path)
    parser.add_argument("dev_key", type=Path)
    parser.add_argument("--report", type=Path, default=Path("normalization_one_pass_report.json"))
    args = parser.parse_args()
    sample_ids, truth = read_dev_key(args.dev_key)
    a_all, b_rows = read_register(args.a_csv), read_register(args.b_csv)
    a_by_id = {row["record_id"]: row for row in a_all}
    a_rows = [a_by_id[a_id] for a_id in sorted(sample_ids)]
    a_ids = [row["record_id"] for row in a_rows]
    b_ids = [row["record_id"] for row in b_rows]
    results = {}
    for name in ("baseline", "learned_variants", "transliteration", "combined"):
        print(f"benchmarking {name}...", flush=True)
        results[name] = fit_one(name, a_rows, b_rows, a_ids, b_ids, truth)
        print(json.dumps({key: results[name][key] for key in ("runtime_seconds", "candidate_pairs", "candidate_recall", "precision", "recall", "f1")}, sort_keys=True), flush=True)
    baseline_runtime = results["baseline"]["runtime_seconds"]
    baseline_f1 = results["baseline"]["f1"]
    for result in results.values():
        result["runtime_delta_seconds"] = result["runtime_seconds"] - baseline_runtime
        result["f1_delta_points"] = (result["f1"] - baseline_f1) * 100.0
        result["decision"] = "KEEP" if result["condition"] == "baseline" or (result["f1_delta_points"] >= 0.2 and result["runtime_delta_seconds"] <= 4.0) else "REJECT"
    args.report.write_text(json.dumps({"dev_a_rows": len(a_rows), "true_pairs": len(truth), "results": results}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
