#!/usr/bin/env python3
"""Run the offline learned hybrid matcher.

Usage:
    python3 run.py register_a.csv register_b.csv matches.csv
    python3 run.py register_a.csv register_b.csv matches.csv --threshold 0.97
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
import time
from pathlib import Path

from matcher.candidates import CharTfidfIndex
from matcher.features import make_feature_matrix
from matcher.hybrid import hybrid_candidates
from matcher.model import LogisticPairModel
from matcher.normalize import normalize_rows
from matcher.normalize_variants import rules_from_dict, variant_rows
from matcher.variant_candidates import exact_variant_candidates
from matcher.variant_features import make_variant_feature_matrix


REGISTER_FIELDS = [
    "record_id",
    "name",
    "jurisdiction",
    "city",
    "address_line",
    "incorporated",
    "registry_ref",
]


def read_register(path: Path) -> list[dict[str, str]]:
    raw = path.read_bytes()
    last_error: Exception | None = None
    for encoding in ("utf-8-sig", "utf-16", "latin-1"):
        try:
            text = raw.decode(encoding)
            reader = csv.DictReader(io.StringIO(text, newline=""), strict=True)
            if reader.fieldnames is None or any(field not in reader.fieldnames for field in REGISTER_FIELDS):
                raise ValueError(f"{path} does not have the required register columns")
            return [{field: (row.get(field) or "").strip() for field in REGISTER_FIELDS} for row in reader]
        except (UnicodeDecodeError, UnicodeError, csv.Error, ValueError) as exc:
            last_error = exc
    raise ValueError(f"could not parse {path}: {last_error}")


def write_matches(path: Path, pairs: list[tuple[str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        for a_id, b_id in sorted(set(pairs)):
            writer.writerow([a_id, b_id])


def run(
    a_path: Path,
    b_path: Path,
    output_path: Path,
    threshold: float,
    profile_path: Path | None = None,
    model_path: Path | None = None,
    top_k: int = 20,
    max_query_terms: int | None = 12,
) -> dict[str, float | int | str]:
    started = time.perf_counter()
    profile: dict[str, float | int | str] = {"threshold": threshold, "pipeline": "learned_hybrid"}

    load_start = time.perf_counter()
    a_rows = read_register(a_path)
    b_rows = read_register(b_path)
    profile["load_seconds"] = time.perf_counter() - load_start

    normalize_start = time.perf_counter()
    a_names = normalize_rows(a_rows)
    b_names = normalize_rows(b_rows)
    profile["normalize_seconds"] = time.perf_counter() - normalize_start

    index_start = time.perf_counter()
    index = CharTfidfIndex(min_n=5, max_n=5, max_df_ratio=0.02)
    index.fit(b_names)
    profile["index_seconds"] = time.perf_counter() - index_start
    profile["b_rows"] = len(b_rows)
    profile["tfidf_terms"] = len(index.idf)
    profile["tfidf_max_df_ratio"] = index.max_df_ratio
    profile["posting_count"] = sum(len(postings) for postings in index.postings.values())

    if model_path is None:
        model_path = Path("hybrid_model.json")
    candidates, candidate_profile = hybrid_candidates(a_rows, b_rows, index, top_k=top_k, max_query_terms=max_query_terms)
    profile.update({f"candidate_{key}": value for key, value in candidate_profile.items()})

    score_start = time.perf_counter()
    model_value = json.loads(model_path.read_text(encoding="utf-8"))
    model = LogisticPairModel.from_json(model_value["model"])
    model_features = set(model_value.get("feature_names", ()))
    feature_rows = [(item.a_index, item.b_index, item.cosine, 0.0) for item in candidates]
    variant_path = model_path.with_name("normalization_rules.json")
    if {"suffix_exact", "abbreviation_exact"} <= model_features and variant_path.exists():
        rules = rules_from_dict(json.loads(variant_path.read_text(encoding="utf-8")))
        a_variants = variant_rows(a_rows, rules)
        b_variants = variant_rows(b_rows, rules)
        exact_pairs, variant_profile = exact_variant_candidates(
            a_variants,
            b_variants,
            ("suffix_stripped", "abbreviation_expanded", "acronym"),
        )
        pair_scores = {(a_i, b_i): [cosine, 0.0] for a_i, b_i, cosine, _ in feature_rows}
        for a_i, b_i in exact_pairs:
            pair_scores.setdefault((a_i, b_i), [0.0, 0.0])
        feature_rows = [
            (a_i, b_i, values[0], values[1])
            for (a_i, b_i), values in sorted(pair_scores.items())
        ]
        include_views = (
            "suffix_exact",
            "abbreviation_exact",
            "acronym_exact",
            "suffix_token_jaccard",
            "abbreviation_token_jaccard",
        )
        feature_matrix = make_variant_feature_matrix(
            a_rows, b_rows, a_variants, b_variants, feature_rows, include_views
        )
        profile["normalization_rules"] = str(variant_path)
        profile["normalization_learned_pairs"] = len(rules.learned_pairs)
        profile["normalization_exact_candidates"] = len(exact_pairs)
        profile["normalization_candidate_count"] = len(feature_rows)
        profile["normalization_route_seconds"] = variant_profile["elapsed_seconds"]
    else:
        feature_matrix = make_feature_matrix(
            a_rows,
            b_rows,
            [(a_i, b_i, cosine) for a_i, b_i, cosine, _ in feature_rows],
        )
    probabilities = model.predict_proba(feature_matrix)
    selected = [item for item, probability in zip(feature_rows, probabilities) if probability >= threshold]
    profile["feature_count"] = len(feature_rows)
    pairs = [(a_rows[item[0]]["record_id"], b_rows[item[1]]["record_id"]) for item in selected]
    profile["score_seconds"] = time.perf_counter() - score_start

    output_start = time.perf_counter()
    write_matches(output_path, pairs)
    profile["output_seconds"] = time.perf_counter() - output_start
    profile["output_pairs"] = len(set(pairs))
    profile["total_seconds"] = time.perf_counter() - started

    if profile_path is not None:
        profile_path.write_text(json.dumps(profile, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return profile


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("a_csv", type=Path)
    parser.add_argument("b_csv", type=Path)
    parser.add_argument("matches_csv", type=Path)
    parser.add_argument("--threshold", type=float, default=0.97)
    parser.add_argument("--profile-out", type=Path)
    parser.add_argument("--model", type=Path, default=Path("hybrid_model.json"))
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--max-query-terms", type=int, default=12)
    args = parser.parse_args()
    if not 0.0 <= args.threshold <= 1.0:
        parser.error("--threshold must be between 0 and 1")
    try:
        profile = run(args.a_csv, args.b_csv, args.matches_csv, args.threshold, args.profile_out, args.model, args.top_k, args.max_query_terms)
    except (OSError, UnicodeError, ValueError, csv.Error) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(profile, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
