#!/usr/bin/env python3
"""Run the baseline sparse character TF-IDF matcher.

Usage:
    python3 run.py register_a.csv register_b.csv matches.csv
    python3 run.py register_a.csv register_b.csv matches.csv --threshold 0.80
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
import time
from pathlib import Path

from matcher.candidates import CharTfidfIndex, generate_char_candidates
from matcher.features import make_feature_matrix
from matcher.hybrid import hybrid_candidates
from matcher.model import LogisticPairModel
from matcher.normalize import normalize_rows
from matcher.score import select_by_threshold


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
    method: str = "baseline",
    model_path: Path | None = None,
    top_k: int = 20,
    max_query_terms: int | None = 12,
) -> dict[str, float | int | str]:
    started = time.perf_counter()
    profile: dict[str, float | int | str] = {"threshold": threshold, "method": method}

    load_start = time.perf_counter()
    a_rows = read_register(a_path)
    b_rows = read_register(b_path)
    profile["load_seconds"] = time.perf_counter() - load_start

    normalize_start = time.perf_counter()
    a_names = normalize_rows(a_rows)
    b_names = normalize_rows(b_rows)
    profile["normalize_seconds"] = time.perf_counter() - normalize_start

    index_start = time.perf_counter()
    index = CharTfidfIndex(min_n=5 if method == "hybrid" else 4, max_n=5, max_df_ratio=0.02)
    index.fit(b_names)
    profile["index_seconds"] = time.perf_counter() - index_start
    profile["b_rows"] = len(b_rows)
    profile["tfidf_terms"] = len(index.idf)
    profile["tfidf_max_df_ratio"] = index.max_df_ratio
    profile["posting_count"] = sum(len(postings) for postings in index.postings.values())

    if method == "baseline":
        candidates, candidate_profile = generate_char_candidates(a_names, index, threshold=threshold)
    elif method == "hybrid":
        if model_path is None:
            raise ValueError("--model is required for --method hybrid")
        candidates, candidate_profile = hybrid_candidates(a_rows, b_rows, index, top_k=top_k, max_query_terms=max_query_terms)
    else:
        raise ValueError(f"unknown method: {method}")
    profile.update({f"candidate_{key}": value for key, value in candidate_profile.items()})

    score_start = time.perf_counter()
    if method == "baseline":
        selected = select_by_threshold(candidates, threshold=threshold)
    else:
        model_value = json.loads(model_path.read_text(encoding="utf-8"))
        model = LogisticPairModel.from_json(model_value["model"])
        feature_rows = [(item.a_index, item.b_index, item.cosine) for item in candidates]
        feature_matrix = make_feature_matrix(a_rows, b_rows, feature_rows)
        probabilities = model.predict_proba(feature_matrix)
        selected = [item for item, probability in zip(candidates, probabilities) if probability >= threshold]
        profile["feature_count"] = len(feature_rows)
    profile["score_seconds"] = time.perf_counter() - score_start

    output_start = time.perf_counter()
    pairs = [(a_rows[item.a_index]["record_id"], b_rows[item.b_index]["record_id"]) for item in selected]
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
    parser.add_argument("--threshold", type=float, default=0.80)
    parser.add_argument("--profile-out", type=Path)
    parser.add_argument("--method", choices=("baseline", "hybrid"), default="baseline")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--max-query-terms", type=int, default=12)
    args = parser.parse_args()
    if not 0.0 <= args.threshold <= 1.0:
        parser.error("--threshold must be between 0 and 1")
    try:
        profile = run(args.a_csv, args.b_csv, args.matches_csv, args.threshold, args.profile_out, args.method, args.model, args.top_k, args.max_query_terms)
    except (OSError, UnicodeError, ValueError, csv.Error) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(profile, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
