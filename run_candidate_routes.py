#!/usr/bin/env python3
"""Measure bounded candidate routes on DEV without changing production routing."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path

from candidate_routes import adaptive_topk_route, rare_token_route, registry_route, relaxed_block_route
from evaluation_guard import assert_dev_key
from matcher.candidates import CharTfidfIndex
from matcher.hybrid import hybrid_candidates
from matcher.normalize import normalize_name
from run import read_register


def read_dev_key(path: Path) -> tuple[set[str], set[tuple[str, str]]]:
    assert_dev_key(path, purpose="candidate-route evaluation")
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


def noise_type(a_name: str, b_name: str) -> str:
    a_norm, b_norm = normalize_name(a_name), normalize_name(b_name)
    if a_norm == b_norm:
        return "exact_raw" if a_name == b_name else "case_punctuation_accent"
    a_tokens, b_tokens = a_norm.split(), b_norm.split()
    if sorted(a_tokens) == sorted(b_tokens):
        return "word_order"
    a_set, b_set = set(a_tokens), set(b_tokens)
    if a_set and b_set and (a_set <= b_set or b_set <= a_set):
        return "added_dropped_words"
    if SequenceMatcher(None, a_norm.replace(" ", ""), b_norm.replace(" ", "")).ratio() >= 0.84:
        return "abbreviation_or_typo"
    if a_norm and b_norm:
        return "transliteration_or_other"
    return "missing_name"


def route_stats(
    route_pairs: set[tuple[int, int]],
    route_names: list[str],
    a_ids: list[str],
    b_ids: list[str],
    truth: set[tuple[str, str]],
    route_times: dict[str, float],
    route_profiles: dict[str, dict[str, object]],
) -> dict[str, object]:
    by_route = {}
    for name in route_names:
        pairs = route_pairs if name == "union" else route_profiles[name]["pairs"]
        id_pairs = {(a_ids[a_i], b_ids[b_i]) for a_i, b_i in pairs}
        reached = id_pairs & truth
        by_route[name] = {
            "candidate_pairs": len(pairs),
            "mean_candidates_per_a": len(pairs) / len(a_ids) if a_ids else 0.0,
            "true_pairs_reached": len(reached),
            "recall": len(reached) / len(truth) if truth else 0.0,
            "elapsed_seconds": route_times.get(name, 0.0),
            "profile": route_profiles[name].get("profile", {}),
        }
    return by_route


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("a_csv", type=Path)
    parser.add_argument("b_csv", type=Path)
    parser.add_argument("dev_key", type=Path)
    parser.add_argument("--report", type=Path, default=Path("candidate_route_report.json"))
    parser.add_argument("--report-md", type=Path, default=Path("CANDIDATE_ROUTE_REPORT.md"))
    args = parser.parse_args()

    started = time.perf_counter()
    try:
        sample_ids, truth = read_dev_key(args.dev_key)
    except (OSError, PermissionError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    a_all, b_rows = read_register(args.a_csv), read_register(args.b_csv)
    a_by_id = {row["record_id"]: row for row in a_all}
    a_rows = [a_by_id[a_id] for a_id in sorted(sample_ids)]
    a_ids = [row["record_id"] for row in a_rows]
    b_ids = [row["record_id"] for row in b_rows]

    index_started = time.perf_counter()
    char_index = CharTfidfIndex(min_n=5, max_n=5, max_df_ratio=0.02)
    char_index.fit([normalize_name(row.get("name", "")) for row in b_rows])
    char_index_seconds = time.perf_counter() - index_started

    route_stage_started = time.perf_counter()
    current_started = time.perf_counter()
    current_candidates, current_profile = hybrid_candidates(a_rows, b_rows, char_index, top_k=20, max_query_terms=8)
    current_pairs = {(item.a_index, item.b_index) for item in current_candidates}
    current_seconds = time.perf_counter() - current_started

    route_results = {}
    route_results["rare_token"] = rare_token_route(a_rows, b_rows)
    for kind in ("jurisdiction_city", "jurisdiction_year", "jurisdiction_prefix", "empty_jurisdiction_city_year"):
        route_results[kind] = relaxed_block_route(a_rows, b_rows, kind)
    route_results["registry_ref"] = registry_route(a_rows, b_rows, truth)
    route_results["adaptive_topk"] = adaptive_topk_route(a_rows, char_index)

    all_sets = {"current": current_pairs}
    all_sets.update({name: result.pairs for name, result in route_results.items()})
    union = set().union(*all_sets.values())
    extended_generation_seconds = time.perf_counter() - route_stage_started
    route_names = list(all_sets)
    route_profiles = {"current": {"pairs": current_pairs, "profile": current_profile}}
    route_profiles.update({name: {"pairs": result.pairs, "profile": result.profile} for name, result in route_results.items()})
    route_times = {"current": current_seconds}
    route_times.update({name: result.elapsed_seconds for name, result in route_results.items()})

    individual = route_stats(union, route_names, a_ids, b_ids, truth, route_times, route_profiles)
    union_id_pairs = {(a_ids[a_i], b_ids[b_i]) for a_i, b_i in union}
    current_id_pairs = {(a_ids[a_i], b_ids[b_i]) for a_i, b_i in current_pairs}
    current_reached = current_id_pairs & truth
    for name in route_names:
        route_id_pairs = {(a_ids[a_i], b_ids[b_i]) for a_i, b_i in all_sets[name]}
        added = (route_id_pairs & truth) - current_reached
        individual[name]["added_true_pairs_vs_current"] = len(added)
        individual[name]["added_recall_vs_current"] = len(added) / len(truth) if truth else 0.0
    leave_one_out = {}
    for name in route_names:
        without = set().union(*(pairs for other, pairs in all_sets.items() if other != name))
        reached = {(a_ids[a_i], b_ids[b_i]) for a_i, b_i in without} & truth
        leave_one_out[name] = {
            "recall_without": len(reached) / len(truth) if truth else 0.0,
            "recall_lost": (len(union_id_pairs & truth) - len(reached)) / len(truth) if truth else 0.0,
            "candidate_pairs_without": len(without),
        }

    missed = truth - union_id_pairs
    a_by_id = {row["record_id"]: row for row in a_rows}
    b_by_id = {row["record_id"]: row for row in b_rows}
    misses_by_noise: Counter[str] = Counter()
    miss_examples: dict[str, list[dict[str, str]]] = defaultdict(list)
    for a_id, b_id in sorted(missed):
        category = noise_type(a_by_id[a_id]["name"], b_by_id[b_id]["name"])
        misses_by_noise[category] += 1
        if len(miss_examples[category]) < 50:
            miss_examples[category].append({"a_id": a_id, "b_id": b_id, "a_name": a_by_id[a_id]["name"], "b_name": b_by_id[b_id]["name"]})

    extended_route_stage_seconds = extended_generation_seconds
    full_experiment_seconds = time.perf_counter() - started
    report = {
        "dev_a_rows": len(a_rows),
        "dev_true_pairs": len(truth),
        "shared_char_index_seconds": char_index_seconds,
        "current_route_seconds": current_seconds,
        "current_candidate_stage_seconds": char_index_seconds + current_seconds,
        "extended_route_stage_seconds": extended_route_stage_seconds,
        "extended_candidate_stage_seconds": char_index_seconds + extended_route_stage_seconds,
        "full_experiment_seconds": full_experiment_seconds,
        "extended_delta_over_current_route": extended_route_stage_seconds - current_seconds,
        "budget_seconds": 12.0,
        "budget_pass": extended_route_stage_seconds - current_seconds <= 12.0,
        "route_configuration": {
            "rare_token": {"posting_cap": 250, "max_query_tokens": 8, "max_candidates_per_a": 250},
            "relaxed_blocks": {"max_block_size": 500, "first_token_prefix_width": 3},
            "registry_ref": {"max_postings": 100},
            "adaptive_topk": {"low_score_threshold": 0.85, "expanded_top_k": 100, "max_query_terms": 8},
        },
        "routes": individual,
        "union": {
            "candidate_pairs": len(union),
            "mean_candidates_per_a": len(union) / len(a_rows) if a_rows else 0.0,
            "true_pairs_reached": len(union_id_pairs & truth),
            "recall": len(union_id_pairs & truth) / len(truth) if truth else 0.0,
            "elapsed_seconds": extended_route_stage_seconds,
        },
        "leave_one_out": leave_one_out,
        "missed_true_pairs": len(missed),
        "missed_by_noise_type": dict(sorted(misses_by_noise.items())),
        "missed_examples": dict(sorted(miss_examples.items())),
    }
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    lines = [
        "# Candidate route experiment",
        "",
        "This is a DEV-only candidate-generation experiment. Production matcher logic was not changed.",
        "",
        f"DEV rows: {len(a_rows):,}; labeled true pairs: {len(truth):,}; shared char-index build: {char_index_seconds:.3f}s.",
        f"Current candidate stage (shared index + current route) was {char_index_seconds + current_seconds:.3f}s; extended stage was {char_index_seconds + extended_route_stage_seconds:.3f}s.",
        f"Extended generation stage elapsed {extended_route_stage_seconds:.3f}s; delta over the current route call {extended_route_stage_seconds - current_seconds:.3f}s; budget pass: {report['budget_pass']}.",
        "",
        "## Route metrics",
        "",
        "| Route | Candidate pairs | Mean/A | Recall | Added recall vs current | Time (s) | Recall if removed | Recall lost if removed |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in route_names:
        item = individual[name]
        loo = leave_one_out[name]
        lines.append(f"| {name} | {item['candidate_pairs']:,} | {item['mean_candidates_per_a']:.1f} | {item['recall']:.4f} | {item['added_recall_vs_current']:.4f} | {item['elapsed_seconds']:.3f} | {loo['recall_without']:.4f} | {loo['recall_lost']:.4f} |")
    lines.extend([
        f"| **union** | **{len(union):,}** | **{len(union) / len(a_rows):.1f}** | **{len(union_id_pairs & truth) / len(truth):.4f}** | **{(len(union_id_pairs & truth) - len(current_reached)) / len(truth):.4f}** | **{extended_route_stage_seconds:.3f}** | — | — |",
        "",
        "The leave-one-out columns remove one complete route from the union and recompute recall. They are the marginal contribution of a route after accounting for overlap with all other routes.",
        "",
        "## Registry relation",
        "",
        f"`{route_results['registry_ref'].profile.get('relation')}`",
        "",
        "## Remaining misses",
        "",
        f"The union misses {len(missed):,} of {len(truth):,} DEV true pairs. Counts by name-noise type:",
        "",
        "| Noise type | Missed pairs |",
        "|---|---:|",
    ])
    for category, count in sorted(misses_by_noise.items()):
        lines.append(f"| {category} | {count} |")
    lines.extend(["", "The remaining pairs are listed below by name-noise type:", ""])
    for category in sorted(miss_examples):
        lines.extend([f"### {category}", ""])
        for item in miss_examples[category]:
            lines.append(f"- `{item['a_id']} -> {item['b_id']}`: {item['a_name']} / {item['b_name']}")
        lines.append("")
    lines.append("No holdout rows were read.")
    args.report_md.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
