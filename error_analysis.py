#!/usr/bin/env python3
"""Analyze baseline errors and pre-threshold candidate-generation recall."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

from evaluation_guard import assert_dev_key
from matcher.candidates import CharTfidfIndex
from matcher.normalize import normalize_name


FIELDS = [
    "record_id",
    "name",
    "jurisdiction",
    "city",
    "address_line",
    "incorporated",
    "registry_ref",
]
YEAR_RE = re.compile(r"(18|19|20)\d{2}")


def read_register(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        return [{field: (row.get(field) or "").strip() for field in FIELDS} for row in reader]


def read_pairs(path: Path, header: bool = False) -> set[tuple[str, str]]:
    if header:
        assert_dev_key(path, purpose="error-analysis")
    result: set[tuple[str, str]] = set()
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        for line_no, row in enumerate(csv.reader(handle), 1):
            if not row or all(not cell.strip() for cell in row):
                continue
            if header and line_no == 1 and row[:2] == ["a_record_id", "b_record_id"]:
                continue
            if len(row) >= 2:
                result.add((row[0].strip(), row[1].strip()))
    return result


def year(value: str) -> str:
    match = YEAR_RE.search(value or "")
    return match.group(0) if match else ""


def present_agreements(a: dict[str, str], b: dict[str, str]) -> tuple[int, int, list[str], list[str]]:
    agree = 0
    comparable = 0
    agreements: list[str] = []
    conflicts: list[str] = []
    for field in ("jurisdiction", "city"):
        av, bv = a[field].casefold(), b[field].casefold()
        if av and bv:
            comparable += 1
            (agreements if av == bv else conflicts).append(field)
            if av == bv:
                agree += 1
    ay, by = year(a["incorporated"]), year(b["incorporated"])
    if ay and by:
        comparable += 1
        (agreements if ay == by else conflicts).append("year")
        if ay == by:
            agree += 1
    return agree, comparable, agreements, conflicts


def token_shape(a_name: str, b_name: str) -> str:
    at, bt = set(normalize_name(a_name).split()), set(normalize_name(b_name).split())
    if not at or not bt:
        return "missing_name"
    if at == bt:
        return "same_tokens"
    if at <= bt or bt <= at:
        return "added_dropped_words"
    if sorted(at) == sorted(bt):
        return "word_order"
    if len(at & bt) >= 1:
        return "partial_tokens"
    return "different_tokens"


CAUSE_FIXES = {
    "structured_conflict": (
        "near-duplicate name with a present field conflict",
        "Add missing-aware jurisdiction/city/year features and train hard negatives so a name-only collision is rejected when reliable fields disagree.",
    ),
    "ambiguous_name_collision": (
        "highly similar/common name with little disambiguating evidence",
        "Use rare-token and structured-field blocking plus a calibrated pair model; do not accept name similarity alone for common names.",
    ),
    "incomplete_disambiguation": (
        "name match where both records lack useful fields",
        "Keep missingness explicit and require stronger name evidence for low-information records; use duplicate-aware assignment only when justified by the key structure.",
    ),
    "normalization_collision": (
        "normalization makes distinct spellings look nearly identical",
        "Retain multiple name views (raw-token, conservative normalized, and transliteration/abbreviation views) and let structured evidence disambiguate them.",
    ),
    "no_char_candidate": (
        "true pair shares no indexed character n-gram",
        "Union character retrieval with exact structured blocks and token/rare-token blocks so the scorer can see pairs with aliases or very short names.",
    ),
    "name_below_threshold": (
        "true pair reaches the scorer but falls below the fixed cosine cutoff",
        "Replace the single cutoff with a trained missing-aware score using token overlap, edit/character variants, and field agreement; calibrate on grouped validation.",
    ),
    "structured_name_variation": (
        "name variation but strong structured agreement",
        "Use structured fields as candidate-generation evidence and features, while learning abbreviation/legal-suffix transformations from training pairs instead of memorizing values.",
    ),
    "weak_or_missing_name": (
        "short, blank, or very low-information name",
        "Use registry/address/city/year blocks and a separate high-precision rule/model for records with missing or weak names.",
    ),
}


def classify_fp(a: dict[str, str], b: dict[str, str], cosine: float, b_use_count: int) -> str:
    _, comparable, _, conflicts = present_agreements(a, b)
    if conflicts:
        return "structured_conflict"
    na, nb = normalize_name(a["name"]), normalize_name(b["name"])
    if na == nb or cosine >= 0.96:
        if comparable == 0:
            return "ambiguous_name_collision"
        return "normalization_collision"
    if comparable == 0:
        return "incomplete_disambiguation"
    if b_use_count > 1:
        return "ambiguous_name_collision"
    return "normalization_collision"


def classify_fn(
    a: dict[str, str],
    b: dict[str, str],
    candidate_score: float | None,
) -> str:
    if not normalize_name(a["name"]) or not normalize_name(b["name"]):
        return "weak_or_missing_name"
    _, comparable, agreements, _ = present_agreements(a, b)
    if candidate_score is None:
        return "no_char_candidate"
    if agreements and comparable >= 1:
        return "structured_name_variation"
    if len(normalize_name(a["name"]).split()) <= 1 or len(normalize_name(b["name"]).split()) <= 1:
        return "weak_or_missing_name"
    return "name_below_threshold"


def select_balanced(items: dict[str, list[dict[str, object]]], total: int) -> list[dict[str, object]]:
    """Select deterministic examples, giving each available cause a turn."""
    for values in items.values():
        values.sort(key=lambda row: (-float(row.get("priority", 0.0)), str(row["a_id"]), str(row["b_id"])))
    chosen: list[dict[str, object]] = []
    causes = sorted(items)
    while len(chosen) < total and any(items[c] for c in causes):
        for cause in causes:
            if items[cause] and len(chosen) < total:
                chosen.append(items[cause].pop(0))
    return chosen


def fmt(value: object) -> str:
    return str(value).replace("|", "/").replace("\n", " ").strip()


def run(args: argparse.Namespace) -> None:
    started = time.perf_counter()
    a_rows, b_rows = read_register(args.a_csv), read_register(args.b_csv)
    a_by_id = {row["record_id"]: row for row in a_rows}
    b_by_id = {row["record_id"]: row for row in b_rows}
    a_index = {row["record_id"]: i for i, row in enumerate(a_rows)}
    b_index = {row["record_id"]: i for i, row in enumerate(b_rows)}
    key = read_pairs(args.key_csv, header=True)
    sample_a_ids = {a_id for a_id, _ in key}
    true_pairs = {(a_id, b_id) for a_id, b_id in key if b_id}
    baseline = read_pairs(args.baseline_csv)
    predicted = {(a_id, b_id) for a_id, b_id in baseline if a_id in sample_a_ids}
    fps = predicted - true_pairs
    fns = true_pairs - predicted

    b_use_count = Counter(b_id for _, b_id in true_pairs)
    fp_groups: dict[str, list[dict[str, object]]] = defaultdict(list)
    for a_id, b_id in fps:
        a, b = a_by_id[a_id], b_by_id[b_id]
        # The stored baseline score is recomputed below only for the 186 errors.
        fp_groups["pending"].append({"a_id": a_id, "b_id": b_id, "a": a, "b": b, "priority": 0.0})

    # Rebuild the same index and query every sampled A at threshold zero. This
    # measures retrieval recall independently of the baseline decision cutoff.
    b_names = [normalize_name(row["name"]) for row in b_rows]
    a_names = [normalize_name(a_by_id[a_id]["name"]) for a_id in sorted(sample_a_ids)]
    index = CharTfidfIndex(min_n=4, max_n=5, max_df_ratio=0.02)
    index.fit(b_names)
    candidate_started = time.perf_counter()
    true_reached: set[tuple[str, str]] = set()
    fn_candidate_score: dict[tuple[str, str], float] = {}
    fp_score: dict[tuple[str, str], float] = {}
    shared_pairs = 0
    no_candidate_a = 0
    for a_id, name in zip(sorted(sample_a_ids), a_names):
        matches = index.query(name, threshold=0.0)
        shared_pairs += len(matches)
        if not matches:
            no_candidate_a += 1
        for b_i, score in matches:
            pair = (a_id, b_rows[b_i]["record_id"])
            if pair in true_pairs:
                true_reached.add(pair)
                if pair in fns:
                    fn_candidate_score[pair] = score
            if pair in fps:
                fp_score[pair] = score
    candidate_seconds = time.perf_counter() - candidate_started

    for item in fp_groups.pop("pending"):
        pair = (str(item["a_id"]), str(item["b_id"]))
        cause = classify_fp(item["a"], item["b"], fp_score.get(pair, 0.0), b_use_count[pair[1]])
        item["cosine"] = fp_score.get(pair, 0.0)
        item["priority"] = float(item["cosine"])
        fp_groups[cause].append(item)
    fn_groups: dict[str, list[dict[str, object]]] = defaultdict(list)
    for a_id, b_id in fns:
        a, b = a_by_id[a_id], b_by_id[b_id]
        score = fn_candidate_score.get((a_id, b_id))
        cause = classify_fn(a, b, score)
        fn_groups[cause].append({
            "a_id": a_id,
            "b_id": b_id,
            "a": a,
            "b": b,
            "cosine": score if score is not None else 0.0,
            "priority": -(score if score is not None else 0.0),
        })

    selected_fp = select_balanced(fp_groups, min(args.example_count, len(fps)))
    selected_fn = select_balanced(fn_groups, min(args.example_count, len(fns)))
    lines: list[str] = []
    lines.append("# Baseline error analysis")
    lines.append("")
    lines.append("This report uses the committed baseline output `matches_baseline.csv` and evaluates only A IDs present in `sample_key.csv`. A pre-threshold query at cosine 0.0 was used to separate candidate-generation misses from scorer/threshold misses.")
    lines.append("")
    lines.append("## Summary")
    lines.append("")
    lines.append(f"- Sample A IDs: {len(sample_a_ids)}; true pairs: {len(true_pairs)}; baseline predictions: {len(predicted)}; FP: {len(fps)}; FN: {len(fns)}.")
    lines.append(f"- Candidate-generation recall: {len(true_reached)}/{len(true_pairs)} = {len(true_reached) / len(true_pairs):.4f}; true pairs never reaching the scorer: {len(true_pairs - true_reached)} ({len(true_pairs - true_reached) / len(true_pairs):.4f}).")
    lines.append(f"- Candidate query: {shared_pairs:,} shared-name pairs over {len(sample_a_ids):,} sampled A rows; {no_candidate_a} sampled A rows had no shared candidate; elapsed {candidate_seconds:.2f}s.")
    lines.append("")
    lines.append("## Cause groups and general fixes")
    lines.append("")
    lines.append("| Error | Cause | Count | General fix |")
    lines.append("|---|---|---:|---|")
    for label, groups in (("FP", fp_groups), ("FN", fn_groups)):
        for cause in sorted(groups):
            title, fix = CAUSE_FIXES[cause]
            lines.append(f"| {label} | {title} (`{cause}`) | {len(groups[cause])} | {fix} |")
    lines.append("")

    def add_examples(title: str, examples: list[dict[str, object]]) -> None:
        lines.append(f"## {title} ({len(examples)} examples)")
        lines.append("")
        lines.append("| # | A ID | B ID | cosine | A name | B name | jurisdiction | city | year | name shape |")
        lines.append("|---:|---|---|---:|---|---|---|---|---|---|")
        for number, item in enumerate(examples, 1):
            a, b = item["a"], item["b"]
            _, _, agreements, conflicts = present_agreements(a, b)
            fields = ";".join(agreements) + (" / conflict:" + ";".join(conflicts) if conflicts else "")
            lines.append("| " + " | ".join([
                str(number), fmt(item["a_id"]), fmt(item["b_id"]), f"{float(item['cosine']):.4f}",
                fmt(a["name"]), fmt(b["name"]), fields or "-", fmt(a["city"] or b["city"]),
                f"{year(a['incorporated'])}/{year(b['incorporated'])}" if year(a['incorporated']) or year(b['incorporated']) else "-",
                token_shape(a["name"], b["name"]),
            ]) + "|")
        lines.append("")
        for cause in sorted({classify_fp(i["a"], i["b"], float(i["cosine"]), b_use_count[(str(i["b_id"]))]) for i in examples} if title.startswith("False positives") else {classify_fn(i["a"], i["b"], fn_candidate_score.get((str(i["a_id"]), str(i["b_id"])))) for i in examples}):
            _, fix = CAUSE_FIXES[cause]
            lines.append(f"- `{cause}`: {fix}")
        lines.append("")

    add_examples("False positives — 50 sampled baseline predictions", selected_fp)
    add_examples("False negatives — 50 sampled true pairs", selected_fn)
    lines.append("## Interpretation")
    lines.append("")
    lines.append("The candidate-recall number is an upper bound for this baseline's scorer: every true pair absent from the pre-threshold character index is an unavoidable FN until another blocking route is added. For reached pairs, the remaining FNs are caused by the fixed cosine decision threshold or weak name evidence. The proposed fixes are intentionally model/blocking changes that generalize across records, not row-specific exceptions.")
    lines.append("")
    lines.append(f"Diagnostic wall time: {time.perf_counter() - started:.2f}s.")
    args.report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    profile = {
        "sample_a_rows": len(sample_a_ids), "true_pairs": len(true_pairs), "false_positive": len(fps),
        "false_negative": len(fns), "candidate_recall": len(true_reached) / len(true_pairs),
        "true_pairs_not_candidates": len(true_pairs - true_reached), "shared_pairs": shared_pairs,
        "no_candidate_a": no_candidate_a, "candidate_seconds": candidate_seconds,
        "fp_causes": {k: len(v) for k, v in sorted(fp_groups.items())},
        "fn_causes": {k: len(v) for k, v in sorted(fn_groups.items())},
    }
    args.profile.write_text(json.dumps(profile, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(profile, indent=2, sort_keys=True))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("a_csv", type=Path)
    parser.add_argument("b_csv", type=Path)
    parser.add_argument("baseline_csv", type=Path)
    parser.add_argument("key_csv", type=Path)
    parser.add_argument("--report", type=Path, default=Path("ERROR_ANALYSIS.md"))
    parser.add_argument("--profile", type=Path, default=Path("error_analysis_profile.json"))
    parser.add_argument("--example-count", type=int, default=50)
    args = parser.parse_args()
    try:
        run(args)
    except (OSError, PermissionError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
