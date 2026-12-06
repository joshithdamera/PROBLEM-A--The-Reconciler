#!/usr/bin/env python3
"""Exploratory analysis for the offline company entity-resolution task.

This script intentionally does not generate candidate matches or predictions.
It profiles the two registers, analyzes the supplied sample key, compares
true-pair and random-pair field agreement, and writes a Markdown report.

Usage:
    python3 eda.py --a register_a.csv --b register_b.csv \
        --key sample_key.csv --out EDA_REPORT.md

The implementation uses only the Python standard library so it can be run
offline on a clean machine.
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import statistics
import sys
import unicodedata
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path

from evaluation_guard import assert_dev_key

REGISTER_FIELDS = [
    "record_id",
    "name",
    "jurisdiction",
    "city",
    "address_line",
    "incorporated",
    "registry_ref",
]
KEY_FIELDS = ["a_record_id", "b_record_id"]

LEGAL_SUFFIXES = {
    "ag",
    "bv",
    "co",
    "company",
    "corp",
    "corporation",
    "gmbh",
    "inc",
    "incorporated",
    "limited",
    "llc",
    "ltd",
    "plc",
    "pte",
    "private",
    "sa",
    "sarl",
    "spa",
}

ABBREVIATIONS = {
    "agcy",
    "assn",
    "bros",
    "co",
    "corp",
    "dept",
    "eng",
    "intl",
    "ind",
    "inds",
    "info",
    "mfg",
    "mgmt",
    "svc",
    "svcs",
    "tech",
    "univ",
}

ABBREVIATION_EXPANSIONS = {
    "assn": "association",
    "bros": "brothers",
    "co": "company",
    "corp": "corporation",
    "intl": "international",
    "ind": "industry",
    "inds": "industries",
    "mfg": "manufacturing",
    "mgmt": "management",
    "svc": "service",
    "svcs": "services",
    "tech": "technology",
    "univ": "university",
}

MONTHS = {
    "jan": 1,
    "january": 1,
    "feb": 2,
    "february": 2,
    "mar": 3,
    "march": 3,
    "apr": 4,
    "april": 4,
    "may": 5,
    "jun": 6,
    "june": 6,
    "jul": 7,
    "july": 7,
    "aug": 8,
    "august": 8,
    "sep": 9,
    "sept": 9,
    "september": 9,
    "oct": 10,
    "october": 10,
    "nov": 11,
    "november": 11,
    "dec": 12,
    "december": 12,
}


def read_csv(path: Path, expected_fields: list[str]) -> list[dict[str, str]]:
    if expected_fields == KEY_FIELDS:
        assert_dev_key(path, purpose="EDA")
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames or []
        missing = [field for field in expected_fields if field not in fields]
        if missing:
            raise ValueError(f"{path}: missing columns {missing}; found {fields}")
        rows = []
        for row in reader:
            rows.append({field: (row.get(field) or "").strip() for field in fields})
        return rows


def pct(n: int | float, d: int | float) -> str:
    return "n/a" if not d else f"{100.0 * n / d:.1f}%"


def fmt_num(n: int | float) -> str:
    if isinstance(n, float):
        return f"{n:,.2f}"
    return f"{n:,}"


def strip_accents(value: str) -> str:
    decomposed = unicodedata.normalize("NFKD", value)
    return "".join(char for char in decomposed if not unicodedata.combining(char))


def compact_text(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip())


def name_tokens(value: str, accent_fold: bool = True) -> list[str]:
    if accent_fold:
        value = strip_accents(value)
    value = value.casefold().replace("&", " and ")
    return re.findall(r"[a-z0-9]+", value)


def name_alnum(value: str) -> str:
    return "".join(name_tokens(value))


def normalized_field(value: str) -> str:
    return " ".join(name_tokens(value))


def remove_suffixes(tokens: list[str]) -> list[str]:
    result = list(tokens)
    while result and result[-1] in LEGAL_SUFFIXES:
        result.pop()
    # Handle common two-token suffixes such as private limited.
    if len(result) >= 2 and result[-2:] == ["private", "limited"]:
        result = result[:-2]
    return result


def shape(value: str) -> str:
    """Small structural signature used for refs and broad value formats."""
    out = []
    for char in value:
        if char.isalpha():
            out.append("L")
        elif char.isdigit():
            out.append("D")
        elif char.isspace():
            out.append("_")
        else:
            out.append("P")
    return "".join(out)


def ref_format(value: str) -> str:
    if not value:
        return "missing"
    compact = re.sub(r"\s+", "", value)
    if re.fullmatch(r"[A-Za-z]+\d+", compact):
        letter_part = re.match(r"[A-Za-z]+", compact).group(0)
        digit_part = re.search(r"\d+", compact).group(0)
        return f"letters+digits ({len(letter_part)}L + {len(digit_part)}D)"
    if re.fullmatch(r"\d+", compact):
        return "digits only"
    if re.fullmatch(r"[A-Za-z]+", compact):
        return "letters only"
    return f"other shape {shape(value)}"


def ref_core(value: str) -> str:
    """Cross-file reference payload after removing alphabetic prefix."""
    return re.sub(r"^[A-Za-z]+", "", re.sub(r"\s+", "", value)).casefold()


def date_class(value: str) -> str:
    value = compact_text(value)
    if not value:
        return "missing"
    if re.fullmatch(r"\d{4}", value):
        return "year only (YYYY)"
    if re.fullmatch(r"\d{1,2}[/-]\d{1,2}[/-]\d{4}", value):
        sep = "/" if "/" in value else "-"
        return f"numeric day/month/year ({sep})"
    if re.fullmatch(r"\d{4}[/-]\d{1,2}[/-]\d{1,2}", value):
        sep = "/" if "/" in value else "-"
        return f"numeric year/month/day ({sep})"
    if re.fullmatch(r"\d{1,2}\s+[A-Za-z]{3,9}\s+\d{4}", value):
        return "text month (D Mon YYYY)"
    if re.fullmatch(r"[A-Za-z]{3,9}\s+\d{1,2},?\s+\d{4}", value):
        return "text month (Mon D YYYY)"
    return "other/nonstandard"


def extract_year(value: str) -> int | None:
    value = compact_text(value)
    if not value:
        return None
    match = re.fullmatch(r"\d{4}", value)
    if match:
        year = int(value)
        return year if 1800 <= year <= 2200 else None
    years = re.findall(r"(?<!\d)(?:18|19|20|21)\d{2}(?!\d)", value)
    return int(years[0]) if years else None


def field_present_agrees(a: str, b: str) -> tuple[bool, bool]:
    if not a or not b:
        return False, False
    return True, normalized_field(a) == normalized_field(b)


def tag_name_pair(a: str, b: str) -> set[str]:
    """Return overlapping, non-exclusive noise tags for a matched name pair."""
    tags: set[str] = set()
    a_tokens = name_tokens(a)
    b_tokens = name_tokens(b)
    a_raw_fold = a.casefold()
    b_raw_fold = b.casefold()
    a_clean = name_alnum(a)
    b_clean = name_alnum(b)

    if a and b and a != b and a.casefold() == b.casefold():
        tags.add("case")

    a_unaccented = strip_accents(a).casefold()
    b_unaccented = strip_accents(b).casefold()
    if a_unaccented == b_unaccented and a.casefold() != b.casefold() and any(ord(c) > 127 for c in a + b):
        tags.add("transliteration/accents")

    if a_tokens == b_tokens and a_raw_fold != b_raw_fold:
        # If the only visible difference is punctuation/spacing, keep it as a
        # punctuation tag. Case-only pairs have already been tagged separately.
        if re.sub(r"[^a-z0-9]", "", a_raw_fold) == re.sub(r"[^a-z0-9]", "", b_raw_fold):
            if a_raw_fold != b_raw_fold:
                tags.add("punctuation")

    a_core = remove_suffixes(a_tokens)
    b_core = remove_suffixes(b_tokens)
    if a_core == b_core and a_tokens != b_tokens:
        tags.add("legal suffixes")

    if a_tokens != b_tokens and Counter(a_tokens) == Counter(b_tokens):
        tags.add("word order")

    if a_tokens and b_tokens:
        a_expanded = [ABBREVIATION_EXPANSIONS.get(token.rstrip("."), token.rstrip(".")) for token in a_tokens]
        b_expanded = [ABBREVIATION_EXPANSIONS.get(token.rstrip("."), token.rstrip(".")) for token in b_tokens]
        has_abbrev = any(token.rstrip(".") in ABBREVIATIONS or "." in token for token in re.findall(r"\S+", a + " " + b))
        if has_abbrev and (a_expanded == b_expanded or set(a_expanded) == set(b_expanded) or len(set(a_tokens) & set(b_tokens)) >= max(1, min(len(a_tokens), len(b_tokens)) - 1)):
            tags.add("abbreviations")

    if a_tokens and b_tokens and set(a_tokens) != set(b_tokens):
        short, long = sorted((set(a_tokens), set(b_tokens)), key=len)
        difference = long - short
        if short and short.issubset(long) and difference and not difference.issubset(LEGAL_SUFFIXES):
            tags.add("dropped/added words")

    def initials(tokens: list[str]) -> str:
        return "".join(token[0] for token in tokens if token)

    a_initials = initials(a_tokens)
    b_initials = initials(b_tokens)
    a_set = set(a_tokens)
    b_set = set(b_tokens)
    if len(a_tokens) >= 2 and a_initials in b_set:
        tags.add("acronyms")
    if len(b_tokens) >= 2 and b_initials in a_set:
        tags.add("acronyms")

    if a_clean and b_clean and a_clean != b_clean:
        similarity = SequenceMatcher(None, a_clean, b_clean).ratio()
        common = len(set(a_tokens) & set(b_tokens))
        if similarity >= 0.82 and (common > 0 or min(len(a_clean), len(b_clean)) <= 18):
            # Avoid calling simple legal-suffix or word-order changes typos.
            if "legal suffixes" not in tags and "word order" not in tags and "dropped/added words" not in tags:
                tags.add("typos")

    # Keep a visible residual category for true pairs whose names are blank,
    # aliases, or changed in a way not covered by the named heuristics. This
    # prevents them from being silently reported as unchanged.
    if a_tokens != b_tokens and not tags:
        tags.add("other/unclassified name change")

    return tags


def quantile(values: list[int | float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(ordered[lower])
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def distribution(values: list[str], include_missing: bool = True) -> Counter[str]:
    counts = Counter(values)
    if not include_missing:
        counts.pop("", None)
    return counts


def total_variation(a: Counter[str], b: Counter[str]) -> float:
    keys = set(a) | set(b)
    na = sum(a.values()) or 1
    nb = sum(b.values()) or 1
    return 0.5 * sum(abs(a[k] / na - b[k] / nb) for k in keys)


def md_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(str(cell).replace("|", "\\|") for cell in row) + " |")
    return "\n".join(lines)


def sample_values(values: list[str], n: int = 3) -> str:
    nonempty = [compact_text(value) for value in values if value]
    return "; ".join(f"`{value}`" for value in nonempty[:n]) or "(none)"


def analyze_register(rows: list[dict[str, str]]) -> dict:
    result: dict = {"n": len(rows), "missing": {}, "unique": {}, "formats": {}}
    for field in REGISTER_FIELDS:
        values = [row.get(field, "") for row in rows]
        nonempty = [value for value in values if value]
        result["missing"][field] = len(values) - len(nonempty)
        result["unique"][field] = len(set(nonempty))
        if field == "incorporated":
            result["formats"][field] = Counter(date_class(value) for value in values)
        elif field == "registry_ref":
            result["formats"][field] = Counter(ref_format(value) for value in values)
        elif field == "jurisdiction":
            result["formats"][field] = Counter(
                "two uppercase letters" if re.fullmatch(r"[A-Z]{2}", value) else "other/nonstandard"
                for value in values
                if value
            )
        elif field == "name":
            feature_counts = Counter()
            for value in values:
                if not value:
                    continue
                if any(ord(char) > 127 for char in value):
                    feature_counts["non-ASCII"] += 1
                if bool(re.search(r"[^\w\s]", value, flags=re.UNICODE)):
                    feature_counts["punctuation"] += 1
                if len(name_tokens(value, accent_fold=False)) > 1:
                    feature_counts["multiword"] += 1
            result["formats"][field] = feature_counts
        else:
            result["formats"][field] = Counter(
                "non-ASCII" if any(ord(char) > 127 for char in value) else
                "contains digits" if any(char.isdigit() for char in value) else
                "contains punctuation" if bool(re.search(r"[^\w\s]", value, flags=re.UNICODE)) else
                "plain text"
                for value in values if value
            )
    return result


def duplicate_stats(rows: list[dict[str, str]]) -> dict:
    by_field = {}
    for field in REGISTER_FIELDS:
        counts = Counter(row.get(field, "") for row in rows if row.get(field, ""))
        by_field[field] = {
            "duplicate_values": sum(1 for count in counts.values() if count > 1),
            "rows_in_duplicate_values": sum(count for count in counts.values() if count > 1),
            "max_frequency": max(counts.values(), default=0),
        }
    exact_nonid = Counter(tuple(row.get(field, "") for field in REGISTER_FIELDS[1:]) for row in rows)
    identity = Counter(
        (normalized_field(row.get("name", "")), row.get("jurisdiction", "").casefold(), row.get("city", "").casefold(), extract_year(row.get("incorporated", "")))
        for row in rows
        if row.get("name", "")
    )
    return {
        "by_field": by_field,
        "exact_nonid_duplicate_groups": sum(1 for count in exact_nonid.values() if count > 1),
        "exact_nonid_duplicate_rows": sum(count for count in exact_nonid.values() if count > 1),
        "identity_duplicate_groups": sum(1 for count in identity.values() if count > 1),
        "identity_duplicate_rows": sum(count for count in identity.values() if count > 1),
    }


def format_distribution_table(analysis: dict, rows: list[dict[str, str]]) -> list[list[str]]:
    output = []
    n = analysis["n"]
    for field in REGISTER_FIELDS:
        counts = analysis["formats"][field]
        top = "; ".join(f"{key}: {fmt_num(value)} ({pct(value, n)})" for key, value in counts.most_common(6))
        output.append([
            field,
            fmt_num(analysis["missing"][field]),
            pct(analysis["missing"][field], n),
            fmt_num(analysis["unique"][field]),
            top or "(none)",
        ])
    return output


def name_length_stats(rows: list[dict[str, str]]) -> dict:
    char_lengths = [len(row.get("name", "")) for row in rows if row.get("name", "")]
    token_lengths = [len(name_tokens(row.get("name", ""), accent_fold=False)) for row in rows if row.get("name", "")]
    return {
        "n": len(char_lengths),
        "char_mean": statistics.mean(char_lengths) if char_lengths else None,
        "char_median": statistics.median(char_lengths) if char_lengths else None,
        "char_p10": quantile(char_lengths, 0.10),
        "char_p90": quantile(char_lengths, 0.90),
        "token_mean": statistics.mean(token_lengths) if token_lengths else None,
        "token_median": statistics.median(token_lengths) if token_lengths else None,
        "char_bins": Counter(
            "0" if length == 0 else "1-10" if length <= 10 else "11-20" if length <= 20 else "21-30" if length <= 30 else "31-40" if length <= 40 else "41+"
            for length in char_lengths
        ),
    }


def key_analysis(key_rows: list[dict[str, str]], a_by_id: dict[str, dict[str, str]], b_by_id: dict[str, dict[str, str]]) -> dict:
    a_to_bs: dict[str, list[str]] = defaultdict(list)
    b_to_as: dict[str, list[str]] = defaultdict(list)
    pair_counts = Counter()
    for row in key_rows:
        a_id = row.get("a_record_id", "")
        b_id = row.get("b_record_id", "")
        if not a_id:
            continue
        if b_id:
            a_to_bs[a_id].append(b_id)
            b_to_as[b_id].append(a_id)
            pair_counts[(a_id, b_id)] += 1

    sample_a_ids = {row.get("a_record_id", "") for row in key_rows if row.get("a_record_id", "")}
    unique_a_to_bs = {a_id: sorted(set(bs)) for a_id, bs in a_to_bs.items()}
    for a_id in sample_a_ids:
        unique_a_to_bs.setdefault(a_id, [])
    unique_b_to_as = {b_id: sorted(set(as_)) for b_id, as_ in b_to_as.items()}
    cardinality = Counter("0" if len(bs) == 0 else "1" if len(bs) == 1 else "2+" for bs in unique_a_to_bs.values())
    duplicate_key_pairs = {pair: count for pair, count in pair_counts.items() if count > 1}
    return {
        "key_rows": len(key_rows),
        "sample_a_ids": sample_a_ids,
        "a_to_bs": unique_a_to_bs,
        "b_to_as": unique_b_to_as,
        "cardinality": cardinality,
        "duplicate_key_pairs": duplicate_key_pairs,
        "matched_pairs": [(a_id, b_id) for a_id, bs in unique_a_to_bs.items() for b_id in bs if a_id in a_by_id and b_id in b_by_id],
        "sample_a_not_in_register": sorted(sample_a_ids - set(a_by_id)),
        "sample_b_not_in_register": sorted(set(unique_b_to_as) - set(b_by_id)),
    }


def compare_sample_to_population(sample_a_rows: list[dict[str, str]], all_a_rows: list[dict[str, str]]) -> dict:
    missing = {}
    for field in REGISTER_FIELDS[1:]:
        sample_missing = Counter(not row.get(field, "") for row in sample_a_rows)
        pop_missing = Counter(not row.get(field, "") for row in all_a_rows)
        missing[field] = {
            "sample_missing_pct": 100 * sample_missing[True] / len(sample_a_rows),
            "all_missing_pct": 100 * pop_missing[True] / len(all_a_rows),
            "gap_pp": 100 * (sample_missing[True] / len(sample_a_rows) - pop_missing[True] / len(all_a_rows)),
        }

    def values(rows: list[dict[str, str]], field: str) -> list[str]:
        return [row.get(field, "") or "(missing)" for row in rows]

    sample_jur = Counter(values(sample_a_rows, "jurisdiction"))
    all_jur = Counter(values(all_a_rows, "jurisdiction"))
    sample_lengths = name_length_stats(sample_a_rows)
    all_lengths = name_length_stats(all_a_rows)
    return {
        "missing": missing,
        "jurisdiction_sample": sample_jur,
        "jurisdiction_all": all_jur,
        "jurisdiction_tv": total_variation(sample_jur, all_jur),
        "sample_lengths": sample_lengths,
        "all_lengths": all_lengths,
        "length_tv": total_variation(sample_lengths["char_bins"], all_lengths["char_bins"]),
    }


def field_agreement(true_pairs: list[tuple[dict[str, str], dict[str, str]]], random_pairs: list[tuple[dict[str, str], dict[str, str]]]) -> list[dict[str, str | int | float]]:
    def measures(pairs: list[tuple[dict[str, str], dict[str, str]]], field: str) -> tuple[int, int, int]:
        both_present = 0
        agree = 0
        exact_or_format = 0
        for a_row, b_row in pairs:
            a = a_row.get(field, "")
            b = b_row.get(field, "")
            if field == "incorporated":
                a = extract_year(a)
                b = extract_year(b)
                if a is None or b is None:
                    continue
                both_present += 1
                agree += int(a == b)
                exact_or_format += int(a == b)
            elif field == "registry_ref":
                if not a or not b:
                    continue
                both_present += 1
                agree += int(ref_format(a) == ref_format(b))
                # The leading A/B prefix differs by design. Compare the
                # remaining payload separately from the structural format.
                exact_or_format += int(ref_core(a) == ref_core(b))
            else:
                if not a or not b:
                    continue
                both_present += 1
                agree += int(normalized_field(a) == normalized_field(b))
                exact_or_format += int(a.casefold() == b.casefold())
        return both_present, agree, exact_or_format

    out = []
    for field in ["jurisdiction", "city", "incorporated", "registry_ref"]:
        tp, ta, te = measures(true_pairs, field)
        rp, ra, re_ = measures(random_pairs, field)
        true_rate = ta / tp if tp else None
        random_rate = ra / rp if rp else None
        out.append({
            "field": field,
            "metric": "reference format" if field == "registry_ref" else "normalized value/year",
            "true_both_present": tp,
            "true_agree": ta,
            "true_rate": true_rate,
            "random_both_present": rp,
            "random_agree": ra,
            "random_rate": random_rate,
            "lift": true_rate / random_rate if true_rate is not None and random_rate else None,
            "true_exact_rate": te / tp if tp else None,
            "random_exact_rate": re_ / rp if rp else None,
        })
    return out


def make_random_pairs(matched_pairs: list[tuple[str, str]], a_by_id: dict[str, dict[str, str]], b_by_id: dict[str, dict[str, str]], a_to_bs: dict[str, list[str]]) -> list[tuple[dict[str, str], dict[str, str]]]:
    b_ids = sorted(b_by_id)
    result = []
    for index, (a_id, _true_b_id) in enumerate(matched_pairs):
        true_bs = set(a_to_bs.get(a_id, []))
        candidate_index = (index * 7919 + 104729) % len(b_ids)
        for offset in range(len(b_ids)):
            b_id = b_ids[(candidate_index + offset) % len(b_ids)]
            if b_id not in true_bs:
                result.append((a_by_id[a_id], b_by_id[b_id]))
                break
    return result


def render_report(
    a_path: Path,
    b_path: Path,
    key_path: Path,
    a_rows: list[dict[str, str]],
    b_rows: list[dict[str, str]],
    key_rows: list[dict[str, str]],
    a_analysis: dict,
    b_analysis: dict,
    a_dupes: dict,
    b_dupes: dict,
    key: dict,
    population: dict,
    agreements: list[dict],
) -> str:
    a_by_id = {row["record_id"]: row for row in a_rows}
    b_by_id = {row["record_id"]: row for row in b_rows}
    matched = key["matched_pairs"]
    examples = defaultdict(list)
    tag_counts = Counter()
    unchanged = 0
    for a_id, b_id in matched:
        tags = tag_name_pair(a_by_id[a_id].get("name", ""), b_by_id[b_id].get("name", ""))
        if not tags:
            unchanged += 1
        for tag in tags:
            tag_counts[tag] += 1
            if len(examples[tag]) < 30:
                examples[tag].append((a_id, b_id, a_by_id[a_id].get("name", ""), b_by_id[b_id].get("name", "")))

    report = []
    report.append("# Exploratory analysis of the company registers\n")
    report.append(f"Inputs: `{a_path.name}` ({fmt_num(len(a_rows))} rows), `{b_path.name}` ({fmt_num(len(b_rows))} rows), and `{key_path.name}` ({fmt_num(len(key_rows))} key rows). This is exploratory analysis only. No matcher or prediction output was built.\n")

    report.append("## 1. File shape, missingness, and value formats\n")
    report.append("Blank means an empty or whitespace-only CSV cell. Unique counts exclude blanks. Format percentages in the tables are shares of file rows, so the non-missing format rows sum to the non-missing share. Date classes are regex-based format classes, with year extraction used later for pair comparisons.\n")
    report.append("### Register A\n")
    report.append(md_table(["column", "missing", "missing %", "unique nonblank", "observed formats"], format_distribution_table(a_analysis, a_rows)))
    report.append("\n### Register B\n")
    report.append(md_table(["column", "missing", "missing %", "unique nonblank", "observed formats"], format_distribution_table(b_analysis, b_rows)))

    report.append("\n### Date format detail\n")
    date_rows = []
    for field_name, analysis in [("A.incorporated", a_analysis), ("B.incorporated", b_analysis)]:
        counts = analysis["formats"]["incorporated"]
        for category, count in counts.most_common():
            date_rows.append([field_name, category, fmt_num(count), pct(count, analysis["n"])])
    report.append(md_table(["file.column", "format class", "count", "% of file rows"], date_rows))

    report.append("\n### Representative raw values\n")
    representative_rows = []
    for label, rows in [("A", a_rows), ("B", b_rows)]:
        date_examples: dict[str, list[str]] = defaultdict(list)
        ref_examples: dict[str, list[str]] = defaultdict(list)
        for row in rows:
            date_value = row.get("incorporated", "")
            date_kind = date_class(date_value)
            if date_value and len(date_examples[date_kind]) < 3:
                date_examples[date_kind].append(date_value)
            ref_value = row.get("registry_ref", "")
            ref_kind = ref_format(ref_value)
            if ref_value and len(ref_examples[ref_kind]) < 3:
                ref_examples[ref_kind].append(ref_value)
        for kind, values in date_examples.items():
            representative_rows.append([f"{label}.incorporated", kind, "; ".join(f"`{value}`" for value in values)])
        for kind, values in ref_examples.items():
            representative_rows.append([f"{label}.registry_ref", kind, "; ".join(f"`{value}`" for value in values)])
    report.append(md_table(["field", "format class", "examples"], representative_rows))

    report.append("\n### Structural observations\n")
    for label, rows, analysis in [("A", a_rows, a_analysis), ("B", b_rows, b_analysis)]:
        name_lengths = name_length_stats(rows)
        report.append(
            f"- **{label}.name:** {pct(analysis['formats']['name'].get('non-ASCII', 0), len(rows) - analysis['missing']['name'])} non-ASCII, "
            f"{pct(analysis['formats']['name'].get('punctuation', 0), len(rows) - analysis['missing']['name'])} with punctuation, "
            f"median length {name_lengths['char_median']:.1f} characters and median {name_lengths['token_median']:.1f} tokens."
        )
    for label, analysis in [("A", a_analysis), ("B", b_analysis)]:
        report.append(f"- **{label}.registry_ref:** " + "; ".join(f"{key}: {fmt_num(value)}" for key, value in analysis["formats"]["registry_ref"].most_common()))
    report.append("")

    report.append("## 2. Name differences in the supplied matched pairs\n")
    report.append(f"The key contains {fmt_num(len(matched))} usable unique A-to-B pairs. Categories are **multi-label**: one pair can show more than one noise type, so category percentages do not sum to 100%. The denominator for each frequency is all usable matched pairs. The detectors are conservative heuristics based on tokenization, accent folding, suffix lists, abbreviation expansions, token order, acronym initials, and character similarity.\n")
    name_rows = []
    for tag in ["case", "legal suffixes", "abbreviations", "punctuation", "word order", "typos", "transliteration/accents", "dropped/added words", "acronyms", "other/unclassified name change"]:
        name_rows.append([tag, fmt_num(tag_counts[tag]), pct(tag_counts[tag], len(matched)), "yes" if len(examples[tag]) >= 30 else f"only {len(examples[tag])} available"])
    name_rows.append(["no detected name noise", fmt_num(unchanged), pct(unchanged, len(matched)), "not a noise category"])
    report.append(md_table(["category", "pairs tagged", "frequency", "30 examples?"], name_rows))
    report.append("\nExamples below are real sample-key pairs. Each line is `A id -> B id: A name` versus `B name`.\n")
    for tag in ["case", "legal suffixes", "abbreviations", "punctuation", "word order", "typos", "transliteration/accents", "dropped/added words", "acronyms", "other/unclassified name change"]:
        report.append(f"### {tag.capitalize()} ({fmt_num(tag_counts[tag])} pairs, {pct(tag_counts[tag], len(matched))})\n")
        if not examples[tag]:
            report.append("No examples were detected by this heuristic. This does not prove the category is absent; it may be represented by a different spelling pattern.\n")
        else:
            report.append("\n".join(f"- `{a_id}` -> `{b_id}`: `{a_name}` vs `{b_name}`" for a_id, b_id, a_name, b_name in examples[tag]))
            report.append("")
    report.append("The name detectors are intentionally descriptive rather than a matching recipe. In particular, `transliteration/accents` detects accent-foldable differences and will not capture every possible script transliteration.\n")

    report.append("## 3. Match cardinality and duplicate structure\n")
    sample_a_count = len(key["sample_a_ids"])
    cardinality_rows = []
    for category in ["0", "1", "2+"]:
        count = key["cardinality"][category]
        cardinality_rows.append([category, fmt_num(count), pct(count, sample_a_count)])
    report.append(f"The sample key has {fmt_num(key['key_rows'])} data rows and {fmt_num(sample_a_count)} unique A IDs. Cardinality uses unique nonblank B IDs per A ID, so repeated identical key rows do not inflate the count.\n")
    report.append(md_table(["distinct B matches for an A", "A rows", "% of sample A"], cardinality_rows))
    report.append("")
    report.append(md_table(["direction", "distinct IDs with duplicates", "rows in duplicate groups", "max frequency"], [
        ["A register record_id", fmt_num(a_dupes["by_field"]["record_id"]["duplicate_values"]), fmt_num(a_dupes["by_field"]["record_id"]["rows_in_duplicate_values"]), fmt_num(a_dupes["by_field"]["record_id"]["max_frequency"])],
        ["B register record_id", fmt_num(b_dupes["by_field"]["record_id"]["duplicate_values"]), fmt_num(b_dupes["by_field"]["record_id"]["rows_in_duplicate_values"]), fmt_num(b_dupes["by_field"]["record_id"]["max_frequency"])],
        ["sample-key B matched to 2+ A IDs", fmt_num(sum(1 for values in key["b_to_as"].values() if len(values) > 1)), fmt_num(sum(len(values) for values in key["b_to_as"].values() if len(values) > 1)), fmt_num(max((len(values) for values in key["b_to_as"].values()), default=0))],
        ["sample-key A matched to 2+ B IDs", fmt_num(sum(1 for values in key["a_to_bs"].values() if len(values) > 1)), fmt_num(sum(len(values) for values in key["a_to_bs"].values() if len(values) > 1)), fmt_num(max((len(values) for values in key["a_to_bs"].values()), default=0))],
    ]))
    report.append(f"\nExact duplicate non-ID rows: A has {fmt_num(a_dupes['exact_nonid_duplicate_groups'])} duplicate groups covering {fmt_num(a_dupes['exact_nonid_duplicate_rows'])} rows; B has {fmt_num(b_dupes['exact_nonid_duplicate_groups'])} groups covering {fmt_num(b_dupes['exact_nonid_duplicate_rows'])} rows. A coarse duplicate identity of normalized name, jurisdiction, city, and incorporated year occurs in {fmt_num(a_dupes['identity_duplicate_groups'])} A groups and {fmt_num(b_dupes['identity_duplicate_groups'])} B groups.\n")
    report.append(f"The supplied key reuses a B record across multiple A records in {fmt_num(sum(1 for values in key['b_to_as'].values() if len(values) > 1))} B groups. Therefore the labeled relationship is {'not strictly one-to-one' if any(len(values) > 1 for values in key['b_to_as'].values()) or any(len(values) > 1 for values in key['a_to_bs'].values()) else 'one-to-one in this sample'}.\n")
    if key["duplicate_key_pairs"]:
        report.append(f"Repeated identical A-B rows in sample_key: {fmt_num(len(key['duplicate_key_pairs']))} pair(s), with {fmt_num(sum(key['duplicate_key_pairs'].values()))} total repeated rows beyond the first.\n")
    if key["sample_a_not_in_register"] or key["sample_b_not_in_register"]:
        report.append(f"Integrity warnings: {fmt_num(len(key['sample_a_not_in_register']))} sample A IDs are absent from register A and {fmt_num(len(key['sample_b_not_in_register']))} sample B IDs are absent from register B.\n")

    report.append("## 4. Is the sample A population plausibly representative?\n")
    report.append(f"There are {fmt_num(sample_a_count)} unique sample A IDs. Of these, {fmt_num(key['cardinality']['0'])} have no nonblank B match in the supplied key, or {pct(key['cardinality']['0'], sample_a_count)}. This is a no-match rate within the provided sample, not a claim about all 50,000 A rows.\n")
    report.append("### Missingness comparison\n")
    missing_rows = []
    for field, values in population["missing"].items():
        missing_rows.append([field, f"{values['sample_missing_pct']:.1f}%", f"{values['all_missing_pct']:.1f}%", f"{values['gap_pp']:+.1f} pp"])
    report.append(md_table(["A field", "sample missing", "all A missing", "sample minus all"], missing_rows))
    report.append("\n### Jurisdiction comparison\n")
    jur_keys = sorted(set(population["jurisdiction_sample"]) | set(population["jurisdiction_all"]), key=lambda item: (-population["jurisdiction_all"][item], item))
    jur_rows = []
    for value in jur_keys:
        jur_rows.append([value, fmt_num(population["jurisdiction_sample"][value]), pct(population["jurisdiction_sample"][value], sample_a_count), fmt_num(population["jurisdiction_all"][value]), pct(population["jurisdiction_all"][value], len(a_rows))])
    report.append(md_table(["jurisdiction", "sample n", "sample %", "all A n", "all A %"], jur_rows))
    report.append(f"\nJurisdiction total-variation distance is {population['jurisdiction_tv']:.3f}; this is half the sum of absolute percentage-share differences across jurisdictions, including missing.\n")
    report.append("### Name-length comparison\n")
    sl = population["sample_lengths"]
    al = population["all_lengths"]
    report.append(md_table(["measure", "sample A", "all A"], [
        ["nonblank names", fmt_num(sl["n"]), fmt_num(al["n"])],
        ["mean characters", f"{sl['char_mean']:.2f}", f"{al['char_mean']:.2f}"],
        ["median characters", f"{sl['char_median']:.2f}", f"{al['char_median']:.2f}"],
        ["P10 characters", f"{sl['char_p10']:.2f}", f"{al['char_p10']:.2f}"],
        ["P90 characters", f"{sl['char_p90']:.2f}", f"{al['char_p90']:.2f}"],
        ["mean tokens", f"{sl['token_mean']:.2f}", f"{al['token_mean']:.2f}"],
        ["median tokens", f"{sl['token_median']:.2f}", f"{al['token_median']:.2f}"],
    ]))
    length_bins = sorted(set(sl["char_bins"]) | set(al["char_bins"]), key=lambda value: ["0", "1-10", "11-20", "21-30", "31-40", "41+"].index(value))
    report.append("\nName character-length bins:\n")
    report.append(md_table(["length bin", "sample n", "sample %", "all A n", "all A %"], [[bin_name, fmt_num(sl["char_bins"][bin_name]), pct(sl["char_bins"][bin_name], sl["n"]), fmt_num(al["char_bins"][bin_name]), pct(al["char_bins"][bin_name], al["n"])] for bin_name in length_bins]))
    report.append(f"\nName-length-bin total-variation distance is {population['length_tv']:.3f}. These comparisons describe similarity or skew; they cannot establish that the sample was randomly selected.\n")

    report.append("## 5. Field information in true versus random pairs\n")
    report.append("For each usable true sample-key pair, one deterministic random B row was paired with the same A row, excluding all labeled B matches for that A. Agreement is measured only where both values are present. Jurisdiction and city use case/space/accent-normalized text; incorporated uses extracted year; registry_ref `agree` compares structural format, while `true exact/core` compares the numeric payload after removing the file-specific leading A/B prefix.\n")
    agree_rows = []
    for row in agreements:
        true_rate = "n/a" if row["true_rate"] is None else f"{100 * row['true_rate']:.1f}%"
        random_rate = "n/a" if row["random_rate"] is None else f"{100 * row['random_rate']:.1f}%"
        lift = "n/a" if row["lift"] is None else f"{row['lift']:.1f}x"
        true_exact = "n/a" if row["true_exact_rate"] is None else f"{100 * row['true_exact_rate']:.1f}%"
        random_exact = "n/a" if row["random_exact_rate"] is None else f"{100 * row['random_exact_rate']:.1f}%"
        agree_rows.append([row["field"], row["metric"], fmt_num(row["true_both_present"]), true_rate, fmt_num(row["random_both_present"]), random_rate, lift, true_exact, random_exact])
    report.append(md_table(["field", "agree metric", "true both present", "true agree", "random both present", "random agree", "agreement lift", "true exact/core", "random exact/core"], agree_rows))
    report.append("\nA high lift indicates a potentially useful verification signal when present. A low both-present count indicates that the field cannot support many records. This analysis does not select matching thresholds.\n")

    report.append("## Risks when generalizing to an unseen file pair\n")
    risks = [
        "The sample key is only a partial labeled sample. Its no-match rate, duplicate structure, and noise frequencies may not represent the hidden evaluation population.",
        "The sample may be distributionally skewed by jurisdiction, missingness, or name length. Even small percentage gaps can matter for rare jurisdictions and rare formatting patterns.",
        "Name noise categories overlap, and the heuristic labels are not exhaustive. Unseen abbreviations, reordered legal names, multilingual scripts, transliterations, OCR-like errors, and compound-word changes may be missed.",
        "Accent folding is not full transliteration. Names written in different scripts may not become comparable through Unicode normalization alone.",
        "Legal suffixes are jurisdiction-specific and can be meaningful in some contexts. Stripping or treating them as interchangeable can create collisions.",
        "Duplicate or near-duplicate records inside either register can make the relationship genuinely one-to-many or many-to-one. The sample key shows whether this issue exists only in the visible sample, not how it behaves in the hidden files.",
        "Missing jurisdiction, city, incorporated year, address, and registry_ref values reduce the coverage of field agreement signals and may differ between the visible and hidden data.",
        "Registry references differ between files, so structural format agreement is weaker than exact identifier agreement and may be common by chance.",
        "Dates contain multiple formats and year-only values. Extracted-year agreement ignores month/day conflicts and malformed dates, which could matter for a production decision.",
        "Random-pair agreement is a baseline, not an estimate of the hardest non-match pairs. Near-duplicate companies may agree on several fields by chance.",
        "The EDA uses deterministic heuristics and does not yet test runtime, candidate volume, or score calibration. Any later matcher must be checked against the 90-second single-core constraint and offline requirements.",
    ]
    report.extend(f"- {risk}" for risk in risks)
    report.append("\n## Reproducibility\n")
    report.append("Run `python3 eda.py --a register_a.csv --b register_b.csv --key sample_key.csv --out EDA_REPORT.md`. The script uses only the Python standard library, a fixed deterministic random-pair construction, and no network access.\n")
    return "\n".join(report) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a", type=Path, default=Path("register_a.csv"))
    parser.add_argument("--b", type=Path, default=Path("register_b.csv"))
    parser.add_argument("--key", type=Path, default=Path("sample_key.csv"))
    parser.add_argument("--out", type=Path, default=Path("EDA_REPORT.md"))
    args = parser.parse_args()

    try:
        a_rows = read_csv(args.a, REGISTER_FIELDS)
        b_rows = read_csv(args.b, REGISTER_FIELDS)
        key_rows = read_csv(args.key, KEY_FIELDS)
    except (OSError, PermissionError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    a_by_id = {row["record_id"]: row for row in a_rows}
    b_by_id = {row["record_id"]: row for row in b_rows}
    if len(a_by_id) != len(a_rows) or len(b_by_id) != len(b_rows):
        print("Warning: duplicate record_id values detected; pair analysis uses the last row for an ID.")

    a_analysis = analyze_register(a_rows)
    b_analysis = analyze_register(b_rows)
    a_dupes = duplicate_stats(a_rows)
    b_dupes = duplicate_stats(b_rows)
    key = key_analysis(key_rows, a_by_id, b_by_id)
    sample_a_rows = [a_by_id[a_id] for a_id in sorted(key["sample_a_ids"]) if a_id in a_by_id]
    population = compare_sample_to_population(sample_a_rows, a_rows)

    true_pair_rows = [(a_by_id[a_id], b_by_id[b_id]) for a_id, b_id in key["matched_pairs"]]
    random_pair_rows = make_random_pairs(key["matched_pairs"], a_by_id, b_by_id, key["a_to_bs"])
    agreements = field_agreement(true_pair_rows, random_pair_rows)

    report = render_report(args.a, args.b, args.key, a_rows, b_rows, key_rows, a_analysis, b_analysis, a_dupes, b_dupes, key, population, agreements)
    args.out.write_text(report, encoding="utf-8")
    print(f"Wrote {args.out} ({len(report):,} characters)")
    print(f"Registers: A={len(a_rows):,}, B={len(b_rows):,}; sample A={len(key['sample_a_ids']):,}; usable true pairs={len(key['matched_pairs']):,}")
    print(f"Sample A cardinality: 0={key['cardinality']['0']:,}, 1={key['cardinality']['1']:,}, 2+={key['cardinality']['2+']:,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
