"""Bounded experimental candidate routes; production routing is unchanged."""

from __future__ import annotations

import math
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass

from matcher.candidates import CharTfidfIndex
from matcher.normalize import normalize_name


YEAR_RE = re.compile(r"(?:18|19|20)\d{2}")
REF_ALNUM_RE = re.compile(r"[^a-z0-9]+")
REF_LEADING_ALPHA_RE = re.compile(r"^[a-z]+")


def _year(value: str) -> str:
    match = YEAR_RE.search(value or "")
    return match.group(0) if match else ""


@dataclass
class RouteResult:
    name: str
    pairs: set[tuple[int, int]]
    elapsed_seconds: float
    profile: dict[str, object]


def _field(value: str) -> str:
    return " ".join((value or "").casefold().split())


def _first_prefix(row: dict[str, str], width: int = 3) -> str:
    tokens = normalize_name(row.get("name", "")).split()
    return tokens[0][:width] if tokens and len(tokens[0]) >= 2 else ""


def _block_key(row: dict[str, str], kind: str) -> tuple[str, ...] | None:
    jurisdiction = _field(row.get("jurisdiction", ""))
    city = _field(row.get("city", ""))
    year = _year(row.get("incorporated", ""))
    prefix = _first_prefix(row)
    if kind == "jurisdiction_city":
        values = (jurisdiction, city)
    elif kind == "jurisdiction_year":
        values = (jurisdiction, year)
    elif kind == "jurisdiction_prefix":
        values = (jurisdiction, prefix)
    elif kind == "empty_jurisdiction_city_year":
        if jurisdiction:
            return None
        values = (city, year)
    else:
        raise ValueError(f"unknown block kind: {kind}")
    return values if all(values) else None


def relaxed_block_route(
    a_rows: list[dict[str, str]],
    b_rows: list[dict[str, str]],
    kind: str,
    max_block_size: int = 500,
) -> RouteResult:
    started = time.perf_counter()
    index: dict[tuple[str, ...], list[int]] = defaultdict(list)
    for b_index, row in enumerate(b_rows):
        key = _block_key(row, kind)
        if key is not None:
            index[key].append(b_index)
    pairs: set[tuple[int, int]] = set()
    used = skipped = 0
    for a_index, row in enumerate(a_rows):
        key = _block_key(row, kind)
        values = index.get(key, ()) if key is not None else ()
        if not values:
            continue
        if len(values) > max_block_size:
            skipped += 1
            continue
        used += 1
        pairs.update((a_index, b_index) for b_index in values)
    return RouteResult(
        name=kind,
        pairs=pairs,
        elapsed_seconds=time.perf_counter() - started,
        profile={"block_count": len(index), "used_a_blocks": used, "skipped_large_a_blocks": skipped, "max_block_size": max_block_size},
    )


class RareTokenIndex:
    def __init__(self, posting_cap: int = 250, max_query_tokens: int = 8, max_candidates: int = 250):
        self.posting_cap = posting_cap
        self.max_query_tokens = max_query_tokens
        self.max_candidates = max_candidates
        self.idf: dict[str, float] = {}
        self.postings: dict[str, list[int]] = {}

    def fit(self, b_rows: list[dict[str, str]]) -> None:
        document_frequency: Counter[str] = Counter()
        token_rows: list[set[str]] = []
        for row in b_rows:
            tokens = set(normalize_name(row.get("name", "")).split())
            token_rows.append(tokens)
            document_frequency.update(tokens)
        n_documents = max(1, len(b_rows))
        self.idf = {
            token: math.log((1.0 + n_documents) / (1.0 + df)) + 1.0
            for token, df in document_frequency.items()
        }
        postings: dict[str, list[int]] = defaultdict(list)
        for b_index, tokens in enumerate(token_rows):
            for token in tokens:
                if document_frequency[token] <= self.posting_cap:
                    postings[token].append(b_index)
        self.postings = dict(postings)

    def query(self, name: str) -> list[int]:
        tokens = [token for token in set(normalize_name(name).split()) if token in self.postings]
        tokens.sort(key=lambda token: (-self.idf[token], token))
        tokens = tokens[: self.max_query_tokens]
        scores: dict[int, float] = defaultdict(float)
        for token in tokens:
            weight = self.idf[token]
            for b_index in self.postings[token]:
                scores[b_index] += weight * weight
        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
        return [b_index for b_index, _ in ranked[: self.max_candidates]]


def rare_token_route(
    a_rows: list[dict[str, str]],
    b_rows: list[dict[str, str]],
    posting_cap: int = 250,
    max_query_tokens: int = 8,
    max_candidates: int = 250,
) -> RouteResult:
    started = time.perf_counter()
    index = RareTokenIndex(posting_cap, max_query_tokens, max_candidates)
    fit_started = time.perf_counter()
    index.fit(b_rows)
    fit_seconds = time.perf_counter() - fit_started
    pairs: set[tuple[int, int]] = set()
    nonempty = 0
    for a_index, row in enumerate(a_rows):
        values = index.query(row.get("name", ""))
        if values:
            nonempty += 1
        pairs.update((a_index, b_index) for b_index in values)
    return RouteResult(
        name="rare_token",
        pairs=pairs,
        elapsed_seconds=time.perf_counter() - started,
        profile={
            "fit_seconds": fit_seconds,
            "posting_cap": posting_cap,
            "max_query_tokens": max_query_tokens,
            "max_candidates_per_a": max_candidates,
            "indexed_tokens": len(index.postings),
            "nonempty_a_queries": nonempty,
        },
    )


def learn_registry_relation(
    a_rows: list[dict[str, str]],
    b_rows: list[dict[str, str]],
    truth: set[tuple[str, str]],
) -> dict[str, object] | None:
    a_by_id = {row["record_id"]: row for row in a_rows}
    b_by_id = {row["record_id"]: row for row in b_rows}

    transforms = {
        "normalized_exact": lambda value: REF_ALNUM_RE.sub("", (value or "").casefold()),
        "strip_leading_letters": lambda value: REF_LEADING_ALPHA_RE.sub("", REF_ALNUM_RE.sub("", (value or "").casefold())),
        "digits_only": lambda value: "".join(char for char in (value or "") if char.isdigit()),
    }
    evaluations = []
    for name, transform in transforms.items():
        support = agreement = 0
        for a_id, b_id in truth:
            if a_id not in a_by_id or b_id not in b_by_id:
                continue
            a_ref = transform(a_by_id[a_id].get("registry_ref", ""))
            b_ref = transform(b_by_id[b_id].get("registry_ref", ""))
            if a_ref and b_ref:
                support += 1
                agreement += a_ref == b_ref
        rate = agreement / support if support else 0.0
        evaluations.append((rate, support, name))
    rate, support, name = max(evaluations, key=lambda item: (item[0], item[1], item[2]))
    if support < 20 or rate < 0.95:
        return {"enabled": False, "reason": "no supported high-precision cross-file relation", "evaluations": evaluations}
    return {"enabled": True, "transform": name, "support": support, "agreement": rate, "evaluations": evaluations}


def registry_route(
    a_rows: list[dict[str, str]],
    b_rows: list[dict[str, str]],
    truth: set[tuple[str, str]],
    max_postings: int = 100,
) -> RouteResult:
    started = time.perf_counter()
    relation = learn_registry_relation(a_rows, b_rows, truth)
    if not relation or not relation.get("enabled"):
        return RouteResult("registry_ref", set(), time.perf_counter() - started, {"relation": relation})
    transform_name = str(relation["transform"])
    transform = {
        "normalized_exact": lambda value: REF_ALNUM_RE.sub("", (value or "").casefold()),
        "strip_leading_letters": lambda value: REF_LEADING_ALPHA_RE.sub("", REF_ALNUM_RE.sub("", (value or "").casefold())),
        "digits_only": lambda value: "".join(char for char in (value or "") if char.isdigit()),
    }[transform_name]
    b_index: dict[str, list[int]] = defaultdict(list)
    for b_index_value, row in enumerate(b_rows):
        key = transform(row.get("registry_ref", ""))
        if key:
            b_index[key].append(b_index_value)
    pairs: set[tuple[int, int]] = set()
    skipped = 0
    for a_index, row in enumerate(a_rows):
        values = b_index.get(transform(row.get("registry_ref", "")), ())
        if len(values) > max_postings:
            skipped += 1
            continue
        pairs.update((a_index, b_index_value) for b_index_value in values)
    profile = {"relation": relation, "b_keys": len(b_index), "max_postings": max_postings, "skipped_large_a_postings": skipped}
    return RouteResult("registry_ref", pairs, time.perf_counter() - started, profile)


def adaptive_topk_route(
    a_rows: list[dict[str, str]],
    index: CharTfidfIndex,
    low_score_threshold: float = 0.85,
    expanded_top_k: int = 100,
    max_query_terms: int = 8,
) -> RouteResult:
    started = time.perf_counter()
    pairs: set[tuple[int, int]] = set()
    expanded = 0
    best_scores: list[float] = []
    for a_index, row in enumerate(a_rows):
        name = normalize_name(row.get("name", ""))
        best = index.query_topk(name, top_k=1, max_terms=max_query_terms)
        best_score = best[0][1] if best else 0.0
        best_scores.append(best_score)
        if best_score >= low_score_threshold:
            continue
        expanded += 1
        pairs.update((a_index, b_index) for b_index, _ in index.query_topk(name, expanded_top_k, max_terms=max_query_terms))
    return RouteResult(
        name="adaptive_topk",
        pairs=pairs,
        elapsed_seconds=time.perf_counter() - started,
        profile={"low_score_threshold": low_score_threshold, "expanded_top_k": expanded_top_k, "expanded_a_rows": expanded, "best_score_min": min(best_scores or [0.0]), "best_score_mean": sum(best_scores) / len(best_scores) if best_scores else 0.0},
    )
