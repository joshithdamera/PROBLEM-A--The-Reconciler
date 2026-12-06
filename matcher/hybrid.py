"""Bounded hybrid candidate generation for the learned scorer."""

from __future__ import annotations

import re
from collections import defaultdict

from .candidates import CandidateResult, CharTfidfIndex, top_char_candidates
from .normalize import normalize_name


YEAR_RE = re.compile(r"(?:18|19|20)\d{2}")


def _year(value: str) -> str:
    match = YEAR_RE.search(value or "")
    return match.group(0) if match else ""


def _key(row: dict[str, str], fields: tuple[str, ...]) -> tuple[str, ...] | None:
    values = []
    for field in fields:
        value = _year(row.get("incorporated", "")) if field == "year" else (row.get(field, "") or "").casefold().strip()
        if not value:
            return None
        values.append(value)
    return tuple(values)


def hybrid_candidates(
    a_rows: list[dict[str, str]],
    b_rows: list[dict[str, str]],
    index: CharTfidfIndex,
    top_k: int = 100,
    max_query_terms: int | None = 12,
) -> tuple[list[CandidateResult], dict[str, float]]:
    """Union bounded char retrieval with exact, multi-field blocks.

    Blocks use only equality of observed fields; they are candidate routes, not
    acceptance rules. The scorer decides whether a generated pair is a match.
    """
    char_candidates, profile = top_char_candidates(
        [normalize_name(row.get("name", "")) for row in a_rows], index, top_k, max_query_terms
    )
    pair_scores = {(item.a_index, item.b_index): item.cosine for item in char_candidates}
    block_fields = (
        ("jurisdiction", "city", "year"),
    )
    indexes: dict[tuple[str, ...], dict[tuple[str, ...], list[int]]] = {}
    for fields in block_fields:
        block: dict[tuple[str, ...], list[int]] = defaultdict(list)
        for b_index, row in enumerate(b_rows):
            key = _key(row, fields)
            if key is not None:
                block[key].append(b_index)
        indexes[fields] = block
    for a_index, row in enumerate(a_rows):
        for fields, block in indexes.items():
            key = _key(row, fields)
            if key is None:
                continue
            for b_index in block.get(key, ()):
                pair_scores.setdefault((a_index, b_index), 0.0)
    candidates = [CandidateResult(a_i, b_i, cosine) for (a_i, b_i), cosine in pair_scores.items()]
    profile["structured_candidate_count"] = float(len(candidates) - len(char_candidates))
    profile["candidate_count"] = float(len(candidates))
    profile["block_route_count"] = float(len(block_fields))
    profile["max_query_terms"] = float(max_query_terms or 0)
    return candidates, profile
