"""Bounded retrieval helpers for normalized name variants."""

from __future__ import annotations

import time
from collections import defaultdict

from .candidates import CandidateResult, CharTfidfIndex, top_char_candidates
from .normalize_variants import NameVariants


def exact_variant_candidates(
    a_variants: list[NameVariants],
    b_variants: list[NameVariants],
    views: tuple[str, ...],
    max_bucket: int = 100,
) -> tuple[set[tuple[int, int]], dict[str, float]]:
    """Return bounded exact-key candidates for the requested variant views."""
    started = time.perf_counter()
    pairs: set[tuple[int, int]] = set()
    used_buckets = 0
    skipped_buckets = 0
    for view in views:
        index: dict[str, list[int]] = defaultdict(list)
        for b_index, row in enumerate(b_variants):
            key = getattr(row, view)
            if key:
                index[key].append(b_index)
        for a_index, row in enumerate(a_variants):
            key = getattr(row, view)
            if not key:
                continue
            postings = index.get(key, ())
            if len(postings) > max_bucket:
                skipped_buckets += 1
                continue
            if postings:
                used_buckets += 1
                pairs.update((a_index, b_index) for b_index in postings)
    return pairs, {
        "candidate_count": float(len(pairs)),
        "used_buckets": float(used_buckets),
        "skipped_buckets": float(skipped_buckets),
        "elapsed_seconds": time.perf_counter() - started,
    }


def transliteration_candidates(
    a_variants: list[NameVariants],
    b_variants: list[NameVariants],
    top_k: int = 20,
    max_query_terms: int = 8,
) -> tuple[list[CandidateResult], dict[str, float]]:
    """Retrieve bounded char-TF-IDF neighbors over the transliterated view."""
    started = time.perf_counter()
    index = CharTfidfIndex(min_n=3, max_n=5, max_df_ratio=0.02)
    index.fit([row.transliterated for row in b_variants])
    candidates, profile = top_char_candidates(
        [row.transliterated for row in a_variants],
        index,
        top_k=top_k,
        max_query_terms=max_query_terms,
    )
    profile.update({"elapsed_seconds": time.perf_counter() - started, "top_k": float(top_k)})
    return candidates, profile
