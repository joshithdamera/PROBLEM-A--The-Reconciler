"""Pair features for the leakage-safe normalized name views."""

from __future__ import annotations

import numpy as np

from .features import FEATURE_NAMES, make_feature_matrix
from .normalize_variants import NameVariants


EXTRA_FEATURE_NAMES = [
    "suffix_exact",
    "abbreviation_exact",
    "acronym_exact",
    "transliterated_exact",
    "suffix_token_jaccard",
    "abbreviation_token_jaccard",
    "transliterated_token_jaccard",
    "acronym_length_ratio",
    "transliterated_cosine",
]


def _jaccard(left: str, right: str) -> float:
    a, b = set(left.split()), set(right.split())
    union = a | b
    return len(a & b) / len(union) if union else 0.0


def make_variant_feature_matrix(
    a_rows: list[dict[str, str]],
    b_rows: list[dict[str, str]],
    a_variants: list[NameVariants],
    b_variants: list[NameVariants],
    candidates: list[tuple[int, int, float, float]],
    include_views: tuple[str, ...],
) -> np.ndarray:
    """Append only the requested view features to the existing feature set."""
    base_candidates = [(a_i, b_i, base_cosine) for a_i, b_i, base_cosine, _ in candidates]
    base = make_feature_matrix(a_rows, b_rows, base_candidates)
    extras = np.zeros((len(candidates), len(EXTRA_FEATURE_NAMES)), dtype=np.float64)
    for index, (a_i, b_i, _, translit_cosine) in enumerate(candidates):
        a, b = a_variants[a_i], b_variants[b_i]
        values = {
            "suffix_exact": float(bool(a.suffix_stripped) and a.suffix_stripped == b.suffix_stripped),
            "abbreviation_exact": float(bool(a.abbreviation_expanded) and a.abbreviation_expanded == b.abbreviation_expanded),
            "acronym_exact": float(bool(a.acronym) and a.acronym == b.acronym),
            "transliterated_exact": float(bool(a.transliterated) and a.transliterated == b.transliterated),
            "suffix_token_jaccard": _jaccard(a.suffix_stripped, b.suffix_stripped),
            "abbreviation_token_jaccard": _jaccard(a.abbreviation_expanded, b.abbreviation_expanded),
            "transliterated_token_jaccard": _jaccard(a.transliterated, b.transliterated),
            "acronym_length_ratio": (min(len(a.acronym), len(b.acronym)) / max(len(a.acronym), len(b.acronym), 1)),
            "transliterated_cosine": translit_cosine,
        }
        for column, name in enumerate(EXTRA_FEATURE_NAMES):
            if name in include_views:
                extras[index, column] = values[name]
    selected_names = [name for name in EXTRA_FEATURE_NAMES if name in include_views]
    # Keep the returned matrix and feature-name order aligned without relying
    # on callers to know the internal extra-column layout.
    return np.column_stack(
        [base[:, column] for column in range(base.shape[1])]
        + [extras[:, EXTRA_FEATURE_NAMES.index(name)] for name in selected_names]
    )


def variant_feature_names(include_views: tuple[str, ...]) -> list[str]:
    return list(FEATURE_NAMES) + [name for name in EXTRA_FEATURE_NAMES if name in include_views]
