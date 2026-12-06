"""Text normalization and sparse character n-gram utilities for the baseline."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter


SPACE_RE = re.compile(r"\s+")


def fold_accents(value: str) -> str:
    decomposed = unicodedata.normalize("NFKD", value)
    return "".join(char for char in decomposed if not unicodedata.combining(char))


def normalize_name(value: str) -> str:
    """Return a conservative baseline name form.

    The baseline deliberately does not remove legal suffixes or expand
    abbreviations. Those transformations belong in the later approved
    improvements; removing them here would make this baseline harder to
    measure honestly.
    """
    if not value:
        return ""
    value = unicodedata.normalize("NFKC", value).casefold()
    value = fold_accents(value)
    value = value.replace("&", " and ")
    value = re.sub(r"[^\w]+", " ", value, flags=re.UNICODE)
    return SPACE_RE.sub(" ", value).strip()


def char_ngrams(value: str, min_n: int = 3, max_n: int = 5) -> Counter[str]:
    """Create boundary-aware character n-grams from a normalized name."""
    if not value:
        return Counter()
    padded = f"^{value}$"
    grams: Counter[str] = Counter()
    for n in range(min_n, max_n + 1):
        if len(padded) < n:
            continue
        for start in range(len(padded) - n + 1):
            grams[padded[start : start + n]] += 1
    return grams


def normalize_rows(rows: list[dict[str, str]]) -> list[str]:
    return [normalize_name(row.get("name", "")) for row in rows]
