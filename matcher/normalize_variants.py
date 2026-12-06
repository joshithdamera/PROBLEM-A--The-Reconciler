"""Leakage-safe multi-view company-name normalization.

The conservative full-name normalizer remains unchanged. This module adds
whose learned token equivalences are fitted from training positive pairs only.
Generic legal-form groups are deliberately small fallbacks for jurisdictions
not represented in the training positives.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass

from .transliterate import transliterate


SPACE_RE = re.compile(r"\s+")
TOKEN_RE = re.compile(r"[^\w]+", flags=re.UNICODE)

# Canonical labels are deliberately semantic and are used only for a variant
# view; the full form never deletes or rewrites these tokens.
GENERIC_EQUIVALENCE_GROUPS: tuple[tuple[str, ...], ...] = (
    ("limited", "ltd", "ltda"),
    ("incorporated", "inc", "incorp"),
    ("corporation", "corp"),
    ("company", "co"),
    ("private", "pvt"),
    ("sociedad anonima", "sa"),
    ("societe anonyme", "sa"),
    ("sociedade anonima", "sa"),
    ("gesellschaft mit beschrankter haftung", "gmbh"),
    ("public limited company", "plc"),
    ("limited liability company", "llc"),
    ("société anonyme", "sa"),
    ("société à responsabilité limitée", "sarl"),
    ("société par actions simplifiée", "sas"),
    ("naamloze vennootschap", "nv"),
    ("besloten vennootschap", "bv"),
    ("kabushiki kaisha", "kk"),
    ("private limited", "pvt ltd"),
    ("pte limited", "pte ltd"),
)

# These are only used for trailing suffix removal, never for full-name views.
GENERIC_SUFFIX_PHRASES: tuple[tuple[str, ...], ...] = (
    ("limited",), ("ltd",), ("ltda",), ("incorporated",), ("inc",),
    ("corporation",), ("corp",), ("company",), ("co",), ("llc",),
    ("limited", "liability", "company"), ("plc",), ("gmbh",), ("ag",),
    ("sa",), ("sarl",), ("sas",), ("sasu",), ("spa",), ("bv",), ("nv",),
    ("pte", "ltd"), ("pte", "limited"), ("pvt", "ltd"), ("private", "limited"),
    ("kk",), ("oy",), ("oyj",), ("as",), ("ab",), ("aps",), ("eurl",),
    ("fze",), ("fzc",), ("fzco",), ("jsc",), ("ltda",),
    ("sociedad", "anonima"), ("societe", "anonyme"), ("sociedade", "anonima"),
    ("gesellschaft", "mit", "beschrankter", "haftung"),
)


def _fold(value: str) -> str:
    value = unicodedata.normalize("NFKC", value or "").casefold()
    decomposed = unicodedata.normalize("NFKD", value)
    return "".join(char for char in decomposed if not unicodedata.combining(char))


def _tokens(value: str, translit: bool = False) -> list[str]:
    if translit:
        value = transliterate(value)
    value = _fold(value).replace("&", " and ")
    return [token for token in TOKEN_RE.sub(" ", value).split() if token]


def _merge_abbreviation_sequences(tokens: list[str]) -> list[str]:
    """Merge punctuation-separated legal abbreviations without deleting data."""
    merges = {
        ("s", "a"): "sa", ("s", "p", "a"): "spa", ("s", "a", "s"): "sas",
        ("p", "t", "e"): "pte", ("p", "v", "t"): "pvt", ("l", "t", "d"): "ltd",
        ("l", "l", "c"): "llc", ("n", "v"): "nv", ("b", "v"): "bv",
        ("g", "m", "b", "h"): "gmbh", ("k", "k"): "kk",
    }
    result: list[str] = []
    index = 0
    while index < len(tokens):
        found = False
        for phrase, replacement in sorted(merges.items(), key=lambda item: -len(item[0])):
            if tuple(tokens[index : index + len(phrase)]) == phrase:
                result.append(replacement)
                index += len(phrase)
                found = True
                break
        if not found:
            result.append(tokens[index])
            index += 1
    return result


def _generic_token_map() -> dict[str, str]:
    mapping: dict[str, str] = {}
    for group in GENERIC_EQUIVALENCE_GROUPS:
        canonical = _tokens(group[0])[0] if len(_tokens(group[0])) == 1 else "_".join(_tokens(group[0]))
        for value in group:
            value_tokens = _merge_abbreviation_sequences(_tokens(value))
            if len(value_tokens) == 1:
                mapping[value_tokens[0]] = canonical
    return mapping


GENERIC_TOKEN_MAP = _generic_token_map()
GENERIC_SUFFIX_TOKENS = {
    token
    for phrase in GENERIC_SUFFIX_PHRASES
    for token in phrase
}


@dataclass(frozen=True)
class LearnedRules:
    token_to_canonical: dict[str, str]
    learned_pairs: tuple[tuple[str, str, int], ...]
    suffix_tokens: frozenset[str]
    positive_pairs: int


@dataclass(frozen=True)
class NameVariants:
    full: str
    suffix_stripped: str
    abbreviation_expanded: str
    acronym: str
    transliterated: str


def rules_to_dict(rules: LearnedRules) -> dict[str, object]:
    return {
        "token_to_canonical": dict(sorted(rules.token_to_canonical.items())),
        "learned_pairs": [list(item) for item in rules.learned_pairs],
        "suffix_tokens": sorted(rules.suffix_tokens),
        "positive_pairs": rules.positive_pairs,
    }


def rules_from_dict(value: dict[str, object]) -> LearnedRules:
    return LearnedRules(
        token_to_canonical={str(key): str(item) for key, item in dict(value.get("token_to_canonical", {})).items()},
        learned_pairs=tuple(
            (str(item[0]), str(item[1]), int(item[2]))
            for item in value.get("learned_pairs", [])
        ),
        suffix_tokens=frozenset(str(item) for item in value.get("suffix_tokens", [])),
        positive_pairs=int(value.get("positive_pairs", 0)),
    )


def _union_find_groups(pairs: list[tuple[str, str]]) -> dict[str, set[str]]:
    parent: dict[str, str] = {}

    def find(value: str) -> str:
        parent.setdefault(value, value)
        if parent[value] != value:
            parent[value] = find(parent[value])
        return parent[value]

    def union(left: str, right: str) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    for left, right in pairs:
        union(left, right)
    groups: dict[str, set[str]] = defaultdict(set)
    for token in parent:
        groups[find(token)].add(token)
    return groups


def learn_rules(positive_pairs: list[tuple[str, str]]) -> LearnedRules:
    """Learn conservative token equivalences from positive name pairs only."""
    pair_counts: Counter[tuple[str, str]] = Counter()
    left_counts: Counter[str] = Counter()
    right_counts: Counter[str] = Counter()
    left_tail: Counter[str] = Counter()
    right_tail: Counter[str] = Counter()
    for left_name, right_name in positive_pairs:
        left = _merge_abbreviation_sequences(_tokens(left_name))
        right = _merge_abbreviation_sequences(_tokens(right_name))
        left_set, right_set = set(left), set(right)
        for token in left_set - right_set:
            left_counts[token] += 1
            if token in left[-2:]:
                left_tail[token] += 1
        for token in right_set - left_set:
            right_counts[token] += 1
            if token in right[-2:]:
                right_tail[token] += 1
        for left_token in left_set - right_set:
            for right_token in right_set - left_set:
                if len(left_token) > 1 and len(right_token) > 1:
                    pair_counts[(left_token, right_token)] += 1

    minimum_support = max(5, int(0.01 * max(1, len(positive_pairs))))
    accepted: list[tuple[str, str, int]] = []
    for (left, right), support in pair_counts.items():
        denominator = max(1, min(left_counts[left], right_counts[right]))
        if support < minimum_support or support / denominator < 0.70:
            continue
        left_values = sorted((count for (a, _), count in pair_counts.items() if a == left), reverse=True)
        right_values = sorted((count for (_, b), count in pair_counts.items() if b == right), reverse=True)
        # Reject ambiguous one-to-many correspondences such as a token that
        # is observed against two equally common translations, while allowing
        # a strong dominant mapping with a small amount of unrelated noise.
        left_second = left_values[1] if len(left_values) > 1 else 0
        right_second = right_values[1] if len(right_values) > 1 else 0
        if left_second and support < 1.25 * left_second:
            continue
        if right_second and support < 1.25 * right_second:
            continue
        accepted.append((left, right, support))

    components = _union_find_groups([(left, right) for left, right, _ in accepted])
    token_to_canonical: dict[str, str] = dict(GENERIC_TOKEN_MAP)
    for members in components.values():
        generic = sorted({GENERIC_TOKEN_MAP[token] for token in members if token in GENERIC_TOKEN_MAP})
        canonical = generic[0] if generic else sorted(members, key=lambda value: (len(value), value))[0]
        for token in members:
            token_to_canonical[token] = canonical

    suffix_tokens = set(GENERIC_SUFFIX_TOKENS)
    for token in token_to_canonical:
        total = left_counts[token] + right_counts[token]
        tail = left_tail[token] + right_tail[token]
        if total and tail / total >= 0.60:
            suffix_tokens.add(token)
    return LearnedRules(
        token_to_canonical=token_to_canonical,
        learned_pairs=tuple(sorted(accepted, key=lambda item: (-item[2], item[0], item[1]))),
        suffix_tokens=frozenset(suffix_tokens),
        positive_pairs=len(positive_pairs),
    )


def _canonical_tokens(value: str, rules: LearnedRules, translit: bool = False) -> list[str]:
    tokens = _merge_abbreviation_sequences(_tokens(value, translit=translit))
    return [rules.token_to_canonical.get(token, token) for token in tokens]


def _strip_suffix(tokens: list[str], suffix_tokens: frozenset[str]) -> list[str]:
    result = list(tokens)
    while result and result[-1] in suffix_tokens:
        result.pop()
    return result


def variants(value: str, rules: LearnedRules) -> NameVariants:
    full_tokens = _merge_abbreviation_sequences(_tokens(value))
    expanded_tokens = _canonical_tokens(value, rules)
    suffix_tokens = _strip_suffix(full_tokens, rules.suffix_tokens)
    translit_tokens = _canonical_tokens(value, rules, translit=True)
    return NameVariants(
        full=" ".join(full_tokens),
        suffix_stripped=" ".join(suffix_tokens),
        abbreviation_expanded=" ".join(expanded_tokens),
        acronym="".join(token[0] for token in expanded_tokens if token),
        transliterated=" ".join(translit_tokens),
    )


def variant_rows(rows: list[dict[str, str]], rules: LearnedRules) -> list[NameVariants]:
    return [variants(row.get("name", ""), rules) for row in rows]
