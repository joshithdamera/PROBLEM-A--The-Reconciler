"""Pair features shared by the baseline diagnostics and learned scorer."""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from .normalize import normalize_name


@dataclass(frozen=True)
class PairFeature:
    a_index: int
    b_index: int
    cosine: float


def make_features(a_index: int, b_index: int, cosine: float) -> PairFeature:
    """Keep the baseline feature surface explicit for later model upgrades."""
    return PairFeature(a_index=a_index, b_index=b_index, cosine=cosine)


@dataclass(frozen=True)
class PreparedRow:
    name: str
    tokens: frozenset[str]
    fields: tuple[str, ...]
    years: tuple[str, ...]


YEAR_RE = re.compile(r"(?:18|19|20)\d{2}")
FEATURE_NAMES = [
    "cosine",
    "cosine_squared",
    "name_exact",
    "token_jaccard",
    "token_containment",
    "token_count_gap",
    "name_length_ratio",
    "jurisdiction_agree",
    "jurisdiction_conflict",
    "jurisdiction_missing",
    "city_agree",
    "city_conflict",
    "city_missing",
    "year_agree",
    "year_conflict",
    "year_missing",
    "registry_agree",
    "registry_conflict",
    "registry_missing",
    "address_agree",
    "address_conflict",
    "address_missing",
]


def _year(value: str) -> str:
    match = YEAR_RE.search(value or "")
    return match.group(0) if match else ""


def _compact(value: str) -> str:
    return "".join((value or "").casefold().split())


def _field_features(a: str, b: str) -> tuple[float, float, float]:
    av, bv = _compact(a), _compact(b)
    if not av or not bv:
        return 0.0, 0.0, 1.0
    if av == bv:
        return 1.0, 0.0, 0.0
    return 0.0, 1.0, 0.0


def prepare_rows(rows: list[dict[str, str]]) -> list[PreparedRow]:
    prepared = []
    for row in rows:
        name = normalize_name(row.get("name", ""))
        fields = tuple(_compact(row.get(field, "")) for field in ("jurisdiction", "city", "registry_ref", "address_line"))
        years = (_year(row.get("incorporated", "")),)
        prepared.append(PreparedRow(name, frozenset(name.split()), fields, years))
    return prepared


def _prepared_field_features(a: str, b: str) -> tuple[float, float, float]:
    if not a or not b:
        return 0.0, 0.0, 1.0
    if a == b:
        return 1.0, 0.0, 0.0
    return 0.0, 1.0, 0.0


def prepared_pair_feature_vector(a: PreparedRow, b: PreparedRow, cosine: float) -> np.ndarray:
    at, bt = a.tokens, b.tokens
    union = at | bt
    intersection = at & bt
    token_jaccard = len(intersection) / len(union) if union else 0.0
    token_containment = len(intersection) / min(len(at), len(bt)) if at and bt else 0.0
    max_len = max(len(a.name), len(b.name), 1)
    values = [cosine, cosine * cosine, float(bool(a.name) and a.name == b.name), token_jaccard,
              token_containment, float(abs(len(at) - len(bt))), min(len(a.name), len(b.name)) / max_len]
    ja, jc, jm = _prepared_field_features(a.fields[0], b.fields[0])
    ca, cc, cm = _prepared_field_features(a.fields[1], b.fields[1])
    ya, yc, ym = _prepared_field_features(a.years[0], b.years[0])
    ra, rc, rm = _prepared_field_features(a.fields[2], b.fields[2])
    aa, ac, am = _prepared_field_features(a.fields[3], b.fields[3])
    values.extend((ja, jc, jm, ca, cc, cm, ya, yc, ym, ra, rc, rm, aa, ac, am))
    return np.asarray(values, dtype=np.float64)


def pair_feature_vector(a: dict[str, str], b: dict[str, str], cosine: float) -> np.ndarray:
    """Return missing-aware numeric features for one candidate pair."""
    an, bn = normalize_name(a.get("name", "")), normalize_name(b.get("name", ""))
    at, bt = set(an.split()), set(bn.split())
    union = at | bt
    intersection = at & bt
    token_jaccard = len(intersection) / len(union) if union else 0.0
    token_containment = len(intersection) / min(len(at), len(bt)) if at and bt else 0.0
    max_len = max(len(an), len(bn), 1)
    name_length_ratio = min(len(an), len(bn)) / max_len
    ja, jc, jm = _field_features(a.get("jurisdiction", ""), b.get("jurisdiction", ""))
    ca, cc, cm = _field_features(a.get("city", ""), b.get("city", ""))
    ya, yc, ym = _field_features(_year(a.get("incorporated", "")), _year(b.get("incorporated", "")))
    ra, rc, rm = _field_features(a.get("registry_ref", ""), b.get("registry_ref", ""))
    aa, ac, am = _field_features(a.get("address_line", ""), b.get("address_line", ""))
    return np.asarray([
        cosine,
        cosine * cosine,
        float(bool(an) and an == bn),
        token_jaccard,
        token_containment,
        float(abs(len(at) - len(bt))),
        name_length_ratio,
        ja, jc, jm,
        ca, cc, cm,
        ya, yc, ym,
        ra, rc, rm,
        aa, ac, am,
    ], dtype=np.float64)


def make_feature_matrix(
    a_rows: list[dict[str, str]],
    b_rows: list[dict[str, str]],
    candidates: list[tuple[int, int, float]],
) -> np.ndarray:
    prepared_a = prepare_rows(a_rows)
    prepared_b = prepare_rows(b_rows)
    matrix = np.empty((len(candidates), len(FEATURE_NAMES)), dtype=np.float64)
    for row, (a_index, b_index, cosine) in enumerate(candidates):
        matrix[row] = prepared_pair_feature_vector(prepared_a[a_index], prepared_b[b_index], cosine)
    return matrix
