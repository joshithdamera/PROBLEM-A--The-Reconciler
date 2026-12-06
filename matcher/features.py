"""Baseline pair features."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PairFeature:
    a_index: int
    b_index: int
    cosine: float


def make_features(a_index: int, b_index: int, cosine: float) -> PairFeature:
    """Keep the baseline feature surface explicit for later model upgrades."""
    return PairFeature(a_index=a_index, b_index=b_index, cosine=cosine)
