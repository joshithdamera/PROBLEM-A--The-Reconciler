"""Threshold scoring for the baseline."""

from __future__ import annotations

from .candidates import CandidateResult


def select_by_threshold(candidates: list[CandidateResult], threshold: float) -> list[CandidateResult]:
    return [candidate for candidate in candidates if candidate.cosine >= threshold]
