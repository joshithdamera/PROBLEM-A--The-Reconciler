"""Candidate-set context features for many-to-many entity resolution."""

from __future__ import annotations

from collections import defaultdict

import numpy as np


CONTEXT_FEATURE_NAMES = [
    "a_score_margin_to_next",
    "b_score_margin_to_next",
    "b_candidate_count_log",
    "b_near_duplicate_cluster_log",
    "a_rank_reciprocal",
    "b_rank_reciprocal",
]


def make_candidate_context_features(
    candidates: list[tuple[int, int, float, float]],
    scores: np.ndarray,
    b_normalized_names: list[str],
) -> np.ndarray:
    """Compute candidate competition features from scores only.

    Scores must be produced by a model trained without validation labels.  No
    assignment or suppression is performed: every candidate retains its own
    feature row, including legitimate one-to-many matches.
    """
    if len(candidates) != len(scores):
        raise ValueError("candidate and score lengths differ")
    by_a: dict[int, list[int]] = defaultdict(list)
    by_b: dict[int, list[int]] = defaultdict(list)
    cluster_sizes: dict[str, int] = defaultdict(int)
    for b_index, name in enumerate(b_normalized_names):
        if name:
            cluster_sizes[name] += 1
    for row, (a_index, b_index, _, _) in enumerate(candidates):
        by_a[a_index].append(row)
        by_b[b_index].append(row)

    a_margin = np.zeros(len(candidates), dtype=np.float64)
    a_reciprocal = np.zeros(len(candidates), dtype=np.float64)
    b_margin = np.zeros(len(candidates), dtype=np.float64)
    b_reciprocal = np.zeros(len(candidates), dtype=np.float64)
    b_counts = np.zeros(len(candidates), dtype=np.float64)
    for rows in by_a.values():
        ordered = sorted(rows, key=lambda item: (-float(scores[item]), candidates[item][1], item))
        best = float(scores[ordered[0]])
        second = float(scores[ordered[1]]) if len(ordered) > 1 else 0.0
        for rank, row in enumerate(ordered, start=1):
            a_margin[row] = float(scores[row]) - (second if rank == 1 else best)
            a_reciprocal[row] = 1.0 / rank
    for b_index, rows in by_b.items():
        ordered = sorted(rows, key=lambda item: (-float(scores[item]), candidates[item][0], item))
        best = float(scores[ordered[0]])
        second = float(scores[ordered[1]]) if len(ordered) > 1 else 0.0
        for rank, row in enumerate(ordered, start=1):
            b_margin[row] = float(scores[row]) - (second if rank == 1 else best)
            b_reciprocal[row] = 1.0 / rank
            b_counts[row] = len(rows)

    result = np.column_stack(
        [
            a_margin,
            b_margin,
            np.log1p(b_counts),
            np.asarray([np.log1p(cluster_sizes.get(b_normalized_names[b_index], 0)) for _, b_index, _, _ in candidates]),
            a_reciprocal,
            b_reciprocal,
        ]
    )
    return result


def relative_select(
    candidates: list[tuple[int, int, float, float]],
    scores: np.ndarray,
    absolute_threshold: float = 0.970,
    delta: float = 0.020,
) -> np.ndarray:
    """Select candidates close to each A row's best score.

    The best score must still clear the established absolute floor.  This
    avoids converting entirely weak/unmatched A rows into predictions while
    allowing multiple near-tied candidates for an A row.
    """
    best: dict[int, float] = {}
    for row, (a_index, _, _, _) in enumerate(candidates):
        best[a_index] = max(best.get(a_index, 0.0), float(scores[row]))
    return np.asarray(
        [
            best[a_index] >= absolute_threshold and float(scores[row]) >= best[a_index] - delta
            for row, (a_index, _, _, _) in enumerate(candidates)
        ],
        dtype=bool,
    )
