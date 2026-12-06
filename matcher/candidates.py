"""Sparse character TF-IDF candidate generation for the baseline."""

from __future__ import annotations

import math
import time
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np

from .normalize import char_ngrams


@dataclass
class CandidateResult:
    a_index: int
    b_index: int
    cosine: float


class CharTfidfIndex:
    """An inverted sparse TF-IDF index using only Python and NumPy.

    Each posting stores a B row index and its normalized TF-IDF weight. Query
    scoring accumulates sparse dot products only for B rows sharing at least
    one character n-gram with the A name.
    """

    def __init__(self, min_n: int = 3, max_n: int = 5, max_df_ratio: float = 0.10):
        self.min_n = min_n
        self.max_n = max_n
        self.max_df_ratio = max_df_ratio
        self.n_documents = 0
        self.idf: dict[str, float] = {}
        self.postings: dict[str, list[tuple[int, float]]] = {}
        self.posting_ids: dict[str, np.ndarray] = {}
        self.posting_weights: dict[str, np.ndarray] = {}
        self.document_norms: np.ndarray | None = None

    def fit(self, normalized_names: list[str]) -> None:
        self.n_documents = len(normalized_names)
        document_frequencies: Counter[str] = Counter()
        term_counts: list[Counter[str]] = []
        for name in normalized_names:
            counts = char_ngrams(name, self.min_n, self.max_n)
            term_counts.append(counts)
            document_frequencies.update(counts.keys())

        n_docs = max(1, self.n_documents)
        max_df = max(1, int(self.max_df_ratio * n_docs))
        self.idf = {
            gram: math.log((1.0 + n_docs) / (1.0 + df)) + 1.0
            for gram, df in document_frequencies.items()
            if df <= max_df
        }
        posting_lists: dict[str, list[tuple[int, float]]] = defaultdict(list)
        norms = np.zeros(self.n_documents, dtype=np.float64)
        for b_index, counts in enumerate(term_counts):
            weighted: dict[str, float] = {}
            for gram, count in counts.items():
                if gram not in self.idf:
                    continue
                weight = (1.0 + math.log(count)) * self.idf[gram]
                weighted[gram] = weight
                norms[b_index] += weight * weight
            norm = math.sqrt(norms[b_index])
            if norm:
                for gram, weight in weighted.items():
                    posting_lists[gram].append((b_index, weight / norm))
        self.postings = dict(posting_lists)
        self.posting_ids = {
            gram: np.asarray([item[0] for item in values], dtype=np.int32)
            for gram, values in self.postings.items()
        }
        self.posting_weights = {
            gram: np.asarray([item[1] for item in values], dtype=np.float64)
            for gram, values in self.postings.items()
        }
        self.document_norms = norms

    def query(self, name: str, threshold: float = 0.0) -> list[tuple[int, float]]:
        counts = char_ngrams(name, self.min_n, self.max_n)
        if not counts:
            return []
        weighted = {
            gram: (1.0 + math.log(count)) * self.idf[gram]
            for gram, count in counts.items()
            if gram in self.idf
        }
        query_norm = math.sqrt(sum(weight * weight for weight in weighted.values()))
        if not query_norm:
            return []
        scores: dict[int, float] = {}
        for gram, weight in weighted.items():
            query_weight = weight / query_norm
            for b_index, b_weight in self.postings.get(gram, ()):
                scores[b_index] = scores.get(b_index, 0.0) + query_weight * b_weight
        if threshold <= 0:
            return list(scores.items())
        return [(b_index, score) for b_index, score in scores.items() if score >= threshold]

    def query_topk(self, name: str, top_k: int, max_terms: int | None = None) -> list[tuple[int, float]]:
        """Vectorized bounded query used when only the best neighbors matter."""
        counts = char_ngrams(name, self.min_n, self.max_n)
        if not counts:
            return []
        weighted = {
            gram: (1.0 + math.log(count)) * self.idf[gram]
            for gram, count in counts.items()
            if gram in self.idf
        }
        query_norm = math.sqrt(sum(weight * weight for weight in weighted.values()))
        if not query_norm:
            return []
        terms = list(weighted.items())
        if max_terms is not None and len(terms) > max_terms:
            terms.sort(key=lambda item: len(self.posting_ids.get(item[0], ())))
            terms = terms[:max_terms]
        id_parts = []
        value_parts = []
        for gram, weight in terms:
            ids = self.posting_ids.get(gram)
            if ids is not None:
                id_parts.append(ids)
                value_parts.append((weight / query_norm) * self.posting_weights[gram])
        if not id_parts:
            return []
        all_ids = np.concatenate(id_parts)
        all_values = np.concatenate(value_parts)
        nonzero, inverse = np.unique(all_ids, return_inverse=True)
        scores = np.bincount(inverse, weights=all_values)
        if len(nonzero) > top_k:
            keep = np.argpartition(scores, -top_k)[-top_k:]
            nonzero = nonzero[keep]
            scores = scores[keep]
        return [(int(b_index), float(score)) for b_index, score in zip(nonzero, scores)]


def generate_char_candidates(
    a_names: list[str],
    index: CharTfidfIndex,
    threshold: float,
) -> tuple[list[CandidateResult], dict[str, float]]:
    """Generate all sparse char-TF-IDF pairs above threshold."""
    started = time.perf_counter()
    candidates: list[CandidateResult] = []
    nonempty_queries = 0
    shared_pair_count = 0
    for a_index, name in enumerate(a_names):
        matches = index.query(name, threshold=threshold)
        if name:
            nonempty_queries += 1
        shared_pair_count += len(matches)
        candidates.extend(
            CandidateResult(a_index=a_index, b_index=b_index, cosine=score)
            for b_index, score in matches
        )
    elapsed = time.perf_counter() - started
    return candidates, {
        "query_count": float(len(a_names)),
        "nonempty_query_count": float(nonempty_queries),
        "candidate_count": float(len(candidates)),
        "query_shared_pair_count": float(shared_pair_count),
        "elapsed_seconds": elapsed,
    }


def top_char_candidates(
    a_names: list[str],
    index: CharTfidfIndex,
    top_k: int = 100,
    max_query_terms: int | None = None,
) -> tuple[list[CandidateResult], dict[str, float]]:
    """Keep only the top-k shared-name candidates per A row.

    This is the bounded retrieval route used by the learned scorer. The
    baseline deliberately keeps every pair above its decision threshold.
    """
    started = time.perf_counter()
    candidates: list[CandidateResult] = []
    shared_pair_count = 0
    nonempty_queries = 0
    for a_index, name in enumerate(a_names):
        matches = index.query_topk(name, top_k=top_k, max_terms=max_query_terms)
        shared_pair_count += len(matches)
        if name:
            nonempty_queries += 1
        matches.sort(key=lambda item: item[1], reverse=True)
        candidates.extend(CandidateResult(a_index, b_index, score) for b_index, score in matches)
    return candidates, {
        "query_count": float(len(a_names)),
        "nonempty_query_count": float(nonempty_queries),
        "candidate_count": float(len(candidates)),
        "query_shared_pair_count": float(shared_pair_count),
        "elapsed_seconds": time.perf_counter() - started,
    }
