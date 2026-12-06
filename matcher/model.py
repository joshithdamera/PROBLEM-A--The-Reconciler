"""Small NumPy-only logistic regression for entity-resolution pairs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class LogisticPairModel:
    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray
    intercept: float

    @classmethod
    def fit(
        cls,
        features: np.ndarray,
        labels: np.ndarray,
        sample_weight: np.ndarray | None = None,
        l2: float = 1.0,
        steps: int = 120,
        learning_rate: float = 0.15,
    ) -> "LogisticPairModel":
        if len(features) == 0 or len(np.unique(labels)) < 2:
            raise ValueError("logistic regression requires both positive and negative examples")
        mean = features.mean(axis=0)
        scale = features.std(axis=0)
        scale[scale < 1e-8] = 1.0
        x = (features - mean) / scale
        y = labels.astype(np.float64)
        weights = np.zeros(x.shape[1], dtype=np.float64)
        intercept = 0.0
        if sample_weight is None:
            sample_weight = np.ones(len(y), dtype=np.float64)
        sample_weight = sample_weight / max(sample_weight.mean(), 1e-12)
        for _ in range(steps):
            logits = np.clip(intercept + x @ weights, -30.0, 30.0)
            probabilities = 1.0 / (1.0 + np.exp(-logits))
            residual = sample_weight * (probabilities - y)
            normalizer = max(sample_weight.sum(), 1.0)
            grad_w = (x.T @ residual) / normalizer + l2 * weights / normalizer
            grad_b = residual.sum() / normalizer
            weights -= learning_rate * grad_w
            intercept -= learning_rate * grad_b
        return cls(mean=mean, scale=scale, weights=weights, intercept=float(intercept))

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        x = (features - self.mean) / self.scale
        logits = np.clip(self.intercept + x @ self.weights, -30.0, 30.0)
        return 1.0 / (1.0 + np.exp(-logits))

    def to_json(self) -> dict[str, object]:
        return {
            "mean": self.mean.tolist(),
            "scale": self.scale.tolist(),
            "weights": self.weights.tolist(),
            "intercept": self.intercept,
        }

    @classmethod
    def from_json(cls, value: dict[str, object]) -> "LogisticPairModel":
        return cls(
            mean=np.asarray(value["mean"], dtype=np.float64),
            scale=np.asarray(value["scale"], dtype=np.float64),
            weights=np.asarray(value["weights"], dtype=np.float64),
            intercept=float(value["intercept"]),
        )
