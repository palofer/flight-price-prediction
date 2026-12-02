"""Turn a drop probability into an expected saving in USD.

The project never regresses the future minimum price. Instead, for each
probability bin it reports the median saving that was actually observed in
training for the rows the model placed in that bin. That keeps a single
classification problem, avoids a second target, and can still be scored with a
mean absolute error in dollars.
"""
from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import cross_val_predict

from .config import SAVINGS_BINS


@dataclass(frozen=True)
class SavingsEstimator:
    """Median observed saving (USD) per predicted-probability bin."""

    edges: np.ndarray
    medians: np.ndarray
    counts: np.ndarray
    global_median: float

    @classmethod
    def fit(cls, proba, savings, bins: int = SAVINGS_BINS) -> "SavingsEstimator":
        """Fit from predicted probabilities and the observed savings they led to."""
        proba = np.asarray(proba, dtype=float)
        savings = np.asarray(savings, dtype=float)
        if proba.shape != savings.shape:
            raise ValueError("proba and savings must have the same length")
        if len(savings) == 0:
            raise ValueError("cannot fit a savings estimator without rows")

        edges = np.linspace(0.0, 1.0, bins + 1)
        index = cls._bin_index(proba, edges)
        global_median = float(np.median(savings))
        medians = np.full(bins, np.nan)
        counts = np.zeros(bins, dtype=int)
        for b in range(bins):
            mask = index == b
            counts[b] = int(mask.sum())
            if mask.any():
                medians[b] = np.median(savings[mask])
        # Empty bins fall back to the global median instead of NaN.
        medians = np.where(np.isnan(medians), global_median, medians)
        return cls(edges=edges, medians=medians, counts=counts, global_median=global_median)

    @classmethod
    def fit_from_classifier(
        cls,
        classifier,
        X,
        y,
        savings,
        cv=3,
        groups=None,
        bins: int = SAVINGS_BINS,
    ) -> "SavingsEstimator":
        """Fit from out-of-fold probabilities of `classifier`.

        Using the refitted model's own training predictions would be
        optimistic (a forest separates its training rows almost perfectly), so
        the probabilities come from cross-validation.
        """
        proba = cross_val_predict(
            classifier, X, y, cv=cv, groups=groups, method="predict_proba", n_jobs=-1
        )[:, 1]
        return cls.fit(proba, savings, bins=bins)

    def predict(self, proba) -> np.ndarray:
        """Median saving (USD) expected for each predicted probability."""
        proba = np.atleast_1d(np.asarray(proba, dtype=float))
        index = self._bin_index(proba, self.edges)
        return self.medians[index]

    @staticmethod
    def _bin_index(proba: np.ndarray, edges: np.ndarray) -> np.ndarray:
        return np.clip(np.digitize(proba, edges[1:-1]), 0, len(edges) - 2)
