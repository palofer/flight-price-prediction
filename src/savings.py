"""Turn a drop probability into an expected saving in USD.

The project never regresses the future minimum price. Instead, for each
probability bin it reports the mean saving actually observed in training for
the rows the model placed in that bin: an expected value that already weights
the cases where the price never drops. That keeps a single classification
problem, avoids a second target, and can still be scored with a mean absolute
error in dollars.
"""
from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import GroupKFold, cross_val_predict

from .config import DECISION_THRESHOLD, SAVINGS_BINS


@dataclass(frozen=True)
class SavingsEstimator:
    """Mean observed saving (USD) per predicted-probability bin."""

    edges: np.ndarray
    expected: np.ndarray
    counts: np.ndarray
    global_mean: float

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
        global_mean = float(savings.mean())
        expected = np.full(bins, np.nan)
        counts = np.zeros(bins, dtype=int)
        for b in range(bins):
            mask = index == b
            counts[b] = int(mask.sum())
            if mask.any():
                expected[b] = savings[mask].mean()
        # Empty bins fall back to the global mean instead of NaN.
        expected = np.where(np.isnan(expected), global_mean, expected)
        return cls(edges=edges, expected=expected, counts=counts, global_mean=global_mean)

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
        the probabilities come from cross-validation. Passing `groups` with an
        integer `cv` builds a GroupKFold automatically, so fold membership is
        flight-complete.
        """
        if groups is not None and isinstance(cv, int):
            cv = GroupKFold(n_splits=cv)
        # A tuned search object carries its own grouped splitter, so refit its
        # best pipeline here instead of the wrapper.
        base = getattr(classifier, "best_estimator_", classifier)
        proba = cross_val_predict(
            base, X, y, cv=cv, groups=groups, method="predict_proba", n_jobs=-1
        )[:, 1]
        return cls.fit(proba, savings, bins=bins)

    def predict(self, proba) -> np.ndarray:
        """Expected saving (USD) for each predicted probability."""
        proba = np.atleast_1d(np.asarray(proba, dtype=float))
        index = self._bin_index(proba, self.edges)
        return self.expected[index]

    @staticmethod
    def _bin_index(proba: np.ndarray, edges: np.ndarray) -> np.ndarray:
        return np.clip(np.digitize(proba, edges[1:-1]), 0, len(edges) - 2)


def reported_savings(
    estimator: SavingsEstimator,
    proba,
    threshold: float = DECISION_THRESHOLD,
) -> np.ndarray:
    """Saving (USD) the system would print: the estimate on "wait", 0 otherwise.

    Both `recommend()` and `evaluate.savings_metrics` go through this function,
    so the number shown to the user and the number scored in the report cannot
    drift apart.
    """
    proba = np.atleast_1d(np.asarray(proba, dtype=float))
    return np.where(proba >= threshold, estimator.predict(proba), 0.0)
