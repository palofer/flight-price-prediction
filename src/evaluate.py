"""Evaluation metrics and plots (accuracy is deliberately not the lead metric)."""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)

from .config import DECISION_THRESHOLD


def metrics_from_scores(y, proba, threshold: float = DECISION_THRESHOLD) -> dict:
    """Accuracy, F1 and ROC-AUC from a probability vector.

    Kept separate from `classification_metrics` so rule-based baselines can be
    scored with exactly the same code as the trained models.
    """
    proba = np.asarray(proba, dtype=float)
    pred = (proba >= threshold).astype(int)
    return {
        "accuracy": accuracy_score(y, pred),
        "f1": f1_score(y, pred),
        "roc_auc": roc_auc_score(y, proba),
    }


def classification_metrics(model, X, y, threshold: float = DECISION_THRESHOLD) -> dict:
    """Accuracy, F1 and ROC-AUC for a binary classifier."""
    return metrics_from_scores(y, model.predict_proba(X)[:, 1], threshold)


def savings_metrics(
    estimator,
    proba,
    observed_savings,
    threshold: float = DECISION_THRESHOLD,
) -> dict:
    """Score the USD savings the system would report.

    The reported saving is 0 when the decision is "buy today" and the
    estimator's median otherwise, so the error reflects the decision the user
    actually receives.
    """
    proba = np.asarray(proba, dtype=float)
    observed = np.asarray(observed_savings, dtype=float)
    wait = proba >= threshold
    predicted = np.where(wait, estimator.predict(proba), 0.0)
    error = np.abs(predicted - observed)
    scores = {
        "mae_usd": float(error.mean()),
        "median_ae_usd": float(np.median(error)),
        "share_wait": float(wait.mean()),
    }
    if wait.any():
        scores["mae_usd_when_wait"] = float(error[wait].mean())
    return scores


def plot_roc_curves(models: dict, X, y, ax=None):
    """Overlay ROC curves for several fitted classifiers."""
    ax = ax or plt.gca()
    for name, model in models.items():
        proba = model.predict_proba(X)[:, 1]
        fpr, tpr, _ = roc_curve(y, proba)
        ax.plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y, proba):.3f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC curves")
    ax.legend(loc="lower right")
    return ax


def plot_confusion_matrix(model, X, y, labels=("No baja", "Baja"), ax=None):
    """Confusion matrix heat-map for a binary classifier."""
    ax = ax or plt.gca()
    cm = confusion_matrix(y, model.predict(X))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="black")
    return im
