"""Metrics and plots."""
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)

from .config import DECISION_THRESHOLD
from .models import expected_savings, will_wait


def metrics_from_proba(y, proba, threshold=DECISION_THRESHOLD):
    """Return accuracy, F1 and ROC-AUC from probabilities."""
    proba = np.asarray(proba, dtype=float)
    pred = (proba >= threshold).astype(int)
    return {
        "accuracy": accuracy_score(y, pred),
        "f1": f1_score(y, pred),
        "roc_auc": roc_auc_score(y, proba),
    }


def model_metrics(model, X, y, threshold=DECISION_THRESHOLD):
    """Return the metrics of a fitted classifier."""
    return metrics_from_proba(y, model.predict_proba(X)[:, 1], threshold)


def savings_metrics(proba, observed, rate, price, threshold=DECISION_THRESHOLD):
    """Return the mean absolute error (USD) of the reported savings."""
    proba = np.asarray(proba, dtype=float)
    observed = np.asarray(observed, dtype=float)
    price = np.asarray(price, dtype=float)
    wait = will_wait(proba, threshold)
    error = np.abs(expected_savings(proba, rate, price, threshold) - observed)
    scores = {"mae_usd": float(error.mean()), "share_wait": float(wait.mean())}
    if wait.any():
        scores["mae_usd_when_wait"] = float(error[wait].mean())
    return scores


def plot_roc_curves(models, X, y, ax=None):
    """Plot one ROC curve per fitted model."""
    ax = ax or plt.gca()
    for name, model in models.items():
        proba = model.predict_proba(X)[:, 1]
        fpr, tpr, _ = roc_curve(y, proba)
        ax.plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y, proba):.3f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves")
    ax.legend(loc="lower right")
    return ax


def plot_confusion_matrix(model, X, y, labels=("No drop", "Drop"), ax=None):
    """Plot a confusion matrix heat map."""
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
