"""Evaluation metrics and plots (accuracy is deliberately not the lead metric)."""
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
    roc_curve,
)


def classification_metrics(model, X, y) -> dict:
    """Accuracy, F1 and ROC-AUC for a binary classifier."""
    proba = model.predict_proba(X)[:, 1]
    pred = model.predict(X)
    return {
        "accuracy": accuracy_score(y, pred),
        "f1": f1_score(y, pred),
        "roc_auc": roc_auc_score(y, proba),
    }


def regression_metrics(model, X, y) -> dict:
    """RMSE, MAE and R2 for a regressor."""
    pred = model.predict(X)
    return {
        "rmse": mean_squared_error(y, pred) ** 0.5,
        "mae": mean_absolute_error(y, pred),
        "r2": r2_score(y, pred),
    }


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
