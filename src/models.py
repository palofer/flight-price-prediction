"""Split the data, train three classifiers and estimate savings in USD."""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from .config import (
    DECISION_THRESHOLD,
    FLIGHT_KEY,
    MAX_SAVINGS,
    PRICE_DROPS,
    RANDOM_STATE,
    TEST_SIZE,
)


def flight_group(df):
    """Return one string label per scheduled flight."""
    keys = df[FLIGHT_KEY].astype(str)
    return keys["flight"].str.cat([keys[c] for c in FLIGHT_KEY[1:]], sep="|")


def split_by_flight(df, test_size=TEST_SIZE):
    """Split whole flights into train and test. No flight is in both."""
    splitter = GroupShuffleSplit(
        n_splits=1, test_size=test_size, random_state=RANDOM_STATE
    )
    train_idx, test_idx = next(splitter.split(df, groups=flight_group(df)))
    return df.iloc[train_idx].copy(), df.iloc[test_idx].copy()


def _best_by_auc(candidates, X, y, groups):
    """Fit and return the candidate with the best mean ROC-AUC."""
    cv = GroupKFold(n_splits=3)
    best_model, best_score = None, -1.0
    for model in candidates:
        score = cross_val_score(
            model, X, y, groups=groups, cv=cv, scoring="roc_auc"
        ).mean()
        if score > best_score:
            best_model, best_score = model, score
    return best_model.fit(X, y), float(best_score)


def train_models(X, y, groups):
    """Tune and fit the three classifiers. Return (models, scores)."""
    groups = np.asarray(groups)
    candidates = {
        "logistic_regression": [
            make_pipeline(
                StandardScaler(),
                LogisticRegression(C=c, max_iter=1000, class_weight="balanced"),
            )
            for c in (0.01, 0.1, 1.0)
        ],
        "decision_tree": [
            DecisionTreeClassifier(
                max_depth=d,
                min_samples_leaf=leaf,
                class_weight="balanced",
                random_state=RANDOM_STATE,
            )
            for d, leaf in ((5, 50), (10, 50), (None, 100))
        ],
        "random_forest": [
            RandomForestClassifier(
                n_estimators=trees,
                max_depth=d,
                min_samples_leaf=leaf,
                class_weight="balanced",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )
            for trees, d, leaf in ((200, 10, 20), (200, 20, 20), (400, None, 50))
        ],
    }
    models, scores = {}, {}
    for name, options in candidates.items():
        models[name], scores[name] = _best_by_auc(options, X, y, groups)
    return models, scores


def select_best(scores):
    """Return the name of the model with the best CV ROC-AUC."""
    return max(scores, key=scores.get)


def drop_rate(train):
    """Return the mean relative drop (fraction of price) on rows where it dropped."""
    dropped = train[train[PRICE_DROPS] == 1]
    return float((dropped[MAX_SAVINGS] / dropped["price"]).mean())


def will_wait(proba, threshold=DECISION_THRESHOLD):
    """Return True where the decision is to wait."""
    return np.asarray(proba, dtype=float) >= threshold


def expected_savings(proba, rate, price, threshold=DECISION_THRESHOLD):
    """Expected saving in USD: P(drop) x mean relative drop x current price."""
    proba = np.asarray(proba, dtype=float)
    price = np.asarray(price, dtype=float)
    return np.where(will_wait(proba, threshold), proba * rate * price, 0.0)
