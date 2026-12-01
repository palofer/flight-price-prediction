"""Train the three classifiers and the savings regressor.

Classifiers predict `bajara_precio` (will the price drop?), regressor predicts
`precio_min_futuro` (how low will it go?), from which the saving is derived.
"""
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from .config import (
    CATEGORICAL_FEATURES,
    GROUP_KEY,
    NUMERIC_FEATURES,
    RANDOM_STATE,
    TEST_SIZE,
)

# name -> (estimator, hyper-parameter grid, needs_scaling)
CLASSIFIERS = {
    "logistic_regression": (
        LogisticRegression(max_iter=1000, class_weight="balanced"),
        {"clf__C": [0.01, 0.1, 1.0]},
        True,
    ),
    "decision_tree": (
        DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_STATE),
        {"clf__max_depth": [5, 10, None], "clf__min_samples_leaf": [50, 100]},
        False,
    ),
    "random_forest": (
        RandomForestClassifier(
            class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1
        ),
        {
            "clf__n_estimators": [200, 400],
            "clf__max_depth": [10, 20, None],
            "clf__min_samples_leaf": [20, 50],
        },
        False,
    ),
}


def build_preprocessor(scale: bool = False) -> ColumnTransformer:
    """One-hot encode categoricals and (optionally) standardise numerics."""
    numeric_step = StandardScaler() if scale else "passthrough"
    return ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
            ("num", numeric_step, NUMERIC_FEATURES),
        ]
    )


def flight_groups(df):
    """A label per scheduled flight, used to keep a flight's history together."""
    keys = df[GROUP_KEY].astype(str)
    return keys.apply(lambda row: "|".join(row), axis=1)


def split_by_flight(df, test_size: float = TEST_SIZE, random_state: int = RANDOM_STATE):
    """Group split: whole flights go to train or to test, never both.

    This prevents a training row's future minimum from reading a test price.
    """
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_idx, test_idx = next(splitter.split(df, groups=flight_groups(df)))
    return df.iloc[train_idx].copy(), df.iloc[test_idx].copy()


def train_classifiers(X_train, y_train, n_iter: int = 8, cv: int = 3) -> dict:
    """Tune and fit the three classifiers; return {name: fitted RandomizedSearchCV}."""
    results = {}
    for name, (estimator, grid, scale) in CLASSIFIERS.items():
        pipe = Pipeline(
            [("prep", build_preprocessor(scale=scale)), ("clf", estimator)]
        )
        search = RandomizedSearchCV(
            pipe,
            grid,
            n_iter=n_iter,
            cv=cv,
            scoring="roc_auc",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        search.fit(X_train, y_train)
        results[name] = search
    return results


def train_regressor(X_train, y_train, n_iter: int = 8, cv: int = 3) -> RandomizedSearchCV:
    """Tune and fit the RandomForestRegressor for `precio_min_futuro`."""
    pipe = Pipeline(
        [
            ("prep", build_preprocessor(scale=False)),
            ("reg", RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1)),
        ]
    )
    grid = {
        "reg__n_estimators": [200, 400],
        "reg__max_depth": [10, 20, None],
        "reg__min_samples_leaf": [20, 50],
    }
    search = RandomizedSearchCV(
        pipe,
        grid,
        n_iter=n_iter,
        cv=cv,
        scoring="neg_root_mean_squared_error",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    search.fit(X_train, y_train)
    return search
