"""Build the target and the route price context."""
import numpy as np
import pandas as pd

from .config import (
    CATEGORICAL,
    FLIGHT_KEY,
    FUTURE_MIN,
    MAX_SAVINGS,
    NUMERIC,
    PRICE_DROPS,
    PRICE_LEVEL,
    PRICE_PERCENTILE,
    ROUTE_KEY,
)


def build_targets(df):
    """Add future minimum price, drop label and max saving for each row.

    "Future" means later rows of the same flight (smaller days_left).
    """
    key = FLIGHT_KEY + ["days_left"]
    per_day = df.groupby(key, as_index=False)["price"].min().sort_values(key)
    # Minimum over strictly smaller days_left: shift one step, then running min.
    per_day[FUTURE_MIN] = per_day.groupby(FLIGHT_KEY, sort=False)["price"].transform(
        lambda s: s.shift(1).cummin()
    )
    out = df.merge(per_day[key + [FUTURE_MIN]], on=key, how="left")
    out[PRICE_DROPS] = (out[FUTURE_MIN] < out["price"]).fillna(False).astype(int)
    out[MAX_SAVINGS] = (out["price"] - out[FUTURE_MIN]).clip(lower=0).fillna(0.0)
    return out


def drop_unlabeled(df):
    """Remove rows with no future price (the last row of each flight)."""
    return df[df[FUTURE_MIN].notna()].copy()


def fit_price_context(train):
    """Return route price stats, fitted on the training rows only."""
    grouped = train.groupby(ROUTE_KEY)["price"]
    return {
        "prices": {route: np.sort(values.to_numpy()) for route, values in grouped},
        "q1": grouped.quantile(0.25).to_dict(),
        "q3": grouped.quantile(0.75).to_dict(),
    }


def price_percentile(context, route, price):
    """Share of route prices at or below `price` (0 to 1)."""
    prices = context["prices"].get(route)
    if prices is None:
        return float("nan")
    return float(np.searchsorted(prices, price, side="right") / len(prices))


def price_level(context, route, price):
    """Return "low", "normal", "high" or "unknown" for one price."""
    if route not in context["prices"]:
        return "unknown"
    if price <= context["q1"][route]:
        return "low"
    if price >= context["q3"][route]:
        return "high"
    return "normal"


def add_price_context(df, context):
    """Add price percentile and price level columns using a fitted context."""
    out = df.copy()
    out[PRICE_PERCENTILE] = 0.5
    out[PRICE_LEVEL] = "unknown"
    for route, index in out.groupby(ROUTE_KEY).groups.items():
        if route not in context["prices"]:
            continue
        prices = context["prices"][route]
        current = out.loc[index, "price"].to_numpy()
        out.loc[index, PRICE_PERCENTILE] = np.searchsorted(
            prices, current, side="right"
        ) / len(prices)
        out.loc[index, PRICE_LEVEL] = [price_level(context, route, p) for p in current]
    return out


def encode_features(df, columns=None):
    """One-hot encode categories. Return (X, columns)."""
    dummies = pd.get_dummies(df[CATEGORICAL])
    X = pd.concat([df[NUMERIC], dummies], axis=1)
    if columns is not None:
        X = X.reindex(columns=columns, fill_value=0)
    return X, list(X.columns)
