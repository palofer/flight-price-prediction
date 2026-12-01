"""Feature engineering: temporal targets and route price context."""
import numpy as np
import pandas as pd

from .config import GROUP_KEY, PRICE_LEVEL, PRICE_PERCENTILE, ROUTE_KEY


def build_temporal_targets(df: pd.DataFrame) -> pd.DataFrame:
    """Add `precio_min_futuro`, `bajara_precio` and `ahorro_maximo`.

    "Future" for a row means later observations of the SAME scheduled flight,
    i.e. strictly smaller `days_left` values within the same GROUP_KEY.

    - precio_min_futuro: cheapest price observed after this day (NaN if none).
    - bajara_precio:    1 if that future minimum is below the current price.
    - ahorro_maximo:    current price minus that future minimum (>= 0).
    """
    key = GROUP_KEY
    per_day = (
        df.groupby(key + ["days_left"], as_index=False)["price"]
        .min()
        .sort_values(key + ["days_left"])
    )
    # Min over strictly smaller days_left: shift one step then running min.
    per_day["precio_min_futuro"] = per_day.groupby(key, sort=False)["price"].transform(
        lambda s: s.shift(1).cummin()
    )
    out = df.merge(
        per_day[key + ["days_left", "precio_min_futuro"]],
        on=key + ["days_left"],
        how="left",
    )
    out["bajara_precio"] = (out["precio_min_futuro"] < out["price"]).fillna(False).astype(int)
    out["ahorro_maximo"] = (out["price"] - out["precio_min_futuro"]).clip(lower=0).fillna(0.0)
    return out


def drop_unlabeled(df: pd.DataFrame) -> pd.DataFrame:
    """Remove rows with no observed future (NaN `precio_min_futuro`).

    These are the last observation of each flight series and cannot be labelled
    "will the price drop?" or "how low will it go?".
    """
    return df[df["precio_min_futuro"].notna()].copy()


def add_price_context(df: pd.DataFrame, reference: pd.DataFrame | None = None) -> pd.DataFrame:
    """Add `percentil_precio` and `nivel_precio` (low / normal / high) per route.

    `percentil_precio` is the within-route percentile of the current price.
    The low/normal/high cut points (route Q1 and Q3) come from `reference`
    (defaults to `df`). Pass the training split as `reference` to avoid leaking
    the test price distribution into the thresholds.
    """
    ref = df if reference is None else reference
    route = ROUTE_KEY
    quantiles = ref.groupby(route)["price"].quantile([0.25, 0.75]).unstack()
    quantiles.columns = ["q1", "q3"]
    out = df.merge(quantiles, left_on=route, right_index=True, how="left")
    out[PRICE_PERCENTILE] = out.groupby(route)["price"].rank(pct=True)
    out[PRICE_LEVEL] = np.where(
        out["price"] <= out["q1"],
        "low",
        np.where(out["price"] >= out["q3"], "high", "normal"),
    )
    return out.drop(columns=["q1", "q3"])
