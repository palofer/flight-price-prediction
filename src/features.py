"""Feature engineering: temporal targets and route price context."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import FUTURE_MIN, GROUP_KEY, PRICE_LEVEL, PRICE_PERCENTILE, ROUTE_KEY

LEVEL_UNKNOWN = "unknown"


def build_temporal_targets(df: pd.DataFrame) -> pd.DataFrame:
    """Add `precio_min_futuro`, `bajara_precio` and `ahorro_maximo`.

    "Future" for a row means later observations of the SAME scheduled flight,
    i.e. strictly smaller `days_left` values within the same GROUP_KEY.

    - precio_min_futuro: cheapest price observed after this day (NaN if none).
    - bajara_precio:    1 if that future minimum is below the current price.
    - ahorro_maximo:    current price minus that future minimum (>= 0).

    Only `bajara_precio` is a model target. The other two describe the label
    and the size of the drop, which the savings estimator summarises.
    """
    key = GROUP_KEY
    per_day = (
        df.groupby(key + ["days_left"], as_index=False)["price"]
        .min()
        .sort_values(key + ["days_left"])
    )
    # Min over strictly smaller days_left: shift one step then running min.
    per_day[FUTURE_MIN] = per_day.groupby(key, sort=False)["price"].transform(
        lambda s: s.shift(1).cummin()
    )
    out = df.merge(
        per_day[key + ["days_left", FUTURE_MIN]],
        on=key + ["days_left"],
        how="left",
    )
    out["bajara_precio"] = (out[FUTURE_MIN] < out["price"]).fillna(False).astype(int)
    out["ahorro_maximo"] = (out["price"] - out[FUTURE_MIN]).clip(lower=0).fillna(0.0)
    return out


def drop_unlabeled(df: pd.DataFrame) -> pd.DataFrame:
    """Remove rows with no observed future (NaN `precio_min_futuro`).

    These are the last observation of each flight series and cannot be labelled
    "will the price drop?" or "how low will it go?".
    """
    return df[df[FUTURE_MIN].notna()].copy()


@dataclass(frozen=True)
class RouteStats:
    """Reference price distribution of one (source, destination) route."""

    prices: np.ndarray
    q1: float
    q3: float


@dataclass(frozen=True)
class PriceContext:
    """How cheap a price is *for its route*, fitted on reference data only.

    Holds the sorted reference prices plus Q1/Q3 per route. Both the percentile
    and the low/normal/high label come from that reference distribution, so
    test prices never feed the feature.

    At serving time a route the context has never seen has no honest answer:
    `has_route` returns False and the recommendation layer refuses to answer
    instead of inventing a percentile.
    """

    routes: dict[tuple, RouteStats]

    @classmethod
    def fit(cls, reference: pd.DataFrame) -> "PriceContext":
        grouped = reference.groupby(list(ROUTE_KEY))["price"]
        q1 = grouped.quantile(0.25)
        q3 = grouped.quantile(0.75)
        routes = {
            route: RouteStats(
                prices=np.sort(values.to_numpy()),
                q1=float(q1[route]),
                q3=float(q3[route]),
            )
            for route, values in grouped
        }
        return cls(routes=routes)

    def has_route(self, route: tuple) -> bool:
        """True when the reference split observed this (source, destination)."""
        return route in self.routes

    def percentile(self, route: tuple, price: float) -> float:
        """Share of reference prices on `route` at or below `price` (0-1)."""
        stats = self.routes.get(route)
        if stats is None or len(stats.prices) == 0:
            return float("nan")
        return float(np.searchsorted(stats.prices, price, side="right") / len(stats.prices))

    def level(self, route: tuple, price: float) -> str:
        """`low` / `normal` / `high` versus the route's reference quartiles."""
        stats = self.routes.get(route)
        if stats is None:
            return LEVEL_UNKNOWN
        if price <= stats.q1:
            return "low"
        if price >= stats.q3:
            return "high"
        return "normal"

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return `df` plus `percentil_precio` and `nivel_precio`.

        Rows whose route is missing from the reference get a neutral percentile
        (0.5) and `nivel_precio == "unknown"`, so batch scoring never crashes on
        a NaN feature. `recommend()` still refuses those rows.
        """
        out = df.copy()
        out[PRICE_PERCENTILE] = np.nan
        out[PRICE_LEVEL] = LEVEL_UNKNOWN
        for route, index in out.groupby(list(ROUTE_KEY)).groups.items():
            stats = self.routes.get(route)
            if stats is None:
                out.loc[index, PRICE_PERCENTILE] = 0.5
                continue
            prices = out.loc[index, "price"].to_numpy()
            positions = np.searchsorted(stats.prices, prices, side="right")
            out.loc[index, PRICE_PERCENTILE] = positions / len(stats.prices)
            out.loc[index, PRICE_LEVEL] = [self.level(route, price) for price in prices]
        return out


def add_price_context(df: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    """Add `percentil_precio` and `nivel_precio` per route.

    `reference` is required and must be the training split: the percentile and
    the low/normal/high cut points (route Q1 and Q3) come from it, so test
    prices never feed the feature.
    """
    return PriceContext.fit(reference).transform(df)
