"""Feature engineering: temporal targets and route price context."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import GROUP_KEY, PRICE_LEVEL, PRICE_PERCENTILE, ROUTE_KEY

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


@dataclass(frozen=True)
class PriceContext:
    """How cheap a price is *for its route*, fitted on reference data only.

    Stores, per route, the sorted prices of the reference split plus its Q1/Q3.
    Both the percentile and the low/normal/high label come from that reference
    distribution, so test prices never feed the feature.

    At serving time a route that the context has never seen has no honest
    answer: `has_route` returns False and `level` returns "unknown". The
    recommendation layer refuses to answer instead of inventing a percentile.
    """

    prices: dict[tuple, np.ndarray]
    q1: dict[tuple, float]
    q3: dict[tuple, float]

    @classmethod
    def fit(cls, reference: pd.DataFrame) -> "PriceContext":
        grouped = reference.groupby(list(ROUTE_KEY))["price"]
        prices = {route: np.sort(values.to_numpy()) for route, values in grouped}
        return cls(
            prices=prices,
            q1=grouped.quantile(0.25).to_dict(),
            q3=grouped.quantile(0.75).to_dict(),
        )

    def has_route(self, route: tuple) -> bool:
        """True when the reference split observed this (source, destination)."""
        return route in self.prices

    def percentile(self, route: tuple, price: float) -> float:
        """Share of reference prices on `route` at or below `price` (0-1)."""
        reference = self.prices.get(route)
        if reference is None or len(reference) == 0:
            return float("nan")
        return float(np.searchsorted(reference, price, side="right") / len(reference))

    def level(self, route: tuple, price: float) -> str:
        """`low` / `normal` / `high` versus the route's reference quartiles."""
        if route not in self.q1:
            return LEVEL_UNKNOWN
        if price <= self.q1[route]:
            return "low"
        if price >= self.q3[route]:
            return "high"
        return "normal"

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return `df` plus `percentil_precio` and `nivel_precio`."""
        out = df.copy()
        out[PRICE_PERCENTILE] = np.nan
        out[PRICE_LEVEL] = LEVEL_UNKNOWN
        for route, index in out.groupby(list(ROUTE_KEY)).groups.items():
            if route not in self.prices:
                continue
            prices = out.loc[index, "price"].to_numpy()
            positions = np.searchsorted(self.prices[route], prices, side="right")
            out.loc[index, PRICE_PERCENTILE] = positions / len(self.prices[route])
            q1, q3 = self.q1[route], self.q3[route]
            out.loc[index, PRICE_LEVEL] = np.where(
                prices <= q1,
                "low",
                np.where(prices >= q3, "high", "normal"),
            )
        return out


def add_price_context(df: pd.DataFrame, reference: pd.DataFrame | None = None) -> pd.DataFrame:
    """Add `percentil_precio` and `nivel_precio` per route.

    `percentil_precio` is the within-route percentile of the current price.
    The percentile and the low/normal/high cut points (route Q1 and Q3) both
    come from `reference` (defaults to `df`). Pass the training split as
    `reference` to keep test prices out of the feature.
    """
    context = PriceContext.fit(df if reference is None else reference)
    return context.transform(df)
