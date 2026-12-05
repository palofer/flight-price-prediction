"""Turn a model probability into a buy/wait recommendation."""
import pandas as pd

from .config import DECISION_THRESHOLD, FEATURES, MAX_DAYS
from .features import encode_features, price_level
from .models import expected_savings, will_wait


def recommend(model, context, mean_drop, features, columns, threshold=DECISION_THRESHOLD):
    """Return a dict with the action, probability, price level and saving.

    The system refuses to answer for a route it never saw or for a flight
    beyond the 49-day horizon.
    """
    row = features if isinstance(features, pd.DataFrame) else pd.DataFrame([features])
    row = row[FEATURES]
    if len(row) != 1:
        raise ValueError("recommend() expects exactly one flight")

    route = (row["source_city"].iloc[0], row["destination_city"].iloc[0])
    days_left = int(row["days_left"].iloc[0])
    price = float(row["price"].iloc[0])

    if route not in context["prices"]:
        raise ValueError(f"No history for route {route[0]} -> {route[1]}")
    if days_left > MAX_DAYS:
        raise ValueError(f"days_left={days_left} is beyond the {MAX_DAYS}-day horizon")

    level = price_level(context, route, price)
    if days_left <= 1:
        return {
            "action": "Buy now (no time left)",
            "drop_probability": 0.0,
            "price_level": level,
            "estimated_savings_usd": 0.0,
        }

    X = encode_features(row, columns)[0]
    proba = float(model.predict_proba(X)[:, 1][0])
    saving = float(expected_savings([proba], mean_drop, threshold)[0])
    action = "Wait" if will_wait(proba, threshold) else "Buy now"
    return {
        "action": action,
        "drop_probability": proba,
        "price_level": level,
        "estimated_savings_usd": saving,
    }
