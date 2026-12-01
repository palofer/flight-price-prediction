"""Turn model outputs into a 'buy today or wait' recommendation."""
from dataclasses import dataclass

from .config import FEATURES


@dataclass
class Recommendation:
    accion: str
    probabilidad_bajada: float
    nivel_precio: str
    ahorro_estimado_usd: float


def recommend(
    model_clf,
    model_reg,
    features,
    current_price: float,
    days_left: int,
    nivel_precio: str = "normal",
) -> Recommendation:
    """Build a recommendation for one flight.

    `features` is a one-row DataFrame (or dict) with the FEATURES columns.
    Savings = current price minus the predicted future minimum, floored at 0.
    """
    if days_left <= 1:
        return Recommendation("Compra hoy (no queda margen)", 0.0, nivel_precio, 0.0)

    if isinstance(features, dict):
        import pandas as pd

        features = pd.DataFrame([features])[FEATURES]

    proba = float(model_clf.predict_proba(features)[:, 1][0])
    predicted_min = float(model_reg.predict(features)[0])
    ahorro = max(0.0, current_price - predicted_min)
    accion = "Espera" if proba >= 0.5 else "Compra hoy"
    return Recommendation(accion, proba, nivel_precio, ahorro)
