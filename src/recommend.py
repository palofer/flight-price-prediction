"""Turn model outputs into a 'buy today or wait' recommendation."""
from dataclasses import dataclass

import pandas as pd

from .config import DECISION_THRESHOLD, FEATURES, MAX_HORIZON_DAYS
from .savings import reported_savings

ACCION_COMPRA = "Compra hoy"
ACCION_COMPRA_SIN_MARGEN = "Compra hoy (no queda margen)"
ACCION_ESPERA = "Espera"


@dataclass(frozen=True)
class Recommendation:
    accion: str
    probabilidad_bajada: float
    nivel_precio: str
    ahorro_estimado_usd: float


def _one_row(features) -> pd.DataFrame:
    if isinstance(features, pd.DataFrame):
        row = features[FEATURES]
    else:
        row = pd.DataFrame([features])[FEATURES]
    if len(row) != 1:
        raise ValueError("recommend() expects exactly one flight")
    return row


def recommend(
    model,
    context,
    estimator,
    features,
    threshold: float = DECISION_THRESHOLD,
) -> Recommendation:
    """Build a recommendation for one flight.

    `features` is a one-row DataFrame (or dict) with the FEATURES columns; the
    current price travels in the `price` column, so there is a single source of
    truth. `context` is the fitted `features.PriceContext` (route history) and
    `estimator` the fitted `savings.SavingsEstimator` (USD per probability bin).

    The system refuses to answer for a route it never observed or for a flight
    beyond the 49-day horizon of the dataset: in both cases a probability would
    be an invented number, not a prediction.
    """
    row = _one_row(features)
    days_left = int(row["days_left"].iloc[0])
    price = float(row["price"].iloc[0])
    route = (row["source_city"].iloc[0], row["destination_city"].iloc[0])

    if not context.has_route(route):
        raise ValueError(
            f"sin histórico de la ruta {route[0]} -> {route[1]}: "
            "el modelo solo responde sobre rutas observadas"
        )
    if days_left > MAX_HORIZON_DAYS:
        raise ValueError(
            f"days_left={days_left} supera el horizonte observado "
            f"({MAX_HORIZON_DAYS} días)"
        )

    nivel = context.level(route, price)
    if days_left <= 1:
        return Recommendation(ACCION_COMPRA_SIN_MARGEN, 0.0, nivel, 0.0)

    proba = float(model.predict_proba(row)[:, 1][0])
    ahorro = float(reported_savings(estimator, [proba], threshold)[0])
    accion = ACCION_ESPERA if proba >= threshold else ACCION_COMPRA
    return Recommendation(accion, proba, nivel, ahorro)
