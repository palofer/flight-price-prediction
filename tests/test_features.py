import pandas as pd

from src.features import add_price_context, build_temporal_targets


def _row(flight, days_left, price):
    return {
        "flight": flight,
        "source_city": "Delhi",
        "destination_city": "Mumbai",
        "departure_time": "Morning",
        "arrival_time": "Evening",
        "stops": "zero",
        "airline": "X",
        "duration": 2.0,
        "days_left": days_left,
        "price": price,
    }


def test_build_temporal_targets_uses_only_later_days():
    df = pd.DataFrame(
        [
            _row("F1", 3, 100),
            _row("F1", 2, 80),
            _row("F1", 1, 120),
        ]
    )
    out = build_temporal_targets(df).sort_values("days_left", ascending=False).reset_index(drop=True)

    # days_left=3 -> future is {2: 80, 1: 120}, minimum 80.
    assert out.loc[0, "precio_min_futuro"] == 80
    assert out.loc[0, "bajara_precio"] == 1
    assert out.loc[0, "ahorro_maximo"] == 20

    # days_left=2 -> future is {1: 120}, minimum 120, no drop.
    assert out.loc[1, "precio_min_futuro"] == 120
    assert out.loc[1, "bajara_precio"] == 0
    assert out.loc[1, "ahorro_maximo"] == 0

    # days_left=1 -> no future.
    assert pd.isna(out.loc[2, "precio_min_futuro"])
    assert out.loc[2, "bajara_precio"] == 0


def test_build_temporal_targets_respects_flight_boundaries():
    df = pd.DataFrame(
        [
            _row("A", 2, 100),
            _row("A", 1, 50),
            _row("B", 2, 300),
            _row("B", 1, 400),
        ]
    )
    out = build_temporal_targets(df)
    a2 = out[(out["flight"] == "A") & (out["days_left"] == 2)].iloc[0]
    b2 = out[(out["flight"] == "B") & (out["days_left"] == 2)].iloc[0]
    assert a2["precio_min_futuro"] == 50
    assert b2["precio_min_futuro"] == 400


def test_add_price_context_labels_route_quartiles():
    df = pd.DataFrame(
        {
            "source_city": ["Delhi"] * 5,
            "destination_city": ["Mumbai"] * 5,
            "price": [10, 20, 30, 40, 50],
        }
    )
    out = add_price_context(df)
    # q1 = 20, q3 = 40 (linear interpolation on 5 points).
    assert out.loc[0, "nivel_precio"] == "low"
    assert out.loc[4, "nivel_precio"] == "high"
    assert out["percentil_precio"].between(0, 1).all()
