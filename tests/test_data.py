import pandas as pd

from src.data import convert_currency, filter_economy


def test_convert_currency_divides_by_rate():
    df = pd.DataFrame({"price": [760, 1520, 76]})
    out = convert_currency(df, inr_per_usd=76.0)
    assert list(out["price"]) == [10.0, 20.0, 1.0]


def test_filter_economy_keeps_only_economy_and_drops_class():
    df = pd.DataFrame(
        {
            "class": ["Economy", "Business", "Economy"],
            "price": [100, 500, 200],
        }
    )
    out = filter_economy(df)
    assert len(out) == 2
    assert "class" not in out.columns
    assert list(out["price"]) == [100, 200]
