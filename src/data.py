"""Load and clean the flight data."""
import pandas as pd

from . import config


def load_data(path=config.DATA_PATH):
    """Read the CSV, keep Economy flights and convert prices from INR to USD."""
    df = pd.read_csv(path, encoding="utf-8-sig")
    df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])
    df = df[df["class"] == "Economy"].copy()
    df = df.drop(columns="class")
    df["price"] = (df["price"] / config.INR_PER_USD).round(2)
    return df
