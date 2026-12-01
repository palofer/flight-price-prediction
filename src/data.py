"""Load and prepare the flight dataset."""
import pandas as pd

from . import config


def load_dataset(path=config.CLEAN_DATASET_PATH) -> pd.DataFrame:
    """Read Clean_Dataset.csv (UTF-8 with BOM, unnamed index column)."""
    df = pd.read_csv(path, encoding="utf-8-sig")
    unnamed = [c for c in df.columns if str(c).startswith("Unnamed")]
    return df.drop(columns=unnamed, errors="ignore")


def filter_economy(df: pd.DataFrame) -> pd.DataFrame:
    """Keep Economy flights only and drop the now-constant `class` column."""
    out = df[df["class"] == "Economy"].copy()
    return out.drop(columns=["class"], errors="ignore")


def convert_currency(df: pd.DataFrame, inr_per_usd: float = config.INR_PER_USD) -> pd.DataFrame:
    """Convert the `price` column from INR to USD."""
    out = df.copy()
    out["price"] = (out["price"] / inr_per_usd).round(2)
    return out


def prepare_dataset(path=config.CLEAN_DATASET_PATH) -> pd.DataFrame:
    """Full preparation: load -> economy only -> INR to USD."""
    return convert_currency(filter_economy(load_dataset(path)))
