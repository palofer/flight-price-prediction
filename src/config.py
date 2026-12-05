"""Project settings."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "flights-dataset" / "Clean_Dataset.csv"

# Prices in the CSV are in Indian Rupees.
INR_PER_USD = 76.0

RANDOM_STATE = 42
TEST_SIZE = 0.2
DECISION_THRESHOLD = 0.5
MAX_DAYS = 49

# Same flight = same number, route and schedule.
FLIGHT_KEY = [
    "flight",
    "source_city",
    "destination_city",
    "departure_time",
    "arrival_time",
]
ROUTE_KEY = ["source_city", "destination_city"]

# Columns built by features.py.
PRICE_DROPS = "price_drops"
FUTURE_MIN = "future_min_price"
MAX_SAVINGS = "max_savings"
PRICE_PERCENTILE = "price_percentile"
PRICE_LEVEL = "price_level"

CATEGORICAL = [
    "airline",
    "source_city",
    "destination_city",
    "departure_time",
    "arrival_time",
    "stops",
]
NUMERIC = ["days_left", "duration", "price", PRICE_PERCENTILE]
FEATURES = CATEGORICAL + NUMERIC
