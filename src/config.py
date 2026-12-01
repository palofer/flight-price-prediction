"""Project-wide configuration and constants.

Every path resolves relative to the repository root, so notebooks can be run
from any working directory.
"""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "flights-dataset"
CLEAN_DATASET_PATH = DATA_DIR / "Clean_Dataset.csv"

# The raw dataset stores prices in Indian Rupees (INR). The project reports in
# USD, so prices are divided by this rate. Approximate average for the dataset
# window (Feb-Mar 2022); change it here if you prefer another documented rate.
INR_PER_USD = 76.0
TARGET_CURRENCY = "USD"

RANDOM_STATE = 42
TEST_SIZE = 0.2

# A single scheduled flight = the same flight number, route and schedule.
# Grouping by this key gives each flight's chronological series over `days_left`.
GROUP_KEY = ["flight", "source_city", "destination_city", "departure_time", "arrival_time"]

# "Route" for price context (low / normal / high) ignores airline and schedule.
ROUTE_KEY = ["source_city", "destination_city"]

# Target / engineered column names.
TARGET_CLASSIFICATION = "bajara_precio"
TARGET_REGRESSION = "precio_min_futuro"
SAVINGS = "ahorro_maximo"
PRICE_PERCENTILE = "percentil_precio"
PRICE_LEVEL = "nivel_precio"

CATEGORICAL_FEATURES = [
    "airline",
    "source_city",
    "destination_city",
    "departure_time",
    "arrival_time",
    "stops",
]
NUMERIC_FEATURES = ["days_left", "duration", "price", PRICE_PERCENTILE]
FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES
