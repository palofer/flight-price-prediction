import pandas as pd

from src.models import split_by_flight


def _row(flight, days_left):
    return {
        "flight": flight,
        "source_city": "Delhi",
        "destination_city": "Mumbai",
        "departure_time": "Morning",
        "arrival_time": "Evening",
        "days_left": days_left,
    }


def test_split_by_flight_keeps_whole_flights_together():
    rows = []
    for flight in ["F1", "F2", "F3", "F4", "F5"]:
        for days_left in [4, 3, 2, 1]:
            rows.append(_row(flight, days_left))
    df = pd.DataFrame(rows)

    train, test = split_by_flight(df, test_size=0.4, random_state=0)

    train_flights = set(train["flight"])
    test_flights = set(test["flight"])
    assert train_flights.isdisjoint(test_flights)
    assert train_flights | test_flights == {"F1", "F2", "F3", "F4", "F5"}
    # Every occurrence of a flight stays on one side.
    assert len(train[train["flight"] == list(train_flights)[0]]) == 4
