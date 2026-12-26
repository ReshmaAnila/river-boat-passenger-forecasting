"""All data here is made up."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from forecast import CATEGORIES, NUMBERS, add_features, clean, evaluate, split_by_day


def fake_data(days=30):
    rng = np.random.default_rng(0)
    hours = pd.date_range("2030-01-01", periods=days * 24, freq="h")
    weather = pd.DataFrame({"dt": [int(h.timestamp()) for h in hours],
                            "temp": rng.normal(10, 5, len(hours)), "humidity": 70,
                            "wind_speed": 3.0, "clouds_all": 50})
    rows = []
    for h in hours[hours.hour.isin(range(7, 22))]:
        for pier in (1, 2, 3):
            busy = 20 + 30 * (h.hour in (8, 17)) + 10 * pier - 15 * (h.weekday() >= 5)
            rows.append({"arrival_datetime": str(h + pd.Timedelta(minutes=pier * 10)),
                         "departure_datetime": str(h + pd.Timedelta(minutes=pier * 10 + 2)),
                         "embark": 5, "disembark": 5, "start_pier": pier, "end_pier": pier + 1,
                         "type_id": 1, "stop_index": pier,
                         "passenger_on_board": max(0, busy + rng.normal(0, 2))})
    return pd.DataFrame(rows), weather


def test_impossible_records_are_removed():
    trips, _ = fake_data(2)
    trips.loc[0, "passenger_on_board"] = -5
    trips.loc[1, "embark"] = -10
    trips.loc[2, "departure_datetime"] = "2029-01-01"
    assert len(clean(trips)) == len(trips) - 3


def test_test_days_come_after_training_days():
    trips, weather = fake_data(10)
    train, test = split_by_day(add_features(clean(trips), weather))
    assert train["arrival_datetime"].max() < test["arrival_datetime"].min()
    assert test["arrival_datetime"].dt.normalize().nunique() == 2


def test_no_feature_gives_away_the_answer():
    assert not {"embark", "disembark", "net_change", "passenger_on_board"} & set(CATEGORIES + NUMBERS)


def test_model_beats_the_simple_rule():
    result = evaluate(*fake_data()).set_index("model")["mae"]
    assert result["Gradient boosting"] < result["Usual number for pier and hour"]
