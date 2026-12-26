"""Forecast passengers on board using only what is known before the boat arrives.

Usage: python src/forecast.py data/passengers.csv data/weather.csv
"""
import sys

import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OrdinalEncoder

TARGET = "passenger_on_board"
CATEGORIES = ["start_pier", "end_pier", "type_id"]
NUMBERS = ["hour", "weekday", "is_weekend", "stop_index", "temp", "humidity", "wind_speed",
           "clouds_all"]


def clean(trips):
    """Remove records that cannot be right, such as negative passenger counts."""
    trips = trips.copy()
    trips["arrival_datetime"] = pd.to_datetime(trips["arrival_datetime"], format="mixed")
    trips["departure_datetime"] = pd.to_datetime(trips["departure_datetime"], format="mixed")
    ok = (trips[TARGET] >= 0) & (trips["embark"] >= 0) & (trips["disembark"] >= 0)
    return trips[ok & (trips["departure_datetime"] >= trips["arrival_datetime"])]


def add_features(trips, weather):
    trips, weather = trips.copy(), weather.copy()
    # Arrival is used because the forecast is needed before the boat has loaded.
    when = trips["arrival_datetime"]
    trips["hour"], trips["weekday"] = when.dt.hour, when.dt.weekday
    trips["is_weekend"] = (trips["weekday"] >= 5).astype(int)
    trips["weather_hour"] = when.dt.floor("h").astype("datetime64[ns]")
    weather["weather_hour"] = pd.to_datetime(weather["dt"], unit="s").dt.floor("h").astype(
        "datetime64[ns]")
    weather = weather.drop_duplicates("weather_hour")
    columns = ["weather_hour", "temp", "humidity", "wind_speed", "clouds_all"]
    return trips.merge(weather[columns], on="weather_hour", how="left", validate="many_to_one")


def split_by_day(df, test_share=0.2):
    """Train on earlier days and test on later ones, as in real use."""
    day = df["arrival_datetime"].dt.normalize()
    days = sorted(day.unique())
    first_test_day = days[int(len(days) * (1 - test_share))]
    return df[day < first_test_day], df[day >= first_test_day]


def baseline(train, test):
    """Simple rule to beat: the usual number for that pier and hour."""
    usual = train.groupby(["start_pier", "hour"])[TARGET].median().rename("usual")
    merged = test.merge(usual, on=["start_pier", "hour"], how="left")["usual"]
    return merged.fillna(train[TARGET].median()).to_numpy()


def evaluate(trips, weather):
    train, test = split_by_day(add_features(clean(trips), weather))
    encode = make_column_transformer(
        (OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CATEGORIES),
        remainder="passthrough")
    model = make_pipeline(encode, HistGradientBoostingRegressor(
        loss="absolute_error", random_state=42))
    columns = CATEGORIES + NUMBERS
    model.fit(train[columns], train[TARGET])
    rows = [("Usual number for pier and hour", baseline(train, test)),
            ("Gradient boosting", model.predict(test[columns]))]
    return pd.DataFrame([{"model": name, "mae": mean_absolute_error(test[TARGET], p),
                          "r2": r2_score(test[TARGET], p)} for name, p in rows]).round(2)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    print(evaluate(pd.read_csv(sys.argv[1]), pd.read_csv(sys.argv[2])).to_string(index=False))
