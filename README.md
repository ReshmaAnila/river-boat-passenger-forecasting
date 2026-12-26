# River Boat Passenger Forecasting

[![Tests](https://github.com/ReshmaAnila/river-boat-passenger-forecasting/actions/workflows/tests.yml/badge.svg)](https://github.com/ReshmaAnila/river-boat-passenger-forecasting/actions/workflows/tests.yml)

**How many passengers will be on board at each stop, and does the weather help predict it?**

A regression project that combines boat journey records with hourly weather, using **Python, pandas, scikit-learn and XGBoost**.

## What a good forecast is for

An operator could use this to plan staff, choose boat sizes and warn passengers about busy sailings. All of that happens before the boat arrives, so the forecast can only use what is known by then.

That was the difficult part. The first model used boarding numbers from the same stop, and its scores gave no hint that anything was wrong.

**Skills shown:** Python, XGBoost, joining journey and weather data, spotting data leakage, testing on later dates

## First results

| Model | Average error (passengers) | R² |
|---|---:|---:|
| **Tuned XGBoost** | **13.4** | **0.64** |
| XGBoost | 14.4 | 0.62 |
| Random forest | 14.1 | 0.59 |
| Gradient boosting | 17.6 | 0.51 |
| Linear regression | 24.8 | 0.19 |

**These scores are probably too optimistic**, for the reasons below.

## Why the first scores were too good

| Problem in the notebook | Fix in [`src/forecast.py`](src/forecast.py) |
|---|---|
| **It used boarding counts as inputs**, which aren't known until the boat has loaded | Use only what is known before arrival |
| **Random split:** stops from the same journey were in both training and test data | Train on earlier days, test on later ones |
| **Impossible values were kept**, such as negative passenger counts | Remove them |
| **"Trip duration" was really a negative waiting time** at the stop | Leave it out |
| **No simple rule to compare with** | Compare with the usual number for that pier and hour |

The corrected code is tested on made-up data. It has not been run on the original data, so there are no new scores yet.

## Run it

```bash
pip install -r requirements.txt
python src/forecast.py data/passengers.csv data/weather.csv
```

## Limitations

- The data covers a short winter period, so it can't show summer demand.
- The model uses the actual weather. A live forecast would have to use predicted weather.

## Data

The journey records are not included, and the operator is not named. The tests use made-up data.
