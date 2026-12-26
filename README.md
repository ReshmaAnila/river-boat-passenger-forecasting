# River Boat Passenger Forecasting

[![Tests](https://github.com/ReshmaAnila/river-boat-passenger-forecasting/actions/workflows/tests.yml/badge.svg)](https://github.com/ReshmaAnila/river-boat-passenger-forecasting/actions/workflows/tests.yml)

Predicting how many passengers will be on board at each stop, from boat journeys and hourly weather. It uses pandas, scikit-learn and XGBoost.

A forecast like this could help with planning staff or choosing which boat to send. That only works if it uses things you know before the boat arrives, and the first version didn't. The results below are from that version, and the section after them explains what was wrong.

## First results

| Model | Average error (passengers) | R² |
|---|---:|---:|
| **Tuned XGBoost** | **13.4** | **0.64** |
| XGBoost | 14.4 | 0.62 |
| Random forest | 14.1 | 0.59 |
| Gradient boosting | 17.6 | 0.51 |
| Linear regression | 24.8 | 0.19 |

These scores are probably too optimistic, for the reasons below.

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
