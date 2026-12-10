# Temperature Forecaster — Week 09

Predicts tomorrow's minimum temperature in Melbourne from the previous 30 days with LSTM and GRU models, compared with four baselines.

Data: 3,650 daily minimum temperatures, 1981–1990. 1981–1988 train, 1989 validation, 1990 test.

## Run

```powershell
python -m pip install -r requirements.txt
python src/download_data.py
python src/forecasting.py
```

## Results (test year 1990)

| Model | MAE (°C) | RMSE (°C) |
|---|---:|---:|
| GRU (30-day window) | 1.705 | 2.228 |
| LSTM (30-day window) | 1.723 | 2.233 |
| Linear regression (30 lags) | 1.741 | 2.263 |
| Naive (yesterday) | 2.025 | 2.582 |
| 7-day moving average | 2.037 | 2.633 |
| Seasonal naive (last year) | 2.867 | 3.651 |

The series is split by date, never randomly, and scaled with training statistics only.

![Forecasts](outputs/forecast_plot.png)
