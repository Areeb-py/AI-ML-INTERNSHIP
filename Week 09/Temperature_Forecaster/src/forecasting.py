"""Time-series forecasting: predict tomorrow's minimum temperature.

Compares classical baselines with LSTM and GRU models on the same test year (1990).
"""
import copy
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import Ridge
from torch.utils.data import DataLoader, TensorDataset

import config
from common import count_parameters, save_json, set_seed


# ---------------------------------------------------------------- data
def load_series():
    df = pd.read_csv(config.TEMPS_CSV, parse_dates=["Date"])
    df = df.set_index("Date")
    series = df["Temp"].astype(float)
    print(f"Days: {len(series)}  ({series.index.min().date()} to {series.index.max().date()})")
    return series


def make_windows(values, window):
    """Turn a 1-D series into (past `window` values -> next value) pairs."""
    X = np.lib.stride_tricks.sliding_window_view(values[:-1], window)
    y = values[window:]
    return X, y


def split_windows(series):
    values = series.to_numpy()
    dates = series.index[config.WINDOW:]          # date of each target day
    X, y = make_windows(values, config.WINDOW)

    train = dates <= config.TRAIN_END
    val = (dates > config.TRAIN_END) & (dates <= config.VAL_END)
    test = dates > config.VAL_END

    return {
        "train": (X[train], y[train]),
        "val": (X[val], y[val]),
        "test": (X[test], y[test]),
        "test_dates": dates[test],
    }


def metrics(actual, predicted):
    error = predicted - actual
    return {
        "mae": float(np.abs(error).mean()),
        "rmse": float(np.sqrt((error ** 2).mean())),
    }


# ---------------------------------------------------------------- baselines
def run_baselines(series, splits):
    X_test, y_test = splits["test"]
    results, predictions = {}, {}

    # 1. Naive: tomorrow = today
    predictions["naive (yesterday)"] = X_test[:, -1]

    # 2. Seasonal naive: tomorrow = the same day last year
    shifted = series.shift(365)
    predictions["seasonal naive (last year)"] = shifted.loc[splits["test_dates"]].to_numpy()

    # 3. Moving average of the last 7 days
    predictions["7-day moving average"] = X_test[:, -7:].mean(axis=1)

    # 4. Linear regression on the 30 previous days (a classical ML baseline)
    X_train, y_train = splits["train"]
    ridge = Ridge(alpha=1.0).fit(X_train, y_train)
    predictions["linear regression (30 lags)"] = ridge.predict(X_test)

    for name, pred in predictions.items():
        results[name] = metrics(y_test, pred)

    return results, predictions


# ---------------------------------------------------------------- neural models
class RecurrentForecaster(nn.Module):

    def __init__(self, cell="lstm"):
        super().__init__()
        layer = nn.LSTM if cell == "lstm" else nn.GRU
        self.rnn = layer(input_size=1, hidden_size=config.FORECAST_HIDDEN, batch_first=True)
        self.head = nn.Linear(config.FORECAST_HIDDEN, 1)

    def forward(self, x):
        output, _ = self.rnn(x)                 # (batch, 30, hidden)
        return self.head(output[:, -1]).squeeze(-1)


def train_recurrent(cell, splits, mean, std):
    set_seed()

    def to_tensors(X, y):
        X = torch.tensor((X - mean) / std, dtype=torch.float32).unsqueeze(-1)
        y = torch.tensor((y - mean) / std, dtype=torch.float32)
        return X, y

    X_train, y_train = to_tensors(*splits["train"])
    X_val, y_val = to_tensors(*splits["val"])
    X_test, _ = to_tensors(*splits["test"])

    loader = DataLoader(TensorDataset(X_train, y_train),
                        batch_size=config.FORECAST_BATCH, shuffle=True)

    model = RecurrentForecaster(cell)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.FORECAST_LR)
    loss_fn = nn.MSELoss()

    best_val, best_state, best_epoch = float("inf"), None, 0
    start = time.perf_counter()

    for epoch in range(1, config.FORECAST_EPOCHS + 1):
        model.train()
        for xb, yb in loader:
            loss = loss_fn(model(xb), yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(X_val), y_val).item()

        # Early stopping: remember the weights from the best validation epoch
        if val_loss < best_val:
            best_val, best_state, best_epoch = val_loss, copy.deepcopy(model.state_dict()), epoch

        if epoch % 10 == 0:
            print(f"  {cell.upper()} epoch {epoch:2d}  val MSE (scaled): {val_loss:.4f}")

    seconds = time.perf_counter() - start
    model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        scaled = model(X_test).numpy()

    predictions = scaled * std + mean            # back to degrees Celsius
    info = {"best_epoch": best_epoch, "train_seconds": round(seconds, 1),
            "parameters": count_parameters(model)}
    torch.save(model.state_dict(), config.MODELS_DIR / f"forecaster_{cell}.pth")

    return predictions, info


# ---------------------------------------------------------------- main
def main():
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    series = load_series()
    splits = split_windows(series)
    _, y_test = splits["test"]

    print("Train windows:", len(splits["train"][1]),
          "| validation:", len(splits["val"][1]), "| test:", len(y_test))

    results, predictions = run_baselines(series, splits)

    # Scale with training statistics only (no information from 1989/1990)
    mean = splits["train"][1].mean()
    std = splits["train"][1].std()

    details = {}
    for cell in ("lstm", "gru"):
        print(f"\nTraining {cell.upper()}...")
        pred, info = train_recurrent(cell, splits, mean, std)
        name = f"{cell.upper()} (30-day window)"
        predictions[name] = pred
        results[name] = metrics(y_test, pred)
        details[name] = info

    print(f"\n{'Model':<30}{'MAE (°C)':>10}{'RMSE (°C)':>11}")
    for name, m in sorted(results.items(), key=lambda kv: kv[1]["mae"]):
        print(f"{name:<30}{m['mae']:>10.3f}{m['rmse']:>11.3f}")

    save_json({"test_period": "1990", "results": results, "neural_details": details},
              config.FORECAST_RESULTS)

    # Plot the first 90 days of the test year
    days = 90
    dates = splits["test_dates"][:days]
    plt.figure(figsize=(12, 5))
    plt.plot(dates, y_test[:days], color="black", linewidth=2, label="Actual")
    for name in ["naive (yesterday)", "linear regression (30 lags)", "LSTM (30-day window)", "GRU (30-day window)"]:
        plt.plot(dates, predictions[name][:days], linewidth=1, label=name)
    plt.ylabel("Minimum temperature (°C)")
    plt.title("Forecasts for the first 90 days of 1990")
    plt.legend()
    plt.tight_layout()
    plt.savefig(config.OUTPUTS_DIR / "forecast_plot.png", dpi=130)
    plt.close()

    print("\nSaved:", config.FORECAST_RESULTS)
    print("Saved:", config.OUTPUTS_DIR / "forecast_plot.png")


if __name__ == "__main__":
    main()
