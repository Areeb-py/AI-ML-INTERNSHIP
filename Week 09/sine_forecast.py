"""Forecasting the next value of a noisy sine wave with an LSTM.

Time series become supervised learning with a sliding window:
use the last 20 values (input) to predict the next value (target).
"""
import numpy as np
import torch
import torch.nn as nn

torch.manual_seed(0)
rng = np.random.default_rng(0)

# 1,000 points of a sine wave with a little noise
t = np.arange(1000)
series = np.sin(t * 0.1) + rng.normal(0, 0.05, len(t))

WINDOW = 20


def make_windows(values, window):
    X, y = [], []
    for start in range(len(values) - window):
        X.append(values[start:start + window])
        y.append(values[start + window])
    return np.array(X), np.array(y)


X, y = make_windows(series, WINDOW)

# Time series must be split in time order: train on the past, test on the future
split = 800
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

print("Windows:", X.shape, "-> each has", WINDOW, "past values")

# (samples, time steps, 1 feature)
to_tensor = lambda a: torch.tensor(a, dtype=torch.float32).unsqueeze(-1)
X_train_t, X_test_t = to_tensor(X_train), to_tensor(X_test)
y_train_t = torch.tensor(y_train, dtype=torch.float32).unsqueeze(-1)


class Forecaster(nn.Module):

    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(input_size=1, hidden_size=32, batch_first=True)
        self.head = nn.Linear(32, 1)

    def forward(self, x):
        output, _ = self.lstm(x)
        return self.head(output[:, -1])     # use the state after the last step


model = Forecaster()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
loss_fn = nn.MSELoss()

for epoch in range(1, 61):
    model.train()
    loss = loss_fn(model(X_train_t), y_train_t)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if epoch % 15 == 0:
        print(f"Epoch {epoch:2d}  train MSE: {loss.item():.4f}")

model.eval()
with torch.no_grad():
    predictions = model(X_test_t).squeeze(-1).numpy()

mae_lstm = np.abs(predictions - y_test).mean()

# Baseline: "tomorrow equals today" (repeat the last value of the window)
naive = X_test[:, -1]
mae_naive = np.abs(naive - y_test).mean()

print(f"\nTest MAE - LSTM:           {mae_lstm:.4f}")
print(f"Test MAE - naive baseline: {mae_naive:.4f}")
print("\nFirst 5 test points:")
for real, pred in zip(y_test[:5], predictions[:5]):
    print(f"  actual {real:+.3f}   predicted {pred:+.3f}")
