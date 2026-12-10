# Week 09 – RNN, LSTM and GRU for Time Series

## Overview

Recurrent networks read data in order and carry a memory. This week builds them up piece by piece and uses them to forecast a real time series, compared with classical baselines.

## Topics Covered

- Recurrent networks and the hidden state.
- The vanishing gradient problem.
- LSTM and GRU gates.
- Stacked and bidirectional layers.
- Sliding windows and time-based splits.
- Forecasting baselines and early stopping.

## Practice Files

| File | What it covers |
|---|---|
| `rnn_from_scratch.py` | An RNN cell in NumPy. |
| `vanishing_gradients.py` | How strongly the first input still affects the last output for RNN, LSTM and GRU. |
| `rnn_lstm_gru_layers.py` | Shapes and parameter counts of PyTorch's recurrent layers. |
| `sine_forecast.py` | An LSTM forecasting a noisy sine wave. |

## Practical Project – Temperature Forecaster

Predicts tomorrow's minimum temperature in Melbourne. See `Temperature_Forecaster/README.md`.

| Model | MAE (°C) |
|---|---:|
| GRU | 1.705 |
| LSTM | 1.723 |
| Linear regression | 1.741 |
| Yesterday's value | 2.025 |

## Tools & Libraries

- Python
- PyTorch
- NumPy
- Pandas
- Scikit-learn
- Matplotlib

## Key Learning Outcomes

- Understood how a recurrent network carries a memory.
- Measured why plain RNNs forget.
- Turned forecasting into supervised learning with sliding windows.
- Learned to split time series by date and to compare with baselines.

## Weekly Summary

Built recurrent models and used them for forecasting. GRU and LSTM beat every baseline, but linear regression only by a small margin.
