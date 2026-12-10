import torch
import torch.nn as nn

torch.manual_seed(0)

batch, seq_length, input_size, hidden_size = 4, 10, 8, 16

# batch_first=True -> tensors are (batch, time steps, features)
x = torch.randn(batch, seq_length, input_size)

rnn = nn.RNN(input_size, hidden_size, batch_first=True)
lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
gru = nn.GRU(input_size, hidden_size, batch_first=True)

out_rnn, h_rnn = rnn(x)
out_lstm, (h_lstm, c_lstm) = lstm(x)      # LSTM also returns a cell state c
out_gru, h_gru = gru(x)

print("Input:", tuple(x.shape), "(batch, time, features)\n")

print("RNN  output:", tuple(out_rnn.shape), " last hidden:", tuple(h_rnn.shape))
print("LSTM output:", tuple(out_lstm.shape), " last hidden:", tuple(h_lstm.shape),
      " cell state:", tuple(c_lstm.shape))
print("GRU  output:", tuple(out_gru.shape), " last hidden:", tuple(h_gru.shape))

# 'output' holds the hidden state at EVERY time step;
# 'last hidden' is only the final one (shape: layers, batch, hidden)
print("\nLast step of output equals the final hidden state:",
      torch.allclose(out_lstm[:, -1], h_lstm[0]))


def count(model):
    return sum(p.numel() for p in model.parameters())


# LSTM has 4 gates, GRU 3, plain RNN 1 -> 4x, 3x and 1x the weights
print("\nParameters:")
print("  RNN: ", count(rnn))
print("  LSTM:", count(lstm), f"({count(lstm) / count(rnn):.0f}x RNN)")
print("  GRU: ", count(gru), f"({count(gru) / count(rnn):.0f}x RNN)")

# Two stacked layers and reading the sequence in both directions
deep_bi = nn.LSTM(input_size, hidden_size, num_layers=2, bidirectional=True, batch_first=True)
out, (h, c) = deep_bi(x)

print("\n2-layer bidirectional LSTM")
print("  output:", tuple(out.shape), "-> hidden size doubled (forward + backward)")
print("  hidden:", tuple(h.shape), "-> (layers x directions, batch, hidden)")

# The usual way to get one summary vector per sequence from a bidirectional LSTM:
# join the last forward state and the last backward state
summary = torch.cat([h[-2], h[-1]], dim=1)
print("  summary vector per sequence:", tuple(summary.shape))
