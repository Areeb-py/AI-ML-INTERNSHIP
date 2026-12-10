"""Why plain RNNs forget: the vanishing gradient, measured.

For sequences of different lengths we ask: how much does the LAST output
change when we nudge the FIRST input? That is the gradient of the output with
respect to the first input. If it is close to zero, the network cannot learn
anything that depends on the beginning of a long sequence.
"""
import torch
import torch.nn as nn

torch.manual_seed(0)

input_size, hidden_size = 8, 32

models = {
    "RNN": nn.RNN(input_size, hidden_size, batch_first=True),
    "LSTM": nn.LSTM(input_size, hidden_size, batch_first=True),
    "GRU": nn.GRU(input_size, hidden_size, batch_first=True),
}

lengths = [5, 20, 50, 100, 200]

print(f"{'length':>8}" + "".join(f"{name:>14}" for name in models))

for length in lengths:
    row = f"{length:>8}"

    for name, model in models.items():
        x = torch.randn(1, length, input_size, requires_grad=True)

        outputs, _ = model(x)
        last_output = outputs[0, -1].sum()     # one number from the last step

        last_output.backward()

        # Size of the gradient that reached the very first time step
        first_step_grad = x.grad[0, 0].abs().mean().item()
        row += f"{first_step_grad:>14.2e}"

    print(row)

print("\nRead each column top to bottom: the bigger the number, the better the first")
print("input can still influence the last output (1e-10 means almost no signal).")
print("All three fade because these networks are untrained, but the plain RNN fades")
print("fastest. During training an LSTM's forget gate can learn to keep information,")
print("which a plain RNN has no mechanism for.")
