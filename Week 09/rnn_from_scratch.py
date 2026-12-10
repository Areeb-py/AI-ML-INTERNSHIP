"""A recurrent neural network (RNN) cell written by hand in NumPy.

An RNN reads a sequence one step at a time. It keeps a hidden state h,
a small vector that acts as its memory of everything read so far:

    h_t = tanh(x_t @ W_x + h_(t-1) @ W_h + b)

The SAME weights W_x, W_h and b are used at every time step.
"""
import numpy as np

rng = np.random.default_rng(42)

input_size = 3      # numbers per time step (e.g. 3 sensor readings)
hidden_size = 4     # size of the memory vector
seq_length = 5      # number of time steps

W_x = rng.normal(0, 0.5, (input_size, hidden_size))    # input -> hidden
W_h = rng.normal(0, 0.5, (hidden_size, hidden_size))   # hidden -> hidden (the memory loop)
b = np.zeros(hidden_size)

# One sequence: 5 time steps, 3 numbers each
sequence = rng.normal(0, 1, (seq_length, input_size))

h = np.zeros(hidden_size)          # memory starts empty
all_states = []

for t, x_t in enumerate(sequence):
    h = np.tanh(x_t @ W_x + h @ W_h + b)
    all_states.append(h)
    print(f"step {t}: input {np.round(x_t, 2)} -> hidden {np.round(h, 3)}")

all_states = np.array(all_states)

print("\nAll hidden states shape:", all_states.shape, "(time steps, hidden size)")
print("Final hidden state (a summary of the whole sequence):", np.round(h, 3))

# The weights do not grow with the sequence length:
params = W_x.size + W_h.size + b.size
print("\nNumber of weights:", params, "- the same for a sequence of 5 or 5,000 steps")

# Changing only the FIRST input changes the final state too: the network remembers
changed = sequence.copy()
changed[0] += 1.0
h2 = np.zeros(hidden_size)
for x_t in changed:
    h2 = np.tanh(x_t @ W_x + h2 @ W_h + b)
print("Final state after changing step 0:", np.round(h2, 3))
print("Difference:", np.round(np.abs(h2 - h).sum(), 4))
