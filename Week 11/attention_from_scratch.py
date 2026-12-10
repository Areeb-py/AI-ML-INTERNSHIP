"""Scaled dot-product attention, the core operation of a Transformer.

Every token asks a question (query), every token advertises what it contains (key),
and every token carries information to share (value):

    Attention(Q, K, V) = softmax(Q @ K.T / sqrt(d)) @ V

The softmax weights say how much each token looks at every other token.
"""
import numpy as np
import torch
import torch.nn as nn

np.set_printoptions(precision=2, suppress=True)
rng = np.random.default_rng(0)

tokens = ["the", "cat", "sat", "down"]
d = 4                                      # size of each vector

X = rng.normal(0, 1, (len(tokens), d))     # one embedding per token

# Learned projection matrices (random here)
W_q = rng.normal(0, 1, (d, d))
W_k = rng.normal(0, 1, (d, d))
W_v = rng.normal(0, 1, (d, d))

Q, K, V = X @ W_q, X @ W_k, X @ W_v


def softmax(x):
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


scores = Q @ K.T / np.sqrt(d)              # (4, 4): every token vs every token
weights = softmax(scores)                  # each row adds up to 1
output = weights @ V                       # weighted mix of the values

print("Attention weights (row = token looking, column = token looked at):")
print("        " + "  ".join(f"{t:>5}" for t in tokens))
for t, row in zip(tokens, weights):
    print(f"{t:>6}  " + "  ".join(f"{w:5.2f}" for w in row))
print("Each row sums to:", weights.sum(axis=1))
print("Output shape:", output.shape, "(same as the input: one new vector per token)")

# Causal mask, used by GPT-style models: a token may only look at earlier tokens
mask = np.triu(np.ones((len(tokens), len(tokens))), k=1) * -1e9
causal = softmax(scores + mask)
print("\nWith a causal mask (no looking ahead):")
for t, row in zip(tokens, causal):
    print(f"{t:>6}  " + "  ".join(f"{w:5.2f}" for w in row))

# Multi-head attention in PyTorch: several attention 'heads' in parallel,
# each free to focus on a different kind of relationship
mha = nn.MultiheadAttention(embed_dim=8, num_heads=2, batch_first=True)
x = torch.randn(1, len(tokens), 8)
out, avg_weights = mha(x, x, x)            # self-attention: Q, K and V all come from x
print("\nnn.MultiheadAttention output:", tuple(out.shape), " weights:", tuple(avg_weights.shape))
