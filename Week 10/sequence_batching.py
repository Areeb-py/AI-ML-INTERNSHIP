"""Sequences have different lengths, but a batch must be one rectangular tensor.

Solution: pad short sequences with a special value (0), and tell the RNN the
true lengths so it ignores the padding ("packing").
"""
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence

torch.manual_seed(0)

# Three "sentences" already turned into word numbers (token ids), different lengths
sentences = [
    torch.tensor([5, 12, 7, 3]),
    torch.tensor([8, 2]),
    torch.tensor([4, 9, 11, 6, 10, 1]),
]
lengths = torch.tensor([len(s) for s in sentences])

# Padding: add 0s at the end so every sequence has the length of the longest
padded = pad_sequence(sentences, batch_first=True, padding_value=0)

print("Lengths:", lengths.tolist())
print("Padded batch:\n", padded)

# Embedding layer: turns each token id into a learned vector of 5 numbers.
# padding_idx=0 keeps the padding vector at zero.
embedding = nn.Embedding(num_embeddings=20, embedding_dim=5, padding_idx=0)
embedded = embedding(padded)
print("\nAfter embedding:", tuple(embedded.shape), "(batch, max length, embedding size)")

lstm = nn.LSTM(input_size=5, hidden_size=8, batch_first=True)

# WITHOUT packing, the LSTM also reads the padding zeros at the end
_, (h_plain, _) = lstm(embedded)

# WITH packing, each sequence stops at its true length
packed = pack_padded_sequence(embedded, lengths, batch_first=True, enforce_sorted=False)
packed_out, (h_packed, _) = lstm(packed)
unpacked, _ = pad_packed_sequence(packed_out, batch_first=True)

print("\nFinal hidden state of the short sentence [8, 2]:")
print("  without packing (read 4 padding steps):", h_plain[0, 1, :4].detach().numpy().round(3))
print("  with packing (stopped after 2 steps):  ", h_packed[0, 1, :4].detach().numpy().round(3))

print("\nUnpacked output shape:", tuple(unpacked.shape))
print("Output for the padded positions is zero:", torch.all(unpacked[1, 2:] == 0).item())
