"""A Transformer encoder block built from its parts, in PyTorch.

    x -> + positional encoding
      -> multi-head self-attention -> add & layer-norm
      -> feed-forward network       -> add & layer-norm
"""
import math

import torch
import torch.nn as nn

torch.manual_seed(0)


class PositionalEncoding(nn.Module):
    """Attention has no sense of order, so we add a unique sine/cosine pattern per position."""

    def __init__(self, d_model, max_len=512):
        super().__init__()
        position = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div)
        pe[:, 1::2] = torch.cos(position * div)
        self.register_buffer("pe", pe)

    def forward(self, x):
        return x + self.pe[: x.size(1)]


class EncoderBlock(nn.Module):

    def __init__(self, d_model=64, heads=4, ff_size=256, dropout=0.1):
        super().__init__()
        self.attention = nn.MultiheadAttention(d_model, heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, ff_size),
            nn.GELU(),
            nn.Linear(ff_size, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, padding_mask=None):
        attended, _ = self.attention(x, x, x, key_padding_mask=padding_mask)
        x = self.norm1(x + self.dropout(attended))           # residual connection
        x = self.norm2(x + self.dropout(self.feed_forward(x)))
        return x


class TinyTransformerClassifier(nn.Module):

    def __init__(self, vocab_size=1000, d_model=64, layers=2, classes=2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.position = PositionalEncoding(d_model)
        self.blocks = nn.ModuleList([EncoderBlock(d_model) for _ in range(layers)])
        self.classifier = nn.Linear(d_model, classes)

    def forward(self, ids):
        x = self.position(self.embedding(ids))
        for block in self.blocks:
            x = block(x)
        return self.classifier(x[:, 0])          # use the first token, like BERT's [CLS]


ids = torch.randint(0, 1000, (3, 12))            # 3 sentences, 12 tokens each
model = TinyTransformerClassifier()

print("Input ids:", tuple(ids.shape))
x = model.position(model.embedding(ids))
print("After embedding + positions:", tuple(x.shape))
for i, block in enumerate(model.blocks, 1):
    x = block(x)
    print(f"After encoder block {i}:", tuple(x.shape), "(shape never changes)")
print("Logits:", tuple(model(ids).shape))

ours = sum(p.numel() for p in model.blocks[0].parameters())
builtin = nn.TransformerEncoderLayer(64, 4, 256, batch_first=True, activation="gelu")
theirs = sum(p.numel() for p in builtin.parameters())
print(f"\nParameters in one block - ours: {ours:,}  nn.TransformerEncoderLayer: {theirs:,}")

print("\nFor scale: DistilBERT uses 6 such blocks with d_model=768 and 12 heads (66 million parameters).")
