"""A tiny sequence-to-sequence (encoder-decoder) model that learns to REVERSE digits.

Input:  3 7 1 9 4      Output: 4 9 1 7 3

The ENCODER (a GRU) reads the whole input and squeezes it into one hidden state.
The DECODER (another GRU) starts from that state and writes the output one
token at a time, each time feeding in the token it produced before.
This is the same design early translation systems used.
"""
import torch
import torch.nn as nn

torch.manual_seed(0)

VOCAB = 12            # digits 0-9, plus START (10) and padding token (11, unused)
START = 10
LENGTH = 5
HIDDEN = 64


def make_batch(size):
    source = torch.randint(0, 10, (size, LENGTH))
    target = torch.flip(source, dims=[1])
    return source, target


class Seq2Seq(nn.Module):

    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(VOCAB, 32)
        self.encoder = nn.GRU(32, HIDDEN, batch_first=True)
        self.decoder = nn.GRU(32, HIDDEN, batch_first=True)
        self.out = nn.Linear(HIDDEN, VOCAB)

    def forward(self, source, target=None):
        _, hidden = self.encoder(self.embed(source))       # summary of the input

        token = torch.full((source.size(0), 1), START)      # first decoder input
        logits_per_step = []

        for step in range(LENGTH):
            output, hidden = self.decoder(self.embed(token), hidden)
            logits = self.out(output[:, -1])
            logits_per_step.append(logits)

            # Teacher forcing during training: feed the CORRECT previous token.
            # At prediction time: feed the model's own previous guess.
            if target is not None:
                token = target[:, step:step + 1]
            else:
                token = logits.argmax(dim=1, keepdim=True)

        return torch.stack(logits_per_step, dim=1)          # (batch, LENGTH, VOCAB)


model = Seq2Seq()
optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
loss_fn = nn.CrossEntropyLoss()

for step in range(1, 1501):
    source, target = make_batch(128)
    logits = model(source, target)
    loss = loss_fn(logits.reshape(-1, VOCAB), target.reshape(-1))

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if step % 300 == 0:
        print(f"step {step:4d}  loss {loss.item():.4f}")

# Evaluate without teacher forcing on new random sequences
model.eval()
with torch.no_grad():
    source, target = make_batch(1000)
    predicted = model(source).argmax(dim=2)

token_accuracy = (predicted == target).float().mean().item()
sequence_accuracy = (predicted == target).all(dim=1).float().mean().item()

print(f"\nDigit accuracy:    {token_accuracy:.1%}")
print(f"Whole-sequence accuracy: {sequence_accuracy:.1%}")

for i in range(3):
    print(f"  input {source[i].tolist()} -> output {predicted[i].tolist()} (correct: {target[i].tolist()})")
