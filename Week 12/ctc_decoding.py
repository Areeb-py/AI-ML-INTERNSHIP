"""CTC (Connectionist Temporal Classification), the idea behind wav2vec2.

Audio has many more frames (100 per second) than the text has letters.
A CTC model outputs one prediction PER FRAME, from the letters plus a special
BLANK symbol '_'. To get the text:
    1. collapse repeated symbols:   'hh_e_ll_ll_oo'  -> 'h_e_l_l_o'
    2. remove the blanks:            'h_e_l_l_o'      -> 'hello'
The blank is what allows double letters: 'l_l' stays two l's.
"""
import numpy as np
import torch
import torch.nn as nn

ALPHABET = ["_", "h", "e", "l", "o"]          # index 0 is the blank


def greedy_ctc_decode(frame_predictions):
    text, previous = [], None
    for symbol in frame_predictions:
        if symbol != previous and symbol != "_":
            text.append(symbol)
        previous = symbol
    return "".join(text)


for frames in ["hh_e_ll_ll_oo", "hheell_lloo", "_h_e_l_l_o_", "hhelllo"]:
    print(f"frames {frames:<15} -> '{greedy_ctc_decode(frames)}'")

print("\nNote 'hhelllo' -> 'helo': without a blank between them, repeated l's merge.")

# A model actually outputs a probability for every symbol at every frame.
# Greedy decoding picks the most likely symbol per frame, then collapses.
rng = np.random.default_rng(1)
target = "hh_ee_l_ll_o"
probabilities = np.full((len(target), len(ALPHABET)), 0.05)
for frame, symbol in enumerate(target):
    probabilities[frame, ALPHABET.index(symbol)] = 0.8
probabilities += rng.uniform(0, 0.05, probabilities.shape)
probabilities /= probabilities.sum(axis=1, keepdims=True)

best = [ALPHABET[i] for i in probabilities.argmax(axis=1)]
print("\nMost likely symbol per frame:", "".join(best))
print("Decoded text:", greedy_ctc_decode(best))

# CTC loss: PyTorch adds up the probability of EVERY frame alignment that
# collapses to the correct text, so nobody has to label which frame is which letter.
log_probs = torch.log(torch.tensor(probabilities, dtype=torch.float32)).unsqueeze(1)  # (T, batch, classes)
targets = torch.tensor([[ALPHABET.index(c) for c in "hello"]])
ctc = nn.CTCLoss(blank=0)
loss = ctc(log_probs, targets, input_lengths=torch.tensor([len(target)]), target_lengths=torch.tensor([5]))
wrong = torch.tensor([[ALPHABET.index(c) for c in "hole"]])
loss_wrong = ctc(log_probs, wrong, torch.tensor([len(target)]), torch.tensor([4]))

print(f"\nCTC loss for the correct text 'hello': {loss.item():.3f}")
print(f"CTC loss for a wrong text 'hole':     {loss_wrong.item():.3f}  (higher = less likely)")
