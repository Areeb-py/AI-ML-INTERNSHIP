"""Word embeddings: every token is a vector, and similar words get similar vectors.

We borrow the embedding table of DistilBERT (one 768-number vector per token)
and measure similarity with the cosine: 1 = same direction, 0 = unrelated.
"""
import torch
import torch.nn.functional as F

import hf_cache  # noqa: F401
from hf_cache import MODEL_NAME
from transformers import AutoModel, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModel.from_pretrained(MODEL_NAME)

table = model.get_input_embeddings().weight.detach()     # (vocab size, 768)
print("Embedding table:", tuple(table.shape), "-> one vector of", table.shape[1], "numbers per token")


def vector(word):
    return table[tokenizer.convert_tokens_to_ids(word)]


def similarity(a, b):
    return F.cosine_similarity(vector(a), vector(b), dim=0).item()


pairs = [("good", "great"), ("good", "bad"), ("good", "banana"),
         ("movie", "film"), ("movie", "car"), ("king", "queen"), ("paris", "london")]

print("\nCosine similarity")
for a, b in pairs:
    print(f"  {a:>6} - {b:<7} {similarity(a, b):.3f}")

# Nearest neighbours of a word in the whole vocabulary
for word in ["happy", "terrible", "actor"]:
    sims = F.cosine_similarity(table, vector(word).unsqueeze(0), dim=1)
    best = sims.topk(6).indices.tolist()
    neighbours = [tokenizer.convert_ids_to_tokens(i) for i in best if tokenizer.convert_ids_to_tokens(i) != word][:5]
    print(f"\nClosest to '{word}':", neighbours)

# Static vs contextual: the input table gives 'bank' ONE vector,
# but the transformer's output depends on the sentence around it.
sentences = ["he sat on the river bank.", "she deposited money at the bank.", "the bank approved my loan."]
outputs = []
for s in sentences:
    enc = tokenizer(s, return_tensors="pt")
    with torch.no_grad():
        hidden = model(**enc).last_hidden_state[0]
    position = enc["input_ids"][0].tolist().index(tokenizer.convert_tokens_to_ids("bank"))
    outputs.append(hidden[position])

print("\nContextual vectors for 'bank' (after the transformer):")
print(f"  river bank vs money bank: {F.cosine_similarity(outputs[0], outputs[1], dim=0):.3f}")
print(f"  money bank vs loan bank:  {F.cosine_similarity(outputs[1], outputs[2], dim=0):.3f}")
print("  The two financial meanings are closer to each other than to the river meaning.")
