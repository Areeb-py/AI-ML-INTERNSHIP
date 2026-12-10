"""Using a pretrained Transformer before fine-tuning it.

DistilBERT was pretrained by hiding words and guessing them (masked language
modelling). So, out of the box, it can fill in blanks, and its output vectors
describe the meaning of a sentence. It knows nothing yet about sentiment labels.
"""
import time

import torch

import hf_cache  # noqa: F401
from hf_cache import MODEL_NAME
from transformers import AutoModel, AutoTokenizer, pipeline

# 1. Fill-mask: the task DistilBERT was pretrained on
fill = pipeline("fill-mask", model=MODEL_NAME)

for text in ["The movie was absolutely [MASK].",
             "Paris is the capital of [MASK].",
             "I went to the [MASK] to buy some bread."]:
    guesses = fill(text, top_k=3)
    print(text)
    for g in guesses:
        print(f"   {g['token_str']:<10} {g['score']:.3f}")

# 2. Sentence vectors: the [CLS] output, a 768-number summary of the sentence
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModel.from_pretrained(MODEL_NAME)
model.eval()

params = sum(p.numel() for p in model.parameters())
print(f"\nDistilBERT parameters: {params:,}")

batch = tokenizer(["A wonderful, moving film.", "A dull and lifeless film."],
                  padding=True, return_tensors="pt")

start = time.perf_counter()
with torch.no_grad():
    output = model(**batch)
elapsed = (time.perf_counter() - start) * 1000

print("last_hidden_state:", tuple(output.last_hidden_state.shape), "(sentences, tokens, 768)")
print(f"Forward pass for 2 sentences on CPU: {elapsed:.0f} ms")

cls = output.last_hidden_state[:, 0]
print("Sentence vectors:", tuple(cls.shape))
print("\nThese vectors are what a classification head learns from during fine-tuning.")
