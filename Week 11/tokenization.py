import re

import hf_cache  # noqa: F401  (sets the download folder)
from hf_cache import MODEL_NAME
from transformers import AutoTokenizer

sentence = "The unbelievably charming film wasn't boring at all!"

# 1. Word-level: split on spaces and punctuation
words = re.findall(r"[a-z0-9']+|[^\sa-z0-9]", sentence.lower())
print("Word tokens:     ", words)

# 2. Character-level: every character is a token
print("Character tokens:", list(sentence.lower())[:20], "...", len(sentence), "in total")

# 3. Subword-level (WordPiece, used by BERT and DistilBERT).
#    Common words stay whole; rare words are split into known pieces,
#    so there are (almost) no unknown words.
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

pieces = tokenizer.tokenize(sentence)
print("WordPiece tokens:", pieces)
print("  '##' means: this piece continues the previous word")

print("\nVocabulary size:", tokenizer.vocab_size)

# Calling the tokenizer gives everything a model needs
encoded = tokenizer(sentence)
print("\nToken ids:     ", encoded["input_ids"])
print("Attention mask:", encoded["attention_mask"])
print("Back to tokens:", tokenizer.convert_ids_to_tokens(encoded["input_ids"]))
print("  [CLS] starts every input, [SEP] ends it")

# A batch of sentences of different lengths: pad and truncate to one shape
batch = tokenizer(
    ["Great movie.", "A long, slow and ultimately disappointing story about nothing."],
    padding=True,
    truncation=True,
    max_length=12,
    return_tensors="pt",
)
print("\nBatch input_ids shape:", tuple(batch["input_ids"].shape))
print(batch["input_ids"])
print("Attention mask (0 = padding the model must ignore):")
print(batch["attention_mask"])

print("\nDecoded back to text:", tokenizer.decode(batch["input_ids"][1], skip_special_tokens=True))
