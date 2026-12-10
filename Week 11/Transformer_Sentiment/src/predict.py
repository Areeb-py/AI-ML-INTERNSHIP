"""Classify your own sentences with the fine-tuned model.

    python src/predict.py "What a waste of two hours." "I loved every minute."
"""
import sys

import config  # sets HF_HOME first

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

EXAMPLES = [
    "An absolute masterpiece, I was moved to tears.",
    "The plot was predictable and the acting was wooden.",
    "Not bad at all, actually quite good.",
    "I wanted to like it, but it never comes together.",
]


def main():
    sentences = sys.argv[1:] or EXAMPLES

    tokenizer = AutoTokenizer.from_pretrained(config.FINETUNED_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(config.FINETUNED_DIR)
    model.eval()

    batch = tokenizer(sentences, padding=True, truncation=True, return_tensors="pt")
    with torch.no_grad():
        probabilities = torch.softmax(model(**batch).logits, dim=1)

    for sentence, p in zip(sentences, probabilities):
        label = "positive" if p[1] >= 0.5 else "negative"
        print(f"{label:<9} ({p[1]:.0%} positive)  {sentence}")


if __name__ == "__main__":
    main()
