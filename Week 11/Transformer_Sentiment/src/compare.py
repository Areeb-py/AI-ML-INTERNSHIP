"""Compare the fine-tuned DistilBERT with Week 10's BiLSTM on the same 872 test sentences."""
import json
import sys
import time

import config  # sets HF_HOME first

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from transformers import AutoModelForSequenceClassification, AutoTokenizer

LABELS = ["negative", "positive"]


def import_week10():
    """Reuse Week 10's tokenizer and model class instead of copying them.

    Both projects have a file called config.py, so Week 10's code must be
    imported with its OWN config, then this project's config is put back.
    """
    ours = sys.modules.pop("config")
    sys.path.insert(0, str(config.WEEK10_PROJECT / "src"))
    try:
        import text_classification as week10
    finally:
        sys.path.pop(0)
        sys.modules["week10_config"] = sys.modules.pop("config")
        sys.modules["config"] = ours
    return week10


def metrics(labels, predictions):
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(precision_score(labels, predictions)),
        "recall": float(recall_score(labels, predictions)),
        "f1_macro": float(f1_score(labels, predictions, average="macro")),
    }


def predict_transformer(sentences):
    tokenizer = AutoTokenizer.from_pretrained(config.FINETUNED_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(config.FINETUNED_DIR)
    model.eval()

    probabilities = []
    start = time.perf_counter()
    with torch.no_grad():
        for i in range(0, len(sentences), 64):
            batch = tokenizer(sentences[i:i + 64], padding=True, truncation=True,
                              max_length=config.MAX_LEN, return_tensors="pt")
            probabilities.append(torch.softmax(model(**batch).logits, dim=1)[:, 1])
    seconds = time.perf_counter() - start

    params = sum(p.numel() for p in model.parameters())
    return torch.cat(probabilities).numpy(), seconds, params


def predict_lstm(sentences):
    week10 = import_week10()
    checkpoint = torch.load(config.WEEK10_LSTM, weights_only=False)
    vocab = checkpoint["vocab"]
    model = week10.RecurrentClassifier(len(vocab), checkpoint["cell"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    ids, lengths = week10.encode(sentences, vocab)
    start = time.perf_counter()
    with torch.no_grad():
        probabilities = torch.softmax(model(ids, lengths), dim=1)[:, 1]
    seconds = time.perf_counter() - start

    params = sum(p.numel() for p in model.parameters())
    return probabilities.numpy(), seconds, params


def main():
    config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    test = pd.read_csv(config.SST2_TEST_CSV)
    sentences = test.sentence.tolist()
    labels = test.label.to_numpy()

    bert_prob, bert_seconds, bert_params = predict_transformer(sentences)
    lstm_prob, lstm_seconds, lstm_params = predict_lstm(sentences)
    bert_pred = (bert_prob >= 0.5).astype(int)
    lstm_pred = (lstm_prob >= 0.5).astype(int)

    history = json.loads((config.OUTPUTS_DIR / "training_history.json").read_text())
    week10 = json.loads(config.WEEK10_RESULTS.read_text())["results"]

    results = {
        "DistilBERT (fine-tuned)": {
            **metrics(labels, bert_pred), "parameters": bert_params,
            "train_sentences": history["train_sentences"],
            "train_minutes": history["train_minutes"],
            "test_seconds": round(bert_seconds, 1),
        },
        "BiLSTM (Week 10)": {
            **metrics(labels, lstm_pred), "parameters": lstm_params,
            "train_sentences": "~64,000",
            "train_minutes": round(week10["BiLSTM"]["train_seconds"] / 60, 1),
            "test_seconds": round(lstm_seconds, 1),
        },
        "TF-IDF + logistic regression (Week 10)": {
            "accuracy": week10["TF-IDF + logistic regression"]["accuracy"],
            "f1_macro": week10["TF-IDF + logistic regression"]["f1_macro"],
        },
    }

    print(f"{'Model':<40}{'Accuracy':>10}{'F1':>8}{'Params':>14}")
    for name, m in results.items():
        params = f"{m['parameters']:,}" if "parameters" in m else "-"
        print(f"{name:<40}{m['accuracy']:>10.4f}{m['f1_macro']:>8.4f}{params:>14}")

    # Where do the two models disagree?
    test = test.assign(bert=bert_pred, lstm=lstm_pred, bert_prob=bert_prob.round(3), lstm_prob=lstm_prob.round(3))
    only_bert = test[(test.bert == test.label) & (test.lstm != test.label)]
    only_lstm = test[(test.lstm == test.label) & (test.bert != test.label)]
    both_wrong = test[(test.bert != test.label) & (test.lstm != test.label)]

    agreement = {"only_distilbert_correct": len(only_bert), "only_lstm_correct": len(only_lstm),
                 "both_wrong": len(both_wrong), "both_correct": int(((test.bert == test.label) & (test.lstm == test.label)).sum())}
    print("\nAgreement:", agreement)

    print("\nSentences DistilBERT gets right and the BiLSTM gets wrong:")
    for row in only_bert.head(6).itertuples():
        print(f"  [{LABELS[row.label]}] {row.sentence[:110]}")

    print("\nSentences both models get wrong:")
    for row in both_wrong.head(4).itertuples():
        print(f"  [{LABELS[row.label]}] {row.sentence[:110]}")

    test.to_csv(config.OUTPUTS_DIR / "test_predictions.csv", index=False)
    config.RESULTS_JSON.write_text(json.dumps({"results": results, "agreement": agreement}, indent=2))

    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    for axis, (name, pred) in zip(axes, [("DistilBERT", bert_pred), ("BiLSTM (Week 10)", lstm_pred)]):
        ConfusionMatrixDisplay(confusion_matrix(labels, pred), display_labels=LABELS).plot(
            ax=axis, colorbar=False, cmap="Blues")
        axis.set_title(name)
    plt.tight_layout()
    plt.savefig(config.OUTPUTS_DIR / "confusion_matrices.png", dpi=130)
    plt.close(figure)

    print("\nSaved:", config.RESULTS_JSON)


if __name__ == "__main__":
    main()
