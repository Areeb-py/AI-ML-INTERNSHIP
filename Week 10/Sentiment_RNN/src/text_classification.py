"""Sentiment classification of movie-review sentences (SST-2).

Compares classical baselines (majority class, TF-IDF + logistic regression)
with bidirectional LSTM and GRU classifiers trained from scratch.
"""
import copy
import re
import time
from collections import Counter

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from torch.nn.utils.rnn import pack_padded_sequence
from torch.utils.data import DataLoader, TensorDataset

import config
from common import count_parameters, save_json, set_seed

PAD, UNK = 0, 1
TOKEN_PATTERN = re.compile(r"[a-z0-9']+|[^\sa-z0-9]")


# ---------------------------------------------------------------- data
def load_data():
    train = pd.read_csv(config.SST2_TRAIN_CSV)
    test = pd.read_csv(config.SST2_TEST_CSV)

    # Hold back 5% of the training sentences as a dev set for early stopping,
    # so the test set is only used once, for the final numbers.
    dev = train.sample(frac=config.DEV_FRACTION, random_state=config.SEED)
    train = train.drop(dev.index)

    print(f"Train: {len(train)}  Dev: {len(dev)}  Test: {len(test)}")
    print(f"Positive share in train: {train.label.mean():.1%}")
    return train, dev, test


def tokenize(text):
    return TOKEN_PATTERN.findall(str(text).lower())


def build_vocab(sentences):
    counts = Counter(token for s in sentences for token in tokenize(s))
    vocab = {"<pad>": PAD, "<unk>": UNK}
    for token, count in counts.most_common():
        if count >= config.MIN_FREQ:
            vocab[token] = len(vocab)
    return vocab


def encode(sentences, vocab):
    """Sentences -> padded tensor of token ids, plus the true lengths."""
    ids = np.zeros((len(sentences), config.MAX_LEN), dtype=np.int64)
    lengths = np.zeros(len(sentences), dtype=np.int64)
    for row, sentence in enumerate(sentences):
        tokens = [vocab.get(t, UNK) for t in tokenize(sentence)][:config.MAX_LEN] or [UNK]
        ids[row, :len(tokens)] = tokens
        lengths[row] = len(tokens)
    return torch.tensor(ids), torch.tensor(lengths)


def scores(labels, predictions):
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "f1_macro": float(f1_score(labels, predictions, average="macro")),
    }


# ---------------------------------------------------------------- baselines
def run_baselines(train, test):
    results = {}

    majority = int(train.label.mode()[0])
    results["majority class"] = scores(test.label, np.full(len(test), majority))

    start = time.perf_counter()
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    X_train = vectorizer.fit_transform(train.sentence)
    X_test = vectorizer.transform(test.sentence)
    classifier = LogisticRegression(max_iter=2000, C=4.0).fit(X_train, train.label)
    results["TF-IDF + logistic regression"] = scores(test.label, classifier.predict(X_test))
    results["TF-IDF + logistic regression"]["train_seconds"] = round(time.perf_counter() - start, 1)

    return results


# ---------------------------------------------------------------- neural models
class RecurrentClassifier(nn.Module):

    def __init__(self, vocab_size, cell="lstm"):
        super().__init__()
        self.cell = cell
        layer = nn.LSTM if cell == "lstm" else nn.GRU
        self.embedding = nn.Embedding(vocab_size, config.EMBED_DIM, padding_idx=PAD)
        self.rnn = layer(config.EMBED_DIM, config.TEXT_HIDDEN, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(0.3)
        self.out = nn.Linear(2 * config.TEXT_HIDDEN, 2)

    def forward(self, ids, lengths):
        embedded = self.dropout(self.embedding(ids))
        packed = pack_padded_sequence(embedded, lengths, batch_first=True, enforce_sorted=False)
        _, hidden = self.rnn(packed)
        if self.cell == "lstm":
            hidden = hidden[0]                     # LSTM returns (hidden, cell)
        # Join the last forward state and the last backward state
        summary = torch.cat([hidden[-2], hidden[-1]], dim=1)
        return self.out(self.dropout(summary))


def predict(model, ids, lengths, batch=512):
    model.eval()
    outputs = []
    with torch.no_grad():
        for start in range(0, len(ids), batch):
            logits = model(ids[start:start + batch], lengths[start:start + batch])
            outputs.append(logits.argmax(dim=1))
    return torch.cat(outputs).numpy()


def train_recurrent(cell, vocab, train, dev, test):
    set_seed()

    train_ids, train_len = encode(train.sentence, vocab)
    dev_ids, dev_len = encode(dev.sentence, vocab)
    test_ids, test_len = encode(test.sentence, vocab)
    train_labels = torch.tensor(train.label.to_numpy())

    loader = DataLoader(TensorDataset(train_ids, train_len, train_labels),
                        batch_size=config.TEXT_BATCH, shuffle=True)

    model = RecurrentClassifier(len(vocab), cell)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.TEXT_LR)
    loss_fn = nn.CrossEntropyLoss()

    best_dev, best_state, best_epoch = -1.0, None, 0
    start = time.perf_counter()

    for epoch in range(1, config.TEXT_EPOCHS + 1):
        model.train()
        total = 0.0
        for ids, lengths, labels in loader:
            loss = loss_fn(model(ids, lengths), labels)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)   # keeps RNN training stable
            optimizer.step()
            total += loss.item() * len(labels)

        dev_acc = accuracy_score(dev.label, predict(model, dev_ids, dev_len))
        print(f"  {cell.upper()} epoch {epoch}  train loss {total / len(train):.4f}  dev accuracy {dev_acc:.4f}")

        if dev_acc > best_dev:
            best_dev, best_state, best_epoch = dev_acc, copy.deepcopy(model.state_dict()), epoch

    seconds = time.perf_counter() - start
    model.load_state_dict(best_state)

    result = scores(test.label, predict(model, test_ids, test_len))
    result.update({"best_epoch": best_epoch, "train_seconds": round(seconds, 1),
                   "parameters": count_parameters(model)})

    torch.save({"state_dict": model.state_dict(), "vocab": vocab, "cell": cell},
               config.MODELS_DIR / f"text_{cell}.pth")
    return result


# ---------------------------------------------------------------- main
def main():
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    train, dev, test = load_data()
    vocab = build_vocab(train.sentence)
    print("Vocabulary size:", len(vocab))

    results = run_baselines(train, test)

    for cell in ("lstm", "gru"):
        print(f"\nTraining bidirectional {cell.upper()}...")
        results[f"BiLSTM" if cell == "lstm" else "BiGRU"] = train_recurrent(cell, vocab, train, dev, test)

    print(f"\n{'Model':<32}{'Accuracy':>10}{'F1 (macro)':>12}")
    for name, m in results.items():
        print(f"{name:<32}{m['accuracy']:>10.4f}{m['f1_macro']:>12.4f}")

    save_json({"test_set": "SST-2 validation split (872 sentences)",
               "vocab_size": len(vocab), "results": results}, config.TEXT_RESULTS)
    print("\nSaved:", config.TEXT_RESULTS)


if __name__ == "__main__":
    main()
