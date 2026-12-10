"""Fine-tune DistilBERT for sentiment classification on SST-2."""
import json
import random
import time

import config  # sets HF_HOME first

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)


def set_seed(seed=config.SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_splits():
    full = pd.read_csv(config.SST2_TRAIN_CSV)
    shuffled = full.sample(frac=1.0, random_state=config.SEED).reset_index(drop=True)
    dev = shuffled.iloc[:config.DEV_SIZE]
    train = shuffled.iloc[config.DEV_SIZE:config.DEV_SIZE + config.TRAIN_SUBSET]
    print(f"Training sentences: {len(train)} (of {len(full)})   Dev sentences: {len(dev)}")
    return train, dev


def make_loader(df, tokenizer, shuffle):
    encoded = tokenizer(list(df.sentence), truncation=True, max_length=config.MAX_LEN)
    items = [
        {"input_ids": ids, "attention_mask": mask, "labels": label}
        for ids, mask, label in zip(encoded["input_ids"], encoded["attention_mask"], df.label)
    ]

    def collate(batch):
        # Pad each batch only to its own longest sentence (faster than padding to 64)
        padded = tokenizer.pad(
            [{"input_ids": b["input_ids"], "attention_mask": b["attention_mask"]} for b in batch],
            return_tensors="pt",
        )
        padded["labels"] = torch.tensor([b["labels"] for b in batch])
        return padded

    return DataLoader(items, batch_size=config.BATCH_SIZE, shuffle=shuffle, collate_fn=collate)


def evaluate(model, loader):
    model.eval()
    predictions, labels = [], []
    with torch.no_grad():
        for batch in loader:
            logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
            predictions.extend(logits.argmax(dim=1).tolist())
            labels.extend(batch["labels"].tolist())
    return accuracy_score(labels, predictions)


def main():
    set_seed()
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(max(1, torch.get_num_threads()))

    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAME)

    # The pretrained body plus a NEW, randomly initialised classification head (2 outputs)
    model = AutoModelForSequenceClassification.from_pretrained(config.MODEL_NAME, num_labels=2)

    train, dev = load_splits()
    train_loader = make_loader(train, tokenizer, shuffle=True)
    dev_loader = make_loader(dev, tokenizer, shuffle=False)

    # AdamW = Adam with proper weight decay; the standard optimizer for Transformers
    no_decay = ("bias", "LayerNorm.weight")
    groups = [
        {"params": [p for n, p in model.named_parameters() if not n.endswith(no_decay)],
         "weight_decay": config.WEIGHT_DECAY},
        {"params": [p for n, p in model.named_parameters() if n.endswith(no_decay)],
         "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(groups, lr=config.LEARNING_RATE)

    # Learning rate rises for the first 10% of steps (warm-up), then falls to zero
    total_steps = len(train_loader) * config.EPOCHS
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(config.WARMUP_FRACTION * total_steps), total_steps
    )

    print(f"Steps per epoch: {len(train_loader)}   total: {total_steps}")
    print(f"Dev accuracy before fine-tuning: {evaluate(model, dev_loader):.4f}  (random head)\n")

    history = {"step": [], "loss": [], "lr": [], "dev_accuracy": []}
    best_dev, step = -1.0, 0
    start = time.perf_counter()

    for epoch in range(1, config.EPOCHS + 1):
        model.train()
        running = 0.0

        for batch in train_loader:
            # Passing labels makes the model compute the cross-entropy loss itself
            output = model(**batch)
            output.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

            step += 1
            running += output.loss.item()
            if step % 25 == 0:
                history["step"].append(step)
                history["loss"].append(running / 25)
                history["lr"].append(scheduler.get_last_lr()[0])
                minutes = (time.perf_counter() - start) / 60
                print(f"  epoch {epoch} step {step:4d}/{total_steps}  loss {running / 25:.4f}  ({minutes:.1f} min)")
                running = 0.0

        dev_acc = evaluate(model, dev_loader)
        history["dev_accuracy"].append(dev_acc)
        print(f"Epoch {epoch} dev accuracy: {dev_acc:.4f}\n")

        if dev_acc > best_dev:
            best_dev = dev_acc
            model.save_pretrained(config.FINETUNED_DIR)
            tokenizer.save_pretrained(config.FINETUNED_DIR)

    train_minutes = (time.perf_counter() - start) / 60
    print(f"Fine-tuning took {train_minutes:.1f} minutes. Best dev accuracy: {best_dev:.4f}")
    print("Saved model to:", config.FINETUNED_DIR)

    (config.OUTPUTS_DIR / "training_history.json").write_text(json.dumps(
        {"history": history, "train_minutes": round(train_minutes, 1), "best_dev_accuracy": best_dev,
         "train_sentences": len(train)}, indent=2))

    figure, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.plot(history["step"], history["loss"])
    ax1.set_title("Training loss (average of 25 steps)")
    ax1.set_xlabel("Step")
    ax2.plot(history["step"], history["lr"], color="tab:orange")
    ax2.set_title("Learning rate: warm-up, then linear decay")
    ax2.set_xlabel("Step")
    plt.tight_layout()
    plt.savefig(config.OUTPUTS_DIR / "training_curves.png", dpi=130)
    plt.close(figure)


if __name__ == "__main__":
    main()
