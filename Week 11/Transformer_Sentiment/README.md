# Transformer Sentiment Classifier — Week 11

DistilBERT, a pretrained Transformer, fine-tuned to classify movie-review sentences (SST-2) as positive or negative, and compared with the Week 10 BiLSTM and TF-IDF baseline on exactly the same 872 test sentences.

## Requirements

- The Week 10 project must have been run first: `compare.py` loads its trained BiLSTM from `Week 10/Sentiment_RNN/models/text_lstm.pth`.
- Libraries:

```powershell
python -m pip install -r requirements.txt
```

## Run order

From the project folder:

```powershell
python src/download_data.py
python src/finetune.py
python src/compare.py
python src/predict.py "What a waste of two hours." "I loved every minute."
```

| Script | What it does | Time on a CPU |
|---|---|---|
| `download_data.py` | Saves SST-2 as CSV files and downloads DistilBERT (~270 MB, once) | a few minutes |
| `finetune.py` | Fine-tunes on 8,000 sentences for 2 epochs (AdamW, lr 2e-5, warm-up, dynamic padding); keeps the best dev epoch | ~50 minutes |
| `compare.py` | DistilBERT vs Week 10's BiLSTM: metrics, agreement, examples, confusion matrices | ~1 minute |
| `predict.py` | Classifies your own sentences | seconds |

## Results (872 test sentences)

| Model | Accuracy | F1 (macro) | Parameters | Labelled training sentences |
|---|---:|---:|---:|---:|
| DistilBERT (fine-tuned) | 87.5% | 0.875 | 66,955,010 | 8,000 |
| BiLSTM (Week 10) | 83.7% | 0.837 | 1,567,234 | ~64,000 |
| TF-IDF + logistic regression (Week 10) | 81.4% | 0.814 | – | ~64,000 |

DistilBERT is 3.8 points more accurate than the BiLSTM with 8× less labelled data, because pretraining already taught it how language works. It is also about 40× larger and about 100× slower to predict on a CPU (35 s vs 0.3 s for the test set).

Of the 872 sentences, both models are right on 681; only DistilBERT on 82; only the BiLSTM on 49; both wrong on 60. DistilBERT's wins are mostly sarcasm, idioms and contrasts.

Example predictions:

```text
positive  (92% positive)  An absolute masterpiece, I was moved to tears.
negative  (4% positive)   The plot was predictable and the acting was wooden.
positive  (84% positive)  Not bad at all, actually quite good.
negative  (13% positive)  I wanted to like it, but it never comes together.
```

## Project structure

```text
Transformer_Sentiment/
├── data/                    sst2_train.csv, sst2_validation.csv
├── models/distilbert-sst2/  fine-tuned model + tokenizer
├── outputs/                 results.json, test_predictions.csv, confusion_matrices.png,
│                            training_curves.png, training_history.json, finetune_log.txt
└── src/
    ├── config.py
    ├── download_data.py
    ├── finetune.py
    ├── compare.py
    └── predict.py
```

## Notes

- Model name: `distilbert/distilbert-base-uncased` (the old short alias failed to download).
- `HF_HUB_DISABLE_XET=1` is set in `config.py` because Hugging Face's newer Xet downloads stalled on this network.
- The "LOAD REPORT" printed when the model loads lists unused weights of the pretraining head; it is harmless.
