# Sentiment RNN — Week 10

Bidirectional LSTM and GRU classifiers for movie-review sentences (SST-2), compared with two baselines.

## Run

```powershell
python -m pip install -r requirements.txt
python src/download_data.py
python src/text_classification.py
```

Training takes 10–20 minutes on a CPU.

## Results (872 test sentences)

| Model | Accuracy | F1 (macro) |
|---|---:|---:|
| BiGRU | 85.8% | 0.858 |
| BiLSTM | 83.7% | 0.837 |
| TF-IDF + logistic regression | 81.4% | 0.814 |
| Majority class | 50.9% | 0.337 |

- The dev set comes from SST-2's training data, which contains fragments of the same sentences, so dev accuracy (about 93%) is optimistic.
- `models/text_lstm.pth` also stores the vocabulary. The Week 11 project loads it for its comparison, so run this project first.
