# Week 10 – Recurrent Networks for Text

## Overview

This week applies recurrent networks to language: turning sentences into padded batches, learning word embeddings, classifying sentiment, and writing one sequence from another.

## Topics Covered

- Tokens, vocabulary and word embeddings.
- Padding and packing sequences of different lengths.
- Bidirectional LSTM and GRU classifiers.
- Sequence-to-sequence models and teacher forcing.
- TF-IDF and majority-class baselines.

## Practice Files

| File | What it covers |
|---|---|
| `sequence_batching.py` | Padding, embedding and packing sentences. |
| `seq2seq_intro.py` | A GRU encoder-decoder that reverses digits. |

## Practical Project – Sentiment RNN

Classifies movie-review sentences (SST-2). See `Sentiment_RNN/README.md`.

| Model | Accuracy |
|---|---:|
| BiGRU | 85.8% |
| BiLSTM | 83.7% |
| TF-IDF + logistic regression | 81.4% |
| Majority class | 50.9% |

## Tools & Libraries

- Python
- PyTorch
- NumPy
- Pandas
- Scikit-learn
- Hugging Face Datasets

## Key Learning Outcomes

- Batched sentences of different lengths correctly.
- Built text classifiers with learned embeddings.
- Understood the encoder-decoder idea that leads to Transformers.
- Saw a validation set that was too optimistic, and why.

## Weekly Summary

Built recurrent text models. A bidirectional GRU reached 85.8% on SST-2, ahead of a strong TF-IDF baseline.
