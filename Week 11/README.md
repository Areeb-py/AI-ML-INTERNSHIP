# Week 11 – NLP and Transformers

## Overview

This week focused on the Transformer, the architecture behind modern NLP and LLMs, and on transfer learning for text: taking a model pretrained on billions of words and fine-tuning it for a specific task.

The building blocks were first explored one by one (tokenisation, embeddings, attention, the encoder block), then DistilBERT was fine-tuned for sentiment classification and compared with Week 10's LSTM on the same test data.

## Topics Covered

- Tokenisation: word, character and subword (WordPiece).
- Static and contextual word embeddings.
- Scaled dot-product attention, causal masks and multi-head attention.
- The Transformer encoder block: positional encoding, residual connections, layer normalisation, feed-forward layers.
- Pretrained models and the Hugging Face `transformers` library.
- Fine-tuning: classification head, AdamW, learning-rate warm-up and decay, dynamic padding.
- Evaluating and comparing NLP models, including cost and error analysis.

## Practice Files

| File | What it covers |
|---|---|
| `hf_cache.py` | Helper: stores Hugging Face downloads on D: and names the model. |
| `tokenization.py` | Word vs character vs WordPiece tokens, token ids, special tokens, attention masks, padding. |
| `word_embeddings.py` | Cosine similarity between word vectors, nearest neighbours, and context changing the vector for "bank". |
| `attention_from_scratch.py` | Attention computed by hand, with and without a causal mask; PyTorch's multi-head attention. |
| `transformer_block.py` | An encoder block built from its parts and checked against `nn.TransformerEncoderLayer`. |
| `pretrained_model.py` | DistilBERT filling in masked words and producing sentence vectors. |

## Practical Project – Transformer Sentiment Classifier

DistilBERT fine-tuned on SST-2 and compared with the Week 10 BiLSTM. See `Transformer_Sentiment/README.md` for setup and run order.

### Project Workflow

1. Loading SST-2 and the pretrained DistilBERT.
2. Tokenising with dynamic padding.
3. Fine-tuning with AdamW, warm-up and linear decay, keeping the best dev epoch.
4. Comparing with the Week 10 BiLSTM on the same 872 test sentences.
5. Error analysis: where the two models disagree.

### Results

| Model | Accuracy | Labelled training sentences |
|---|---:|---:|
| DistilBERT (fine-tuned) | 87.5% | 8,000 |
| BiLSTM (Week 10) | 83.7% | ~64,000 |
| TF-IDF + logistic regression | 81.4% | ~64,000 |

## Tools & Libraries

- Python
- PyTorch
- Hugging Face Transformers
- Hugging Face Datasets
- Scikit-learn
- Pandas
- Matplotlib

## Key Learning Outcomes

- Understood how subword tokenisation handles any word.
- Saw that static embeddings group words by usage (even opposites like good and bad), and that context fixes this.
- Implemented attention and a Transformer block from scratch.
- Fine-tuned a pretrained Transformer with the standard recipe.
- Learned that pretraining beats much more labelled data, at the cost of size and speed.
- Practised error analysis by comparing two models sentence by sentence.

## Weekly Summary

Built the Transformer's parts from scratch and fine-tuned DistilBERT for sentiment analysis. With only 8,000 labelled sentences it beat the Week 10 BiLSTM trained on 64,000, especially on sarcasm and idioms, while being about 40× larger and much slower on a CPU.
