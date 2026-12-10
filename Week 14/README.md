# Week 14 – Embeddings and RAG

## Overview

Grounding a language model's answers in your own documents: sentence embeddings, vector search and Retrieval-Augmented Generation (RAG).

## Topics Covered

- Sentence embeddings and semantic search.
- Chunking strategies and overlap.
- Vector stores with FAISS: exact and approximate search.
- Retrieval quality, guardrails and abstention.
- Evaluating a RAG system.

## Practice Files

| File | What it covers |
|---|---|
| `llm_client.py` | Helper: model settings. |
| `embeddings_search.py` | Search by meaning instead of words. |
| `chunking.py` | Fixed-size, overlapping and heading-based chunks. |
| `vector_store_faiss.py` | NumPy vs FAISS exact vs FAISS approximate search. |

## Practical Project – Internship Q&A Assistant

Answers questions about the internship plan and the Week 02–06 READMEs, with citations and guardrails. See `Internship_QA_Assistant/README.md`.

| Measure | Result |
|---|---:|
| Correct answers with RAG | 73% |
| Correct answers without retrieval | 20% |
| Retrieval hit@4 | 93% |
| Answers with citations | 100% |
| Correct refusals | 100% |

## Tools & Libraries

- Python
- Ollama (qwen3.5:2b)
- Sentence-Transformers
- FAISS
- Pandas

## Key Learning Outcomes

- Used embeddings for semantic search and FAISS for fast vector search.
- Built a complete RAG pipeline with citations and guardrails.
- Measured what retrieval adds, and saw that editing documents can change results.

## Weekly Summary

Built a RAG assistant over the internship documents. Retrieval raised correct answers from 20% to 73%, and every unanswerable or malicious question was refused.
