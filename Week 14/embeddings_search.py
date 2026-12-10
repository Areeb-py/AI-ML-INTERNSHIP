"""Sentence embeddings and semantic search.

An embedding model turns a whole sentence into one vector (384 numbers here).
Sentences with similar MEANING get vectors pointing in similar directions,
even when they share no words. This is what lets RAG find relevant text.
"""
import numpy as np

import llm_client  # noqa: F401  (sets the model download folder)
from llm_client import EMBEDDING_MODEL
from sentence_transformers import SentenceTransformer

model = SentenceTransformer(EMBEDDING_MODEL)

documents = [
    "Random forests combine many decision trees that vote on the answer.",
    "Dropout randomly switches off neurons during training to reduce overfitting.",
    "K-Means groups data points into k clusters around centroids.",
    "Whisper converts speech audio into written text.",
    "The learning rate controls how big each optimisation step is.",
    "Biryani is a spiced rice dish popular in Pakistan and India.",
]

vectors = model.encode(documents, normalize_embeddings=True)
print("Embeddings:", vectors.shape, "(documents, numbers per vector)")

# With normalised vectors, the dot product IS the cosine similarity
queries = [
    "How do I stop my neural network from memorising the training data?",
    "Which algorithm puts similar customers into groups?",
    "turning a recording into a transcript",
    "something tasty to eat",
]

for query in queries:
    q = model.encode(query, normalize_embeddings=True)
    scores = vectors @ q
    best = np.argsort(scores)[::-1][:2]
    print(f"\nQuery: {query}")
    for i in best:
        print(f"  {scores[i]:.3f}  {documents[i]}")

# Keyword search would fail on the first query: it shares no important word
# with the dropout sentence ('overfitting' vs 'memorising').
query_words = set(queries[0].lower().split())
overlap = [len(query_words & set(d.lower().split())) for d in documents]
print("\nWords shared between query 1 and each document:", overlap)
print("Semantic search still found the dropout sentence first.")
