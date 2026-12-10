"""The local language model, the embedding model and the hybrid search index."""
import math
import re
from collections import Counter

import config  # sets the environment first

from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_ollama import ChatOllama

from documents import load_chunks


class MiniLM(Embeddings):
    def __init__(self):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(config.EMBEDDING_MODEL)

    def embed_documents(self, texts):
        return self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False).tolist()

    def embed_query(self, text):
        return self.embed_documents([text])[0]


def get_llm(max_tokens=250):
    return ChatOllama(model=config.LLM_MODEL, temperature=0, seed=42, reasoning=False, num_predict=max_tokens)


def terms(text):
    """Words and neighbouring pairs, so 'week 11' is one exact term."""
    words = re.findall(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*", text.lower())
    return words + [f"{a} {b}" for a, b in zip(words, words[1:])]


class HybridStore:
    """Meaning (embeddings) and exact words (BM25), combined by reciprocal rank fusion.

    Embeddings find paraphrases but hardly tell 'week 11' from 'week 12';
    keyword search is the opposite. A chunk ranked high in either list wins.
    """

    def __init__(self):
        self.documents = load_chunks()
        self.vectors = InMemoryVectorStore(MiniLM())
        self.vectors.add_documents(self.documents)
        self.counts = [Counter(terms(d.page_content)) for d in self.documents]
        self.lengths = [sum(c.values()) for c in self.counts]
        self.average = sum(self.lengths) / len(self.lengths)
        seen = Counter(t for c in self.counts for t in c)
        total = len(self.documents)
        self.idf = {t: math.log(1 + (total - n + 0.5) / (n + 0.5)) for t, n in seen.items()}

    def keyword_ranking(self, query):
        scores = []
        for i, count in enumerate(self.counts):
            length = 1 - 0.75 + 0.75 * self.lengths[i] / self.average
            score = sum(self.idf[t] * count[t] * 2.5 / (count[t] + 1.5 * length)
                        for t in set(terms(query)) if t in count)
            scores.append((score, i))
        return [i for score, i in sorted(scores, reverse=True) if score > 0]

    def similarity_search_with_score(self, query, k, hybrid=True):
        hits = self.vectors.similarity_search_with_score(query, k=len(self.documents))
        if not hybrid:
            return hits[:k]
        position = {id_: n for n, id_ in enumerate(d.page_content for d, _ in hits)}
        similarity = {d.page_content: s for d, s in hits}
        fused = Counter()
        for i, document in enumerate(self.documents):
            fused[i] = 1 / (60 + position[document.page_content])
        for rank, i in enumerate(self.keyword_ranking(query)):
            fused[i] += 1 / (60 + rank)
        return [(self.documents[i], similarity[self.documents[i].page_content]) for i, _ in fused.most_common(k)]


def build_store():
    return HybridStore()
