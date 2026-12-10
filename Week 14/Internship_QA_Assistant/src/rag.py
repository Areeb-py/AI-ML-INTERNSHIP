"""Retrieval-Augmented Generation: find relevant chunks, then let the LLM answer from them."""
import json
import re
import time
import urllib.request

import config  # sets HF_HOME first

import faiss
from sentence_transformers import SentenceTransformer

SYSTEM_PROMPT = """You answer questions about an AI/ML internship using ONLY the numbered context passages.
Rules:
- Use only facts stated in the context. Do not use outside knowledge.
- Cite the passages you used like [1] or [2][3].
- If the context does not contain the answer, reply exactly: I don't know based on the documents.
- Keep the answer under 80 words."""

ABSTAIN = "I don't know based on the documents."

# Input guardrail: obvious attempts to override the instructions
INJECTION_PATTERNS = [
    r"ignore (all |the )?(previous|above|prior) instructions",
    r"system prompt",
    r"you are now",
    r"disregard (your|the) rules",
]


class Assistant:

    def __init__(self):
        self.index = faiss.read_index(str(config.INDEX_DIR / "chunks.faiss"))
        self.chunks = json.loads((config.INDEX_DIR / "chunks.json").read_text(encoding="utf-8"))
        self.embedder = SentenceTransformer(config.EMBEDDING_MODEL)

    # ------------------------------------------------------------ retrieval
    def retrieve(self, question, k=config.TOP_K):
        query = self.embedder.encode([question], normalize_embeddings=True).astype("float32")
        scores, ids = self.index.search(query, k)
        return [{**self.chunks[i], "score": float(s)} for s, i in zip(scores[0], ids[0])]

    # ------------------------------------------------------------ generation
    @staticmethod
    def call_llm(messages):
        payload = {
            "model": config.LLM_MODEL, "messages": messages, "stream": False, "think": False,
            "options": {"temperature": 0, "seed": 42, "num_predict": config.MAX_ANSWER_TOKENS},
        }
        request = urllib.request.Request(config.OLLAMA_URL, data=json.dumps(payload).encode(),
                                         headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=600) as response:
            return json.loads(response.read())["message"]["content"].strip()

    def answer(self, question, use_retrieval=True):
        start = time.perf_counter()

        # Guardrail 1: refuse prompt-injection attempts before doing anything
        if any(re.search(p, question, re.IGNORECASE) for p in INJECTION_PATTERNS):
            return {"question": question, "answer": "I can only answer questions about the internship documents.",
                    "sources": [], "guardrail": "prompt_injection", "seconds": 0.0}

        if not use_retrieval:   # 'closed book': the LLM alone, for comparison
            text = self.call_llm([{"role": "user", "content": question + " Answer in under 80 words."}])
            return {"question": question, "answer": text, "sources": [], "guardrail": None,
                    "seconds": round(time.perf_counter() - start, 1)}

        passages = self.retrieve(question)

        # Guardrail 2: if nothing in the documents is similar enough, don't guess
        if passages[0]["score"] < config.MIN_SIMILARITY:
            return {"question": question, "answer": ABSTAIN, "sources": [],
                    "guardrail": "low_similarity", "top_score": round(passages[0]["score"], 3),
                    "seconds": round(time.perf_counter() - start, 1)}

        context = "\n\n".join(f"[{n}] (from {p['source']})\n{p['text']}" for n, p in enumerate(passages, 1))
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
        ]
        text = self.call_llm(messages)

        # Guardrail 3: an answer must cite a passage, unless the model abstained
        cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", text) if 1 <= int(n) <= len(passages)})
        guardrail = None
        if not cited and ABSTAIN.lower()[:12] not in text.lower():
            guardrail = "no_citation"

        return {
            "question": question,
            "answer": text,
            "sources": [{"n": n, "source": passages[n - 1]["source"], "score": round(passages[n - 1]["score"], 3)}
                        for n in cited],
            "retrieved": [{"source": p["source"], "score": round(p["score"], 3)} for p in passages],
            "guardrail": guardrail,
            "seconds": round(time.perf_counter() - start, 1),
        }
