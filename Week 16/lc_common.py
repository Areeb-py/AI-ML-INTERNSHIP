"""Shared setup for the Week 16 scripts. Import this first.

- The language model is qwen3.5:2b, running on this computer through Ollama.
- LangSmith tracing (LangChain's online logging service) is switched off,
  so no prompts or answers leave the computer.
"""
import os
import sys
from pathlib import Path

os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"
os.environ.setdefault("HF_HOME", str(Path(__file__).resolve().parents[1] / ".cache" / "huggingface"))
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")          # the embedding model is already downloaded
sys.stdout.reconfigure(encoding="utf-8")

from langchain_core.embeddings import Embeddings  # noqa: E402
from langchain_ollama import ChatOllama  # noqa: E402

MODEL = "qwen3.5:2b"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def get_llm(temperature=0.0, max_tokens=200):
    return ChatOllama(
        model=MODEL,
        temperature=temperature,
        num_predict=max_tokens,
        reasoning=False,          # qwen3.5 can write hidden 'thinking' first; too slow on a CPU
        seed=42 if temperature == 0 else None,
    )


class MiniLMEmbeddings(Embeddings):
    """Week 14's embedding model, wrapped in LangChain's Embeddings interface."""

    def __init__(self):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(EMBEDDING_MODEL)

    def embed_documents(self, texts):
        return self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False).tolist()

    def embed_query(self, text):
        return self.embed_documents([text])[0]
