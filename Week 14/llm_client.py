"""A minimal client for the local Ollama server, using only the standard library.

Ollama runs language models on your own computer and listens on
http://localhost:11434. We send it JSON and get JSON back.
"""
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

# Hugging Face models (embeddings) are stored on D:, shared with the other weeks
os.environ.setdefault("HF_HOME", str(Path(__file__).resolve().parents[1] / ".cache" / "huggingface"))
# Plain HTTPS downloads: the newer "Xet" transfer stalled on this network
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
sys.stdout.reconfigure(encoding="utf-8")

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "qwen3.5:2b"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def chat(messages, temperature=0.0, max_tokens=300, json_schema=None, model=MODEL):
    """Send a conversation, return (answer_text, stats)."""
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "think": False,                    # qwen3.5 can 'think' first; we want direct answers
        "options": {"temperature": temperature, "num_predict": max_tokens},
    }
    if temperature == 0:
        payload["options"]["seed"] = 42    # fully repeatable answers
    if json_schema is not None:
        payload["format"] = json_schema    # force the reply to match this JSON schema

    request = urllib.request.Request(
        OLLAMA_URL, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=600) as response:
            data = json.loads(response.read())
    except OSError as error:
        raise RuntimeError("Could not reach Ollama. Is the Ollama app running?") from error

    seconds = time.perf_counter() - start
    tokens = data.get("eval_count", 0)
    stats = {
        "seconds": round(seconds, 1),
        "prompt_tokens": data.get("prompt_eval_count", 0),
        "answer_tokens": tokens,
        "tokens_per_second": round(tokens / (data.get("eval_duration", 1) / 1e9), 1),
    }
    return data["message"]["content"].strip(), stats


def ask(question, system=None, **kwargs):
    messages = [{"role": "system", "content": system}] if system else []
    messages.append({"role": "user", "content": question})
    return chat(messages, **kwargs)
