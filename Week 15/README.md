# Week 15 – LangChain

## Overview

LangChain provides standard parts for programs that use language models: models, prompts, chains, structured output, tools and retrieval. Everything runs on the local model `qwen3.5:2b` through Ollama.

## Topics Covered

- Chat models and messages: `invoke`, `stream`, `batch`.
- Prompt templates and chains with `|` (LCEL).
- Parallel steps and Python functions as steps.
- Structured output with Pydantic.
- Tools and safe tool execution.
- RAG with LangChain.

## Practice Files

| File | What it covers |
|---|---|
| `lc_common.py` | Helper: the local model and embeddings; online tracing switched off. |
| `lc_models_messages.py` | Messages, streaming and batches. |
| `lc_prompts_chains.py` | Templates, chains and parallel steps. |
| `lc_structured_output.py` | Replies as checked Python objects. |
| `lc_tools.py` | Tool calls, and refusing unsafe input. |
| `lc_rag.py` | Week 14's RAG idea in a few lines. |

## Practical Project – Document Helper

Summarises the weekly READMEs, extracts facts from them, and checks the facts against the text. See `Doc_Helper/README.md`.

## Tools & Libraries

- Python
- LangChain
- Ollama (qwen3.5:2b)
- Pydantic
- Sentence-Transformers

## Key Learning Outcomes

- Built chains from reusable parts.
- Turned model replies into checked Python objects.
- Let a model request tools while my own code runs them safely.
- Saw that checking "it appears in the source" does not prove an answer is right.

## Weekly Summary

Learned LangChain's building blocks and combined them in a document helper with a rule-based check.
