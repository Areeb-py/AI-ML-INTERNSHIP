# Week 13 – LLMs and Prompt Engineering

## Overview

How to talk to a large language model, how to word prompts, and how to get output a program can use. Everything runs on the local model `qwen3.5:2b` through Ollama.

## Topics Covered

- What LLMs are and why they make things up.
- System prompts, temperature and conversation history.
- Zero-shot, few-shot, chain of thought, roles and constraints.
- Structured JSON output.
- Comparing prompts with numbers.

## Practice Files

| File | What it covers |
|---|---|
| `llm_client.py` | Helper: calls the local Ollama server. |
| `llm_basics.py` | Questions, system prompts, temperature, memory. |
| `prompting_patterns.py` | Zero-shot vs few-shot, chain of thought, roles. |
| `structured_output.py` | JSON output that follows a schema. |

## Practical Project – Prompt Tester

Runs several prompts on the same 16 labelled messages and compares them. See `Prompt_Tester/README.md`.

| Prompt | Accuracy | Clean one-word reply |
|---|---:|---:|
| Vague | 6% | 0% |
| Labels only | 88% | 100% |
| Labels + rules | 81% | 100% |
| Labels + examples | 94% | 100% |

## Tools & Libraries

- Python
- Ollama (qwen3.5:2b)

## Key Learning Outcomes

- Understood that an LLM predicts the next token and can confidently invent facts.
- Saw how system prompts, temperature and history shape the output.
- Practised the main prompting patterns.
- Produced JSON with a schema and validated it.
- Compared prompts by measuring instead of guessing.

## Weekly Summary

Worked with a local LLM and built a tool that compares prompts. Examples gave the best result, and more rules did not help.
