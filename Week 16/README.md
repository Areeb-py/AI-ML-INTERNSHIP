# Week 16 – LangGraph and Agents

## Overview

LangGraph turns language-model programs into graphs with state, branches, loops, memory and human approval. The week ends with an agent that checks its own answers.

## Topics Covered

- State, nodes, edges and reducers.
- Conditional edges and loops with limits.
- Memory with checkpointers and threads.
- Agents: a model, tools and a loop.
- Human approval with interrupts.
- Hybrid search: embeddings + keywords.

## Practice Files

| File | What it covers |
|---|---|
| `lc_common.py`, `lc_tools.py` | Helpers: the local model and the tools (same as Week 15). |
| `lg_first_graph.py` | State, parallel nodes and reducers, without a language model. |
| `lg_routing_loops.py` | A loop that rewrites until a text is short enough. |
| `lg_memory.py` | Separate conversations with a checkpointer. |
| `lg_agent_loop.py` | A tool-using agent by hand and with `create_agent`. |
| `lg_human_approval.py` | Pausing for a person before a risky step. |

## Practical Project – Course Agent

Answers questions about the internship documents, grades passages, rewrites queries and verifies its answers. See `Course_Agent/README.md`.

| System | Correct (30 questions) |
|---|---:|
| A: Week 14's assistant | 22 |
| B: hybrid search, no checks | 25 |
| C: the agent | 22 |

## Tools & Libraries

- Python
- LangChain and LangGraph
- Ollama (qwen3.5:2b)
- Sentence-Transformers
- Pandas

## Key Learning Outcomes

- Built graphs with branches, loops and limits.
- Gave conversations separate memories.
- Built an agent by hand and saw it skip its tools until the prompt was stricter.
- Paused a program for human approval.
- Measured that better retrieval helped, while the small model's extra checks did not.

## Weekly Summary

Built an agent with LangGraph. Hybrid search improved the answers; the agent's extra checks with a 2-billion-parameter model did not.
