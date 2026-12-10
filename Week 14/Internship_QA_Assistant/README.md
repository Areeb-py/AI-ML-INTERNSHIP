# Internship Q&A Assistant — Week 14

A Retrieval-Augmented Generation (RAG) assistant that answers questions about this internship: the 16-week plan and the READMEs of Weeks 02–06 and their projects. It retrieves the most relevant passages with sentence embeddings and FAISS, and a local LLM (`qwen3.5:2b` through Ollama) answers from those passages only, citing them. A small evaluation set measures retrieval, correctness, citations and abstention.

## Requirements

- The Ollama app running, with the model pulled: `ollama pull qwen3.5:2b`
- Python libraries:

```powershell
python -m pip install -r requirements.txt
```

## Run order

From the project folder:

```powershell
python src/build_index.py
python src/ask.py "What is the deliverable for Week 9?"
python src/ask.py
python src/evaluate.py
```

| Script | What it does |
|---|---|
| `build_index.py` | Reads the 10 documents, cuts them into 120-word chunks with 30 words of overlap, embeds them and saves a FAISS index. Re-run after editing documents. |
| `ask.py` | Answers questions given on the command line, or interactively when run without arguments. |
| `evaluate.py` | Runs the 18 questions in `data/eval_set.json`, with and without retrieval, and saves a summary. |

## How an answer is produced

1. **Input guardrail:** refuse prompt-injection attempts such as "ignore all previous instructions".
2. **Retrieve** the 4 chunks most similar to the question.
3. **Similarity guardrail:** if the best chunk scores below 0.30, answer "I don't know based on the documents." without calling the LLM.
4. **Generate** with a system prompt that allows only facts from the numbered passages and requires citations like `[1]`.
5. **Citation check:** flag answers that cite nothing.

## Results

18 questions: 15 answerable, 3 unanswerable (an unknown stipend, an off-topic question, a prompt injection).

| Measure | Result |
|---|---:|
| Retrieval hit@4 (right document retrieved) | 93% |
| Correct answers with RAG | 73% |
| Correct answers without retrieval (closed book) | 20% |
| Answers citing a source | 100% |
| Correct abstentions on unanswerable questions | 100% |
| Average time per answer (CPU) | ~28 s |

Retrieval lifts correctness from 20% to 73%. The remaining errors come from retrieving the wrong chunk of the right document (weeks 7 and 11 of the plan, and the CIFAR-10 image size, where the model correctly said it did not know) and one answer where the small model invented a script name. See `outputs/eval_details.csv` for every answer.

## Project structure

```text
Internship_QA_Assistant/
├── data/eval_set.json
├── index/             chunks.faiss, chunks.json
├── outputs/           eval_summary.json, eval_details.csv, eval_log.txt
└── src/
    ├── config.py
    ├── documents.py
    ├── build_index.py
    ├── rag.py
    ├── ask.py
    └── evaluate.py
```

## Notes

- Everything runs locally: the documents never leave the computer.
- The assistant only knows what the documents say: after editing any README, run `build_index.py` again so the answers stay up to date.
- Keyword-based scoring is simple and transparent but strict: a correct answer phrased without the expected keyword counts as wrong.
