# Course Agent — Week 16

A LangGraph agent that answers questions about the internship documents and checks its own work. Same documents, language model and embedding model as Week 14.

```text
guard -> retrieve -> grade -> generate -> verify -> save note (only with your 'yes')
                       |                    |
                       +-> rewrite -> retrieve again (once)
                                            +-> generate again (once)
```

## Run

Start the Ollama app, then:

```powershell
python -m pip install -r requirements.txt
python src/ask.py "What is the deliverable for Week 8?"
python src/ask.py --save "Which three models are compared in the bank churn project?"
python src/ask.py --diagram
python src/evaluate.py
```

`python src/evaluate.py --rescore` scores the saved answers again without the language model. The full evaluation took about 50 minutes here.

## What is new compared with Week 14

- One chunk per plan week, READMEs split at headings, and each chunk starts with its title.
- Hybrid search: embeddings + BM25, combined by reciprocal rank fusion. The answer is in the retrieved passages for 13 of 15 old questions (10 without it) and 10 of 10 new ones (8 without it).
- Grading, one query rewrite, rule-based verification (citations exist; every number is in the context) and approval before saving a note.

## Results

| System | New questions, correct | Old questions, correct | Unanswerable refused |
|---|---:|---:|---:|
| A: Week 14's assistant | 6/10 | 11/15 | 5/5 |
| B: hybrid search, no checks | 8/10 | 12/15 | 5/5 |
| C: the agent | 6/10 | 11/15 | 5/5 |

The new questions were written before the project was built; the old ones' failures were known. The grader (the same small model) rejected passages that held the answer, so the checks cost more than they gained.

## Files

| File | What it does |
|---|---|
| `src/agent.py` | The graph |
| `src/models.py` | Language model, embeddings, hybrid search |
| `src/documents.py` | Loading and splitting |
| `src/ask.py`, `src/evaluate.py`, `src/baseline_week14.py` | Asking and measuring |

LangSmith tracing is switched off and Hugging Face runs offline.
