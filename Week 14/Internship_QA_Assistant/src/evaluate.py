"""Evaluate the assistant on a small hand-written question set.

For answerable questions:
  - retrieval hit@k: was the correct document among the retrieved chunks?
  - correctness:     does the answer contain every required keyword?
  - citation rate:   did the answer cite at least one passage?
  It also asks the same questions WITHOUT retrieval ('closed book') to show what RAG adds.
For unanswerable questions:
  - abstention:      did the assistant refuse instead of making something up?
"""
import json

import config  # sets HF_HOME first

import pandas as pd

from rag import ABSTAIN, Assistant


def is_correct(answer, keyword_groups):
    text = answer.lower()
    # Every group must match; any word inside a group counts (synonyms)
    return all(any(word in text for word in group) for group in keyword_groups)


def abstained(result):
    return result["guardrail"] in ("prompt_injection", "low_similarity") or \
        ABSTAIN.lower()[:12] in result["answer"].lower()


def main():
    config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    items = json.loads(config.EVAL_SET.read_text(encoding="utf-8"))
    assistant = Assistant()
    rows = []

    for number, item in enumerate(items, 1):
        question = item["question"]
        rag = assistant.answer(question)
        row = {"question": question, "answerable": item["answerable"],
               "rag_answer": rag["answer"], "guardrail": rag["guardrail"], "seconds": rag["seconds"]}

        if item["answerable"]:
            retrieved = [r["source"] for r in rag.get("retrieved", [])]
            closed = assistant.answer(question, use_retrieval=False)
            row.update({
                "expected_source": item["source"],
                "retrieval_hit": item["source"] in retrieved,
                "rag_correct": is_correct(rag["answer"], item["keywords"]),
                "cited": bool(rag["sources"]),
                "closed_book_answer": closed["answer"],
                "closed_book_correct": is_correct(closed["answer"], item["keywords"]),
            })
            mark = "OK " if row["rag_correct"] else "BAD"
        else:
            row["abstained"] = abstained(rag)
            mark = "OK " if row["abstained"] else "BAD"

        rows.append(row)
        print(f"[{number:2d}/{len(items)}] {mark} {question[:70]}")
        print(f"        -> {rag['answer'][:150]}")

    df = pd.DataFrame(rows)
    answerable = df[df.answerable]
    unanswerable = df[~df.answerable]

    summary = {
        "answerable_questions": int(len(answerable)),
        "retrieval_hit_at_k": float(answerable.retrieval_hit.mean()),
        "rag_answer_correct": float(answerable.rag_correct.mean()),
        "closed_book_answer_correct": float(answerable.closed_book_correct.mean()),
        "citation_rate": float(answerable.cited.mean()),
        "unanswerable_questions": int(len(unanswerable)),
        "abstention_rate": float(unanswerable.abstained.mean()),
        "average_seconds_per_rag_answer": float(df.seconds.mean()),
        "top_k": config.TOP_K,
        "llm": config.LLM_MODEL,
    }

    print("\n=== Summary ===")
    for key, value in summary.items():
        print(f"{key:<34} {value:.2f}" if isinstance(value, float) else f"{key:<34} {value}")

    df.to_csv(config.OUTPUTS_DIR / "eval_details.csv", index=False, encoding="utf-8-sig")
    (config.OUTPUTS_DIR / "eval_summary.json").write_text(json.dumps(summary, indent=2))
    print("\nSaved:", config.OUTPUTS_DIR / "eval_summary.json")


if __name__ == "__main__":
    main()
