"""Compare three systems that use the same language model, embeddings and documents.

A  Week 14's assistant        120-word chunks, embeddings only
B  hybrid search              structure-based chunks + hybrid search, one answer, no checks
C  the agent (LangGraph)      B + grading, query rewriting, answer verification

Old questions: Week 14's 18. Their failures were known while this project was built, so
they favour B and C. New questions: 12 written before building it - the fairer test.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import config  # sets the environment first

import pandas as pd

from agent import ABSTAIN, CourseAgent, is_abstention


def score(item, answer):
    if not item["answerable"]:
        return is_abstention(answer) or "only answer questions about" in answer
    return not is_abstention(answer) and all(any(w in answer.lower() for w in g) for g in item["keywords"])


def summarise(df):
    summary = {}
    for (group, system), part in df.groupby(["set", "system"]):
        yes, no = part[part.answerable], part[~part.answerable]
        wrong = yes[~yes.correct]
        # Counted in plain Python: pandas sums an empty text column to '' (all answers correct)
        refused = sum(is_abstention(answer) for answer in wrong.answer)
        summary[f"{group}-{system}"] = {
            "answerable_correct": f"{int(yes.correct.sum())}/{len(yes)}",
            "wrongly_refused": refused,
            "wrong_answers_given": len(wrong) - refused,
            "unanswerable_refused": f"{int(no.correct.sum())}/{len(no)}",
            "seconds_per_question": round(float(part.seconds.mean()), 1),
        }
    (config.OUTPUTS / "eval_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))



def rescore():
    """Score the saved answers again (no language model needed), e.g. after fixing a scoring rule."""
    items = {i["question"]: i for path in (config.OLD_QUESTIONS, config.NEW_QUESTIONS)
             for i in json.loads(path.read_text(encoding="utf-8"))}
    path = config.OUTPUTS / "eval_details.csv"
    df = pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False)
    agent_rows = df.system.eq("C")          # the agent replaces reworded refusals by the agreed sentence
    df.loc[agent_rows, "answer"] = [ABSTAIN if is_abstention(a) else a for a in df.loc[agent_rows, "answer"]]
    df["correct"] = [score(items[r.question], r.answer) for r in df.itertuples()]
    df.to_csv(path, index=False, encoding="utf-8-sig")
    summarise(df)


def main():
    if "--rescore" in sys.argv:
        return rescore()

    config.OUTPUTS.mkdir(exist_ok=True)
    old = json.loads(config.OLD_QUESTIONS.read_text(encoding="utf-8"))
    new = json.loads(config.NEW_QUESTIONS.read_text(encoding="utf-8"))

    subprocess.run([sys.executable, str(Path(__file__).with_name("baseline_week14.py"))], check=True)
    week14_new = {r["question"]: r for r in json.loads((config.OUTPUTS / "week14_new.json").read_text(encoding="utf-8"))}
    saved = pd.read_csv(config.WEEK14 / "outputs" / "eval_details.csv", encoding="utf-8-sig")
    week14_old = {r.question: {"answer": r.rag_answer, "seconds": r.seconds} for r in saved.itertuples()}

    agent = CourseAgent()
    rows = []
    for group, items in [("old", old), ("new", new)]:
        for number, item in enumerate(items):
            question = item["question"]
            a = (week14_old if group == "old" else week14_new)[question]
            rows.append({"set": group, "system": "A", "question": question, "answer": a["answer"],
                         "seconds": a["seconds"], "path": ""})

            start = time.perf_counter()
            state = {"question": question, "query": question, "problem": "", "generations": 0, "path": []}
            state |= agent.retrieve(state)
            answer = agent.generate(state)["answer"]
            rows.append({"set": group, "system": "B", "question": question, "answer": answer,
                         "seconds": time.perf_counter() - start, "path": ""})

            start = time.perf_counter()
            result = agent.ask(question, f"{group}-{number}")
            rows.append({"set": group, "system": "C", "question": question, "answer": result["answer"],
                         "seconds": time.perf_counter() - start, "path": " > ".join(result["path"])})

            for row in rows[-3:]:
                row["answerable"] = item["answerable"]
                row["correct"] = score(item, row["answer"])
            print(f"{group} {number + 1:2d}/{len(items)}  A {rows[-3]['correct']!s:5}  B {rows[-2]['correct']!s:5}  "
                  f"C {rows[-1]['correct']!s:5}  {question[:60]}", flush=True)
            pd.DataFrame(rows).to_csv(config.OUTPUTS / "eval_details.csv", index=False, encoding="utf-8-sig")

    summarise(pd.DataFrame(rows))


if __name__ == "__main__":
    main()
