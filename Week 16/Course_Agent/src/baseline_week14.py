"""Ask Week 14's assistant the new questions (run in its own process: both projects have a config.py)."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
WEEK14 = HERE.parents[3] / "Week 14" / "Internship_QA_Assistant"
sys.path[0] = str(WEEK14 / "src")          # import Week 14's files, not this project's

from rag import Assistant  # noqa: E402

questions = json.loads((HERE.parents[1] / "data" / "new_questions.json").read_text(encoding="utf-8"))
assistant = Assistant()
results = []
for item in questions:
    answer = assistant.answer(item["question"])
    results.append({"question": item["question"], "answer": answer["answer"], "seconds": answer["seconds"]})
    print("week14:", item["question"][:60], flush=True)
(HERE.parents[1] / "outputs" / "week14_new.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
