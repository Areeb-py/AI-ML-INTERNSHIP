"""A document helper built from LangChain chains.

    python src/main.py                      (all weekly READMEs, Weeks 02-06)
    python src/main.py "path/to/file.md"

For each document: a summary (one chain), key facts as a Python object (a second chain),
and a check that the facts really appear in the text.
"""
import json
import re
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
REPO = PROJECT.parents[1]
sys.path.insert(0, str(PROJECT.parent))          # for lc_common.py in the Week 15 folder

from lc_common import get_llm  # noqa: E402
from langchain_core.output_parsers import StrOutputParser  # noqa: E402
from langchain_core.prompts import ChatPromptTemplate  # noqa: E402
from langchain_core.runnables import RunnableLambda, RunnableParallel  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402


class Facts(BaseModel):
    """Key facts of a weekly README."""
    week: int = Field(description="the week number in the title")
    project: str = Field(description="name of the practical project, or 'none'")
    libraries: list[str] = Field(description="the tools and libraries listed")


def trim(text, words=700):
    return " ".join(text.split()[:words])


summary_chain = (
    ChatPromptTemplate.from_template(
        "Summarise this weekly internship README in at most 40 words. Use only what it says.\n\n{text}")
    | get_llm(max_tokens=90) | StrOutputParser()
)
facts_chain = (
    ChatPromptTemplate.from_template("Extract the facts from this README.\n\n{text}")
    | get_llm(max_tokens=200).with_structured_output(Facts, method="json_schema")
)
# One input goes to both chains; the results come back together
helper = RunnableLambda(lambda text: {"text": trim(text)}) | RunnableParallel(summary=summary_chain, facts=facts_chain)


def check(facts, text):
    """Rule-based: is every extracted fact really in the document?"""
    low = text.lower()
    first_line = next((line for line in text.splitlines() if line.strip()), "")
    title = re.search(r"week\s+0?(\d+)", first_line, re.IGNORECASE)
    named = [lib for lib in facts.libraries if lib.lower() in low]
    return {"week_correct": bool(title) and int(title.group(1)) == facts.week,
            "project_in_text": facts.project.lower() in low or facts.project.lower() == "none",
            "libraries_in_text": f"{len(named)}/{len(facts.libraries)}",
            "invented_libraries": [lib for lib in facts.libraries if lib not in named]}


def main():
    paths = [Path(p) for p in sys.argv[1:]] or [REPO / f"Week {n:02d}" / "README.md" for n in range(2, 7)]
    results = []
    for path in paths:
        text = path.read_text(encoding="utf-8")
        start = time.perf_counter()
        output = helper.invoke(text)
        facts = output["facts"]
        row = {"file": f"{path.parent.name}/{path.name}", "summary": output["summary"].strip(),
               "summary_words": len(output["summary"].split()), **facts.model_dump(), **check(facts, text),
               "seconds": round(time.perf_counter() - start, 1)}
        results.append(row)
        print(f"\n{row['file']}  ({row['seconds']} s)\n  summary ({row['summary_words']} words): {row['summary']}"
              f"\n  week {row['week']} (correct: {row['week_correct']}), project: {row['project']} "
              f"(in text: {row['project_in_text']})\n  libraries: {', '.join(row['libraries'])} "
              f"(in text: {row['libraries_in_text']})", flush=True)
    (PROJECT / "outputs").mkdir(exist_ok=True)
    (PROJECT / "outputs" / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
