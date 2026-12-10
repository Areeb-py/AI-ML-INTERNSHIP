"""Ask the assistant a question from the command line.

    python src/ask.py "What is the deliverable for Week 7?"
    python src/ask.py            (interactive: type questions, empty line to quit)
"""
import sys

import config  # noqa: F401  (sets HF_HOME first)

from rag import Assistant


def show(result):
    print("\n" + result["answer"])
    for s in result.get("sources", []):
        print(f"   [{s['n']}] {s['source']}  (similarity {s['score']})")
    if result.get("guardrail"):
        print(f"   guardrail: {result['guardrail']}")
    print(f"   ({result['seconds']} s)")


def main():
    assistant = Assistant()
    questions = sys.argv[1:]

    if questions:
        for question in questions:
            show(assistant.answer(question))
        return

    print("Ask about the internship (empty line to quit).")
    while True:
        question = input("\n> ").strip()
        if not question:
            break
        show(assistant.answer(question))


if __name__ == "__main__":
    main()
