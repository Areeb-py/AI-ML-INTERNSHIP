"""Ask the agent.

    python src/ask.py "What is the deliverable for Week 8?"
    python src/ask.py --save "Which three models are compared in the bank churn project?"
    python src/ask.py --diagram
"""
import sys

import config  # noqa: F401  (sets the environment first)

from agent import CourseAgent
from langgraph.types import Command


def main():
    arguments = sys.argv[1:]
    agent = CourseAgent()
    if "--diagram" in arguments:
        print(agent.app.get_graph().draw_mermaid())
        return
    save = "--save" in arguments
    for number, question in enumerate(a for a in arguments if not a.startswith("--")):
        thread = f"question-{number}"
        result = agent.ask(question, thread, save)
        print("\nQ:", question)
        if "__interrupt__" in result:
            print("A:", result["answer"])
            reply = input("Save this answer to your notes? (yes/no) ").strip().lower()
            result = agent.app.invoke(Command(resume=reply), {"configurable": {"thread_id": thread}})
            print("Saved to:", result["saved_to"] or "not saved")
        else:
            print("A:", result["answer"])
        print("Path:", " -> ".join(result["path"]))


if __name__ == "__main__":
    main()
