"""Conditional edges: the graph chooses its next step, and can go back (loop).

A plain chain (prompt | llm | parser) only goes forward. Loops are the main
reason LangGraph exists.
"""
from typing import Literal, TypedDict

from lc_common import get_llm
from langgraph.graph import END, START, StateGraph

MAX_TRIES = 3
WORD_LIMIT = 12


class State(TypedDict):
    topic: str
    draft: str
    tries: int


llm = get_llm(max_tokens=80)


def write(state):
    request = f"Describe {state['topic']} in one sentence."
    if state["tries"] > 0:
        request += (f" Your last version had {len(state['draft'].split())} words: '{state['draft']}'. "
                    f"Use at most {WORD_LIMIT} words.")
    return {"draft": llm.invoke(request).content.strip(), "tries": state["tries"] + 1}


def check(state) -> Literal["write", "__end__"]:
    """The router. It returns the name of the next node."""
    words = len(state["draft"].split())
    print(f"  try {state['tries']}: {words} words -> {state['draft'][:90]}")
    if words <= WORD_LIMIT or state["tries"] >= MAX_TRIES:     # always cap a loop
        return END
    return "write"


graph = StateGraph(State)
graph.add_node("write", write)
graph.add_edge(START, "write")
graph.add_conditional_edges("write", check)
app = graph.compile()

for topic in ["a neural network", "gradient descent"]:
    print("Topic:", topic)
    final = app.invoke({"topic": topic, "draft": "", "tries": 0})
    ok = len(final["draft"].split()) <= WORD_LIMIT
    print("  finished after", final["tries"], "tries, within the limit:", ok)
