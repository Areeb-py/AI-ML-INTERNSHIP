"""The smallest LangGraph: state, nodes and edges. No language model needed.

A graph is a flowchart that runs. Every node is a function that reads the shared
STATE and returns the parts it wants to change.
"""
import operator
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph


class State(TypedDict):
    text: str
    words: int
    log: Annotated[list[str], operator.add]     # a REDUCER: new items are added, not replaced


def clean(state):
    return {"text": " ".join(state["text"].split()), "log": ["cleaned"]}


def count(state):
    return {"words": len(state["text"].split()), "log": ["counted"]}


def shout(state):
    return {"text": state["text"].upper(), "log": ["shouted"]}


graph = StateGraph(State)
graph.add_node("clean", clean)
graph.add_node("count", count)
graph.add_node("shout", shout)
graph.add_edge(START, "clean")
graph.add_edge("clean", "count")        # count and shout both follow clean,
graph.add_edge("clean", "shout")        # so they run in parallel
graph.add_edge("count", END)
graph.add_edge("shout", END)
app = graph.compile()

print("Result:", app.invoke({"text": "  hello   graph world ", "log": []}))

print("\nStep by step (what each node changed):")
for step in app.stream({"text": " a  b ", "log": []}, stream_mode="updates"):
    print("  ", step)

print("\nThe graph as a Mermaid diagram:")
print(app.get_graph().draw_mermaid())
