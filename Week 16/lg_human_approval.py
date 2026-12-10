"""Human in the loop: the graph stops and waits for a person before a risky step.

The state is saved while it waits, so the answer can come seconds or days later.
"""
from typing import TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt


class State(TypedDict):
    recipient: str
    message: str
    status: str


def prepare(state):
    return {"message": f"Dear {state['recipient']}, your report is ready."}


def approve(state):
    # interrupt() pauses here; its return value is whatever the person answers
    decision = interrupt({"question": "Send this message?", "message": state["message"]})
    return {"status": "approved" if decision == "yes" else "rejected"}


def send(state):
    return {"status": "sent (simulated)"}       # a real program would send it here


graph = StateGraph(State)
graph.add_node("prepare", prepare)
graph.add_node("approve", approve)
graph.add_node("send", send)
graph.add_edge(START, "prepare")
graph.add_edge("prepare", "approve")
graph.add_conditional_edges("approve", lambda s: "send" if s["status"] == "approved" else END)
graph.add_edge("send", END)
app = graph.compile(checkpointer=InMemorySaver())       # interrupt needs a checkpointer

for answer in ["yes", "no"]:
    config = {"configurable": {"thread_id": f"run-{answer}"}}
    paused = app.invoke({"recipient": "Sara", "message": "", "status": "new"}, config)
    print("Paused with:", paused["__interrupt__"][0].value)
    print("Waiting before node:", app.get_state(config).next)
    final = app.invoke(Command(resume=answer), config)
    print(f"Person answered '{answer}' -> status: {final['status']}\n")
