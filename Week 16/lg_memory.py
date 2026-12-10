"""Memory: a checkpointer saves the state after every step, separately per thread."""
from lc_common import get_llm
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph

llm = get_llm(max_tokens=40)


def chat(state: MessagesState):
    return {"messages": [llm.invoke(state["messages"])]}     # appended by MessagesState's reducer


graph = StateGraph(MessagesState)
graph.add_node("chat", chat)
graph.add_edge(START, "chat")
graph.add_edge("chat", END)
app = graph.compile(checkpointer=InMemorySaver())


def say(text, thread):
    config = {"configurable": {"thread_id": thread}}
    reply = app.invoke({"messages": [HumanMessage(text)]}, config)["messages"][-1].content
    print(f"[{thread}] {text}\n      -> {reply}")


# Only the new message is sent each time; the checkpointer supplies the history
say("My name is Alex. Reply with OK.", "conversation-1")
say("What is my name? One word.", "conversation-1")
say("Have I told you the name of me, the user? Answer yes or no.", "conversation-2")

config = {"configurable": {"thread_id": "conversation-1"}}
print("\nSaved messages in conversation-1:", len(app.get_state(config).values["messages"]))
print("Saved checkpoints in conversation-1:", len(list(app.get_state_history(config))))
print("InMemorySaver forgets when the program ends; SQLite or Postgres savers keep the data.")
