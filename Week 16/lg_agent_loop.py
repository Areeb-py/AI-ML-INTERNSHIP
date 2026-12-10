"""An agent = a model + tools + a loop, first by hand, then with the ready-made function."""
from lc_common import get_llm
from lc_tools import calculator, city_population
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

TOOLS = [calculator, city_population]
# A first version of this prompt ('Use the tools for populations and for every calculation.
# Then answer in one sentence.') made this small model skip the tools and invent numbers.
SYSTEM = ("You know no populations and cannot do arithmetic. "
          "Call city_population once for each city. After you have the numbers, call calculator. "
          "Only then answer.")
llm = get_llm(max_tokens=200)
llm_with_tools = llm.bind_tools(TOOLS)


def think(state: MessagesState):
    return {"messages": [llm_with_tools.invoke([SystemMessage(SYSTEM)] + state["messages"])]}


graph = StateGraph(MessagesState)
graph.add_node("think", think)
graph.add_node("tools", ToolNode(TOOLS))                 # runs whatever tools the model asked for
graph.add_edge(START, "think")
graph.add_conditional_edges("think", tools_condition)    # tool call -> 'tools', otherwise -> end
graph.add_edge("tools", "think")                         # the loop
agent = graph.compile()

QUESTION = "What is the population of Lahore plus the population of Karachi, in millions?"


def show(messages):
    for message in messages:
        calls = getattr(message, "tool_calls", None)
        if calls:
            for call in calls:
                print(f"  model calls {call['name']}({call['args']})")
        else:
            print(f"  {message.type}: {message.content[:110]}")


print("Hand-built agent:")
show(agent.invoke({"messages": [HumanMessage(QUESTION)]}, {"recursion_limit": 12})["messages"])

print("\ncreate_agent (the same loop, ready-made):")
ready = create_agent(llm, TOOLS, system_prompt=SYSTEM)
show(ready.invoke({"messages": [HumanMessage(QUESTION)]}, {"recursion_limit": 12})["messages"])
print("\nCorrect answer: 13.0 + 20.4 = 33.4")
