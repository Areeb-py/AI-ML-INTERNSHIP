"""LangChain basics: chat models and messages."""
import time

from lc_common import get_llm
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

llm = get_llm(max_tokens=80)

# 1. invoke: one question, one answer. The answer is an AIMessage object.
reply = llm.invoke("In one short sentence, what is LangChain?")
print("Type:", type(reply).__name__)
print("Answer:", reply.content)
print("Tokens used:", reply.usage_metadata)

# 2. A conversation is a list of messages. The model only knows what is in the list.
messages = [
    SystemMessage("You are a terse assistant. Answer in at most 10 words."),
    HumanMessage("My favourite colour is green."),
    AIMessage("Noted."),
    HumanMessage("What is my favourite colour?"),
]
print("\nWith history:", llm.invoke(messages).content)

# 3. stream: receive the answer piece by piece, like a chat window
print("\nStreaming: ", end="")
start, first, pieces = time.perf_counter(), None, 0
for chunk in llm.stream("Count from 1 to 8, separated by spaces."):
    if chunk.content:
        first = first or time.perf_counter() - start
        pieces += 1
        print(chunk.content, end="", flush=True)
print(f"\n{pieces} pieces, the first after {first:.1f} s, all after {time.perf_counter() - start:.1f} s")

# 4. batch: several questions in one call
for question, answer in zip(["Capital of Pakistan?", "Capital of Japan?"],
                            llm.batch(["Capital of Pakistan? One word.", "Capital of Japan? One word."])):
    print(question, "->", answer.content)
