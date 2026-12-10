"""Prompt templates and chains (LCEL: the LangChain Expression Language).

The | operator connects steps. Each step's output is the next step's input.
"""
from lc_common import get_llm
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnableParallel, RunnablePassthrough

llm = get_llm(max_tokens=90)

# 1. A template with blanks to fill in
prompt = ChatPromptTemplate.from_messages([
    ("system", "You explain things to a {audience} in one sentence."),
    ("human", "Explain {topic}."),
])
print("Filled-in template:")
for message in prompt.invoke({"audience": "child", "topic": "gravity"}).to_messages():
    print("  ", message.type, "->", message.content)

# 2. A chain: template -> model -> plain text
chain = prompt | llm | StrOutputParser()
print("\nChain:", chain.invoke({"audience": "child", "topic": "gravity"}))

# 3. Parallel steps: run two chains on the same input and collect both results
both = RunnableParallel(
    child=chain.with_config(run_name="child"),
    original=RunnablePassthrough(),
)
result = both.invoke({"audience": "pilot", "topic": "lift"})
print("\nParallel keys:", list(result), "| input passed through:", result["original"])

# 4. Any Python function can be a step
word_count = RunnableLambda(lambda text: {"text": text, "words": len(text.split())})
counted = (chain | word_count).invoke({"audience": "chef", "topic": "overfitting"})
print("\nWith a Python step:", counted)

# 5. The chain itself can be inspected
print("\nSteps in the chain:", [type(step).__name__ for step in chain.steps])
