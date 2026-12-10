"""Tools: functions the model may ask us to run.

The model never runs anything itself. It replies with a tool CALL (a name and
arguments); our code runs the function and sends the result back.
"""
import ast
import operator

from lc_common import get_llm
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool

OPERATORS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
             ast.Div: operator.truediv, ast.USub: operator.neg}


def safe_calculate(expression):
    """Only numbers and + - * /. Never use eval() on text written by a model."""
    def walk(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
            return OPERATORS[type(node.op)](walk(node.left), walk(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in OPERATORS:
            return OPERATORS[type(node.op)](walk(node.operand))
        raise ValueError("only numbers and + - * / are allowed")
    return walk(ast.parse(expression, mode="eval").body)


@tool
def calculator(expression: str) -> str:
    """Calculate an arithmetic expression such as '12 * (3 + 4)'."""
    return str(safe_calculate(expression))


@tool
def city_population(city: str) -> str:
    """Look up the population of a city in millions."""  # example numbers for the demo
    return {"lahore": "13.0", "karachi": "20.4", "islamabad": "1.1"}.get(city.lower(), "unknown")


TOOLS = {t.name: t for t in (calculator, city_population)}

if __name__ == "__main__":
    print("What the model sees:", calculator.name, "|", calculator.description, "|", calculator.args)

    llm = get_llm(max_tokens=150).bind_tools(list(TOOLS.values()))

    for question in ["What is 1234 * 5678?", "What is the population of Lahore?", "Say hello."]:
        messages = [HumanMessage(question)]
        reply = llm.invoke(messages)
        print("\nQuestion:", question)
        if not reply.tool_calls:
            print("  no tool needed ->", reply.content[:80])
            continue
        messages.append(reply)
        for call in reply.tool_calls:
            result = TOOLS[call["name"]].invoke(call)        # returns a ToolMessage
            print(f"  model asked for {call['name']}({call['args']}) -> {result.content}")
            messages.append(result)
        print("  final answer:", llm.invoke(messages).content[:120])

    try:
        safe_calculate("__import__('os').getcwd()")
    except ValueError as error:
        print("\nUnsafe expression refused:", error)
