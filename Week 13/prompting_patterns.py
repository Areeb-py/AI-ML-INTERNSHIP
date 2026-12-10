"""Prompt engineering: the same model does better or worse depending on how you ask."""
from llm_client import ask, chat

reviews = [
    ("The battery died after two days, total waste of money.", "negative"),
    ("Arrived quickly and works exactly as described.", "positive"),
    ("It's okay, nothing special but does the job.", "neutral"),
    ("Absolutely love it, my kids use it every day!", "positive"),
    ("The screen cracked the first week and support ignored me.", "negative"),
    ("Average quality for the price, I expected a bit more.", "neutral"),
]


INSTRUCTION = ("Classify the sentiment of this review as positive, negative or neutral. "
               "Reply with one word.\n\nReview: {text}")

# Solved examples for few-shot prompting
EXAMPLES = [
    ("Best purchase I've made this year.", "positive"),
    ("Broke after one use.", "negative"),
    ("Does what it says, nothing more.", "neutral"),
]


def zero_shot(text):
    # 1. ZERO-SHOT: just the instruction, no examples
    return [{"role": "user", "content": INSTRUCTION.format(text=text)}]


def few_shot(text):
    # 2. FEW-SHOT: show solved examples first, so the model copies the format and the idea.
    #    With a chat model, each example is a user turn plus the 'correct' assistant reply.
    messages = []
    for example, label in EXAMPLES:
        messages.append({"role": "user", "content": INSTRUCTION.format(text=example)})
        messages.append({"role": "assistant", "content": label})
    messages.append({"role": "user", "content": INSTRUCTION.format(text=text)})
    return messages


def classify(build_messages):
    correct, replies = 0, []
    for text, label in reviews:
        answer, _ = chat(build_messages(text), max_tokens=10)
        predicted = answer.strip().lower().strip(".!\"'* ")
        replies.append(predicted[:12])
        correct += predicted.startswith(label)
    return correct / len(reviews), replies


for name, builder in [("Zero-shot", zero_shot), ("Few-shot", few_shot)]:
    accuracy, replies = classify(builder)
    print(f"{name} accuracy: {accuracy:.0%}   replies: {replies}")
print("Correct labels:     ", [label for _, label in reviews])

# 3. CHAIN OF THOUGHT: asking for the reasoning before the answer helps on multi-step problems
problem = ("A shop sells pens at 3 for 45 rupees. Ali buys 12 pens and pays with a 500 rupee note. "
           "How much change does he get?")

direct, _ = ask(problem + " Reply with only the number.", max_tokens=15)
reasoned, _ = ask(problem + " Think step by step, then give the final answer on the last line "
                  "as 'Answer: <number>'.", max_tokens=250)

print("\nDirect answer:   ", direct)
print("Step-by-step answer:\n" + reasoned)
print("(Correct answer: 12 pens = 4 x 45 = 180 rupees, change = 320)")

# 4. ROLE + CONSTRAINTS in the system prompt
system = ("You explain machine learning to a 12-year-old. Use one everyday analogy. "
          "Maximum 3 sentences. No jargon.")
answer, _ = ask("What is gradient descent?", system=system, max_tokens=120)
print("\nWith a role and constraints:\n" + answer)
