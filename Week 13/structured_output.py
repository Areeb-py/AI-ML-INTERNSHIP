"""Structured output: make the LLM return JSON that a program can use directly.

Free text is hard to use in code. By giving Ollama a JSON schema, the model is
only allowed to produce output that matches it.
"""
import json

from llm_client import ask

schema = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "email": {"type": ["string", "null"]},
        "product": {"type": "string"},
        "issue": {"type": "string"},
        "urgency": {"type": "string", "enum": ["low", "medium", "high"]},
        "wants_refund": {"type": "boolean"},
    },
    "required": ["name", "email", "product", "issue", "urgency", "wants_refund"],
}

messages = [
    "Hi, this is Sara Khan (sara.k@example.com). My new X200 headphones stopped charging "
    "after a week. I need them for work tomorrow, please send a replacement or refund ASAP!",
    "Hello, Bilal here. The blender's lid is a bit loose but it still works fine. "
    "Just letting you know, no rush.",
]

for text in messages:
    answer, stats = ask(
        "Extract the support-ticket fields from this customer message.\n\n" + text,
        json_schema=schema,
        max_tokens=200,
    )

    ticket = json.loads(answer)        # guaranteed to be valid JSON

    # Check the result the way a real program would before trusting it
    missing = [field for field in schema["required"] if field not in ticket]
    valid_urgency = ticket.get("urgency") in schema["properties"]["urgency"]["enum"]

    print(json.dumps(ticket, indent=2))
    print(f"missing fields: {missing or 'none'} | urgency valid: {valid_urgency} | {stats['seconds']} s\n")

print("A program can now route high-urgency tickets automatically:")
print("if ticket['urgency'] == 'high' and ticket['wants_refund']: send_to_refunds_team(ticket)")
