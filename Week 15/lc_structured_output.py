"""Structured output: get a Python object back instead of text."""
from typing import Literal

from lc_common import get_llm
from pydantic import BaseModel, Field, ValidationError


class Ticket(BaseModel):
    """A customer support ticket."""
    product: str = Field(description="the product mentioned")
    problem: str = Field(description="the problem in a few words")
    urgency: Literal["low", "medium", "high"]
    wants_refund: bool


# method='json_schema' makes Ollama produce only JSON that fits the schema
extractor = get_llm().with_structured_output(Ticket, method="json_schema")

for text in [
    "My X200 headphones stopped charging after a week. I need them tomorrow, refund me now!",
    "The blender lid is a little loose but it works fine. Just letting you know.",
]:
    ticket = extractor.invoke("Extract the support ticket from this message:\n" + text)
    print(type(ticket).__name__, "->", ticket.model_dump())

# Pydantic rejects values that break the rules
try:
    Ticket(product="lamp", problem="broken", urgency="extreme", wants_refund=True)
except ValidationError as error:
    print("\nRejected:", error.errors()[0]["msg"])
