"""Test several prompts on the same labelled messages and compare them.

    python src/main.py

Add your own prompt to data/prompts.json ({text} marks where the message goes)
or your own messages to data/messages.json, and run it again.
"""
import json
import re
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT.parent))          # for llm_client.py in the Week 13 folder

from llm_client import MODEL, chat  # noqa: E402

LABELS = ("billing", "technical", "shipping", "other")


def read_label(reply):
    """Exact = the reply IS a label. Otherwise look for exactly one label inside it."""
    clean = reply.strip().strip(".!*\"'`").lower()
    if clean in LABELS:
        return clean, True
    inside = {label for label in LABELS if re.search(rf"\b{label}\b", clean)}
    return (inside.pop() if len(inside) == 1 else None), False


def main():
    prompts = json.loads((PROJECT / "data" / "prompts.json").read_text(encoding="utf-8"))
    messages = json.loads((PROJECT / "data" / "messages.json").read_text(encoding="utf-8"))
    print(f"Model: {MODEL}   {len(prompts)} prompts x {len(messages)} messages\n", flush=True)

    summary, details = {}, []
    for name, template in prompts.items():
        correct = exact = 0
        start = time.perf_counter()
        for item in messages:
            reply, _ = chat([{"role": "user", "content": template.replace("{text}", item["text"])}], max_tokens=20)
            label, is_exact = read_label(reply)
            correct += label == item["label"]
            exact += is_exact
            details.append({"prompt": name, "text": item["text"], "expected": item["label"],
                            "reply": reply, "read_as": label})
        summary[name] = {"accuracy": correct / len(messages), "clean_format": exact / len(messages),
                         "seconds_per_message": round((time.perf_counter() - start) / len(messages), 1)}
        print(f"{name:<20} accuracy {summary[name]['accuracy']:.0%}   clean one-word reply "
              f"{summary[name]['clean_format']:.0%}   {summary[name]['seconds_per_message']} s", flush=True)

    out = PROJECT / "outputs"
    out.mkdir(exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out / "details.json").write_text(json.dumps(details, indent=1, ensure_ascii=False), encoding="utf-8")

    best = max(summary, key=lambda n: (summary[n]["accuracy"], summary[n]["clean_format"]))
    print("\nBest prompt:", best)
    for row in details:
        if row["prompt"] == best and row["read_as"] != row["expected"]:
            print(f"  missed: {row['text']}  expected {row['expected']}, got {row['reply']!r}")


if __name__ == "__main__":
    main()
