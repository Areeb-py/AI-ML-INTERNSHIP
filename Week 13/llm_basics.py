"""Talking to a local large language model (LLM) and seeing how its settings matter."""
from llm_client import MODEL, ask, chat

print("Model:", MODEL, "(1.9 billion parameters, running on your CPU through Ollama)\n")

# 1. A single question
answer, stats = ask("Explain what a large language model is in two sentences.")
print("Answer:", answer)
print("Stats: ", stats, "\n")

# 2. A system prompt sets the model's role and style for the whole conversation
system = "You are a strict teacher. Answer in at most 15 words."
answer, _ = ask("What is overfitting?", system=system)
print("With a system prompt:", answer, "\n")

# 3. Temperature controls randomness. 0 = always the most likely word (repeatable);
#    higher values sample less likely words (more varied, more creative, less reliable).
prompt = "Give a creative name for a coffee shop run by robots. Reply with the name only."
for temperature in (0.0, 1.2):
    names = []
    for _ in range(3):
        reply, _ = chat([{"role": "user", "content": prompt}], temperature=temperature, max_tokens=20)
        names.append(reply.splitlines()[0][:40])
    print(f"temperature {temperature}: {names}")

# 4. Multi-turn conversation: the model only 'remembers' what we send back to it
messages = [
    {"role": "user", "content": "My name is Alex and I am learning machine learning."},
]
reply, _ = chat(messages, max_tokens=60)
messages += [{"role": "assistant", "content": reply},
             {"role": "user", "content": "What is my name and what am I learning? Answer in one sentence."}]
reply, _ = chat(messages, max_tokens=40)
print("\nMemory comes from resending the history:", reply)
