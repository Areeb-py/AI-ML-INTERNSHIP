# Prompt Tester — Week 13

Compares prompts on the same labelled customer messages (billing, technical, shipping, other).

## Run

Start the Ollama app, then:

```powershell
python src/main.py
```

Add your own prompts to `data/prompts.json` (`{text}` marks the message) and messages to `data/messages.json`.

## Results (16 messages, qwen3.5:2b)

| Prompt | Accuracy | Clean one-word reply | Seconds per message |
|---|---:|---:|---:|
| 1 vague | 6% | 0% | 7.7 |
| 2 labels | 88% | 100% | 3.8 |
| 3 labels + rules | 81% | 100% | 5.2 |
| 4 rules + examples | 94% | 100% | 5.1 |

Prompts 2–4 differ by one message each, so this is a hint, not proof. Use more messages before deciding.
