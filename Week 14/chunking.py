"""Chunking: cutting long documents into pieces small enough to retrieve and to fit in a prompt.

Too large: a chunk mixes many topics, so its embedding is vague and it wastes prompt space.
Too small: a chunk loses the context needed to answer.
Overlap: repeating a few words between neighbours keeps sentences from being cut in half.
"""
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
text = (REPO / "Week 04" / "README.md").read_text(encoding="utf-8")
words = text.split()
print("Document: Week 04/README.md -", len(words), "words\n")


def fixed_size(words, size, overlap=0):
    step = size - overlap
    return [" ".join(words[i:i + size]) for i in range(0, max(len(words) - overlap, 1), step)]


def by_headings(text):
    # Split before every Markdown heading, so each chunk is one section
    sections = re.split(r"\n(?=#{1,3} )", text)
    return [s.strip() for s in sections if s.strip()]


strategies = {
    "fixed 50 words, no overlap": fixed_size(words, 50),
    "fixed 50 words, 10 overlap": fixed_size(words, 50, overlap=10),
    "fixed 150 words, 30 overlap": fixed_size(words, 150, overlap=30),
    "by Markdown heading": by_headings(text),
}

for name, chunks in strategies.items():
    lengths = [len(c.split()) for c in chunks]
    print(f"{name:<30} {len(chunks):3d} chunks   words per chunk: "
          f"min {min(lengths)}, avg {sum(lengths) / len(lengths):.0f}, max {max(lengths)}")

print("\nExample of overlap (end of chunk 1 / start of chunk 2, 50 words with 10 overlap):")
chunks = strategies["fixed 50 words, 10 overlap"]
print("  ...", " ".join(chunks[0].split()[-10:]))
print("  ", " ".join(chunks[1].split()[:10]), "...")

print("\nFirst heading-based chunk:")
print("  " + strategies["by Markdown heading"][1][:200].replace("\n", " ") + " ...")
