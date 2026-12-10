"""Load the documents and split them by their own structure.

Week 14 cut every 120 words, which mixed several plan weeks in one chunk. Here the plan
is split into one chunk per week and the READMEs at their headings. Every chunk starts
with a title, so its embedding knows which document it belongs to.
"""
import re
import zipfile
from xml.etree import ElementTree

import config
from langchain_core.documents import Document

WORD = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
MAX_WORDS = 160


def read_docx(path):
    with zipfile.ZipFile(path) as archive:
        root = ElementTree.fromstring(archive.read("word/document.xml"))
    texts = ("".join(t.text or "" for t in p.iter(f"{WORD}t")).strip() for p in root.iter(f"{WORD}p"))
    return [t for t in texts if t]


def split_plan(path):
    chunks, title, lines, phase = [], "Overview", [], ""

    def flush():
        if lines:
            chunks.append(f"Internship plan, {title}. {phase}\n" + "\n".join(lines))

    for line in read_docx(path):
        if line.upper().startswith("PHASE"):
            flush()
            title, lines, phase = line, [], line
        elif re.fullmatch(r"Week \d+", line):
            flush()
            title, lines = line, []
        else:
            lines.append(line)
    flush()
    return chunks


def split_readme(path, source):
    text = path.read_text(encoding="utf-8")
    chunks, heading = [], ""
    in_code, section = False, []
    sections = []
    for line in text.splitlines():
        if line.startswith("```"):
            in_code = not in_code
        if not in_code and re.match(r"#{1,3} ", line):         # a '#' inside code is a comment
            sections.append((heading, section))
            heading, section = line.lstrip("# ").strip(), []
        else:
            section.append(line)
    sections.append((heading, section))

    title = next((h for h, _ in sections if h), source)
    for head, lines in sections:
        words = " \n ".join(l for l in lines if l.strip()).split(" ")
        if not any(w.strip() for w in words):
            continue
        for start in range(0, len(words), MAX_WORDS):
            chunks.append(f"{title} - {head}\n" + " ".join(words[start:start + MAX_WORDS]))
    return chunks


def load_chunks():
    documents = []
    for path in config.DOCUMENTS:
        source = path.relative_to(config.REPO).as_posix()
        pieces = split_plan(path) if path.suffix == ".docx" else split_readme(path, source)
        documents += [Document(piece, metadata={"source": source}) for piece in pieces]
    return documents
