"""Load documents (Markdown, Word, PDF) and cut them into overlapping chunks."""
import re
import zipfile
from xml.etree import ElementTree

import config

WORD_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def read_docx(path):
    """A .docx file is a ZIP of XML files; the text lives in word/document.xml."""
    with zipfile.ZipFile(path) as archive:
        root = ElementTree.fromstring(archive.read("word/document.xml"))
    paragraphs = []
    for paragraph in root.iter(f"{WORD_NS}p"):
        text = "".join(node.text or "" for node in paragraph.iter(f"{WORD_NS}t")).strip()
        if text:
            paragraphs.append(text)
    return "\n".join(paragraphs)


def read_pdf(path):
    from pypdf import PdfReader
    return "\n".join(page.extract_text() or "" for page in PdfReader(path).pages)


def read_document(path):
    suffix = path.suffix.lower()
    if suffix == ".docx":
        return read_docx(path)
    if suffix == ".pdf":
        return read_pdf(path)
    return path.read_text(encoding="utf-8", errors="ignore")


def source_name(path):
    """A short, readable name such as 'Week 03/bank_churn_project/README.md'."""
    return path.relative_to(config.REPO).as_posix()


def chunk_text(text, size=config.CHUNK_WORDS, overlap=config.CHUNK_OVERLAP):
    words = text.split()
    step = size - overlap
    chunks = []
    for start in range(0, max(len(words) - overlap, 1), step):
        chunks.append(" ".join(words[start:start + size]))
    return chunks


def load_chunks():
    chunks = []
    for path in config.DOCUMENTS:
        if not path.exists():
            print("  missing, skipped:", path)
            continue
        text = read_document(path)
        text = re.sub(r"[ \t]+", " ", text)
        pieces = chunk_text(text)
        for number, piece in enumerate(pieces):
            chunks.append({"id": len(chunks), "source": source_name(path), "chunk": number, "text": piece})
        print(f"  {source_name(path):<55} {len(text.split()):5d} words -> {len(pieces)} chunks")
    return chunks
