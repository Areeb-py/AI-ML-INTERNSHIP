"""Step 1: read the documents, chunk them, embed every chunk, and save a FAISS index."""
import json
import time

import config  # sets HF_HOME first

import faiss
from sentence_transformers import SentenceTransformer

from documents import load_chunks


def main():
    config.INDEX_DIR.mkdir(parents=True, exist_ok=True)

    print("Reading and chunking documents:")
    chunks = load_chunks()
    print("Total chunks:", len(chunks))

    model = SentenceTransformer(config.EMBEDDING_MODEL)
    start = time.perf_counter()
    vectors = model.encode([c["text"] for c in chunks], normalize_embeddings=True,
                           batch_size=32, show_progress_bar=False).astype("float32")
    print(f"Embedded {len(chunks)} chunks into {vectors.shape[1]}-number vectors "
          f"in {time.perf_counter() - start:.1f} s")

    # Inner product on unit vectors = cosine similarity; exact search is plenty for this size
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)

    faiss.write_index(index, str(config.INDEX_DIR / "chunks.faiss"))
    (config.INDEX_DIR / "chunks.json").write_text(json.dumps(chunks, indent=1, ensure_ascii=False),
                                                  encoding="utf-8")
    print("Saved index to:", config.INDEX_DIR)


if __name__ == "__main__":
    main()
