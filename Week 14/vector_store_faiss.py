"""A vector store with FAISS: fast nearest-neighbour search over many embeddings.

Searching 10 vectors by hand is fine; searching millions needs an index.
FAISS (from Meta) builds such indexes. IndexFlatIP is exact (it checks every
vector, with fast optimised code). IndexIVFFlat is approximate: it groups the
vectors into clusters and only searches the clusters nearest to the query.
"""
import time
from pathlib import Path

import faiss
import numpy as np

rng = np.random.default_rng(0)
dimension, count = 384, 50_000

# Real embeddings are clustered (documents about similar topics sit close together).
# Simulate that: 5,000 topic centres, each vector = a centre + some noise.
centres = rng.normal(size=(5000, dimension))
topic = rng.integers(0, 5000, count)
vectors = (centres[topic] + 1.0 * rng.normal(size=(count, dimension))).astype("float32")
faiss.normalize_L2(vectors)                    # unit length -> inner product = cosine

query_topics = rng.integers(0, 5000, 100)
queries = (centres[query_topics] + 1.0 * rng.normal(size=(100, dimension))).astype("float32")
faiss.normalize_L2(queries)

# 1. Plain NumPy: compare every query with every vector
start = time.perf_counter()
scores = queries @ vectors.T
numpy_top = np.argsort(-scores, axis=1)[:, :5]
numpy_ms = (time.perf_counter() - start) * 1000

# 2. FAISS exact index
index = faiss.IndexFlatIP(dimension)
index.add(vectors)
start = time.perf_counter()
_, flat_top = index.search(queries, 5)
flat_ms = (time.perf_counter() - start) * 1000


def recall(found, truth):
    return np.mean([len(set(f) & set(t)) / len(t) for f, t in zip(found, truth)])


print(f"{count:,} vectors of {dimension} numbers, 100 queries, top 5 results\n")
print(f"NumPy brute force:   {numpy_ms:8.1f} ms")
print(f"FAISS IndexFlatIP:   {flat_ms:8.1f} ms   same results as NumPy: {recall(flat_top, numpy_top):.0%}")

# 3. FAISS approximate index: 256 clusters; nprobe = how many clusters each search visits
quantizer = faiss.IndexFlatIP(dimension)
ivf = faiss.IndexIVFFlat(quantizer, dimension, 256, faiss.METRIC_INNER_PRODUCT)
ivf.train(vectors)                             # learn the 256 cluster centres (K-Means!)
ivf.add(vectors)

for nprobe in (1, 4, 16, 64):
    ivf.nprobe = nprobe
    start = time.perf_counter()
    _, ivf_top = ivf.search(queries, 5)
    ms = (time.perf_counter() - start) * 1000
    print(f"FAISS IVF nprobe={nprobe:<3} {ms:6.1f} ms   overlap with exact: {recall(ivf_top, numpy_top):.0%}")

print("\nMore clusters searched (nprobe) = slower but closer to the exact answer.")

output_dir = Path(__file__).resolve().parent / "outputs"
output_dir.mkdir(exist_ok=True)
faiss.write_index(index, str(output_dir / "example.index"))
print("Indexes can be saved and loaded: faiss.write_index / faiss.read_index")
