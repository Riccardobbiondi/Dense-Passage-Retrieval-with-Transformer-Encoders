"""Tests for src/evaluation/vector_index.py (needs PyTorch). Run from the repo root:
    python tests/test_vector_index.py
"""

import os
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluation.vector_index import VectorIndex

torch.manual_seed(0)
N, d = 1000, 32
doc_ids = [f"doc_{i}" for i in range(N)]
emb = torch.randn(N, d)
index = VectorIndex(emb, doc_ids)

# a query equal to a document must retrieve that document first
queries = emb[[5, 123, 999]] * 2.0
ranked = index.search(queries, k=5)
assert [r[0] for r in ranked] == ["doc_5", "doc_123", "doc_999"], ranked

# shapes, single query, k larger than the corpus, query batching
assert all(len(r) == 10 for r in index.search(queries, k=10))
assert index.search(queries[0], k=5) == [ranked[0]]
assert len(index.search(queries[:1], k=5000)[0]) == N
assert index.search(queries, k=5, query_batch_size=1) == ranked

# save / load round trip
with tempfile.TemporaryDirectory() as tmp:
    path = os.path.join(tmp, "index.pt")
    index.save(path)
    loaded = VectorIndex.load(path)
    assert loaded.doc_ids == index.doc_ids
    assert loaded.search(queries, k=5) == ranked

# mismatched embeddings / ids are rejected
try:
    VectorIndex(emb, doc_ids[:-1])
    raise AssertionError("expected ValueError")
except ValueError:
    pass


class Dummy:
    def encode(self, texts):
        return torch.stack([torch.full((d,), float(len(t))) for t in texts])


# from_corpus with batches
texts = ["a" * (i + 1) for i in range(50)]
idx = VectorIndex.from_corpus(Dummy(), texts, list(range(50)), batch_size=7)
assert idx.embeddings.shape == (50, d)

print("All VectorIndex tests passed.")