"""Tests for src/evaluation/vector_index.py. Run from the repo root: python -m pytest test"""

import os

# numpy (MKL) and torch load two OpenMP runtimes on Windows
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import sys
import tempfile
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluation.vector_index import VectorIndex

N, d = 1000, 32
DOC_IDS = [f"doc_{i}" for i in range(N)]


@pytest.fixture(scope="module")
def setup():
    torch.manual_seed(0)
    emb = torch.randn(N, d)
    index = VectorIndex(emb, DOC_IDS)
    queries = emb[[5, 123, 999]] * 2.0
    ranked = index.search(queries, k=5)
    return emb, index, queries, ranked


def test_query_equal_to_document_ranks_it_first(setup):
    _, _, _, ranked = setup
    assert [r[0] for r in ranked] == ["doc_5", "doc_123", "doc_999"], ranked


def test_shapes_single_query_large_k_and_batching(setup):
    _, index, queries, ranked = setup
    assert all(len(r) == 10 for r in index.search(queries, k=10))
    assert index.search(queries[0], k=5) == [ranked[0]]
    assert len(index.search(queries[:1], k=5000)[0]) == N
    assert index.search(queries, k=5, query_batch_size=1) == ranked


def test_save_load_round_trip(setup):
    _, index, queries, ranked = setup
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "index.pt")
        index.save(path)
        loaded = VectorIndex.load(path)
        assert loaded.doc_ids == index.doc_ids
        assert loaded.search(queries, k=5) == ranked


def test_mismatched_embeddings_and_ids_rejected(setup):
    emb = setup[0]
    with pytest.raises(ValueError):
        VectorIndex(emb, DOC_IDS[:-1])


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
