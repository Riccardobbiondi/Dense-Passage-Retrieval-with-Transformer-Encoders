"""
Tests for run_metrics and run_benchmark.
Run from the repo root:   python -m pytest test      # or: python test/test_ric.py

Runs without PyTorch: a small numpy retriever stands in for DPR, and a fake
src.retrievers.dpr module checks how the harness calls Yoshi's DPR class.
"""

import os

# Anaconda's numpy (MKL) and PyTorch each ship an OpenMP runtime; when pytest also collects
# test_vector_index.py (which imports torch), numpy matmuls abort on Windows. Must be set before numpy is imported.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import json
import sys
import tempfile
import types
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from run_benchmark import (BenchData, dense_factory, lexical_factory, run_method,
                           zero_shot_factory)
from src.data_utils.query import Query
from src.evaluation.run_metrics import (collect_runs, evaluate_run, query_scores,
                                        table_rows, to_csv, to_markdown)
from src.retrievers.base_retriever import Retriever


# ---------------------------------------------------------------- metrics by hand
def make_record(ranked, relevant, k=10):
    pad = [f"pad{i}" for i in range(k - len(ranked))]
    hits = [{"rank": i, "document_id": d, "score": float(k - i)}
            for i, d in enumerate(ranked + pad, start=1)]
    return {"query_id": "q", "relevant_document_ids": relevant, "hits": hits}


def test_hand_example():
    # relevant {A,B,C}; ranking X A Y B Z W ...
    s = query_scores(make_record(list("XAYBZW"), ["A", "B", "C"]), ks=(1, 4, 10))
    assert s["P@1"] == 0 and s["P@4"] == 0.5 and s["P@10"] == 0.2
    assert abs(s["R@4"] - 2 / 3) < 1e-9 and abs(s["R@10"] - 2 / 3) < 1e-9
    assert s["MRR@10"] == 0.5


def test_nothing_found_and_first_beyond_k():
    s = query_scores(make_record(list("XYZ"), ["A"]), ks=(5,))
    assert s["P@5"] == 0 and s["R@5"] == 0 and s["MRR@5"] == 0
    s = query_scores(make_record(list("XYZWVA"), ["A"]), ks=(5,))  # A is 6th, outside k=5
    assert s["MRR@5"] == 0


def test_metrics_module_reviewer_example():
    # 3 relevant documents, only 1 found, at rank 1 (example from the review)
    from src.evaluation import metrics
    q = Query("q", "q", ["A", "B", "C"])
    rel = [1] + [0] * 9
    assert abs(metrics.MAP(rel, 10, q) - 1 / 3) < 1e-9
    ideal = 1 + 1 / np.log2(3) + 1 / np.log2(4)
    assert abs(metrics.NDCG(rel, 10, q) - 1 / ideal) < 1e-9          # ~0.469
    assert abs(metrics.Rk(rel, 10, q) - 1 / 3) < 1e-9
    # perfect ranking of all relevant documents -> 1.0
    assert metrics.MAP([1, 1, 1] + [0] * 7, 10, q) == 1.0
    assert abs(metrics.NDCG([1, 1, 1] + [0] * 7, 10, q) - 1.0) < 1e-9
    assert metrics.NDCG([0] * 10, 10, q) == 0 and metrics.MAP([0] * 10, 10, q) == 0


def test_metrics_module_agrees_with_run_metrics():
    # more relevant documents than k: recall must divide by all of them in both modules
    from src.evaluation import metrics
    relevant = [f"r{i}" for i in range(12)]
    ranked = ["r0", "x", "r1", "r2", "x2", "r3", "r4", "x3", "x4", "x5"]
    q = Query("q", "q", relevant)
    rel = [1 if d in relevant else 0 for d in ranked]
    s = query_scores(make_record(ranked, relevant), ks=(5, 10))
    assert abs(metrics.Rk(rel, 10, q) - s["R@10"]) < 1e-9 and abs(s["R@10"] - 5 / 12) < 1e-9
    assert abs(metrics.Rk(rel, 5, q) - s["R@5"]) < 1e-9
    assert metrics.Pk(rel, 10) == s["P@10"] and metrics.MRR(rel, 10) == s["MRR@10"]


def write_run(path, records, k=10, **meta):
    base = {"type": "metadata", "dataset": "toy", "split": "test", "method": "m", "k": k,
            "query_count": len(records), "document_count": 100}
    with open(path, "w", encoding="utf-8") as f:
        f.write(json.dumps({**base, **meta}) + "\n")
        for r in records:
            f.write(json.dumps({"type": "query", **r}) + "\n")


def test_evaluate_run_skips_queries_without_relevant_and_checks_k():
    with tempfile.TemporaryDirectory() as tmp:
        records = [make_record(["A"], ["A"]) | {"query_id": "q1"},
                   make_record(["X"], []) | {"query_id": "q2"}]
        path = Path(tmp) / "run.jsonl"
        write_run(path, records)
        res = evaluate_run(path, ks=(1, 10))
        assert res["n_queries"] == 1 and res["scores"]["MRR@10"] == 1.0
        try:
            evaluate_run(path, ks=(20,))
            raise AssertionError("expected ValueError")
        except ValueError:
            pass


# ------------------------------------------------------------ harness end to end
TOPICS = 40


def toy_data():
    doc_ids = [f"toy-d{i}" for i in range(TOPICS)]
    texts = [f"topic{i} common words about subject number {i} and more" for i in range(TOPICS)]
    documents = [{"text": [t], "document_id": [d]} for t, d in zip(texts, doc_ids)]
    queries = [Query(f"what is topic{i}", f"toy-test-{i}", [doc_ids[i]]) for i in range(0, TOPICS, 2)]
    return BenchData("toy", "test", documents, queries, dict(zip(doc_ids, texts)))


class FakeDense(Retriever):
    """Stand-in for DPR: same interface (Retriever + CalculateScores -> numpy [Q, N])."""
    def __init__(self, documents):
        super().__init__(documents=documents)
        texts = [d.GetText() for d in self.index.GetDocuments()]
        self.vocab = {w: i for i, w in enumerate(sorted({w for t in texts for w in t.split()}))}
        self.matrix = self.__bow(texts)

    def __bow(self, texts):
        out = np.zeros((len(texts), len(self.vocab)), dtype="float32")
        for row, text in enumerate(texts):
            for word in text.split():
                if word in self.vocab:
                    out[row, self.vocab[word]] = 1.0
        return out

    def CalculateScores(self, queries):
        return self.__bow(list(queries)) @ self.matrix.T


def test_harness_end_to_end():
    data = toy_data()
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "runs"
        for label, method, factory in [("tfidf", "tfidf", lexical_factory("tfidf")),
                                       ("bm25", "bm25", lexical_factory("bm25")),
                                       ("dpr:fake", "dpr", FakeDense)]:
            run_method(data, method, label, factory, out, k=10, batch_size=7,
                       params={} if method == "dpr" else None)

        results = collect_runs(out)
        assert [r["meta"]["label"] for r in results] == ["bm25", "dpr:fake", "tfidf"]
        for r in results:
            assert r["n_queries"] == len(data.queries)
            assert r["scores"]["MRR@10"] > 0.9, (r["meta"]["label"], r["scores"])
            assert "index_time_s" in r["meta"] and "ms_per_query" in r["meta"]
        bm25 = next(r for r in results if r["meta"]["label"] == "bm25")
        assert bm25["meta"]["parameters"] == {"k1": 1.5, "b": 0.75}

        groups = table_rows(results)
        markdown = to_markdown(groups)
        assert "### toy (test)" in markdown and "dpr:fake" in markdown and "MRR@10" in markdown
        to_csv(groups, Path(tmp) / "results.csv")
        assert (Path(tmp) / "results.csv").read_text().startswith("dataset,split,Method")


# ------------------------------------------------- wiring with Yoshi's DPR class
def test_dpr_factories_call_dpr_correctly():
    calls = []

    class FakeDPR(FakeDense):
        def __init__(self, cfg=None, documents=None, checkpoint_path=None, device=None,
                     passage_index_path=None):
            calls.append(dict(cfg=cfg, checkpoint_path=checkpoint_path, device=device,
                              passage_index_path=passage_index_path))
            super().__init__(documents)

    fake_dpr = types.ModuleType("src.retrievers.dpr")
    fake_dpr.DPR = FakeDPR
    patched = {"src.retrievers.dpr": fake_dpr}
    try:
        import omegaconf  # noqa: F401
    except ImportError:
        fake_omegaconf = types.ModuleType("omegaconf")
        fake_omegaconf.OmegaConf = types.SimpleNamespace(create=lambda d: d)
        patched["omegaconf"] = fake_omegaconf

    saved = {name: sys.modules.get(name) for name in patched}
    sys.modules.update(patched)
    try:
        documents = toy_data().documents

        dense_factory("ckpt/best.pt", "toy", "my:label", "cache_dir", device="cpu")(documents)
        call = calls[-1]
        assert call["cfg"] is None and call["checkpoint_path"] == "ckpt/best.pt"
        assert call["device"] == "cpu"
        assert Path(call["passage_index_path"]) == Path("cache_dir") / "toy_my_label.pt"

        zero_shot_factory("bert-base-uncased:mean")(documents)
        cfg = calls[-1]["cfg"]
        assert cfg["model"]["pretrained_name"] == "bert-base-uncased"
        assert cfg["model"]["pooling_type"] == "mean" and cfg["model"]["backbone"] == "pretrained"
        assert calls[-1]["checkpoint_path"] is None

        zero_shot_factory("answerdotai/ModernBERT-base")(documents)  # pooling defaults to cls
        assert calls[-1]["cfg"]["model"]["pooling_type"] == "cls"
    finally:
        for name, module in saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
    print("All tests passed.")