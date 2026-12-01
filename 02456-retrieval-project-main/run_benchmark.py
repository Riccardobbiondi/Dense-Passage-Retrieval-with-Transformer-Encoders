"""
Benchmark harness: runs several retrieval methods on the same data, saves one run
file per (dataset, method) and prints the comparison table.

Put this file next to export_baseline.py (repo root). It reuses ranking.py
(top-k + JSONL run files), check_baseline.py (validation), run_metrics.py (tables)
and the DPR class of src/retrievers/dpr.py.

Examples
--------
    # lexical baselines on both datasets
    python run_benchmark.py fiqa squad --methods tfidf bm25

    # + DPR checkpoints trained with training_pipeline.py (LABEL=checkpoint path)
    python run_benchmark.py fiqa --methods bm25 \
        --dpr default=checkpoints/dpr/fiqa/default_mean/best.pt \
        --dpr bert=checkpoints/dpr/fiqa/bert_cls/best.pt

    # + a pretrained backbone with NO fine-tuning (LABEL=MODEL[:POOLING])
    python run_benchmark.py fiqa --methods bm25 --zero-shot bert=bert-base-uncased:cls

    # only the table, from runs already on disk
    python -m src.evaluation.run_metrics outputs/runs
"""

import argparse
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

from check_baseline import check_run
from src.evaluation.run_metrics import collect_runs, table_rows, to_markdown
from src.retrievers.ranking import iter_ranking, save_run

ROOT_DIR = Path(__file__).resolve().parent
SPLITS = {"fiqa": "test", "squad": "validation"}  # evaluation split of each dataset


@dataclass
class BenchData:
    dataset: str
    split: str
    documents: object      # what the Retriever constructors take (corpus.all_documents)
    queries: list          # list[Query] of the evaluation split
    passages: dict         # {doc_id: text}
    skipped_queries: int = 0
    revision: str = None


def load_data(dataset):
    from src.data_utils import download_retrieval_datasets
    from src.data_utils.corpus import Corpus, get_queries

    split = SPLITS[dataset]
    corpus = Corpus(dataset_name=dataset, base_dir=ROOT_DIR / "retrieval_data")
    return BenchData(
        dataset=dataset,
        split=split,
        documents=corpus.all_documents,
        queries=get_queries(corpus, split=split),
        passages=corpus.passages,
        skipped_queries=corpus.skipped_queries[split],
        revision=getattr(download_retrieval_datasets, dataset.upper() + "_REVISION", None),
    )


def safe_name(text):
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in text)


# ----------------------------------------------------------------------------
# Method factories: factory(documents) -> Retriever
# ----------------------------------------------------------------------------
def lexical_factory(name):
    from src.retrievers.bm25 import BM25
    from src.retrievers.tf_idf import TFIDF
    return {"tfidf": TFIDF, "bm25": BM25}[name]


def dense_factory(checkpoint, dataset, label, cache_dir, device=None, encode_batch_size=None):
    """Fine-tuned DPR from a checkpoint (best.pt / last.pt of training_pipeline.py).
    The checkpoint defines architecture and tokenisation. The encoded passages are cached
    in cache_dir; DPR checks that the cache matches checkpoint and corpus.
    encode_batch_size only changes peak GPU memory while encoding, not the results."""
    def factory(documents):
        from src.retrievers.dpr import DPR
        cfg = None
        if encode_batch_size:
            from omegaconf import OmegaConf
            cfg = OmegaConf.create({"model": {}, "retriever": {"encode_batch_size": encode_batch_size}})
        return DPR(cfg, documents=documents, checkpoint_path=checkpoint, device=device,
                   passage_index_path=str(Path(cache_dir) / f"{dataset}_{safe_name(label)}.pt"))
    return factory


def zero_shot_factory(spec, device=None, encode_batch_size=None):
    """Pretrained backbone, no fine-tuning. spec = 'MODEL[:POOLING]', e.g. bert-base-uncased:cls."""
    def factory(documents):
        from omegaconf import OmegaConf
        from src.retrievers.dpr import DPR
        name, _, pooling = spec.partition(":")
        cfg = OmegaConf.create({
            "model": {"name": name, "backbone": "pretrained", "pretrained_name": name,
                      "pooling_type": pooling or "cls"},
            "retriever": {"encode_batch_size": encode_batch_size} if encode_batch_size else {},
            "device": device,
        })
        return DPR(cfg, documents=documents, device=device)
    return factory


# ----------------------------------------------------------------------------
# One run
# ----------------------------------------------------------------------------
def run_method(data, method, label, factory, out_dir, k=10, batch_size=32, params=None):
    """Build the retriever, rank every query, save + validate the run. -> path."""
    start = perf_counter()
    retriever = factory(data.documents)
    index_time = perf_counter() - start

    if params is None:  # BM25 exposes its hyper-parameters
        params = {p: getattr(retriever, p) for p in ("k1", "b") if hasattr(retriever, p)}

    start = perf_counter()
    rankings = list(iter_ranking(retriever, data.queries, k=k, batch_size=batch_size))
    search_time = perf_counter() - start

    metadata = {
        "dataset": data.dataset, "split": data.split, "method": method, "label": label,
        "parameters": params, "query_count": len(data.queries),
        "document_count": len(data.passages), "k": k,
        "skipped_queries": data.skipped_queries, "ties": "corpus order",
        "index_time_s": round(index_time, 3), "search_time_s": round(search_time, 3),
        "ms_per_query": round(1000 * search_time / max(len(data.queries), 1), 3),
    }
    if data.revision is not None:
        metadata["revision"] = data.revision

    path = Path(out_dir) / data.dataset / data.split / f"{safe_name(label)}_top{k}_all.jsonl"
    save_run(path, metadata, rankings)
    check_run(path, data.queries, data.passages)
    del retriever
    return path


def run_dataset(data, methods, extra, out_dir, k=10):
    """methods: lexical names. extra: {label: (method, factory)} for the dense runs."""
    paths = []
    for name in methods:
        print(f"[{data.dataset}] {name} ...")
        paths.append(run_method(data, name, name, lexical_factory(name), out_dir, k=k))
    for label, (method, factory) in extra.items():
        print(f"[{data.dataset}] {label} ...")
        paths.append(run_method(data, method, label, factory, out_dir, k=k, params={}))
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("datasets", nargs="+", choices=SPLITS)
    parser.add_argument("--methods", nargs="*", default=["tfidf", "bm25"], choices=["tfidf", "bm25"])
    parser.add_argument("--dpr", action="append", default=[], metavar="LABEL=CHECKPOINT")
    parser.add_argument("--zero-shot", action="append", default=[], metavar="LABEL=MODEL[:POOLING]")
    parser.add_argument("--out", default=str(ROOT_DIR / "outputs" / "runs"))
    parser.add_argument("--cache-dir", default=str(ROOT_DIR / "outputs" / "indexes"))
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--device", default=None, help="default: cuda if available")
    parser.add_argument("--encode-batch-size", type=int, default=None,
                        help="passages encoded per forward pass by the dense methods (lower it on GPU out-of-memory)")
    args = parser.parse_args()

    all_paths = []
    for dataset in args.datasets:
        extra = {}
        for item in args.dpr:
            label, checkpoint = item.split("=", 1)
            extra[f"dpr:{label}"] = ("dpr", dense_factory(checkpoint, dataset, label, args.cache_dir, args.device,
                                                               args.encode_batch_size))
        for item in args.zero_shot:
            label, spec = item.split("=", 1)
            extra[f"zero-shot:{label}"] = ("dpr", zero_shot_factory(spec, args.device, args.encode_batch_size))

        data = load_data(dataset)
        print(f"{dataset}: {len(data.passages)} passages, {len(data.queries)} queries ({data.split})")
        all_paths += run_dataset(data, args.methods, extra, args.out, k=args.k)

    results = [r for p in all_paths for r in collect_runs(p)]
    print()
    print(to_markdown(table_rows(results)))


if __name__ == "__main__":
    main()