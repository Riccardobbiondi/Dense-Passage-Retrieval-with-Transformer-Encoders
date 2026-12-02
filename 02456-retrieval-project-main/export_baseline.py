# Run the baseline using the corpus, TF-IDF and BM25 classes

import argparse
from pathlib import Path
from time import perf_counter

from src.data_utils.corpus import Corpus, get_queries
from src.retrievers.tf_idf import TFIDF
from src.retrievers.bm25 import BM25
from src.data_utils import download_retrieval_datasets
from src.retrievers.ranking import iter_ranking, save_run
from check_baseline import check_run

ROOT_DIR = Path(__file__).resolve().parent          # Root directory of the project
SPLITS = {"fiqa": "test", "squad": "validation"}    # Determines which split of the dataset to use for each dataset
TOP_K = 10          # Number of top passages to retrieve for each query
BATCH_SIZE = 32     # Batch size for ranking queries

def run_dataset(dataset):
    # Export and validate the ranking of one dataset from TF-IDF and BM25 retrievers, 
    # saving the results in JSONL format

    split = SPLITS[dataset]
    print(f"Loading {dataset} dataset, split: {split}")

    corpus = Corpus(dataset_name=dataset, base_dir=ROOT_DIR / "retrieval_data")
    documents = corpus.all_documents
    queries = get_queries(corpus, split=split)
    folder = ROOT_DIR / "outputs" / "lexical" / dataset / split
    print(f"{len(documents)} documents, {len(queries)} queries, saving to {folder}")

    for name, class_ in [("TFIDF", TFIDF), ("BM25", BM25)]:
        print(f"Running {name}...")
        start_time = perf_counter()
        retriever = class_(documents=documents)
        tag = name
        params = {}

        if name == "BM25":
            params = {"k1": retriever.k1, "b": retriever.b}
            tag = f"bm25_k1_{retriever.k1}_b_{retriever.b}"

        # Describe the run, including the dataset, split, method and top k settings
        metadata = {                
            "dataset": dataset, 
            "split": split, 
            "method": name, 
            "parameters": params,
            "query_count": len(queries),
            "document_count": len(documents),
            "k": TOP_K,
            "skipped_queries": corpus.skipped_queries[split],
            "ties": "corpus order",
            "tokenizer": "lowercase Unicode letters and digits"}

        revision = getattr(download_retrieval_datasets, dataset.upper() + "_REVISION", None)
        if revision is not None:
            metadata["revision"] = revision

        path = folder / f"{tag}_top{TOP_K}_all.jsonl"
        rankings = iter_ranking(retriever, queries, k=TOP_K, batch_size=BATCH_SIZE)
        # Each query is saved immidiately to the file so we do not need to keep all the results in memory
        save_run(path, metadata, rankings)
        del retriever

        check_run(path, queries, corpus.passages)
        tot_time = perf_counter() - start_time
        print(f"Saved {path.relative_to(ROOT_DIR)} in {tot_time:.2f} seconds.")
        print()


if __name__ == "__main__":
    # Export and validate TF-IDF and BM25 rankings for both datasets

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=SPLITS, nargs="+", help="Dataset(s) to run the baseline on")
    for dataset in parser.parse_args().dataset:
        run_dataset(dataset)
        