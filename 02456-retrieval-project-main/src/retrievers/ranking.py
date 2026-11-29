from pathlib import Path
import json
from tempfile import NamedTemporaryFile

import numpy as np
from src.data_utils.query import Query
from src.retrievers.base_retriever import Retriever


def iter_ranking(model: Retriever, queries: list[Query], k: int, batch_size: int = 32):
    if k < 1 or batch_size < 1:
        raise ValueError("k and batch_size must be positive integers.")

    doc_ids = [doc.GetId() for doc in model.index.GetDocuments()]
    index = {doc_id: i for i, doc_id in enumerate(doc_ids)}

    for i in range(0, len(queries), batch_size):
        batch = queries[i:i + batch_size]
        scores = model.CalculateScores([query.text for query in batch])
        for query, row in zip(batch, scores, strict=True):
            # Stable sort keep corpus order when scores are equal
            order = np.argsort(-row, kind='stable')
            hits = [(doc_ids[j], float(row[j])) for j in order[:k]]
            relevant = np.zeros(len(doc_ids), dtype=bool)
            for doc_id in query.relevant_document_ids:
                relevant[index[doc_id]] = True
            positions = np.flatnonzero(relevant[order])
            first = int(positions[0]) + 1 if len(positions) else None
            yield query, hits, first

def rank_queries(model: Retriever, queries: list[Query], k: int) -> dict[str, list[tuple[str, float]]]:
    results = {}
    for query, hits, first in iter_ranking(model, queries, k):
        results[query.id] = hits
    return results

def save_run(path: Path, metadata: dict, rankings) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = NamedTemporaryFile(mode="w", encoding="utf-8", delete=False, dir=path.parent)
    temp_path = Path(temp.name)
    try:
        with temp as stream:
            stream.write(json.dumps({"type": "metadata", **metadata}) + "\n")
            for query, hits, first in rankings:
                record = {
                    "type": "query",
                    "query_id": query.id,
                    "relevant_document_ids": query.relevant_document_ids,
                    "first_relevant_rank": first,
                    "hits": [{"rank": rank, "document_id": doc_id, "score": score} for rank, (doc_id, score) in enumerate(hits, start=1)]
                }
                stream.write(json.dumps(record) + "\n")
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)