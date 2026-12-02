# Check a saved top-k run for a dataset and split and summarize the retrieved results.

import json
from pathlib import Path
from math import isfinite

def check_run(path, queries, passages):
    # Validate a saved retrieval run and summarize the result averaged over queries
    # Raise an error if the saved rankings differ from the evaluation data

    found = 0
    precision = 0.0
    recall = 0.0
    mrr = 0.0
    mrr_at_k = 0.0

    with path.open(encoding="utf-8") as stream:
        meta = json.loads(next(stream))
        k = meta["k"]
        tot = len(queries)
        if meta["type"] != "metadata" or meta["query_count"] != tot or meta["document_count"] != len(passages):
            raise ValueError(f"Run file {path} has invalid metadata: {meta}")

        if tot == 0 or k < 1:
            raise ValueError(f"Empty evaluation or invalid k in run file {path}")

        for query, line in zip(queries, stream, strict=True):
            row = json.loads(line)
            if row["query_id"] != query.id or row["relevant_document_ids"] != query.relevant_document_ids:
                raise ValueError(f"Query / annotations mismatch in run file {path}")

            hits = row["hits"]
            ids = [hit["document_id"] for hit in hits]
            scores = [hit["score"] for hit in hits]
            ranks = [hit["rank"] for hit in hits]


            if len(hits) != min(k, len(passages)) or len(set(ids)) != len(ids):
                raise ValueError(f"Run file {path} has invalid number of unique hits, {len(hits)}, for query {query.id}")

            if ranks != list(range(1, len(hits) + 1)) or any(doc_id not in passages for doc_id in ids):
                raise ValueError(f"Run file {path} has invalid ranks or document ids for query {query.id}")

            if not all(isfinite(score) for score in scores) or scores != sorted(scores, reverse=True):
                raise ValueError(f"Run file {path} has invalid scores for query {query.id}")

            gold = set(query.relevant_document_ids)
            positions = [rank for rank, doc_id in enumerate(ids, start=1) if doc_id in gold]
            first = row["first_relevant_rank"]
            if not gold or first is None or not 1 <= first <= len(passages):
                raise ValueError(f"Run file {path} has invalid first_relevant_rank for query {query.id}")
            
            # Check that the first relevant hit in the top-k hits is consistent with the full ranking
            top_first = positions[0] if positions else None
            if top_first != (first if first <= k else None):
                raise ValueError(f"Run file {path} has inconsistent first_relevant_rank for query {query.id}. Top-k hits and full rank disagree.")

            if positions:
                found += 1
                mrr_at_k += 1 / positions[0] 

            precision += len(positions) / k
            recall += len(positions) / len(gold)

            # Count the first relevant passage in the full ranking for MRR, even if it is beyond the top-k
            mrr += 1 / first

    print(
        f"Run file {path} summary: "
        f"OK {meta['dataset']}/{meta['split']} {meta['method']} | {tot} queries |"
        f"found {found}/{tot} queries with at least one relevant document in the top {k}, "
        f"precision: {precision/tot:.4f}, recall: {recall/tot:.4f}, "
        f"MRR: {mrr/tot:.4f}, MRR@{k}: {mrr_at_k/tot:.4f}"
    )