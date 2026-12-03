"""
Per-query retrieval metrics on a binary relevance list in ranked order, e.g. [0, 1, 0, 1, 0].

    Pk    precision@k
    Rk    recall@k, divided by all the relevant documents of the query
    MRR   reciprocal rank of the first relevant document in the top k (0 if none)
    MAP   average precision@k, normalised by min(k, number of relevant documents)
    NDCG  nDCG@k with binary gains

P, R and MRR use the same definitions as run_metrics.py, which computes the tables from the run files.
"""

import math

from src.data_utils.query import Query
from src.evaluation.run_metrics import precision_at_k, recall_at_k, reciprocal_rank


def _check(relevancies, k):
    if len(relevancies) < k:
        raise ValueError(f"Length of relevancies ({len(relevancies)}) is less than k ({k})")


def Pk(relevancies: list[bool], k: int):
    _check(relevancies, k)
    return precision_at_k(relevancies, k)


def Rk(relevancies: list[bool], k: int, query: Query):
    _check(relevancies, k)
    return recall_at_k(relevancies, query.getNumberOfRelevantDocuments(), k)


def MRR(relevancies: list[bool], k: int):
    _check(relevancies, k)
    return reciprocal_rank(relevancies, k)


def MAP(relevancies: list[bool], k: int, query: Query):
    _check(relevancies, k)
    found, total = 0, 0.0
    for i in range(k):
        if relevancies[i]:
            found += 1
            total += found / (i + 1)
    return total / min(k, query.getNumberOfRelevantDocuments())


def NDCG(relevancies: list[bool], k: int, query: Query):
    _check(relevancies, k)
    dcg = sum(1 / math.log2(i + 2) for i in range(k) if relevancies[i])
    # ideal ranking: all the relevant documents of the query first
    n_ideal = min(k, query.getNumberOfRelevantDocuments())
    idcg = sum(1 / math.log2(i + 2) for i in range(n_ideal))
    return dcg / idcg


def Evaluate(relevancies: list[list[bool]], queries: list[Query]):
    """Mean recall over the whole retrieved list of each query."""
    assert len(relevancies) == len(queries), 'The number of relevant passages must match the number of queries'
    total = sum(sum(rel) / q.getNumberOfRelevantDocuments() for rel, q in zip(relevancies, queries))
    return {'recall': total / len(queries)}
