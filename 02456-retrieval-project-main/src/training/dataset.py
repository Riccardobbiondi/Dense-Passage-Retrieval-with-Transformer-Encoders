import random
from collections import deque

import torch
from torch.utils.data import Dataset, Sampler
from src.data_utils.corpus import Corpus, get_queries, get_train_pairs

Pair = tuple[str, str, str, str]

# Final evaluation split (see export_baseline.py).
# SQuAD has no test split, so its `validation` split is the evaluation split.
EVALUATION_SPLITS = {"fiqa": "test", "squad": "validation"}

# Same as get_train_pairs, but for any split
def build_pairs(corpus: Corpus, split: str) -> list[Pair]:
    pairs = [] 
    for query in get_queries(corpus, split):
        for doc_id in query.relevant_document_ids:
            pairs.append((query.id, query.text, doc_id, corpus.passages[doc_id]))
    return pairs

# Hold out a fraction of the *passages* (not of the pairs), so that no passage appears in both the train and the validation pairs. Every pair whose positive passage is held out goes to validation.
def split_pairs_by_passage(pairs: list[Pair], holdout_fraction: float, seed: int) -> tuple[list[Pair], list[Pair]]:
    doc_ids = sorted({pair[2] for pair in pairs})
    rng = random.Random(seed)
    rng.shuffle(doc_ids)
    n_holdout = max(1, int(round(holdout_fraction * len(doc_ids))))
    holdout = set(doc_ids[:n_holdout])
    train = [pair for pair in pairs if pair[2] not in holdout]
    val = [pair for pair in pairs if pair[2] in holdout]
    return train, val

# Train pairs come from the `train` split. Validation pairs come from the `validation` split when that split is not the dataset's evaluation split (FiQA); otherwise (SQuAD) a passage-level holdout of the train split is used.
def make_train_val_pairs(corpus: Corpus, dataset_name: str, holdout_fraction: float = 0.05,
                         seed: int = 42) -> tuple[list[Pair], list[Pair]]:
    train_pairs = get_train_pairs(corpus)
    evaluation_split = EVALUATION_SPLITS.get(dataset_name)

    if corpus.val is not None and evaluation_split != "validation":
        val_pairs = build_pairs(corpus, "validation")
    else:
        train_pairs, val_pairs = split_pairs_by_passage(train_pairs, holdout_fraction, seed)
    return train_pairs, val_pairs


# Random subset of n pairs (for smoke tests). n=None keeps everything.
def subsample(pairs: list[Pair], n: int, seed: int) -> list[Pair]:
    if n is None or n >= len(pairs):
        return pairs
    rng = random.Random(seed)
    return rng.sample(pairs, n)


class PairDataset(Dataset):
    def __init__(self, pairs: list[Pair]):
        self.pairs = list(pairs)

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx) -> Pair:
        return self.pairs[idx]

"""
    Yields batches of indices in which every query_id and every doc_id appears at most once.

    With in-batch negatives, a repeated passage would be treated as a negative for a query it is actually relevant for
    and a repeated query would see its other positive passage as a negative (false negatives). Conflicting pairs are deferred to later batches, not dropped.
"""
class UniqueInBatchSampler(Sampler):


    def __init__(self, pairs: list[Pair], batch_size: int, shuffle: bool = True, seed: int = 0, drop_last: bool = False):
        if batch_size < 2:
            raise ValueError("batch_size must be at least 2 for in-batch negatives.")
        self.keys = [(pair[0], pair[2]) for pair in pairs]
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.seed = seed
        self.drop_last = drop_last
        self.epoch = 0

    # Call at the start of every epoch so each epoch gets a different shuffle.
    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        n = len(self.keys) # Exact when no pairs conflict - conflicts can only add a few extra smaller batches at the end.
        return n // self.batch_size if self.drop_last else (n + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        order = list(range(len(self.keys)))
        if self.shuffle:
            random.Random(self.seed + self.epoch).shuffle(order)

        deferred = deque()
        stream = iter(order)
        exhausted = False

        while True:
            batch, queries, docs = [], set(), set()

            # Retry pairs deferred from earlier batches
            for _ in range(len(deferred)):
                idx = deferred.popleft()
                if len(batch) < self.batch_size and self.__fits(idx, queries, docs):
                    self.__add(idx, batch, queries, docs)
                else:
                    deferred.append(idx)

            # then fill from the shuffled stream
            while len(batch) < self.batch_size and not exhausted:
                idx = next(stream, None)
                if idx is None:
                    exhausted = True
                    break
                if self.__fits(idx, queries, docs):
                    self.__add(idx, batch, queries, docs)
                else:
                    deferred.append(idx)

            if not batch:
                return
            if len(batch) < self.batch_size and self.drop_last:
                return
            if len(batch) < 2:
                # A single pair has no negatives, so it contributes nothing to the loss
                if exhausted and not deferred:
                    return
                continue
            yield batch

    def __fits(self, idx, queries, docs) -> bool:
        query_id, doc_id = self.keys[idx]
        return query_id not in queries and doc_id not in docs

    def __add(self, idx, batch, queries, docs) -> None:
        query_id, doc_id = self.keys[idx]
        batch.append(idx)
        queries.add(query_id)
        docs.add(doc_id)

# Tokenises the queries and passages of a batch separately (different max lengths).
class PairCollator:
    def __init__(self, tokenizer, max_query_length: int, max_passage_length: int):
        self.tokenizer = tokenizer
        self.max_query_length = max_query_length
        self.max_passage_length = max_passage_length

    def __call__(self, batch: list[Pair]) -> dict:
        query_ids, query_texts, doc_ids, passage_texts = zip(*batch)
        queries = self.tokenizer(list(query_texts), padding = True, truncation = True, max_length = self.max_query_length, return_tensors = "pt")
        passages = self.tokenizer(list(passage_texts), padding = True, truncation = True, max_length = self.max_passage_length, return_tensors = "pt")
        return {
            "query_input_ids": queries["input_ids"],
            "query_attention_mask": queries["attention_mask"],
            "passage_input_ids": passages["input_ids"],
            "passage_attention_mask": passages["attention_mask"],
            "query_ids": list(query_ids),
            "doc_ids": list(doc_ids),
        }


def make_loader(pairs: list[Pair], tokenizer, batch_size: int, max_query_length: int, max_passage_length: int, shuffle: bool, seed: int = 0, drop_last: bool = False, worker_count: int = 0):
    sampler = UniqueInBatchSampler(pairs, batch_size, shuffle, seed, drop_last)
    return torch.utils.data.DataLoader(PairDataset(pairs), batch_sampler=sampler, collate_fn = PairCollator(tokenizer, max_query_length, max_passage_length), num_workers = worker_count)
