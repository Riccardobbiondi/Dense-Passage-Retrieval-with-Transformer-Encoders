"""
Quick CPU smoke test for the DPR training pipeline. 
- Run from 02456-retrieval-project-main/:

    python test/test_dpr.py                  # FiQA, from-default encoder
    python test/test_dpr.py --dataset squad
    python test/test_dpr.py --pooling mean   # also: max
    python test/test_dpr.py --model bert     # pretrained backbone (a tiny 2-layer BERT by default, fast on CPU)
    python test/test_dpr.py --model bert --pretrained-name bert-base-uncased   # the real BERT-base (slow on CPU)
    python test/test_dpr.py --model modernbert                                 # ModernBERT-base (slow on CPU)

It checks that:
  1. the loss behaves (positive, decreases when the true pair gets a higher score),
  2. batches never repeat a query_id or doc_id,
  3. a tiny training run works and writes checkpoints,
  4. a checkpoint reloads to identical encodings,
  5. the encoded passages are stored in VectorIndex, cached to disk and reloaded identically, and VectorIndex.search agrees with CalculateScores,
  6. DPR in retrieval mode passes the ranking pipeline (iter_ranking -> save_run -> check_run) on a small passage subset.

The first run downloads the dataset into retrieval_data/ (FiQA's passage collection is ~57k passages).
"""
import argparse
import os
import random
import sys
from pathlib import Path

import torch
from datasets import Dataset
from hydra import compose, initialize_config_dir

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))  # project root, for `src` and the top-level scripts

from src.evaluation.check_baseline import check_run
from src.data_utils.corpus import get_queries
from src.retrievers.dpr import DPR
from src.retrievers.ranking import iter_ranking, save_run
from src.training.dataset import EVALUATION_SPLITS, UniqueInBatchSampler
from src.training.loss import DPRLoss
from training_pipeline import run_training

# Official tiny BERT from Google (2 layers, hidden size 128, bert-base-uncased vocabulary): fast smoke tests on CPU
TINY_BERT = "google/bert_uncased_L-2_H-128_A-2"

def check_loss() -> None:
    loss_fn = DPRLoss()
    queries = torch.eye(4)
    per_pair = loss_fn(queries, torch.eye(4) * 5)
    assert per_pair.shape == (4,), per_pair.shape                    #
    good = per_pair.mean()                                           # 
    bad = loss_fn(queries, torch.eye(4)[[1, 2, 3, 0]] * 5).mean()    
    assert good.item() > 0, good
    assert good < bad, (good, bad)
    zero = DPRLoss(scale=1e-6)(queries, torch.eye(4) * 5).mean()   # scores ~0 -> uniform softmax -> ln(B)
    assert abs(zero.item() - torch.log(torch.tensor(4.0)).item()) < 1e-3, zero
    print(f"[ok] loss: aligned {good.item():.4f} < misaligned {bad.item():.4f}, tiny scale -> ln(4)")


def check_sampler(pairs) -> None:
    sampler = UniqueInBatchSampler(pairs, batch_size=16, shuffle=True, seed=0)
    seen = 0
    for batch in sampler:
        query_ids = [pairs[i][0] for i in batch]
        doc_ids = [pairs[i][2] for i in batch]
        assert len(set(query_ids)) == len(query_ids), "duplicate query_id in batch"
        assert len(set(doc_ids)) == len(doc_ids), "duplicate doc_id in batch"
        seen += len(batch)
    print(f"[ok] sampler: {seen}/{len(pairs)} pairs batched without duplicate queries or passages")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="fiqa", choices=["fiqa", "squad"])
    parser.add_argument("--model", default="default", choices=["default", "bert", "modernbert"],
                        help="default = from-default encoder, bert / modernbert = pretrained backbone")
    parser.add_argument("--pretrained-name", default=None,
                        help="Hugging Face model id; defaults to a tiny official BERT for --model bert")
    parser.add_argument("--pooling", default=None, choices=["cls", "mean", "max"], help="default: from the config")
    parser.add_argument("--scale", default=None, help='"inv_sqrt_d", 1.0 or any positive number; default: from the config')
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--n-queries", type=int, default=20, help="queries used for the retrieval check")
    parser.add_argument("--n-passages", type=int, default=500, help="passages in the retrieval subset")
    args = parser.parse_args()

    check_loss()

    pretrained = args.model != "default"
    pretrained_name = args.pretrained_name
    if args.model == "bert" and pretrained_name is None:
        pretrained_name = TINY_BERT

    tag = "_".join([args.model, args.pooling or "default", f"scale-{args.scale or 'default'}"])
    smoke_dir = ROOT_DIR / "outputs" / "test_dpr" / args.dataset / tag.replace("/", "-")
    overrides = [f"dataset={args.dataset}", "device=cpu"]
    if pretrained:
        overrides.append(f"model={args.model}")
        if pretrained_name:
            overrides.append(f"model.pretrained_name={pretrained_name}")
    else:
        overrides.append("model.n_layers=2")  # small and fast
    if args.pooling:
        overrides.append(f"model.pooling_type={args.pooling}")
    if args.scale:
        overrides.append(f"retriever.scale={args.scale}")
    overrides += [
        "retriever.batch_size=16",
        "retriever.max_passage_len=128",
        "retriever.epochs=2",
        f"retriever.max_steps={args.steps}",
        f"retriever.max_train_pairs={args.steps * 16}",
        "retriever.max_val_pairs=64",
        "retriever.log_every=5",
        "retriever.save_every_epoch=false",
        f"retriever.checkpoint_dir={(smoke_dir / 'checkpoints').as_posix()}",
    ]
    with initialize_config_dir(config_dir=str(ROOT_DIR / "config"), version_base=None):
        config_name = "dpr_pretrained_experiment" if pretrained else "dpr_experiment"
        cfg = compose(config_name=config_name, overrides=overrides)

    # ---- training
    result = run_training(cfg)
    check_sampler(result["train_pairs"])
    history = result["history"]
    assert history and all(record["train_loss"] > 0 for record in history), history
    print(f"[ok] training: train loss per epoch {[round(r['train_loss'], 4) for r in history]}, "
          f"val loss {[round(r.get('val_loss', float('nan')), 4) for r in history]}")

    checkpoint = os.path.join(result["checkpoint_dir"], "best.pt")
    assert os.path.exists(checkpoint), checkpoint

    # ---- reload
    trained = result["model"]
    reloaded = DPR(checkpoint_path=checkpoint, device="cpu")
    texts = ["what is a stock split?", "how do index funds work?"]
    best_epoch = torch.load(checkpoint, map_location="cpu")["epoch"]
    if best_epoch == history[-1]["epoch"]:
        assert torch.allclose(trained.EncodeQueries(texts), reloaded.EncodeQueries(texts), atol=1e-5)
        print("[ok] checkpoint reload gives identical query encodings")
    else:
        print(f"[ok] checkpoint reloads (best epoch {best_epoch} != last epoch, encodings not compared)")

    # ---- retrieval through the ranking pipeline, on a small passage subset
    corpus = result["corpus"]
    split = EVALUATION_SPLITS[args.dataset]
    rng = random.Random(0)
    queries = rng.sample(get_queries(corpus, split), args.n_queries)
    doc_ids = {doc_id for query in queries for doc_id in query.relevant_document_ids}
    others = [doc_id for doc_id in corpus.passages if doc_id not in doc_ids]
    doc_ids |= set(rng.sample(others, max(0, args.n_passages - len(doc_ids))))
    passages = {doc_id: text for doc_id, text in corpus.passages.items() if doc_id in doc_ids}
    documents = Dataset.from_dict({
        "text": [[text] for text in passages.values()],
        "document_id": [[doc_id] for doc_id in passages],
    })

    # First build encodes the passages into a VectorIndex and caches it, the second build loads the cache
    index_path = smoke_dir / "passage_index.pt"
    for stale in (index_path, Path(str(index_path) + ".meta.json")):
        if stale.exists():
            stale.unlink()
    dpr = DPR(documents=documents, checkpoint_path=checkpoint, device="cpu", passage_index_path=str(index_path))
    assert index_path.exists(), "passage index cache was not written"
    sample = [query.text for query in queries[:3]]
    scores = dpr.CalculateScores(sample)
    assert scores.shape == (3, len(passages)), scores.shape
    print(f"[ok] CalculateScores shape {scores.shape} (passages stored in VectorIndex)")

    cached = DPR(documents=documents, checkpoint_path=checkpoint, device="cpu", passage_index_path=str(index_path))
    assert torch.allclose(torch.from_numpy(cached.CalculateScores(sample)), torch.from_numpy(scores), atol=1e-5)
    top_ids = cached.Search(sample, k=5)
    doc_ids = [document.GetId() for document in cached.index.GetDocuments()]
    assert [ids[0] for ids in top_ids] == [doc_ids[j] for j in scores.argmax(axis=1)], "Search disagrees with scores"
    print("[ok] VectorIndex cache reloads identical scores, and VectorIndex.search matches CalculateScores")

    k = 10
    metadata = {"dataset": args.dataset, "split": split, "method": "DPR", "parameters": {"model": args.model, "pooling": cfg.model.pooling_type},
                "query_count": len(queries), "document_count": len(passages), "k": k}
    run_path = smoke_dir / f"dpr_smoke_top{k}.jsonl"
    save_run(run_path, metadata, iter_ranking(dpr, queries, k=k, batch_size=8))
    check_run(run_path, queries, passages)
    print(f"[ok] ranking pipeline: {run_path}")
    print("\nSmoke test passed (retrieval numbers are meaningless after a few CPU steps).")


if __name__ == "__main__":
    main()
