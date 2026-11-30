"""
Train the DPR dual encoder (query + passage encoders)

Usage (from 02456-retrieval-project-main/):
    python training_pipeline.py                                     # FiQA, config/dpr_experiment.yaml
    python training_pipeline.py dataset=squad
    python training_pipeline.py model.pooling_type=mean
    python training_pipeline.py device=cpu retriever.max_train_pairs=200 retriever.max_steps=20   # quick local test run

  Pretrained backbone (BERT by default, fine-tuning settings in config/dpr_pretrained_experiment.yaml):
    python training_pipeline.py --config-name dpr_pretrained_experiment
    python training_pipeline.py --config-name dpr_pretrained_experiment dataset=squad
    python training_pipeline.py --config-name dpr_pretrained_experiment model=modernbert

Checkpoints go to retriever.checkpoint_dir 
- default checkpoints/dpr/<dataset>/<model>_<pooling>/):
    best.pt (lowest validation loss), 
    last.pt, 
    epoch_<n>.pt 
    history.json.
"""
import os
import random

import hydra
import numpy as np
import torch
from omegaconf import OmegaConf

from src.data_utils.corpus import Corpus
from src.retrievers.dpr import DPR
from src.training.dataset import make_loader, make_train_val_pairs, subsample
from src.training.trainer import Trainer

# Absolute path relative to the launch directory (works with and without a running Hydra app).
def resolve_path(path: str) -> str:
    try:
        return hydra.utils.to_absolute_path(path)
    except ValueError:
        return os.path.abspath(path)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

# Full training run for a composed config. Returns the trained model, the training history, the train/val pairs and the checkpoint directory.
def run_training(cfg, corpus: Corpus = None) -> dict:
    rcfg = cfg.retriever
    seed = int(rcfg.seed)
    set_seed(seed)

    if corpus is None:
        corpus = Corpus(dataset_name=cfg.dataset.name, base_dir=resolve_path(f"{cfg.base_path}/retrieval_data"))

    train_pairs, val_pairs = make_train_val_pairs(corpus, cfg.dataset.name, float(rcfg.holdout_fraction), seed)
    train_pairs = subsample(train_pairs, rcfg.max_train_pairs, seed)
    val_pairs = subsample(val_pairs, rcfg.max_val_pairs, seed)
    print(f"{cfg.dataset.name}: {len(train_pairs)} train pairs, {len(val_pairs)} validation pairs")

    # Training mode: no `documents`, so nothing is pre-encoded. A checkpoint_path in the config is not used here,
    # training always starts from freshly initialised encoders.
    train_cfg = OmegaConf.merge(cfg, {"retriever": {"checkpoint_path": None}})
    model = DPR(train_cfg)

    n_params = sum(p.numel() for p in model.parameters())
    backbone = model.model_config.get("pretrained_name", "from-default encoder")
    print(f"DPR with two encoders ({backbone}), {n_params / 1e6:.1f}M parameters, "
          f"pooling={model.model_config.get('pooling_type')}, embedding dim {model.emb_dim}")

    batch_size = int(rcfg.batch_size)
    num_workers = int(rcfg.get("num_workers", 0))
    train_loader = make_loader(train_pairs, model.tokenizer, batch_size, model.max_query_len, model.max_passage_len, shuffle=True, seed=seed, drop_last=True, worker_count = num_workers)
    val_loader = None
    if val_pairs:
        val_loader = make_loader(val_pairs, model.tokenizer, batch_size, model.max_query_len, model.max_passage_len, shuffle=False, seed=seed, drop_last=False, worker_count = num_workers)

    checkpoint_dir = resolve_path(rcfg.checkpoint_dir)
    with open(os.path.join(_ensure_dir(checkpoint_dir), "config.yaml"), "w", encoding="utf-8") as stream:
        stream.write(OmegaConf.to_yaml(cfg, resolve=True))

    trainer = Trainer(model, rcfg, checkpoint_dir=checkpoint_dir)
    history = trainer.train(train_loader, val_loader)
    print(f"Done. Checkpoints in {checkpoint_dir}")

    return {"model": model, "history": history, "train_pairs": train_pairs, "val_pairs": val_pairs,
            "checkpoint_dir": checkpoint_dir, "corpus": corpus}


def _ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


@hydra.main(config_path="config", config_name="dpr_experiment", version_base=None)
def main(cfg):
    print(OmegaConf.to_yaml(cfg, resolve=True))
    run_training(cfg)


if __name__ == "__main__":
    main()