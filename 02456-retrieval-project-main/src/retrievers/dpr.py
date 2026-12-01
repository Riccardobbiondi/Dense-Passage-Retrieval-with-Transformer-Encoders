import json
import os
import warnings

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from transformers import AutoTokenizer

from src.evaluation.vector_index import VectorIndex
from src.retrievers.base_retriever import Retriever
from src.retrievers.models.pretrained_encoder import PretrainedEncoder
from src.retrievers.models.text_encoder import TextEncoder

"""
src Dense Passage Retrieval (Karpukhin et al. 2020) dual encoder.

    default    -> TextEncoder: the TransformerEncoder (config/model/encoder.yaml)
    pretrained -> PretrainedEncoder: a fine-tuned Hugging Face model such as BERT (config/model/bert.yaml)

Encoders:
    g_phi  -> query_encoder    (queries)
    f_theta -> passage_encoder (passages / documents)

Two modes:
  - Training mode:
  - Retrieval mode 
"""

# Keys of cfg.model that define the encoder architecture (passed to TextEncoder)
DEFAULT_KEYS = ("n_layers", "n_heads", "emb_dim", "hidden_dim", "feed_forward_dim", "pooling_type", "dropout")
# Keys of cfg.model that define a pretrained backbone
PRETRAINED_KEYS = ("pretrained_name", "pooling_type")

DEFAULTS = {
    "tokenizer_name": "bert-base-uncased",
    "max_query_len": 64,
    "max_passage_len": 256,
    "encode_batch_size": 256,
}

def _to_dict(cfg_section) -> dict:
    if cfg_section is None:
        return {}
    if isinstance(cfg_section, DictConfig):
        return OmegaConf.to_container(cfg_section, resolve=True)
    return dict(cfg_section)

def resolve_device(device: str) -> torch.device:
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        warnings.warn(f"Device '{device}' requested but CUDA is not available, falling back to CPU.")
        device = "cpu"
    return torch.device(device)


"""
    @param cfg: Hydra config with `model` (encoder architecture), `retriever` (dpr.yaml) and `device` sections. May be None when loading from a checkpoint.
    @param documents: corpus.all_documents. If given (or index_path is given), retrieval mode is used and all passages are encoded at construction time.
    @param index_path: optional pickled document index (see Retriever).
    @param checkpoint_path: checkpoint saved by DPR.save / the Trainer. Overrides cfg.retriever.checkpoint_path.
    @param device: overrides cfg.device.
    @param passage_index_path: optional file to cache the encoded passages (a saved VectorIndex). Overrides cfg.retriever.passage_index_path. Only used together with a checkpoint.
"""
class DPR(Retriever):
    def __init__(self, cfg: DictConfig = None, documents: list[dict] = None, index_path: str = None, checkpoint_path: str = None, device: str = None, passage_index_path: str = None) -> None:
        model_cfg = _to_dict(cfg.model) if cfg is not None else {}
        retriever_cfg = _to_dict(cfg.retriever) if cfg is not None else {}

        if checkpoint_path is None:
            checkpoint_path = retriever_cfg.get("checkpoint_path")
        checkpoint = torch.load(checkpoint_path, map_location="cpu") if checkpoint_path else None
        self.checkpoint_path = os.path.abspath(checkpoint_path) if checkpoint_path else None

        if passage_index_path is None:
            passage_index_path = retriever_cfg.get("passage_index_path")
        self.passage_index_path = passage_index_path

        if checkpoint is not None:
            # The checkpoint defines the architecture and tokenisation the weights were trained with
            model_cfg = checkpoint["model_config"]
            for key in ("tokenizer_name", "max_query_len", "max_passage_len"):
                retriever_cfg[key] = checkpoint[key]
        elif not model_cfg:
            raise ValueError("DPR needs either a config with a `model` section or a checkpoint_path.")

        self.backbone = model_cfg.get("backbone", "default")
        if self.backbone not in ("default", "pretrained"):
            raise ValueError(f"Unknown model.backbone '{self.backbone}', expected 'default' or 'pretrained'")
        keys = DEFAULT_KEYS if self.backbone == "default" else PRETRAINED_KEYS
        self.model_config = {key: model_cfg[key] for key in keys if key in model_cfg}
        self.model_config["backbone"] = self.backbone
        if "name" in model_cfg:
            self.model_config["name"] = model_cfg["name"]

        if self.backbone == "pretrained":
            # The pretrained model must be used with its own tokenizer
            self.tokenizer_name = self.model_config["pretrained_name"]
        else:
            self.tokenizer_name = retriever_cfg.get("tokenizer_name", DEFAULTS["tokenizer_name"])
        self.max_query_len = int(retriever_cfg.get("max_query_len", DEFAULTS["max_query_len"]))
        self.max_passage_len = int(retriever_cfg.get("max_passage_len", DEFAULTS["max_passage_len"]))
        self.encode_batch_size = int(retriever_cfg.get("encode_batch_size", DEFAULTS["encode_batch_size"]))

        if device is None and cfg is not None:
            device = cfg.get("device", None)
        self.device = resolve_device(device)
        # Mixed precision for encoding in CUDA
        self.use_amp = bool(retriever_cfg.get("use_amp", False)) and self.device.type == "cuda"

        self.tokenizer = AutoTokenizer.from_pretrained(self.tokenizer_name)
        # Checkpoint fine-tuned weights loaded below to not re download pre-trained weights
        load_pretrained_weights = checkpoint is None
        self.query_encoder = self.__build_encoder(load_pretrained_weights).to(self.device)
        self.passage_encoder = self.__build_encoder(load_pretrained_weights).to(self.device)
        # Both encoder classes expose `embedding_dimension`; DPR keeps `emb_dim` (used by the trainer and VectorIndex code)
        self.emb_dim = self.query_encoder.embedding_dimension

        if checkpoint is not None:
            self.query_encoder.load_state_dict(checkpoint["query_encoder"])
            self.passage_encoder.load_state_dict(checkpoint["passage_encoder"])

        # Retrieval mode: build the document index and the vector index of encoded passages
        self.vector_index = None
        if documents is not None or index_path is not None:
            super().__init__(documents, index_path)
            self.BuildVectorIndex()
        else:
            self.index = None

    def __build_encoder(self, load_pretrained_weights: bool = True):
        if self.backbone == "pretrained":
            return PretrainedEncoder(
                pretrained_name=self.model_config["pretrained_name"],
                pooling_type=self.model_config.get("pooling_type", "cls"),
                load_weights=load_pretrained_weights,
            )
        # Config keys (config/model/encoder.yaml) -> TextEncoder argument names
        config = self.model_config
        return TextEncoder(
            vocabulary_size=len(self.tokenizer),
            n_layers=config["n_layers"],
            n_heads=config["n_heads"],
            padding_token_id=self.tokenizer.pad_token_id,
            embedding_dimension=config["emb_dim"],
            hidden_dimension=config["hidden_dim"],
            feed_forward_dimension=config["feed_forward_dim"],
            pooling_type=config.get("pooling_type", "cls"),
            dropout=config.get("dropout", 0.1),
            max_length=max(self.max_query_len, self.max_passage_len),
        )

    # Helpers methods used by training and retrieval ------------------------------------
    def parameters(self):
        """All trainable parameters of both encoders (for the optimizer)."""
        return list(self.query_encoder.parameters()) + list(self.passage_encoder.parameters())

    def train(self):
        self.query_encoder.train()
        self.passage_encoder.train()

    def eval(self):
        self.query_encoder.eval()
        self.passage_encoder.eval()

    def tokenize(self, texts: list[str], max_len: int) -> dict:
        return self.tokenizer(
            list(texts), padding=True, truncation=True, max_length=max_len, return_tensors="pt"
        )

    @torch.no_grad()
    def __encode(self, encoder, texts: list[str], max_len: int, batch_size: int = None) -> torch.Tensor:
        batch_size = batch_size or self.encode_batch_size
        was_training = encoder.training
        encoder.eval()
        outputs = []
        for start in range(0, len(texts), batch_size):
            batch = self.tokenize(texts[start:start + batch_size], max_len)
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=self.use_amp):
                # FIX (GPU out-of-memory when encoding a corpus with a CLS-pooled encoder, e.g. BERT):
                # CLS pooling returns hidden_states[:, 0, :], a *view* of the full [batch, seq_len, hidden] tensor,
                # and .float() on a float32 tensor returns the same tensor (no copy). Every stored batch therefore kept
                # its whole last_hidden_state alive (~50 MB/batch instead of ~0.2 MB), so memory grew until OOM
                # (~57k FiQA passages -> tens of GB). .clone() keeps only the pooled vectors. Results are unchanged.
                # Old line:
                # outputs.append(encoder(input_ids, attention_mask).float())
                outputs.append(encoder(input_ids, attention_mask).float().clone())
        encoder.train(was_training)
        if not outputs:
            return torch.empty(0, self.emb_dim, device=self.device)
        return torch.cat(outputs, dim=0)

    # Returns len(queries) x emb_dim query vectors g(Q) (on self.device).
    def EncodeQueries(self, queries: list[str], batch_size: int = None) -> torch.Tensor:
        return self.__encode(self.query_encoder, queries, self.max_query_len, batch_size)

    # Returns len(passages) x emb_dim passage vectors f(D) (on self.device).
    def EncodePassages(self, passages: list[str], batch_size: int = None) -> torch.Tensor:
        return self.__encode(self.passage_encoder, passages, self.max_passage_len, batch_size)

    # Retriever interface for retrieval --------------------------------------------------
    def BuildVectorIndex(self) -> None:
        """
        Encode all indexed passages once (in index.GetDocuments() order) into a VectorIndex, or load them from
        passage_index_path when a cache for the same checkpoint and the same documents exists.
        """
        if self.index is None:
            raise RuntimeError("No document index. Construct DPR with `documents` to use it for retrieval.")
        documents = self.index.GetDocuments()
        doc_ids = [document.GetId() for document in documents]

        cached = self.__load_cached_vector_index(doc_ids)
        if cached is not None:
            self.vector_index = cached
            return

        embeddings = self.EncodePassages([document.GetText() for document in documents])
        self.vector_index = VectorIndex(embeddings, doc_ids, device = self.device)
        self.__save_vector_index_cache()

    # n_documents x emb_dim passage vectors f(D), in index.GetDocuments() order (stored in the VectorIndex).
    @property
    def passage_matrix(self) -> torch.Tensor:
        return None if self.vector_index is None else self.vector_index.embeddings

    def __cache_metadata(self) -> dict:
        checkpoint_mtime = os.path.getmtime(self.checkpoint_path) if self.checkpoint_path else None
        return {
            "checkpoint_path": self.checkpoint_path,
            "checkpoint_mtime": checkpoint_mtime,
            "max_passage_len": self.max_passage_len,
            "emb_dim": self.emb_dim,
        }

    # Return the cached VectorIndex if it was built with this checkpoint and these documents, else None.
    def __load_cached_vector_index(self, doc_ids: list[str]):
        path = self.passage_index_path
        if not path or not self.checkpoint_path or not os.path.exists(path):
            return None
        meta_path = path + ".meta.json"
        try:
            with open(meta_path, encoding="utf-8") as stream:
                metadata = json.load(stream)
        except (OSError, ValueError):
            warnings.warn(f"No readable metadata next to {path}; re-encoding the passages.")
            return None
        if metadata != self.__cache_metadata():
            warnings.warn(f"{path} was built with a different checkpoint or settings; re-encoding the passages.")
            return None
        vector_index = VectorIndex.load(path, device = self.device)
        if vector_index.doc_ids != doc_ids:
            warnings.warn(f"{path} was built for different documents; re-encoding the passages.")
            return None
        print(f"Loaded {len(vector_index)} encoded passages from {path}")
        return vector_index

    def __save_vector_index_cache(self) -> None:
        path = self.passage_index_path # Only cache vectors from a saved checkpoint, otherwise the cache could not be matched to its weights
        if not path or not self.checkpoint_path:
            return
        directory = os.path.dirname(os.path.abspath(path))
        os.makedirs(directory, exist_ok=True)
        self.vector_index.save(path)
        with open(path + ".meta.json", "w", encoding="utf-8") as stream:
            json.dump(self.__cache_metadata(), stream, indent=2)
        print(f"Saved {len(self.vector_index)} encoded passages to {path}")

    def CalculateScores(self, queries: list[str]) -> np.ndarray:
        if self.vector_index is None:
            self.BuildVectorIndex()
        query_vectors = self.EncodeQueries(list(queries)).to(self.vector_index.device)

        # Scores for *all* documents
        scores = query_vectors @ self.vector_index.embeddings.T
        return scores.float().cpu().numpy()

    # Top-k document ids per query (best first), using VectorIndex.search.
    def Search(self, queries: list[str], k: int = 10) -> list[list[str]]:
        if self.vector_index is None:
            self.BuildVectorIndex()
        return self.vector_index.search(self.EncodeQueries(list(queries)), k=k)

    # Checkpoints -----------------------------------------------------------------
    def state(self) -> dict:
        return {
            "query_encoder": self.query_encoder.state_dict(),
            "passage_encoder": self.passage_encoder.state_dict(),
            "model_config": dict(self.model_config),
            "tokenizer_name": self.tokenizer_name,
            "max_query_len": self.max_query_len,
            "max_passage_len": self.max_passage_len,
        }

    # Save both encoders plus everything needed to rebuild them. `extra` adds e.g. epoch / optimizer state.
    def save(self, path: str, extra: dict = None) -> None:
        checkpoint = self.state()
        if extra: checkpoint.update(extra)
        torch.save(checkpoint, path)