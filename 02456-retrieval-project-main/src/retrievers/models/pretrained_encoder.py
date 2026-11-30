"""
Pretrained Transformer backbone (BERT, ModernBERT, ...) for DPR, as an alternative to the TextEncoder.

It has the same interface as TextEncoder, so DPR, the trainer and the ranking pipeline do not need to know which backbone is used:
    forward(input_ids, attention_mask) -> batch_size x emb_dim pooled representations

The backbone is a Hugging Face model loaded with AutoModel (no task head); the whole model is fine-tuned with the DPR loss. Pooling is done here, not in encoder.py, so the from-default encoder is left untouched.
"""
import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel


def pool(hidden_states: torch.Tensor, attention_mask: torch.Tensor, pooling_type: str) -> torch.Tensor:
    """
    @param hidden_states: batch_size x seq_len x emb_dim
    @param attention_mask: batch_size x seq_len, 1 for real tokens and 0 for padding
    """
    if pooling_type == "cls":
        return hidden_states[:, 0, :]
    mask = attention_mask.unsqueeze(-1)
    if pooling_type == "mean":
        weights = mask.to(hidden_states.dtype)
        return (hidden_states * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1e-9)
    if pooling_type == "max":
        return hidden_states.masked_fill(mask == 0, float("-inf")).max(dim=1).values
    raise ValueError(f"Unknown pooling_type '{pooling_type}', expected 'cls', 'mean' or 'max'")


class PretrainedEncoder(nn.Module):
    def __init__(self, pretrained_name: str, pooling_type: str = "cls", load_weights: bool = True):
        """
        @param pretrained_name: Hugging Face model id, e.g. "bert-base-uncased" or "answerdotai/ModernBERT-base"
        @param pooling_type: cls | mean | max
        @param load_weights: False builds the architecture only (used when a fine-tuned DPR checkpoint is loaded right after, so the pretrained weights do not have to be downloaded)
        """
        super().__init__()
        self.pretrained_name = pretrained_name
        self.pooling_type = pooling_type
        if load_weights:
            self.model = AutoModel.from_pretrained(pretrained_name)
        else:
            self.model = AutoModel.from_config(AutoConfig.from_pretrained(pretrained_name))
        self.embedding_dimension = self.model.config.hidden_size

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        return pool(outputs.last_hidden_state, attention_mask, self.pooling_type)
