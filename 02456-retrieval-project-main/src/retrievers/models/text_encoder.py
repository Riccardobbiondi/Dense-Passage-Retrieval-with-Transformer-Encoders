import torch
import math
import torch.nn as nn
import src.retrievers.models.encoder

# integrate with encoder.py TODO: write more detail comment
class TextEncoder(nn.Module):
    def __init__(self, vocabulary_size: int, n_layers: int, n_heads: int, padding_token_id: int, embedding_dimension: int, hidden_dimension: int, feed_forward_dimension: int, pooling_type: str = "cls", dropout: float = 0.1, max_length: int = 512):
        super().__init__()
        self.pooling_type = pooling_type
        self.embedding_dimension = embedding_dimension

        self.positional_encoding = src.retrievers.models.encoder.PositionalEncoding(embedding_dimension, dropout, max_len = max_length)
        self.token_embedding = nn.Embedding(vocabulary_size, embedding_dimension, padding_idx = padding_token_id)
        self.encoder = src.retrievers.models.encoder.TransformerEncoder(n_layers, n_heads, embedding_dimension, hidden_dimension, feed_forward_dimension, pooling_type, dropout)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
            # Scale embeddings by sqrt(d_model) before adding positions
            #  Vaswani et al. 2017 (section 3.4)
            token_embeddings = self.token_embedding(input_ids) * math.sqrt(self.embedding_dimension)
            return self.encoder.pool(self.encoder(self.positional_encoding(token_embeddings), attention_mask), attention_mask) # type: ignore

    def attention_maps(self) -> list:
        return [layer.multiHead.attn for layer in self.encoder.layers] # type: ignore