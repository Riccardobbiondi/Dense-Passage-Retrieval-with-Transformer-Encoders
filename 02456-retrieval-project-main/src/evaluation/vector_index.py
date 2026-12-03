"""
Exact inner-product index over the passage embeddings, used by DPR for top-k search and for caching the
encoded corpus on disk.
"""

import torch


class VectorIndex:
    def __init__(self, embeddings, doc_ids, device="cpu"):
        """embeddings: tensor [N, d], row i is the embedding of doc_ids[i]"""
        if embeddings.shape[0] != len(doc_ids):
            raise ValueError(f"{embeddings.shape[0]} embeddings but {len(doc_ids)} doc_ids")
        self.device = device
        self.embeddings = embeddings.detach().float().to(device)
        self.doc_ids = list(doc_ids)

    def __len__(self):
        return len(self.doc_ids)

    @torch.no_grad()
    def search(self, query_emb, k=10, query_batch_size=256):
        """query_emb: [Q, d] or [d]. Returns Q lists with the top-k doc_ids, best first."""
        if query_emb.dim() == 1:
            query_emb = query_emb.unsqueeze(0)
        k = min(k, len(self))
        ranked = []
        for i in range(0, query_emb.shape[0], query_batch_size):
            q = query_emb[i : i + query_batch_size].float().to(self.device)
            top_idx = (q @ self.embeddings.T).topk(k, dim=1).indices
            ranked.extend([self.doc_ids[j] for j in row] for row in top_idx.tolist())
        return ranked

    def save(self, path):
        torch.save({"embeddings": self.embeddings.cpu(), "doc_ids": self.doc_ids}, path)

    @classmethod
    def load(cls, path, device="cpu"):
        data = torch.load(path, map_location="cpu")
        return cls(data["embeddings"], data["doc_ids"], device=device)
