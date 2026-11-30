import torch
import torch.nn as nn

class DPRLoss(nn.Module):
    def __init__(self, scale: float = 1.0):
        super().__init__()
        self.scale = max(0.00001, scale)
    
    def forward(self, queries: torch.tensor, documents: torch.tensor): # type: ignore
        """
        @param queries: batch_size x embedding_dim
        - row i = g(Q_i)
        @param documents: batch_size x embedding_dim
        - row i = f(D_i) which is query 1 positive passage

        Computes cross entropy between the query 

        Returns: A 1d torch tensor TODO: update comment return
        """
        scores = (queries.float() @ documents.float().T) * self.scale
        labels = torch.arange(scores.size(0), device = scores.device)
        return nn.functional.cross_entropy(scores, labels, reduction="none")