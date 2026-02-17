from __future__ import annotations

import torch
import torch.nn as nn


class AttentionPooling(nn.Module):
    """
    Input: (B, T, F)
    Output: (B, F)
    """

    def __init__(self, features: int, hidden: int = 256, dropout: float = 0.0) -> None:
        super().__init__()
        self.score = nn.Sequential(
            nn.LayerNorm(features),
            nn.Linear(features, hidden),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B,T,F)
        attn_logits = self.score(x).squeeze(-1)  # (B,T)
        w = torch.softmax(attn_logits, dim=1).unsqueeze(-1)  # (B,T,1)
        return (x * w).sum(dim=1)  # (B,F)

