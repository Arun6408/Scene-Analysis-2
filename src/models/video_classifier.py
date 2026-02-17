from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import timm
import torch
import torch.nn as nn

from .temporal import AttentionPooling


@dataclass(frozen=True)
class BackboneSpec:
    name: str
    pretrained: bool


class VideoClassifier(nn.Module):
    def __init__(
        self,
        backbone: BackboneSpec,
        num_classes: int,
        hidden_dim: int = 512,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone.name
        self.backbone = timm.create_model(
            backbone.name,
            pretrained=backbone.pretrained,
            num_classes=0,
            global_pool="",
        )

        feat_dim = self._infer_feat_dim()
        self.temporal = AttentionPooling(features=feat_dim, hidden=min(256, feat_dim), dropout=dropout * 0.5)
        self.head = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Dropout(dropout),
            nn.Linear(feat_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    @torch.no_grad()
    def _infer_feat_dim(self) -> int:
        # timm backbones often return (B,F) for num_classes=0, global_pool=""
        x = torch.zeros(1, 3, 224, 224)
        y = self.backbone(x)
        if y.ndim == 4:
            # (B,C,H,W) -> global average
            y = y.mean(dim=(2, 3))
        if y.ndim != 2:
            raise RuntimeError(f"Unexpected backbone output shape: {tuple(y.shape)}")
        return int(y.shape[1])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, T, C, H, W)
        """
        b, t, c, h, w = x.shape
        x2 = x.view(b * t, c, h, w)
        f = self.backbone(x2)
        if f.ndim == 4:
            f = f.mean(dim=(2, 3))
        f = f.view(b, t, -1)  # (B,T,F)
        pooled = self.temporal(f)  # (B,F)
        return self.head(pooled)


def set_backbone_trainable(model: VideoClassifier, trainable: bool) -> None:
    for p in model.backbone.parameters():
        p.requires_grad = trainable


def unfreeze_last_n_blocks(model: VideoClassifier, n: int) -> None:
    """
    Best-effort unfreezing of the last N "blocks" of timm models.
    Falls back to unfreezing the last N child modules if block semantics are unknown.
    """
    # freeze everything
    set_backbone_trainable(model, False)

    if hasattr(model.backbone, "blocks"):
        blocks = getattr(model.backbone, "blocks")
        try:
            total = len(blocks)
            for i in range(max(0, total - n), total):
                for p in blocks[i].parameters():
                    p.requires_grad = True
            return
        except Exception:
            pass

    # generic fallback: last N children
    children = list(model.backbone.children())
    for m in children[-n:]:
        for p in m.parameters():
            p.requires_grad = True

