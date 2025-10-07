from __future__ import annotations
from typing import List, Tuple
import torch
import torch.nn as nn
import timm

class MultiHeadNet(nn.Module):
    def __init__(self, backbone_name: str, num_classes: List[int], head_dropout: float=0.2):
        super().__init__()
        self.backbone = timm.create_model(backbone_name, pretrained=True, num_classes=0, global_pool="avg")
        feat_dim = self.backbone.num_features
        self.dropout = nn.Dropout(head_dropout)
        self.heads = nn.ModuleList([nn.Linear(feat_dim, nc) for nc in num_classes])

    def forward(self, x) -> List[torch.Tensor]:
        f = self.backbone(x)
        f = self.dropout(f)
        return [head(f) for head in self.heads]
