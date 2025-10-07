from __future__ import annotations
import torch
from typing import List, Dict

@torch.no_grad()
def head_metrics(logits: torch.Tensor, targets: torch.Tensor, ignore_index: int=-1):
    # logits [B,C], targets [B]
    mask = targets != ignore_index
    if mask.sum() == 0:
        return {"acc": 0.0}
    preds = logits.argmax(dim=1)
    correct = (preds[mask] == targets[mask]).float().mean().item()
    return {"acc": correct}

def macro_f1(logits: torch.Tensor, targets: torch.Tensor, num_classes: int, ignore_index: int=-1):
    mask = targets != ignore_index
    if mask.sum() == 0:
        return 0.0
    preds = logits.argmax(dim=1)
    f1s = []
    for c in range(num_classes):
        tpos = ((preds==c) & (targets==c) & mask).sum().item()
        fpos = ((preds==c) & (targets!=c) & mask).sum().item()
        fneg = ((preds!=c) & (targets==c) & mask).sum().item()
        prec = tpos / (tpos + fpos + 1e-9)
        rec  = tpos / (tpos + fneg + 1e-9)
        f1 = 2*prec*rec/(prec+rec+1e-9)
        f1s.append(f1)
    return sum(f1s)/len(f1s)
