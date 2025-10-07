import torch
import torch.nn.functional as F

def sigmoid_focal_loss(inputs, targets, alpha: float=0.25, gamma: float=2.0, reduction="mean"):
    p = torch.sigmoid(inputs)
    ce = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
    p_t = targets * p + (1 - targets) * (1 - p)
    loss = ce * ((1 - p_t) ** gamma)
    if alpha >= 0:
        alpha_t = targets * alpha + (1 - targets) * (1 - alpha)
        loss = alpha_t * loss
    return loss.mean() if reduction == "mean" else loss.sum()

def masked_bce_with_logits(logits, targets, mask):
    # mask shape: [N] (1=present), expand to [N,C]
    if logits.numel() == 0: return logits.sum()*0
    m = mask.view(-1,1).expand_as(logits)
    loss = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    loss = loss * m
    denom = m.sum().clamp(min=1.0)
    return loss.sum() / denom
