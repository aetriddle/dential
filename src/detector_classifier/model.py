from __future__ import annotations
import math, random
from typing import List, Dict
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torchvision.ops import box_convert, box_iou, roi_align
import pytorch_lightning as pl
import timm
from .losses import sigmoid_focal_loss, masked_bce_with_logits

# ---------------- Backbone ----------------
def build_backbone(name="convnextv2_tiny.fcmae_ft_in22k_in1k", feat_dim=768):
    try:
        m = timm.create_model(name, pretrained=True, features_only=True, out_indices=(1,2,3))
    except IndexError:
        # fallback to "give me everything"
        m = timm.create_model(name, pretrained=True, features_only=True, out_indices=(0,1,2,3))
    chs = m.feature_info.channels()
    neck = nn.Conv2d(chs[-1], feat_dim, 1)
    return m, neck, feat_dim


# ---------------- Denoising-DETR Head ----------------
class BoxDecoder(nn.Module):
    def __init__(self, d_model=256, nheads=8, num_queries=300, num_layers=6, num_classes=1):
        super().__init__()
        self.query_embed = nn.Embedding(num_queries, d_model)
        self.input_proj = nn.Conv2d(768, d_model, 1)
        enc_layer = nn.TransformerEncoderLayer(d_model, nheads, batch_first=True)
        dec_layer = nn.TransformerDecoderLayer(d_model, nheads, batch_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers)
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers)
        self.bbox_head = nn.Linear(d_model, 4)   # (cx,cy,w,h) normalized
        self.obj_head  = nn.Linear(d_model, 1)   # objectness

    def forward(self, feat):
        # feat: [B,C,H,W]
        B,C,H,W = feat.shape
        x = self.input_proj(feat)                # [B,d,H,W]
        # flatten to sequence
        mem = x.flatten(2).transpose(1,2)        # [B,HW,d]
        mem = self.encoder(mem)
        query = self.query_embed.weight.unsqueeze(0).repeat(B,1,1)  # [B,Q,d]
        hs = self.decoder(query, mem)            # [B,Q,d]
        boxes = self.bbox_head(hs).sigmoid()     # normalized
        obj   = self.obj_head(hs)                # logits
        return boxes, obj                        # boxes: [B,Q,4] (cx,cy,w,h)

# ---------------- Pathology Head ----------------
class PathologyHead(nn.Module):
    def __init__(self, in_dim=768, num_diseases=10):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim * 7 * 7, 512),  # <-- note the change
            nn.ReLU(inplace=True),
            nn.Linear(512, num_diseases),
        )
    def forward(self, roi_feats):
        x = roi_feats.flatten(1)  # [N, C*7*7]
        return self.mlp(x)


# ---------------- LightningModule ----------------
class DentexHierModel(pl.LightningModule):
    def __init__(self, num_diseases=10, lr=1e-4, denoise_sigma=0.05, roi_size=7):
        super().__init__()
        self.save_hyperparameters()
        self.backbone, self.neck, feat_dim = build_backbone()
        self.det_head = BoxDecoder(d_model=256, nheads=8, num_queries=300, num_layers=6, num_classes=1)
        self.path_head = PathologyHead(in_dim=feat_dim, num_diseases=num_diseases)

    # ---------- utilities ----------
    @staticmethod
    def _boxes_cxcywh_to_xyxy(b):
        cx, cy, w, h = b.unbind(-1)
        x1 = (cx - 0.5*w); y1=(cy - 0.5*h); x2=(cx + 0.5*w); y2=(cy + 0.5*h)
        return torch.stack([x1,y1,x2,y2], dim=-1)

    def _noisy_boxes(self, gt_xyxy, size_hw, num_queries, sigma):
        # Create noisy queries by sampling gt and adding Gaussian noise in normalized coords
        H, W = size_hw
        if gt_xyxy.numel()==0:
            return None
        g = gt_xyxy.clone()
        g[:,[0,2]] /= W; g[:,[1,3]] /= H
        # sample up to num_queries
        idx = torch.randint(0, g.shape[0], (min(g.shape[0], num_queries),), device=g.device)
        g = g[idx]
        noise = torch.randn_like(g) * sigma
        g = (g + noise).clamp(0,1)
        # back to cxcywh
        cx = 0.5*(g[:,0]+g[:,2]); cy=0.5*(g[:,1]+g[:,3])
        w  = (g[:,2]-g[:,0]).clamp(min=1e-3); h=(g[:,3]-g[:,1]).clamp(min=1e-3)
        return torch.stack([cx,cy,w,h], dim=-1)  # [M,4]

    def forward(self, images):
        feats = self.backbone(images)[-1]
        feats = self.neck(feats)
        pred_cxcywh, pred_obj = self.det_head(feats)
        return feats, pred_cxcywh, pred_obj

    def training_step(self, batch, batch_idx):
        imgs = batch["image"]                          # [B,3,H,W]
        feats, cxcywh, obj_logits = self(imgs)
        B, Q, _ = cxcywh.shape
        H, W = batch["size"][0][0].item(), batch["size"][0][1].item()  # assume same shape after pad

        # Build DETR-style Hungarian matching on *denoised* boxes
        losses_det = []
        losses_path = []

        for b in range(B):
            gt_boxes = batch["boxes"][b].to(self.device)   # [N,4] xyxy (after resize)
            gt_present_disease = batch["present"][b]["disease"].to(self.device)  # [N]
            gt_diseases = batch["diseases"][b].to(self.device)                  # [N,C]
            gt_mask = gt_present_disease  # 1 if disease labels exist

            # decode predicted boxes for this image
            pred_b = cxcywh[b]                              # [Q,4] normalized
            pred_xyxy = self._boxes_cxcywh_to_xyxy(pred_b)
            pred_xyxy[:,[0,2]] *= imgs.shape[-1]            # W
            pred_xyxy[:,[1,3]] *= imgs.shape[-2]            # H
            pred_obj_b = obj_logits[b].squeeze(-1)

            # Simple matching by IoU + objectness (Hungarian would be better; keep minimal here)
            if gt_boxes.numel() > 0:
                iou = box_iou(pred_xyxy, gt_boxes)[0]  # [Q,N]
                cost = -(iou + 0.25*pred_obj_b.sigmoid().unsqueeze(1))
                idx = cost.argmin(dim=0)               # pick best pred for each gt
                pos_pred_xyxy = pred_xyxy[idx]
                pos_obj = pred_obj_b[idx]

                # L1 + GIoU + focal for objectness
                l1 = F.l1_loss(pos_pred_xyxy, gt_boxes, reduction="mean")
                giou = torchvision.ops.generalized_box_iou(pos_pred_xyxy, gt_boxes)
                giou_loss = 1 - torch.diag(giou).mean()
                obj_t = torch.zeros_like(pred_obj_b); obj_t[idx] = 1.0
                fl = sigmoid_focal_loss(pred_obj_b, obj_t)

                det_loss = l1 + giou_loss + fl
            else:
                det_loss = sigmoid_focal_loss(pred_obj_b, torch.zeros_like(pred_obj_b))

            losses_det.append(det_loss)

            # ---- pathology head via ROIAlign on matched boxes ----
            if gt_boxes.numel() > 0 and gt_mask.sum() > 0:
                # collect positive proposals (matched)
                rois = pos_pred_xyxy
                # ROIAlign needs rois with batch indices
                rois_idx = torch.full((rois.shape[0],1), b, device=self.device)
                rois_in = torch.cat([rois_idx, rois], dim=1)  # [N,5]
                pooled = roi_align(feats, rois_in, output_size=(7,7), spatial_scale=feats.shape[-1]/imgs.shape[-1], aligned=True)
                logits = self.path_head(pooled)               # [N,C]
                # mask only those GT that have disease labels
                disease_mask = gt_mask.bool()
                logits = logits[disease_mask]
                tgt = gt_diseases[disease_mask]
                loss_d = masked_bce_with_logits(logits, tgt, torch.ones_like(tgt[:,0]))
            else:
                loss_d = torch.tensor(0., device=self.device)

            losses_path.append(loss_d)

        loss_det = torch.stack(losses_det).mean()
        loss_path = torch.stack(losses_path).mean()
        loss = loss_det + loss_path

        self.log_dict({"train/det": loss_det, "train/path": loss_path, "train/total": loss}, prog_bar=True)
        return loss

    def configure_optimizers(self):
        opt = torch.optim.AdamW(self.parameters(), lr=self.hparams.lr, weight_decay=0.05)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=50)
        return {"optimizer": opt, "lr_scheduler": sch}
