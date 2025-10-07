import argparse
from pathlib import Path
import numpy as np
import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import models
from .dataset_csv import ToothCSVDataset
from .fdi_map import FDI_TO_IDX

def build_model(arch: str, num_classes: int = 32):
    arch = arch.lower()
    if arch == "efficientnet_b0":
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
        return m
    elif arch == "resnet50":
        m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
        return m
    else:
        raise ValueError(f"Unsupported arch: {arch}")

@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    correct = n = 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)
        pred = logits.argmax(1)
        correct += (pred == yb).sum().item()
        n += yb.numel()
    return correct / max(1, n)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yolo_root", required=True, help="yolo_data/quadrant_enumeration")
    ap.add_argument("--out_dir", default="yolo_data/cls32_ckpt")
    ap.add_argument("--arch", default="efficientnet_b0", choices=["efficientnet_b0","resnet50"])
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--pad", type=float, default=1.4)
    ap.add_argument("--max_side_px", type=int, default=320)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--num_workers", type=int, default=4)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    # Datasets
    ds_tr = ToothCSVDataset(args.yolo_root, "train", pad=args.pad, max_side_px=args.max_side_px, out_size=args.size, augment=True)
    ds_va = ToothCSVDataset(args.yolo_root, "val",   pad=args.pad, max_side_px=args.max_side_px, out_size=args.size, augment=False)

    # Weighted sampler (class balance)
    labels = []
    for _, y in ds_tr:
        labels.append(int(y))
    labels = torch.tensor(labels, dtype=torch.long)
    counts = torch.bincount(labels, minlength=32).float()
    class_weights = 1.0 / (counts + 1e-6)
    sample_weights = class_weights[labels]
    sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights), replacement=True)

    train_loader = DataLoader(ds_tr, batch_size=args.bs, sampler=sampler, num_workers=args.num_workers, pin_memory=True)
    val_loader   = DataLoader(ds_va, batch_size=args.bs, shuffle=False,     num_workers=args.num_workers, pin_memory=True)

    # Model / Optim
    model = build_model(args.arch).to(device)
    opt = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)
    scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())

    best = 0.0
    for ep in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                logits = model(xb)
                loss = crit(logits, yb)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
            running += loss.item() * yb.size(0)

        val_acc = evaluate(model, val_loader, device)
        tr_loss = running / max(1, len(ds_tr))
        print(f"[ep {ep:02d}] train_loss={tr_loss:.4f}  val_acc={val_acc:.4f}")

        if val_acc > best:
            best = val_acc
            torch.save(model.state_dict(), str(out_dir / "cls32_best.pt"))
            print("  ↳ saved:", out_dir / "cls32_best.pt")

    print(f"Done. Best val_acc={best:.4f}")

if __name__ == "__main__":
    main()
