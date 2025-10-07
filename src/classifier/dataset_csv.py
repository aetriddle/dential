import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from torch.utils.data import Dataset
from PIL import Image
from torchvision import transforms
from .fdi_map import FDI_TO_IDX

def _clamp_box(x, y, w, h, W, H):
    x = max(0.0, min(x, W - 1.0))
    y = max(0.0, min(y, H - 1.0))
    w = max(1.0, min(w, W - x))
    h = max(1.0, min(h, H - y))
    return x, y, w, h

def _pad_square_crop(img_gray, box, pad=1.4, max_side_px=320, out_size=224):
    # Square-ish padded crop with a hard clamp so it never becomes half an arch.
    H, W = img_gray.shape[:2]
    x, y, w, h = box
    cx, cy = x + w / 2.0, y + h / 2.0
    s = max(w, h) * pad
    s = min(s, float(max_side_px))
    x0 = int(max(0, np.floor(cx - s / 2.0)))
    y0 = int(max(0, np.floor(cy - s / 2.0)))
    x1 = int(min(W, np.ceil(cx + s / 2.0)))
    y1 = int(min(H, np.ceil(cy + s / 2.0)))
    if x1 <= x0 or y1 <= y0:
        crop = np.zeros((out_size, out_size), np.uint8)
    else:
        crop = img_gray[y0:y1, x0:x1]
        crop = cv2.resize(crop, (out_size, out_size), interpolation=cv2.INTER_AREA)
    # grayscale → RGB (duplicate channels) for ImageNet backbones
    crop = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
    return crop

class ToothCSVDataset(Dataset):
    """
    Reads crops on-the-fly from:
      yolo_root/images/{split}/*.png|jpg and yolo_root/ground_truth_fdi.csv
    CSV schema you showed:
      subset,split,image,W,H,bbox_id,x,y,w,h,FDI
    """
    def __init__(
        self,
        yolo_root: str | Path,
        split: str,             # 'train' or 'val'
        pad: float = 1.4,
        max_side_px: int = 320,
        out_size: int = 224,
        augment: bool = True,
    ):
        self.yolo_root = Path(yolo_root)
        self.split = split
        self.pad = pad
        self.max_side_px = max_side_px
        self.out_size = out_size

        csv_path = self.yolo_root / "ground_truth_fdi.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"Missing CSV: {csv_path}")
        df = pd.read_csv(csv_path)

        # filter to split and rows that have valid FDI
        df = df[df["split"].str.lower() == split.lower()].copy()
        df = df[df["FDI"].notna()]
        df["FDI"] = df["FDI"].astype(int)

        # keep only FDIs we know (11..48)
        df = df[df["FDI"].isin(FDI_TO_IDX.keys())]

        # materialize img paths
        img_root = self.yolo_root / "images" / split
        df["img_path"] = df["image"].apply(lambda n: str(img_root / n))

        # drop rows whose image file doesn't exist
        mask_exists = df["img_path"].apply(lambda p: Path(p).exists())
        self.df = df[mask_exists].reset_index(drop=True)

        # transforms
        self.tfm_train = transforms.Compose([
            transforms.ToPILImage(),
            transforms.RandomRotation(7),
            transforms.ColorJitter(brightness=0.08, contrast=0.08),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.25, 0.25, 0.25]),
        ])
        self.tfm_val = transforms.Compose([
            transforms.ToPILImage(),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.25, 0.25, 0.25]),
        ])
        self.augment = augment and (split.lower() == "train")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        img = cv2.imread(r["img_path"], cv2.IMREAD_GRAYSCALE)
        if img is None:
            # return a zero image if something odd happens; training will just skip learning on it
            crop = np.zeros((self.out_size, self.out_size, 3), np.uint8)
        else:
            H_img, W_img = img.shape[:2]
            # CSV boxes are in pixels for W,H columns; if mismatch, scale
            W_csv = float(r.get("W", W_img))
            H_csv = float(r.get("H", H_img))
            sx = W_img / max(1e-6, W_csv)
            sy = H_img / max(1e-6, H_csv)
            x = float(r["x"]) * sx
            y = float(r["y"]) * sy
            w = float(r["w"]) * sx
            h = float(r["h"]) * sy
            x, y, w, h = _clamp_box(x, y, w, h, W_img, H_img)
            crop = _pad_square_crop(img, (x, y, w, h), pad=self.pad, max_side_px=self.max_side_px, out_size=self.out_size)

        x = self.tfm_train(crop) if self.augment else self.tfm_val(crop)
        y = FDI_TO_IDX[int(r["FDI"])]
        return x, y
