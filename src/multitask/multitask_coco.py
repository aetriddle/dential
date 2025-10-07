# src/multitask/multitask_coco.py
from __future__ import annotations
import json
import os
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

import albumentations as A


# --------------------------- utils ---------------------------

def load_json(path: str | Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _clip(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def expand_bbox(x: float, y: float, w: float, h: float, margin: float, W: int, H: int) -> Tuple[int, int, int, int]:
    """
    Expand a bbox by a relative margin (e.g., 0.2 = 20%) and clip to image.
    Returns integer xywh.
    """
    cx, cy = x + w / 2.0, y + h / 2.0
    nw, nh = w * (1.0 + margin), h * (1.0 + margin)

    x1 = _clip(cx - nw / 2.0, 0.0, W - 1.0)
    y1 = _clip(cy - nh / 2.0, 0.0, H - 1.0)
    x2 = _clip(cx + nw / 2.0, 0.0, W - 1.0)
    y2 = _clip(cy + nh / 2.0, 0.0, H - 1.0)

    nx = int(round(x1))
    ny = int(round(y1))
    nw = int(round(max(1.0, x2 - x1)))
    nh = int(round(max(1.0, y2 - y1)))
    return nx, ny, nw, nh


def derive_num_classes(coco: Dict[str, Any], task_key: str) -> Tuple[int, List[str]]:
    """
    task_key like "category_id_2" -> suffix "2" -> read "categories_2"
    Returns (num_classes, class_names).
    """
    suf = task_key.split("_")[-1]
    cat_key = f"categories_{suf}"
    cats = coco.get(cat_key, [])
    names = [str(c.get("name", c.get("supercategory", str(c.get("id", ""))))) for c in cats]
    return len(cats), names


def _is_albu_v2() -> bool:
    """
    Albumentations v2 switched to size=(h,w) instead of separate args.
    """
    try:
        # "2.0.0" -> 2
        major = int(A.__version__.split(".")[0])
        return major >= 2
    except Exception:
        return False


# --------------------------- dataset ---------------------------

class MultiTaskTeethDataset(Dataset):
    """
    COCO-ish loader with per-annotation multi-head labels.
    Expects:
      images: [{id, file_name, width, height}, ...]
      annotations: [{image_id, bbox=[x,y,w,h], category_id_1?, category_id_2?, category_id_3?}, ...]
      categories_1 / categories_2 / categories_3 define vocabularies (IDs must be 0..N-1)

    tasks: List[{"key": "category_id_3", "name": "pathology"}, ...]
    """
    def __init__(
        self,
        json_path: str | Path,
        images_root: str | Path,
        tasks: List[Dict[str, str]],
        img_size: int = 384,
        crop_margin: float = 0.20,
        min_size: int = 128,
        augment: bool = True,
    ):
        self.coco = load_json(json_path)
        self.images_root = Path(images_root)
        self.tasks = tasks
        self.img_size = int(img_size)
        self.crop_margin = float(crop_margin)
        self.min_size = int(min_size)

        # Index images
        id2img = {int(im["id"]): im for im in self.coco.get("images", [])}

        # Build samples (one per annotation)
        anns = [a for a in self.coco.get("annotations", []) if "bbox" in a and "image_id" in a]
        samples: List[Dict[str, Any]] = []
        for a in anns:
            iid = int(a["image_id"])
            im = id2img.get(iid)
            if im is None:
                continue
            W = int(im.get("width", 0) or 0)
            H = int(im.get("height", 0) or 0)
            if W <= 0 or H <= 0:
                # defer size read to __getitem__ if missing
                W = H = -1

            x, y, w, h = [float(v) for v in a["bbox"]]
            # If we know W,H now, expand; else store original and expand later
            if W > 0 and H > 0:
                x, y, w, h = expand_bbox(x, y, w, h, self.crop_margin, W, H)

            # gather labels for each task
            labels: List[int] = []
            for t in tasks:
                key = t["key"]
                if key not in a:
                    labels.append(-1)  # ignore this head for this sample
                else:
                    try:
                        labels.append(int(a[key]))
                    except Exception:
                        labels.append(-1)

            samples.append({
                "img_path": str(self.images_root / im["file_name"]),
                "bbox": (x, y, w, h),          # may be expanded if we knew W,H
                "labels": labels,              # [-1] for ignore per head
                "image_id": iid,
                "ann_id": int(a.get("id", -1)),
                "orig_bbox": list(a["bbox"]),  # keep original (for late expand)
            })

        self.samples = samples

        # Derive num classes & names per head
        self.num_classes: List[int] = []
        self.class_names: List[List[str]] = []
        for t in tasks:
            nc, names = derive_num_classes(self.coco, t["key"])
            self.num_classes.append(nc)
            self.class_names.append(names)

        # Albumentations v1/v2 compatible transforms
        is_v2 = _is_albu_v2()

        if augment:
            if is_v2:
                self.tf = A.Compose([
                    A.RandomResizedCrop(size=(self.img_size, self.img_size),
                                        scale=(0.85, 1.0), ratio=(0.9, 1.1), p=1.0),
                    A.HorizontalFlip(p=0.5),
                    A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.15, rotate_limit=10,
                                    border_mode=cv2.BORDER_CONSTANT, p=0.7),
                    A.RandomBrightnessContrast(0.15, 0.15, p=0.7),
                    A.GaussNoise(p=0.15),
                    A.Normalize(mean=(0.5, 0.5, 0.5), std=(0.25, 0.25, 0.25)),
                ])
            else:
                self.tf = A.Compose([
                    A.RandomResizedCrop(self.img_size, self.img_size,
                                        scale=(0.85, 1.0), ratio=(0.9, 1.1), p=1.0),
                    A.HorizontalFlip(p=0.5),
                    A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.15, rotate_limit=10,
                                    border_mode=cv2.BORDER_CONSTANT, p=0.7),
                    A.RandomBrightnessContrast(0.15, 0.15, p=0.7),
                    A.GaussNoise(p=0.15),
                    A.Normalize(mean=(0.5, 0.5, 0.5), std=(0.25, 0.25, 0.25)),
                ])
        else:
            if is_v2:
                self.tf = A.Compose([
                    A.Resize(height=self.img_size, width=self.img_size),
                    A.Normalize(mean=(0.5, 0.5, 0.5), std=(0.25, 0.25, 0.25)),
                ])
            else:
                self.tf = A.Compose([
                    A.Resize(self.img_size, self.img_size),
                    A.Normalize(mean=(0.5, 0.5, 0.5), std=(0.25, 0.25, 0.25)),
                ])


    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int):
        s = self.samples[i]
        img_path = s["img_path"]
        img = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"Could not read image: {img_path}")

        H, W = img.shape[:2]

        # If bbox was expanded with unknown W,H during __init__, re-expand now with real dims
        x, y, w, h = s["bbox"]
        if W > 0 and H > 0:
            # Detect if __init__ couldn't expand (stored orig bbox == s["bbox"])
            orig = s.get("orig_bbox", None)
            if orig is not None:
                ox, oy, ow, oh = [float(v) for v in orig]
                # if bbox equals original (no expansion happened), re-expand now
                if (abs(x - ox) < 1e-3 and abs(y - oy) < 1e-3 and abs(w - ow) < 1e-3 and abs(h - oh) < 1e-3):
                    x, y, w, h = expand_bbox(ox, oy, ow, oh, self.crop_margin, W, H)

        # Ensure minimum crop size
        if min(w, h) < self.min_size:
            # expand further to meet min_size
            pad = (self.min_size / max(1.0, min(w, h)) - 1.0)
            x, y, w, h = expand_bbox(x, y, w, h, pad, W, H)

        xi, yi, wi, hi = int(round(x)), int(round(y)), int(round(w)), int(round(h))
        crop = img[yi:yi + hi, xi:xi + wi].copy()

        # Albumentations expects HWC in BGR; our Normalize has mean/std in RGB-ish range,
        # but we’ll switch to RGB AFTER augment to keep A’s expectations.
        crop = self.tf(image=crop)["image"]

        # Convert BGR->RGB then to CHW tensor normalized in the same range A produced
        crop = crop[:, :, ::-1].copy()  # BGR->RGB with a real copy
        crop = np.ascontiguousarray(crop)
        crop = torch.from_numpy(crop.transpose(2, 0, 1)).float()

        labels = torch.tensor(s["labels"], dtype=torch.long)

        meta = {
            "img_path": img_path,
            "image_id": s["image_id"],
            "ann_id": s["ann_id"],
            "bbox": (xi, yi, wi, hi),
            "orig_bbox": s.get("orig_bbox"),
        }
        return crop, labels, meta
