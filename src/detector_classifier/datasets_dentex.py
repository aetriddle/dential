from __future__ import annotations
import json
from pathlib import Path
from typing import Dict, List, Optional, Any
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset

import albumentations as A

def xywh_to_xyxy(b):
    x,y,w,h = b
    return [x, y, x+w, y+h]

def _get_fdi_from_ann(a: Dict[str, Any], cat1_map: Dict[int, Any], cat2_map: Dict[int, Any]) -> Optional[int]:
    qid = a.get("category_id_1")
    eid = a.get("category_id_2")
    if qid is None or eid is None:
        return None
    if qid not in cat1_map or eid not in cat2_map:
        return None
    q_raw = cat1_map[qid].get("name", cat1_map[qid].get("supercategory"))
    e_raw = cat2_map[eid].get("name", cat2_map[eid].get("supercategory"))
    try:
        q = int(q_raw); e = int(e_raw)
    except Exception:
        return None
    if q not in (1,2,3,4) or e not in range(1,9):
        return None
    return int(f"{q}{e}")

class DentexConvertedDataset(Dataset):
    """
    Reads YOUR converter outputs:
      yolo_data/<subset>/multitask/{train|val|test}.json

    Assumptions:
      - annotations contain bbox (COCO xywh), and optional category_id_1/2/3
        * category_id_1: quadrant (1..4 via cat map)
        * category_id_2: enumeration (1..8 via cat map)
        * category_id_3: pathology (one of categories_3)
      - images[i]['file_name'] is the ORIGINAL file name in xrays/
      - You pass images_dir to this dataset so we can load the image
    """
    def __init__(
        self,
        json_path: str,
        images_dir: str,
        stage: str,                 # "D1" | "D2" | "D3"
        augment: bool = True,
        img_size: int = 1024,
    ):
        self.stage = stage
        self.images_dir = Path(images_dir)

        jd = json.loads(Path(json_path).read_text())
        self.images = {int(im["id"]): im for im in jd["images"]}
        self.anns_by_img: Dict[int, List[Dict]] = {}
        for a in jd.get("annotations", []):
            iid = int(a["image_id"])
            self.anns_by_img.setdefault(iid, []).append(a)

        # category maps
        self.cat1 = {int(c["id"]): c for c in jd.get("categories_1", [])}  # quadrant
        self.cat2 = {int(c["id"]): c for c in jd.get("categories_2", [])}  # enumeration
        self.cat3 = {int(c["id"]): c for c in jd.get("categories_3", [])}  # pathology

        # pathology index map (stable, 0..C-1)
        self.path_idx: Dict[int,int] = {cid:i for i, cid in enumerate(sorted(self.cat3.keys()))}
        self.num_diseases = len(self.path_idx)

        self.img_ids = sorted(self.images.keys())

        self.tf = A.Compose([
            A.LongestMaxSize(max_size=img_size),
            A.PadIfNeeded(min_height=img_size, min_width=img_size, border_mode=cv2.BORDER_CONSTANT, value=0),
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(p=0.2),
        ]) if augment else A.Compose([
            A.LongestMaxSize(max_size=img_size),
            A.PadIfNeeded(min_height=img_size, min_width=img_size, border_mode=cv2.BORDER_CONSTANT, value=0),
        ])

    def __len__(self): return len(self.img_ids)

    def __getitem__(self, idx):
        iid = self.img_ids[idx]
        im_meta = self.images[iid]
        # load image from xrays root
        img_path = self.images_dir / im_meta["file_name"]
        if not img_path.exists():
            # fallback by basename search if structure differs
            cand = list(self.images_dir.rglob(Path(im_meta["file_name"]).name))
            if not cand:
                raise FileNotFoundError(str(img_path))
            img_path = cand[0]
        im = cv2.imread(str(img_path))
        if im is None:
            raise FileNotFoundError(str(img_path))
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        H0, W0 = im.shape[:2]

        anns = self.anns_by_img.get(iid, [])
        boxes, quads, teeth, diseases = [], [], [], []

        for a in anns:
            x,y,w,h = a["bbox"]
            boxes.append(xywh_to_xyxy([x,y,w,h]))

            # quadrant label (present in D1/D2/D3)
            fdi = _get_fdi_from_ann(a, self.cat1, self.cat2)  # None if D1 only
            # store raw quadrant integer if available
            qid = a.get("category_id_1", None)
            q_val = None
            if qid is not None and qid in self.cat1:
                try:
                    q_val = int(self.cat1[qid].get("name", self.cat1[qid].get("supercategory")))
                except Exception:
                    q_val = None

            quads.append(q_val if q_val is not None else -1)
            teeth.append(fdi if fdi is not None else -1)

            # pathology (D3 only): one label per ann → convert to multi-hot of size C
            c3 = a.get("category_id_3", None)
            if c3 is None or c3 not in self.path_idx:
                di = np.full(self.num_diseases, -1., dtype=np.float32)  # missing
            else:
                di = np.zeros(self.num_diseases, dtype=np.float32)
                di[self.path_idx[c3]] = 1.0
            diseases.append(di)

        if len(boxes) == 0:
            boxes = np.zeros((0,4), dtype=np.float32)
            quads  = np.zeros((0,), dtype=np.int64)
            teeth  = np.zeros((0,), dtype=np.int64)
            diseases = np.zeros((0, self.num_diseases), dtype=np.float32)
        else:
            boxes = np.array(boxes, dtype=np.float32)
            quads = np.array([q if q is not None else -1 for q in quads], dtype=np.int64)
            teeth = np.array([t if t is not None else -1 for t in teeth], dtype=np.int64)
            diseases = np.stack(diseases, axis=0)

        # augment/resize
        aug = self.tf(image=im)
        im = aug["image"]
        H1, W1 = im.shape[:2]
        sx, sy = W1 / W0, H1 / H0
        if boxes.shape[0] > 0:
            boxes[:, [0,2]] *= sx
            boxes[:, [1,3]] *= sy

        # tensors
        img_t = torch.from_numpy(im).permute(2,0,1).float() / 255.0
        boxes_t = torch.from_numpy(boxes)
        quads_t = torch.from_numpy(quads)
        teeth_t = torch.from_numpy(teeth)
        diseases_t = torch.from_numpy(diseases) if diseases.size else torch.zeros((0, self.num_diseases), dtype=torch.float32)

        present = {
            "quad": (quads_t != -1).float(),
            "tooth": (teeth_t != -1).float(),
            "disease": (diseases_t[:,0] != -1).float() if diseases_t.numel() else torch.zeros(0),
        }
        # Replace -1 with 0 for BCE targets (keep presence mask)
        if diseases_t.numel():
            diseases_t = torch.where(diseases_t < 0, torch.zeros_like(diseases_t), diseases_t)

        return {
            "image": img_t,
            "boxes": boxes_t,
            "quadrant": quads_t,
            "tooth_id": teeth_t,      # two-digit FDI (or -1)
            "diseases": diseases_t,   # multi-hot or zeros when not present
            "present": present,
            "image_id": iid,
            "size": torch.tensor([H1, W1], dtype=torch.float32),
            "disease_names": [self.cat3[cid]["name"] for cid,_ in sorted(self.path_idx.items(), key=lambda x:x[1])]
        }

def collate(batch):
    out = {}
    for k in batch[0].keys():
        if k == "image":
            out[k] = torch.stack([b[k] for b in batch], 0)
        else:
            out[k] = [b[k] for b in batch]
    return out
