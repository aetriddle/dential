# src/arch_assign/enumerator.py
from __future__ import annotations
import math
from pathlib import Path
import numpy as np
import cv2

import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image

from .arch_fit import polyfit_arch, project_points_to_poly, equal_arclen_samples
from .dp_assign_probs import dp_sequence_geom, hungarian_assign_geom, constrain_logprobs_to_jaw
from ..classifier.train_csv_classifier import build_model
from ..classifier.fdi_map import FDI_TO_IDX, UPPER_SEQ, LOWER_SEQ

# ---------- transforms ----------
_val_tf = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize(224),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.25, 0.25, 0.25]),
])

def _ensure_rgb(img: np.ndarray):
    if img.ndim == 2 or (img.ndim == 3 and img.shape[2] == 1):
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return img

def _pad_crop(img_gray: np.ndarray, box_xywh, pad=1.4, max_side_px=320):
    H, W = img_gray.shape[:2]
    x, y, w, h = box_xywh
    cx, cy = x + w / 2.0, y + h / 2.0
    s = min(max(w, h) * pad, float(max_side_px))
    x0 = int(max(0, math.floor(cx - s / 2.0))); y0 = int(max(0, math.floor(cy - s / 2.0)))
    x1 = int(min(W, math.ceil (cx + s / 2.0))); y1 = int(min(H, math.ceil (cy + s / 2.0)))
    if x1 <= x0 or y1 <= y0:
        return np.zeros((224, 224), np.uint8)
    crop = img_gray[y0:y1, x0:x1]
    crop = cv2.resize(crop, (224, 224), interpolation=cv2.INTER_AREA)
    return crop

# ---------- classifier wrapper ----------
class ToothClassifier:
    def __init__(self, weights_path: str | Path, device: str | None = None,
                 arch: str = "efficientnet_b0", num_classes: int = 32):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.net = build_model(arch=arch, num_classes=num_classes)
        sd = torch.load(str(weights_path), map_location=self.device)
        if isinstance(sd, dict) and "state_dict" in sd:
            sd = sd["state_dict"]
        if any(k.startswith("module.") for k in sd.keys()):
            sd = {k.replace("module.", "", 1): v for k, v in sd.items()}
        self.net.load_state_dict(sd, strict=False)
        self.net.to(self.device).eval()

    def predict_logprobs(self, crops_np: list[np.ndarray]) -> np.ndarray:
        xs = []
        for c in crops_np:
            c = _ensure_rgb(c)
            xs.append(_val_tf(Image.fromarray(c)))
        x = torch.stack(xs, 0).to(self.device)
        with torch.no_grad():
            logits = self.net(x)
            logp = F.log_softmax(logits, dim=1).cpu().numpy()
        return logp

# ---------- enumerator ----------
class ToothEnumerator:
    """
    Detector boxes -> (crops -> logits) -> geometry-aware assignment (16 anchors per jaw),
    then FORCE-FILL any remaining detections so **no '?'** remain.
    
    Supports two assignment algorithms:
    - DP (default): Dynamic programming with gap penalties, allows sequential constraints
    - Hungarian (optional): Globally optimal bipartite matching, better for complete arches
    """
    def __init__(self, cls_weights: str | Path, device: str | None = None,
                 pad: float = 1.4, max_side_px: int = 320,
                 gap_det: float = -0.30, gap_anc: float = -0.35,
                 cls_arch: str = "efficientnet_b0",
                 lam_logp: float = 1.0, lam_conf: float = 0.3, lam_t: float = 2.0,
                 use_hungarian: bool = False, geo_penalty_threshold: float = 0.5,
                 use_constrained_logprobs: bool = True):
        if cls_weights is None:
            raise ValueError("cls_weights must be provided")
        self.pad = pad
        self.max_side_px = max_side_px
        self.gap_det = gap_det
        self.gap_anc = gap_anc
        self.lam_logp = lam_logp
        self.lam_conf = lam_conf
        self.lam_t = lam_t
        self.use_hungarian = use_hungarian
        self.geo_penalty_threshold = geo_penalty_threshold
        self.use_constrained_logprobs = use_constrained_logprobs
        self.cls = ToothClassifier(cls_weights, device=device, arch=cls_arch)

    def _split_upper_lower(self, centers: np.ndarray):
        if len(centers) == 0:
            return np.empty((0, 2)), np.empty((0, 2)), np.zeros((0,), dtype=bool)
        med = np.median(centers[:, 1])
        is_upper = centers[:, 1] < med
        return centers[is_upper], centers[~is_upper], is_upper
    
    
    def _validate_assignments(self, detections: list[dict], centers: np.ndarray, is_upper_mask: np.ndarray) -> list[dict]:
        """
        Validate that FDI assignments are anatomically correct based on detection position.
        Flags or corrects impossible assignments (e.g., tooth 18 in lower jaw).
        
        Returns updated detections with validation_error field added where applicable.
        """
        if len(detections) == 0:
            return detections
        
        # Determine left/right split
        x_med = np.median(centers[:, 0])
        
        for i, det in enumerate(detections):
            if 'FDI' not in det or det['FDI'] is None:
                continue
            
            fdi = det['FDI']
            x, y = centers[i]
            is_upper = is_upper_mask[i]
            is_right = x < x_med  # Right side in image (patient's right)
            
            # Determine correct quadrant range
            if is_upper and is_right:
                valid_range = range(11, 19)  # Upper Right
                quadrant_name = "UR"
            elif is_upper and not is_right:
                valid_range = range(21, 29)  # Upper Left
                quadrant_name = "UL"
            elif not is_upper and not is_right:
                valid_range = range(31, 39)  # Lower Left
                quadrant_name = "LL"
            else:  # lower and right
                valid_range = range(41, 49)  # Lower Right
                quadrant_name = "LR"
            
            # Check if FDI is in valid quadrant
            if fdi not in valid_range:
                det['validation_error'] = f"FDI {fdi} assigned in {quadrant_name} quadrant (valid: {valid_range.start}-{valid_range.stop-1})"
                det['anatomically_invalid'] = True
        
        return detections

    def _order_by_t(self, arch_coeffs, xmin, xmax, det_centers_idx, centers):
        if len(det_centers_idx) == 0:
            return np.array([], dtype=int), np.array([])
        t, _, _ = project_points_to_poly(centers[det_centers_idx], arch_coeffs, xmin, xmax)
        order = np.argsort(t)
        return det_centers_idx[order], t[order]

    def _force_fill(self, det_indices_sorted, seq16, t_det, t_anc, logp, det_conf, taken_anchors):
        """
        Greedy fill: assign every remaining detection to the best anchor.
        Prefer free anchors; if none left, allow duplicates.
        No probability threshold -> guarantees no '?'.
        """
        mapping_updates: dict[int, tuple[int, float]] = {}
        cls_idx_seq = np.array([FDI_TO_IDX[f] for f in seq16], dtype=int)
        # scores(i,j)
        scores = (self.lam_logp * logp[:, cls_idx_seq]
                  + self.lam_conf * np.log(det_conf + 1e-6)[:, None]
                  - self.lam_t * (t_det[:, None] - t_anc[None, :])**2)

        for li in range(logp.shape[0]):
            if li in taken_anchors["det_rows"]:
                continue
            # choose among free anchors if any, else all anchors (allows duplicates)
            avail = [j for j in range(16) if j not in taken_anchors["anchors"]] or list(range(16))
            j_best = avail[int(np.argmax(scores[li, avail]))]
            fdi = seq16[j_best]
            cls_idx = FDI_TO_IDX[fdi]
            prob = float(np.exp(logp[li, cls_idx]))
            det_i = det_indices_sorted[li]
            mapping_updates[det_i] = (fdi, prob)
            taken_anchors["det_rows"].add(li)
            taken_anchors["anchors"].add(j_best)  # reserve if it was free
        return mapping_updates

    def enumerate(self, detections: list[dict], image_bgr: np.ndarray) -> list[dict]:
        if len(detections) == 0:
            return detections

        img_gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        centers = np.array([
            [d['bbox'][0] + d['bbox'][2] / 2.0,
             d['bbox'][1] + d['bbox'][3] / 2.0] for d in detections
        ], dtype=float)

        upper_pts, lower_pts, is_upper_mask = self._split_upper_lower(centers)

        # Fit arch polynomials (robust fallbacks)
        if len(upper_pts) >= 4:
            cu = polyfit_arch(upper_pts, deg=3)
            xu_min, xu_max = upper_pts[:, 0].min(), upper_pts[:, 0].max()
        else:
            cu = np.array([0, 0, 0, centers[:, 1].min()]); xu_min, xu_max = centers[:, 0].min(), centers[:, 0].max()

        if len(lower_pts) >= 4:
            cl = polyfit_arch(lower_pts, deg=3)
            xl_min, xl_max = lower_pts[:, 0].min(), lower_pts[:, 0].max()
        else:
            cl = np.array([0, 0, 0, centers[:, 1].max()]); xl_min, xl_max = centers[:, 0].min(), centers[:, 0].max()

        det_idx_upper = np.where(is_upper_mask)[0]
        det_idx_lower = np.where(~is_upper_mask)[0]

        out = [{**d} for d in detections]  # shallow copy

        def assign_full_jaw(det_indices_sorted, seq16, arch_coeffs, xmin, xmax):
            mapping: dict[int, tuple[int, float]] = {}
            if len(det_indices_sorted) == 0:
                return mapping

            # crops + classifier
            crops = [_pad_crop(img_gray, out[i]['bbox'], pad=self.pad, max_side_px=self.max_side_px)
                     for i in det_indices_sorted]
            logp_raw = self.cls.predict_logprobs(crops)  # (N, 32)
            
            # CONSTRAINT: Only allow teeth from this jaw's sequence
            if self.use_constrained_logprobs:
                logp = constrain_logprobs_to_jaw(logp_raw, seq16)
            else:
                logp = logp_raw

            # positions + anchors
            t_det, _, _ = project_points_to_poly(centers[det_indices_sorted], arch_coeffs, xmin, xmax)
            anchors = equal_arclen_samples(arch_coeffs, xmin, xmax, n=16)  # (16, 3) with t in col 2
            t_anc = anchors[:, 2]
            det_conf = np.array([out[i].get('conf', 1.0) for i in det_indices_sorted], dtype=np.float32)

            # Assignment: Hungarian or DP
            if self.use_hungarian:
                pairs = hungarian_assign_geom(
                    logp, seq16, t_det=t_det, t_anc=t_anc, det_conf=det_conf,
                    lam_logp=self.lam_logp, lam_conf=self.lam_conf, lam_t=self.lam_t,
                    geo_penalty_threshold=self.geo_penalty_threshold
                )
            else:
                # DP alignment (may skip some dets internally)
                pairs = dp_sequence_geom(
                    logp, seq16, t_det=t_det, t_anc=t_anc, det_conf=det_conf,
                    lam_logp=self.lam_logp, lam_conf=self.lam_conf, lam_t=self.lam_t,
                    gap_det=self.gap_det, gap_anc=self.gap_anc
                )

            taken = {"det_rows": set(), "anchors": set()}
            for li, sj in pairs:
                det_i = det_indices_sorted[li]
                fdi = seq16[sj]
                cls_idx = FDI_TO_IDX[fdi]
                prob = float(np.exp(logp[li, cls_idx]))
                mapping[det_i] = (fdi, prob)
                taken["det_rows"].add(li)
                taken["anchors"].add(sj)

            # FORCE-FILL: give every remaining detection an FDI (pref free anchors, else duplicates)
            # Hungarian may skip some detections if they have very poor scores
            if len(taken["det_rows"]) < len(det_indices_sorted):
                fill_map = self._force_fill(det_indices_sorted, seq16, t_det, t_anc, logp, det_conf, taken)
                mapping.update(fill_map)

            return mapping

        # order within each jaw and assign (one DP per jaw)
        idx_u_sorted, _ = self._order_by_t(cu, xu_min, xu_max, det_idx_upper, centers)
        idx_l_sorted, _ = self._order_by_t(cl, xl_min, xl_max, det_idx_lower, centers)

        map_u = assign_full_jaw(idx_u_sorted, UPPER_SEQ, cu, xu_min, xu_max)
        map_l = assign_full_jaw(idx_l_sorted, LOWER_SEQ, cl, xl_min, xl_max)

        assign_map = {**map_u, **map_l}
        for det_i, (fdi, p) in assign_map.items():
            out[det_i]["FDI"] = int(fdi)
            out[det_i]["cls_prob"] = float(p)
        
        # Validate anatomical correctness
        out = self._validate_assignments(out, centers, is_upper_mask)
        
        return out
