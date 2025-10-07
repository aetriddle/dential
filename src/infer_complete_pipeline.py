"""
Complete Dental Pipeline Inference

This script combines:
1. Tooth detection using YOLO
2. Tooth enumeration using classifier
3. Disease detection using YOLOv11

Returns comprehensive results with bounding boxes, tooth numbers (FDI), and disease classifications.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import List, Dict, Any, Optional

import cv2
import numpy as np
from ultralytics import YOLO

from .arch_assign.enumerator import ToothEnumerator
from .disease_detector import DiseaseDetector
from .bbox_merger import merge_tooth_disease_boxes, get_unmatched_diseases, create_merged_summary


def _xyxy_to_xywh(x1: float, y1: float, x2: float, y2: float) -> List[float]:
    """Convert bounding box from xyxy to xywh format."""
    return [float(x1), float(y1), float(x2 - x1), float(y2 - y1)]


def _normalize_tooth_record(img_path: Path, det: dict) -> dict:
    """Normalize tooth detection record for output."""
    x, y, w, h = [float(v) for v in det["bbox"]]
    x1, y1, x2, y2 = x, y, x + w, y + h
    return {
        "image": str(img_path),
        "type": "tooth",
        "FDI": int(det.get("FDI")) if det.get("FDI") is not None else None,
        "det_conf": float(det.get("conf", 0.0)),
        "cls_prob": float(det.get("cls_prob")) if det.get("cls_prob") is not None else None,
        "bbox_xywh": [x, y, w, h],
        "bbox_xyxy": [x1, y1, x2, y2],
    }


def _normalize_disease_record(img_path: Path, det: dict) -> dict:
    """Normalize disease detection record for output."""
    x1, y1, x2, y2 = det["bbox"]
    x, y, w, h = x1, y1, x2 - x1, y2 - y1
    return {
        "image": str(img_path),
        "type": "disease",
        "disease_type": det["class_name"],
        "disease_id": det["class_id"],
        "det_conf": float(det["confidence"]),
        "bbox_xywh": [x, y, w, h],
        "bbox_xyxy": [x1, y1, x2, y2],
    }


def _draw_merged_annotations(image_bgr: np.ndarray, 
                            merged_teeth: List[dict], 
                            unmatched_diseases: List[dict]) -> np.ndarray:
    """Draw merged tooth and disease annotations on the image with high quality."""
    vis = image_bgr.copy()
    
    # Get image dimensions for scaling
    height, width = vis.shape[:2]
    
    # Calculate scaling factors for better visibility
    scale_factor = max(0.8, min(width, height) / 1500)  # More conservative scaling
    line_thickness = 2  # Keep thin lines to avoid hiding teeth
    font_scale = max(0.6, 0.8 * scale_factor)  # Readable but not too large
    font_thickness = max(1, int(2 * scale_factor))
    
    # Disease colors (BGR format for OpenCV)
    disease_colors = {
        'Cavity': (0, 0, 255),      # Red
        'Fillings': (0, 255, 0),    # Green  
        'Impacted Tooth': (255, 0, 0),  # Blue
        'Implant': (0, 255, 255)    # Yellow
    }
    
    # Draw merged teeth with their diseases
    for tooth in merged_teeth:
        x, y, w, h = map(int, tooth["bbox_xywh"])
        
        # Draw tooth bounding box in bright green with thin lines
        cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 0), line_thickness)
        
        # Create tooth label with better formatting
        if "cls_prob" in tooth and tooth["cls_prob"] is not None:
            tooth_label = f"T{tooth['FDI']} (det:{tooth['det_conf']:.2f} cls:{tooth['cls_prob']:.2f})"
        else:
            tooth_label = f"T{tooth['FDI']} (det:{tooth['det_conf']:.2f})"
        
        # Add disease count to label if any
        if tooth['disease_count'] > 0:
            tooth_label += f" [{tooth['disease_count']} diseases]"
        
        # Draw label background for better visibility
        (label_width, label_height), _ = cv2.getTextSize(
            tooth_label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness
        )
        label_x = x
        label_y = max(label_height + 10, y - 10)
        
        # Draw background rectangle
        cv2.rectangle(vis, 
                     (label_x, label_y - label_height - 5), 
                     (label_x + label_width + 10, label_y + 5), 
                     (0, 255, 0), -1)
        
        # Draw text in black for contrast
        cv2.putText(vis, tooth_label, (label_x + 5, label_y - 5), 
                   cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), font_thickness)
        
        # Draw diseases within this tooth
        for i, disease in enumerate(tooth['diseases']):
            x1, y1, x2, y2 = map(int, disease['bbox_xyxy'])
            disease_type = disease['disease_type']
            color = disease_colors.get(disease_type, (128, 128, 128))
            
            # Draw disease bounding box with thin lines
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, line_thickness)
            
            # Draw disease label with background
            disease_label = f"{disease_type}: {disease['confidence']:.2f}"
            (d_label_width, d_label_height), _ = cv2.getTextSize(
                disease_label, cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.8, font_thickness
            )
            
            d_label_x = x1
            d_label_y = y1 + 25 + (i * 30)  # More spacing between labels
            
            # Draw background for disease label
            cv2.rectangle(vis, 
                         (d_label_x, d_label_y - d_label_height - 3), 
                         (d_label_x + d_label_width + 6, d_label_y + 3), 
                         color, -1)
            
            # Draw disease text in white for contrast
            cv2.putText(vis, disease_label, (d_label_x + 3, d_label_y - 3), 
                       cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.8, (255, 255, 255), font_thickness)
    
    # Draw unmatched diseases (diseases not associated with any tooth)
    for disease in unmatched_diseases:
        x1, y1, x2, y2 = map(int, disease['bbox_xyxy'])
        disease_type = disease['disease_type']
        color = disease_colors.get(disease_type, (128, 128, 128))
        
        # Draw with thin line to avoid hiding teeth
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, line_thickness)
        
        # Draw unmatched label with background
        label = f"{disease_type} (unmatched): {disease['det_conf']:.2f}"
        (label_width, label_height), _ = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.9, font_thickness
        )
        
        label_x = x1
        label_y = max(label_height + 10, y1 - 10)
        
        # Draw background rectangle
        cv2.rectangle(vis, 
                     (label_x, label_y - label_height - 5), 
                     (label_x + label_width + 10, label_y + 5), 
                     color, -1)
        
        # Draw text in white for contrast
        cv2.putText(vis, label, (label_x + 5, label_y - 5), 
                   cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.9, (255, 255, 255), font_thickness)
    
    return vis


def _save_merged_results(img_path: Path, out_dir: Path, 
                        merged_teeth: List[dict], 
                        unmatched_diseases: List[dict],
                        summary: dict) -> tuple[Path, Path, Path]:
    """Save merged results in multiple formats."""
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(img_path).stem
    
    # Save as JSON
    json_path = out_dir / f"{stem}_merged.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({
            "image": str(img_path),
            "merged_teeth": merged_teeth,
            "unmatched_diseases": unmatched_diseases,
            "summary": summary
        }, f, ensure_ascii=False, indent=2)
    
    # Save as CSV (flattened format)
    csv_path = out_dir / f"{stem}_merged.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "image", "type", "FDI", "disease_type", "disease_id", 
            "det_conf", "cls_prob", "disease_conf", "iou", "containment",
            "x", "y", "w", "h", "x1", "y1", "x2", "y2"
        ])
        
        # Write tooth records with their diseases
        for tooth in merged_teeth:
            x, y, w_, h_ = tooth["bbox_xywh"]
            x1, y1, x2, y2 = tooth["bbox_xyxy"]
            
            if tooth['disease_count'] > 0:
                # Write each disease as a separate row
                for disease in tooth['diseases']:
                    dx, dy, dw, dh = disease['bbox_xywh']
                    dx1, dy1, dx2, dy2 = disease['bbox_xyxy']
                    w.writerow([
                        str(img_path), "tooth_with_disease", tooth.get("FDI", ""), 
                        disease['disease_type'], disease['disease_id'],
                        tooth["det_conf"], tooth.get("cls_prob", ""), disease['confidence'],
                        disease.get('iou', 0), disease.get('containment', 0),
                        dx, dy, dw, dh, dx1, dy1, dx2, dy2
                    ])
            else:
                # Write tooth without diseases
                w.writerow([
                    str(img_path), "tooth_only", tooth.get("FDI", ""), 
                    "", "", tooth["det_conf"], tooth.get("cls_prob", ""), "",
                    "", "", x, y, w_, h_, x1, y1, x2, y2
                ])
        
        # Write unmatched diseases
        for disease in unmatched_diseases:
            x, y, w_, h_ = disease['bbox_xywh']
            x1, y1, x2, y2 = disease['bbox_xyxy']
            w.writerow([
                str(img_path), "unmatched_disease", "", 
                disease['disease_type'], disease['disease_id'],
                "", "", disease['det_conf'], "", "",
                x, y, w_, h_, x1, y1, x2, y2
            ])
    
    # Save as TXT (human readable)
    txt_path = out_dir / f"{stem}_merged.txt"
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(f"Merged Analysis Results for: {img_path}\n")
        f.write("=" * 50 + "\n\n")
        
        f.write(f"TEETH WITH DISEASES ({summary['teeth_with_diseases']}/{summary['total_teeth']}):\n")
        f.write("-" * 40 + "\n")
        for tooth in merged_teeth:
            f.write(f"Tooth FDI={tooth['FDI']} (det_conf={tooth['det_conf']:.3f}")
            if tooth.get('cls_prob') is not None:
                f.write(f", cls_prob={tooth['cls_prob']:.3f}")
            f.write(f") - {tooth['disease_count']} diseases:\n")
            
            for disease in tooth['diseases']:
                f.write(f"  - {disease['disease_type']}: conf={disease['confidence']:.3f}")
                f.write(f", IoU={disease.get('iou', 0):.3f}, containment={disease.get('containment', 0):.3f}\n")
            f.write("\n")
        
        f.write(f"UNMATCHED DISEASES ({summary['unmatched_diseases']}):\n")
        f.write("-" * 30 + "\n")
        for disease in unmatched_diseases:
            f.write(f"{disease['disease_type']}: conf={disease['det_conf']:.3f}\n")
        
        f.write(f"\nSUMMARY:\n")
        f.write("-" * 30 + "\n")
        f.write(f"Total teeth detected: {summary['total_teeth']}\n")
        f.write(f"Teeth with diseases: {summary['teeth_with_diseases']}\n")
        f.write(f"Total diseases detected: {summary['total_diseases']}\n")
        f.write(f"Matched diseases: {summary['matched_diseases']}\n")
        f.write(f"Unmatched diseases: {summary['unmatched_diseases']}\n")
        f.write("\nDiseases by type:\n")
        for disease_type, count in summary['diseases_by_type'].items():
            f.write(f"  {disease_type}: {count}\n")
    
    return txt_path, csv_path, json_path


def run_complete_pipeline(
    img_path: Path,
    tooth_det_weights: Path,
    tooth_cls_weights: Path,
    disease_weights: Path,
    conf_thres: float = 0.25,
    disease_conf_thres: float = 0.25,
    pad: float = 1.4,
    max_side_px: int = 320,
    gap_det: float = -0.30,
    gap_anc: float = -0.35,
    cls_arch: str = "efficientnet_b0",
    out_dir: Path = Path("complete_pipeline_results"),
    imgsz: int = 1024,
) -> Dict[str, Any]:
    """
    Run the complete dental pipeline on a single image.
    
    Args:
        img_path: Path to input image
        tooth_det_weights: Path to tooth detection YOLO weights
        tooth_cls_weights: Path to tooth classification weights
        disease_weights: Path to disease detection YOLO weights
        conf_thres: Confidence threshold for tooth detection
        disease_conf_thres: Confidence threshold for disease detection
        pad: Crop padding multiplier for tooth enumeration
        max_side_px: Max crop side (px) before resize to 224
        gap_det: Gap for skipping a detection in enumeration
        gap_anc: DP gap for skipping an anchor (missing tooth)
        cls_arch: Classification architecture
        out_dir: Output directory
        imgsz: YOLO inference image size
        
    Returns:
        Dictionary with results summary
    """
    # Load image
    img = cv2.imread(str(img_path))
    if img is None:
        raise FileNotFoundError(f"Could not load image: {img_path}")
    
    print(f"🔍 Processing: {img_path}")
    
    # Initialize models
    print("📦 Loading models...")
    tooth_det_model = YOLO(str(tooth_det_weights))
    disease_detector = DiseaseDetector(disease_weights, conf_threshold=disease_conf_thres)
    tooth_enumerator = ToothEnumerator(
        cls_weights=tooth_cls_weights,
        pad=pad, max_side_px=max_side_px,
        gap_det=gap_det, gap_anc=gap_anc,
        cls_arch=cls_arch,
    )
    
    # Step 1: Detect teeth
    print("🦷 Detecting teeth...")
    tooth_results = tooth_det_model.predict(
        source=str(img_path), 
        imgsz=imgsz, 
        conf=conf_thres, 
        verbose=False
    )[0]
    
    tooth_detections = []
    for b in tooth_results.boxes:
        x1, y1, x2, y2 = b.xyxy[0].cpu().numpy().tolist()
        bbox = _xyxy_to_xywh(x1, y1, x2, y2)
        tooth_detections.append({"bbox": bbox, "conf": float(b.conf.item())})
    
    # Step 2: Enumerate teeth
    print("🔢 Enumerating teeth...")
    tooth_enum = tooth_enumerator.enumerate(tooth_detections, img)
    
    # Step 3: Detect diseases
    print("🏥 Detecting diseases...")
    disease_detections = disease_detector.detect_diseases(img, conf_threshold=disease_conf_thres)
    
    # Step 4: Merge tooth and disease detections using IoU
    print("🔗 Merging tooth and disease detections...")
    
    # Normalize records first
    tooth_records = [_normalize_tooth_record(img_path, d) for d in tooth_enum]
    disease_records = [_normalize_disease_record(img_path, d) for d in disease_detections]
    
    # Merge using IoU
    merged_teeth = merge_tooth_disease_boxes(
        tooth_records, 
        disease_records,
        iou_threshold=0.1,
        containment_threshold=0.3
    )
    
    # Get unmatched diseases
    unmatched_diseases = get_unmatched_diseases(
        tooth_records,
        disease_records,
        iou_threshold=0.1,
        containment_threshold=0.3
    )
    
    # Create summary
    summary = create_merged_summary(merged_teeth, unmatched_diseases)
    
    # Step 5: Create visualization
    print("🎨 Creating visualization...")
    vis = _draw_merged_annotations(img, merged_teeth, unmatched_diseases)
    
    # Step 6: Save results
    print("💾 Saving results...")
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # Save visualization
    jpg_path = out_dir / f"{Path(img_path).stem}_merged.jpg"
    cv2.imwrite(str(jpg_path), vis)
    print(f"✅ Saved visualization: {jpg_path}")
    
    # Save detailed results
    txt_path, csv_path, json_path = _save_merged_results(
        img_path, out_dir, merged_teeth, unmatched_diseases, summary
    )
    print(f"✅ Saved results: {txt_path}")
    print(f"✅ Saved results: {csv_path}")
    print(f"✅ Saved results: {json_path}")
    
    # Print summary
    print("\n📊 MERGED RESULTS SUMMARY:")
    print("=" * 50)
    print(f"🦷 Total teeth detected: {summary['total_teeth']}")
    print(f"🦷 Teeth with diseases: {summary['teeth_with_diseases']}")
    
    if merged_teeth:
        fdi_numbers = [t['FDI'] for t in merged_teeth if t['FDI'] is not None]
        print(f"   FDI numbers: {sorted(fdi_numbers)}")
    
    print(f"🏥 Total diseases detected: {summary['total_diseases']}")
    print(f"🏥 Matched diseases: {summary['matched_diseases']}")
    print(f"🏥 Unmatched diseases: {summary['unmatched_diseases']}")
    
    if summary['diseases_by_type']:
        print("   Diseases by type:")
        for disease_type, count in summary['diseases_by_type'].items():
            print(f"     {disease_type}: {count}")
    
    return {
        "merged_teeth": merged_teeth,
        "unmatched_diseases": unmatched_diseases,
        "summary": summary,
        "visualization_path": jpg_path,
        "results_paths": {
            "txt": txt_path,
            "csv": csv_path,
            "json": json_path
        }
    }


def main():
    """Main function for command line usage."""
    ap = argparse.ArgumentParser(description="Complete Dental Pipeline Inference")
    ap.add_argument("image", type=Path, help="Input image path")
    ap.add_argument("--tooth_det_weights", type=Path, required=True, 
                   help="Tooth detection YOLO weights (.pt)")
    ap.add_argument("--tooth_cls_weights", type=Path, required=True, 
                   help="Tooth classification weights (cls32_best.pt)")
    ap.add_argument("--disease_weights", type=Path, 
                   default=Path("runs/detect_disease/best.pt"),
                   help="Disease detection YOLO weights (.pt)")
    ap.add_argument("--conf", type=float, default=0.25, 
                   help="Tooth detection confidence threshold")
    ap.add_argument("--disease_conf", type=float, default=0.25, 
                   help="Disease detection confidence threshold")
    ap.add_argument("--pad", type=float, default=1.4, 
                   help="Crop padding multiplier")
    ap.add_argument("--max_side_px", type=int, default=320, 
                   help="Max crop side (px) before resize to 224")
    ap.add_argument("--gap_det", type=float, default=-0.30, 
                   help="Gap for skipping a detection")
    ap.add_argument("--gap_anc", type=float, default=-0.35, 
                   help="DP gap for skipping an anchor (missing tooth)")
    ap.add_argument("--cls_arch", type=str, default="efficientnet_b0", 
                   choices=["efficientnet_b0", "resnet50"],
                   help="Classification architecture")
    ap.add_argument("--out_dir", type=Path, default=Path("complete_pipeline_results"), 
                   help="Output directory")
    ap.add_argument("--imgsz", type=int, default=1024, 
                   help="YOLO inference image size")
    
    args = ap.parse_args()
    
    try:
        results = run_complete_pipeline(
            img_path=args.image,
            tooth_det_weights=args.tooth_det_weights,
            tooth_cls_weights=args.tooth_cls_weights,
            disease_weights=args.disease_weights,
            conf_thres=args.conf,
            disease_conf_thres=args.disease_conf,
            pad=args.pad,
            max_side_px=args.max_side_px,
            gap_det=args.gap_det,
            gap_anc=args.gap_anc,
            cls_arch=args.cls_arch,
            out_dir=args.out_dir,
            imgsz=args.imgsz,
        )
        print("\n🎉 Pipeline completed successfully!")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())
