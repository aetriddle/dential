"""
Bounding Box Merger for Dental Pipeline

This module handles the merging of tooth and disease bounding boxes using IoU (Intersection over Union)
to associate diseases with the teeth they belong to.
"""

from __future__ import annotations

import numpy as np
from typing import List, Dict, Any, Tuple, Optional
import cv2


def calculate_iou(box1: List[float], box2: List[float]) -> float:
    """
    Calculate Intersection over Union (IoU) between two bounding boxes.
    
    Args:
        box1: First bounding box [x1, y1, x2, y2]
        box2: Second bounding box [x1, y1, x2, y2]
        
    Returns:
        IoU value between 0 and 1
    """
    x1_1, y1_1, x2_1, y2_1 = box1
    x1_2, y1_2, x2_2, y2_2 = box2
    
    # Calculate intersection coordinates
    x1_i = max(x1_1, x1_2)
    y1_i = max(y1_1, y1_2)
    x2_i = min(x2_1, x2_2)
    y2_i = min(y2_1, y2_2)
    
    # Check if there's an intersection
    if x2_i <= x1_i or y2_i <= y1_i:
        return 0.0
    
    # Calculate intersection area
    intersection_area = (x2_i - x1_i) * (y2_i - y1_i)
    
    # Calculate union area
    area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
    area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
    union_area = area1 + area2 - intersection_area
    
    # Calculate IoU
    if union_area == 0:
        return 0.0
    
    return intersection_area / union_area


def calculate_containment_ratio(box1: List[float], box2: List[float]) -> float:
    """
    Calculate how much of box2 is contained within box1.
    
    Args:
        box1: Container bounding box [x1, y1, x2, y2]
        box2: Contained bounding box [x1, y1, x2, y2]
        
    Returns:
        Ratio of box2 area that is within box1 (0 to 1)
    """
    x1_1, y1_1, x2_1, y2_1 = box1
    x1_2, y1_2, x2_2, y2_2 = box2
    
    # Calculate intersection coordinates
    x1_i = max(x1_1, x1_2)
    y1_i = max(y1_1, y1_2)
    x2_i = min(x2_1, x2_2)
    y2_i = min(y2_1, y2_2)
    
    # Check if there's an intersection
    if x2_i <= x1_i or y2_i <= y1_i:
        return 0.0
    
    # Calculate intersection area
    intersection_area = (x2_i - x1_i) * (y2_i - y1_i)
    
    # Calculate box2 area
    area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
    
    if area2 == 0:
        return 0.0
    
    return intersection_area / area2


def merge_tooth_disease_boxes(
    tooth_detections: List[Dict[str, Any]], 
    disease_detections: List[Dict[str, Any]],
    iou_threshold: float = 0.1,
    containment_threshold: float = 0.3
) -> List[Dict[str, Any]]:
    """
    Merge disease detections with tooth detections based on IoU and containment.
    
    Args:
        tooth_detections: List of tooth detection dictionaries
        disease_detections: List of disease detection dictionaries  
        iou_threshold: Minimum IoU to consider a match
        containment_threshold: Minimum containment ratio for disease within tooth
        
    Returns:
        List of merged tooth detections with associated diseases
    """
    merged_teeth = []
    
    for tooth in tooth_detections:
        # Create a copy of the tooth detection
        merged_tooth = tooth.copy()
        merged_tooth['diseases'] = []
        merged_tooth['disease_count'] = 0
        
        # Find diseases that belong to this tooth
        for disease in disease_detections:
            tooth_bbox = tooth['bbox_xyxy']
            disease_bbox = disease['bbox_xyxy']
            
            # Calculate IoU
            iou = calculate_iou(tooth_bbox, disease_bbox)
            
            # Calculate containment (how much of disease is within tooth)
            containment = calculate_containment_ratio(tooth_bbox, disease_bbox)
            
            # Check if disease belongs to this tooth
            if iou >= iou_threshold or containment >= containment_threshold:
                # Add disease to this tooth
                disease_info = {
                    'disease_type': disease['disease_type'],
                    'disease_id': disease['disease_id'],
                    'confidence': disease['det_conf'],
                    'bbox_xyxy': disease['bbox_xyxy'],
                    'bbox_xywh': disease['bbox_xywh'],
                    'iou': iou,
                    'containment': containment
                }
                merged_tooth['diseases'].append(disease_info)
                merged_tooth['disease_count'] += 1
        
        # Sort diseases by confidence
        merged_tooth['diseases'].sort(key=lambda x: x['confidence'], reverse=True)
        
        merged_teeth.append(merged_tooth)
    
    return merged_teeth


def get_unmatched_diseases(
    tooth_detections: List[Dict[str, Any]], 
    disease_detections: List[Dict[str, Any]],
    iou_threshold: float = 0.1,
    containment_threshold: float = 0.3
) -> List[Dict[str, Any]]:
    """
    Get diseases that don't match any tooth.
    
    Args:
        tooth_detections: List of tooth detection dictionaries
        disease_detections: List of disease detection dictionaries
        iou_threshold: Minimum IoU to consider a match
        containment_threshold: Minimum containment ratio for disease within tooth
        
    Returns:
        List of unmatched disease detections
    """
    unmatched_diseases = []
    
    for disease in disease_detections:
        matched = False
        
        for tooth in tooth_detections:
            tooth_bbox = tooth['bbox_xyxy']
            disease_bbox = disease['bbox_xyxy']
            
            iou = calculate_iou(tooth_bbox, disease_bbox)
            containment = calculate_containment_ratio(tooth_bbox, disease_bbox)
            
            if iou >= iou_threshold or containment >= containment_threshold:
                matched = True
                break
        
        if not matched:
            unmatched_diseases.append(disease)
    
    return unmatched_diseases


def create_merged_summary(merged_teeth: List[Dict[str, Any]], 
                         unmatched_diseases: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Create a summary of the merged results.
    
    Args:
        merged_teeth: List of merged tooth detections
        unmatched_diseases: List of unmatched disease detections
        
    Returns:
        Summary dictionary
    """
    summary = {
        'total_teeth': len(merged_teeth),
        'teeth_with_diseases': 0,
        'total_diseases': 0,
        'matched_diseases': 0,
        'unmatched_diseases': len(unmatched_diseases),
        'diseases_by_type': {},
        'teeth_disease_summary': []
    }
    
    for tooth in merged_teeth:
        tooth_summary = {
            'FDI': tooth.get('FDI'),
            'disease_count': tooth['disease_count'],
            'diseases': [d['disease_type'] for d in tooth['diseases']]
        }
        summary['teeth_disease_summary'].append(tooth_summary)
        
        if tooth['disease_count'] > 0:
            summary['teeth_with_diseases'] += 1
            summary['matched_diseases'] += tooth['disease_count']
            summary['total_diseases'] += tooth['disease_count']
            
            for disease in tooth['diseases']:
                disease_type = disease['disease_type']
                if disease_type not in summary['diseases_by_type']:
                    summary['diseases_by_type'][disease_type] = 0
                summary['diseases_by_type'][disease_type] += 1
    
    # Add unmatched diseases to summary
    for disease in unmatched_diseases:
        summary['total_diseases'] += 1
        disease_type = disease['disease_type']
        if disease_type not in summary['diseases_by_type']:
            summary['diseases_by_type'][disease_type] = 0
        summary['diseases_by_type'][disease_type] += 1
    
    return summary


def test_bbox_merger():
    """Test function for the bbox merger."""
    # Example test data
    tooth_detections = [
        {
            'FDI': 11,
            'bbox_xyxy': [100, 100, 200, 200],
            'bbox_xywh': [100, 100, 100, 100],
            'det_conf': 0.9,
            'cls_prob': 0.85
        }
    ]
    
    disease_detections = [
        {
            'disease_type': 'Cavity',
            'disease_id': 0,
            'bbox_xyxy': [120, 120, 150, 150],
            'bbox_xywh': [120, 120, 30, 30],
            'det_conf': 0.8
        }
    ]
    
    merged = merge_tooth_disease_boxes(tooth_detections, disease_detections)
    print("Test results:", merged)


if __name__ == "__main__":
    test_bbox_merger()
