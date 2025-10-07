"""
Disease Detection Module for Dental Pipeline

This module provides disease detection functionality using YOLOv11 trained on:
- Cavities
- Fillings  
- Impacted Teeth
- Implants
"""

from __future__ import annotations

import cv2
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from ultralytics import YOLO
from PIL import Image


class DiseaseDetector:
    """
    Disease detection using YOLOv11 model trained on dental diseases.
    
    Detects: Cavities, Fillings, Impacted Teeth, Implants
    """
    
    def __init__(self, model_path: str | Path, conf_threshold: float = 0.25):
        """
        Initialize the disease detector.
        
        Args:
            model_path: Path to the trained YOLO model weights
            conf_threshold: Confidence threshold for detections
        """
        self.model_path = Path(model_path)
        self.conf_threshold = conf_threshold
        self.model = None
        self.class_names = {0: 'Cavity', 1: 'Fillings', 2: 'Impacted Tooth', 3: 'Implant'}
        
        # Load the model
        self._load_model()
    
    def _load_model(self):
        """Load the YOLO model."""
        try:
            self.model = YOLO(str(self.model_path))
            print(f"✅ Disease detection model loaded from {self.model_path}")
        except Exception as e:
            raise RuntimeError(f"Failed to load disease detection model: {e}")
    
    def detect_diseases(self, image: np.ndarray | str | Path, 
                       conf_threshold: Optional[float] = None) -> List[Dict[str, Any]]:
        """
        Detect diseases in the given image.
        
        Args:
            image: Input image as numpy array, file path, or Path object
            conf_threshold: Override default confidence threshold
            
        Returns:
            List of detection dictionaries with keys:
            - bbox: [x1, y1, x2, y2] bounding box coordinates
            - confidence: Detection confidence score
            - class_id: Class ID (0-3)
            - class_name: Class name ('Cavity', 'Fillings', 'Impacted Tooth', 'Implant')
        """
        if self.model is None:
            raise RuntimeError("Model not loaded")
        
        conf_thresh = conf_threshold if conf_threshold is not None else self.conf_threshold
        
        # Run inference
        results = self.model.predict(
            source=image,
            conf=conf_thresh,
            verbose=False
        )
        
        detections = []
        if len(results) > 0 and results[0].boxes is not None:
            boxes = results[0].boxes
            for i in range(len(boxes)):
                # Get bounding box coordinates
                x1, y1, x2, y2 = boxes.xyxy[i].cpu().numpy().tolist()
                
                # Get confidence and class
                confidence = float(boxes.conf[i].cpu().numpy())
                class_id = int(boxes.cls[i].cpu().numpy())
                class_name = self.class_names.get(class_id, f"Unknown_{class_id}")
                
                detection = {
                    'bbox': [x1, y1, x2, y2],
                    'confidence': confidence,
                    'class_id': class_id,
                    'class_name': class_name
                }
                detections.append(detection)
        
        return detections
    
    def draw_detections(self, image: np.ndarray, detections: List[Dict[str, Any]], 
                       show_confidence: bool = True) -> np.ndarray:
        """
        Draw disease detections on the image.
        
        Args:
            image: Input image as numpy array
            detections: List of detection dictionaries
            show_confidence: Whether to show confidence scores
            
        Returns:
            Image with drawn detections
        """
        vis_image = image.copy()
        
        # Color mapping for different disease types
        colors = {
            'Cavity': (0, 0, 255),      # Red
            'Fillings': (0, 255, 0),    # Green  
            'Impacted Tooth': (255, 0, 0),  # Blue
            'Implant': (0, 255, 255)    # Yellow
        }
        
        for detection in detections:
            x1, y1, x2, y2 = map(int, detection['bbox'])
            class_name = detection['class_name']
            confidence = detection['confidence']
            color = colors.get(class_name, (128, 128, 128))  # Gray for unknown
            
            # Draw bounding box
            cv2.rectangle(vis_image, (x1, y1), (x2, y2), color, 2)
            
            # Prepare label
            if show_confidence:
                label = f"{class_name}: {confidence:.2f}"
            else:
                label = class_name
            
            # Draw label background
            (label_width, label_height), _ = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
            )
            cv2.rectangle(
                vis_image, 
                (x1, y1 - label_height - 10), 
                (x1 + label_width, y1), 
                color, 
                -1
            )
            
            # Draw label text
            cv2.putText(
                vis_image, 
                label, 
                (x1, y1 - 5), 
                cv2.FONT_HERSHEY_SIMPLEX, 
                0.6, 
                (255, 255, 255), 
                2
            )
        
        return vis_image
    
    def get_disease_summary(self, detections: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Get a summary of detected diseases.
        
        Args:
            detections: List of detection dictionaries
            
        Returns:
            Summary dictionary with disease counts and statistics
        """
        summary = {
            'total_detections': len(detections),
            'diseases_found': {},
            'confidence_stats': {}
        }
        
        if not detections:
            return summary
        
        # Count diseases by type
        for detection in detections:
            class_name = detection['class_name']
            if class_name not in summary['diseases_found']:
                summary['diseases_found'][class_name] = 0
            summary['diseases_found'][class_name] += 1
        
        # Calculate confidence statistics
        confidences = [d['confidence'] for d in detections]
        summary['confidence_stats'] = {
            'mean': float(np.mean(confidences)),
            'min': float(np.min(confidences)),
            'max': float(np.max(confidences)),
            'std': float(np.std(confidences))
        }
        
        return summary


def test_disease_detector():
    """Test function for the disease detector."""
    # This would be used for testing - you can implement it as needed
    pass


if __name__ == "__main__":
    # Example usage
    detector = DiseaseDetector("runs/detect_disease/best.pt")
    
    # Test with a sample image (you would provide an actual image path)
    # detections = detector.detect_diseases("path/to/image.jpg")
    # print("Detections:", detections)
    # summary = detector.get_disease_summary(detections)
    # print("Summary:", summary)
    pass
