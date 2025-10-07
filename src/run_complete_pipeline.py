"""
Simple wrapper script for the complete dental pipeline.

This script provides an easy-to-use interface for running the complete dental analysis
including tooth detection, enumeration, and disease detection.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from .infer_complete_pipeline import run_complete_pipeline


def main():
    """Main function with simplified interface."""
    parser = argparse.ArgumentParser(
        description="Complete Dental Pipeline - Tooth Detection, Enumeration & Disease Detection",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage with default models
  python -m src.run_complete_pipeline image.jpg --tooth_det_weights runs/detect/best.pt --tooth_cls_weights runs/cls32/cls32_best.pt
  
  # With custom confidence thresholds
  python -m src.run_complete_pipeline image.jpg --tooth_det_weights runs/detect/best.pt --tooth_cls_weights runs/cls32/cls32_best.pt --conf 0.3 --disease_conf 0.2
  
  # With custom output directory
  python -m src.run_complete_pipeline image.jpg --tooth_det_weights runs/detect/best.pt --tooth_cls_weights runs/cls32/cls32_best.pt --out_dir my_results
        """
    )
    
    # Required arguments
    parser.add_argument("image", type=Path, help="Input dental X-ray image")
    parser.add_argument("--tooth_det_weights", type=Path, required=True,
                       help="Path to tooth detection YOLO model weights (.pt)")
    parser.add_argument("--tooth_cls_weights", type=Path, required=True,
                       help="Path to tooth classification model weights (.pt)")
    
    # Optional arguments with defaults
    parser.add_argument("--disease_weights", type=Path, 
                       default=Path("runs/detect_disease/best.pt"),
                       help="Path to disease detection YOLO model weights (.pt) [default: runs/detect_disease/best.pt]")
    parser.add_argument("--out_dir", type=Path, default=Path("pipeline_results"),
                       help="Output directory for results [default: pipeline_results]")
    parser.add_argument("--conf", type=float, default=0.25,
                       help="Confidence threshold for tooth detection [default: 0.25]")
    parser.add_argument("--disease_conf", type=float, default=0.25,
                       help="Confidence threshold for disease detection [default: 0.25]")
    
    # Advanced options
    parser.add_argument("--imgsz", type=int, default=1024,
                       help="Image size for YOLO inference [default: 1024]")
    parser.add_argument("--pad", type=float, default=1.4,
                       help="Crop padding multiplier for tooth enumeration [default: 1.4]")
    parser.add_argument("--max_side_px", type=int, default=320,
                       help="Max crop side in pixels before resize [default: 320]")
    parser.add_argument("--cls_arch", type=str, default="efficientnet_b0",
                       choices=["efficientnet_b0", "resnet50"],
                       help="Classification architecture [default: efficientnet_b0]")
    
    args = parser.parse_args()
    
    # Validate input image
    if not args.image.exists():
        print(f"❌ Error: Input image not found: {args.image}")
        return 1
    
    # Validate model weights
    if not args.tooth_det_weights.exists():
        print(f"❌ Error: Tooth detection weights not found: {args.tooth_det_weights}")
        return 1
    
    if not args.tooth_cls_weights.exists():
        print(f"❌ Error: Tooth classification weights not found: {args.tooth_cls_weights}")
        return 1
    
    if not args.disease_weights.exists():
        print(f"❌ Error: Disease detection weights not found: {args.disease_weights}")
        return 1
    
    print("🦷 Complete Dental Pipeline")
    print("=" * 50)
    print(f"📸 Input image: {args.image}")
    print(f"🔍 Tooth detection model: {args.tooth_det_weights}")
    print(f"🔢 Tooth classification model: {args.tooth_cls_weights}")
    print(f"🏥 Disease detection model: {args.disease_weights}")
    print(f"📁 Output directory: {args.out_dir}")
    print(f"🎯 Tooth detection confidence: {args.conf}")
    print(f"🎯 Disease detection confidence: {args.disease_conf}")
    print()
    
    try:
        # Run the complete pipeline
        results = run_complete_pipeline(
            img_path=args.image,
            tooth_det_weights=args.tooth_det_weights,
            tooth_cls_weights=args.tooth_cls_weights,
            disease_weights=args.disease_weights,
            conf_thres=args.conf,
            disease_conf_thres=args.disease_conf,
            pad=args.pad,
            max_side_px=args.max_side_px,
            cls_arch=args.cls_arch,
            out_dir=args.out_dir,
            imgsz=args.imgsz,
        )
        
        print("\n🎉 Pipeline completed successfully!")
        print(f"📊 Results saved to: {args.out_dir}")
        print(f"🖼️  Visualization: {results['visualization_path']}")
        print(f"📄 Detailed results: {results['results_paths']['json']}")
        
        # Print additional merged results info
        summary = results['summary']
        print(f"\n🔗 Merged Results:")
        print(f"   Teeth with diseases: {summary['teeth_with_diseases']}/{summary['total_teeth']}")
        print(f"   Matched diseases: {summary['matched_diseases']}")
        print(f"   Unmatched diseases: {summary['unmatched_diseases']}")
        
        return 0
        
    except Exception as e:
        print(f"❌ Error during pipeline execution: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
