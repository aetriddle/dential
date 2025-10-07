"""
Batch processing script for the complete dental pipeline.

Processes multiple images in a directory or from a list of files.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import List
import sys

from .infer_complete_pipeline import run_complete_pipeline


def process_batch(
    input_paths: List[Path],
    tooth_det_weights: Path,
    tooth_cls_weights: Path,
    disease_weights: Path,
    output_dir: Path,
    conf_thres: float = 0.25,
    disease_conf_thres: float = 0.25,
    **kwargs
) -> dict:
    """
    Process a batch of images through the complete pipeline.
    
    Args:
        input_paths: List of image paths to process
        tooth_det_weights: Path to tooth detection model weights
        tooth_cls_weights: Path to tooth classification model weights
        disease_weights: Path to disease detection model weights
        output_dir: Base output directory
        conf_thres: Confidence threshold for tooth detection
        disease_conf_thres: Confidence threshold for disease detection
        **kwargs: Additional arguments for run_complete_pipeline
        
    Returns:
        Dictionary with batch processing results
    """
    results = {
        "processed": [],
        "failed": [],
        "summary": {
            "total_images": len(input_paths),
            "successful": 0,
            "failed": 0,
            "total_teeth": 0,
            "total_diseases": 0,
            "diseases_by_type": {}
        }
    }
    
    print(f"🚀 Starting batch processing of {len(input_paths)} images...")
    print("=" * 60)
    
    start_time = time.time()
    
    for i, img_path in enumerate(input_paths, 1):
        print(f"\n📸 Processing {i}/{len(input_paths)}: {img_path.name}")
        print("-" * 40)
        
        try:
            # Create individual output directory for this image
            img_output_dir = output_dir / img_path.stem
            
            # Run pipeline for this image
            img_results = run_complete_pipeline(
                img_path=img_path,
                tooth_det_weights=tooth_det_weights,
                tooth_cls_weights=tooth_cls_weights,
                disease_weights=disease_weights,
                conf_thres=conf_thres,
                disease_conf_thres=disease_conf_thres,
                out_dir=img_output_dir,
                **kwargs
            )
            
            # Update summary
            results["summary"]["successful"] += 1
            results["summary"]["total_teeth"] += len(img_results["tooth_detections"])
            results["summary"]["total_diseases"] += len(img_results["disease_detections"])
            
            # Count diseases by type
            for disease_det in img_results["disease_detections"]:
                disease_type = disease_det["disease_type"]
                if disease_type not in results["summary"]["diseases_by_type"]:
                    results["summary"]["diseases_by_type"][disease_type] = 0
                results["summary"]["diseases_by_type"][disease_type] += 1
            
            results["processed"].append({
                "image": str(img_path),
                "output_dir": str(img_output_dir),
                "teeth_count": len(img_results["tooth_detections"]),
                "diseases_count": len(img_results["disease_detections"]),
                "visualization": str(img_results["visualization_path"]),
                "results": str(img_results["results_paths"]["json"])
            })
            
            print(f"✅ Success: {len(img_results['tooth_detections'])} teeth, {len(img_results['disease_detections'])} diseases")
            
        except Exception as e:
            print(f"❌ Failed: {e}")
            results["failed"].append({
                "image": str(img_path),
                "error": str(e)
            })
            results["summary"]["failed"] += 1
    
    # Calculate processing time
    end_time = time.time()
    processing_time = end_time - start_time
    
    # Print final summary
    print("\n" + "=" * 60)
    print("📊 BATCH PROCESSING SUMMARY")
    print("=" * 60)
    print(f"⏱️  Total processing time: {processing_time:.2f} seconds")
    print(f"📸 Total images: {results['summary']['total_images']}")
    print(f"✅ Successful: {results['summary']['successful']}")
    print(f"❌ Failed: {results['summary']['failed']}")
    print(f"🦷 Total teeth detected: {results['summary']['total_teeth']}")
    print(f"🏥 Total diseases detected: {results['summary']['total_diseases']}")
    
    if results["summary"]["diseases_by_type"]:
        print("\n🏥 Diseases by type:")
        for disease_type, count in results["summary"]["diseases_by_type"].items():
            print(f"   {disease_type}: {count}")
    
    if results["summary"]["successful"] > 0:
        avg_time = processing_time / results["summary"]["successful"]
        print(f"\n⏱️  Average time per image: {avg_time:.2f} seconds")
    
    return results


def find_images(directory: Path, extensions: List[str] = None) -> List[Path]:
    """Find all image files in a directory."""
    if extensions is None:
        extensions = [".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"]
    
    images = []
    for ext in extensions:
        images.extend(directory.glob(f"*{ext}"))
        images.extend(directory.glob(f"*{ext.upper()}"))
    
    return sorted(images)


def main():
    """Main function for batch processing."""
    parser = argparse.ArgumentParser(
        description="Batch processing for Complete Dental Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process all images in a directory
  python -m src.batch_pipeline --input_dir images/ --tooth_det_weights runs/detect/best.pt --tooth_cls_weights runs/cls32/cls32_best.pt
  
  # Process specific images
  python -m src.batch_pipeline --input_files image1.jpg image2.png --tooth_det_weights runs/detect/best.pt --tooth_cls_weights runs/cls32/cls32_best.pt
  
  # With custom settings
  python -m src.batch_pipeline --input_dir images/ --tooth_det_weights runs/detect/best.pt --tooth_cls_weights runs/cls32/cls32_best.pt --conf 0.3 --disease_conf 0.2 --out_dir batch_results
        """
    )
    
    # Input options (mutually exclusive)
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--input_dir", type=Path,
                           help="Directory containing images to process")
    input_group.add_argument("--input_files", nargs="+", type=Path,
                           help="Specific image files to process")
    
    # Required model weights
    parser.add_argument("--tooth_det_weights", type=Path, required=True,
                       help="Path to tooth detection YOLO model weights (.pt)")
    parser.add_argument("--tooth_cls_weights", type=Path, required=True,
                       help="Path to tooth classification model weights (.pt)")
    
    # Optional arguments
    parser.add_argument("--disease_weights", type=Path,
                       default=Path("runs/detect_disease/best.pt"),
                       help="Path to disease detection YOLO model weights (.pt)")
    parser.add_argument("--out_dir", type=Path, default=Path("batch_results"),
                       help="Output directory for batch results")
    parser.add_argument("--conf", type=float, default=0.25,
                       help="Confidence threshold for tooth detection")
    parser.add_argument("--disease_conf", type=float, default=0.25,
                       help="Confidence threshold for disease detection")
    parser.add_argument("--imgsz", type=int, default=1024,
                       help="Image size for YOLO inference")
    parser.add_argument("--pad", type=float, default=1.4,
                       help="Crop padding multiplier for tooth enumeration")
    parser.add_argument("--max_side_px", type=int, default=320,
                       help="Max crop side in pixels before resize")
    parser.add_argument("--cls_arch", type=str, default="efficientnet_b0",
                       choices=["efficientnet_b0", "resnet50"],
                       help="Classification architecture")
    
    args = parser.parse_args()
    
    # Determine input images
    if args.input_dir:
        if not args.input_dir.exists():
            print(f"❌ Error: Input directory not found: {args.input_dir}")
            return 1
        input_paths = find_images(args.input_dir)
        if not input_paths:
            print(f"❌ Error: No images found in directory: {args.input_dir}")
            return 1
        print(f"📁 Found {len(input_paths)} images in directory: {args.input_dir}")
    else:
        input_paths = args.input_files
        # Validate that all files exist
        for img_path in input_paths:
            if not img_path.exists():
                print(f"❌ Error: Image file not found: {img_path}")
                return 1
        print(f"📄 Processing {len(input_paths)} specified images")
    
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
    
    try:
        # Process the batch
        results = process_batch(
            input_paths=input_paths,
            tooth_det_weights=args.tooth_det_weights,
            tooth_cls_weights=args.tooth_cls_weights,
            disease_weights=args.disease_weights,
            output_dir=args.out_dir,
            conf_thres=args.conf,
            disease_conf_thres=args.disease_conf,
            imgsz=args.imgsz,
            pad=args.pad,
            max_side_px=args.max_side_px,
            cls_arch=args.cls_arch,
        )
        
        # Save batch summary
        import json
        summary_path = args.out_dir / "batch_summary.json"
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        with open(summary_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\n💾 Batch summary saved to: {summary_path}")
        
        return 0 if results["summary"]["failed"] == 0 else 1
        
    except Exception as e:
        print(f"❌ Error during batch processing: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
