#!/usr/bin/env python3
"""
Setup script for the Dental Pipeline Inference Package
"""

import subprocess
import sys
import os
from pathlib import Path

def install_requirements():
    """Install required packages."""
    print("Installing required packages...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements_streamlit.txt"])
        print("SUCCESS: Requirements installed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"ERROR: Failed to install requirements: {e}")
        return False

def check_models():
    """Check if model files exist."""
    print("Checking model files...")
    
    required_models = [
        "runs/detect/best.pt",
        "runs/cls32/cls32_best.pt", 
        "runs/detect_disease/best.pt"
    ]
    
    missing_models = []
    for model in required_models:
        if not Path(model).exists():
            missing_models.append(model)
    
    if missing_models:
        print("ERROR: Missing model files:")
        for model in missing_models:
            print(f"   - {model}")
        print("\nPlease ensure all model files are present in the runs/ directory.")
        return False
    else:
        print("SUCCESS: All model files found!")
        return True

def test_imports():
    """Test if all required modules can be imported."""
    print("Testing imports...")
    
    try:
        import streamlit
        import cv2
        import numpy as np
        import plotly
        from ultralytics import YOLO
        print("SUCCESS: All imports successful!")
        return True
    except ImportError as e:
        print(f"ERROR: Import error: {e}")
        return False

def main():
    """Main setup function."""
    print("Dental Pipeline Inference Setup")
    print("=" * 40)
    
    # Check if we're in the right directory
    if not Path("streamlit_app.py").exists():
        print("ERROR: Please run this script from the inference/ directory")
        return False
    
    # Install requirements
    if not install_requirements():
        return False
    
    # Check models
    if not check_models():
        return False
    
    # Test imports
    if not test_imports():
        return False
    
    print("\nSUCCESS: Setup completed successfully!")
    print("\nYou can now run:")
    print("   python run_streamlit.py          # Launch web app")
    print("   python -m src.run_complete_pipeline image.jpg  # Command line")
    print("   python -m src.batch_pipeline folder/           # Batch processing")
    
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
