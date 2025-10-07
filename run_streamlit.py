"""
Launcher script for the Streamlit Dental Pipeline App.

This script launches the Streamlit app with proper configuration.
"""

import subprocess
import sys
from pathlib import Path


def main():
    """Launch the Streamlit app."""
    
    print("🦷 Starting Complete Dental Pipeline Streamlit App...")
    print("=" * 60)
    
    # Check if streamlit is installed
    try:
        import streamlit
        print(f"✅ Streamlit version: {streamlit.__version__}")
    except ImportError:
        print("❌ Streamlit not found. Please install it with:")
        print("   pip install streamlit")
        return 1
    
    # Check if required models exist
    model_paths = [
        "runs/detect/best.pt",
        "runs/cls32/cls32_best.pt", 
        "runs/detect_disease/best.pt"
    ]
    
    missing_models = []
    for model_path in model_paths:
        if not Path(model_path).exists():
            missing_models.append(model_path)
    
    if missing_models:
        print("⚠️  Warning: Some model files are missing:")
        for model in missing_models:
            print(f"   - {model}")
        print("\nThe app will still run but may show errors when processing images.")
    
    print("\n🚀 Launching Streamlit app...")
    print("📱 The app will open in your default web browser.")
    print("🔗 If it doesn't open automatically, go to: http://localhost:8501")
    print("\n" + "=" * 60)
    
    # Launch streamlit
    try:
        subprocess.run([
            sys.executable, "-m", "streamlit", "run", "streamlit_app.py",
            "--server.port", "8501",
            "--server.address", "localhost",
            "--browser.gatherUsageStats", "false"
        ])
    except KeyboardInterrupt:
        print("\n👋 App stopped by user.")
        return 0
    except Exception as e:
        print(f"❌ Error launching Streamlit: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())
