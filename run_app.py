#!/usr/bin/env python3
"""
Simple script to run the multimodal search engine applications.
"""

import sys
import os
import subprocess
import argparse

def run_streamlit():
    """Run the Streamlit application."""
    print("🚀 Starting Streamlit application...")
    try:
        subprocess.run([
            sys.executable, "-m", "streamlit", "run", 
            "apps/streamlit_app.py",
            "--server.port=8501",
            "--server.address=0.0.0.0"
        ])
    except KeyboardInterrupt:
        print("\n👋 Streamlit application stopped.")
    except Exception as e:
        print(f"❌ Error running Streamlit: {e}")

def run_gradio():
    """Run the Gradio application."""
    print("🚀 Starting Gradio application...")
    try:
        subprocess.run([sys.executable, "apps/gradio_app.py"])
    except KeyboardInterrupt:
        print("\n👋 Gradio application stopped.")
    except Exception as e:
        print(f"❌ Error running Gradio: {e}")

def run_data_preprocessing():
    """Run the data preprocessing."""
    print("🔄 Starting data preprocessing...")
    try:
        subprocess.run([sys.executable, "src/data_preprocessing.py"])
    except Exception as e:
        print(f"❌ Error running data preprocessing: {e}")

def run_search_engine():
    """Run the search engine demo."""
    print("🔍 Starting search engine demo...")
    try:
        subprocess.run([sys.executable, "src/search_engine.py"])
    except Exception as e:
        print(f"❌ Error running search engine: {e}")

def main():
    """Main function with command line interface."""
    parser = argparse.ArgumentParser(description="Multimodal Search Engine Runner")
    parser.add_argument(
        "app", 
        choices=["streamlit", "gradio", "preprocess", "search", "all"],
        help="Application to run"
    )
    
    args = parser.parse_args()
    
    print("🔍 Multimodal Search Engine")
    print("=" * 40)
    
    if args.app == "streamlit":
        run_streamlit()
    elif args.app == "gradio":
        run_gradio()
    elif args.app == "preprocess":
        run_data_preprocessing()
    elif args.app == "search":
        run_search_engine()
    elif args.app == "all":
        print("🔄 Running data preprocessing first...")
        run_data_preprocessing()
        print("\n🔍 Running search engine demo...")
        run_search_engine()
        print("\n🚀 Starting Streamlit application...")
        run_streamlit()
    else:
        print("❌ Invalid application choice.")
        sys.exit(1)

if __name__ == "__main__":
    main()
