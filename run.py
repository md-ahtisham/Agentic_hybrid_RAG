#!/usr/bin/env python3
"""
Launch script for Advanced Agentic RAG System Streamlit App

This script provides an easy way to launch the RAG system with proper
environment setup and error handling.
"""

import subprocess
import sys
import os
from pathlib import Path

def check_python_version():
    """Check if Python version is compatible"""
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("❌ Error: Python 3.8 or higher is required")
        print(f"Current version: {version.major}.{version.minor}.{version.micro}")
        sys.exit(1)
    print(f"✅ Python version: {version.major}.{version.minor}.{version.micro}")

def check_requirements():
    """Check if required packages are installed"""
    required_packages = [
        'streamlit',
        'llama_index',
        'chromadb',
        'nest_asyncio'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package.replace('-', '_'))
        except ImportError:
            missing_packages.append(package)
    
    if missing_packages:
        print(f"❌ Missing packages: {', '.join(missing_packages)}")
        print("Please run: pip install -r requirements.txt")
        return False
    
    print("✅ All required packages are installed")
    return True

def check_files():
    """Check if required files exist"""
    required_files = [
        'streamlit-rag-app.py',
        'requirements.txt'
    ]
    
    missing_files = []
    current_dir = Path.cwd()
    
    for file in required_files:
        if not (current_dir / file).exists():
            missing_files.append(file)
    
    if missing_files:
        print(f"❌ Missing files: {', '.join(missing_files)}")
        print("Please ensure all required files are in the current directory")
        return False
    
    print("✅ All required files found")
    return True

def create_directories():
    """Create necessary directories"""
    directories = [
        './streamlit_rag_chroma_db'
    ]
    
    for directory in directories:
        Path(directory).mkdir(exist_ok=True)
    
    print("✅ Directories prepared")

def launch_streamlit():
    """Launch the Streamlit application"""
    try:
        print("\n🚀 Launching Advanced Agentic RAG System...")
        print("📱 The app will open in your default web browser")
        print("🔗 If it doesn't open automatically, visit: http://localhost:8501")
        print("\n" + "="*60)
        print("🤖 ADVANCED AGENTIC RAG SYSTEM")
        print("="*60)
        print("📚 Upload PDFs → 🧠 Process → 💬 Chat")
        print("="*60 + "\n")
        
        # Launch Streamlit
        subprocess.run([
            sys.executable, "-m", "streamlit", "run", 
            "streamlit-rag-app.py",
            "--theme.primaryColor", "#FF6B6B",
            "--theme.backgroundColor", "#FFFFFF",
            "--theme.secondaryBackgroundColor", "#F0F2F6",
            "--theme.textColor", "#262730"
        ])
        
    except KeyboardInterrupt:
        print("\n👋 Application stopped by user")
    except Exception as e:
        print(f"❌ Error launching application: {e}")
        sys.exit(1)

def main():
    """Main execution function"""
    print("🔍 Advanced Agentic RAG System - Startup Check")
    print("=" * 50)
    
    # Run checks
    check_python_version()
    
    if not check_files():
        sys.exit(1)
    
    if not check_requirements():
        print("\n💡 To install requirements, run:")
        print("   pip install -r requirements.txt")
        sys.exit(1)
    
    create_directories()
    
    print("\n✅ All checks passed!")
    print("🎯 Ready to launch the RAG system\n")
    
    # Launch the application
    launch_streamlit()

if __name__ == "__main__":
    main()